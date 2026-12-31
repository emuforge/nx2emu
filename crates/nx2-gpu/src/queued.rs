//! Gives the renderer a thread of its own.
//!
//! The front end's calls go into a queue, in their order, and the renderer's thread does them. What a call can look up goes
//! with it: the registers, constant buffers and root tables that differ from what was sent last, and each change of a mapping.
//! So the renderer sees the state of its call, however far the front end is ahead. Calls that give an answer wait until
//! everything before them is done.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::mpsc::{Receiver, Sender, SyncSender, TryRecvError, channel, sync_channel};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread::JoinHandle;
use std::time::Duration;

use nx2_mem::PhysicalMemory;
use nx2_types::{Fence, GpuVa, PAddr};

use crate::behind::{Behind, Notes, Payload};
use crate::cache_types::CacheType;
use crate::classes::METHODS;
use crate::device_ranges::DeviceRanges;
use crate::engines::const_buffer_info::ConstBufferInfo;
use crate::engines::fermi_2d::{Config, Surface};
use crate::engines::maxwell_dma::{BufferOperand, ImageCopy, ImageOperand};
use crate::log;
use crate::memory_manager::{DAddr, GPUVAddr, MemoryManager};
use crate::native_qmd::{self, Descriptor};
use crate::nx2::Semaphores;
use crate::port::Layer;
use crate::query_cache::types::QueryType;
use crate::renderer::{
    Clear, Copy2d, Dirty, Dispatch, Draw, DrawKind, EngineState, Frame, GpuQuery, GpuWrittenList,
    Later, Query, QueryKind, Renderer, Upcoming, View,
};
use crate::space::{Change, Memory, Space};
use crate::state::{Bound, Constants, GpuMemory, RootTables, SLOTS, Source, State};

/// Calls that go to the thread at once, when it has something to do anyway.
const TOGETHER: usize = 64;
/// Bytes and words of calls that go to the thread in any case.
const FULL: usize = 1 << 20;
/// How many of these can wait before the front end does.
const WAITING: usize = 64;
/// Registers are compared in groups of so many.
const GROUP: usize = 16;

type Call = Box<dyn FnOnce() + Send>;

/// What an engine does with its state.
enum Work {
    Draw {
        kind: DrawKind,
        topology: u32,
        first_instance: u32,
        instances: u32,
        indices: Range<usize>,
    },
    Clear(Clear),
    /// An action on the launch at an address.
    Signal(u64, u32),
    Copy(Copy2d),
}

impl Work {
    fn draw<'a>(&self, bytes: &'a [u8]) -> Option<Draw<'a>> {
        let Self::Draw { kind, topology, first_instance, instances, indices } = self else {
            return None;
        };
        Some(Draw {
            kind: *kind,
            topology: *topology,
            first_instance: *first_instance,
            instances: *instances,
            inline_indices: &bytes[indices.clone()],
        })
    }
}

/// What differs from the state that a mirror has. Ranges are of the words of the [`Chunk`].
struct Differences {
    mirror: usize,
    /// Groups of registers: the number of the group, and its values.
    registers: Range<usize>,
    /// Constant buffers: which one, whether it is bound, its address in two parts, and its size.
    constants: Range<usize>,
    /// As the registers.
    tables: Range<usize>,
    has_tables: bool,
    is_threed: bool,
    dirty: Dirty,
    number: u32,
}

enum Command {
    Engine(Differences, Work),
    /// Mappings of a space changed, or of the device when there is no number.
    Change(Option<u32>, Vec<Change>),
    /// There is no such space any more.
    Gone(u32),
    /// A space as a whole.
    Space(Option<u32>, Box<Space>),
    InlineWrite(PAddr, Range<usize>),
    Query(Query),
    /// With the number of the space.
    Release(u32, Payload),
    /// A launch of a recording's snapshot.
    Restore(u64, native_qmd::State),
    ResetCounter(QueryKind),
    Fence(Call),
    WaitForIdle,
    Submit,
    Invalidate(PAddr, u64),
    Present(Vec<Layer>, Vec<Fence>, Vec<Option<PAddr>>),
    // These are answered.
    CatchUp,
    Flush(PAddr, u64),
    Latest(PAddr, usize),
    Newer,
    ReadFrame,
}

enum Answer {
    Done(bool),
    Latest(Option<Vec<u8>>),
    Newer(Vec<Range<u64>>),
    Frame(Option<Frame>),
}

/// Calls that go to the thread together, with their data.
#[derive(Default)]
struct Chunk {
    commands: VecDeque<Command>,
    words: Vec<u32>,
    bytes: Vec<u8>,
}

/// An engine's state as it was sent, or as it arrived.
#[derive(Clone)]
struct Mirror {
    registers: Vec<u32>,
    constants: Box<Constants>,
    tables: Box<RootTables>,
    dirty: Dirty,
}

impl Mirror {
    fn new() -> Self {
        Self {
            registers: vec![0; METHODS],
            constants: Box::default(),
            tables: Box::new([[0; 64]; 8]),
            dirty: Dirty::default(),
        }
    }
}

/// The states that commands change, and those after commands that are still to be done.
struct Ahead {
    mirrors: Vec<Mirror>,
    later: Later,
    /// How many commands were looked at, of all that ever came.
    seen: u64,
}

/// Notes the groups of `now` that are not as in `sent`.
fn compare(now: &[u32], sent: &mut [u32], words: &mut Vec<u32>) {
    // The last group of a class can be shorter. What is behind it stays 0.
    let groups = now.chunks(GROUP).zip(sent.chunks_mut(GROUP));
    for (index, (now, sent)) in groups.enumerate() {
        let sent = &mut sent[..now.len()];
        if now != sent {
            words.push(index as u32);
            words.extend_from_slice(now);
            words.extend(std::iter::repeat_n(0, GROUP - now.len()));
            sent.copy_from_slice(now);
        }
    }
}

/// Puts what [`compare`] noted into `to`.
fn renew(words: &[u32], to: &mut [u32]) {
    let to = to.as_chunks_mut::<GROUP>().0;
    for group in words.as_chunks::<{ GROUP + 1 }>().0 {
        to[group[0] as usize].copy_from_slice(&group[1..]);
    }
}

/// The front end's side of the thread.
struct Thread {
    chunks: Option<SyncSender<Chunk>>,
    /// Chunks that are done, to be filled again.
    empty: Receiver<Chunk>,
    answers: Receiver<Answer>,
    /// The thread has nothing to do.
    is_idle: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
    chunk: Chunk,
    notes: Arc<Mutex<Notes>>,
    /// The mirrors, by where the front end has the registers. That another channel can get the place later does no harm, as
    /// what differs is sent then.
    known: HashMap<usize, usize>,
    sent: Vec<Mirror>,
    /// Which space was sent, and up to which of its changes.
    spaces: BTreeMap<Option<u32>, (u64, u64)>,
}

impl Thread {
    fn new(renderer: Box<dyn Renderer>, memory: Memory, ending: Arc<AtomicBool>) -> Self {
        let (chunks, work) = sync_channel(WAITING);
        let (give, empty) = channel();
        let (answer, answers) = channel();
        let is_idle = Arc::new(AtomicBool::new(true));
        let notes = Arc::new(Mutex::new(Notes::default()));
        let worker = Worker {
            renderer,
            behind: Behind::default(),
            notes: notes.clone(),
            memory,
            spaces: BTreeMap::new(),
            mirrors: Vec::new(),
            answer,
            ending,
            waiting: VecDeque::new(),
            done: 0,
            ahead: None,
        };
        let idle = is_idle.clone();
        let thread = std::thread::Builder::new()
            .name("renderer".to_owned())
            .spawn(move || worker.run(&work, &give, &idle))
            .expect("the system can start a thread");
        Self {
            chunks: Some(chunks),
            empty,
            answers,
            is_idle,
            thread: Some(thread),
            chunk: Chunk::default(),
            notes,
            known: HashMap::new(),
            sent: Vec::new(),
            spaces: BTreeMap::new(),
        }
    }

    fn send(&mut self) {
        if self.chunk.commands.is_empty() {
            return;
        }
        let next = self.empty.try_recv().unwrap_or_default();
        let chunk = std::mem::replace(&mut self.chunk, next);
        // Without the thread nothing is drawn any more. Calls for later are dropped, which says so to who waits.
        if let Some(chunks) = &self.chunks {
            let _ = chunks.send(chunk);
        }
    }

    fn push(&mut self, command: Command) {
        self.chunk.commands.push_back(command);
        let Chunk { commands, words, bytes } = &self.chunk;
        if commands.len() >= TOGETHER
            || words.len() * 4 + bytes.len() >= FULL
            || self.is_idle.load(Ordering::Relaxed)
        {
            self.send();
        }
    }

    /// Sends a call and waits for its answer, which comes after everything before it is done.
    fn ask(&mut self, command: Command) -> Option<Answer> {
        self.chunk.commands.push_back(command);
        self.send();
        self.answers.recv().ok()
    }

    /// Sends what changed in a space since the last time.
    fn follow(&mut self, number: Option<u32>, space: &Space) {
        let (id, changes) = (space.id(), space.changes());
        let sent = self.spaces.insert(number, (id, changes));
        if sent == Some((id, changes)) {
            return;
        }
        let since = sent.filter(|sent| sent.0 == id).and_then(|sent| space.since(sent.1));
        self.chunk.commands.push_back(match since {
            Some(changes) => Command::Change(number, changes.to_vec()),
            None => Command::Space(number, Box::new(space.clone())),
        });
    }

    /// The same for a space and the device behind it.
    fn follow_both(&mut self, memory: &Memory, number: u32, space: Option<&Space>) {
        if let Some(device) = &memory.device {
            self.follow(None, device);
        }
        if let Some(space) = space {
            self.follow(Some(number), space);
        } else if self.spaces.remove(&Some(number)).is_some() {
            self.chunk.commands.push_back(Command::Gone(number));
        }
    }

    fn engine(&mut self, state: &mut State<'_>, work: Work) -> Command {
        let GpuMemory { number, space, memory, .. } = state.gpu_memory;
        self.follow_both(memory, number, space);
        let mirror = *self.known.entry(state.registers().as_ptr().addr()).or_insert_with(|| {
            self.sent.push(Mirror::new());
            self.sent.len() - 1
        });
        let sent = &mut self.sent[mirror];
        let words = &mut self.chunk.words;
        let start = words.len();
        compare(state.registers(), &mut sent.registers, words);
        let registers = start..words.len();
        if let Bound::Threed(constants) = state.bound() {
            let now = constants.iter().flat_map(|stage| &stage.const_buffers);
            let sent = sent.constants.iter_mut().flat_map(|stage| &mut stage.const_buffers);
            for (index, (now, sent)) in now.zip(sent).enumerate() {
                if now != sent {
                    let ConstBufferInfo { address, size, enabled } = *now;
                    let at = [address as u32, (address >> 32) as u32];
                    words.extend([index as u32, enabled.into(), at[0], at[1], size]);
                    *sent = *now;
                }
            }
        }
        let constants = registers.end..words.len();
        if let Some(tables) = state.root_tables() {
            compare(tables.as_flattened(), sent.tables.as_flattened_mut(), words);
        }
        let differences = Differences {
            mirror,
            registers,
            tables: constants.end..words.len(),
            constants,
            has_tables: state.root_tables().is_some(),
            is_threed: matches!(state.bound(), Bound::Threed(_)),
            dirty: state.take_dirty(),
            number,
        };
        Command::Engine(differences, work)
    }

    fn bytes(&mut self, data: &[u8]) -> Range<usize> {
        let start = self.chunk.bytes.len();
        self.chunk.bytes.extend_from_slice(data);
        start..self.chunk.bytes.len()
    }
}

impl Drop for Thread {
    fn drop(&mut self) {
        self.send();
        self.chunks = None;
        if let Some(thread) = self.thread.take() {
            // It has said why it panicked.
            let _ = thread.join();
        }
    }
}

/// The renderer's side.
struct Worker {
    renderer: Box<dyn Renderer>,
    behind: Behind,
    notes: Arc<Mutex<Notes>>,
    memory: Memory,
    spaces: BTreeMap<u32, Space>,
    mirrors: Vec<Mirror>,
    answer: Sender<Answer>,
    ending: Arc<AtomicBool>,
    /// Chunks that were taken out of the queue to look at them.
    waiting: VecDeque<Chunk>,
    /// How many commands were taken.
    done: u64,
    ahead: Option<Ahead>,
}

/// The mirror that a command is for, with what differs. Mirrors are numbered as they come.
fn follow<'a>(mirrors: &'a mut Vec<Mirror>, it: &Differences, words: &[u32]) -> &'a mut Mirror {
    while mirrors.len() <= it.mirror {
        mirrors.push(Mirror::new());
    }
    let mirror = &mut mirrors[it.mirror];
    renew(&words[it.registers.clone()], &mut mirror.registers);
    for &[index, is_bound, low, high, size] in words[it.constants.clone()].as_chunks::<5>().0 {
        let address = u64::from(high) << 32 | u64::from(low);
        let index = index as usize;
        mirror.constants[index / SLOTS].const_buffers[index % SLOTS] =
            ConstBufferInfo { address, size, enabled: is_bound != 0 };
    }
    renew(&words[it.tables.clone()], mirror.tables.as_flattened_mut());
    mirror.dirty = mirror.dirty | it.dirty;
    mirror
}

/// The launch at an address, as far as it is known now.
fn upcoming(state: &State<'_>, at: u64, later: &Later) -> Option<Descriptor> {
    let mut bytes = [0; 256];
    let physical = &state.gpu_memory.memory.physical;
    let (at, _) = state
        .translate(GpuVa(at))
        .filter(|&(at, left)| left >= 256 && physical.contains(at, 256))?;
    physical.copy_out(at, &mut bytes);
    later.over(at, &mut bytes);
    let words = bytes.as_chunks::<4>().0;
    Some(std::array::from_fn(|index| u32::from_le_bytes(words[index])))
}

/// What an engine's command is done with.
fn state<'a>(
    mirror: &'a mut Mirror,
    it: &Differences,
    spaces: &'a BTreeMap<u32, Space>,
    memory: &'a Memory,
) -> State<'a> {
    let source = Source::Mirror {
        registers: &mirror.registers,
        dirty: &mut mirror.dirty,
        bound: if it.is_threed { Bound::Threed(&mirror.constants) } else { Bound::None },
        root_tables: it.has_tables.then_some(&*mirror.tables),
    };
    let (number, space) = (it.number, spaces.get(&it.number));
    State::new(source, GpuMemory { number, space, memory, caching: None })
}

impl Worker {
    fn run(mut self, work: &Receiver<Chunk>, give: &Sender<Chunk>, is_idle: &AtomicBool) {
        loop {
            let mut chunk = match self.waiting.pop_front().map_or_else(|| work.try_recv(), Ok) {
                Ok(chunk) => chunk,
                Err(TryRecvError::Disconnected) => return,
                Err(TryRecvError::Empty) => {
                    is_idle.store(true, Ordering::Relaxed);
                    let Ok(chunk) = work.recv() else { return };
                    is_idle.store(false, Ordering::Relaxed);
                    chunk
                }
            };
            while let Some(command) = chunk.commands.pop_front() {
                self.done += 1;
                self.take(command, &chunk, work);
            }
            let Chunk { words, bytes, .. } = &mut chunk;
            words.clear();
            bytes.clear();
            self.tell();
            let _ = give.send(chunk);
        }
    }

    /// Lets the front end have the notes.
    fn tell(&mut self) {
        let new = std::mem::take(&mut self.behind.notes);
        let mut notes = self.notes.lock().unwrap_or_else(PoisonError::into_inner);
        notes.counts += new.counts;
        notes.unknown.extend(new.unknown);
    }

    fn answer(&self, answer: Answer) {
        // Nobody waits any more when the front end is gone.
        let _ = self.answer.send(answer);
    }

    fn take(&mut self, command: Command, chunk: &Chunk, queue: &Receiver<Chunk>) {
        let renderer = &mut self.renderer;
        match command {
            Command::Engine(differences, work) => self.engine(&differences, &work, chunk, queue),
            Command::Change(number, changes) => {
                let space = match number {
                    Some(number) => self.spaces.entry(number).or_default(),
                    None => self.memory.device.get_or_insert_default(),
                };
                changes.into_iter().for_each(|change| space.change(change));
            }
            Command::Space(Some(number), space) => _ = self.spaces.insert(number, *space),
            Command::Gone(number) => _ = self.spaces.remove(&number),
            Command::Space(None, space) => self.memory.device = Some(*space),
            Command::InlineWrite(at, data) => renderer.inline_write(at, &chunk.bytes[data]),
            Command::Query(query) => renderer.query(&query),
            Command::ResetCounter(counter) => renderer.reset_counter(counter),
            Command::Release(number, payload) => {
                let space = self.spaces.get(&number);
                // That it goes nowhere is in the notes.
                let _ = self.behind.release(renderer.as_mut(), &self.memory, space, &payload);
            }
            Command::Restore(address, launch) => {
                self.behind.launches.states.insert(address, launch);
            }
            Command::Fence(done) => {
                // Who waits for this looks at the notes then.
                self.tell();
                self.renderer.fence(done);
            }
            Command::CatchUp => {
                self.tell();
                self.answer(Answer::Done(true));
            }
            Command::WaitForIdle => renderer.wait_for_idle(),
            Command::Submit => renderer.submit(),
            Command::Invalidate(at, size) => renderer.invalidate(at, size),
            Command::Present(layers, fences, places) => {
                let translate = |layer: &Layer| {
                    let index = layers.iter().position(|other| other == layer)?;
                    places[index]
                };
                renderer.present(&layers, &fences, &translate);
            }
            Command::Flush(at, size) => {
                renderer.flush(at, size);
                self.answer(Answer::Done(true));
            }
            Command::Latest(at, size) => {
                let mut out = vec![0; size];
                let is_known = renderer.latest(at, &mut out);
                self.answer(Answer::Latest(is_known.then_some(out)));
            }
            Command::Newer => {
                let newer = renderer.newer();
                self.answer(Answer::Newer(newer));
            }
            Command::ReadFrame => {
                let frame = renderer.read_frame();
                self.answer(Answer::Frame(frame));
            }
        }
    }

    fn engine(&mut self, it: &Differences, work: &Work, chunk: &Chunk, queue: &Receiver<Chunk>) {
        if self.ending.load(Ordering::Relaxed) {
            if let Work::Copy(_) = work {
                self.answer(Answer::Done(true));
            }
            return;
        }
        let mirror = follow(&mut self.mirrors, it, &chunk.words);
        let mut state = state(mirror, it, &self.spaces, &self.memory);
        if let Some(draw) = work.draw(&chunk.bytes) {
            if !self.renderer.try_draw(&mut state, &draw) {
                // Often enough for a front end that goes on while this waits.
                const OFTEN: Duration = Duration::from_millis(2);
                self.look_ahead(chunk, queue);
                while !self.renderer.wait(OFTEN) {
                    self.look_ahead(chunk, queue);
                }
                let mirror = &mut self.mirrors[it.mirror];
                let mut state = self::state(mirror, it, &self.spaces, &self.memory);
                self.renderer.draw(&mut state, &draw);
            }
            return;
        }
        match work {
            Work::Draw { .. } => {}
            Work::Clear(clear) => self.renderer.clear(&mut state, clear),
            Work::Signal(at, argument) => {
                self.behind.signal(self.renderer.as_mut(), &state, *at, *argument);
            }
            Work::Copy(copy) => {
                let is_done = self.renderer.copy(&mut state, *copy);
                self.answer(Answer::Done(is_done));
            }
        }
    }

    /// Shows the renderer the draws and launches that are still in the queue, each once. Mappings are taken as they are now, and what the
    /// card or the guest writes until then is not known.
    fn look_ahead(&mut self, chunk: &Chunk, queue: &Receiver<Chunk>) {
        while self.waiting.len() < WAITING
            && let Ok(chunk) = queue.try_recv()
        {
            self.waiting.push_back(chunk);
        }
        let ahead = match &mut self.ahead {
            Some(ahead) if ahead.seen >= self.done => ahead,
            ahead => ahead.insert(Ahead {
                mirrors: self.mirrors.clone(),
                later: Later::default(),
                seen: self.done,
            }),
        };
        let chunks = std::iter::once(chunk).chain(&self.waiting);
        let all = chunks.flat_map(|chunk| chunk.commands.iter().map(move |it| (chunk, it)));
        for (chunk, command) in all.skip((ahead.seen - self.done) as usize) {
            ahead.seen += 1;
            match command {
                Command::Engine(it, work) => {
                    let mirror = follow(&mut ahead.mirrors, it, &chunk.words);
                    let mut state = state(mirror, it, &self.spaces, &self.memory);
                    if let Some(draw) = work.draw(&chunk.bytes) {
                        self.renderer.prepare(&state, Upcoming::Draw(&draw), &ahead.later);
                    } else if let Work::Signal(at, _) = work
                        && let Some(qmd) = upcoming(&state, *at, &ahead.later)
                    {
                        if let Source::Mirror { bound, .. } = &mut state.source {
                            *bound = Bound::Compute(&qmd);
                        }
                        let launch = Dispatch { qmd: &qmd };
                        self.renderer.prepare(&state, Upcoming::Launch(&launch), &ahead.later);
                    }
                }
                Command::InlineWrite(at, data) => {
                    ahead.later.write(*at, &chunk.bytes[data.clone()]);
                }
                _ => {}
            }
        }
    }
}

enum Way {
    Direct(Box<dyn Renderer>, Box<Behind>),
    Thread(Box<Thread>),
}

/// The renderer as the front end calls it. The calls are those of [`Renderer`].
///
/// One that is written after the reference rasterizer is always called directly. [`crate::gpu::Gpu::new`] can split the front end for
/// it: then this is on the back.
pub struct Queue(Way, Arc<AtomicBool>, bool, bool, Option<&'static AtomicU32>);

macro_rules! passed_on {
    ($self:ident, $renderer:ident => $direct:expr, $thread:ident => $threaded:expr) => {
        match &mut $self.0 {
            Way::Direct($renderer, _) => $direct,
            Way::Thread($thread) => $threaded,
        }
    };
}

impl Queue {
    /// Calls the renderer on the thread that the front end is on.
    #[must_use]
    pub fn direct(renderer: Box<dyn Renderer>) -> Self {
        let is_rasterizer = renderer.is_rasterizer();
        let read_downloads = renderer.read_downloads_counter();
        Self(
            Way::Direct(renderer, Box::default()),
            Arc::default(),
            is_rasterizer,
            false,
            read_downloads,
        )
    }

    /// Starts a thread for the renderer, unless [`Renderer::is_rasterizer`] is true. It ends, with all work done, when this is
    /// dropped, but for [`Queue::ending`]. One for which it is true gets a thread with [`crate::gpu::Gpu::new`].
    #[must_use]
    pub fn with_thread(
        renderer: Box<dyn Renderer>,
        physical: PhysicalMemory,
        ranges: Arc<DeviceRanges>,
    ) -> Self {
        if renderer.is_rasterizer() {
            let read_downloads = renderer.read_downloads_counter();
            return Self(
                Way::Direct(renderer, Box::default()),
                Arc::default(),
                true,
                true,
                read_downloads,
            );
        }
        let memory = Memory { physical, device: None, ranges, sparse_regions: Arc::default() };
        let ending = Arc::<AtomicBool>::default();
        let thread = Thread::new(renderer, memory, ending.clone());
        Self(Way::Thread(Box::new(thread)), ending, false, false, None)
    }

    /// Whether [`crate::gpu::Gpu::new`] may split the front end for it.
    pub(crate) const fn may_be_split(&self) -> bool {
        self.3
    }

    /// [`Renderer::view`].
    pub(crate) fn view(&self) -> Option<Arc<dyn View>> {
        match &self.0 {
            Way::Direct(renderer, _) => renderer.view(),
            Way::Thread(_) => None,
        }
    }

    /// [`Renderer::is_rasterizer`].
    #[inline]
    pub(crate) const fn is_rasterizer(&self) -> bool {
        self.2
    }

    /// The renderer when it is called directly. One that has a thread is not a rasterizer, and what only those are asked has
    /// the answer of the default bodies of [`Renderer`] then.
    #[inline]
    fn here(&mut self) -> Option<&mut dyn Renderer> {
        match &mut self.0 {
            Way::Direct(renderer, _) => Some(renderer.as_mut()),
            Way::Thread(_) => None,
        }
    }

    pub(crate) fn set_semaphores(&mut self, semaphores: Arc<Semaphores>) {
        if let Some(renderer) = self.here() {
            renderer.set_semaphores(semaphores);
        }
    }

    pub(crate) fn initialize_channel(&mut self, id: i32, state: &mut State<'_>) {
        if let Some(renderer) = self.here() {
            renderer.initialize_channel(id, state);
        }
    }

    pub(crate) fn bind_channel(&mut self, id: i32, state: &mut State<'_>) {
        if let Some(renderer) = self.here() {
            renderer.bind_channel(id, state);
        }
    }

    pub(crate) fn release_channel(&mut self, id: i32) {
        if let Some(renderer) = self.here() {
            renderer.release_channel(id);
        }
    }

    pub(crate) fn draw_indirect(&mut self, state: &mut State<'_>) {
        match self.here() {
            Some(renderer) => renderer.draw_indirect(state),
            None => log::missing("DrawIndirect"),
        }
    }

    pub(crate) fn draw_texture(&mut self, state: &mut State<'_>) {
        match self.here() {
            Some(renderer) => renderer.draw_texture(state),
            None => log::missing("DrawTexture"),
        }
    }

    pub(crate) fn dispatch_compute(&mut self, state: &mut State<'_>, qmd: &Dispatch<'_>) -> bool {
        self.here().is_some_and(|renderer| renderer.dispatch_compute(state, qmd))
    }

    pub(crate) fn reset_counter_type(&mut self, state: &mut State<'_>, query_type: QueryType) {
        passed_on!(self, renderer => renderer.reset_counter_type(state, query_type), thread => {
            if let Some(counter) = QueryKind::of(query_type) {
                thread.push(Command::ResetCounter(counter));
            }
        });
    }

    pub(crate) fn query_report(&mut self, state: &mut State<'_>, query: &GpuQuery) {
        if let Some(renderer) = self.here() {
            renderer.query_report(state, query);
        }
    }

    pub(crate) fn bind_graphics_uniform_buffer(
        &mut self,
        state: &mut State<'_>,
        stage: usize,
        index: u32,
        gpu_addr: GPUVAddr,
        size: u32,
    ) {
        if let Some(renderer) = self.here() {
            renderer.bind_graphics_uniform_buffer(state, stage, index, gpu_addr, size);
        }
    }

    pub(crate) fn disable_graphics_uniform_buffer(
        &mut self,
        state: &mut State<'_>,
        stage: usize,
        index: u32,
    ) {
        if let Some(renderer) = self.here() {
            renderer.disable_graphics_uniform_buffer(state, stage, index);
        }
    }

    pub(crate) fn signal_fence(&mut self, func: Call) {
        passed_on!(self, renderer => renderer.signal_fence(func), thread => {
            thread.push(Command::Fence(func));
        });
    }

    pub(crate) fn signal_sync_point(&mut self, func: Call) {
        passed_on!(self, renderer => renderer.signal_sync_point(func), thread => {
            thread.push(Command::Fence(func));
        });
    }

    pub(crate) fn signal_reference(&mut self) {
        if let Some(renderer) = self.here() {
            renderer.signal_reference();
        }
    }

    pub(crate) fn release_fences(&mut self, force: bool) {
        passed_on!(self, renderer => renderer.release_fences(force), thread => {
            thread.push(Command::Submit);
            thread.send();
        });
    }

    pub(crate) fn kick_pending_fences(&mut self) {
        if let Some(renderer) = self.here() {
            renderer.kick_pending_fences();
        }
    }

    pub(crate) fn has_pending_fences(&self) -> bool {
        match &self.0 {
            Way::Direct(renderer, _) => renderer.has_pending_fences(),
            Way::Thread(_) => false,
        }
    }

    pub(crate) fn set_split_active(&mut self, active: bool) {
        if let Some(renderer) = self.here() {
            renderer.set_split_active(active);
        }
    }

    pub(crate) fn flush_deferred(&mut self) {
        if let Some(renderer) = self.here() {
            renderer.flush_deferred();
        }
    }

    pub(crate) fn flush_deferred_direct_reads(&mut self, addr: DAddr, size: u64) {
        if let Some(renderer) = self.here() {
            renderer.flush_deferred_direct_reads(addr, size);
        }
    }

    pub(crate) fn flush_deferred_if_due(&mut self) {
        if let Some(renderer) = self.here() {
            renderer.flush_deferred_if_due();
        }
    }

    pub(crate) fn begin_batch(&mut self) {
        if let Some(renderer) = self.here() {
            renderer.begin_batch();
        }
    }

    pub(crate) fn end_batch(&mut self) {
        if let Some(renderer) = self.here() {
            renderer.end_batch();
        }
    }

    pub(crate) fn flush_commands(&mut self) {
        passed_on!(self, renderer => renderer.flush_commands(), thread => {
            thread.push(Command::Submit);
            thread.send();
        });
    }

    pub(crate) fn flush_region(&mut self, addr: DAddr, size: u64, which: CacheType) {
        match self.here() {
            Some(renderer) => renderer.flush_region(addr, size, which),
            None => self.flush(PAddr(addr), size),
        }
    }

    pub(crate) fn flush_query_results(&mut self, addr: DAddr, size: u64) {
        match self.here() {
            Some(renderer) => renderer.flush_query_results(addr, size),
            None => self.flush(PAddr(addr), size),
        }
    }

    pub(crate) fn finish_read(&mut self, addr: DAddr, size: u64) {
        if let Some(renderer) = self.here() {
            renderer.finish_read(addr, size);
        }
    }

    #[inline]
    pub(crate) fn has_read_downloads(&self) -> bool {
        if let Some(counter) = self.4 {
            return counter.load(Ordering::Acquire) != 0;
        }
        match &self.0 {
            Way::Direct(renderer, _) => renderer.has_read_downloads(),
            Way::Thread(_) => false,
        }
    }

    #[inline]
    pub(crate) fn read_downloads_may_cover(&self, addr: DAddr, size: u64) -> bool {
        if let Some(counter) = self.4
            && counter.load(Ordering::Acquire) == 0
        {
            return false;
        }
        self.read_downloads_may_cover_slow(addr, size)
    }

    #[cold]
    fn read_downloads_may_cover_slow(&self, addr: DAddr, size: u64) -> bool {
        match &self.0 {
            Way::Direct(renderer, _) => renderer.read_downloads_may_cover(addr, size),
            Way::Thread(_) => false,
        }
    }

    #[inline]
    pub(crate) fn is_range_cached(&self, addr: DAddr, size: usize) -> bool {
        match &self.0 {
            Way::Direct(renderer, _) => renderer.is_range_cached(addr, size),
            Way::Thread(_) => false,
        }
    }

    pub(crate) fn may_hold_images_or_reports(&mut self, addr: DAddr, size: u64) -> bool {
        self.here().is_some_and(|renderer| renderer.may_hold_images_or_reports(addr, size))
    }

    pub(crate) fn read_gpu_written_command_list(
        &mut self,
        addr: DAddr,
        out: &mut [u8],
        past_sync: bool,
        pending_tick: Option<&mut u64>,
    ) -> GpuWrittenList {
        self.here().map_or(GpuWrittenList::Unknown, |renderer| {
            renderer.read_gpu_written_command_list(addr, out, past_sync, pending_tick)
        })
    }

    pub(crate) fn gpu_written_command_list_page(&mut self, page: DAddr) -> Option<(u32, Vec<u8>)> {
        self.here()?.gpu_written_command_list_page(page)
    }

    pub(crate) fn is_gpu_tick_done(&mut self, tick: u64) -> bool {
        self.here().is_none_or(|renderer| renderer.is_gpu_tick_done(tick))
    }

    pub(crate) fn note_gpu_written_command_list_synced(&mut self, page: DAddr) {
        if let Some(renderer) = self.here() {
            renderer.note_gpu_written_command_list_synced(page);
        }
    }

    pub(crate) fn flush_gpu_written_command_list_pages(&mut self, pages: &[DAddr]) {
        if let Some(renderer) = self.here() {
            renderer.flush_gpu_written_command_list_pages(pages);
        }
    }

    pub(crate) fn must_flush_region(&mut self, addr: DAddr, size: u64, which: CacheType) -> bool {
        match self.here() {
            Some(renderer) => renderer.must_flush_region(addr, size, which),
            None => self.newer().iter().any(|range| range.start < addr + size && addr < range.end),
        }
    }

    #[inline]
    pub(crate) fn may_be_gpu_written(&mut self, addr: DAddr, size: u64) -> bool {
        self.here().is_none_or(|renderer| renderer.may_be_gpu_written(addr, size))
    }

    pub(crate) fn gpu_written_pages_bitmap(
        &mut self,
    ) -> Option<(&'static [std::sync::atomic::AtomicU64], &'static std::sync::atomic::AtomicU64)>
    {
        self.here().and_then(|renderer| renderer.gpu_written_pages_bitmap())
    }

    pub(crate) fn cached_pages_table(
        &mut self,
    ) -> Option<(
        std::sync::Arc<[std::sync::atomic::AtomicU8]>,
        std::sync::Arc<std::sync::atomic::AtomicU64>,
    )> {
        self.here().and_then(|renderer| renderer.cached_pages_table())
    }

    pub(crate) fn invalidate_region(&mut self, addr: DAddr, size: u64, which: CacheType) {
        match self.here() {
            Some(renderer) => renderer.invalidate_region(addr, size, which),
            None => self.invalidate(PAddr(addr), size),
        }
    }

    pub(crate) fn prepare_region_write(&mut self, addr: DAddr, size: u64, which: CacheType) {
        if let Some(renderer) = self.here() {
            renderer.prepare_region_write(addr, size, which);
        }
    }

    pub(crate) fn inner_invalidation(&mut self, sequences: &[(DAddr, usize)]) {
        if let Some(renderer) = self.here() {
            renderer.inner_invalidation(sequences);
        }
    }

    pub(crate) fn invalidate_inline_data(&mut self, sequences: &[(DAddr, usize)]) {
        if let Some(renderer) = self.here() {
            renderer.invalidate_inline_data(sequences);
        }
    }

    pub(crate) fn invalidate_constant_buffer_data(&mut self, sequences: &[(DAddr, usize)]) {
        if let Some(renderer) = self.here() {
            renderer.invalidate_constant_buffer_data(sequences);
        }
    }

    pub(crate) fn invalidate_gpu_cache(&mut self) {
        match self.here() {
            Some(renderer) => renderer.invalidate_gpu_cache(),
            None => log::missing("InvalidateGPUCache"),
        }
    }

    pub(crate) fn unmap_memory(&mut self, addr: DAddr, size: u64) {
        if let Some(renderer) = self.here() {
            renderer.unmap_memory(addr, size);
        }
    }

    pub(crate) fn modify_gpu_memory(
        &mut self,
        as_id: usize,
        memory: MemoryManager<'_>,
        addr: GPUVAddr,
        size: u64,
    ) {
        if let Some(renderer) = self.here() {
            renderer.modify_gpu_memory(as_id, memory, addr, size);
        }
    }

    pub(crate) fn mappings_changed(&mut self, as_id: usize, memory: MemoryManager<'_>) {
        if let Some(renderer) = self.here() {
            renderer.mappings_changed(as_id, memory);
        }
    }

    pub(crate) fn fragment_barrier(&mut self) {
        passed_on!(self, renderer => renderer.fragment_barrier(), thread => {
            thread.push(Command::WaitForIdle);
        });
    }

    pub(crate) fn tiled_cache_barrier(&mut self) {
        passed_on!(self, renderer => renderer.tiled_cache_barrier(), thread => {
            thread.push(Command::WaitForIdle);
        });
    }

    pub(crate) fn accelerate_conditional_rendering(&mut self, state: &mut State<'_>) -> bool {
        self.here().is_some_and(|renderer| renderer.accelerate_conditional_rendering(state))
    }

    pub(crate) fn accelerate_surface_copy(
        &mut self,
        state: &mut State<'_>,
        src: &Surface,
        dst: &Surface,
        config: &Config,
    ) -> bool {
        match self.here() {
            Some(renderer) => renderer.accelerate_surface_copy(state, src, dst, config),
            None => self.copy(state, Copy2d::Blit),
        }
    }

    pub(crate) fn accelerate_inline_to_memory(
        &mut self,
        state: &mut State<'_>,
        address: GPUVAddr,
        memory: &[u8],
    ) {
        if let Some(renderer) = self.here() {
            renderer.accelerate_inline_to_memory(state, address, memory);
        }
    }

    pub(crate) fn buffer_clear(
        &mut self,
        state: &mut State<'_>,
        address: GPUVAddr,
        amount: u64,
        value: u32,
    ) -> bool {
        self.here().is_some_and(|renderer| renderer.buffer_clear(state, address, amount, value))
    }

    pub(crate) fn buffer_copy(
        &mut self,
        state: &mut State<'_>,
        src: GPUVAddr,
        dst: GPUVAddr,
        amount: u64,
    ) -> bool {
        self.here().is_some_and(|renderer| renderer.buffer_copy(state, src, dst, amount))
    }

    pub(crate) fn image_to_buffer(
        &mut self,
        state: &mut State<'_>,
        copy_info: &ImageCopy,
        src: &ImageOperand,
        dst: &BufferOperand,
    ) -> bool {
        self.here().is_some_and(|renderer| renderer.image_to_buffer(state, copy_info, src, dst))
    }

    pub(crate) fn buffer_to_image(
        &mut self,
        state: &mut State<'_>,
        copy_info: &ImageCopy,
        src: &BufferOperand,
        dst: &ImageOperand,
    ) -> bool {
        self.here().is_some_and(|renderer| renderer.buffer_to_image(state, copy_info, src, dst))
    }

    pub(crate) fn uses_maxwell_gob_layout(
        &mut self,
        state: &mut State<'_>,
        address: GPUVAddr,
        size: usize,
    ) -> bool {
        self.here().is_some_and(|it| it.uses_maxwell_gob_layout(state, address, size as u64))
    }

    pub(crate) fn mark_native_layout(
        &mut self,
        state: &mut State<'_>,
        address: GPUVAddr,
        size: usize,
    ) {
        if let Some(renderer) = self.here() {
            renderer.mark_native_layout(state, address, size as u64);
        }
    }

    pub(crate) fn nx2_note_inline_qmd_grid(&mut self, device_addr: DAddr, x: u32, y: u32, z: u32) {
        if let Some(renderer) = self.here() {
            renderer.nx2_note_inline_qmd_grid(device_addr, x, y, z);
        }
    }

    pub(crate) fn nx2_release_list_slot(&mut self, slot: u32) {
        if let Some(renderer) = self.here() {
            renderer.nx2_release_list_slot(slot);
        }
    }

    pub(crate) fn nx2_snapshot_list_words(
        &mut self,
        state: &mut State<'_>,
        device_addr: DAddr,
        count: u32,
        slot: u32,
    ) {
        if let Some(renderer) = self.here() {
            renderer.nx2_snapshot_list_words(state, device_addr, count, slot);
        }
    }

    pub(crate) fn nx2_note_owed_list_word(&mut self, device_addr: DAddr, value: u32) {
        if let Some(renderer) = self.here() {
            renderer.nx2_note_owed_list_word(device_addr, value);
        }
    }

    pub(crate) fn nx2_read_list_slots(&mut self, slots: &[u32], words: &mut [u32]) {
        if let Some(renderer) = self.here() {
            renderer.nx2_read_list_slots(slots, words);
        }
    }

    /// Set by whoever turns the console off: what is not drawn yet is left out then.
    pub(crate) fn ending(&self) -> Arc<AtomicBool> {
        self.1.clone()
    }

    pub(crate) fn draw(&mut self, state: &mut State<'_>, draw: &Draw<'_>) {
        passed_on!(self, renderer => renderer.draw(state, draw), thread => {
            let Draw { kind, topology, first_instance, instances, inline_indices } = *draw;
            let indices = thread.bytes(inline_indices);
            let work = Work::Draw { kind, topology, first_instance, instances, indices };
            let command = thread.engine(state, work);
            thread.push(command);
        });
    }

    /// `Clear`. What is cleared is in the registers.
    pub(crate) fn clear(&mut self, state: &mut State<'_>, layers: u32) {
        let flags = state.registers()[crate::engines::maxwell_3d::reg_index::CLEAR_SURFACE];
        let clear = Clear { flags, layers };
        passed_on!(self, renderer => renderer.clear(state, &clear), thread => {
            let command = thread.engine(state, Work::Clear(clear));
            thread.push(command);
        });
    }

    /// Does an action on the compute launch at an address. What it reads and writes is in order with the work before it.
    pub(crate) fn signal(&mut self, state: &mut State<'_>, at: u64, argument: u32) {
        match &mut self.0 {
            Way::Direct(renderer, behind) => behind.signal(renderer.as_mut(), state, at, argument),
            Way::Thread(thread) => {
                let command = thread.engine(state, Work::Signal(at, argument));
                thread.push(command);
            }
        }
    }

    /// Puts a launch of a recording's snapshot back.
    pub(crate) fn restore(&mut self, at: u64, launch: native_qmd::State) {
        match &mut self.0 {
            Way::Direct(_, behind) => _ = behind.launches.states.insert(at, launch),
            Way::Thread(thread) => thread.push(Command::Restore(at, launch)),
        }
    }

    /// Writes a payload that can depend on what is in memory.
    pub(crate) fn release(
        &mut self,
        memory: &Memory,
        (number, space): (u32, Option<&Space>),
        payload: Payload,
    ) {
        match &mut self.0 {
            Way::Direct(renderer, behind) => {
                // That it goes nowhere is in the notes.
                let _ = behind.release(renderer.as_mut(), memory, space, &payload);
            }
            Way::Thread(thread) => {
                thread.follow_both(memory, number, space);
                thread.push(Command::Release(number, payload));
            }
        }
    }

    /// What launches and semaphores left to say since the last time.
    pub(crate) fn notes(&mut self) -> Notes {
        match &mut self.0 {
            Way::Direct(_, behind) => std::mem::take(&mut behind.notes),
            Way::Thread(thread) => {
                std::mem::take(&mut thread.notes.lock().unwrap_or_else(PoisonError::into_inner))
            }
        }
    }

    pub(crate) fn copy(&mut self, state: &mut State<'_>, copy: Copy2d) -> bool {
        passed_on!(self, renderer => renderer.copy(state, copy), thread => {
            let command = thread.engine(state, Work::Copy(copy));
            matches!(thread.ask(command), Some(Answer::Done(true)))
        })
    }

    pub(crate) fn inline_write(&mut self, at: PAddr, data: &[u8]) {
        passed_on!(self, renderer => renderer.inline_write(at, data), thread => {
            let data = thread.bytes(data);
            thread.push(Command::InlineWrite(at, data));
        });
    }

    pub(crate) fn query(&mut self, query: &Query) {
        passed_on!(self, renderer => renderer.query(query), thread => {
            thread.push(Command::Query(*query));
        });
    }

    #[cfg(test)]
    pub(crate) fn fence(&mut self, done: Call) {
        passed_on!(self, renderer => renderer.fence(done), thread => {
            thread.push(Command::Fence(done));
        });
    }

    /// Waits until the renderer was given all work so far.
    pub(crate) fn catch_up(&mut self) {
        passed_on!(self, _renderer => (), thread => _ = thread.ask(Command::CatchUp));
    }

    pub(crate) fn wait_for_idle(&mut self) {
        passed_on!(self, renderer => renderer.wait_for_idle(), thread => {
            thread.push(Command::WaitForIdle);
        });
    }

    pub(crate) fn submit(&mut self) {
        passed_on!(self, renderer => renderer.submit(), thread => {
            thread.push(Command::Submit);
            thread.send();
        });
    }

    pub(crate) fn flush(&mut self, at: PAddr, size: u64) {
        passed_on!(self, renderer => renderer.flush(at, size), thread => {
            thread.ask(Command::Flush(at, size));
        });
    }

    pub(crate) fn latest(&mut self, at: PAddr, out: &mut [u8]) -> bool {
        passed_on!(self, renderer => renderer.latest(at, out), thread => {
            let answer = thread.ask(Command::Latest(at, out.len()));
            let Some(Answer::Latest(Some(bytes))) = answer else { return false };
            out.copy_from_slice(&bytes);
            true
        })
    }

    pub(crate) fn newer(&mut self) -> Vec<Range<u64>> {
        passed_on!(self, renderer => renderer.newer(), thread => {
            // Without the thread nothing is written any more.
            match thread.ask(Command::Newer) {
                Some(Answer::Newer(newer)) => newer,
                _ => Vec::new(),
            }
        })
    }

    pub(crate) fn invalidate(&mut self, at: PAddr, size: u64) {
        passed_on!(self, renderer => renderer.invalidate(at, size), thread => {
            thread.push(Command::Invalidate(at, size));
        });
    }

    pub(crate) fn present(
        &mut self,
        layers: &[Layer],
        fences: &[Fence],
        translate: &dyn Fn(&Layer) -> Option<PAddr>,
    ) {
        passed_on!(self, renderer => renderer.present(layers, fences, translate), thread => {
            let places = layers.iter().map(translate).collect();
            thread.push(Command::Present(layers.to_vec(), fences.to_vec(), places));
            thread.send();
        });
    }

    /// The last picture shown, read back.
    pub fn read_frame(&mut self) -> Option<Frame> {
        passed_on!(self, renderer => renderer.read_frame(), thread => {
            match thread.ask(Command::ReadFrame) {
                Some(Answer::Frame(frame)) => frame,
                _ => None,
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use nx2_types::PAGE_SIZE;

    use super::*;
    use crate::engines::maxwell_3d::reg_index;
    use crate::renderer::ShaderStage;
    use crate::state::GROUPS;

    const STAGES: [ShaderStage; 4] =
        [ShaderStage::Vertex, ShaderStage::Geometry, ShaderStage::Fragment, ShaderStage::Compute];

    /// Writes down all that a call can see. It takes what changed only sometimes, as a renderer may.
    struct Looks {
        seen: Arc<Mutex<Vec<String>>>,
        calls: u32,
        /// Draws, and those that were shown before they came.
        drawn: Vec<String>,
        prepared: Vec<String>,
        waits: u32,
    }

    /// The registers, constant buffers and root tables.
    fn hash(state: &dyn EngineState) -> u64 {
        let mut hash = 0_u64;
        let mut add = |value: u64| {
            hash = (hash.rotate_left(9) ^ value).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        };
        state.registers().iter().for_each(|&word| add(word.into()));
        for stage in STAGES {
            for slot in 0..SLOTS as u32 {
                let (at, size) = state.constant_buffer(stage, slot).unwrap_or((GpuVa(0), 0));
                add(at.0 << 20 ^ u64::from(size));
            }
        }
        for table in 0..8 {
            add(u64::from(state.root_table(table).is_some()));
            state.root_table(table).into_iter().flatten().for_each(|&word| add(word.into()));
        }
        hash
    }

    impl Looks {
        fn note(&mut self, text: String) {
            self.seen.lock().unwrap().push(text);
        }

        fn state(&mut self, state: &mut dyn EngineState) -> String {
            self.calls += 1;
            let mut hash = hash(state);
            let mut add = |value: u64| {
                hash = (hash.rotate_left(9) ^ value).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            };
            for page in 0..64 {
                let at = GpuVa(page * PAGE_SIZE + page * 8);
                let (place, left) = state.translate(at).unwrap_or_default();
                add(place.0 << 20 ^ left);
                add(state.gap(at) << 8 | u64::from(state.page_kind(at)));
            }
            let dirty =
                if self.calls.is_multiple_of(3) { state.dirty() } else { state.take_dirty() };
            format!("{hash:x} {dirty:?} {:?}", state.mappings())
        }
    }

    impl Renderer for Looks {
        fn draw(&mut self, state: &mut dyn EngineState, draw: &Draw<'_>) {
            self.drawn.push(format!("{draw:?} {:x}", hash(state)));
            let state = self.state(state);
            self.note(format!("{draw:?} {state}"));
        }
        fn try_draw(&mut self, state: &mut dyn EngineState, draw: &Draw<'_>) -> bool {
            let DrawKind::Array { first, .. } = draw.kind else { unreachable!("all are arrays") };
            if first % 97 == 0 {
                // The front end goes on.
                std::thread::sleep(Duration::from_millis(5));
                return false;
            }
            self.draw(state, draw);
            true
        }
        fn wait(&mut self, _: Duration) -> bool {
            self.waits += 1;
            self.waits.is_multiple_of(3)
        }
        fn prepare(&mut self, state: &dyn EngineState, what: Upcoming<'_>, _: &Later) {
            if let Upcoming::Draw(draw) = what {
                self.prepared.push(format!("{draw:?} {:x}", hash(state)));
            }
        }
        fn clear(&mut self, state: &mut dyn EngineState, clear: &Clear) {
            let state = self.state(state);
            self.note(format!("{clear:?} {state}"));
        }
        fn dispatch(&mut self, state: &mut dyn EngineState, dispatch: &Dispatch<'_>) {
            let state = self.state(state);
            self.note(format!("{dispatch:?} {state}"));
        }
        fn copy(&mut self, state: &mut dyn EngineState, copy: Copy2d) -> bool {
            let state = self.state(state);
            self.note(format!("{copy:?} {state}"));
            self.calls.is_multiple_of(2)
        }
        fn inline_write(&mut self, at: PAddr, data: &[u8]) {
            self.note(format!("{at:?} {data:?}"));
        }
        fn query(&mut self, query: &Query) {
            self.note(format!("{query:?}"));
        }
        fn reset_counter(&mut self, counter: QueryKind) {
            self.note(format!("reset {counter:?}"));
        }
        fn fence(&mut self, done: Call) {
            self.note("fence".into());
            done();
        }
        fn wait_for_idle(&mut self) {
            self.note("idle".into());
        }
        fn submit(&mut self) {
            self.note("submit".into());
        }
        fn flush(&mut self, at: PAddr, size: u64) {
            self.note(format!("flush {at:?} {size}"));
        }
        fn latest(&mut self, at: PAddr, out: &mut [u8]) -> bool {
            self.note(format!("latest {at:?} {}", out.len()));
            // Launches are in memory.
            if out.len() == 256 {
                return false;
            }
            out.fill(at.0 as u8);
            at.0 & 0x100 == 0
        }
        fn newer(&mut self) -> Vec<Range<u64>> {
            self.note("newer".into());
            vec![0..1, 2..3 + u64::from(self.calls)]
        }
        fn invalidate(&mut self, at: PAddr, size: u64) {
            self.note(format!("invalidate {at:?} {size}"));
        }
        fn present(
            &mut self,
            layers: &[Layer],
            fences: &[Fence],
            translate: &dyn Fn(&Layer) -> Option<PAddr>,
        ) {
            let places: Vec<_> = layers.iter().map(translate).collect();
            self.note(format!("{layers:?} {fences:?} {places:?}"));
        }
        fn read_frame(&mut self) -> Option<Frame> {
            Some(Frame { width: self.calls, height: 1, rgba: vec![1, 2, 3] })
        }
    }

    impl Drop for Looks {
        /// Each draw that was shown came as it was shown, in their order.
        fn drop(&mut self) {
            let mut drawn = self.drawn.iter();
            for prepared in &self.prepared {
                assert!(drawn.any(|drawn| drawn == prepared), "{prepared}");
            }
            self.seen.lock().unwrap().push(format!("prepared: {}", !self.prepared.is_empty()));
        }
    }

    struct Random(u64);

    impl Random {
        fn next(&mut self, below: u64) -> u64 {
            self.0 = self.0.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(0x1405_7b7e_f767_814f);
            (self.0 >> 33) % below
        }
    }

    /// What the front end has for an engine.
    struct Engine {
        registers: Vec<u32>,
        constants: Box<Constants>,
        tables: Option<Box<RootTables>>,
        dirty: Dirty,
    }

    /// Does random calls, and gives what the renderer saw and what it answered.
    fn run(
        make: impl FnOnce(Box<dyn Renderer>, PhysicalMemory) -> Queue,
        seed: u64,
    ) -> Vec<String> {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let physical = PhysicalMemory::new(1 << 20);
        let mut words = Random(5);
        for launch in 0..(1 << 20) / 256 {
            let mut qmd: Descriptor = std::array::from_fn(|_| words.next(1 << 32) as u32);
            (qmd[18], qmd[4]) = (qmd[18] & !0xff | 0x30, (words.next(2) as u32) << 14);
            if words.next(3) != 0 {
                qmd[16] = 0;
            }
            let bytes: Vec<u8> = qmd.iter().flat_map(|word| word.to_le_bytes()).collect();
            physical.copy_in(PAddr(launch * 256), &bytes);
        }
        let looks = Looks {
            seen: seen.clone(),
            calls: 0,
            drawn: Vec::new(),
            prepared: Vec::new(),
            waits: 0,
        };
        let mut queue = make(Box::new(looks), physical.clone());
        let mut memory = Memory::new(physical);
        let mut random = Random(seed);
        let mut spaces: Vec<Space> = (0..3).map(|_| Space::default()).collect();
        let mut engines: Vec<_> = (0..4)
            .map(|index| Engine {
                registers: vec![0; METHODS],
                constants: Box::default(),
                tables: (index == 1).then(|| Box::new([[0; 64]; 8])),
                dirty: Dirty::ALL,
            })
            .collect();
        let mut answers = Vec::new();
        for step in 0..3000 {
            let engine = &mut engines[random.next(4) as usize];
            for _ in 0..random.next(6) {
                let at = random.next(METHODS as u64) as usize;
                engine.registers[at] = random.next(3) as u32;
                engine.dirty = engine.dirty | Dirty(1 << random.next(10));
            }
            if random.next(3) == 0 {
                let (address, size) = (random.next(1 << 40), random.next(0x1_0000) as u32);
                let place = [random.next(GROUPS as u64), random.next(SLOTS as u64)];
                engine.constants[place[0] as usize].const_buffers[place[1] as usize] =
                    ConstBufferInfo { address, size, enabled: random.next(4) != 0 };
            }
            if random.next(4) == 0 {
                let table = engine.tables.get_or_insert_with(|| Box::new([[0; 64]; 8]));
                table[random.next(8) as usize][random.next(64) as usize] = random.next(9) as u32;
            }
            let number = random.next(3) as usize;
            // Now and then there is another space with the same number, and one with more changes than are remembered.
            let changes = match random.next(400) {
                0 => {
                    spaces[number] = Space::default();
                    3
                }
                1 => REMEMBERED_AND_MORE,
                it => it % 4,
            };
            let device = memory.device.get_or_insert_default();
            for _ in 0..changes {
                let space = if random.next(5) == 0 { &mut *device } else { &mut spaces[number] };
                let at = GpuVa(random.next(64) * PAGE_SIZE);
                let size = random.next(5) * PAGE_SIZE;
                match random.next(12) {
                    0 => space.unmap(at, size),
                    1 => space.map_sparse(at, size),
                    2 => space.set_kind(at, size, random.next(4) as u8),
                    3 => space.map_syncpoints(at),
                    _ => space.map(at, random.next(64) * PAGE_SIZE, size, random.next(2) as u8),
                }
            }
            let is_compute = random.next(4) == 0;
            // What a clear takes. The queue reads it out of the registers.
            engine.registers[reg_index::CLEAR_SURFACE] = step;
            let source = Source::Mirror {
                registers: &engine.registers,
                dirty: &mut engine.dirty,
                bound: if is_compute { Bound::None } else { Bound::Threed(&engine.constants) },
                root_tables: engine.tables.as_deref(),
            };
            let space = (number != 2 || step % 2 == 0).then_some(&spaces[number]);
            let mut state = State::new(
                source,
                GpuMemory { number: number as u32, space, memory: &memory, caching: None },
            );
            let at = PAddr(random.next(1 << 12));
            match random.next(20) {
                _ if is_compute => {
                    let at = random.next(64 * PAGE_SIZE / 256) * 256;
                    queue.signal(&mut state, at, [2, 3, 7, 12, 5][random.next(5) as usize]);
                }
                10 | 11 => {
                    let payload = Payload {
                        at: random.next(64 * PAGE_SIZE),
                        value: random.next(1 << 40),
                        size: 1 << random.next(3),
                        reduction: (random.next(2) == 0)
                            .then(|| (random.next(8) as u32, step % 2 == 0)),
                        who: "a test",
                    };
                    queue.release(&memory, (number as u32, space), payload);
                }
                0 => queue.clear(&mut state, 1),
                1 => answers.push(format!("{}", queue.copy(&mut state, Copy2d::Blit))),
                2 => {
                    let mut out = [9; 5];
                    let is_known = queue.latest(at, &mut out);
                    answers.push(format!("{is_known} {:?}", is_known.then_some(out)));
                }
                3 => queue.flush(at, 7),
                4 => queue.invalidate(at, 9),
                5 => queue.inline_write(at, &step.to_le_bytes()[..random.next(5) as usize]),
                6 => queue.wait_for_idle(),
                7 => queue.reset_counter_type(&mut state, QueryType::ZPassPixelCount64),
                8 => {
                    let (done, wait) = channel();
                    queue.fence(Box::new(move || done.send(step).unwrap()));
                    queue.submit();
                    assert_eq!(wait.recv(), Ok(step));
                }
                9 => answers.push(format!("{:?}", queue.read_frame())),
                12 => answers.push(format!("{:?}", queue.newer())),
                _ => {
                    let inline_indices = &step.to_le_bytes()[..random.next(5) as usize];
                    let kind = DrawKind::Array { first: step, count: 3 };
                    let (topology, first_instance, instances) = (1, 2, 3);
                    let draw = Draw { kind, topology, first_instance, instances, inline_indices };
                    queue.draw(&mut state, &draw);
                }
            }
        }
        let (done, wait) = channel();
        queue.fence(Box::new(move || done.send(()).unwrap()));
        queue.submit();
        wait.recv().unwrap();
        let notes = queue.notes();
        assert!(notes.counts.dispatches > 20 && notes.unknown.len() > 20, "{:?}", notes.counts);
        answers.push(format!("{notes:?}"));
        drop(queue);
        answers.append(&mut seen.lock().unwrap());
        answers
    }

    /// More than a space remembers.
    const REMEMBERED_AND_MORE: u64 = 1 << 16;

    #[test]
    fn a_renderer_on_its_own_thread_sees_what_one_without_sees() {
        let mut prepared = false;
        for seed in 0..4 {
            let mut direct = run(|renderer, _| Queue::direct(renderer), seed);
            let with_thread = |renderer, physical: PhysicalMemory| {
                let ranges = Memory::new(physical.clone()).ranges;
                Queue::with_thread(renderer, physical, ranges)
            };
            let mut threaded = run(with_thread, seed);
            assert_eq!(direct.pop().unwrap(), "prepared: false");
            prepared |= threaded.pop().unwrap() == "prepared: true";
            assert_eq!(direct.len(), threaded.len());
            for (index, (direct, threaded)) in direct.iter().zip(&threaded).enumerate() {
                assert_eq!(direct, threaded, "seed {seed}, call {index}");
            }
        }
        // How often depends on how fast the two threads are.
        assert!(prepared, "no draw was shown before it came");
    }

    #[test]
    fn nothing_is_drawn_any_more_once_it_ends_and_nobody_waits() {
        let (seen, physical) = (Arc::new(Mutex::new(Vec::new())), PhysicalMemory::new(1 << 20));
        let looks = Looks {
            seen: seen.clone(),
            calls: 0,
            drawn: Vec::new(),
            prepared: Vec::new(),
            waits: 0,
        };
        let memory = Memory::new(physical.clone());
        let mut queue = Queue::with_thread(Box::new(looks), physical, memory.ranges.clone());
        let (registers, constants) = (vec![0; METHODS], Box::<Constants>::default());
        let mut dirty = Dirty::ALL;
        let source = Source::Mirror {
            registers: &registers,
            dirty: &mut dirty,
            bound: Bound::Threed(&constants),
            root_tables: None,
        };
        let gpu_memory = GpuMemory { number: 0, space: None, memory: &memory, caching: None };
        let mut state = State::new(source, gpu_memory);
        queue.clear(&mut state, 1);
        queue.flush(PAddr(0), 1);
        let before = seen.lock().unwrap().len();
        assert!(before >= 2);
        queue.ending().store(true, Ordering::Relaxed);
        queue.clear(&mut state, 1);
        assert!(queue.copy(&mut state, Copy2d::Blit));
        drop(queue);
        let seen = seen.lock().unwrap();
        assert_eq!(seen[before..], ["prepared: false"]);
    }
}
