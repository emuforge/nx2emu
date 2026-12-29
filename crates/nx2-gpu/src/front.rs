//! The front end for a console that runs: the port of the services on one side, and a renderer on the other. One thread
//! has the channels. A renderer that is written after the reference draws on another one ([`crate::split`]).

use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};
#[cfg(target_os = "linux")]
use std::num::NonZeroU64;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, SendError, Sender, channel};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use nx2_mem::PhysicalMemory;
use nx2_types::{COUNTER_HZ, Clock, Fence, GpuVa, PAddr, Table};

use crate::cache_types::CacheType;
use crate::counters::Counters;
use crate::device_ranges::DeviceRanges;
use crate::dma_pusher::CommandList;
use crate::gpu::{Channel, Gpu, Hold, Shared, Work};
use crate::gpu_timestamp::{AmpereAnchor, GpuClock, read_gpu_timestamp};
#[cfg(target_os = "linux")]
use crate::log;
use crate::memory_manager::{Mapping, MemoryManager};
use crate::nx2::Semaphores;
use crate::port::{GpuPort, Layer, MapFlags, Present, SpaceId, SpaceKind, SubmitError, Syncpoints};
use crate::present_pacer::{Display, PresentPacer};
use crate::queued::Queue;
use crate::renderer::Renderer;
use crate::space::{Memory, Space};
use crate::sparse_regions::SparseRegions;

/// How long the thread waits until it looks again at a value in memory: nobody says when the game changes it.
const LOOK_AGAIN: Duration = Duration::from_micros(300);
/// The same with a renderer that is written after the reference's, whose fences are only found to be reached when it is asked:
/// often for a while after something was done, and then less often (gpu_thread.cpp).
const POLL_FAST: Duration = Duration::from_micros(20);
const POLL_SLOW: Duration = Duration::from_micros(150);
/// The same for a thread that the back half of the graphics work wakes ([`crate::split`]): only for what the game writes.
const POLL_FOR_GAME: Duration = Duration::from_micros(150);
const POLLS_FAST_FOR: Duration = Duration::from_micros(500);
/// `PendingPollPeriod` and `WordCheckPeriod` (gpu_thread.cpp:133-173): hardware-poll CPU-released
/// semaphore words every 2 us inside 20 us bursts for up to 500 us before falling back to 150 us sleep.
const PENDING_POLL_PERIOD: Duration = Duration::from_micros(20);
const WORD_CHECK_PERIOD: Duration = Duration::from_micros(2);

type Call = Box<dyn FnOnce() + Send>;
type OnRefresh = Arc<dyn Fn(u64) + Send + Sync>;

/// What the thread is asked to do, in this order. A list that waits does not hold up what comes behind it.
enum Job {
    Create(u32, SpaceId),
    Change(u32, Mapping),
    /// `Nx2SparseTile`: a device address, a size, the memory for it, and `publish`.
    Tile(u64, u64, Vec<(PAddr, u64)>, bool),
    /// The end of a range of device addresses, for the work of a space.
    Release(u32, u64, u64),
    Destroy(u32),
    Open(u32, u32, Arc<AtomicU64>),
    Close(u32),
    Submit(Work),
    After(u32, Call),
    Present(Present),
    Report(Sender<String>),
    /// Something that is waited for may be there ([`Semaphores::wake`]).
    Wake,
    /// To have the thread look at [`FrontEnd::ending`].
    End,
}

/// Calls a function at each refresh of the display.
#[derive(Default)]
pub struct Refresh(Mutex<Option<OnRefresh>>);

impl Refresh {
    /// Takes another function, or none.
    pub fn set(&self, f: Option<OnRefresh>, clock: Arc<dyn Clock>, display: Arc<Display>) {
        // The thread of the one before ends when nothing has its function any more.
        let mut refresh = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        *refresh = f;
        let Some(f) = &*refresh else { return };
        let f = Arc::downgrade(f);
        let refresh = std::thread::Builder::new().name("refresh".to_owned());
        let thread = refresh.spawn(move || {
            let mut last = display.refresh_before(Instant::now());
            loop {
                last = display.refresh_after(last);
                std::thread::sleep(last.saturating_duration_since(Instant::now()));
                let Some(f) = f.upgrade() else { return };
                f(clock.ticks());
            }
        });
        thread.expect("the system can start a thread");
    }
}

/// A channel, for whoever hands in lists.
struct Opened {
    space: SpaceId,
    /// How often it stopped and went on.
    suspensions: Arc<AtomicU64>,
}

/// Which names are there, for answers that do not wait for the thread.
struct Names {
    table: Table<SpaceKind>,
    spaces: HashMap<SpaceId, u32>,
    channels: HashMap<u32, Opened>,
    /// The last number of a space, a channel or a submission.
    last: u32,
    /// The mappings as they are at this call. Those of the thread come behind the lists that were handed in before.
    mapped: HashMap<u32, Space>,
    /// The words of lists are copied out of this when they are handed in.
    memory: Memory,
}

impl Names {
    fn new(memory: Memory) -> Self {
        Self {
            table: Table::default(),
            spaces: HashMap::new(),
            channels: HashMap::new(),
            last: 0,
            mapped: HashMap::new(),
            memory,
        }
    }

    fn next(&mut self) -> u32 {
        self.last += 1;
        self.last
    }
}

/// The graphics processor for the services. Dropping it ends its thread and waits for that: what waits is not begun any
/// more, but a program that the renderer compiles is done first.
pub struct FrontEnd {
    ending: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
    jobs: Sender<Job>,
    names: Mutex<Names>,
    semaphores: Arc<Semaphores>,
    counters: Arc<dyn Syncpoints>,
    sparse_regions: Arc<SparseRegions>,
    device_ranges: Arc<DeviceRanges>,
    clock: Arc<dyn Clock>,
    gpu_clock: GpuClock,
    ampere_anchor: Arc<AtomicU64>,
    refresh: Refresh,
    display: Arc<Display>,
}

impl FrontEnd {
    /// Starts the thread. The renderer has the same `sparse_regions` and `device_ranges`.
    #[must_use]
    pub fn new(
        clock: Arc<dyn Clock>,
        physical: PhysicalMemory,
        renderer: Box<dyn Renderer>,
        sparse_regions: Arc<SparseRegions>,
        device_ranges: Arc<DeviceRanges>,
    ) -> Self {
        device_ranges.attach_physical(physical.clone());
        let counters: Arc<dyn Syncpoints> = Arc::new(Counters::default());
        let renderer = Queue::with_thread(renderer, physical.clone(), device_ranges.clone());
        let memory = || Memory {
            physical: physical.clone(),
            device: None,
            ranges: device_ranges.clone(),
            sparse_regions: sparse_regions.clone(),
        };
        let (names, memory) = (Names::new(memory()), memory());
        let display = Arc::<Display>::default();
        let gpu_clock = GpuClock::Standard;
        let ampere_anchor = Arc::new(AtomicU64::new(0));
        let worker = Worker {
            gpu: Gpu::new(memory, counters.clone(), renderer),
            moved: Instant::now(),
            clock: clock.clone(),
            gpu_clock,
            ampere_anchor: ampere_anchor.clone(),
            spaces: HashMap::new(),
            closed: BTreeSet::new(),
            submitted: 0,
            afters: Vec::new(),
            presents: VecDeque::new(),
            shown: 0,
            said: HashSet::new(),
            display: display.clone(),
            pacer: PresentPacer::default(),
            due: None,
            released: None,
        };
        let ending = worker.gpu.shared.ending.clone();
        let semaphores = worker.gpu.shared.semaphores.clone();
        let (jobs, work) = channel();
        let wake = Mutex::new(jobs.clone());
        semaphores.set_waker(Arc::new(move || {
            // Without the thread nobody waits.
            let _ = wake.lock().unwrap_or_else(PoisonError::into_inner).send(Job::Wake);
        }));
        let thread = std::thread::Builder::new()
            .name("graphics".to_owned())
            .spawn(move || worker.run(&work))
            .expect("the system can start a thread");
        Self {
            ending,
            thread: Some(thread),
            jobs,
            names: Mutex::new(names),
            semaphores,
            counters,
            sparse_regions,
            device_ranges,
            clock,
            gpu_clock,
            ampere_anchor,
            refresh: Refresh::default(),
            display,
        }
    }

    fn names(&self) -> MutexGuard<'_, Names> {
        self.names.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn send(&self, job: Job) {
        // Without the thread nothing is done any more, and nobody is left waiting.
        match self.jobs.send(job) {
            Err(SendError(Job::After(_, f))) => f(),
            Err(SendError(Job::Present(present))) => (present.released)(),
            _ => {}
        }
    }

    fn change(&self, space: SpaceId, mapping: Mapping) {
        let mut names = self.names();
        if let Some(number) = names.spaces.get(&space).copied() {
            if let Some(space) = names.mapped.get_mut(&number) {
                mapping.apply(space);
            }
            // The lock is held, so that lists of other threads come behind this for both.
            self.send(Job::Change(number, mapping));
        }
    }

    /// What was done, what was not understood, and what channels wait for.
    #[must_use]
    pub fn report(&self) -> String {
        let (send, report) = channel();
        self.send(Job::Report(send));
        report.recv().unwrap_or_else(|_| "the front end's thread has ended".into())
    }
}

impl Drop for FrontEnd {
    fn drop(&mut self) {
        self.ending.store(true, Ordering::Relaxed);
        self.send(Job::End);
        // A function that the thread itself calls can have been the last with this.
        let other = |thread: &JoinHandle<()>| thread.thread().id() != std::thread::current().id();
        if let Some(thread) = self.thread.take().filter(other) {
            // A panic there was printed.
            let _ = thread.join();
        }
    }
}

impl GpuPort for FrontEnd {
    fn syncpoints(&self) -> Arc<dyn Syncpoints> {
        self.counters.clone()
    }
    fn sparse_regions(&self) -> Arc<SparseRegions> {
        self.sparse_regions.clone()
    }
    fn device_ranges(&self) -> Arc<DeviceRanges> {
        self.device_ranges.clone()
    }
    fn create_space(&self, _bits: u32) -> SpaceId {
        let mut names = self.names();
        let (id, number) = (names.table.insert(SpaceKind), names.next());
        names.spaces.insert(id, number);
        names.mapped.insert(number, Space::default());
        self.send(Job::Create(number, id));
        id
    }
    fn destroy_space(&self, space: SpaceId) {
        let mut names = self.names();
        names.table.remove(space);
        if let Some(number) = names.spaces.remove(&space) {
            names.mapped.remove(&number);
            self.send(Job::Destroy(number));
        }
    }
    fn map(&self, space: SpaceId, at: GpuVa, physical: PAddr, size: u64, flags: MapFlags) {
        let mapping = match flags.sparse {
            true => Mapping::MapSparse { at: at.0, size },
            false => Mapping::Map { at: at.0, target: physical.0, size, kind: flags.kind },
        };
        self.change(space, mapping);
    }
    fn unmap(&self, space: SpaceId, at: GpuVa, size: u64, sparse: bool) {
        let mapping = match sparse {
            true => Mapping::MapSparse { at: at.0, size },
            false => Mapping::Unmap { at: at.0, size },
        };
        self.change(space, mapping);
    }
    fn remap_tile(
        &self,
        _space: SpaceId,
        device: u64,
        size: u64,
        pieces: Vec<(PAddr, u64)>,
        publish: bool,
    ) {
        self.send(Job::Tile(device, size, pieces, publish));
    }
    fn release_range(&self, space: SpaceId, device: u64, size: u64) {
        // No space has the number 0, so that nothing is waited for when this one is gone. The caches are told in any case.
        let number = self.names().spaces.get(&space).copied().unwrap_or(0);
        self.send(Job::Release(number, device, size));
    }
    fn map_syncpoints(&self, space: SpaceId, at: GpuVa) {
        self.change(space, Mapping::Syncpoints { at: at.0 });
    }
    fn set_kind(&self, space: SpaceId, at: GpuVa, size: u64, kind: u8) {
        self.change(space, Mapping::Kind { at: at.0, size, kind });
    }
    fn after(&self, space: SpaceId, f: Call) {
        let number = self.names().spaces.get(&space).copied();
        match number {
            Some(number) => self.send(Job::After(number, f)),
            None => f(),
        }
    }
    fn open_channel(&self, space: SpaceId) -> u32 {
        let mut names = self.names();
        let channel = names.next();
        let suspensions = Arc::<AtomicU64>::default();
        names.channels.insert(channel, Opened { space, suspensions: suspensions.clone() });
        // One without a space takes no work.
        if let Some(&number) = names.spaces.get(&space) {
            self.send(Job::Open(channel, number, suspensions));
        }
        channel
    }
    fn close_channel(&self, channel: u32) {
        if self.names().channels.remove(&channel).is_some() {
            self.send(Job::Close(channel));
        }
    }
    fn submit(
        &self,
        channel: u32,
        entries: &[u64],
        wait: &[Fence],
        raise: &[(u32, u32)],
    ) -> Result<(), SubmitError> {
        let names = self.names();
        let opened = names.channels.get(&channel).ok_or(SubmitError::NoChannel)?;
        let number = names.spaces.get(&opened.space).ok_or(SubmitError::NoSpace)?;
        // Before the copy.
        let suspensions = opened.suspensions.load(Ordering::Acquire);
        let memory = MemoryManager { space: names.mapped.get(number), memory: &names.memory };
        let mut list = CommandList::submitted(memory, entries, suspensions);
        (list.wait, list.raise) = (wait.to_vec(), raise.to_vec());
        self.send(Job::Submit(Work { channel, list }));
        Ok(())
    }
    fn semaphore_region(&self, start: GpuVa, is_there: bool) {
        match is_there {
            true => self.semaphores.add_semaphore_region(start.0),
            false => self.semaphores.remove_semaphore_region(start.0),
        }
    }
    fn on_channel_error(&self, _: u32, _: Call) {
        // What is not allowed is logged, and the channel goes on.
    }
    fn time(&self) -> u64 {
        let ticks = self.clock.ticks();
        let now_ns = ticks * (1_000_000_000 / COUNTER_HZ);
        let anchor = AmpereAnchor { bits: self.ampere_anchor.load(Ordering::Acquire) };
        read_gpu_timestamp(now_ns, ticks, true, self.gpu_clock, anchor)
    }
    fn present(&self, present: Present) {
        self.send(Job::Present(present));
    }
    fn display(&self) -> Arc<Display> {
        self.display.clone()
    }
    fn on_refresh(&self, f: Option<OnRefresh>) {
        self.refresh.set(f, self.clock.clone(), self.display.clone());
    }
}

/// What waits for the work of a space.
struct After {
    space: u32,
    /// The last submission that it is behind.
    last: u64,
    then: Then,
}

enum Then {
    Call(Call),
    /// A range of device addresses goes: where it is, and its size.
    Release(u64, u64),
    /// The space goes.
    Destroy,
}

/// `DeviceMemoryManager::Unmap`: the caches over the range are invalidated while its memory is still there. What they hold
/// of memory by other addresses stays.
fn unmap_device(shared: &mut Shared, device: u64, size: u64) {
    shared.snapshot_copier.wait_all();
    // A renderer with a thread of its own still has work that sees the memory.
    shared.catch_up();
    // Another one keeps what it has by places in memory, and these are none.
    if shared.renderer.is_rasterizer() {
        shared.renderer.invalidate_region(device, size, CacheType::ALL);
    }
    shared.memory.ranges.unmap(device, size);
}

/// `RemapSparseTile`. Unmapping first keeps the reverse map right and invalidates the caches over the tile, whose contents
/// are now what the game's memory holds there.
fn remap_tile(
    shared: &mut Shared,
    device: u64,
    size: u64,
    pieces: Vec<(PAddr, u64)>,
    publish: bool,
) {
    if publish {
        shared.renderer.flush_region(device, size, CacheType::TEXTURE_CACHE);
    }
    unmap_device(shared, device, size);
    let mut at = device;
    for (memory, length) in pieces {
        shared.memory.ranges.map(at, memory, length);
        at += length;
    }
}

struct Worker {
    gpu: Gpu,
    /// When a channel last did something, or a job came while one was held (`last_progress`).
    moved: Instant,
    clock: Arc<dyn Clock>,
    gpu_clock: GpuClock,
    ampere_anchor: Arc<AtomicU64>,
    spaces: HashMap<SpaceId, u32>,
    closed: BTreeSet<i32>,
    submitted: u64,
    afters: Vec<After>,
    presents: VecDeque<Present>,
    shown: u64,
    /// What was logged.
    said: HashSet<String>,
    display: Arc<Display>,
    pacer: PresentPacer,
    /// When the next picture is shown, once it is ready.
    due: Option<Instant>,
    /// For the picture that is there.
    released: Option<Call>,
}

impl Worker {
    fn has_held(&self) -> bool {
        self.gpu.channels.values().any(|channel| channel.hold.is_some())
    }

    /// `wake.Arm()` + `ResumePending` (`gpu_thread.cpp:114-123`): arms semaphore wakes, polls
    /// completed fences, resumes any suspended channels whose wait condition is now met, and
    /// recovers the front QMD table if the back is caught up.
    fn resume_pending(&mut self) -> bool {
        self.gpu.shared.semaphores.hear();
        self.gpu.shared.look_at_fences();
        let resumed = self.gpu.run_pending();
        if let Some(split) = &mut self.gpu.shared.split {
            split.maybe_take_over();
        }
        resumed
    }

    fn handle_job(&mut self, job: Job) {
        if let Some(split) = &mut self.gpu.shared.split {
            split.maybe_take_over();
        }
        if matches!(job, Job::Wake) {
            self.gpu.shared.semaphores.hear();
        } else {
            self.gpu.shared.break_fast_draw();
        }
        let submitted = self.take(job);
        // With each job, too: while they come one after another there is no timeout.
        self.gpu.shared.look_at_fences();
        if self.gpu.run_channel_first(submitted) {
            self.moved = Instant::now();
        }
    }

    fn run(mut self, jobs: &Receiver<Job>) {
        nx2_types::affinity::pin_gpu_front();
        // The waits below are short, and the default timer slack adds up to 50 us (gpu_thread.cpp:70-71).
        #[cfg(target_os = "linux")]
        if self.gpu.shared.renderer.is_rasterizer()
            && let Err(error) = rustix::thread::set_current_timer_slack(NonZeroU64::new(1))
        {
            log::error(format_args!("The timer slack of the graphics thread stays: {error}"));
        }
        let mut last_was_timeout = false;
        let mut last_flush_req: Option<Instant> = None;
        loop {
            if self.gpu.shared.ending.load(Ordering::Relaxed) {
                break;
            }
            if self.has_held() {
                // The upstream reference `gpu_thread.cpp:114-125`: resume suspended channels BEFORE popping a new
                // job so a lower-numbered producer channel cannot overtake a woken waiter (such as
                // an `ACQUIRE_EQUAL` waiter whose prior step just landed).
                let resumed = self.resume_pending();
                if resumed {
                    if last_was_timeout && let Some(split) = &mut self.gpu.shared.split {
                        split.waits.add("(found by looking)", self.moved.elapsed());
                    }
                    self.moved = Instant::now();
                    last_was_timeout = false;
                    last_flush_req = None;
                }
                if self.gpu.shared.ending.load(Ordering::Relaxed) {
                    break;
                }
                self.settle();
                while self.show() {}
                match jobs.try_recv() {
                    Ok(job) => {
                        self.moved = Instant::now();
                        last_was_timeout = false;
                        last_flush_req = None;
                        self.handle_job(job);
                        if self.gpu.shared.ending.load(Ordering::Relaxed) {
                            break;
                        }
                        self.settle();
                        while self.show() {}
                        continue;
                    }
                    Err(std::sync::mpsc::TryRecvError::Disconnected) => break,
                    Err(std::sync::mpsc::TryRecvError::Empty) => {}
                }
                if !self.has_held() {
                    last_flush_req = None;
                    continue;
                }
                if let Some(split) = self.gpu.shared.split.as_deref_mut() {
                    let mut needs_publish = false;
                    let mut needs_gpu_flush = false;
                    for channel in self.gpu.channels.values() {
                        if matches!(channel.hold, Some(Hold::List { .. })) {
                            needs_publish = true;
                            if split.ring.ran(split.ring.position()) {
                                needs_gpu_flush = true;
                                break;
                            }
                        } else if matches!(channel.hold, Some(Hold::Memory { .. }))
                            && channel.front.is_coming
                        {
                            needs_publish = true;
                            if split.ring.ran(channel.front.coming_position) {
                                needs_gpu_flush = true;
                                break;
                            }
                        }
                    }
                    if needs_publish && !last_was_timeout {
                        split.ring.publish();
                    }
                    // Request a render flush once the back has reached the awaited entry, with a
                    // 250 us retry cooldown so we neither spam 1,500+ flushes/s nor deadlock if
                    // a flush races ahead of the back posting its packet to GPURender.
                    if needs_gpu_flush
                        && last_flush_req.is_none_or(|t| t.elapsed() >= Duration::from_micros(250))
                    {
                        last_flush_req = Some(Instant::now());
                        if !split.view.request_render_flush() {
                            split.ring.request_flush();
                        }
                    }
                }
                let after = self.look_again().unwrap_or(POLL_SLOW);
                let start = Instant::now();
                self.gpu.shared.split.iter().for_each(|split| split.ring.set_sleeping(true));
                let job = self.wait_job_or_word(jobs, after);
                self.woke_up(start.elapsed());
                match job {
                    Ok(job) => {
                        // A suspended channel may have been satisfied just before `job` arrived
                        // (e.g. a submit raced ahead of `Job::Wake` in `jobs`): resume held
                        // channels FIRST before taking the new job.
                        if self.resume_pending() {
                            self.moved = Instant::now();
                            if self.gpu.shared.ending.load(Ordering::Relaxed) {
                                break;
                            }
                            self.settle();
                            while self.show() {}
                        }
                        self.moved = Instant::now();
                        last_was_timeout = false;
                        last_flush_req = None;
                        self.handle_job(job);
                    }
                    Err(RecvTimeoutError::Timeout) => {
                        last_was_timeout = true;
                        continue;
                    }
                    Err(RecvTimeoutError::Disconnected) => break,
                }
            } else {
                last_was_timeout = false;
                last_flush_req = None;
                let look_again = self.look_again();
                let start = Instant::now();
                self.gpu.shared.split.iter().for_each(|split| split.ring.set_sleeping(true));
                let job = match look_again {
                    Some(after) => jobs.recv_timeout(after),
                    None => jobs.recv().map_err(|_| RecvTimeoutError::Disconnected),
                };
                self.woke_up(start.elapsed());
                match job {
                    Ok(job) => self.handle_job(job),
                    Err(RecvTimeoutError::Timeout) => {
                        self.gpu.shared.look_at_fences();
                        if self.gpu.run() {
                            self.moved = Instant::now();
                        }
                    }
                    Err(RecvTimeoutError::Disconnected) => break,
                }
            }
            if self.gpu.shared.ending.load(Ordering::Relaxed) {
                break;
            }
            self.settle();
            while self.show() {}
        }
        if std::env::var("NX2EMU_GPU_PROFILE")
            .is_ok_and(|value| !value.is_empty() && !value.starts_with('0'))
        {
            self.gpu.shared.catch_up();
            crate::perf_counters::flush_now();
            eprintln!("GPU split report:\n{}", self.report());
        }
        // Whoever waits for an image gets it back.
        self.released.into_iter().for_each(|released| released());
        self.presents.into_iter().for_each(|present| (present.released)());
    }

    /// `Nx2PendingWake` + `WordStored` polling (gpu_thread.cpp:133-173): while a channel waits for
    /// a CPU-released semaphore word or direct GPU command-list copy tick within the first 500 us
    /// since progress, poll every 2 us (checking for incoming jobs without blocking) before
    /// falling back to OS sleep.
    fn wait_job_or_word(
        &self,
        jobs: &Receiver<Job>,
        after: Duration,
    ) -> Result<Job, RecvTimeoutError> {
        let prof = crate::perf_counters::enabled();
        if prof {
            crate::perf_counters::FRONT.poll_enter.inc();
            crate::perf_counters::maybe_flush();
        }
        if self.gpu.shared.semaphores.any_latched() {
            return Err(RecvTimeoutError::Timeout);
        }
        let has_pending_ticks = self.gpu.channels.values().any(|channel| {
            matches!(channel.hold, Some(Hold::List { .. })) && channel.front.list.is_none()
        });
        let can_fast_poll = self.gpu.shared.split.is_some()
            && (self.gpu.shared.semaphores.has_waiters() || has_pending_ticks)
            && self.moved.elapsed() < POLLS_FAST_FOR;
        if !can_fast_poll {
            return jobs.recv_timeout(after);
        }
        if prof {
            crate::perf_counters::FRONT.fast_poll_enter.inc();
        }
        let mut now = Instant::now();
        let poll_end =
            (now + PENDING_POLL_PERIOD).min(self.moved + POLLS_FAST_FOR).min(now + after);
        let device_memory = self.gpu.shared.memory.device_memory();
        let split = self.gpu.shared.split.as_deref();
        loop {
            match jobs.try_recv() {
                Ok(job) => {
                    if prof {
                        crate::perf_counters::FRONT.woke_job.inc();
                    }
                    return Ok(job);
                }
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    return Err(RecvTimeoutError::Disconnected);
                }
                Err(std::sync::mpsc::TryRecvError::Empty) => {}
            }
            if self.gpu.shared.semaphores.word_stored(&device_memory) {
                if prof {
                    crate::perf_counters::FRONT.woke_word.inc();
                }
                return Err(RecvTimeoutError::Timeout);
            }
            if has_pending_ticks && let Some(split) = split {
                for channel in self.gpu.channels.values() {
                    if let Some(Hold::List { tick }) = channel.hold
                        && channel.front.list.is_none()
                    {
                        self.gpu.shared.semaphores.wait_for_gpu_tick(tick);
                        match split.view.gpu_tick_status(tick) {
                            Some((true, _)) | None => {
                                if prof {
                                    crate::perf_counters::FRONT.woke_tick.inc();
                                }
                                return Err(RecvTimeoutError::Timeout);
                            }
                            Some((false, false)) => {
                                if !split.view.request_render_flush() {
                                    split.ring.request_flush();
                                }
                            }
                            Some((false, true)) => {}
                        }
                    }
                }
            }
            let step_end = (now + WORD_CHECK_PERIOD).min(poll_end);
            loop {
                if prof {
                    crate::perf_counters::FRONT.spin_iters.add(16);
                }
                for _ in 0..16 {
                    match jobs.try_recv() {
                        Ok(job) => {
                            if prof {
                                crate::perf_counters::FRONT.woke_job.inc();
                            }
                            return Ok(job);
                        }
                        Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                            return Err(RecvTimeoutError::Disconnected);
                        }
                        Err(std::sync::mpsc::TryRecvError::Empty) => std::hint::spin_loop(),
                    }
                }
                now = Instant::now();
                if now >= step_end {
                    break;
                }
            }
            if now >= poll_end {
                if prof {
                    crate::perf_counters::FRONT.poll_timeout.inc();
                }
                return Err(RecvTimeoutError::Timeout);
            }
        }
    }

    /// Counts the sleep before, by what the channels wait for.
    fn woke_up(&mut self, time: Duration) {
        let Some(split) = &mut self.gpu.shared.split else { return };
        split.ring.set_sleeping(false);
        let channels = self.gpu.channels.values();
        let holds = || channels.clone().filter_map(|channel| Some((channel.hold?, &channel.front)));
        let list = holds().find(|(hold, _)| matches!(hold, Hold::List { .. }));
        let mut values = holds().filter(|(hold, _)| matches!(hold, Hold::Memory { .. })).peekable();
        let what = if let Some((_, front)) = list {
            if crate::perf_counters::enabled() {
                crate::perf_counters::WAITS.front_list_us.add(time.as_micros() as u64);
            }
            front.why
        } else if values.peek().is_some() {
            match values.any(|(_, front)| front.is_coming) {
                true => {
                    if crate::perf_counters::enabled() {
                        crate::perf_counters::WAITS.front_val_draws_us.add(time.as_micros() as u64);
                    }
                    "a value that the draws release"
                }
                false => {
                    if crate::perf_counters::enabled() {
                        crate::perf_counters::WAITS.front_val_game_us.add(time.as_micros() as u64);
                    }
                    "a value of the game"
                }
            }
        } else if holds().next().is_some() {
            if crate::perf_counters::enabled() {
                crate::perf_counters::WAITS.front_syncpoint_us.add(time.as_micros() as u64);
            }
            "a syncpoint"
        } else if !self.presents.is_empty() {
            if crate::perf_counters::enabled() {
                crate::perf_counters::WAITS.front_picture_us.add(time.as_micros() as u64);
            }
            "a picture"
        } else {
            if crate::perf_counters::enabled() {
                crate::perf_counters::WAITS.front_work_us.add(time.as_micros() as u64);
            }
            "work"
        };
        split.waits.add(what, time);
    }

    /// When to go on without a job, if at all.
    fn look_again(&self) -> Option<Duration> {
        let renderer = &self.gpu.shared.renderer;
        let is_held = !self.presents.is_empty()
            || self.gpu.channels.values().any(|channel| channel.hold.is_some());
        if !is_held && !renderer.has_pending_fences() {
            return None;
        }
        // Only the time is waited for.
        if let Some(due) = self.due
            && !renderer.has_pending_fences()
            && self.gpu.channels.values().all(|channel| channel.hold.is_none())
        {
            return Some(due.saturating_duration_since(Instant::now()));
        }
        let is_split = self.gpu.shared.split.is_some();
        // The back wakes this thread for them.
        let is_woken = |channel: &Channel| match channel.hold {
            None => true,
            Some(Hold::List { .. }) => channel.front.list.is_some(),
            Some(Hold::Memory { .. }) => channel.front.is_coming,
            Some(Hold::Syncpoint { .. }) => false,
        };
        let has_pending_ticks = self.gpu.channels.values().any(|channel| {
            matches!(channel.hold, Some(Hold::List { .. })) && channel.front.list.is_none()
        });
        Some(match renderer.is_rasterizer() || is_split {
            true if is_split && self.gpu.channels.values().all(is_woken) => POLL_SLOW,
            true if is_split && has_pending_ticks && self.moved.elapsed() < POLLS_FAST_FOR => {
                POLL_FAST
            }
            true if is_split && self.moved.elapsed() < POLLS_FAST_FOR => POLL_FOR_GAME,
            true if self.moved.elapsed() < POLLS_FAST_FOR => POLL_FAST,
            true => POLL_SLOW,
            false => LOOK_AGAIN,
        })
    }

    fn take(&mut self, job: Job) -> Option<i32> {
        let last = self.submitted;
        let shared = &mut self.gpu.shared;
        match job {
            Job::Create(number, id) => {
                self.gpu.add_space(number);
                self.spaces.insert(id, number);
            }
            Job::Change(number, mapping) => {
                // The space is there: it goes behind all that was asked for it.
                let _ = shared.change_space(number, mapping);
            }
            Job::Tile(device, size, pieces, publish) => {
                shared.with_caches(move |shared| remap_tile(shared, device, size, pieces, publish));
            }
            Job::Release(space, device, size) => {
                self.afters.push(After { space, last, then: Then::Release(device, size) });
            }
            Job::Destroy(space) => {
                self.spaces.retain(|_, number| *number != space);
                self.afters.push(After { space, last, then: Then::Destroy });
            }
            Job::Open(channel, space, suspensions) => {
                self.gpu.open_with(channel.cast_signed(), space, suspensions);
            }
            Job::Close(channel) => _ = self.closed.insert(channel.cast_signed()),
            Job::Submit(mut work) => {
                let channel = work.channel.cast_signed();
                self.submitted += 1;
                work.list.number = self.submitted;
                self.gpu.queue(work);
                return Some(channel);
            }
            Job::After(space, f) => {
                self.afters.push(After { space, last, then: Then::Call(f) });
            }
            Job::Present(present) => self.presents.push_back(present),
            Job::Report(to) => {
                shared.catch_up();
                _ = to.send(self.report());
            }
            Job::Wake | Job::End => {}
        }
        None
    }

    /// Does what waited for lists that are done now.
    fn settle(&mut self) {
        let gpu = &mut self.gpu;
        let ready =
            |after: &mut After| gpu.oldest(after.space).is_none_or(|oldest| oldest > after.last);
        let ready: Vec<_> = self.afters.extract_if(.., ready).collect();
        for After { space, then, .. } in ready {
            gpu.shared.break_fast_draw();
            match then {
                Then::Call(f) => gpu.shared.signal_fence(f),
                Then::Release(device, size) => gpu.shared.with_caches(move |shared| {
                    unmap_device(shared, device, size);
                    shared.memory.ranges.free(device, size);
                }),
                Then::Destroy => gpu.remove_space(space),
            }
        }
        gpu.shared.submit();
        self.closed.retain(|&id| {
            let busy = gpu.channels.get(&id).is_some_and(|channel| channel.waiting() > 0);
            if !busy {
                gpu.close(id);
            }
            busy
        });
        let Shared { unknown, missing, .. } = &gpu.shared;
        if unknown.len() + missing.len() > self.said.len() {
            let unknown = unknown.keys().map(|what| ("not understood", what));
            for (how, what) in unknown.chain(missing.keys().map(|what| ("not done yet", what))) {
                if self.said.insert(format!("{how}: {what}")) {
                    eprintln!("graphics, {how}: {what}");
                }
            }
        }
    }

    /// Shows the next picture when it is ready and its time has come (`PaceToVblank`, and `Nx2PresentReleaseQueue` for the
    /// buffer). A picture is free again when the next one is there, as on the console. the upstream reference frees it at its own deadline.
    fn show(&mut self) -> bool {
        let shared = &mut self.gpu.shared;
        let reached = |fence: &Fence| fence.reached(shared.syncpoints.value(fence.id));
        let ready = |present: &Present| present.fences.iter().all(reached);
        let Some(present) = self.presents.front().filter(|present| ready(present)) else {
            return false;
        };
        let now = Instant::now();
        let due = *self.due.get_or_insert_with(|| {
            let refresh = self.display.refresh_before(now);
            // A picture that is late is shown now.
            self.pacer.advance(now, present.interval, refresh).deadline.max(now)
        });
        if now < due {
            return false;
        }
        self.due = None;
        let Some(present) = self.presents.pop_front() else { return false };
        // The game gets the time when it was due, and not when this thread came to it.
        let late = now.duration_since(due).as_nanos() * u128::from(COUNTER_HZ) / 1_000_000_000;
        let shown = self.clock.ticks().saturating_sub(late as u64);
        let present_ns = shown * (1_000_000_000 / COUNTER_HZ);
        self.ampere_anchor
            .store(AmpereAnchor::at(present_ns, self.gpu_clock).bits, Ordering::Release);
        let translate = |layer: &Layer| {
            let space = shared.spaces.get(self.spaces.get(&layer.space)?)?;
            shared.memory.find(space, layer.address)?.0
        };
        let places = present.layers.iter().map(translate).collect();
        self.shown += 1;
        let Present { layers, fences, shown: tell, released, .. } = present;
        let released = self.released.replace(released);
        shared.present(layers, fences, places, move || {
            tell(shown);
            if let Some(released) = released {
                released();
            }
        });
        true
    }

    fn report(&self) -> String {
        let shared = &self.gpu.shared;
        let mut text = format!("{} pictures, {}", self.shown, shared.counts);
        for (title, all) in [("not understood", &shared.unknown), ("not done yet", &shared.missing)]
        {
            for (what, count) in all {
                text += &format!("\n{title}, {count} times: {what}");
            }
        }
        for (id, channel) in &self.gpu.channels {
            if let Some(hold) = channel.hold {
                text += &format!("\nchannel {id} {hold}, {} submits left", channel.waiting());
            }
        }
        if let Some(split) = &shared.split {
            text += &format!("\nthe front slept for:{}", split.waits);
            text += &format!("\nthe back slept:{}", split.back_waits);
        }
        if let Some(present) = self.presents.front() {
            text += &format!("\n{} pictures wait for {:?}", self.presents.len(), present.fences);
        }
        text
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::null::NullRenderer;

    struct Still;
    impl Clock for Still {
        fn ticks(&self) -> u64 {
            5
        }
        fn unix_seconds(&self) -> i64 {
            0
        }
    }

    const LISTS: u64 = 0x1_0000;
    const VALUES: u64 = 0x2_0000;
    const PAGE: u64 = 0x8_0000;

    /// Memory at physical address 0 is at [`LISTS`] for the lists, and what is from 0x1000 on at [`VALUES`].
    fn machine() -> (FrontEnd, PhysicalMemory, SpaceId, u32) {
        let memory = PhysicalMemory::new(0x10000);
        let clock = Arc::new(Still);
        let renderer = NullRenderer::new(memory.clone(), drop).with_clock(clock.clone());
        let ranges = Arc::new(DeviceRanges::new(memory.size()));
        let gpu = FrontEnd::new(clock, memory.clone(), Box::new(renderer), Arc::default(), ranges);
        let space = gpu.create_space(40);
        gpu.map(space, GpuVa(LISTS), PAddr(0), 0x1000, MapFlags::default());
        gpu.map(space, GpuVa(VALUES), PAddr(0x1000), 0x1000, MapFlags::default());
        let channel = gpu.open_channel(space);
        (gpu, memory, space, channel)
    }

    /// Writes a list, and gives its entry.
    fn put(memory: &PhysicalMemory, at: u64, words: &[u32]) -> u64 {
        for (n, word) in words.iter().enumerate() {
            memory.write(PAddr(at + n as u64 * 4), *word);
        }
        (words.len() as u64) << 42 | (LISTS + at)
    }

    fn after(gpu: &FrontEnd, space: SpaceId) -> Receiver<()> {
        let (send, heard) = channel();
        gpu.after(space, Box::new(move || send.send(()).unwrap()));
        heard
    }
    fn wait(heard: &Receiver<()>) {
        heard.recv_timeout(Duration::from_secs(10)).expect("it comes");
    }

    const fn increasing(subchannel: u32, method: u32, count: u32) -> u32 {
        1 << 29 | count << 16 | subchannel << 13 | method
    }
    /// The channel's own semaphore: writes a value of one word, or waits until it is reached.
    fn semaphore(at: u64, value: u32, how: u32) -> [u32; 5] {
        [increasing(0, 4, 4), 0, at as u32, value, how]
    }
    const RELEASE: u32 = 2 | 1 << 24;
    const REACHED: u32 = 4;

    #[test]
    fn semaphores_of_all_engines_are_released_and_nothing_else_is_written() {
        let (gpu, memory, space, channel) = machine();
        let at = |n: u32| VALUES as u32 + n * 0x10;
        for word in 0..0x40 {
            memory.write(PAddr(0x1000 + word * 4), u32::MAX);
        }
        let head = |method, count| increasing(0, method, count);
        let mut words = vec![head(0, 1), 0xc797, increasing(4, 0, 1), 0xc7b5];
        // Drawing: one word, with the time, to address 0, and the result of a query.
        words.extend([head(0x6c0, 4), 0, at(0), 7, 1 << 28]);
        words.extend([head(0x6c0, 4), 0, at(1), 8, 0]);
        words.extend([head(0x6c0, 4), 0, 0, 9, 1 << 28]);
        words.extend([head(0x6c0, 4), 0, at(2), 9, 1 << 28 | 2 << 23 | 2]);
        // A copy that only says when it is done, and a channel's own semaphore, which has one word even when more are asked for.
        words.extend([increasing(4, 0x90, 3), 0, at(3), 10, increasing(4, 0xc0, 1), 1 << 3]);
        words.extend([head(0x17, 5), at(4), 0, 11, 12, 1 << 24 | 1]);
        let (first, second) = words.split_at(6);
        // A header and its data can be in two lists.
        let entries = [put(&memory, 0, first), 0, put(&memory, 0x800, second)];
        let syncpoints = gpu.syncpoints();
        let id = syncpoints.allocate().unwrap();
        gpu.submit(channel, &entries, &[], &[(id, 2)]).unwrap();
        wait(&after(&gpu, space));
        let read = |n: u64| -> [u32; 4] {
            std::array::from_fn(|word| memory.read(PAddr(0x1000 + n * 0x10 + word as u64 * 4)))
        };
        const NO: u32 = u32::MAX;
        assert_eq!([read(0), read(1)], [[7, NO, NO, NO], [8, 0, 160, 0]]);
        assert_eq!([read(2), read(3)], [[1, NO, NO, NO], [10, NO, NO, NO]]);
        assert_eq!([read(4), read(5)], [[11, NO, NO, NO], [NO; 4]]);
        assert_eq!(syncpoints.value(id), 2);
        assert!(gpu.report().contains("1 times: a 3D semaphore writes to address 0"));
    }

    #[test]
    fn a_channel_waits_for_its_value_and_others_go_on() {
        let (gpu, memory, space, first) = machine();
        let second = gpu.open_channel(space);
        // Until the value has reached 5; then 1 is written beside it.
        let entries = [
            put(&memory, 0, &semaphore(VALUES, 5, REACHED)),
            put(&memory, 0x100, &semaphore(VALUES + 4, 1, RELEASE)),
        ];
        let syncpoints = gpu.syncpoints();
        let id = syncpoints.allocate().unwrap();
        gpu.submit(first, &entries, &[], &[(id, 1)]).unwrap();
        let done = after(&gpu, space);
        // The other channel waits for a fence that is there, and does not wait for the first.
        let entry = put(&memory, 0x200, &semaphore(VALUES + 8, 2, RELEASE));
        gpu.submit(second, &[entry], &[Fence { id, value: 0 }], &[]).unwrap();
        let start = Instant::now();
        while memory.read::<u32>(PAddr(0x1008)) != 2 {
            assert!(start.elapsed() < Duration::from_secs(10));
            std::thread::yield_now();
        }
        assert_eq!((memory.read::<u32>(PAddr(0x1004)), syncpoints.value(id)), (0, 0));
        assert!(done.try_recv().is_err());
        assert!(gpu.report().contains("waits for the value at 0x20000 >= 0x5"));
        memory.write(PAddr(0x1000), 6u32);
        wait(&done);
        assert_eq!((memory.read::<u32>(PAddr(0x1004)), syncpoints.value(id)), (1, 1));
    }

    #[test]
    fn a_region_shows_other_memory_at_the_same_addresses() {
        let (gpu, memory, space, channel) = machine();
        let ranges = gpu.device_ranges();
        let device = ranges.allocate(0x2_0000).expect("there is room");
        gpu.map(space, GpuVa(PAGE), PAddr(device), 0x2_0000, MapFlags::default());
        let places = [Some(0x2000), None, Some(0x3000)];
        for (n, place) in (0..).zip(places) {
            let pieces = place.map(|place| (PAddr(place), 0x1000));
            gpu.remap_tile(space, device + 0x1000, 0x1000, pieces.into_iter().collect(), false);
            let list = semaphore(PAGE + 0x1000, n + 1, RELEASE);
            let entry = put(&memory, u64::from(n) * 0x100, &list);
            gpu.submit(channel, &[entry], &[], &[]).unwrap();
            wait(&after(&gpu, space));
        }
        // What was written while nothing was there is lost.
        let read = |at| memory.read::<u32>(PAddr(at));
        assert_eq!([read(0x2000), read(0x3000)], [1, 3]);
        gpu.release_range(space, device, 0x2_0000);
        wait(&after(&gpu, space));
        assert!(ranges.is_unbacked(device, 0x2_0000));
        assert_eq!(ranges.allocate(0x2_0000), Some(device));
    }

    #[test]
    fn a_list_starts_at_its_fence_and_can_be_written_until_then() {
        let (gpu, memory, space, channel) = machine();
        let syncpoints = gpu.syncpoints();
        let id = syncpoints.allocate().unwrap();
        gpu.map_syncpoints(space, GpuVa(PAGE));
        let entry = put(&memory, 0, &semaphore(VALUES, 1, RELEASE));
        gpu.submit(channel, &[entry], &[Fence { id, value: 1 }], &[(id, 1)]).unwrap();
        // The next one waits at the page of syncpoint values.
        let page = PAGE + u64::from(id) * 4;
        let next = [semaphore(page, 3, REACHED), semaphore(VALUES + 4, 3, RELEASE)].concat();
        gpu.submit(channel, &[put(&memory, 0x100, &next)], &[], &[]).unwrap();
        let done = after(&gpu, space);
        assert!(gpu.report().contains(&format!("waits for syncpoint {id} at 1, 2 submits left")));
        put(&memory, 0, &semaphore(VALUES, 2, RELEASE));
        syncpoints.increment(id);
        while syncpoints.value(id) != 2 {
            std::thread::yield_now();
        }
        assert!(gpu.report().contains(&format!("waits for the value at {page:#x}")));
        assert!(done.try_recv().is_err());
        syncpoints.increment(id);
        wait(&done);
        assert_eq!([0x1000, 0x1004].map(|at| memory.read::<u32>(PAddr(at))), [2, 3]);
    }

    #[test]
    fn mappings_change_behind_the_lists_before_them() {
        let (gpu, memory, space, channel) = machine();
        let entry = put(&memory, 0, &semaphore(VALUES, 1, RELEASE));
        gpu.submit(channel, &[entry], &[], &[]).unwrap();
        gpu.map(space, GpuVa(VALUES), PAddr(0x2000), 0x1000, MapFlags::default());
        gpu.submit(channel, &[entry], &[], &[]).unwrap();
        gpu.unmap(space, GpuVa(VALUES), 0x1000, false);
        gpu.close_channel(channel);
        gpu.destroy_space(space);
        assert_eq!(gpu.submit(channel, &[entry], &[], &[]), Err(SubmitError::NoChannel));
        let other = gpu.create_space(40);
        assert_ne!(other, space);
        assert!(!gpu.report().contains("not understood"));
        assert_eq!([0x1000, 0x2000].map(|at| memory.read::<u32>(PAddr(at))), [1, 1]);
        // A space that is gone keeps nobody waiting.
        wait(&after(&gpu, space));
        let channel = gpu.open_channel(other);
        gpu.destroy_space(other);
        assert_eq!(gpu.submit(channel, &[entry], &[], &[]), Err(SubmitError::NoSpace));
    }

    #[test]
    fn an_image_comes_back_when_the_next_one_is_there() {
        let (gpu, _, _, _) = machine();
        let syncpoints = gpu.syncpoints();
        let id = syncpoints.allocate().unwrap();
        let (send, heard) = channel();
        for number in 0..3u32 {
            let (shown, released) = (send.clone(), send.clone());
            gpu.present(Present {
                layers: Vec::new(),
                fences: vec![Fence { id, value: number.min(1) }],
                interval: Duration::from_millis(16),
                released: Box::new(move || released.send((number, "released")).unwrap_or(())),
                shown: Box::new(move |_| shown.send((number, "shown")).unwrap_or(())),
            });
        }
        let next = || heard.recv_timeout(Duration::from_secs(10)).expect("it comes");
        assert_eq!(next(), (0, "shown"));
        assert!(heard.recv_timeout(Duration::from_millis(50)).is_err());
        syncpoints.increment(id);
        let order: [_; 4] = std::array::from_fn(|_| next());
        assert_eq!(order, [(1, "shown"), (0, "released"), (2, "shown"), (1, "released")]);
        drop(gpu);
        assert_eq!(next(), (2, "released"));
    }

    #[test]
    fn a_picture_comes_its_own_interval_after_the_last() {
        let (gpu, _, _, _) = machine();
        let (send, heard) = channel();
        let intervals = [0, 80, 0, 160].map(Duration::from_millis);
        for interval in intervals {
            let send = send.clone();
            gpu.present(Present {
                layers: Vec::new(),
                fences: Vec::new(),
                interval,
                released: Box::new(|| {}),
                shown: Box::new(move |_| send.send(Instant::now()).unwrap()),
            });
        }
        let next = || heard.recv_timeout(Duration::from_secs(10)).expect("it comes");
        let shown = intervals.map(|_| next());
        // The pictures' times count from the refresh before the first one.
        let least = Duration::from_nanos(16_666_666);
        assert!(shown[1] - shown[0] >= intervals[1] - least, "{shown:?}");
        assert!(shown[2] - shown[1] < intervals[1] - least, "{shown:?}");
        assert!(shown[3] - shown[1] >= intervals[3] - least, "{shown:?}");
    }

    #[test]
    fn turning_it_off_waits_for_the_thread_and_not_for_the_lists() {
        let (gpu, memory, _, channel) = machine();
        let entries = [
            put(&memory, 0, &semaphore(VALUES, 5, REACHED)),
            put(&memory, 0x100, &semaphore(VALUES + 4, 1, RELEASE)),
        ];
        gpu.submit(channel, &entries, &[], &[]).unwrap();
        let syncpoints = gpu.syncpoints();
        drop(gpu);
        assert_eq!(Arc::strong_count(&syncpoints), 1, "the thread has the others");
        assert_eq!(memory.read::<u32>(PAddr(0x1004)), 0);
    }

    #[test]
    fn suspended_high_channel_resumes_before_low_channel_submit_overwrites_acquire_equal() {
        let (gpu, memory, space, low_channel) = machine();
        let high_channel = gpu.open_channel(space);
        assert!(high_channel > low_channel);
        const EQUAL: u32 = crate::nx2::ACQUIRE_EQUAL;

        for round in 0..10u32 {
            let wait_val = round * 2 + 1;
            let next_val = wait_val + 1;
            // High channel waits on ACQUIRE_EQUAL(wait_val), then signals VALUES + 4 = wait_val.
            let high_words =
                [semaphore(VALUES, wait_val, EQUAL), semaphore(VALUES + 4, wait_val, RELEASE)]
                    .concat();
            let high_entry = put(&memory, 0, &high_words);
            gpu.submit(high_channel, &[high_entry], &[], &[]).unwrap();

            // Wait until high_channel is suspended on ACQUIRE_EQUAL(wait_val).
            let expected = format!("waits for the value at 0x20000 == {wait_val:#x}");
            let start = Instant::now();
            while !gpu.report().contains(&expected) {
                assert!(start.elapsed() < Duration::from_secs(10));
                std::thread::yield_now();
            }

            // Satisfy ACQUIRE_EQUAL(wait_val) and immediately submit a low-channel list that
            // overwrites VALUES with next_val. Because Worker resumes suspended channels BEFORE
            // taking the new low_channel submit, high_channel always observes wait_val before
            // low_channel advances VALUES to next_val.
            let low_words = semaphore(VALUES, next_val, RELEASE);
            let low_entry = put(&memory, 0x200, &low_words);
            memory.write(PAddr(0x1000), wait_val);
            gpu.submit(low_channel, &[low_entry], &[], &[]).unwrap();

            wait(&after(&gpu, space));
            assert_eq!(memory.read::<u32>(PAddr(0x1000)), next_val);
            assert_eq!(memory.read::<u32>(PAddr(0x1004)), wait_val);
        }
    }
}
