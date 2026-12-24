//! Runs command lists: channels and their waits, the registers of the engines, and what the engines write to memory
//! themselves. Draws, clears, compute launches and copies go to a [`Renderer`].

use std::collections::{BTreeMap, VecDeque};
use std::fmt;
use std::ops::{AddAssign, Range, Sub};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::channel;

use nx2_types::{Fence, GpuVa};

use crate::behind::{self, Patch, Payload};
use crate::classes::{Class, METHODS};
use crate::counters::Counters;
use crate::mme::{self, CODE_WORDS, DATA_WORDS};
use crate::port::{SYNCPOINTS, Syncpoints};
use crate::pushbuffer::{Entry, Method, Parser, Step};
use crate::qmd;
use crate::queued::Queue;
use crate::renderer::{Clear, Copy2d, Dirty, Draw, DrawKind, IndexFormat, QueryKind};
use crate::space::{Memory, SYNCPOINT_PAGE, Space};
use crate::state::{Bound, Constants, GROUPS, RootTables, SLOTS, State, groups};
use crate::trace::{Submit, words};

/// Who writes the semaphores of the channel's own methods.
const HOST: &str = "a channel's semaphore";
/// Where macros can start.
const STARTS: usize = 0x80;
/// Methods below this one are the channel's own, whatever a subchannel is bound to.
const HOST_METHODS: u16 = 0x40;
/// Methods from here on are macros.
const MACROS: u16 = 0xe00;
/// What the host class and the copy class call their reductions, as the numbers of the other classes.
const HOST_REDUCTIONS: [u32; 8] = [1, 2, 7, 5, 6, 0, 3, 4];

macro_rules! counts {
    ($($(#[$doc:meta])* $name:ident $text:literal),* $(,)?) => {
        /// How much was done.
        #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
        pub struct Counts {
            /// Methods of each class, in the order of [`Class::ALL`]. What macros send is not in it.
            pub methods: [u64; Class::ALL.len()],
            $($(#[$doc])* pub $name: u64),*
        }
        impl AddAssign for Counts {
            fn add_assign(&mut self, by: Self) {
                for (to, by) in self.methods.iter_mut().zip(by.methods) { *to += by; }
                $(self.$name += by.$name;)*
            }
        }
        impl Sub for Counts {
            type Output = Self;
            fn sub(mut self, by: Self) -> Self {
                for (to, by) in self.methods.iter_mut().zip(by.methods) { *to -= by; }
                $(self.$name -= by.$name;)*
                self
            }
        }
        impl fmt::Display for Counts {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                let mut first = true;
                let mut put = |f: &mut fmt::Formatter<'_>, text: &str, count: u64| {
                    if count == 0 { return Ok(()); }
                    let comma = if std::mem::take(&mut first) { "" } else { ", " };
                    write!(f, "{comma}{count} {text}")
                };
                $(put(f, $text, self.$name)?;)*
                for (class, count) in Class::ALL.iter().zip(self.methods) {
                    put(f, &format!("methods {class:?}"), count)?;
                }
                Ok(())
            }
        }
    };
}

counts! {
    /// Submits that began to run.
    submits "submits",
    /// GPFIFO entries.
    entries "entries",
    /// Words of command lists.
    words "words",
    /// How often lists were fetched together.
    fetches "fetches",
    /// Entries that go on with a method that began in the one before.
    carried "carried methods",
    /// Of those, entries that are not behind the one before in memory.
    carried_apart "carried methods apart",
    /// Macros that were called.
    macros "macro calls",
    /// Methods that macros sent.
    macro_methods "macro methods",
    /// Draws, each instance that the list goes round for as one.
    draws "draws",
    /// Of those, draws that only repeat the one before for the next instance.
    repeats "of them next instances",
    /// Of the draws, those with mesh shaders.
    meshes "of them mesh",
    /// Of the draws and clears, those that a condition in memory decides on.
    conditional "conditional",
    /// Of the draws and clears, those that are switched off.
    off "switched off",
    /// Draws without vertices.
    hollow "draws without vertices",
    /// Clears.
    clears "clears",
    /// Compute launches that have work.
    dispatches "dispatches",
    /// Compute launches whose size is zero.
    empty "empty launches",
    /// Copies of the copy class.
    copies "copies",
    /// Of those, copies that were done.
    linear "of them done",
    /// Blits of the 2D class.
    blits "blits",
    /// Uploads out of a command list.
    uploads "uploads",
    /// Semaphores that were waited for.
    acquires "acquires",
    /// Of those, the ones that stopped the channel.
    holds "of them held",
    /// Semaphores that were written, and other reports.
    releases "releases",
    /// Syncpoints that went up.
    increments "syncpoint increments",
}

/// What stops a channel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Hold {
    /// A value in memory: how it is compared, with what, and whether both have 64 bits.
    Memory {
        /// The graphics address.
        at: u64,
        /// The comparison, as `SEM_EXECUTE` numbers it.
        how: u32,
        /// What the value is compared with.
        payload: u64,
        /// Both have 64 bits.
        wide: bool,
    },
    /// A syncpoint has to reach a value.
    Syncpoint {
        /// Which one.
        id: u32,
        /// The value.
        value: u32,
    },
}

impl fmt::Display for Hold {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Memory { at, how, payload, .. } => {
                let how = ["==", "", ">=", ">= (around)", "&", "nor"][*how as usize];
                write!(f, "waits for the value at {at:#x} {how} {payload:#x}")
            }
            Self::Syncpoint { id, value } => write!(f, "waits for syncpoint {id} at {value}"),
        }
    }
}

/// Programs of the macro engine, and where they start.
struct Macros {
    code: Vec<u32>,
    /// The word of the code that is loaded next.
    next: usize,
    starts: Vec<u32>,
    /// The compute class uses the 3D class's programs, or starts, until it loads its own.
    own_code: bool,
    own_starts: bool,
}

impl Default for Macros {
    fn default() -> Self {
        let (code, starts) = (vec![0; CODE_WORDS], vec![0; STARTS]);
        Self { code, next: 0, starts, own_code: false, own_starts: false }
    }
}

/// Command lists of a console that runs. Their words are in memory.
#[derive(Default)]
pub(crate) struct Work {
    pub channel: u32,
    pub entries: Vec<u64>,
    /// They start when all of these are reached.
    pub wait: Vec<Fence>,
    /// Syncpoints that go up once they are done, and by how much.
    pub raise: Vec<(u32, u32)>,
    pub number: u64,
}

struct Queued {
    submit: Submit,
    wait: Vec<Fence>,
    raise: Vec<(u32, u32)>,
    number: u64,
    /// The next entry.
    entry: usize,
    prefetched: bool,
    /// Its words are read from memory, as they may have changed while the channel was stopped.
    fresh: bool,
    /// The entries before this one were fetched, and what of them is not in memory yet.
    fetched: usize,
    patches: Vec<Patch>,
}

/// A draw that was not handed on yet.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Pending {
    kind: DrawKind,
    topology: u32,
    first_instance: u32,
    instances: u32,
}

/// What was set last before a begin.
#[derive(Clone, Copy)]
enum Early {
    Nothing,
    Array,
    Indexed,
}

/// One channel.
pub struct Channel {
    space: u32,
    queue: VecDeque<Queued>,
    words: Vec<u32>,
    at: usize,
    /// Where the current words are. `None` when they have no address.
    entry: Option<u64>,
    parser: Parser,
    bound: [Option<Class>; 8],
    /// The registers of each class, in the order of [`Class::ALL`].
    registers: [Vec<u32>; Class::ALL.len()],
    shadow: Vec<u32>,
    /// What macros of this channel keep.
    data: Vec<u32>,
    call: Option<(u16, Vec<u32>)>,
    upload: Vec<u8>,
    /// Something was drawn since the last begin.
    drawn: bool,
    /// Between a begin and an end.
    begun: bool,
    /// Which instance the list goes round for.
    instance: u32,
    /// Indices out of the list, as 32 bits each.
    inline: Vec<u8>,
    /// A draw that the next instance can still join.
    pending: Option<Pending>,
    /// The numbers of vertices or indices may come before the begin, as in the recordings that Lichii makes itself.
    early: Option<Early>,
    constants: Box<Constants>,
    /// `None` until a list loads one.
    root_tables: Option<Box<RootTables>>,
    dirty: Dirty,
    /// What the channel waits for.
    pub hold: Option<Hold>,
}

/// What programs expect of the 3D engine's registers before they write them. The values are Lichii's
/// (`Maxwell3D::InitializeRegisterDefaults`).
fn first_state(registers: &mut [u32]) {
    let mut set = |offset: usize, value: u32| registers[offset / 4] = value;
    let one = 1.0f32.to_bits();
    for viewport in 0..16 {
        // The depth range from 0 to 1, and a swizzle that keeps x, y, z and w.
        set(0xc0c + viewport * 0x10, one);
        set(0xa18 + viewport * 0x20, 0x6420);
    }
    // Blending: add, one, zero, for colour and alpha.
    let blend = [(4, 1), (8, 2), (0xc, 1), (0x10, 1), (0x14, 2)];
    for (offset, value) in blend {
        set(0x133c + offset, value);
        (0..8).for_each(|target| set(0x1e00 + target * 0x20 + offset, value));
    }
    set(0x1358, 1);
    (0..8).for_each(|target| set(0x1e18 + target * 0x20, 1));
    // The stencil test: keep, always, and all bits.
    for side in [0x1384, 0x1598] {
        for (offset, value) in [(0, 1), (4, 1), (8, 1), (0xc, 0x207)] {
            set(side + offset, value);
        }
    }
    for mask in [0x1398, 0x139c, 0xf58, 0xf5c] {
        set(mask, u32::MAX);
    }
    set(0x1594, 1);
    set(0x130c, 0x207);
    // Front faces are clockwise, and the back is what culling takes away.
    set(0x191c, 0x900);
    set(0x1920, 0x405);
    set(0x1518, one);
    (0..8).for_each(|target| set(0x1a00 + target * 4, 0x1111));
    // Attributes are constant.
    (0..32).for_each(|attribute| set(0x1160 + attribute * 4, 1 << 6));
    for (offset, value) in [(0x37c, 1), (0xfac, 1), (0x15b8, 1), (0x13b0, one), (0x13b4, one)] {
        set(offset, value);
    }
    // The geometry shader chooses the layer.
    set(0x15cc, 1 << 16);
    set(0xdac, 0x1b02);
    set(0xdb0, 0x1b02);
    bind_stages(registers);
}

/// Gives each program the constant buffers of its stage (SET_PIPELINE_BINDING), as programs expect that never set it.
/// Lichii always takes the stage's.
fn bind_stages(registers: &mut [u32]) {
    (2..6).for_each(|pipeline| registers[0x804 + pipeline * 16] = pipeline as u32 - 1);
}

impl Channel {
    fn new(space: u32) -> Self {
        let mut registers = std::array::from_fn(|_| vec![0; METHODS]);
        // Draws are on until a list switches them off. That it starts so is Lichii's.
        registers[Class::Threed as usize][0x556] = 1;
        first_state(&mut registers[Class::Threed as usize]);
        // Replaying a register that nobody wrote gives its first value, as in Lichii.
        let shadow = registers[Class::Threed as usize].clone();
        Self {
            space,
            queue: VecDeque::new(),
            words: Vec::new(),
            at: 0,
            entry: None,
            parser: Parser::default(),
            bound: [None; 8],
            registers,
            shadow,
            data: vec![0; DATA_WORDS],
            call: None,
            upload: Vec::new(),
            drawn: false,
            begun: false,
            instance: 0,
            inline: Vec::new(),
            pending: None,
            early: None,
            constants: Box::new([[None; SLOTS]; GROUPS]),
            root_tables: None,
            dirty: Dirty::ALL,
            hold: None,
        }
    }

    /// For the recordings that Lichii makes itself: subchannel 0 has the 3D class without being bound, and the numbers of
    /// vertices come before the begin of a draw.
    pub fn as_generated(&mut self) {
        self.bound[0] = Some(Class::Threed);
        self.early = Some(Early::Nothing);
    }

    /// Submits that are not done.
    #[must_use]
    pub fn waiting(&self) -> usize {
        self.queue.len()
    }
}

/// What all channels share.
pub struct Shared {
    /// Memory.
    pub memory: Memory,
    /// Address spaces by their number.
    pub spaces: BTreeMap<u32, Space>,
    /// The syncpoints.
    pub syncpoints: Arc<dyn Syncpoints>,
    /// What draws.
    pub renderer: Queue,
    /// How much was done.
    pub counts: Counts,
    /// What was not understood, and how often.
    pub unknown: BTreeMap<String, u64>,
    /// What was understood and is not done yet.
    pub missing: BTreeMap<String, u64>,
    /// Stops at the first thing that is not understood.
    pub strict: bool,
    /// What it stopped at.
    pub stopped: Option<String>,
    macros: [Macros; 2],
    /// Which registers of the 3D class are in which group.
    groups: Vec<Dirty>,
    /// The renderer has work that nobody waited for.
    busy: bool,
    /// And it was told to start it.
    sent: bool,
    /// Set by whoever wants no more work to be begun: [`Gpu::run`] comes back soon then.
    pub(crate) ending: Arc<AtomicBool>,
}

impl Shared {
    fn unknown(&mut self, what: String) {
        if self.strict && self.stopped.is_none() {
            self.stopped = Some(what.clone());
        }
        *self.unknown.entry(what).or_default() += 1;
    }

    fn missing(&mut self, what: &str) {
        match self.missing.get_mut(what) {
            Some(count) => *count += 1,
            None => _ = self.missing.insert(what.into(), 1),
        }
    }

    /// Reads memory as it is, whatever the renderer still has to do.
    fn read_now(&self, space: u32, at: u64, out: &mut [u8]) -> bool {
        let Some(space) = self.spaces.get(&space) else { return false };
        self.memory.read(space, GpuVa(at), out) | self.syncpoint_values(space, at, out)
    }

    fn syncpoint_values(&self, space: &Space, at: u64, out: &mut [u8]) -> bool {
        let page = space.syncpoints();
        page.is_some_and(|page| fill(page, at, out, |id| self.syncpoints.value(id)))
    }

    /// Reads memory once the renderer's work before is in it.
    fn read(&mut self, space: u32, at: u64, out: &mut [u8]) -> bool {
        let is_mapped = self.read_now(space, at, out);
        let Some(space) = self.spaces.get(&space).filter(|_| self.busy) else { return is_mapped };
        let size = out.len();
        self.memory.parts(space, GpuVa(at), size, |place, part: Range<usize>| {
            let out = &mut out[part];
            if !self.renderer.latest(place, out) {
                self.renderer.flush(place, out.len() as u64);
                self.memory.physical.copy_out(place, out);
            }
        });
        self.syncpoint_values(space, at, out) | is_mapped
    }

    fn read_words(&mut self, space: u32, at: u64, count: usize) -> Option<Vec<u32>> {
        let mut bytes = vec![0; count * 4];
        self.read(space, at, &mut bytes).then(|| words(&bytes))
    }

    /// Has the renderer's bytes of command lists in memory, from the first of `entries` up to one that waits for the engines.
    /// Those are the lists that the console may fetch ahead. Returns how many, and what is not in memory yet.
    fn fetch(&mut self, space: u32, entries: &[u64]) -> (usize, Vec<Patch>) {
        let waits = |&entry: &u64| Entry(entry).waits();
        let count = entries.iter().skip(1).position(waits).map_or(entries.len(), |at| at + 1);
        let mut ranges = Vec::with_capacity(count);
        if let Some(space) = self.spaces.get(&space).filter(|_| self.busy) {
            for entry in entries[..count].iter().map(|&entry| Entry(entry)) {
                let (at, size) = (GpuVa(entry.address()), entry.size() as usize * 4);
                self.memory.parts(space, at, size, |place, part| ranges.push((place, part.len())));
            }
        }
        if ranges.is_empty() {
            return (count, Vec::new());
        }
        self.counts.fetches += 1;
        (count, self.renderer.fetch(&self.memory.physical, ranges))
    }

    /// Reads a command list that was fetched.
    fn read_list(&self, space: u32, at: u64, count: usize, patches: &[Patch]) -> Option<Vec<u32>> {
        let mut bytes = vec![0; count * 4];
        let is_mapped = self.read_now(space, at, &mut bytes);
        if let Some(space) = self.spaces.get(&space).filter(|_| !patches.is_empty()) {
            self.memory.parts(space, GpuVa(at), count * 4, |place, part| {
                if let Some((_, new)) =
                    patches.iter().find(|it| (it.0, it.1.len()) == (place, part.len()))
                {
                    bytes[part].copy_from_slice(new);
                }
            });
        }
        is_mapped.then(|| words(&bytes))
    }

    /// Writes in order with the renderer's work.
    fn write(&mut self, space: u32, at: u64, data: &[u8], who: &str) {
        (self.busy, self.sent) = (true, false);
        let put = |place, part: Range<usize>| self.renderer.inline_write(place, &data[part]);
        let mapped = self
            .spaces
            .get(&space)
            .is_some_and(|space| self.memory.parts(space, GpuVa(at), data.len(), put));
        if !mapped {
            self.unmapped(at, who);
        }
    }

    /// Writes for a copy that the renderer left to the front end.
    fn write_copy(&mut self, space: u32, at: u64, data: &[u8], who: &str) {
        let physical = &self.memory.physical;
        let put = |place, part: Range<usize>| {
            // What the card is still to write there would land on top.
            self.renderer.flush(place, part.len() as u64);
            physical.copy_in(place, &data[part.clone()]);
            self.renderer.invalidate(place, part.len() as u64);
        };
        let mapped = self
            .spaces
            .get(&space)
            .is_some_and(|space| self.memory.parts(space, GpuVa(at), data.len(), put));
        if !mapped {
            self.unmapped(at, who);
        }
    }

    fn unmapped(&mut self, at: u64, who: &str) {
        self.unknown(behind::unmapped(at, who));
    }

    /// Writes a payload of one, two or four words once the work before it is done. Four are the payload and the time.
    fn release(
        &mut self,
        space: u32,
        at: u64,
        value: u64,
        size: usize,
        reduction: Option<(u32, bool)>,
        who: &'static str,
    ) {
        (self.busy, self.sent) = (true, false);
        let payload = Payload { at, value, size, reduction, who };
        self.renderer.release(&self.memory, (space, self.spaces.get(&space)), payload);
    }

    fn query(
        &mut self,
        space: u32,
        at: u64,
        kind: QueryKind,
        payload: u64,
        size: usize,
        who: &str,
    ) {
        self.counts.releases += 1;
        (self.busy, self.sent) = (true, false);
        match behind::place(&self.memory, self.spaces.get(&space), at, size, who) {
            Ok(Some(address)) => {
                self.renderer.query(&behind::query(address, kind, payload, size));
            }
            Ok(None) => {}
            Err(why) => self.unknown(why),
        }
    }

    /// Has the renderer do all work so far, and takes over what its side has to say.
    pub(crate) fn catch_up(&mut self) {
        self.renderer.catch_up();
        self.take_notes();
    }

    /// Takes over what the renderer's side has to say.
    fn take_notes(&mut self) {
        let notes = self.renderer.notes();
        self.counts += notes.counts;
        notes.unknown.into_iter().for_each(|what| self.unknown(what));
    }

    fn increment(&mut self, id: u32) {
        self.counts.increments += 1;
        if id >= SYNCPOINTS {
            return self.unknown(format!("syncpoint {id}, which there is not"));
        }
        let syncpoints = self.syncpoints.clone();
        self.fence(Box::new(move || syncpoints.increment(id)));
    }

    /// Calls `f` when the work before is done.
    pub(crate) fn fence(&mut self, f: Box<dyn FnOnce() + Send>) {
        (self.busy, self.sent) = (true, false);
        self.renderer.fence(f);
    }

    /// Has the renderer start what it was given.
    pub(crate) fn submit(&mut self) {
        if self.busy && !std::mem::replace(&mut self.sent, true) {
            self.renderer.submit();
        }
    }

    /// Waits until all of the renderer's work is done. Whether there was any.
    pub fn finish(&mut self) -> bool {
        if !std::mem::take(&mut self.busy) {
            return false;
        }
        let (done, wait) = channel();
        self.renderer.fence(Box::new(move || _ = done.send(())));
        self.renderer.submit();
        // An error means that the renderer has dropped the call, and nothing more will come.
        let _ = wait.recv();
        self.take_notes();
        true
    }
}

/// Puts the values of syncpoints where a read touches their page. Whether it did.
fn fill(page: GpuVa, at: u64, out: &mut [u8], value: impl Fn(u32) -> u32) -> bool {
    let page = page.0..page.0 + SYNCPOINT_PAGE;
    let mut any = false;
    for (at, byte) in (at..).zip(out).filter(|(at, _)| page.contains(at)) {
        let offset = at - page.start;
        let id = (offset / 4) as u32;
        let value = if id < SYNCPOINTS { value(id) } else { 0 };
        (*byte, any) = (value.to_le_bytes()[(offset % 4) as usize], true);
    }
    any
}

/// Channels, and what they work on.
pub struct Gpu {
    /// What all channels share.
    pub shared: Shared,
    /// The channels by their number.
    pub channels: BTreeMap<i32, Channel>,
}

impl Gpu {
    /// One without channels.
    #[must_use]
    pub fn new(memory: Memory, syncpoints: Arc<dyn Syncpoints>, renderer: Queue) -> Self {
        let shared = Shared {
            memory,
            spaces: BTreeMap::new(),
            syncpoints,
            renderer,
            counts: Counts::default(),
            unknown: BTreeMap::new(),
            missing: BTreeMap::new(),
            strict: false,
            stopped: None,
            macros: Default::default(),
            groups: groups(),
            busy: false,
            sent: false,
            ending: Arc::default(),
        };
        Self { shared, channels: BTreeMap::new() }
    }

    /// Opens a channel on an address space.
    pub fn open(&mut self, id: i32, space: u32) {
        self.channels.insert(id, Channel::new(space));
    }

    /// Queues command lists. `false` when there is no such channel.
    pub fn submit(&mut self, submit: Submit) -> bool {
        self.push(submit, Work::default())
    }

    /// The same for a console that runs.
    pub(crate) fn queue(&mut self, mut work: Work) -> bool {
        let (channel, entries) = (work.channel.cast_signed(), std::mem::take(&mut work.entries));
        self.push(Submit { channel, entries, ..Submit::default() }, work)
    }

    fn push(&mut self, submit: Submit, Work { wait, raise, number, .. }: Work) -> bool {
        let Some(channel) = self.channels.get_mut(&submit.channel) else { return false };
        channel.queue.push_back(Queued {
            submit,
            wait,
            raise,
            number,
            entry: 0,
            prefetched: false,
            fresh: false,
            fetched: 0,
            patches: Vec::new(),
        });
        true
    }

    /// The number of the oldest work of a space that is not done.
    pub(crate) fn oldest(&self, space: u32) -> Option<u64> {
        let channels = self.channels.values().filter(|channel| channel.space == space);
        channels.filter_map(|channel| Some(channel.queue.front()?.number)).min()
    }

    /// Runs all channels until each is done or waits for something that no other channel does.
    pub fn run(&mut self) {
        loop {
            let mut moved = false;
            for channel in self.channels.values_mut() {
                moved |= Context { shared: &mut self.shared, channel }.run();
            }
            if self.shared.stopped.is_some() || self.shared.ending.load(Ordering::Relaxed) {
                break;
            }
            // What a channel waits for can be in the renderer's work.
            let held = || self.channels.values().any(|channel| channel.hold.is_some());
            if !moved && !(held() && self.shared.finish()) {
                break;
            }
        }
        self.shared.submit();
        self.shared.take_notes();
    }

    /// Puts a part of a recorded state back. The kinds and their contents are Lichii's (`docs/hw/graphics.md`).
    ///
    /// # Errors
    /// When it does not have the size or the channel that it has to have.
    pub fn restore(&mut self, kind: u32, channel: i32, data: &[u8]) -> Result<(), String> {
        let size = |size: usize| match data.len() == size {
            true => Ok(()),
            false => Err(format!("state {kind} has {} bytes, not {size}", data.len())),
        };
        let all = words(data);
        let to = self.channels.get_mut(&channel).ok_or("state for a channel that there is not");
        match kind {
            1 => {
                if data.len() == 88 {
                    return Err("the state of a channel is of version 1, which is not read".into());
                }
                size(9852)?;
                let (to, increasing, once) = (to?, data[32] == 0, all[10] != 0);
                to.parser = Parser::inside(all[1] as u8, all[0] as u16, all[2], increasing, once);
                let host = 19 + 0x800 + 0x7f;
                let mut put = |class: Class, from: usize, count: usize| {
                    to.registers[class as usize][..count].copy_from_slice(&all[from..][..count]);
                };
                put(Class::Copy, 19, 0x800);
                put(Class::Upload, 19 + 0x800, 0x7f);
                put(Class::Channel, host, 0x40);
                // Lichii has the numbers of older classes for some, with the same uses.
                for (bound, class) in to.bound.iter_mut().zip(&all[host + 0x105..]) {
                    *bound = Class::of(match class {
                        0xb197 => 0xc797,
                        0xb1c0 => 0xc7c0,
                        0xb0b5 => 0xc7b5,
                        other => *other,
                    });
                }
            }
            2 => {
                size(45196)?;
                let (to, count) = (to?, usize::from(MACROS));
                to.registers[Class::Threed as usize][..count].copy_from_slice(&all[..count]);
                to.shadow[..count].copy_from_slice(&all[count..2 * count]);
                to.data.copy_from_slice(&all[2 * count + (2160 + 2072) / 4..][..DATA_WORDS]);
                // For each of 5 groups 18 buffers of 16 bytes, and then their hashes or the like, which are not used.
                let groups = all[2 * count..][..2160 / 4].as_chunks::<108>().0;
                for (group, all) in groups.iter().enumerate() {
                    for (slot, all) in all[..72].as_chunks::<4>().0.iter().enumerate() {
                        let at = u64::from(all[1]) << 32 | u64::from(all[0]);
                        to.constants[group][slot] =
                            (all[3] & 0xff != 0).then_some((GpuVa(at), all[2]));
                    }
                }
                to.dirty = Dirty::ALL;
                // Lichii has zero for a condition that was never set, and draws all the same.
                let condition = &mut to.registers[Class::Threed as usize][0x556];
                if all[45196 / 4 - 1] != 0 && *condition == 0 {
                    *condition = 1;
                }
                // And for the groups of constant buffers, which are all 0 in a recording of Lichii's.
                let registers = &mut to.registers[Class::Threed as usize];
                if (0..6).all(|pipeline| registers[0x804 + pipeline * 16] == 0) {
                    bind_stages(registers);
                }
            }
            3 => {
                size(29928)?;
                to?.registers[Class::Compute as usize]
                    .copy_from_slice(&all[0xcf8 + 64..][..METHODS]);
                let flags = all[0xcf8 + 64 + METHODS];
                let own = if flags & 4 != 0 { flags } else { u32::from(flags != 0) * 3 };
                let macros = &mut self.shared.macros[1];
                macros.own_code |= own & 1 != 0;
                macros.own_starts |= own & 2 != 0;
            }
            4..=6 => {
                let (class, count) =
                    [(Class::Twod, 0x258), (Class::Copy, 0x800), (Class::Upload, 0x7f)]
                        [kind as usize - 4];
                size(count * 4)?;
                to?.registers[class as usize][..count].copy_from_slice(&all);
            }
            7 => {
                let one = CODE_WORDS + 2 + STARTS;
                size(one * 8)?;
                for (macros, all) in self.shared.macros.iter_mut().zip(all.chunks_exact(one)) {
                    macros.code.copy_from_slice(&all[..CODE_WORDS]);
                    macros.starts.copy_from_slice(&all[CODE_WORDS + 2..]);
                }
            }
            8 => {
                if !data.len().is_multiple_of(20) {
                    return Err("the state of compute launches is of version 1".into());
                }
                for state in data.as_chunks::<20>().0 {
                    let all = words(state);
                    self.shared.renderer.restore(
                        u64::from(all[1]) << 32 | u64::from(all[0]),
                        qmd::State {
                            dependencies: all[2] as i32,
                            deferred: all[3] as i32,
                            loaded: state[16] != 0,
                            scheduled: state[17] != 0,
                            completed: state[18] != 0,
                        },
                    );
                }
            }
            9 => {
                let values: Vec<_> = all.as_chunks::<2>().0.iter().map(|pair| pair[1]).collect();
                self.shared.syncpoints = Arc::new(Counters::new(&values));
            }
            // Places where Lichii writes a semaphore a second time. Nothing says that the console does.
            10 => self.shared.missing("semaphore regions of the snapshot"),
            _ => return Err(format!("state of the unknown kind {kind}")),
        }
        Ok(())
    }
}

/// A channel at work.
struct Context<'a> {
    shared: &'a mut Shared,
    channel: &'a mut Channel,
}

impl Context<'_> {
    fn met(&mut self, hold: Hold) -> bool {
        match hold {
            Hold::Syncpoint { id, value } => {
                Fence { id, value }.reached(self.shared.syncpoints.value(id))
            }
            Hold::Memory { at, how, payload, wide } => {
                let mut bytes = [0; 8];
                let size = if wide { 8 } else { 4 };
                let is_met = |bytes: [u8; 8]| {
                    let now = u64::from_le_bytes(bytes);
                    let ahead = now.wrapping_sub(payload);
                    match how {
                        0 => now == payload,
                        2 => now >= payload,
                        3 if wide => ahead.cast_signed() >= 0,
                        3 => (ahead as u32).cast_signed() >= 0,
                        4 => now & payload != 0,
                        _ => now & payload != payload,
                    }
                };
                // A value that only goes up and is there already stays reached, whatever the renderer still has to do.
                let space = self.channel.space;
                if matches!(how, 2 | 3)
                    && self.shared.read_now(space, at, &mut bytes[..size])
                    && is_met(bytes)
                {
                    return true;
                }
                if !self.shared.read(space, at, &mut bytes[..size]) {
                    self.shared.unknown("a channel waits where nothing is mapped".into());
                }
                is_met(bytes)
            }
        }
    }

    /// Goes on until the lists end or something is not reached. Whether anything was done.
    fn run(&mut self) -> bool {
        let mut moved = false;
        while self.shared.stopped.is_none() {
            if let Some(hold) = self.channel.hold {
                if !self.met(hold) {
                    break;
                }
                self.channel.hold = None;
                self.read_again();
            } else if self.channel.at == self.channel.words.len() {
                if !self.next_entry() {
                    break;
                }
            } else {
                let word = self.channel.words[self.channel.at];
                self.channel.at += 1;
                match self.channel.parser.step(word) {
                    Step::Nothing => {}
                    Step::Method(method) => self.method(method),
                    Step::EndOfEntry => self.channel.at = self.channel.words.len(),
                    Step::Unknown => {
                        self.shared.unknown(format!("a method header of form {word:#x}"))
                    }
                }
            }
            moved = true;
        }
        self.hand_on();
        moved
    }

    /// Lists can change while a channel waits, so what is left of them is read from memory.
    fn read_again(&mut self) {
        for queued in &mut self.channel.queue {
            queued.fresh = true;
        }
        let (Some(entry), at) = (self.channel.entry, self.channel.at) else { return };
        let left = self.channel.words.len() - at;
        let words = self.shared.read_words(self.channel.space, entry + at as u64 * 4, left);
        if let Some(words) = words {
            self.channel.words[at..].copy_from_slice(&words);
        }
    }

    fn next_entry(&mut self) -> bool {
        // What is drawn belongs to the lists before the next.
        self.hand_on();
        let channel = &mut *self.channel;
        let behind = channel.entry.map(|entry| entry + channel.words.len() as u64 * 4);
        (channel.at, channel.entry) = (0, None);
        channel.words.clear();
        if self.shared.ending.load(Ordering::Relaxed) {
            return false;
        }
        let Some(queued) = channel.queue.front_mut() else { return false };
        if let Some(Fence { id, value }) = queued.wait.pop() {
            channel.hold = Some(Hold::Syncpoint { id, value });
            return true;
        }
        if queued.entry == 0 && !queued.prefetched {
            self.shared.counts.submits += 1;
        }
        if !std::mem::replace(&mut queued.prefetched, true) && !queued.submit.prefetch.is_empty() {
            channel.words.append(&mut queued.submit.prefetch);
            self.shared.counts.words += channel.words.len() as u64;
            return true;
        }
        let index = queued.entry;
        let entries = &queued.submit.entries;
        if index < entries.len() && (index >= queued.fetched || Entry(entries[index]).waits()) {
            let (count, patches) = self.shared.fetch(channel.space, &entries[index..]);
            (queued.fetched, queued.patches) = (index + count, patches);
        }
        let Some(&entry) = queued.submit.entries.get(index) else {
            for (id, count) in std::mem::take(&mut queued.raise) {
                (0..count).for_each(|_| self.shared.increment(id));
            }
            channel.queue.pop_front();
            return true;
        };
        queued.entry += 1;
        self.shared.counts.entries += 1;
        let (entry, size) = (Entry(entry), Entry(entry).size() as usize);
        if size == 0 {
            if entry.opcode() != 0 {
                self.shared.unknown(format!("GPFIFO entry with the opcode {}", entry.opcode()));
            }
            return true;
        }
        if entry.conditional() {
            self.shared.unknown("a GPFIFO entry with a condition".into());
        }
        let copied = queued.submit.offsets.get(index).and_then(|offset| {
            let deferred = queued.fresh || queued.submit.deferred.contains(&(index as u32));
            queued.submit.words.get(*offset as usize..)?.get(..size).filter(|_| !deferred)
        });
        if let Some(words) = copied {
            channel.words.extend_from_slice(words);
        } else if let Some(words) =
            self.shared.read_list(channel.space, entry.address(), size, &queued.patches)
        {
            channel.words = words;
        } else {
            self.shared.unknown("a command list where nothing is mapped".into());
            return true;
        }
        channel.entry = Some(entry.address());
        self.shared.counts.words += size as u64;
        if channel.parser.left() > 0 {
            self.shared.counts.carried += 1;
            self.shared.counts.carried_apart += u64::from(behind != Some(entry.address()));
        }
        true
    }

    fn method(&mut self, m: Method) {
        if m.method < HOST_METHODS {
            self.shared.counts.methods[Class::Channel as usize] += 1;
            return self.host(m);
        }
        let Some(class) = self.channel.bound[usize::from(m.subchannel)] else {
            return self
                .shared
                .unknown(format!("methods on subchannel {} without a class", m.subchannel));
        };
        self.shared.counts.methods[class as usize] += 1;
        if m.method >= MACROS && matches!(class, Class::Threed | Class::Compute) {
            return self.call(class, m);
        }
        let mut data = std::mem::take(&mut self.channel.data);
        self.engine(class, m.method, m.value, None, &mut data);
        self.channel.data = data;
    }

    /// Calls the renderer with the state of an engine.
    fn render<R>(&mut self, class: Class, f: impl FnOnce(&mut Queue, &mut State<'_>) -> R) -> R {
        let Self { shared, channel } = self;
        (shared.busy, shared.sent) = (true, false);
        let mut all = Dirty::ALL;
        let mut state = State {
            registers: &channel.registers[class as usize],
            dirty: if class == Class::Threed { &mut channel.dirty } else { &mut all },
            // A launch has its constant buffers with it.
            bound: match class {
                Class::Threed => Bound::Threed(&channel.constants),
                _ => Bound::None,
            },
            number: channel.space,
            root_tables: channel.root_tables.as_deref().filter(|_| class == Class::Threed),
            space: shared.spaces.get(&channel.space),
            memory: &shared.memory,
        };
        f(&mut shared.renderer, &mut state)
    }

    /// Hands on the draw that was kept for further instances.
    fn hand_on(&mut self) {
        let Some(Pending { kind, topology, first_instance, instances }) =
            self.channel.pending.take()
        else {
            return;
        };
        let indices = std::mem::take(&mut self.channel.inline);
        let inline_indices =
            if matches!(kind, DrawKind::Inline { .. }) { &indices[..] } else { &[] };
        let draw = Draw { kind, topology, first_instance, instances, inline_indices };
        self.render(Class::Threed, |renderer, state| renderer.draw(state, &draw));
    }

    fn wait_for_idle(&mut self) {
        (self.shared.busy, self.shared.sent) = (true, false);
        self.shared.renderer.wait_for_idle();
    }

    /// The channel's own methods.
    fn host(&mut self, m: Method) {
        self.hand_on();
        let registers = &mut self.channel.registers[Class::Channel as usize];
        registers[usize::from(m.method)] = m.value;
        let register = |method: usize| u64::from(registers[method]);
        let pair = |high: usize, low: usize| (register(high) & 0xff) << 32 | register(low) & !3;
        match m.method {
            0 => {
                let class = Class::of(m.value & 0xffff);
                if class.is_none() && m.value != 0 {
                    self.shared.unknown(format!("the class {:#x}", m.value & 0xffff));
                }
                self.channel.bound[usize::from(m.subchannel)] = class;
            }
            7 => {
                let (at, payload) = (pair(4, 5), register(6));
                let size = if m.value >> 24 & 1 == 1 { 1 } else { 4 };
                match m.value & 31 {
                    1 => self.acquire(Hold::Memory { at, how: 0, payload, wide: false }),
                    2 => self.shared.release(self.channel.space, at, payload, size, None, HOST),
                    4 => self.acquire(Hold::Memory { at, how: 3, payload, wide: false }),
                    8 => self.acquire(Hold::Memory { at, how: 4, payload, wide: false }),
                    16 if m.value >> 27 & 15 < 8 => {
                        let way = HOST_REDUCTIONS[(m.value >> 27 & 7) as usize];
                        let reduction = Some((way, m.value >> 31 == 0));
                        self.shared.release(self.channel.space, at, payload, size, reduction, HOST);
                    }
                    _ => self.shared.unknown(format!("SEMAPHORED with {:#x}", m.value)),
                }
            }
            0x1b => {
                let wide = m.value >> 24 & 1 == 1;
                let (at, mut payload) = (pair(0x18, 0x17), register(0x19));
                if wide {
                    payload |= register(0x1a) << 32;
                }
                let size = match (m.value >> 25 & 1, wide) {
                    (1, _) => 4,
                    (_, true) => 2,
                    _ => 1,
                };
                match m.value & 7 {
                    1 => self.shared.release(self.channel.space, at, payload, size, None, HOST),
                    how @ (0 | 2..=5) => self.acquire(Hold::Memory { at, how, payload, wide }),
                    6 if m.value >> 27 & 15 < 8 => {
                        let way = HOST_REDUCTIONS[(m.value >> 27 & 7) as usize];
                        let reduction = Some((way, m.value >> 31 == 0));
                        self.shared.release(self.channel.space, at, payload, size, reduction, HOST);
                    }
                    _ => self.shared.unknown(format!("SEM_EXECUTE with {:#x}", m.value)),
                }
            }
            // Not in the class's header. As Lichii has it, and as on the first Switch.
            0x1d if m.value & 1 == 1 => self.shared.increment(m.value >> 8),
            0x1d => {
                let value = register(0x1c) as u32;
                self.acquire(Hold::Syncpoint { id: m.value >> 8, value });
            }
            // Registers for the ones above, and orders that matter only when work is not done at once.
            2 | 4..=6 | 8..=0xd | 0x14 | 0x17..=0x1a | 0x1c | 0x20 => {}
            0x1e => self.wait_for_idle(),
            other => {
                let name = Class::Channel.names().get(other).unwrap_or("without a name");
                self.shared.unknown(format!("the channel's method {other:#x} {name}"));
            }
        }
    }

    fn acquire(&mut self, hold: Hold) {
        self.shared.counts.acquires += 1;
        if !self.met(hold) {
            self.shared.counts.holds += 1;
            self.channel.hold = Some(hold);
        }
    }

    /// Collects the parameters of a macro, and runs it with the last.
    fn call(&mut self, class: Class, m: Method) {
        let call = self.channel.call.get_or_insert_with(|| (m.method, Vec::new()));
        call.1.push(m.value);
        if !m.last {
            return;
        }
        let (method, mut fifo) = self.channel.call.take().expect("it was put there");
        if method % 2 == 1 {
            return self.shared.unknown("parameters for a macro that was not called".into());
        }
        self.shared.counts.macros += 1;
        let own = &self.shared.macros[1];
        let compute = class == Class::Compute;
        let (from, starts) =
            (usize::from(compute && own.own_code), usize::from(compute && own.own_starts));
        let start = self.shared.macros[starts].starts[usize::from((method - MACROS) >> 1) % STARTS];
        let code = std::mem::take(&mut self.shared.macros[from].code);
        let mut data = std::mem::take(&mut self.channel.data);
        let mut host = Macro { context: self, class };
        let result = mme::run(&code, start, &mut fifo, &mut data, &mut host);
        self.shared.macros[from].code = code;
        self.channel.data = data;
        if let Err(why) = result {
            self.shared.unknown(format!("a macro at {start:#x} stops: {why}"));
        }
    }

    /// A method of a class that a subchannel is bound to, from a list or from a macro.
    fn engine(
        &mut self,
        class: Class,
        method: u16,
        mut value: u32,
        fifo: Option<&mut Vec<u32>>,
        data: &mut [u32],
    ) {
        let index = usize::from(method);
        // A draw is kept while only the numbers of the next one follow.
        if class != Class::Threed
            || !matches!(method, 0x35d | 0x35e | 0x5f7 | 0x5f8 | 0x585 | 0x586)
        {
            self.hand_on();
        }
        if class == Class::Threed {
            match self.channel.registers[class as usize][0x49] {
                0 | 1 => self.channel.shadow[index] = value,
                3 if method != 0x49 => value = self.channel.shadow[index],
                _ => {}
            }
        }
        let register = &mut self.channel.registers[class as usize][index];
        if std::mem::replace(register, value) != value && class == Class::Threed {
            self.channel.dirty = self.channel.dirty | self.shared.groups[index];
        }
        match class {
            Class::Threed | Class::Compute => {
                if !self.common(class, method, value, fifo, data) {
                    match class {
                        Class::Threed => self.threed(method, value),
                        _ => self.compute(method, value),
                    }
                }
            }
            Class::Upload if self.upload(class, method, value) => {}
            Class::Copy if method == 0xc0 => self.copy(value),
            // `SET_DST_ORIGIN` and `SET_SRC_ORIGIN` are the older way to write the origins that have a register for x and y.
            Class::Copy if method == 0x1c8 || method == 0x1cf => {
                let at = if method == 0x1c8 { 0x1d3 } else { 0x1d1 };
                let registers = &mut self.channel.registers[class as usize];
                registers[at..at + 2].copy_from_slice(&[value & 0xffff, value >> 16]);
            }
            Class::Twod if method == 0x237 => {
                self.shared.counts.blits += 1;
                let blit = |renderer: &mut Queue, state: &mut State<'_>| {
                    renderer.copy(state, Copy2d::Blit)
                };
                if !self.render(class, blit) {
                    self.shared.missing("2D blits that the renderer does not do");
                }
            }
            _ => self.named(class, method),
        }
    }

    /// Says so when a method is not in the class's header.
    fn named(&mut self, class: Class, method: u16) {
        if class.names().get(method).is_none() {
            self.shared.unknown(format!("{class:?} method {method:#05x} without a name"));
        }
    }

    fn register(&self, class: Class, method: usize) -> u32 {
        self.channel.registers[class as usize][method]
    }

    /// An address out of two registers.
    fn address(&self, class: Class, high: usize, low: usize) -> u64 {
        (u64::from(self.register(class, high)) & 0x1ff_ffff) << 32
            | u64::from(self.register(class, low))
    }

    /// Methods that the 3D and the compute class both have.
    fn common(
        &mut self,
        class: Class,
        method: u16,
        value: u32,
        fifo: Option<&mut Vec<u32>>,
        data: &mut [u32],
    ) -> bool {
        let space = self.channel.space;
        let ram = self.register(class, 0x156) as usize;
        let at = self.address(class, 0x154, 0x155);
        match method {
            // An instruction has three words, and the pointer counts instructions.
            0x45 => {
                let macros = &mut self.shared.macros[usize::from(class == Class::Compute)];
                macros.next = (value as usize).saturating_mul(3);
            }
            0x46 | 0x48 => {
                let macros = &mut self.shared.macros[usize::from(class == Class::Compute)];
                let to = if method == 0x46 {
                    macros.own_code = true;
                    macros.next += 1;
                    macros.code.get_mut(macros.next - 1)
                } else {
                    macros.own_starts = true;
                    let pointer = &mut self.channel.registers[class as usize][0x47];
                    let place = *pointer as usize;
                    *pointer = pointer.wrapping_add(1);
                    macros.starts.get_mut(place)
                };
                match to {
                    Some(to) => *to = value,
                    None => self.shared.unknown("a macro is loaded behind the macro memory".into()),
                }
            }
            0x5a | 0x6c3 => self.report(class, method, value),
            // The barriers of textures and of pixel shaders have an order too. That they wait for all is on the safe side.
            0x44 | 0x4a2 | 0x4ce => self.wait_for_idle(),
            0x157 | 0x158 => {
                let count = value as usize;
                if count > DATA_WORDS {
                    self.shared.unknown("a macro reads more than its memory holds".into());
                    return true;
                }
                let Some(words) = self.shared.read_words(space, at, count) else {
                    self.shared.unknown("a macro reads where nothing is mapped".into());
                    return true;
                };
                if method == 0x157 {
                    match data.get_mut(ram..ram + count) {
                        Some(to) => to.copy_from_slice(&words),
                        None => self.shared.unknown("a macro reads behind its memory".into()),
                    }
                } else if let Some(fifo) = fifo {
                    fifo.extend(words);
                } else {
                    self.shared.unknown("parameters are read outside of a macro".into());
                }
            }
            0x159 => match data.get(ram..).and_then(|data| data.get(..value as usize)) {
                Some(words) => {
                    let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
                    self.shared.write(space, at, &bytes, "a macro");
                }
                None => self.shared.unknown("a macro writes from behind its memory".into()),
            },
            0x15a => {
                let word = |at: usize| u64::from(data.get(at).copied().unwrap_or(0));
                let wide = value >> 8 & 1 == 1;
                let payload = word(ram) | if wide { word(ram + 1) << 32 } else { 0 };
                let reduction = Some((value & 7, value >> 4 & 3 == 1));
                let size = if wide { 2 } else { 1 };
                self.shared.release(space, at, payload, size, reduction, "a macro");
            }
            // As Lichii has it: the value is there once all before it was read and written.
            0x15c => match data.get_mut(ram) {
                Some(to) => *to = value,
                None => self.shared.unknown("a macro waits behind its memory".into()),
            },
            _ => return self.upload(class, method, value),
        }
        true
    }

    /// Semaphores and reports of the 3D and the compute class.
    fn report(&mut self, class: Class, method: u16, value: u32) {
        let field = |low: u32, count: u32| value >> low & ((1 << count) - 1);
        // Size, whether there is a reduction, its way and its format, the report.
        let (size, reduction, way, format, report, wide) = match (method, class) {
            (0x5a, Class::Threed) => {
                (field(13, 2), field(20, 1), field(21, 3), field(24, 2), field(7, 5), field(27, 1))
            }
            (0x5a, _) => (field(3, 2), field(6, 1), field(7, 3), field(10, 2), 0, field(12, 1)),
            _ => {
                let report = if class == Class::Threed { field(23, 5) } else { 0 };
                (field(28, 1), field(3, 1), field(9, 3), field(17, 2), report, 0)
            }
        };
        let (at, low, high) = match method {
            0x5a => (self.address(class, 0x59, 0x58), 0x56, Some(0x57)),
            _ => (self.address(class, 0x6c0, 0x6c1), 0x6c2, None),
        };
        let operation = value & 3;
        if operation & 1 == 1 || size > 2 || format > 1 {
            return self.shared.unknown(format!("{class:?} semaphore {method:#x} with {value:#x}"));
        }
        let size = [4, 1, 2][size as usize];
        let mut payload = u64::from(self.register(class, low));
        if let Some(high) = high.filter(|_| wide == 1 || size == 2) {
            payload |= u64::from(self.register(class, high)) << 32;
        }
        let reduction = (reduction == 1).then_some((way, format == 1));
        let who = if class == Class::Threed { "a 3D semaphore" } else { "a compute semaphore" };
        let space = self.channel.space;
        let kind = match report {
            0 => return self.shared.release(space, at, payload, size, reduction, who),
            0x02 | 0x15 | 0x17 => QueryKind::SamplesPassed,
            0x14 => QueryKind::Timestamp,
            other => QueryKind::Primitives(other),
        };
        if reduction.is_some() {
            self.shared.unknown(format!("report {report:#x} with a reduction"));
        }
        self.shared.query(space, at, kind, payload, size, who);
    }

    /// Uploads out of the list. `false` when the method is none of theirs.
    fn upload(&mut self, class: Class, method: u16, value: u32) -> bool {
        let register = |method| self.channel.registers[class as usize][method];
        match method {
            0x6c => {
                self.shared.counts.uploads += 1;
                if !std::mem::take(&mut self.channel.upload).is_empty() {
                    self.shared.unknown("an upload with too few words".into());
                }
                if value >> 1 & 1 == 1 {
                    self.shared.unknown(format!("{class:?} upload with {value:#x}"));
                }
            }
            0x6d => {
                let (length, lines) = (register(0x60) as usize, register(0x61) as usize);
                let (pitch, launch) = (u64::from(register(0x64)), register(0x6c));
                let (semaphore, payload) = (self.address(class, 0x77, 0x78), register(0x79));
                self.channel.upload.extend(value.to_le_bytes());
                let size = length.saturating_mul(lines);
                if self.channel.upload.len() < size {
                    return true;
                }
                let at = self.address(class, 0x62, 0x63);
                let bytes = std::mem::take(&mut self.channel.upload);
                if launch & 1 == 1 {
                    for (line, bytes) in
                        bytes[..size.min(bytes.len())].chunks(length.max(1)).enumerate()
                    {
                        self.shared.write(
                            self.channel.space,
                            at + line as u64 * pitch,
                            bytes,
                            "an upload",
                        );
                    }
                } else {
                    self.shared.missing("uploads to images");
                }
                if launch >> 4 & 3 == 2 {
                    let size = if launch >> 12 & 1 == 1 { 1 } else { 4 };
                    self.shared.release(
                        self.channel.space,
                        semaphore,
                        payload.into(),
                        size,
                        None,
                        "an upload's semaphore",
                    );
                }
            }
            _ => return false,
        }
        true
    }

    /// Whether draws and clears are on.
    fn on(&mut self) -> bool {
        let class = Class::Threed;
        let (mode, always) = (self.register(class, 0x556) & 7, self.register(class, 0x651) & 3);
        let on = match (always, mode) {
            (1, _) | (0, 1) => true,
            (2.., _) | (_, 0) => false,
            _ => {
                self.shared.counts.conditional += 1;
                let mut words = [0; 24];
                let at = self.address(class, 0x554, 0x555);
                if !self.shared.read(self.channel.space, at, &mut words) {
                    self.shared.unknown("a condition where nothing is mapped".into());
                }
                let (first, second) = (&words[..8], &words[16..]);
                // What has to be zero is from Lichii.
                match mode {
                    2 => first[..4] != [0; 4] && first[4..] != [0; 4],
                    3 => first == second,
                    4 => first != second,
                    _ => {
                        self.shared.unknown(format!("SET_RENDER_ENABLE_C with {mode}"));
                        true
                    }
                }
            }
        };
        self.shared.counts.off += u64::from(!on);
        on
    }

    /// A draw of the instance that the list goes round for, or of as many as it says itself.
    fn draw(&mut self, kind: DrawKind, topology: u32, instances: Option<u32>) {
        let class = Class::Threed;
        let next = instances.is_none() && self.channel.instance > 0;
        self.channel.drawn = true;
        self.shared.counts.draws += 1;
        self.shared.counts.repeats += u64::from(next);
        let kind = match kind {
            DrawKind::Array { first, count } if self.register(class, 0x453) & 1 == 1 => {
                self.shared.counts.meshes += 1;
                DrawKind::Mesh { first, count }
            }
            other => other,
        };
        let first_instance = self.register(class, 0x50e).wrapping_add(self.channel.instance);
        if let Some(pending) = &mut self.channel.pending
            && next
            && (pending.kind, pending.topology) == (kind, topology)
            && !matches!(kind, DrawKind::Inline { .. })
            && pending.first_instance.wrapping_add(pending.instances) == first_instance
        {
            pending.instances += 1;
            return;
        }
        self.hand_on();
        if self.on() {
            let instances = instances.unwrap_or(1);
            self.channel.pending = Some(Pending { kind, topology, first_instance, instances });
        }
    }

    fn indexed(&mut self, first: u32, count: u32, format: u32) -> DrawKind {
        let format = match format {
            0 => IndexFormat::U8,
            1 => IndexFormat::U16,
            2 => IndexFormat::U32,
            other => {
                self.shared.unknown(format!("indices of the size {other}"));
                IndexFormat::U32
            }
        };
        let base_vertex = self.register(Class::Threed, 0x50d).cast_signed();
        DrawKind::Indexed { first, count, base_vertex, format }
    }

    /// Goes to the first or the next instance, as a begin or a draw says it.
    fn instance(&mut self, how: u32) {
        match how {
            0 => self.channel.instance = 0,
            1 => self.channel.instance += 1,
            2 => {}
            other => self.shared.unknown(format!("instance {other} of a draw")),
        }
    }

    fn threed(&mut self, method: u16, value: u32) {
        let class = Class::Threed;
        let topology = self.register(class, 0x586) & 0xffff;
        let format = self.register(class, 0x5f6) & 3;
        match method {
            0x35e | 0x5f8 if !self.channel.begun => {
                if let Some(early) = &mut self.channel.early {
                    *early = if method == 0x35e { Early::Array } else { Early::Indexed };
                } else if value != 0 {
                    self.shared
                        .unknown("a number of vertices outside of a begin and an end".into());
                }
            }
            0x35e if value != 0 => {
                let kind = DrawKind::Array { first: self.register(class, 0x35d), count: value };
                self.draw(kind, topology, None);
            }
            0x5f8 if value != 0 => {
                let kind = self.indexed(self.register(class, 0x5f7), value, format);
                self.draw(kind, topology, None);
            }
            0x35e | 0x5f8 => {}
            0x4c1 => {
                let indices = value.to_le_bytes().map(u32::from);
                self.channel.inline.extend(indices.iter().flat_map(|index| index.to_le_bytes()));
            }
            0x57c => {
                let indices = [value & 0xffff, value >> 16];
                self.channel.inline.extend(indices.iter().flat_map(|index| index.to_le_bytes()));
            }
            0x57a => self.channel.inline.extend(value.to_le_bytes()),
            0x586 => {
                (self.channel.drawn, self.channel.begun) = (false, true);
                self.instance(value >> 26 & 3);
            }
            0x585 => {
                self.channel.begun = false;
                if !self.channel.inline.is_empty() {
                    let count = self.channel.inline.len() as u32 / 4;
                    let kind = DrawKind::Inline { format: IndexFormat::U32, count };
                    self.draw(kind, topology, None);
                    self.hand_on();
                    self.channel.inline.clear();
                }
                let early = self.channel.early.unwrap_or(Early::Nothing);
                match early {
                    _ if self.channel.drawn => {}
                    Early::Array => {
                        let first = self.register(class, 0x35d);
                        let count = self.register(class, 0x35e);
                        self.draw(DrawKind::Array { first, count }, topology, None);
                    }
                    Early::Indexed => {
                        let first = self.register(class, 0x5f7);
                        let kind = self.indexed(first, self.register(class, 0x5f8), format);
                        self.draw(kind, topology, None);
                    }
                    Early::Nothing => self.shared.counts.hollow += 1,
                }
            }
            0x9b | 0x9d if value != 0 => {
                let control = self.register(class, 0x98);
                self.instance(control >> 5 & 3);
                let first = self.register(class, usize::from(method) - 1);
                let kind = match method {
                    0x9b => self.indexed(first, value, format),
                    _ => DrawKind::Array { first, count: value },
                };
                let instances = if control >> 9 & 1 == 1 { self.register(class, 0x99) } else { 1 };
                if instances != 0 {
                    self.draw(kind, control & 15, Some(instances));
                }
            }
            0x485 | 0x486 | 0x5f9..=0x5fe => {
                let next = method == 0x486 || method >= 0x5fc;
                self.instance(u32::from(next));
                let (first, count) = (value & 0xffff, value >> 16 & 0xfff);
                let kind = match method {
                    0x485 | 0x486 => DrawKind::Array { first, count },
                    0x5f9 | 0x5fc => self.indexed(first, count, 2),
                    0x5fa | 0x5fd => self.indexed(first, count, 1),
                    _ => self.indexed(first, count, 0),
                };
                if count != 0 {
                    self.draw(kind, value >> 28, None);
                }
            }
            0xc1 | 0x48f => {
                let name = class.names().get(method).unwrap_or_default();
                self.shared.missing(&format!("draws with {name}"));
            }
            0x674 => {
                self.shared.counts.clears += 1;
                if self.on() {
                    let clear = Clear { flags: value, layers: 1 };
                    self.render(class, |renderer, state| renderer.clear(state, &clear));
                }
            }
            0x54c => match counter(value & 31) {
                Some(counter) => {
                    (self.shared.busy, self.shared.sent) = (true, false);
                    self.shared.renderer.reset_counter(counter);
                }
                None => self.shared.unknown(format!("a reset of counter {:#x}", value & 31)),
            },
            0x378 => self.wait_for_idle(),
            0xb2 => self.shared.increment(value & 0xfff),
            0x904 | 0x90c | 0x914 | 0x91c | 0x924 => {
                let buffer = (
                    GpuVa(self.address(class, 0x8e1, 0x8e2)),
                    self.register(class, 0x8e0) & 0x1_ffff,
                );
                let group = usize::from(method - 0x904) / 8;
                let slot = (value >> 4 & 31) as usize;
                let buffer = (value & 1 == 1).then_some(buffer);
                if std::mem::replace(&mut self.channel.constants[group][slot], buffer) != buffer {
                    self.channel.dirty = self.channel.dirty | Dirty::CONSTANTS;
                }
            }
            // The offset is in bytes and goes on with each word (from Lichii).
            0x142 => {
                let selector = &mut self.channel.registers[class as usize][0x141];
                let (table, at) = ((*selector & 7) as usize, (*selector >> 8 & 0xff) as usize);
                *selector = *selector & !0xff00 | ((at as u32 + 4) & 0xff) << 8;
                let tables = self.channel.root_tables.get_or_insert_with(|| Box::new([[0; 64]; 8]));
                if std::mem::replace(&mut tables[table][at / 4], value) != value {
                    self.channel.dirty = self.channel.dirty | Dirty::CONSTANTS;
                }
            }
            // Asks the front end's own processor for something, and macros then wait for this register. Lichii's guess.
            0x8c4 => self.channel.registers[class as usize][0xd00] = 1,
            0x8e4..=0x8f3 => {
                let offset = self.register(class, 0x8e3) & 0xffff;
                let at = self.address(class, 0x8e1, 0x8e2) + u64::from(offset);
                self.shared.write(self.channel.space, at, &value.to_le_bytes(), "a constant");
                self.channel.registers[class as usize][0x8e3] = offset + 4;
            }
            _ => self.named(class, method),
        }
    }

    fn compute(&mut self, method: u16, value: u32) {
        let class = Class::Compute;
        let shifted = u64::from(self.register(class, 0xad)) << 8;
        match method {
            0xaf if value >> 1 & 1 == 1 => self.signal(shifted, 2 | value & 1),
            0xb0 => self.signal(shifted, value),
            0x107 => {
                let at = u64::from(self.register(class, 0xc6)) << 40
                    | u64::from(self.register(class, 0xc7)) << 8;
                let words = &self.channel.registers[class as usize][0xc8..0x108];
                let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
                self.shared.write(self.channel.space, at, &bytes, "a compute launch");
                // Word 4 bit 12 says that the last word does not start it. After Lichii.
                let starts = self.register(class, 0xa7) >> 24 & 1 == 1
                    || self.register(class, 0xcc) >> 12 & 1 == 0;
                if starts {
                    self.signal(at, 3);
                }
            }
            _ => self.named(class, method),
        }
    }

    fn signal(&mut self, at: u64, argument: u32) {
        self.render(Class::Compute, |renderer, state| renderer.signal(state, at, argument));
    }

    fn copy(&mut self, value: u32) {
        let class = Class::Copy;
        let space = self.channel.space;
        if value & 3 != 0 {
            self.shared.counts.copies += 1;
            let linear = value >> 7 & 3 == 3 && value >> 10 & 1 == 0;
            let copy =
                |renderer: &mut Queue, state: &mut State<'_>| renderer.copy(state, Copy2d::Copy);
            let done = self.render(class, copy);
            let lines = if value >> 9 & 1 == 1 { self.register(class, 0x107) } else { 1 };
            let from = self.address(class, 0x100, 0x101);
            let to = self.address(class, 0x102, 0x103);
            let pitch = [self.register(class, 0x104), self.register(class, 0x105)]
                .map(|pitch| i64::from(pitch.cast_signed()));
            if done {
                self.shared.counts.linear += 1;
            } else if linear {
                self.shared.counts.linear += 1;
                let mut bytes = vec![0; self.register(class, 0x106) as usize];
                for line in 0..i64::from(lines) {
                    if !self.shared.read(
                        space,
                        from.wrapping_add_signed(line * pitch[0]),
                        &mut bytes,
                    ) {
                        self.shared.unknown("a copy reads where nothing is mapped".into());
                    }
                    self.shared.write_copy(
                        space,
                        to.wrapping_add_signed(line * pitch[1]),
                        &bytes,
                        "a copy",
                    );
                }
            } else {
                self.shared.missing("copies of images, and fills, that the renderer does not do");
            }
        }
        let kind = value >> 3 & 3;
        if kind != 0 {
            let at = self.address(class, 0x90, 0x91);
            let wide = value >> 27 & 1 == 1;
            let mut payload = u64::from(self.register(class, 0x92));
            if wide {
                payload |= u64::from(self.register(class, 0x93)) << 32;
            }
            let way = (value >> 14 & 15) as usize;
            let reduction = (value >> 19 & 1 == 1).then_some(way);
            if kind == 3 || reduction.is_some_and(|way| way > 7) {
                return self.shared.unknown(format!("a copy's semaphore with {value:#x}"));
            }
            let size = match (kind, wide) {
                (2, _) => 4,
                (_, true) => 2,
                _ => 1,
            };
            let reduction = reduction.map(|way| (HOST_REDUCTIONS[way], value >> 18 & 1 == 0));
            self.shared.release(space, at, payload, size, reduction, "a copy's semaphore");
        }
    }
}

/// The counter that `CLEAR_REPORT_VALUE` means, as reports number it. The header numbers the two in other ways.
fn counter(number: u32) -> Option<QueryKind> {
    Some(QueryKind::Primitives(match number {
        0x01 => return Some(QueryKind::SamplesPassed),
        0x03 => 0x1e,
        0x10 => 0x0b,
        0x11 => 0x0d,
        0x12 => 0x01,
        0x13 => 0x03,
        0x15 => 0x05,
        0x16 => 0x1b,
        0x17 => 0x1d,
        0x18 => 0x1f,
        0x1a => 0x07,
        0x1b => 0x09,
        0x1c => 0x0f,
        0x1d => 0x11,
        0x1e => 0x13,
        0x1f => 0x12,
        _ => return None,
    }))
}

/// What a macro reaches.
struct Macro<'a, 'b> {
    context: &'a mut Context<'b>,
    class: Class,
}

impl mme::Host for Macro<'_, '_> {
    fn read(&mut self, method: u32) -> u32 {
        let registers = &self.context.channel.registers[self.class as usize];
        let value = registers.get(method as usize).copied();
        value.unwrap_or_else(|| {
            self.context.shared.unknown(format!("a macro reads register {method:#x}"));
            0
        })
    }

    fn write(&mut self, method: u32, value: u32, fifo: &mut Vec<u32>, data: &mut [u32]) {
        self.context.shared.counts.macro_methods += 1;
        let method = (method & 0xfff) as u16;
        if !(HOST_METHODS..MACROS).contains(&method) {
            return self.context.shared.unknown(format!("a macro sends method {method:#x}"));
        }
        self.context.engine(self.class, method, value, Some(fifo), data);
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::sync::Mutex;

    use nx2_mem::PhysicalMemory;
    use nx2_types::PAddr;

    use crate::renderer::{Dispatch, EngineState, Query, Renderer};

    use super::*;
    use crate::mme::tests::{IDLE, Make};
    use crate::null::{Call, NullRenderer};

    /// Graphics addresses are 0x10_0000 above memory.
    const AT: u32 = 0x10_0000;

    fn with_calls() -> (Gpu, Arc<Mutex<Vec<Call>>>) {
        let physical = PhysicalMemory::new(0x10_0000);
        let calls = Arc::new(Mutex::new(Vec::new()));
        let record = calls.clone();
        let null =
            NullRenderer::new(physical.clone(), move |call| record.lock().unwrap().push(call));
        let memory = Memory { physical, device: None };
        let mut gpu =
            Gpu::new(memory, Arc::new(Counters::default()), Queue::direct(Box::new(null)));
        let mut space = Space::default();
        space.map(GpuVa(AT.into()), 0, 0x10_0000, 0);
        gpu.shared.spaces.insert(1, space);
        for channel in 1..=2 {
            gpu.open(channel, 1);
        }
        (gpu, calls)
    }

    fn gpu() -> Gpu {
        with_calls().0
    }

    /// A header that counts up, and its values.
    fn send(subchannel: u32, method: u32, values: &[u32]) -> Vec<u32> {
        let header = 1 << 29 | (values.len() as u32) << 16 | subchannel << 13 | method;
        [&[header], values].concat()
    }

    fn put(gpu: &Gpu, at: u64, words: &[u32]) {
        for (index, word) in words.iter().enumerate() {
            gpu.shared.memory.physical.write(PAddr(at + index as u64 * 4), *word);
        }
    }

    /// Queues lists, each as an entry whose words are copied. They are in memory too.
    fn submit(gpu: &mut Gpu, channel: i32, lists: &[(u32, Vec<u32>)]) {
        let mut submit = Submit { channel, ..Submit::default() };
        for (at, words) in lists {
            submit.entries.push((words.len() as u64) << 42 | u64::from(*at));
            submit.offsets.push(submit.words.len() as u32);
            submit.words.extend(words);
            put(gpu, u64::from(at - AT), words);
        }
        assert!(gpu.submit(submit));
        gpu.run();
    }

    fn list(gpu: &mut Gpu, channel: i32, parts: &[Vec<u32>]) {
        submit(gpu, channel, &[(AT + channel as u32 * 0x8000, parts.concat())]);
    }

    fn word(gpu: &Gpu, at: u64) -> u32 {
        gpu.shared.memory.physical.read(PAddr(at))
    }

    fn bind() -> Vec<u32> {
        send(0, 0, &[0xc797])
    }

    #[test]
    fn a_channel_stops_at_a_semaphore_until_another_one_writes_it() {
        let mut gpu = gpu();
        let acquire = send(0, 0x17, &[AT + 0x100, 0, 5, 0, 3]);
        list(&mut gpu, 1, &[bind(), acquire, send(0, 0x674, &[1])]);
        assert_eq!((gpu.shared.counts.clears, gpu.shared.counts.holds), (0, 1));
        // Not far enough, then as far as it has to be. The value goes around.
        list(&mut gpu, 2, &[send(0, 0x17, &[AT + 0x100, 0, 0xffff_ffff, 0, 1])]);
        assert_eq!(gpu.shared.counts.clears, 0);
        list(&mut gpu, 2, &[send(0, 0x17, &[AT + 0x100, 0, 6, 0, 1])]);
        assert_eq!(gpu.shared.counts.clears, 1);
        assert!(gpu.channels[&1].hold.is_none() && gpu.shared.unknown.is_empty());
    }

    #[test]
    fn lists_are_read_again_after_a_wait() {
        let mut gpu = gpu();
        let acquire = send(0, 0x17, &[AT + 0x100, 0, 1, 0, 0]);
        let old = [bind(), acquire, send(0, 0x674, &[1])].concat();
        let mut new = old.clone();
        // A copy with no clear in it comes to lie there while the channel waits.
        new[old.len() - 2..].fill(0);
        submit(&mut gpu, 1, &[(AT + 0x1000, old), (AT + 0x2000, send(0, 0x674, &[1]))]);
        put(&gpu, 0x1000, &new);
        put(&gpu, 0x2000, &[0, 0]);
        list(&mut gpu, 2, &[send(0, 0x17, &[AT + 0x100, 0, 1, 0, 1])]);
        assert_eq!((gpu.channels[&1].waiting(), gpu.shared.counts.clears), (0, 0));
    }

    #[test]
    fn a_syncpoint_goes_up_and_lets_a_channel_go_on() {
        let mut gpu = gpu();
        list(&mut gpu, 1, &[bind(), send(0, 0x1c, &[2, 7 << 8]), send(0, 0x674, &[1])]);
        for clears in 0..2 {
            assert_eq!(gpu.shared.counts.clears, clears / 2);
            list(&mut gpu, 2, &[send(0, 0x1d, &[7 << 8 | 1])]);
        }
        assert_eq!((gpu.shared.syncpoints.value(7), gpu.shared.counts.clears), (2, 1));
    }

    #[test]
    fn a_release_writes_one_two_or_four_words() {
        let mut gpu = gpu();
        gpu.shared.memory.physical.copy_in(PAddr(0x100), &[0xff; 0x40]);
        let release = |at: u32, how: u32| send(0, 0x17, &[AT + at, 0, 1, 2, how]);
        let ways = [release(0x100, 1), release(0x110, 1 | 1 << 24), release(0x120, 1 | 1 << 25)];
        list(&mut gpu, 1, &ways);
        assert_eq!([0x100, 0x104].map(|at| word(&gpu, at)), [1, u32::MAX]);
        assert_eq!([0x110, 0x114, 0x118].map(|at| word(&gpu, at)), [1, 2, u32::MAX]);
        // The upper half of a payload of 32 bits is zero, and the time is behind it.
        assert_eq!([0x120, 0x124, 0x12c].map(|at| word(&gpu, at)), [1, 0, 0]);
        // The larger one stays: IMAX without a sign.
        list(&mut gpu, 1, &[send(0, 0x17, &[AT + 0x110, 0, 9, 0, 6 | 1 << 27 | 1 << 31])]);
        assert_eq!(word(&gpu, 0x110), 9);
    }

    #[test]
    fn a_method_goes_on_in_the_next_entry_wherever_that_is() {
        let mut gpu = gpu();
        let header = 3 << 29 | 3 << 16 | 0x674;
        let lists = [
            (AT, [bind(), vec![header, 1]].concat()),
            (AT + 0x800, vec![1, 1]),
            (AT + 0x40, bind()),
        ];
        submit(&mut gpu, 1, &lists);
        let counts = gpu.shared.counts;
        assert_eq!((counts.clears, counts.carried, counts.carried_apart), (3, 1, 1));
        assert!(gpu.shared.unknown.is_empty());
    }

    #[test]
    fn a_macro_runs_with_its_last_parameter_and_draws() {
        let mut gpu = gpu();
        // Sends its two parameters to 0x35e, the number of vertices, and 0x35f.
        let start = Make {
            end: true,
            lanes: [(0, 24, 24, 24, 0x135e), IDLE.lanes[1]],
            out: [(5, 3), (0, 4)],
            ..IDLE
        };
        let mut code = vec![2];
        code.extend(start.words().into_iter().chain(IDLE.words()));
        let load = 5 << 29 | (code.len() as u32) << 16 | 0x45;
        list(
            &mut gpu,
            1,
            &[bind(), [vec![load], code].concat(), send(0, 0x47, &[3, 2]), send(0, 0x586, &[4])],
        );
        let call = 5 << 29 | 2 << 16 | 0xe06;
        submit(&mut gpu, 1, &[(AT, vec![call, 3]), (AT, vec![0]), (AT, send(0, 0x585, &[0]))]);
        let counts = gpu.shared.counts;
        assert_eq!((counts.macros, counts.macro_methods, counts.draws), (1, 2, 1));
        assert_eq!(gpu.shared.unknown.keys().next().map(String::as_str), None);
    }

    #[test]
    fn uploads_constants_and_linear_copies_reach_memory() {
        let mut gpu = gpu();
        let upload = [
            send(0, 0x60, &[5, 2, 0, AT + 0x1000, 0x10]),
            send(0, 0x6c, &[1]),
            // Two lines of 5 bytes, one right behind the other.
            send(0, 0x6d, &[0x0403_0201]),
            send(0, 0x6d, &[0x1312_1105]),
            send(0, 0x6d, &[0x1514]),
        ];
        list(&mut gpu, 1, &[vec![bind()], upload.to_vec()].concat());
        assert_eq!(
            [0x1000, 0x1004, 0x1010, 0x1014].map(|at| word(&gpu, at)),
            [0x0403_0201, 5, 0x1413_1211, 0x15]
        );
        let constant = [send(0, 0x8e1, &[0, AT + 0x2000, 8]), send(0, 0x8e4, &[7, 8])];
        list(&mut gpu, 1, &constant);
        assert_eq!([0x2008, 0x200c].map(|at| word(&gpu, at)), [7, 8]);
        let copy = [
            send(4, 0, &[0xc7b5]),
            send(4, 0x100, &[0, AT + 0x1000, 0, AT + 0x3000, 0x10, 0x20, 5, 2]),
            send(4, 0x90, &[0, AT + 0x4000, 3]),
            send(4, 0xc0, &[1 | 1 << 3 | 3 << 7 | 1 << 9]),
        ];
        list(&mut gpu, 1, &copy);
        assert_eq!(
            [0x3000, 0x3004, 0x3020, 0x4000].map(|at| word(&gpu, at)),
            [0x0403_0201, 5, 0x1413_1211, 3]
        );
        assert!(gpu.shared.unknown.is_empty(), "{:?}", gpu.shared.unknown);
    }

    /// The draws among the calls, and what counts as changed in each.
    fn draws(calls: &Mutex<Vec<Call>>) -> Vec<(DrawKind, u32, u32, u32, Dirty)> {
        let calls = std::mem::take(&mut *calls.lock().unwrap());
        let draw = |call| match call {
            Call::Draw { kind, topology, first_instance, instances, dirty, .. } => {
                Some((kind, topology, first_instance, instances, dirty))
            }
            _ => None,
        };
        calls.into_iter().filter_map(draw).collect()
    }

    #[test]
    fn each_way_to_draw_reaches_the_renderer() {
        let (mut gpu, calls) = with_calls();
        let array = |first, count| DrawKind::Array { first, count };
        let indexed =
            |first, count, format| DrawKind::Indexed { first, count, base_vertex: -2, format };
        let base = send(0, 0x50d, &[-2_i32 as u32, 10]);
        let begin = |how: u32| send(0, 0x586, &[how << 26 | 5]);
        let end = || send(0, 0x585, &[0]);
        list(
            &mut gpu,
            1,
            &[
                bind(),
                base,
                begin(0),
                send(0, 0x35d, &[3, 6]),
                end(),
                send(0, 0x5f6, &[1]),
                begin(0),
                send(0, 0x5f7, &[4, 9]),
                end(),
                begin(0),
                send(0, 0x57c, &[2 << 16 | 1]),
                send(0, 0x57a, &[3]),
                end(),
                // Three instances of lines, at once.
                send(0, 0x98, &[1 << 9 | 1, 3]),
                send(0, 0x9c, &[7, 8]),
                // A small draw of indices of 8 bits.
                send(0, 0x5fb, &[4 << 28 | 3 << 16 | 2]),
            ],
        );
        let drawn: Vec<_> = draws(&calls).into_iter().map(|it| (it.0, it.1, it.2, it.3)).collect();
        assert_eq!(
            drawn,
            [
                (array(3, 6), 5, 10, 1),
                (indexed(4, 9, IndexFormat::U16), 5, 10, 1),
                (DrawKind::Inline { format: IndexFormat::U32, count: 3 }, 5, 10, 1),
                (array(7, 8), 1, 10, 3),
                (indexed(2, 3, IndexFormat::U8), 4, 10, 1),
            ]
        );
        list(&mut gpu, 1, &[send(0, 0x453, &[1]), begin(0), send(0, 0x35d, &[0, 2]), end()]);
        assert_eq!(draws(&calls)[0].0, DrawKind::Mesh { first: 0, count: 2 });
        assert!(gpu.shared.unknown.is_empty(), "{:?}", gpu.shared.unknown);
    }

    #[test]
    fn the_same_draw_for_the_next_instances_is_one_call() {
        let (mut gpu, calls) = with_calls();
        let draw = |how: u32| {
            [send(0, 0x586, &[how << 26]), send(0, 0x35d, &[0, 3]), send(0, 0x585, &[0])].concat()
        };
        // Then a change of the culling between two instances, and a new first instance.
        let change = send(0, 0x646, &[1]);
        list(&mut gpu, 1, &[bind(), draw(0), draw(1), draw(1), change, draw(1), draw(0)]);
        let instances: Vec<_> = draws(&calls).iter().map(|it| (it.2, it.3, it.4)).collect();
        assert_eq!(instances, [(0, 3, Dirty::ALL), (3, 1, Dirty::RASTERIZER), (0, 1, Dirty(0)),]);
        assert_eq!((gpu.shared.counts.draws, gpu.shared.counts.repeats), (5, 3));
    }

    #[test]
    fn a_condition_in_memory_switches_draws_and_clears_off() {
        let (mut gpu, calls) = with_calls();
        let clear = || send(0, 0x674, &[0x3c]);
        let equal = send(0, 0x554, &[0, AT + 0x100, 3]);
        list(&mut gpu, 1, &[bind(), equal, clear()]);
        gpu.shared.memory.physical.write(PAddr(0x110), 1u32);
        list(&mut gpu, 1, &[clear(), send(0, 0x556, &[4]), clear(), send(0, 0x651, &[2]), clear()]);
        let clears = |call: &&Call| matches!(call, Call::Clear { .. });
        assert_eq!(calls.lock().unwrap().iter().filter(clears).count(), 2);
        assert_eq!((gpu.shared.counts.clears, gpu.shared.counts.off), (4, 2));
    }

    /// Looks up a constant buffer of each kind, a mapping and a page kind.
    #[derive(Default)]
    struct Looks {
        found: Arc<Mutex<Vec<Found>>>,
        /// Words that are not in memory yet, and where they go.
        late: HashMap<PAddr, u32>,
    }
    type Found = (Option<(GpuVa, u32)>, Option<(PAddr, u64)>, u8);

    impl Looks {
        fn look(&self, state: &dyn EngineState, stage: crate::ShaderStage) {
            let bound = state.constant_buffer(stage, 3);
            assert_eq!(state.constant_buffer(stage, 4), None);
            let at = GpuVa(u64::from(AT) + 0x10);
            self.found.lock().unwrap().push((bound, state.translate(at), state.page_kind(at)));
        }
    }

    impl Renderer for Looks {
        fn draw(&mut self, state: &mut dyn EngineState, _: &Draw<'_>) {
            self.look(state, crate::ShaderStage::Fragment);
        }
        fn clear(&mut self, _: &mut dyn EngineState, _: &Clear) {}
        fn dispatch(&mut self, state: &mut dyn EngineState, _: &Dispatch<'_>) {
            self.look(state, crate::ShaderStage::Compute);
        }
        fn copy(&mut self, _: &mut dyn EngineState, _: Copy2d) -> bool {
            true
        }
        fn inline_write(&mut self, _: PAddr, _: &[u8]) {}
        fn query(&mut self, _: &Query) {}
        fn fence(&mut self, done: Box<dyn FnOnce() + Send>) {
            done();
        }
        fn wait_for_idle(&mut self) {}
        fn submit(&mut self) {}
        fn latest(&mut self, at: PAddr, out: &mut [u8]) -> bool {
            let Some(word) = self.late.get(&at) else { return false };
            out.copy_from_slice(&word.to_le_bytes());
            true
        }
        fn flush(&mut self, _: PAddr, _: u64) {}
        fn invalidate(&mut self, _: PAddr, _: u64) {}
        fn present(
            &mut self,
            _: &[crate::Layer],
            _: &[nx2_types::Fence],
            _: &dyn Fn(&crate::Layer) -> Option<PAddr>,
        ) {
        }
        fn read_frame(&mut self) -> Option<crate::Frame> {
            None
        }
    }

    #[test]
    fn a_list_behind_one_that_waits_has_what_was_written_before_the_wait() {
        let mut gpu = gpu();
        // Memory still has the old words of two lists of one word. Lists that are fetched together ask once.
        let late = HashMap::from([(PAddr(0x2000), 7), (PAddr(0x3000), 8)]);
        gpu.shared.renderer = Queue::direct(Box::new(Looks { late, ..Looks::default() }));
        let first = [bind(), send(0, 0x674, &[0]), vec![1 << 29 | 2 << 16 | 0x80]].concat();
        put(&gpu, 0x1000, &first);
        let entry = |at: u32, words: usize| (words as u64) << 42 | u64::from(AT + at);
        let entries =
            vec![entry(0x1000, first.len()) | 1 << 63, entry(0x2000, 1), entry(0x3000, 1)];
        assert!(gpu.submit(Submit { channel: 1, entries, ..Submit::default() }));
        gpu.shared.busy = true;
        gpu.run();
        let registers = &gpu.channels[&1].registers[Class::Threed as usize];
        assert_eq!((registers[0x80], registers[0x81]), (7, 8));
        assert_eq!(gpu.shared.counts.fetches, 1);
    }

    #[test]
    fn a_register_that_is_replayed_unwritten_keeps_its_first_value() {
        let mut gpu = gpu();
        // Mode 3 puts what was tracked in place of the value that comes.
        list(&mut gpu, 1, &[bind(), send(0, 0x49, &[3]), send(0, 0x15cc / 4, &[0])]);
        assert_eq!(gpu.channels[&1].registers[Class::Threed as usize][0x15cc / 4], 1 << 16);
    }

    #[test]
    fn counters_start_again_and_root_tables_fill_up() {
        let (mut gpu, calls) = with_calls();
        // Samples, and primitives that streaming output wrote.
        list(&mut gpu, 1, &[bind(), send(0, 0x54c, &[1]), send(0, 0x54c, &[0x10])]);
        let resets: Vec<_> = std::mem::take(&mut *calls.lock().unwrap());
        assert_eq!(
            resets[..2],
            [
                Call::ResetCounter(QueryKind::SamplesPassed),
                Call::ResetCounter(QueryKind::Primitives(0x0b)),
            ]
        );
        assert!(gpu.channels[&1].root_tables.is_none());
        let load = |value| send(0, 0x142, &[value]);
        list(&mut gpu, 1, &[send(0, 0x141, &[0xf8 << 8 | 3]), load(7), load(8), load(9)]);
        let table = gpu.channels[&1].root_tables.as_ref().unwrap()[3];
        assert_eq!((table[62], table[63], table[0]), (7, 8, 9));
        assert!(gpu.shared.unknown.is_empty(), "{:?}", gpu.shared.unknown);
    }

    #[test]
    fn the_origin_of_a_copy_is_what_was_written_last() {
        let mut gpu = gpu();
        list(
            &mut gpu,
            1,
            &[
                send(4, 0, &[0xc7b5]),
                send(4, 0x1c8, &[7 << 16 | 3]),
                send(4, 0x1d1, &[1, 2]),
                send(4, 0x1cf, &[9 << 16 | 8]),
                send(4, 0x1d2, &[0x1_0005]),
            ],
        );
        let registers = &gpu.channels[&1].registers[Class::Copy as usize];
        assert_eq!(registers[0x1d1..0x1d5], [8, 0x1_0005, 3, 7]);
    }

    #[test]
    fn a_copy_flushes_both_ranges_and_then_writes() {
        let (mut gpu, calls) = with_calls();
        gpu.shared.memory.physical.write(PAddr(0x100), 5u32);
        list(
            &mut gpu,
            1,
            &[
                send(4, 0, &[0xc7b5]),
                send(4, 0x100, &[0, AT + 0x100, 0, AT + 0x200, 0, 0, 4, 1]),
                send(4, 0xc0, &[3 << 7 | 1]),
            ],
        );
        assert_eq!(gpu.shared.memory.physical.read::<u32>(PAddr(0x200)), 5);
        let calls = calls.lock().unwrap();
        let at = |call| calls.iter().position(|it| *it == call).expect("it is called");
        let flush = |at| Call::Flush { at: PAddr(at), size: 4 };
        let order = [at(flush(0x100)), at(flush(0x200))];
        assert!(order[0] < order[1]);
        assert!(order[1] < at(Call::Invalidate { at: PAddr(0x200), size: 4 }));
    }

    #[test]
    fn a_renderer_finds_constants_and_memory() {
        let mut gpu = gpu();
        let found = Arc::new(Mutex::new(Vec::new()));
        gpu.shared.renderer =
            Queue::direct(Box::new(Looks { found: found.clone(), ..Looks::default() }));
        gpu.shared.spaces.get_mut(&1).unwrap().set_kind(GpuVa(AT.into()), 0x1000, 6);
        let mut qmd = vec![0; 64];
        (qmd[12], qmd[13], qmd[14], qmd[18], qmd[20]) = (4, 1, 1, 0x30, 1 << 3);
        (qmd[38], qmd[39]) = (0x4000, 0x20 << 19 | 1);
        // The launch is written by hand, since this renderer writes nothing.
        put(&gpu, 0x1000, &qmd);
        list(
            &mut gpu,
            1,
            &[
                bind(),
                // The pixel stage uses the group 2, whose slot 3 has a buffer.
                send(0, 0x804 + 5 * 16, &[2]),
                send(0, 0x8e0, &[0x100, 1, 0x3000]),
                send(0, 0x904 + 2 * 8, &[3 << 4 | 1]),
                send(0, 0x586, &[0]),
                send(0, 0x35d, &[0, 3]),
                send(0, 0x585, &[0]),
                send(1, 0, &[0xc7c0]),
                send(1, 0xad, &[(AT + 0x1000) >> 8]),
                send(1, 0xb0, &[3]),
            ],
        );
        let memory = Some((PAddr(0x10), 0xff0));
        assert_eq!(
            *found.lock().unwrap(),
            [
                (Some((GpuVa(0x1_0000_3000), 0x100)), memory, 6),
                (Some((GpuVa(0x1_0000_4000), 0x200)), memory, 6),
            ]
        );
        assert!(gpu.shared.unknown.is_empty(), "{:?}", gpu.shared.unknown);
    }

    #[test]
    fn a_program_has_its_stages_constants_before_any_are_chosen() {
        let mut gpu = gpu();
        let found = Arc::new(Mutex::new(Vec::new()));
        gpu.shared.renderer =
            Queue::direct(Box::new(Looks { found: found.clone(), ..Looks::default() }));
        list(
            &mut gpu,
            1,
            &[
                bind(),
                // The slot 3 of the vertex stage, and that of the pixel stage.
                send(0, 0x8e0, &[0x200, 1, 0x5000]),
                send(0, 0x904, &[3 << 4 | 1]),
                send(0, 0x8e0, &[0x100, 1, 0x3000]),
                send(0, 0x904 + 4 * 8, &[3 << 4 | 1]),
                send(0, 0x586, &[0]),
                send(0, 0x35d, &[0, 3]),
                send(0, 0x585, &[0]),
            ],
        );
        let found = found.lock().unwrap();
        assert_eq!(found[0].0, Some((GpuVa(0x1_0000_3000), 0x100)));
    }

    #[test]
    fn a_launch_is_counted_when_it_has_work() {
        let mut gpu = gpu();
        let mut qmd = vec![0; 64];
        (qmd[12], qmd[13], qmd[14], qmd[18]) = (4, 1, 1, 0x30);
        let inline = |at: u32, qmd: &[u32]| {
            [send(1, 0xc6, &[0, (AT + at) >> 8]), send(1, 0xc8, qmd)].concat()
        };
        list(&mut gpu, 1, &[send(1, 0, &[0xc7c0]), inline(0x1000, &qmd)]);
        qmd[12] = 0;
        list(&mut gpu, 1, &[inline(0x1000, &qmd)]);
        assert_eq!((gpu.shared.counts.dispatches, gpu.shared.counts.empty), (1, 1));
        assert!(gpu.shared.unknown.is_empty());
    }

    #[test]
    fn what_is_not_understood_is_counted_by_name_and_stops_a_strict_run() {
        let wrong = [bind(), send(0, 0x3df, &[0, 0]), send(3, 0x100, &[0]), send(0, 0, &[0x1234])];
        let mut gpu = gpu();
        list(&mut gpu, 1, &wrong);
        let unknown: Vec<_> = gpu.shared.unknown.into_iter().collect();
        assert_eq!(
            unknown,
            [
                ("Threed method 0x3df without a name".to_owned(), 1),
                ("Threed method 0x3e0 without a name".to_owned(), 1),
                ("methods on subchannel 3 without a class".to_owned(), 1),
                ("the class 0x1234".to_owned(), 1),
            ]
        );
        let mut gpu = self::gpu();
        gpu.shared.strict = true;
        list(&mut gpu, 1, &wrong);
        assert_eq!(gpu.shared.stopped.as_deref(), Some("Threed method 0x3df without a name"));
        assert_eq!(gpu.shared.unknown.len(), 1);
    }

    #[test]
    fn a_state_of_another_size_is_refused() {
        let mut gpu = gpu();
        for kind in (1..=7).chain([11]) {
            assert!(gpu.restore(kind, 1, &[0; 100]).is_err(), "{kind}");
        }
        assert!(gpu.restore(2, 9, &[0; 45196]).is_err());
        let mut state = vec![0; 9852];
        // The next method, how many values it needs, and what the first subchannel is bound to.
        state[0..2].copy_from_slice(&0x674_u16.to_le_bytes());
        state[8] = 2;
        let bound = (19 + 0x800 + 0x7f + 0x105) * 4;
        state[bound..bound + 4].copy_from_slice(&0xb197_u32.to_le_bytes());
        state[32] = 1;
        gpu.restore(1, 1, &state).unwrap();
        list(&mut gpu, 1, &[vec![1, 1]]);
        assert_eq!(gpu.shared.counts.clears, 2);
    }
}
