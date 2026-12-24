//! Goes through command lists without a graphics processor. Semaphores are released and waited for, and syncpoints go up,
//! so that the game goes on. Nothing is drawn, copied or computed, and what was left out is counted.
//!
//! The formats are from NVIDIA's published class headers (open-gpu-doc: `clc76f.h`, `clc797.h`, `clc7c0.h`, `clc7b5.h`,
//! `cl902d.h`). Those for `A140` are the ones that `clc797.h` has for the same methods.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::sync::atomic::{Ordering, fence};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use nx2_gpu::{Present, SpaceId, Syncpoints};
use nx2_mem::PhysicalMemory;
use nx2_types::{COUNTER_HZ, Clock, Fence, GpuVa};

use crate::spaces::{Space, What};

/// How long a thread waits until it looks again at a value in memory: nobody says when the game changes it.
const LOOK_AGAIN: Duration = Duration::from_micros(300);
/// Subchannels, and methods for each.
const SUBCHANNELS: usize = 8;
const METHODS: usize = 0x1000;
/// Methods below this are for the channel, whatever the subchannel is.
const HOST_METHODS: u32 = 0x40;

type Call = Box<dyn FnOnce() + Send>;

/// Command lists that were handed in together.
pub struct Job {
    pub space: Arc<Mutex<Space>>,
    pub space_id: SpaceId,
    pub entries: Vec<u64>,
    pub wait: Vec<Fence>,
    pub raise: Vec<(u32, u32)>,
}

#[derive(Default)]
struct Channel {
    jobs: VecDeque<(u64, Arc<Job>)>,
    closed: bool,
    /// What it waits for.
    waits: Option<String>,
}

/// What was done and what was left out.
#[derive(Default)]
struct Counts {
    jobs: u64,
    lists: u64,
    released: u64,
    acquired: u64,
    raised: u64,
    presents: u64,
    /// Releases to address 0.
    nowhere: u64,
    /// Values written in place of a dispatch.
    copied: u64,
    /// Results of queries, all zero.
    reports: u64,
    /// Methods that were left out, for each class, and what they would have started.
    methods: BTreeMap<u32, u64>,
    starts: BTreeMap<(u32, &'static str), u64>,
}

#[derive(Default)]
struct Queue {
    channels: BTreeMap<u32, Channel>,
    /// The number of the last job, and calls that wait for all jobs of a space up to a number.
    last: u64,
    afters: Vec<(SpaceId, u64, Call)>,
    presents: VecDeque<Present>,
    counts: Counts,
    unknown: HashSet<String>,
    /// First pages' words that command lists release themselves.
    direct: HashSet<(SpaceId, u64)>,
    changed: bool,
    stop: bool,
}

/// The queues of all channels, and what the thread that goes through them needs.
pub struct Walk {
    queue: Mutex<Queue>,
    bell: Condvar,
    counters: Arc<dyn Syncpoints>,
    memory: PhysicalMemory,
    clock: Arc<dyn Clock>,
}

/// How a released semaphore lies in memory. The payload has 32 or 64 bits.
enum Shape {
    Word,
    TwoWords,
    /// The payload in 8 bytes, then the time.
    WithTime,
}

/// When a semaphore lets the channel go on.
#[derive(Clone, Copy, Debug)]
enum Until {
    Equal,
    AtLeast,
    /// At least, for a counter that starts again at zero.
    Reached,
    AnyBit,
    NoBit,
}

struct Acquire {
    at: GpuVa,
    value: u64,
    wide: bool,
    until: Until,
}

enum Hold {
    Semaphore(Acquire),
    Syncpoint(Fence),
}

/// Methods that follow a header.
struct Group {
    mode: u32,
    left: u32,
    subchannel: usize,
    method: u32,
}

/// Where a channel is in its lists.
struct Reader {
    started: bool,
    entry: usize,
    word: u64,
    group: Option<Group>,
    hold: Option<Hold>,
    registers: Vec<u32>,
    classes: [u32; SUBCHANNELS],
}

impl Default for Reader {
    fn default() -> Self {
        Self {
            started: false,
            entry: 0,
            word: 0,
            group: None,
            hold: None,
            registers: vec![0; SUBCHANNELS * METHODS],
            classes: [0; SUBCHANNELS],
        }
    }
}

/// The address and the number of words of a list.
pub const fn list(entry: u64) -> (u64, u64) {
    (entry & 0xff_ffff_fffc, entry >> 42 & 0x1f_ffff)
}

/// What a method of an engine starts.
const fn start_of(class: u32, method: u32) -> Option<&'static str> {
    Some(match (class & 0xff, method) {
        (0x97, 0xe00..) if method & 1 == 0 => "macros",
        // END, the four that draw with one method, DRAW_AUTO and DRAW_ZERO_INDEX.
        (0x97, 0x585 | 0x9b | 0x9d | 0x485 | 0x486 | 0x48f | 0xc1) => "draws",
        (0x97, 0x674) => "clears",
        (0xc0, 0xaf | 0xb0) => "dispatches",
        (0x97 | 0xc0 | 0x40, 0x6c) => "uploads",
        (0xb5, 0xc0) => "copies",
        (0x2d, 0x237) => "blits",
        _ => return None,
    })
}

const fn wide(low: u32, high: u32) -> u64 {
    (high as u64) << 32 | low as u64
}

impl Walk {
    /// Starts the thread. It ends with [`Walk::stop`].
    pub fn start(
        counters: Arc<dyn Syncpoints>,
        memory: PhysicalMemory,
        clock: Arc<dyn Clock>,
    ) -> Arc<Self> {
        let (queue, bell) = (Mutex::default(), Condvar::new());
        let this = Arc::new(Self { queue, bell, counters, memory, clock });
        let walk = this.clone();
        std::thread::spawn(move || walk.work());
        this
    }

    fn queue(&self) -> MutexGuard<'_, Queue> {
        self.queue.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn change(&self, f: impl FnOnce(&mut Queue)) {
        let mut queue = self.queue();
        f(&mut queue);
        queue.changed = true;
        self.bell.notify_all();
    }

    pub fn stop(&self) {
        self.change(|queue| queue.stop = true);
    }
    pub fn submit(&self, channel: u32, job: Job) {
        self.change(|queue| {
            queue.last += 1;
            let number = queue.last;
            queue.channels.entry(channel).or_default().jobs.push_back((number, Arc::new(job)));
        });
    }
    pub fn close(&self, channel: u32) {
        self.change(|queue| queue.channels.entry(channel).or_default().closed = true);
    }
    pub fn present(&self, present: Present) {
        self.change(|queue| queue.presents.push_back(present));
    }
    /// Calls `f` when the jobs of the space are done.
    pub fn after(&self, space: SpaceId, f: Call) {
        let mut queue = self.queue();
        if !queue.stop && queue.busy(space, queue.last) {
            let last = queue.last;
            queue.afters.push((space, last, f));
        } else {
            drop(queue);
            f();
        }
    }

    /// What was done and what was left out, in words.
    pub fn report(&self) -> String {
        let queue = self.queue();
        let counts = &queue.counts;
        let mut text = format!(
            "nothing was drawn, copied or computed. {} submissions with {} lists: {} semaphores released, {} written in place of dispatches, \
             {} acquired, {} \
             syncpoints raised, {} query results as zero, {} releases to address 0 left out. {} pictures not shown",
            counts.jobs,
            counts.lists,
            counts.released,
            counts.copied,
            counts.acquired,
            counts.raised,
            counts.reports,
            counts.nowhere,
            counts.presents,
        );
        for (class, count) in &counts.methods {
            text += &format!("\nleft out for class {class:04X}: {count} methods");
            for ((_, what), count) in counts.starts.range((*class, "")..(*class + 1, "")) {
                text += &format!(", {count} {what}");
            }
        }
        for (channel, state) in &queue.channels {
            if let Some(what) = &state.waits {
                text += &format!("\nchannel {channel} waits for {what}");
            }
        }
        text
    }

    /// Notes something that is not understood, once.
    fn unknown(&self, what: String) {
        if !self.queue().unknown.contains(&what) {
            eprintln!("no drawing, not understood: {what}");
            self.queue().unknown.insert(what);
        }
    }

    fn work(&self) {
        let mut readers = HashMap::<u32, Reader>::new();
        let mut screen = Screen::new();
        loop {
            let fronts: Vec<_> = {
                let mut queue = self.queue();
                if queue.stop {
                    break;
                }
                queue.changed = false;
                queue.channels.retain(|number, channel| {
                    let gone = channel.closed && channel.jobs.is_empty();
                    if gone {
                        readers.remove(number);
                    }
                    !gone
                });
                let front = |(&number, channel): (&u32, &Channel)| {
                    Some((number, channel.jobs.front()?.1.clone()))
                };
                queue.channels.iter().filter_map(front).collect()
            };
            let mut moved = false;
            let mut waiting = !fronts.is_empty();
            for (channel, job) in fronts {
                let reader = readers.entry(channel).or_default();
                let held = reader.hold.as_ref().map(Hold::name);
                if self.walk(reader, &job) {
                    self.end(channel, &job);
                    moved = true;
                } else if held != reader.hold.as_ref().map(Hold::name) {
                    let waits = reader.hold.as_ref().map(Hold::name);
                    self.queue().channels.entry(channel).or_default().waits = waits;
                }
            }
            moved |= self.show(&mut screen);
            let queue = self.queue();
            waiting |= !queue.presents.is_empty();
            if moved || queue.changed {
                continue;
            }
            let idle = |queue: &mut Queue| !queue.changed;
            if waiting {
                drop(self.bell.wait_timeout_while(queue, LOOK_AGAIN, idle));
            } else {
                drop(self.bell.wait_while(queue, idle));
            }
        }
        // Whoever waits for an image gets it back.
        let presents = std::mem::take(&mut self.queue().presents);
        screen.release();
        presents.into_iter().for_each(|present| (present.released)());
    }

    fn end(&self, channel: u32, job: &Job) {
        for &(id, count) in &job.raise {
            (0..count).for_each(|_| self.counters.increment(id));
        }
        let mut queue = self.queue();
        queue.counts.jobs += 1;
        queue.counts.lists += job.entries.len() as u64;
        queue.counts.raised += job.raise.iter().map(|&(_, count)| u64::from(count)).sum::<u64>();
        let state = queue.channels.entry(channel).or_default();
        state.jobs.pop_front();
        state.waits = None;
        let mut afters = std::mem::take(&mut queue.afters);
        let done: Vec<_> = afters
            .extract_if(.., |(space, last, _)| *space == job.space_id && !queue.busy(*space, *last))
            .collect();
        queue.afters = afters;
        drop(queue);
        done.into_iter().for_each(|(_, _, f)| f());
    }

    /// Shows the next picture when it is ready and the one before was there long enough.
    fn show(&self, screen: &mut Screen) -> bool {
        let refresh = (screen.start.elapsed().as_nanos() * 60 / 1_000_000_000) as u64;
        let present = {
            let mut queue = self.queue();
            let Some(present) = queue.presents.front() else { return false };
            let ready = present.fences.iter().all(|fence| self.reached(*fence));
            if !ready || refresh < screen.until {
                return false;
            }
            queue.counts.presents += 1;
            queue.presents.pop_front().expect("it was just there")
        };
        (present.shown)(self.clock.ticks());
        screen.release();
        screen.until = refresh + u64::from(present.refreshes);
        screen.released = Some(present.released);
        true
    }

    fn reached(&self, fence: Fence) -> bool {
        fence.reached(self.counters.value(fence.id))
    }

    /// Goes on with the front job of a channel. Whether it is done.
    fn walk(&self, reader: &mut Reader, job: &Job) -> bool {
        if !reader.started {
            if !job.wait.iter().all(|fence| self.reached(*fence)) {
                return false;
            }
            (reader.started, reader.entry, reader.word) = (true, 0, 0);
        }
        let mut counts = Counts::default();
        let done = loop {
            if let Some(hold) = &reader.hold {
                let go = match hold {
                    Hold::Syncpoint(fence) => self.reached(*fence),
                    Hold::Semaphore(acquire) => self.met(job, acquire),
                };
                if !go {
                    break false;
                }
                reader.hold = None;
                counts.acquired += 1;
            }
            let Some(&entry) = job.entries.get(reader.entry) else {
                reader.started = false;
                break true;
            };
            let (at, size) = list(entry);
            if reader.word == 0 && (entry & 1 == 1 || size == 0 && entry >> 32 & 0xff != 0) {
                self.unknown(format!("the kind of entry {:#x}", entry & 0xff_0000_0001));
            }
            if reader.word >= size {
                (reader.entry, reader.word) = (reader.entry + 1, 0);
                continue;
            }
            let Some(word) = self.word(job, GpuVa(at + reader.word * 4)) else {
                self.unknown("a command list where nothing is mapped".into());
                (reader.entry, reader.word) = (reader.entry + 1, 0);
                continue;
            };
            reader.word += 1;
            if reader.group.is_some() {
                self.data(reader, job, word, &mut counts);
            } else {
                self.header(reader, job, word, size, &mut counts);
            }
        };
        self.queue().counts.add(counts);
        done
    }

    fn word(&self, job: &Job, at: GpuVa) -> Option<u32> {
        let space = job.space.lock().unwrap_or_else(PoisonError::into_inner);
        space.word(at, |at| self.memory.read(at), |id| self.counters.value(id))
    }

    fn header(&self, reader: &mut Reader, job: &Job, word: u32, size: u64, counts: &mut Counts) {
        let (mode, count) = (word >> 29, word >> 16 & 0x1fff);
        let (subchannel, method) = ((word >> 13 & 7) as usize, word & 0xfff);
        match mode {
            0 if word == 0 => {}
            1 | 3 | 5 if count > 0 => {
                reader.group = Some(Group { mode, left: count, subchannel, method });
            }
            1 | 3 | 5 => {}
            4 => self.method(reader, job, (subchannel, method), count, counts),
            // The rest of the list does not count.
            7 => reader.word = size,
            _ => self.unknown(format!("headers of kind {mode}, such as {word:08x}")),
        }
    }

    fn data(&self, reader: &mut Reader, job: &Job, word: u32, counts: &mut Counts) {
        let Some(group) = &mut reader.group else { return };
        let to = (group.subchannel, group.method & 0xfff);
        match group.mode {
            1 => group.method += 1,
            5 => (group.method, group.mode) = (group.method + 1, 3),
            _ => {}
        }
        group.left -= 1;
        if group.left == 0 {
            reader.group = None;
        }
        self.method(reader, job, to, word, counts);
    }

    fn method(
        &self,
        reader: &mut Reader,
        job: &Job,
        (subchannel, method): (usize, u32),
        value: u32,
        counts: &mut Counts,
    ) {
        if method < HOST_METHODS {
            return self.host_method(reader, job, (subchannel, method), value, counts);
        }
        let class = reader.classes[subchannel];
        let start = subchannel * METHODS;
        reader.registers[start + method as usize] = value;
        let at = |method: usize| reader.registers[start + method];
        let address = |high: usize, low: usize| GpuVa(wide(at(low), at(high) & 0x1ff_ffff));
        // Only the methods that the semaphores need are looked at.
        let before = counts.released + counts.reports + counts.nowhere;
        match (class, method) {
            // SET_REPORT_SEMAPHORE_D of drawing and computing.
            (0xc797 | 0xc7c0, 0x6c3) => {
                let shape = if value >> 28 & 1 == 1 { Shape::Word } else { Shape::WithTime };
                let to = address(0x6c0, 0x6c1);
                match value & 3 {
                    0 => self.release(job, to, at(0x6c2).into(), &shape, counts),
                    1 if class == 0xc797 => {
                        let until =
                            if value >> 16 & 1 == 1 { Until::AtLeast } else { Until::Equal };
                        let value = at(0x6c2).into();
                        reader.hold =
                            Some(Hold::Semaphore(Acquire { at: to, value, wide: false, until }));
                    }
                    2 if class == 0xc797 => self.no_result(job, to, &shape, counts),
                    kind => self.unknown(format!("report semaphores of kind {kind}, {class:04X}")),
                }
            }
            // REPORT_SEMAPHORE_EXECUTE, the longer form of the same.
            (0xc797 | 0xc7c0, 0x5a) => {
                let (size, long) = match class {
                    0xc797 => (value >> 13 & 3, value >> 27 & 1 == 1),
                    _ => (value >> 3 & 3, value >> 12 & 1 == 1),
                };
                let shape = match size {
                    0 => Shape::WithTime,
                    1 => Shape::Word,
                    _ => Shape::TwoWords,
                };
                let to = address(0x59, 0x58);
                let payload = wide(at(0x56), if long { at(0x57) } else { 0 });
                match value & 3 {
                    0 if size != 3 => self.release(job, to, payload, &shape, counts),
                    2 if size != 3 => self.no_result(job, to, &shape, counts),
                    kind => {
                        self.unknown(format!("long report semaphores of kind {kind}, {class:04X}"))
                    }
                }
            }
            // LAUNCH_DMA of an upload, which can release a semaphore when it is done.
            (0xc797 | 0xc7c0 | 0xa140, 0x6c) if value >> 4 & 3 == 2 => {
                let shape = if value >> 12 & 1 == 1 { Shape::Word } else { Shape::WithTime };
                self.release(job, address(0x77, 0x78), at(0x79).into(), &shape, counts);
            }
            // LAUNCH_DMA of a copy.
            (0xc7b5, 0xc0) => {
                let long = value >> 27 & 1 == 1;
                let payload = wide(at(0x92), if long { at(0x93) } else { 0 });
                let shape = if long { Shape::TwoWords } else { Shape::Word };
                match value >> 3 & 3 {
                    0 => {}
                    1 => self.release(job, address(0x90, 0x91), payload, &shape, counts),
                    2 => self.release(job, address(0x90, 0x91), payload, &Shape::WithTime, counts),
                    _ => self.unknown("a copy with a conditional semaphore".into()),
                }
            }
            (0xc797 | 0xc7c0 | 0xc7b5 | 0xa140 | 0x902d, _) => {}
            _ => self.unknown(format!("method {method:#x} of class {class:04X}")),
        }
        if before == counts.released + counts.reports + counts.nowhere {
            *counts.methods.entry(class).or_default() += 1;
        }
        if let Some(what) = start_of(class, method) {
            *counts.starts.entry((class, what)).or_default() += 1;
        }
    }

    fn host_method(
        &self,
        reader: &mut Reader,
        job: &Job,
        (subchannel, method): (usize, u32),
        value: u32,
        counts: &mut Counts,
    ) {
        reader.registers[method as usize] = value;
        let at = |method: usize| reader.registers[method];
        match method {
            0 => reader.classes[subchannel] = value & 0xffff,
            // Parts of a semaphore or a syncpoint.
            4..=6 | 0x17..=0x1a | 0x1c => {}
            7 => {
                let (to, payload) = (GpuVa(wide(at(5) & !3, at(4) & 0xff)), at(6).into());
                let until = match value & 0x1f {
                    1 => Until::Equal,
                    4 => Until::Reached,
                    8 => Until::AnyBit,
                    2 => {
                        let word = value >> 24 & 1 == 1;
                        let shape = if word { Shape::Word } else { Shape::WithTime };
                        self.release(job, to, payload, &shape, counts);
                        return self.release_for_dispatch(job, to, at(6), counts);
                    }
                    kind => return self.unknown(format!("semaphores of kind {kind}")),
                };
                let acquire = Acquire { at: to, value: payload, wide: false, until };
                reader.hold = Some(Hold::Semaphore(acquire));
            }
            0x1b => {
                let to = GpuVa(wide(at(0x17) & !3, at(0x18) & 0xff));
                let long = value >> 24 & 1 == 1;
                let payload = wide(at(0x19), if long { at(0x1a) } else { 0 });
                let until = match value & 7 {
                    0 => Until::Equal,
                    2 => Until::AtLeast,
                    3 => Until::Reached,
                    4 => Until::AnyBit,
                    5 => Until::NoBit,
                    1 => {
                        let shape = match (value >> 25 & 1 == 1, long) {
                            (true, _) => Shape::WithTime,
                            (false, true) => Shape::TwoWords,
                            (false, false) => Shape::Word,
                        };
                        return self.release(job, to, payload, &shape, counts);
                    }
                    kind => return self.unknown(format!("long semaphores of kind {kind}")),
                };
                let acquire = Acquire { at: to, value: payload, wide: long, until };
                reader.hold = Some(Hold::Semaphore(acquire));
            }
            0x1d if value & 1 == 1 => {
                self.counters.increment(value >> 8);
                counts.raised += 1;
            }
            0x1d => reader.hold = Some(Hold::Syncpoint(Fence { id: value >> 8, value: at(0x1c) })),
            // Nothing, an interrupt that the driver hears of, flushes, a reference, waits for work, a checksum, a pause.
            2 | 8..=0xd | 0x14 | 0x1e..=0x20 => *counts.methods.entry(0xc76f).or_default() += 1,
            _ => self.unknown(format!("method {method:#x} of the channel")),
        }
    }

    fn release(&self, job: &Job, at: GpuVa, value: u64, shape: &Shape, counts: &mut Counts) {
        if at.0 == 0 {
            counts.nowhere += 1;
            return;
        }
        counts.released += 1;
        self.queue().direct.insert((job.space_id, at.0));
        let write = |offset: u64, value: u32| {
            let space = job.space.lock().unwrap_or_else(PoisonError::into_inner);
            match space.find(GpuVa(at.0 + offset)) {
                Some(What::Memory { physical, .. }) => self.memory.write(physical, value),
                Some(_) => {}
                None => {
                    drop(space);
                    self.unknown("a semaphore where nothing is mapped".into());
                }
            }
        };
        if matches!(shape, Shape::WithTime) {
            let time = self.clock.ticks() * (1_000_000_000 / COUNTER_HZ);
            write(8, time as u32);
            write(12, (time >> 32) as u32);
        }
        if !matches!(shape, Shape::Word) {
            write(4, (value >> 32) as u32);
        }
        // Whoever sees the payload sees the rest too.
        fence(Ordering::Release);
        write(0, value as u32);
    }

    /// A queue of the game has two pages for its progress. The channel's own semaphores go into the second, and each dispatch
    /// writes into the same place of the first when it is done (its descriptor has the address). Channels and the game wait
    /// for the first. Dispatches are left out, so it gets the value of the second: **a guess** that Lichii makes too.
    fn release_for_dispatch(&self, job: &Job, at: GpuVa, value: u32, counts: &mut Counts) {
        let space = job.space.lock().unwrap_or_else(PoisonError::into_inner);
        let Some(first) = space.first_of_two(at) else { return };
        let Some(What::Memory { physical, .. }) = space.find(first) else { return };
        drop(space);
        if !self.queue().direct.contains(&(job.space_id, first.0)) {
            self.memory.write(physical, value);
            counts.copied += 1;
        }
    }

    /// The result of a query. Nothing was drawn, so all are zero.
    fn no_result(&self, job: &Job, at: GpuVa, shape: &Shape, counts: &mut Counts) {
        let mut own = Counts::default();
        self.release(job, at, 0, shape, &mut own);
        counts.reports += own.released;
        counts.nowhere += own.nowhere;
    }

    fn met(&self, job: &Job, acquire: &Acquire) -> bool {
        let low = self.word(job, acquire.at);
        let high = if acquire.wide { self.word(job, GpuVa(acquire.at.0 + 4)) } else { Some(0) };
        let (Some(low), Some(high)) = (low, high) else {
            self.unknown("a semaphore to wait for where nothing is mapped".into());
            return false;
        };
        let (now, value) = (wide(low, high), acquire.value);
        match acquire.until {
            Until::Equal => now == value,
            Until::AtLeast => now >= value,
            Until::Reached if acquire.wide => now.wrapping_sub(value) as i64 >= 0,
            Until::Reached => (now as u32).wrapping_sub(value as u32) as i32 >= 0,
            Until::AnyBit => now & value != 0,
            Until::NoBit => now & value == 0,
        }
    }
}

impl Queue {
    /// Whether a job of the space is left, up to a number.
    fn busy(&self, space: SpaceId, last: u64) -> bool {
        let mut jobs = self.channels.values().flat_map(|channel| &channel.jobs);
        jobs.any(|(number, job)| *number <= last && job.space_id == space)
    }
}

impl Counts {
    fn add(&mut self, other: Self) {
        self.released += other.released;
        self.acquired += other.acquired;
        self.copied += other.copied;
        self.raised += other.raised;
        self.nowhere += other.nowhere;
        self.reports += other.reports;
        for (class, count) in other.methods {
            *self.methods.entry(class).or_default() += count;
        }
        for (start, count) in other.starts {
            *self.starts.entry(start).or_default() += count;
        }
    }
}

impl Hold {
    fn name(&self) -> String {
        match self {
            Self::Semaphore(Acquire { at, value, until, .. }) => {
                format!("a semaphore at {:#x}: {until:?} {value:#x}", at.0)
            }
            Self::Syncpoint(fence) => format!("syncpoint {} at {}", fence.id, fence.value),
        }
    }
}

/// The display: which picture would be there.
struct Screen {
    start: Instant,
    /// The refresh from which the next one may take its place.
    until: u64,
    released: Option<Call>,
}

impl Screen {
    fn new() -> Self {
        Self { start: Instant::now(), until: 0, released: None }
    }
    fn release(&mut self) {
        if let Some(released) = self.released.take() {
            released();
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::mpsc::{Receiver, channel};

    use nx2_gpu::{GpuPort, MapFlags};
    use nx2_types::PAddr;

    use super::*;
    use crate::no_gpu::NoGpu;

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

    /// Memory at physical address 0 is at [`LISTS`] for the lists, and what is from 0x1000 on at [`VALUES`].
    fn machine() -> (NoGpu, PhysicalMemory, SpaceId, u32) {
        let memory = PhysicalMemory::new(0x10000);
        let gpu = NoGpu::new(Arc::new(Still), memory.clone(), true);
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

    fn after(gpu: &NoGpu, space: SpaceId) -> Receiver<()> {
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
        words.extend([head(0x6c0, 4), 0, at(2), 9, 1 << 28 | 2]);
        // A clear, a copy that says when it is done, and a channel's own semaphore with 64 bits.
        words.extend([4 << 29 | 1 << 16 | 0x674]);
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
        assert_eq!([read(2), read(3)], [[0, NO, NO, NO], [10, NO, NO, NO]]);
        assert_eq!([read(4), read(5)], [[11, 12, NO, NO], [NO; 4]]);
        assert_eq!(syncpoints.value(id), 2);
        let report = gpu.walk.as_ref().unwrap().report();
        for part in ["4 semaphores released", "1 query results", "1 releases to address 0"] {
            assert!(report.contains(part), "{report}");
        }
        assert!(report.contains("1 clears") && report.contains("1 copies"), "{report}");
        assert!(gpu.wanted.get().is_none());
    }

    #[test]
    fn the_first_of_two_pages_gets_the_values_that_dispatches_would_write() {
        let (gpu, memory, space, channel) = machine();
        gpu.map(space, GpuVa(0x4_0000), PAddr(0x4000), 0x2000, MapFlags::default());
        let release = |at: u32, value: u32| [increasing(0, 4, 4), 0, at, value, 1 << 24 | 2];
        // The first page's second word gets its own value first.
        let lists = [release(0x4_1010, 3), release(0x4_0020, 1), release(0x4_1020, 7)].concat();
        gpu.submit(channel, &[put(&memory, 0, &lists)], &[], &[]).unwrap();
        wait(&after(&gpu, space));
        let read = |at| memory.read::<u32>(PAddr(at));
        assert_eq!([read(0x5010), read(0x4010)], [3, 3]);
        assert_eq!([read(0x5020), read(0x4020)], [7, 1]);
    }

    #[test]
    fn a_channel_waits_for_its_value_and_others_go_on() {
        let (gpu, memory, space, first) = machine();
        let second = gpu.open_channel(space);
        let at = VALUES as u32;
        // Until the value has reached 5; then 1 is written beside it.
        let words = [increasing(0, 0x17, 5), at, 0, 5, 0, 3];
        let release = [increasing(0, 0x17, 5), at + 4, 0, 1, 0, 1];
        let entries = [put(&memory, 0, &words), put(&memory, 0x100, &release)];
        let syncpoints = gpu.syncpoints();
        let id = syncpoints.allocate().unwrap();
        gpu.submit(first, &entries, &[], &[(id, 1)]).unwrap();
        let done = after(&gpu, space);
        // The other channel waits for a fence that is there, and does not wait for the first.
        let release = [increasing(0, 0x17, 5), at + 8, 0, 2, 0, 1];
        let entry = put(&memory, 0x200, &release);
        gpu.submit(second, &[entry], &[Fence { id, value: 0 }], &[]).unwrap();
        let start = Instant::now();
        while memory.read::<u32>(PAddr(0x1008)) != 2 {
            assert!(start.elapsed() < Duration::from_secs(10));
            std::thread::yield_now();
        }
        assert_eq!((memory.read::<u32>(PAddr(0x1004)), syncpoints.value(id)), (0, 0));
        assert!(done.try_recv().is_err());
        memory.write(PAddr(0x1000), 6u32);
        wait(&done);
        assert_eq!((memory.read::<u32>(PAddr(0x1004)), syncpoints.value(id)), (1, 1));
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
                refreshes: 1,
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
}
