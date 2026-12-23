//! Threads, and which of them runs on which core.
//!
//! Each core runs the first thread of the best priority in its queue, and a core without one takes a thread that
//! waits for another core and may run here.

use std::collections::BTreeMap;
use std::sync::{Arc, Condvar};
use std::time::Duration;

use nx2_cpu::{Halt, ThreadContext};
use nx2_types::{COUNTER_HZ, Id, Table, VAddr};

use crate::CORES;

/// A thread.
pub type ThreadId = Id<Thread>;

/// The priorities whose threads share a core by turns, core by core (Lichii, `global_scheduler_context.cpp`).
const TURNS: [i32; CORES] = [59, 59, 59, 63, 59, 59];
/// How long a turn is.
const TURN: u64 = COUNTER_HZ / 100;

/// What a thread is doing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum State {
    /// Made, and not started.
    Created,
    /// In its core's queue.
    Ready,
    /// On its core.
    Running,
    /// Until a time, in ticks. The second number keeps the order of those with the same time.
    Sleeping(u64, i64),
    /// It has ended.
    Exited,
}

/// A thread of the program.
pub struct Thread {
    /// Its number, as the program sees it.
    pub number: u64,
    /// Its registers. A core has them while it runs the thread.
    pub context: Option<Box<ThreadContext>>,
    pub state: State,
    /// 0 is the most urgent.
    pub priority: i32,
    /// The core that it is on, or that it waits for.
    pub core: usize,
    /// The core that it was made for, or -1 for any.
    pub ideal: i32,
    /// The cores that it may run on.
    pub cores: u64,
    /// Its own storage: the message buffer, and what the kernel shares with it.
    pub storage: VAddr,
    /// Ticks that it ran.
    pub ticks: u64,
    /// Its place among those of the same priority.
    order: i64,
}

/// What `SleepThread` does with no time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Yield {
    /// Lets another thread of this core run.
    Here,
    /// Lets another thread run, also one that waits for another core.
    Migrate,
}

/// All threads and queues.
pub struct Threads {
    pub all: Table<Thread>,
    queues: [BTreeMap<(i32, i64), ThreadId>; CORES],
    pub running: [Option<ThreadId>; CORES],
    /// When the running threads got their cores.
    since: [u64; CORES],
    /// Ticks that each core had nothing to do.
    pub idle: [u64; CORES],
    sleeping: BTreeMap<(u64, i64), ThreadId>,
    waits: [bool; CORES],
    wake: Arc<[Condvar; CORES]>,
    /// What brings each core back. The loader sets them when the cores are made.
    pub halts: Vec<Halt>,
    front: i64,
    back: i64,
    numbers: u64,
}

impl Threads {
    pub fn new(wake: Arc<[Condvar; CORES]>) -> Self {
        Self {
            all: Table::default(),
            queues: Default::default(),
            running: [None; CORES],
            since: [0; CORES],
            idle: [0; CORES],
            sleeping: BTreeMap::new(),
            waits: [false; CORES],
            wake,
            halts: Vec::new(),
            front: 0,
            back: 0,
            numbers: 0,
        }
    }

    /// Makes a thread. It runs when it is started.
    pub fn create(
        &mut self,
        context: ThreadContext,
        priority: i32,
        core: usize,
        storage: VAddr,
    ) -> ThreadId {
        self.numbers += 1;
        self.all.insert(Thread {
            number: self.numbers,
            context: Some(Box::new(context)),
            state: State::Created,
            priority,
            core,
            ideal: core as i32,
            cores: 1 << core,
            storage,
            ticks: 0,
            order: 0,
        })
    }

    pub fn get(&self, id: ThreadId) -> &Thread {
        self.all.get(id).expect("a thread that is there")
    }
    pub fn get_mut(&mut self, id: ThreadId) -> &mut Thread {
        self.all.get_mut(id).expect("a thread that is there")
    }

    /// How many have not ended.
    pub fn alive(&self) -> usize {
        self.all.iter().filter(|(_, thread)| thread.state != State::Exited).count()
    }

    /// Puts a thread in its core's queue, and sees to it that a core looks at it.
    pub fn make_ready(&mut self, id: ThreadId, first: bool) {
        let order = if first {
            self.front -= 1;
            self.front
        } else {
            self.back += 1;
            self.back
        };
        let thread = self.get_mut(id);
        (thread.state, thread.order) = (State::Ready, order);
        let (core, priority, cores) = (thread.core, thread.priority, thread.cores);
        self.queues[core].insert((priority, order), id);
        match self.running[core] {
            None => self.wake[core].notify_one(),
            Some(other) => {
                if self.get(other).priority > priority {
                    self.halts[core].request();
                }
                // The one that has to wait can run on a core that has nothing to do.
                self.wake_idle(cores);
            }
        }
    }

    /// Lets one of these cores look for a thread, if one has nothing to do.
    fn wake_idle(&self, cores: u64) {
        if let Some(idle) = (0..CORES).find(|&n| self.waits[n] && cores >> n & 1 == 1) {
            self.wake[idle].notify_one();
        }
    }

    fn leave_queue(&mut self, id: ThreadId) {
        let thread = self.get(id);
        let (core, key) = (thread.core, (thread.priority, thread.order));
        self.queues[core].remove(&key);
    }

    /// Takes the core from the thread that runs there. Its exclusive access is over.
    fn leave_core(&mut self, core: usize, now: u64) -> Option<ThreadId> {
        let id = self.running[core].take()?;
        let ran = now.saturating_sub(self.since[core]);
        let thread = self.get_mut(id);
        thread.ticks += ran;
        if let Some(context) = &mut thread.context {
            context.exclusive = None;
        }
        Some(id)
    }

    /// Lets the core's thread sleep until `until`.
    pub fn sleep(&mut self, core: usize, now: u64, until: u64) {
        let Some(id) = self.leave_core(core, now) else { return };
        self.back += 1;
        let order = self.back;
        self.get_mut(id).state = State::Sleeping(until, order);
        self.sleeping.insert((until, order), id);
        // A core that has nothing to do has to wait for this time now.
        if let Some(idle) = self.waits.iter().position(|&waits| waits) {
            self.wake[idle].notify_one();
        }
    }

    /// Ends the core's thread.
    pub fn exit(&mut self, core: usize, now: u64) -> Option<ThreadId> {
        let id = self.leave_core(core, now)?;
        self.get_mut(id).state = State::Exited;
        Some(id)
    }

    /// Lets the core's thread go behind the others of its priority.
    pub fn give_way(&mut self, core: usize, now: u64, how: Yield) {
        let Some(id) = self.leave_core(core, now) else { return };
        self.make_ready(id, false);
        let priority = self.get(id).priority;
        if how == Yield::Migrate
            && self.queues[core].first_key_value().is_some_and(|(_, first)| *first == id)
            && let Some(other) = self.waiting_elsewhere(core, priority)
        {
            self.migrate(other, core);
            // It comes before the one that gave way.
            self.leave_queue(id);
            self.make_ready(id, false);
        }
    }

    /// Puts the core's thread back in the queue, as the first of its priority: the machine stops.
    pub fn pause(&mut self, core: usize, now: u64) {
        if let Some(id) = self.leave_core(core, now) {
            self.make_ready(id, true);
        }
    }

    /// The best thread that waits for another core, may run on this one, and has at least this priority.
    fn waiting_elsewhere(&self, core: usize, priority: i32) -> Option<ThreadId> {
        (0..CORES)
            .filter(|&other| other != core && self.running[other].is_some())
            .flat_map(|other| &self.queues[other])
            .filter(|&(key, &id)| key.0 <= priority && self.get(id).cores >> core & 1 == 1)
            .min_by_key(|&(key, _)| *key)
            .map(|(_, &id)| id)
    }

    fn migrate(&mut self, id: ThreadId, core: usize) {
        self.leave_queue(id);
        self.get_mut(id).core = core;
        let thread = self.get(id);
        self.queues[core].insert((thread.priority, thread.order), id);
    }

    /// Changes a priority.
    pub fn set_priority(&mut self, id: ThreadId, priority: i32) {
        let state = self.get(id).state;
        if state == State::Ready {
            self.leave_queue(id);
        }
        self.get_mut(id).priority = priority;
        match state {
            State::Ready => self.make_ready(id, false),
            State::Running => self.halts[self.get(id).core].request(),
            _ => {}
        }
    }

    /// Changes the cores that a thread may run on, and moves it when it is on another.
    pub fn set_cores(&mut self, id: ThreadId, ideal: i32, cores: u64) {
        let thread = self.get_mut(id);
        (thread.ideal, thread.cores) = (ideal, cores);
        let (state, old) = (thread.state, thread.core);
        if cores >> old & 1 == 1 {
            return;
        }
        let new = usize::try_from(ideal).unwrap_or(cores.ilog2() as usize);
        match state {
            State::Ready => {
                self.leave_queue(id);
                self.get_mut(id).core = new;
                self.make_ready(id, false);
            }
            // Its core sees that it may not stay.
            State::Running => self.halts[old].request(),
            _ => self.get_mut(id).core = new,
        }
    }

    /// Makes those ready whose time has come.
    fn wake_sleepers(&mut self, now: u64) {
        while let Some(first) = self.sleeping.first_entry().filter(|e| e.key().0 <= now) {
            let id = first.remove();
            self.make_ready(id, false);
        }
    }

    /// The thread that the core runs now, or nothing.
    pub fn schedule(&mut self, core: usize, now: u64) -> Option<ThreadId> {
        self.wake_sleepers(now);
        if let Some(id) = self.running[core] {
            let thread = self.get(id);
            let (priority, cores, ideal) = (thread.priority, thread.cores, thread.ideal);
            let best = self.queues[core].first_key_value().map(|(key, _)| key.0);
            let turn = priority == TURNS[core] && now.saturating_sub(self.since[core]) >= TURN;
            if cores >> core & 1 == 0 {
                self.leave_core(core, now);
                self.get_mut(id).core = usize::try_from(ideal).unwrap_or(cores.ilog2() as usize);
                self.make_ready(id, false);
            } else if best.is_some_and(|best| best < priority) {
                self.leave_core(core, now);
                self.make_ready(id, true);
            } else if turn && best == Some(priority) {
                self.leave_core(core, now);
                self.make_ready(id, false);
            } else {
                return Some(id);
            }
        }
        if self.queues[core].is_empty()
            && let Some(id) = self.waiting_elsewhere(core, i32::MAX)
        {
            self.migrate(id, core);
        }
        let (_, id) = self.queues[core].pop_first()?;
        // The next one can run on a core that has nothing to do.
        if let Some((_, &next)) = self.queues[core].first_key_value() {
            self.wake_idle(self.get(next).cores);
        }
        self.get_mut(id).state = State::Running;
        (self.running[core], self.since[core]) = (Some(id), now);
        Some(id)
    }

    /// For how many ticks the core's thread has had it.
    pub fn turn(&self, core: usize, now: u64) -> u64 {
        now.saturating_sub(self.since[core])
    }

    /// Notes that a core has nothing to do, and says how long it may wait.
    pub fn begin_wait(&mut self, core: usize, now: u64) -> Duration {
        self.waits[core] = true;
        // One core is enough to watch the time.
        let first = self.waits.iter().position(|&waits| waits) == Some(core);
        let next = self.sleeping.first_key_value().filter(|_| first);
        let ticks = next.map_or(u64::MAX, |(key, _)| key.0.saturating_sub(now));
        // Not longer, as nobody notifies when the machine is asked to stop.
        Duration::from_millis(10).min(Duration::from_nanos(ticks.saturating_mul(32)))
    }

    /// Notes that a core looks for a thread again after it waited for `ticks`.
    pub fn end_wait(&mut self, core: usize, ticks: u64) {
        self.waits[core] = false;
        self.idle[core] += ticks;
    }

    /// A core that waited has a thread now, so another one has to watch the time.
    pub fn hand_over_watch(&self) {
        if !self.sleeping.is_empty()
            && let Some(next) = self.waits.iter().position(|&waits| waits)
        {
            self.wake[next].notify_one();
        }
    }

    /// Lets all cores look: something happened that concerns them all.
    pub fn halt_all(&self) {
        self.wake.iter().for_each(Condvar::notify_one);
        self.halts.iter().for_each(Halt::request);
    }
}
