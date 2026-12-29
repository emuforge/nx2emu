//! Threads, and which of them runs on which core.
//!
//! Each core runs the first thread of the best priority in its queue, and a core without one takes a thread that
//! waits for another core and may run here.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, AtomicU32, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use nx2_cpu::{Halt, ThreadContext};
use nx2_types::{COUNTER_HZ, Id, Table, VAddr};

use crate::CORES;
use crate::bell::{Bell, Bells};
use crate::ipc::EventId;
use crate::results::TIMED_OUT;

/// Lock-free summary of scheduler queues, earliest timer deadline, and address waiters so cores
/// can resolve no-op yields and uncontended waits/signals without taking the global kernel lock.
pub struct FastKernelState {
    /// Bit `core` is set iff `queues[core]` is non-empty.
    pub ready_mask: AtomicU8,
    /// Earliest deadline tick in `deadlines`, or `u64::MAX` when empty.
    pub next_deadline: AtomicU64,
    /// Per-bucket waiter count for `List::Address`, indexed by `(addr >> 2) & 63`.
    pub addr_waiters: [AtomicU32; 64],
}

impl FastKernelState {
    pub fn new() -> Self {
        Self {
            ready_mask: AtomicU8::new(0),
            next_deadline: AtomicU64::new(u64::MAX),
            addr_waiters: [const { AtomicU32::new(0) }; 64],
        }
    }

    #[inline]
    pub fn addr_bucket(&self, addr: u64) -> &AtomicU32 {
        &self.addr_waiters[((addr >> 2) as usize) & 63]
    }
}

/// A thread.
pub type ThreadId = Id<Thread>;

/// The priorities whose threads share a core by turns, core by core (upstream `global_scheduler_context.cpp`).
const TURNS: [i32; CORES] = [59, 59, 59, 63, 59, 59];
/// How long a turn is.
const TURN: u64 = COUNTER_HZ / 100;

/// What `WaitSynchronization` gives as the index when its wait ended without one.
pub const NO_INDEX: u64 = u32::MAX as u64;

/// What a thread is doing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum State {
    /// Made, and not started.
    Created,
    /// In its core's queue.
    Ready,
    /// On its core.
    Running,
    /// Until what its [`On`] says, or until its deadline.
    Waiting,
    /// Paused by `SetThreadActivity`.
    Paused,
    /// It has ended.
    Exited,
}

/// What a thread waits for.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum On {
    /// Nothing but its deadline.
    Time,
    /// A lock that another thread has: its address, and what the waiting thread writes there.
    Lock { owner: ThreadId, address: u64, tag: u32 },
    /// A condition variable, with the lock that it takes afterwards.
    Key { key: u64, address: u64, tag: u32 },
    /// An address that another thread signals.
    Address(u64),
    /// One of these.
    Objects(Vec<Waitable>),
    /// An event that a service needs before it can answer. The thread makes its call again then.
    Answer(EventId),
    /// Another thread to return from its core and park after `SetThreadActivity(Paused)`.
    Pause(ThreadId),
}

/// What `WaitSynchronization` waits for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Waitable {
    /// Until it is signalled.
    Event(EventId),
    /// Until it ends.
    Thread(ThreadId),
    Process,
}

/// Which lists of [`Threads::lists`] an address is of.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum List {
    Key,
    Address,
}

/// A thread of the program.
pub struct Thread {
    /// Its number, as the program sees it.
    pub number: u64,
    /// Its registers. A core has them while it runs the thread.
    pub context: Option<Box<ThreadContext>>,
    pub state: State,
    /// 0 is the most urgent. It is that of the most urgent thread that waits for a lock of this one, if that is better
    /// than its own.
    pub priority: i32,
    /// Its own priority.
    base: i32,
    /// What it waits for, while it does.
    pub on: Option<On>,
    /// When its wait ends, in ticks. The second number keeps the order of those with the same time.
    deadline: Option<(u64, i64)>,
    /// Start timestamp of the current wait when `NX2EMU_GPU_PROFILE=1` is active (core 0 only).
    wait_since: Option<Instant>,
    /// Those that wait for a lock of this one.
    waiters: Vec<ThreadId>,
    /// Its next wait for objects ends at once.
    pub cancelled: bool,
    /// Paused by `SetThreadActivity`.
    pub paused: bool,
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

/// What becomes of a thread that has a core.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Next {
    Stays,
    /// In the queue, as the first or the last of its priority.
    Waits {
        first: bool,
    },
    /// To a core that it may run on.
    Moves,
}

/// All threads and queues.
pub struct Threads {
    pub all: Table<Thread>,
    queues: [BTreeMap<(i32, i64), ThreadId>; CORES],
    pub running: [Option<ThreadId>; CORES],
    /// Threads that keep their core until they say that it may be taken, also while they wait.
    pinned: [Option<ThreadId>; CORES],
    /// When the running threads got their cores.
    since: [u64; CORES],
    /// Ticks that each core had nothing to do.
    pub idle: [u64; CORES],
    deadlines: BTreeMap<(u64, i64), ThreadId>,
    /// Those that wait for a condition variable or an address, the most urgent first.
    lists: BTreeMap<(List, u64, i32, i64), ThreadId>,
    /// Those that wait for objects or for an answer, in the order in which they came.
    waiting: Vec<ThreadId>,
    /// Cores that have nothing to do and were not woken yet.
    waits: [bool; CORES],
    wake: Bells,
    /// What brings each core back. The loader sets them when the cores are made.
    pub halts: Vec<Halt>,
    /// Lock-free summary mirrored from `queues`, `deadlines`, and `List::Address`.
    pub fast: Arc<FastKernelState>,
    front: i64,
    back: i64,
    numbers: u64,
}

impl Threads {
    pub fn new(wake: Bells) -> Self {
        Self {
            all: Table::default(),
            queues: Default::default(),
            running: [None; CORES],
            pinned: [None; CORES],
            since: [0; CORES],
            idle: [0; CORES],
            deadlines: BTreeMap::new(),
            lists: BTreeMap::new(),
            waiting: Vec::new(),
            waits: [false; CORES],
            wake,
            halts: Vec::new(),
            fast: Arc::new(FastKernelState::new()),
            front: 0,
            back: 0,
            numbers: 0,
        }
    }

    #[inline]
    fn sync_queue(&self, core: usize) {
        let bit = 1u8 << core;
        if self.queues[core].is_empty() {
            self.fast.ready_mask.fetch_and(!bit, Ordering::Release);
        } else {
            self.fast.ready_mask.fetch_or(bit, Ordering::Release);
        }
    }

    #[inline]
    fn sync_deadline(&self) {
        let next = self.deadlines.first_key_value().map_or(u64::MAX, |(k, _)| k.0);
        self.fast.next_deadline.store(next, Ordering::Release);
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
            base: priority,
            on: None,
            deadline: None,
            wait_since: None,
            waiters: Vec::new(),
            cancelled: false,
            paused: false,
            core,
            ideal: core as i32,
            cores: 1 << core,
            storage,
            ticks: 0,
            order: 0,
        })
    }

    pub fn try_get(&self, id: ThreadId) -> Option<&Thread> {
        self.all.get(id)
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
        self.sync_queue(core);
        match self.running[core] {
            None => {
                if self.waits[core] {
                    self.wake_core(core);
                }
            }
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
    fn wake_idle(&mut self, cores: u64) {
        if let Some(idle) = (0..CORES).find(|&n| self.waits[n] && cores >> n & 1 == 1) {
            self.wake_core(idle);
        }
    }

    /// Wakes a core for one thread. The next thread wakes another one.
    fn wake_core(&mut self, core: usize) {
        self.waits[core] = false;
        self.wake[core].ring();
    }

    fn leave_queue(&mut self, id: ThreadId) {
        let thread = self.get(id);
        let (core, key) = (thread.core, (thread.priority, thread.order));
        self.queues[core].remove(&key);
        self.sync_queue(core);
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

    /// Lets the core's thread wait, until `until` at most.
    pub fn wait(&mut self, core: usize, now: u64, on: On, until: Option<u64>) {
        let Some(id) = self.leave_core(core, now) else { return };
        let deadline = until.map(|until| (until, self.next()));
        let thread = self.get_mut(id);
        (thread.state, thread.deadline) = (State::Waiting, deadline);
        thread.wait_since = (core == 0 && crate::machine::profile_enabled()).then(Instant::now);
        self.enlist(id, on);
        if let Some(deadline) = deadline {
            let earliest =
                self.deadlines.first_key_value().is_none_or(|(first, _)| deadline < *first);
            self.deadlines.insert(deadline, id);
            self.sync_deadline();
            // Only wake the idle timer-watching core if this deadline is earlier than the one it is
            // already waiting for; later deadlines will be observed once the earlier one fires.
            if earliest && let Some(idle) = self.waits.iter().position(|&waits| waits) {
                self.wake[idle].ring();
            }
        }
    }

    fn next(&mut self) -> i64 {
        self.back += 1;
        self.back
    }

    /// The list that a wait is in, with its address.
    const fn list(on: &On) -> Option<(List, u64)> {
        match on {
            On::Key { key, .. } => Some((List::Key, *key)),
            On::Address(at) => Some((List::Address, *at)),
            _ => None,
        }
    }

    /// Notes what a thread waits for, behind the others of its priority.
    fn enlist(&mut self, id: ThreadId, on: On) {
        let order = self.next();
        let thread = self.get_mut(id);
        thread.order = order;
        let priority = thread.priority;
        let list = Self::list(&on);
        let owner = if let On::Lock { owner, .. } = on { Some(owner) } else { None };
        let any = matches!(on, On::Objects(_) | On::Answer(_) | On::Pause(_));
        thread.on = Some(on);
        if let Some((list, at)) = list {
            self.lists.insert((list, at, priority, order), id);
            if list == List::Address {
                self.fast.addr_bucket(at).fetch_add(1, Ordering::SeqCst);
            }
        }
        if any {
            self.waiting.push(id);
        }
        if let Some(owner) = owner {
            self.get_mut(owner).waiters.push(id);
            self.inherit(owner);
        }
    }

    /// Takes a thread from wherever it waits, but for its deadline. It still waits, for nothing.
    fn delist(&mut self, id: ThreadId) -> Option<On> {
        let thread = self.get_mut(id);
        let (priority, order) = (thread.priority, thread.order);
        let on = thread.on.take()?;
        if let Some((list, at)) = Self::list(&on) {
            self.lists.remove(&(list, at, priority, order));
            if list == List::Address {
                self.fast.addr_bucket(at).fetch_sub(1, Ordering::Release);
            }
        }
        match on {
            On::Lock { owner, .. } => {
                self.get_mut(owner).waiters.retain(|&waiter| waiter != id);
                self.inherit(owner);
            }
            On::Objects(_) | On::Answer(_) | On::Pause(_) => {
                self.waiting.retain(|&waiter| waiter != id)
            }
            _ => {}
        }
        Some(on)
    }

    /// Ends a thread's wait. `values` go into its registers, from X0 on.
    pub fn finish(&mut self, id: ThreadId, values: &[u64]) {
        debug_assert_eq!(self.get(id).state, State::Waiting);
        let on = self.delist(id);
        let thread = self.get_mut(id);
        if let Some(since) = thread.wait_since.take()
            && let Some(on) = &on
        {
            crate::machine::note_core0_wait_finished(on, since.elapsed().as_micros() as u64);
        }
        let deadline = thread.deadline.take();
        let context = thread.context.as_mut().expect("it is off its core");
        context.x[..values.len()].copy_from_slice(values);
        if let Some(deadline) = deadline {
            self.deadlines.remove(&deadline);
            self.sync_deadline();
        }
        if self.get(id).paused {
            self.get_mut(id).state = State::Paused;
        } else {
            self.make_ready(id, false);
        }
    }

    /// Ends the waits of any threads waiting for `target` to park after `SetThreadActivity(Paused)`.
    pub fn wake_pause_waiters(&mut self, target: ThreadId) {
        let waiters: Vec<ThreadId> = self
            .waiting
            .iter()
            .copied()
            .filter(|&id| matches!(self.get(id).on, Some(On::Pause(t)) if t == target))
            .collect();
        for waiter in waiters {
            self.finish(waiter, &[0]);
        }
    }

    /// Pauses or resumes a thread (`SetThreadActivity`). Returns `true` when the target is still on
    /// another core and the caller must wait until it parks.
    pub fn set_activity(&mut self, id: ThreadId, pause: bool) -> crate::results::Result<bool> {
        let state = self.get(id).state;
        if matches!(state, State::Created | State::Exited) {
            return Err(crate::results::INVALID_STATE);
        }
        if pause {
            let still_running = self.get(id).context.is_none();
            if self.get(id).paused {
                return Ok(still_running);
            }
            self.get_mut(id).paused = true;
            match state {
                State::Ready => {
                    self.leave_queue(id);
                    self.get_mut(id).state = State::Paused;
                }
                State::Running => {
                    let core = self.get(id).core;
                    self.halts[core].request();
                }
                State::Waiting | State::Paused | State::Created | State::Exited => {}
            }
            return Ok(still_running);
        } else {
            if !self.get(id).paused {
                return Ok(false);
            }
            self.get_mut(id).paused = false;
            if state == State::Paused {
                self.make_ready(id, false);
            }
        }
        Ok(false)
    }

    /// Lets a waiting thread wait for a lock in place of what it waited for. Its deadline stays.
    pub fn wait_for_lock(&mut self, id: ThreadId, owner: ThreadId, address: u64, tag: u32) {
        self.delist(id);
        self.enlist(id, On::Lock { owner, address, tag });
    }

    /// Whether any thread currently waits in `list` at `at`.
    #[inline]
    pub fn has_listed(&self, list: List, at: u64) -> bool {
        self.lists
            .range((list, at, i32::MIN, i64::MIN)..=(list, at, i32::MAX, i64::MAX))
            .next()
            .is_some()
    }

    /// Those that wait in a list, the most urgent first.
    pub fn listed(&self, list: List, at: u64) -> Vec<ThreadId> {
        self.lists
            .range((list, at, i32::MIN, i64::MIN)..=(list, at, i32::MAX, i64::MAX))
            .map(|(_, &id)| id)
            .collect()
    }

    /// Those that wait for this object, with its place among those that they wait for.
    pub fn waiting_for(&self, object: Waitable) -> Vec<(ThreadId, Option<usize>)> {
        let place = |&id: &ThreadId| match self.get(id).on.as_ref()? {
            On::Objects(all) => all.iter().position(|&o| o == object).map(|n| (id, Some(n))),
            On::Answer(event) => (Waitable::Event(*event) == object).then_some((id, None)),
            _ => None,
        };
        self.waiting.iter().filter_map(place).collect()
    }

    /// Gives a lock of `from` to the most urgent thread that waits for it, and to that one the others that do. The new
    /// owner still has to be woken. Gives it with whether others wait.
    pub fn pass_lock(&mut self, from: ThreadId, lock: u64) -> Option<(ThreadId, u32, bool)> {
        if self.get(from).waiters.is_empty() {
            return None;
        }
        let wants = |id: ThreadId| match self.get(id).on {
            Some(On::Lock { address, tag, .. }) if address == lock => Some(tag),
            _ => None,
        };
        let all: Vec<_> =
            self.get(from).waiters.iter().filter_map(|&id| Some((id, wants(id)?))).collect();
        let urgent = |&(id, _): &(ThreadId, u32)| (self.get(id).priority, self.get(id).order);
        let (next, tag) = all.iter().copied().min_by_key(urgent)?;
        self.delist(next);
        for &(id, _) in all.iter().filter(|(id, _)| *id != next) {
            if let Some(On::Lock { owner, .. }) = &mut self.get_mut(id).on {
                *owner = next;
            }
            self.get_mut(from).waiters.retain(|&waiter| waiter != id);
            self.get_mut(next).waiters.push(id);
        }
        self.inherit(from);
        self.inherit(next);
        Some((next, tag, all.len() > 1))
    }

    /// Sets the priority that a thread has because of those that wait for it, and so on for the one it waits for.
    fn inherit(&mut self, mut id: ThreadId) {
        loop {
            let thread = self.get(id);
            let waiters = thread.waiters.iter().map(|&waiter| self.get(waiter).priority);
            let priority = waiters.chain([thread.base]).min().expect("it has its own");
            if priority == thread.priority {
                return;
            }
            self.change_priority(id, priority);
            let Some(On::Lock { owner, .. }) = self.get(id).on else { return };
            id = owner;
        }
    }

    /// Removes a thread that ended. Those that wait for a lock of it get `error`.
    pub fn remove(&mut self, id: ThreadId, error: u64) {
        for waiter in std::mem::take(&mut self.get_mut(id).waiters) {
            self.get_mut(waiter).on = None;
            self.finish(waiter, &[error]);
        }
        self.all.remove(id);
    }

    /// Ends the core's thread.
    pub fn exit(&mut self, core: usize, now: u64) -> Option<ThreadId> {
        let id = self.leave_core(core, now)?;
        self.pinned[core].take_if(|pinned| *pinned == id);
        self.get_mut(id).state = State::Exited;
        Some(id)
    }

    /// Lets the core's thread go behind the others of its priority.
    pub fn give_way(&mut self, core: usize, now: u64, how: Yield) {
        if how == Yield::Here && self.queues[core].is_empty() {
            if let Some(id) = self.running[core]
                && let Some(context) = &mut self.get_mut(id).context
            {
                context.exclusive = None;
            }
            return;
        }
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
        self.sync_queue(core);
    }

    /// Changes a thread's own priority.
    pub fn set_priority(&mut self, id: ThreadId, priority: i32) {
        self.get_mut(id).base = priority;
        self.inherit(id);
    }

    fn change_priority(&mut self, id: ThreadId, priority: i32) {
        let thread = self.get(id);
        let (state, old, order) = (thread.state, thread.priority, thread.order);
        if state == State::Ready {
            self.leave_queue(id);
        }
        self.get_mut(id).priority = priority;
        match state {
            State::Ready => self.make_ready(id, false),
            State::Running => self.halts[self.get(id).core].request(),
            State::Waiting => {
                // It goes behind those that have this priority.
                let new = self.next();
                let thread = self.get_mut(id);
                thread.order = new;
                if let Some((list, at)) = thread.on.as_ref().and_then(Self::list) {
                    self.lists.remove(&(list, at, old, order));
                    self.lists.insert((list, at, priority, new), id);
                }
            }
            _ => {}
        }
    }

    /// Changes the cores that a thread may run on, and moves it when it is on another.
    pub fn set_cores(&mut self, id: ThreadId, ideal: i32, cores: u64) {
        let thread = self.get_mut(id);
        (thread.ideal, thread.cores) = (ideal, cores);
        let (state, old) = (thread.state, thread.core);
        // A pinned one moves when it is not pinned any more.
        if cores >> old & 1 == 1 || self.pinned[old] == Some(id) {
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

    /// Ends the waits whose time has come.
    fn end_waits(&mut self, now: u64) {
        while let Some((_, &id)) = self.deadlines.first_key_value().filter(|(key, _)| key.0 <= now)
        {
            let error = u64::from(TIMED_OUT.0);
            match self.get(id).on {
                Some(On::Time) => self.finish(id, &[]),
                Some(On::Objects(_)) => self.finish(id, &[error, NO_INDEX]),
                _ => self.finish(id, &[error]),
            }
        }
    }

    /// Lets the core's thread keep it when another one would get it now. Whether it is newly pinned.
    pub fn pin(&mut self, core: usize, now: u64) -> bool {
        self.end_waits(now);
        let Some(id) = self.running[core] else { return false };
        if self.pinned[core].is_some() || self.replaced(core, id, now) == Next::Stays {
            return false;
        }
        self.pinned[core] = Some(id);
        true
    }

    /// Lets others have the core again, if the thread was pinned there.
    pub fn unpin(&mut self, core: usize, id: ThreadId) -> bool {
        self.pinned[core].take_if(|pinned| *pinned == id).is_some()
    }

    /// What becomes of the core's thread now.
    fn replaced(&self, core: usize, id: ThreadId, now: u64) -> Next {
        let thread = self.get(id);
        let best = self.queues[core].first_key_value().map(|(key, _)| key.0);
        let turn = thread.priority == TURNS[core] && self.turn(core, now) >= TURN;
        if self.pinned[core] == Some(id) {
            Next::Stays
        } else if thread.cores >> core & 1 == 0 {
            Next::Moves
        } else if best.is_some_and(|best| best < thread.priority) {
            Next::Waits { first: true }
        } else if turn && best == Some(thread.priority) {
            Next::Waits { first: false }
        } else {
            Next::Stays
        }
    }

    /// The thread that the core runs now, or nothing.
    pub fn schedule(&mut self, core: usize, now: u64) -> Option<ThreadId> {
        self.end_waits(now);
        if let Some(id) = self.running[core] {
            if self.get(id).paused {
                self.leave_core(core, now);
                self.get_mut(id).state = State::Paused;
                self.wake_pause_waiters(id);
            } else {
                match self.replaced(core, id, now) {
                    Next::Stays => return Some(id),
                    Next::Waits { first } => {
                        self.leave_core(core, now);
                        self.make_ready(id, first);
                    }
                    Next::Moves => {
                        self.leave_core(core, now);
                        let thread = self.get_mut(id);
                        let last = thread.cores.ilog2() as usize;
                        thread.core = usize::try_from(thread.ideal).unwrap_or(last);
                        self.make_ready(id, false);
                    }
                }
            }
        }
        if let Some(id) = self.pinned[core] {
            if self.get(id).state != State::Ready {
                return None;
            }
            self.leave_queue(id);
            return Some(self.start(core, id, now));
        }
        if self.queues[core].is_empty()
            && let Some(id) = self.waiting_elsewhere(core, i32::MAX)
        {
            self.migrate(id, core);
        }
        let (_, id) = self.queues[core].pop_first()?;
        self.sync_queue(core);
        self.start(core, id, now);
        // One that is left can run on a core that has nothing to do.
        let other =
            (0..CORES).find(|&n| self.waits[n] && self.waiting_elsewhere(n, i32::MAX).is_some());
        if let Some(other) = other {
            self.wake_core(other);
        }
        Some(id)
    }

    fn start(&mut self, core: usize, id: ThreadId, now: u64) -> ThreadId {
        self.get_mut(id).state = State::Running;
        (self.running[core], self.since[core]) = (Some(id), now);
        id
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
        let next = self.deadlines.first_key_value().filter(|_| first);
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
        if !self.deadlines.is_empty()
            && let Some(next) = self.waits.iter().position(|&waits| waits)
        {
            self.wake[next].ring();
        }
    }

    /// Lets all cores look: something happened that concerns them all.
    pub fn halt_all(&self) {
        self.wake.iter().for_each(Bell::ring);
        self.halts.iter().for_each(Halt::request);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Threads that become ready one right after another each wake a core of their own.
    #[test]
    fn as_many_cores_wake_as_threads_are_ready() {
        let bells = Bells::default();
        let mut threads = Threads::new(bells.clone());
        threads.halts = (0..CORES).map(|_| Halt::default()).collect();
        let mut create = |priority| {
            let id = threads.create(ThreadContext::default(), priority, 0, VAddr(0));
            threads.get_mut(id).cores = 0b1111;
            id
        };
        let ids = [create(20), create(30), create(30), create(30)];
        for core in 0..CORES {
            assert_eq!(threads.schedule(core, 0), None);
            threads.begin_wait(core, 0);
        }
        threads.make_ready(ids[0], false);
        threads.end_wait(0, 0);
        assert_eq!(threads.schedule(0, 0), Some(ids[0]));
        for id in &ids[1..] {
            threads.make_ready(*id, false);
        }
        let rung: Vec<_> = bells.iter().map(Bell::rung).collect();
        assert_eq!(rung, [true, true, true, true, false, false]);
        for (core, id) in (1..).zip(&ids[1..]) {
            threads.end_wait(core, 0);
            assert_eq!(threads.schedule(core, 0), Some(*id));
        }
    }

    /// A core that was woken for one thread and gets a more urgent one on the way sees to it that another core wakes.
    #[test]
    fn a_thread_that_is_left_behind_wakes_the_next_core() {
        let bells = Bells::default();
        let mut threads = Threads::new(bells.clone());
        threads.halts = (0..CORES).map(|_| Halt::default()).collect();
        let mut create = |priority, core, cores| {
            let id = threads.create(ThreadContext::default(), priority, core, VAddr(0));
            threads.get_mut(id).cores = cores;
            id
        };
        let (busy, left) = (create(20, 0, 1), create(30, 0, 0b111));
        let urgent = create(10, 1, 0b10);
        threads.make_ready(busy, false);
        assert_eq!(threads.schedule(0, 0), Some(busy));
        for core in 1..CORES {
            threads.begin_wait(core, 0);
        }
        threads.make_ready(left, false);
        threads.make_ready(urgent, false);
        assert!(bells[1].rung() && !bells[2].rung());
        threads.end_wait(1, 0);
        assert_eq!(threads.schedule(1, 0), Some(urgent));
        assert!(bells[2].rung());
        threads.end_wait(2, 0);
        assert_eq!(threads.schedule(2, 0), Some(left));
    }
}
