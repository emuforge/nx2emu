//! A small kernel for tests, and a caller that checks that every command was tried.

use std::collections::{HashMap, HashSet};
use std::marker::PhantomData;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use nx2_gpu::{
    DeviceRanges, Display, GpuPort, MapFlags, Present, SpaceId, SpaceKind, SparseRegions,
    SubmitError, Syncpoints, Watcher,
};
use nx2_kernel::ipc::{
    Buffer, Direction, EventId, EventKind, Give, KernelCalls, MemoryId, MemoryKind, Object,
    Outcome, Protocol, Reply, Request, Session, Signal, SystemMemory,
};
use nx2_mem::{AddressSpace, Permission, PhysicalMemory};
use nx2_types::{COUNTER_HZ, Clock, Fence, GpuVa, PAddr, ResultCode, Table, VAddr};

use crate::framework::{Interface, Journal, open, results};

/// When the test console was switched on, in seconds since 1970: 2025-06-05 00:00:00.
pub const START: i64 = 1_749_081_600;
/// The caller's process number.
pub const PID: u64 = 0x51;
/// Where the test buffers are in the caller's memory.
pub const AT: u64 = 0x10_0000;

#[derive(Default)]
pub struct FakeClock(pub AtomicU64);

impl Clock for FakeClock {
    fn ticks(&self) -> u64 {
        self.0.load(Ordering::Relaxed)
    }
    fn unix_seconds(&self) -> i64 {
        START + (self.ticks() / COUNTER_HZ) as i64
    }
}

type Look = Box<dyn Fn() + Send>;
type Heard = Box<dyn Fn() + Send + Sync>;

#[derive(Default)]
struct Flag(AtomicBool, Mutex<Option<Look>>);

impl Signal for Flag {
    fn signal(&self) {
        if let Some(look) = &*self.1.lock().expect("no test failed in it") {
            look();
        }
        self.0.store(true, Ordering::Relaxed);
    }
}

pub struct FakeKernel {
    pub space: AddressSpace,
    pub time: Arc<FakeClock>,
    clock: Arc<dyn Clock>,
    names: Table<EventKind>,
    flags: HashMap<EventId, Arc<Flag>>,
    heard: HashMap<EventId, Heard>,
    memories: Table<MemoryKind>,
    pieces: HashMap<MemoryId, Vec<(PAddr, u64)>>,
    next: u64,
    /// Memory of the caller that services keep.
    pub kept: Vec<MemoryId>,
    held: AllHeld,
    pub system: Arc<FakeSystem>,
    /// Whether a service ended the process.
    pub ended: bool,
}

impl FakeKernel {
    pub fn new() -> Self {
        let physical = PhysicalMemory::new(32 << 20);
        let space = AddressSpace::new(physical, 39);
        let permission = Permission { read: true, write: true, execute: false };
        space.map(VAddr(AT), PAddr(0), 0x8000, permission).expect("the range is free");
        let time = Arc::new(FakeClock::default());
        Self {
            space,
            clock: time.clone(),
            time,
            names: Table::default(),
            flags: HashMap::new(),
            heard: HashMap::new(),
            memories: Table::default(),
            pieces: HashMap::new(),
            next: 0x1_0000,
            kept: Vec::new(),
            held: AllHeld::default(),
            system: Arc::default(),
            ended: false,
        }
    }
    pub fn seconds_pass(&self, seconds: u64) {
        self.time.0.fetch_add(seconds * COUNTER_HZ, Ordering::Relaxed);
    }
    pub fn ticks_pass(&self, ticks: u64) {
        self.time.0.fetch_add(ticks, Ordering::Relaxed);
    }
    /// Calls `look` at each signal of the event.
    pub fn on_signal(&self, event: EventId, look: Look) {
        *self.flags[&event].1.lock().expect("no test failed in it") = Some(look);
    }
    /// The game signals an event.
    pub fn game_signals(&self, event: EventId) {
        self.flags[&event].signal();
        if let Some(heard) = self.heard.get(&event) {
            heard();
        }
    }
    pub fn events(&self) -> usize {
        self.flags.len()
    }
}

impl FakeKernel {
    /// Memory that the game made.
    pub fn game_memory(&mut self, size: u64) -> MemoryId {
        let memory = self.create_shared_memory(size, true).expect("there is room");
        self.release_memory(memory);
        memory
    }

    /// Pages that somebody holds.
    pub fn held(&self) -> Vec<Vec<(PAddr, u64)>> {
        self.held.lock().expect("no test failed in it").clone()
    }
}

impl KernelCalls for FakeKernel {
    fn memory(&self) -> &AddressSpace {
        &self.space
    }
    fn clock(&self) -> &Arc<dyn Clock> {
        &self.clock
    }
    fn create_event(&mut self) -> EventId {
        let event = self.names.insert(EventKind);
        self.flags.insert(event, Arc::default());
        event
    }
    fn signaller(&self, event: EventId) -> Arc<dyn Signal> {
        self.flags[&event].clone()
    }
    fn signal(&mut self, event: EventId) {
        self.flags[&event].signal();
    }
    fn clear(&mut self, event: EventId) {
        self.flags[&event].0.store(false, Ordering::Relaxed);
    }
    fn is_signalled(&self, event: EventId) -> bool {
        self.flags[&event].0.load(Ordering::Relaxed)
    }
    fn on_signalled(&mut self, event: EventId, f: Heard) {
        assert!(self.flags.contains_key(&event));
        self.heard.insert(event, f);
    }
    fn close_event(&mut self, event: EventId) {
        self.heard.remove(&event);
        self.names.remove(event);
        self.flags.remove(&event).expect("the event is open");
    }
    fn create_shared_memory(
        &mut self,
        size: u64,
        _caller_writes: bool,
    ) -> Result<MemoryId, ResultCode> {
        let memory = self.memories.insert(MemoryKind);
        self.pieces.insert(memory, vec![(PAddr(self.next), size)]);
        self.next += size;
        // It is there until the service lets go of it.
        self.kept.push(memory);
        Ok(memory)
    }
    fn memory_pieces(&self, memory: MemoryId) -> Vec<(PAddr, u64)> {
        self.pieces[&memory].clone()
    }
    fn system_memory(&self) -> Arc<dyn SystemMemory> {
        self.system.clone()
    }
    fn hold_pages(&mut self, pieces: &[(PAddr, u64)]) -> Box<dyn Send + Sync> {
        self.held.lock().expect("no test failed in it").push(pieces.to_vec());
        Box::new(Held(self.held.clone(), pieces.to_vec()))
    }
    fn allocate_system(&mut self, _size: u64) -> Result<Vec<(PAddr, u64)>, ResultCode> {
        unreachable!("no service here takes memory of the system")
    }
    fn free_system(&mut self, _pieces: &[(PAddr, u64)]) {
        unreachable!("no service here takes memory of the system")
    }
    fn keep_memory(&mut self, memory: MemoryId) {
        assert!(self.pieces.contains_key(&memory));
        self.kept.push(memory);
    }
    fn release_memory(&mut self, memory: MemoryId) {
        let at = self.kept.iter().position(|kept| *kept == memory).expect("it is kept");
        self.kept.remove(at);
    }
    fn exit_process(&mut self) {
        self.ended = true;
    }
}

/// A buffer in the test memory, `offset` bytes from its start.
pub fn buffer(offset: u64, size: u64, direction: Direction, pointer: bool) -> Buffer {
    Buffer { address: VAddr(AT + offset), size, direction, pointer }
}

/// Reads the test memory.
pub fn memory(kernel: &FakeKernel, offset: u64, size: usize) -> Vec<u8> {
    let mut data = vec![0; size];
    kernel.space.copy_out(VAddr(AT + offset), &mut data).expect("the test memory is mapped");
    data
}

/// Calls an interface, and remembers which commands it was asked.
pub struct Probe<T> {
    pub session: Box<dyn Session>,
    pub journal: Journal,
    /// Sessions that come with every request, as objects of a domain.
    pub objects: Vec<Object>,
    protocol: Protocol,
    tried: HashSet<u32>,
    kind: PhantomData<T>,
}

impl<T: Interface> Probe<T> {
    pub fn new(object: T) -> Self {
        let journal = Journal::new(false);
        Self::over(open(object, &journal), journal)
    }
    /// For a session that another interface gave.
    pub fn over(session: Box<dyn Session>, journal: Journal) -> Self {
        assert_eq!(session.name(), T::NAME);
        Self {
            session,
            journal,
            objects: Vec::new(),
            protocol: Protocol::Cmif,
            tried: HashSet::new(),
            kind: PhantomData,
        }
    }
    pub fn tipc(mut self) -> Self {
        self.protocol = Protocol::Tipc;
        self
    }

    pub fn full(
        &mut self,
        kernel: &mut FakeKernel,
        command: u32,
        data: &[u8],
        buffers: &[Buffer],
        copied: &[Object],
    ) -> Reply {
        self.tried.insert(command);
        let request = Request {
            protocol: self.protocol,
            command,
            data,
            copied,
            moved: &[],
            objects: &self.objects,
            buffers,
            pid: Some(PID),
        };
        match self.session.request(&request, kernel) {
            Outcome::Reply(reply) => reply,
            Outcome::Pending(_) => panic!("{} {command} waits", T::NAME),
            Outcome::Later(work) => work(),
            Outcome::Stop(why) => panic!("{why}"),
        }
    }

    pub fn call(&mut self, kernel: &mut FakeKernel, command: u32, data: &[u8]) -> Reply {
        self.full(kernel, command, data, &[], &[])
    }

    /// The command succeeds, and answers with exactly these bytes and nothing else.
    #[track_caller]
    pub fn gives(&mut self, kernel: &mut FakeKernel, command: u32, data: &[u8], expected: &[u8]) {
        self.gives_with(kernel, command, data, &[], expected);
    }

    /// The same with buffers.
    #[track_caller]
    pub fn gives_with(
        &mut self,
        kernel: &mut FakeKernel,
        command: u32,
        data: &[u8],
        buffers: &[Buffer],
        expected: &[u8],
    ) {
        let reply = self.full(kernel, command, data, buffers, &[]);
        assert_eq!(reply.result, ResultCode::SUCCESS, "{} {command}", T::NAME);
        assert_eq!(reply.data, expected, "{} {command}", T::NAME);
        assert!(reply.copies.is_empty() && reply.sessions.is_empty(), "{} {command}", T::NAME);
    }

    #[track_caller]
    pub fn fails(
        &mut self,
        kernel: &mut FakeKernel,
        command: u32,
        data: &[u8],
        expected: ResultCode,
    ) {
        let reply = self.call(kernel, command, data);
        assert_eq!(reply.result, expected, "{} {command}", T::NAME);
        assert!(reply.data.is_empty() && reply.copies.is_empty() && reply.sessions.is_empty());
    }

    /// The command answers with one event.
    #[track_caller]
    pub fn event(&mut self, kernel: &mut FakeKernel, command: u32, data: &[u8]) -> EventId {
        let reply = self.call(kernel, command, data);
        assert_eq!(reply.result, ResultCode::SUCCESS, "{} {command}", T::NAME);
        assert!(reply.data.is_empty() && reply.sessions.is_empty());
        let [Give::Event(event)] = reply.copies[..] else { panic!("{} {command}", T::NAME) };
        event
    }

    /// The command answers with one session, of the interface `U`.
    #[track_caller]
    pub fn opens<U: Interface>(
        &mut self,
        kernel: &mut FakeKernel,
        command: u32,
        data: &[u8],
    ) -> Probe<U> {
        let mut reply = self.call(kernel, command, data);
        assert_eq!(reply.result, ResultCode::SUCCESS, "{} {command}", T::NAME);
        assert!(reply.data.is_empty() && reply.copies.is_empty() && reply.sessions.len() == 1);
        Probe::over(reply.sessions.remove(0), self.journal.clone())
    }

    /// The command answers with one session that has a copied handle.
    #[track_caller]
    pub fn hands<U: Interface>(
        &mut self,
        kernel: &mut FakeKernel,
        command: u32,
        data: &[u8],
    ) -> Probe<U> {
        let mut reply = self.call(kernel, command, data);
        assert_eq!(reply.result, ResultCode::SUCCESS, "{} {command}", T::NAME);
        assert!(reply.data.is_empty() && reply.copies.len() == 1 && reply.sessions.is_empty());
        let Give::Session(session) = reply.copies.remove(0) else { panic!("{command}") };
        Probe::over(session, self.journal.clone())
    }

    /// Every command that has an answer was tried, and every one with parameters refuses a request that is a byte short.
    #[track_caller]
    pub fn all_tried(mut self, kernel: &mut FakeKernel) {
        let table = match self.protocol {
            Protocol::Cmif => T::CMIF,
            Protocol::Tipc => T::TIPC,
        };
        for command in table.iter().filter(|c| c.handler.is_some()) {
            let number = command.number;
            assert!(self.tried.contains(&number), "no test tries {} {number}", T::NAME);
            if command.input != 0 {
                let short = vec![0; command.input - 1];
                self.fails(kernel, number, &short, results::TOO_SHORT);
            }
        }
    }
}

type Reached = (u64, Fence, Box<dyn FnOnce() + Send>);

/// Syncpoints that count, and nothing else of the graphics processor.
#[derive(Default)]
pub struct Counters {
    values: Mutex<HashMap<u32, u32>>,
    calls: Mutex<Vec<Reached>>,
    next: AtomicU64,
    used: Mutex<HashSet<u32>>,
    watcher: Mutex<Option<Watcher>>,
}

impl Counters {
    /// How many are taken.
    pub fn taken(&self) -> usize {
        self.used.lock().expect("no test failed in it").len()
    }
    pub fn waiting(&self) -> usize {
        self.calls.lock().expect("no test failed in it").len()
    }
}

impl Syncpoints for Counters {
    fn allocate(&self) -> Option<u32> {
        let mut used = self.used.lock().expect("no test failed in it");
        let id = (1..nx2_gpu::SYNCPOINTS).find(|id| !used.contains(id))?;
        used.insert(id);
        Some(id)
    }
    fn free(&self, id: u32) {
        assert!(self.used.lock().expect("no test failed in it").remove(&id));
    }
    fn value(&self, id: u32) -> u32 {
        *self.values.lock().expect("no test failed in it").entry(id).or_default()
    }
    fn increment(&self, id: u32) {
        let mut values = self.values.lock().expect("no test failed in it");
        let value = values.entry(id).or_default();
        *value = value.wrapping_add(1);
        let value = *value;
        // The lock of the values is held here, so a watcher that asks for one waits for ever.
        let watcher = self.watcher.lock().expect("no test failed in it").clone();
        if let Some(watcher) = watcher {
            watcher(id, value);
        }
        drop(values);
        let mut calls = self.calls.lock().expect("no test failed in it");
        let reached = calls.extract_if(.., |(_, f, _)| f.id == id && f.reached(value));
        let reached: Vec<_> = reached.collect();
        drop(calls);
        for (_, _, call) in reached {
            call();
        }
    }
    fn watch(&self, f: Option<Watcher>) {
        *self.watcher.lock().expect("no test failed in it") = f;
    }
    fn on_reached(&self, fence: Fence, f: Box<dyn FnOnce() + Send>) -> u64 {
        let call = self.next.fetch_add(1, Ordering::Relaxed);
        if fence.reached(self.value(fence.id)) {
            f();
        } else {
            self.calls.lock().expect("no test failed in it").push((call, fence, f));
        }
        call
    }
    fn cancel(&self, call: u64) -> bool {
        let mut calls = self.calls.lock().expect("no test failed in it");
        calls.extract_if(.., |(number, ..)| *number == call).count() == 1
    }
}

/// Something that a space has still to do.
enum Work {
    Map(GpuVa, PAddr, u64, MapFlags),
    Unmap(GpuVa, u64, bool),
    Kind(GpuVa, u64, u8),
    Tile(u64, u64, Vec<(PAddr, u64)>),
    Release(u64, u64),
    Call(Box<dyn FnOnce() + Send>),
}

/// The system's memory: what is taken now. It starts at [`FakeSystem::START`], and nothing is given out twice.
#[derive(Default)]
pub struct FakeSystem(Mutex<(u64, Vec<(PAddr, u64)>)>);

impl FakeSystem {
    pub const START: u64 = 0x4000_0000;

    pub fn taken(&self) -> Vec<(PAddr, u64)> {
        self.0.lock().expect("no test failed in it").1.clone()
    }
}

impl SystemMemory for FakeSystem {
    fn take(&self, size: u64) -> Option<Vec<(PAddr, u64)>> {
        let (next, taken) = &mut *self.0.lock().expect("no test failed in it");
        let piece = (PAddr(Self::START + *next), size);
        *next += size;
        taken.push(piece);
        Some(vec![piece])
    }
    fn give_back(&self, pieces: &[(PAddr, u64)]) {
        let (_, taken) = &mut *self.0.lock().expect("no test failed in it");
        for piece in pieces {
            let at = taken.iter().position(|taken| taken == piece).expect("it was taken");
            taken.remove(at);
        }
    }
}

/// Pages that somebody holds.
type AllHeld = Arc<Mutex<Vec<Vec<(PAddr, u64)>>>>;

struct Held(AllHeld, Vec<(PAddr, u64)>);

impl Drop for Held {
    fn drop(&mut self) {
        let mut all = self.0.lock().expect("no test failed in it");
        let at = all.iter().position(|pieces| *pieces == self.1).expect("it is held");
        all.remove(at);
    }
}

/// Where a page is that reads as zero.
pub const SPARSE: PAddr = PAddr(u64::MAX);

/// A space and its pages, as the graphics processor sees them now.
struct FakeSpace {
    bits: u32,
    pages: HashMap<u64, (PAddr, u8)>,
    work: Vec<Work>,
    syncpoints: Option<GpuVa>,
    /// It was taken away. It is there until its work is done.
    gone: bool,
}

/// A channel, and what it was given.
pub struct FakeChannel {
    space: SpaceId,
    pub open: bool,
    /// Entries, and what each list waits for.
    pub lists: Vec<(Vec<u64>, Vec<Fence>)>,
    pub error: Option<Box<dyn FnOnce() + Send>>,
}

/// A graphics processor that has its syncpoints and its address spaces, which work only when the test says so.
#[derive(Default)]
pub struct FakeGpu {
    pub counters: Arc<Counters>,
    /// Others than the counters.
    syncpoints: Option<Arc<dyn Syncpoints>>,
    pub refresher: Mutex<Option<Refresher>>,
    pub display: Arc<Display>,
    names: Mutex<Table<SpaceKind>>,
    spaces: Mutex<HashMap<SpaceId, FakeSpace>>,
    channels: Mutex<Vec<FakeChannel>>,
    /// Where memory with a mirror of its semaphores starts.
    pub semaphore_regions: Mutex<Vec<u64>>,
    /// Pictures that were handed in and that nobody took yet.
    pub presents: Mutex<Vec<Present>>,
    pub sparse_regions: Arc<SparseRegions>,
    device_ranges: FakeRanges,
    /// `publish` of each tile.
    pub published: Mutex<Vec<bool>>,
}

/// The device addresses of a console with 4 GiB.
struct FakeRanges(Arc<DeviceRanges>);

impl Default for FakeRanges {
    fn default() -> Self {
        Self(Arc::new(DeviceRanges::new(1 << 32)))
    }
}

pub type Refresher = Arc<dyn Fn(u64) + Send + Sync>;

impl FakeGpu {
    pub fn with(syncpoints: Arc<dyn Syncpoints>) -> Self {
        Self { syncpoints: Some(syncpoints), ..Self::default() }
    }

    pub fn refresh(&self) {
        let refresh = self.refresher.lock().expect("no test failed in it").clone();
        refresh.expect("somebody listens")(0);
    }

    /// Looks at a channel or changes it.
    pub fn channel<T>(&self, number: u32, f: impl FnOnce(&mut FakeChannel) -> T) -> T {
        f(&mut self.channels.lock().expect("no test failed in it")[number as usize])
    }

    /// Where a space has its page of syncpoint values.
    pub fn syncpoint_page(&self, id: SpaceId) -> Option<u64> {
        let spaces = self.spaces.lock().expect("no test failed in it");
        spaces[&id].syncpoints.map(|at| at.0)
    }

    /// The space with the most bits first.
    pub fn spaces(&self) -> Vec<(SpaceId, u32)> {
        let spaces = self.spaces.lock().expect("no test failed in it");
        let mut all: Vec<_> = spaces
            .iter()
            .filter(|(_, space)| !space.gone)
            .map(|(id, space)| (*id, space.bits))
            .collect();
        all.sort_by_key(|(_, bits)| std::cmp::Reverse(*bits));
        all
    }

    /// One space does all that it was given.
    pub fn work(&self, id: SpaceId) {
        let mut calls = Vec::new();
        let mut spaces = self.spaces.lock().expect("no test failed in it");
        let space = spaces.get_mut(&id).expect("it is there");
        let pages = |at: GpuVa, size: u64| {
            assert!(at.0.is_multiple_of(0x1000) && size.is_multiple_of(0x1000) && size != 0);
            (0..size / 0x1000).map(move |n| (at.0 / 0x1000 + n, n * 0x1000))
        };
        for work in space.work.drain(..) {
            match work {
                Work::Map(at, physical, size, flags) => {
                    space.pages.extend(pages(at, size).map(|(page, n)| {
                        let at = if flags.sparse { SPARSE } else { physical.add(n) };
                        (page, (at, flags.kind))
                    }))
                }
                Work::Unmap(at, size, sparse) => pages(at, size).for_each(|(page, _)| {
                    space.pages.remove(&page);
                    if sparse {
                        space.pages.insert(page, (SPARSE, 0));
                    }
                }),
                Work::Kind(at, size, kind) => pages(at, size).for_each(|(page, _)| {
                    if let Some(page) = space.pages.get_mut(&page) {
                        page.1 = kind;
                    }
                }),
                Work::Tile(device, size, pieces) => {
                    let ranges = &self.device_ranges.0;
                    ranges.unmap(device, size);
                    let mut at = device;
                    for (memory, length) in pieces {
                        ranges.map(at, memory, length);
                        at += length;
                    }
                }
                Work::Release(device, size) => {
                    self.device_ranges.0.unmap(device, size);
                    self.device_ranges.0.free(device, size);
                }
                Work::Call(f) => calls.push(f),
            }
        }
        if space.gone {
            spaces.remove(&id);
        }
        drop(spaces);
        calls.into_iter().for_each(|call| call());
    }

    /// The device address of a page, and its kind.
    pub fn device_page(&self, id: SpaceId, at: u64) -> Option<(PAddr, u8)> {
        let spaces = self.spaces.lock().expect("no test failed in it");
        spaces[&id].pages.get(&(at / 0x1000)).copied()
    }

    /// Where a graphics address leads in memory, and its page kind.
    pub fn page(&self, id: SpaceId, at: u64) -> Option<(PAddr, u8)> {
        let (page, kind) = self.device_page(id, at)?;
        let place = if page == SPARSE { None } else { self.device_ranges.0.find(page.0, 1).0 };
        Some((place.unwrap_or(SPARSE), kind))
    }

    fn give(&self, id: SpaceId, work: Work) {
        let mut spaces = self.spaces.lock().expect("no test failed in it");
        spaces.get_mut(&id).expect("it is there").work.push(work);
    }
}

impl GpuPort for FakeGpu {
    fn syncpoints(&self) -> Arc<dyn Syncpoints> {
        self.syncpoints.clone().unwrap_or_else(|| self.counters.clone())
    }
    fn sparse_regions(&self) -> Arc<SparseRegions> {
        self.sparse_regions.clone()
    }
    fn device_ranges(&self) -> Arc<DeviceRanges> {
        self.device_ranges.0.clone()
    }
    fn remap_tile(
        &self,
        id: SpaceId,
        device: u64,
        size: u64,
        pieces: Vec<(PAddr, u64)>,
        publish: bool,
    ) {
        self.published.lock().expect("no test failed in it").push(publish);
        self.give(id, Work::Tile(device, size, pieces));
    }
    fn release_range(&self, id: SpaceId, device: u64, size: u64) {
        self.give(id, Work::Release(device, size));
    }
    fn create_space(&self, bits: u32) -> SpaceId {
        let id = self.names.lock().expect("no test failed in it").insert(SpaceKind);
        let space = FakeSpace {
            bits,
            pages: HashMap::new(),
            work: Vec::new(),
            syncpoints: None,
            gone: false,
        };
        self.spaces.lock().expect("no test failed in it").insert(id, space);
        id
    }
    fn destroy_space(&self, id: SpaceId) {
        let mut spaces = self.spaces.lock().expect("no test failed in it");
        spaces.get_mut(&id).expect("it is there").gone = true;
    }
    fn map(&self, id: SpaceId, at: GpuVa, physical: PAddr, size: u64, flags: MapFlags) {
        self.give(id, Work::Map(at, physical, size, flags));
    }
    fn unmap(&self, id: SpaceId, at: GpuVa, size: u64, sparse: bool) {
        self.give(id, Work::Unmap(at, size, sparse));
    }
    fn open_channel(&self, space: SpaceId) -> u32 {
        let mut channels = self.channels.lock().expect("no test failed in it");
        channels.push(FakeChannel { space, open: true, lists: Vec::new(), error: None });
        channels.len() as u32 - 1
    }
    fn close_channel(&self, channel: u32) {
        self.channel(channel, |c| assert!(std::mem::replace(&mut c.open, false)));
    }
    fn submit(
        &self,
        channel: u32,
        entries: &[u64],
        wait: &[Fence],
        raise: &[(u32, u32)],
    ) -> Result<(), SubmitError> {
        self.channel(channel, |c| {
            assert!(c.open);
            if !self.spaces.lock().expect("no test failed in it").contains_key(&c.space) {
                return Err(SubmitError::NoSpace);
            }
            c.lists.push((entries.to_vec(), wait.to_vec()));
            // They are done when the test lets the space work.
            let (counters, raise) = (self.syncpoints(), raise.to_vec());
            let work = move || {
                for (id, by) in raise {
                    (0..by).for_each(|_| counters.increment(id));
                }
            };
            self.give(c.space, Work::Call(Box::new(work)));
            Ok(())
        })
    }
    fn present(&self, present: Present) {
        self.presents.lock().expect("no test failed in it").push(present);
    }
    fn map_syncpoints(&self, id: SpaceId, at: GpuVa) {
        let mut spaces = self.spaces.lock().expect("no test failed in it");
        spaces.get_mut(&id).expect("it is there").syncpoints = Some(at);
    }
    fn set_kind(&self, id: SpaceId, at: GpuVa, size: u64, kind: u8) {
        self.give(id, Work::Kind(at, size, kind));
    }
    fn after(&self, id: SpaceId, f: Box<dyn FnOnce() + Send>) {
        if self.spaces.lock().expect("no test failed in it").contains_key(&id) {
            self.give(id, Work::Call(f));
        } else {
            f();
        }
    }
    fn semaphore_region(&self, start: GpuVa, is_there: bool) {
        let mut regions = self.semaphore_regions.lock().expect("no test failed in it");
        match is_there {
            true => regions.push(start.0),
            false => regions.retain(|region| *region != start.0),
        }
    }
    fn on_channel_error(&self, channel: u32, f: Box<dyn FnOnce() + Send>) {
        self.channel(channel, |c| c.error = Some(f));
    }
    fn time(&self) -> u64 {
        0x1234_5678_9abc
    }
    fn display(&self) -> Arc<Display> {
        self.display.clone()
    }
    fn on_refresh(&self, f: Option<Refresher>) {
        *self.refresher.lock().expect("no test failed in it") = f;
    }
}
