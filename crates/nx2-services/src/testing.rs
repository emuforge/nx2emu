//! A small kernel for tests, and a caller that checks that every command was tried.

use std::collections::{HashMap, HashSet};
use std::marker::PhantomData;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use nx2_gpu::{GpuPort, MapFlags, Present, SpaceId, SubmitError, Syncpoints};
use nx2_kernel::ipc::{
    Buffer, Direction, EventId, EventKind, Give, KernelCalls, MemoryId, MemoryKind, Object,
    Outcome, Protocol, Reply, Request, Session, Signal,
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

struct Flag(AtomicBool);

impl Signal for Flag {
    fn signal(&self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

pub struct FakeKernel {
    pub space: AddressSpace,
    pub time: Arc<FakeClock>,
    clock: Arc<dyn Clock>,
    names: Table<EventKind>,
    flags: HashMap<EventId, Arc<Flag>>,
    memories: Table<MemoryKind>,
    pieces: HashMap<MemoryId, Vec<(PAddr, u64)>>,
    next: u64,
    /// Whether a service ended the process.
    pub ended: bool,
}

impl FakeKernel {
    pub fn new() -> Self {
        let physical = PhysicalMemory::new(1 << 20);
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
            memories: Table::default(),
            pieces: HashMap::new(),
            next: 0x1_0000,
            ended: false,
        }
    }
    pub fn seconds_pass(&self, seconds: u64) {
        self.time.0.fetch_add(seconds * COUNTER_HZ, Ordering::Relaxed);
    }
    pub fn events(&self) -> usize {
        self.flags.len()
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
        self.flags.insert(event, Arc::new(Flag(AtomicBool::new(false))));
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
    fn close_event(&mut self, event: EventId) {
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
        Ok(memory)
    }
    fn memory_pieces(&self, memory: MemoryId) -> Vec<(PAddr, u64)> {
        self.pieces[&memory].clone()
    }
    fn allocate_system(&mut self, _size: u64) -> Result<Vec<(PAddr, u64)>, ResultCode> {
        unreachable!("no service here takes memory of the system")
    }
    fn free_system(&mut self, _pieces: &[(PAddr, u64)]) {
        unreachable!("no service here takes memory of the system")
    }
    fn keep_memory(&mut self, _memory: MemoryId) {
        unreachable!("no service here keeps the game's memory")
    }
    fn release_memory(&mut self, _memory: MemoryId) {
        unreachable!("no service here keeps the game's memory")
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
            buffers,
            pid: Some(PID),
        };
        match self.session.request(&request, kernel) {
            Outcome::Reply(reply) => reply,
            Outcome::Pending(_) => panic!("{} {command} waits", T::NAME),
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

/// No service here has anything for the graphics processor.
pub struct NoGpu;

impl GpuPort for NoGpu {
    fn syncpoints(&self) -> Arc<dyn Syncpoints> {
        unreachable!()
    }
    fn create_space(&self, _: u32) -> SpaceId {
        unreachable!()
    }
    fn destroy_space(&self, _: SpaceId) {
        unreachable!()
    }
    fn map(&self, _: SpaceId, _: GpuVa, _: PAddr, _: u64, _: MapFlags) {
        unreachable!()
    }
    fn unmap(&self, _: SpaceId, _: GpuVa, _: u64, _: bool) {
        unreachable!()
    }
    fn open_channel(&self, _: SpaceId) -> u32 {
        unreachable!()
    }
    fn close_channel(&self, _: u32) {
        unreachable!()
    }
    fn submit(&self, _: u32, _: &[u64], _: &[Fence]) -> Result<(), SubmitError> {
        unreachable!()
    }
    fn present(&self, _: Present) {
        unreachable!()
    }
    fn set_kind(&self, _: SpaceId, _: GpuVa, _: u64, _: u8) {
        unreachable!()
    }
    fn after(&self, _: SpaceId, _: Box<dyn FnOnce() + Send>) {
        unreachable!()
    }
    fn on_channel_error(&self, _: u32, _: Box<dyn FnOnce() + Send>) {
        unreachable!()
    }
    fn time(&self) -> u64 {
        unreachable!()
    }
    fn on_refresh(&self, _: Option<Arc<dyn Fn(u64) + Send + Sync>>) {
        unreachable!()
    }
}
