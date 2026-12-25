//! What the kernel and the services say to each other.
//!
//! The kernel parses a message into a [`Request`] and gives it to the [`Session`] that the handle belongs to. The
//! session answers with a [`Reply`], or says [`Outcome::Pending`] with an event: it is asked the same thing again
//! when that event is signalled. **It never blocks**, as it runs on a guest core's thread, under the kernel's lock. What
//! takes long goes into [`Outcome::Later`].

use std::sync::Arc;

use nx2_mem::AddressSpace;
use nx2_types::{Clock, Id, ResultCode, VAddr};

/// An event or an interrupt, in the kernel's table.
#[derive(Debug)]
pub struct EventKind;
/// A stretch of memory with a handle: shared memory, transfer memory or a code region.
#[derive(Debug)]
pub struct MemoryKind;
/// An event.
pub type EventId = Id<EventKind>;
/// Memory with a handle.
pub type MemoryId = Id<MemoryKind>;

/// How a request is written.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Protocol {
    /// The older form, with a header in the data (`SFCI`).
    Cmif,
    /// The shorter form, whose command is in the message's type.
    Tipc,
}

/// What a buffer is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Direction {
    /// The service reads it.
    In,
    /// The service writes it.
    Out,
    /// Both.
    InOut,
}

/// A buffer in the caller's memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Buffer {
    /// Its address. Zero for one that the caller left out.
    pub address: VAddr,
    /// Bytes.
    pub size: u64,
    /// Which way it goes.
    pub direction: Direction,
    /// Whether the message gave it through the pointer buffer (a static descriptor), and not as mapped memory.
    pub pointer: bool,
}

/// A handle that came with a request, looked up.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Object {
    /// The caller's own process.
    Process,
    /// An event: the end that signals, or the end that waits.
    Event {
        /// Which one.
        event: EventId,
        /// Whether it is the end that signals.
        writable: bool,
    },
    /// Shared or transfer memory.
    Memory(MemoryId),
    /// A session with one of the services, by its [`Session::token`].
    Session(u64),
    /// Something else, or a handle that is not valid.
    Other(u32),
}

/// A message to a service.
#[derive(Debug)]
pub struct Request<'a> {
    /// How it was written. An answer has the same form.
    pub protocol: Protocol,
    /// The command's number.
    pub command: u32,
    /// The parameters, without any header. For a domain, without its header too.
    pub data: &'a [u8],
    /// Handles that the caller keeps.
    pub copied: &'a [Object],
    /// Handles that the caller gives away.
    pub moved: &'a [Object],
    /// Sessions that are named as objects of the caller's domain.
    pub objects: &'a [Object],
    /// Its buffers, in the message's order: pointers in, mapped in, mapped out, mapped both ways, pointers out.
    pub buffers: &'a [Buffer],
    /// The caller's process number, when it was sent.
    pub pid: Option<u64>,
}

/// What a service gives back with an answer.
pub enum Give {
    /// A copy of the event's end that waits.
    Event(EventId),
    /// The event's end that signals.
    WritableEvent(EventId),
    /// A handle for memory.
    Memory(MemoryId),
    /// A session of its own, with a copied handle. The graphics server's sessions are given like this.
    Session(Box<dyn Session>),
}

/// An answer.
#[derive(Default)]
#[must_use]
pub struct Reply {
    /// The result code.
    pub result: ResultCode,
    /// The values, laid out as the caller expects them, without any header.
    pub data: Vec<u8>,
    /// Handles that are copied to the caller.
    pub copies: Vec<Give>,
    /// New sessions, which are moved to the caller, or are objects of its domain.
    pub sessions: Vec<Box<dyn Session>>,
    /// Null move-handle slots included in the reply (for TIPC commands such as `sm:GetService`
    /// whose error reply still carries a zeroed handle descriptor before the result word).
    pub null_moves: usize,
    /// How many bytes were written to each pointer buffer that goes out, for the message's descriptors.
    pub pointer_sizes: Vec<u64>,
}

impl Reply {
    /// Success without values.
    pub fn ok() -> Self {
        Self::default()
    }
    /// An error.
    pub fn error(result: ResultCode) -> Self {
        Self { result, ..Self::default() }
    }
    /// Success with values.
    pub fn with(data: impl Into<Vec<u8>>) -> Self {
        Self { data: data.into(), ..Self::default() }
    }
}

/// The rest of a request, for a thread of the host. It has no [`KernelCalls`], and takes along what it needs.
pub type Work = Box<dyn FnOnce() -> Reply + Send>;

/// What came of a request.
#[must_use]
pub enum Outcome {
    /// The answer.
    Reply(Reply),
    /// Ask again when this event is signalled. The caller's thread waits until then.
    Pending(EventId),
    /// This gives the answer, without the kernel's lock. The caller's thread waits, and all else goes on.
    Later(Work),
    /// The machine stops here with [`crate::Stopped::Unknown`], and the caller gets no answer. For `strict`.
    Stop(String),
}

/// What the kernel does for a service while it answers.
pub trait KernelCalls {
    /// The caller's memory.
    fn memory(&self) -> &AddressSpace;
    /// Time.
    fn clock(&self) -> &Arc<dyn Clock>;
    /// A new event. It stays signalled until it is cleared.
    fn create_event(&mut self) -> EventId;
    /// What signals an event later, from any thread.
    fn signaller(&self, event: EventId) -> Arc<dyn Signal>;
    /// Signals an event now.
    fn signal(&mut self, event: EventId);
    /// Clears an event.
    fn clear(&mut self, event: EventId);
    /// Whether an event is signalled.
    fn is_signalled(&self, event: EventId) -> bool;
    /// Calls `f` each time that the game signals the event, until the event is closed. `f` is short and does not wait. Of
    /// the kernel it may only use [`Signal::signal`].
    fn on_signalled(&mut self, event: EventId, f: Box<dyn Fn() + Send + Sync>);
    /// Closes an event that a service made.
    fn close_event(&mut self, event: EventId);
    /// New shared memory that the service writes and the caller maps.
    fn create_shared_memory(
        &mut self,
        size: u64,
        caller_writes: bool,
    ) -> Result<MemoryId, ResultCode>;
    /// Where memory with a handle is in main memory, in pieces of address and size. They stay valid while the service keeps
    /// the memory, from [`KernelCalls::keep_memory`] to [`KernelCalls::release_memory`].
    fn memory_pieces(&self, memory: MemoryId) -> Vec<(nx2_types::PAddr, u64)>;
    /// Memory of the system's part, for what a service keeps for the game, in pieces.
    ///
    /// [`KernelCalls::free_system`] gives them back.
    fn allocate_system(&mut self, size: u64) -> Result<Vec<(nx2_types::PAddr, u64)>, ResultCode>;
    /// Gives back what [`KernelCalls::allocate_system`] gave.
    fn free_system(&mut self, pieces: &[(nx2_types::PAddr, u64)]);
    /// The same memory, for a service that takes and gives back some of it on other threads.
    fn system_memory(&self) -> Arc<dyn SystemMemory>;
    /// Keeps pages of main memory from being given to anything else until the hold is dropped, on any thread. What the game
    /// does with its addresses in between changes nothing for the holder. Holds can overlap. A kernel for tests that has
    /// no use for it can leave it out.
    fn hold_pages(&mut self, pieces: &[(nx2_types::PAddr, u64)]) -> Box<dyn Send + Sync> {
        unimplemented!("this kernel cannot hold {} pieces", pieces.len())
    }
    /// Keeps memory that came with a request, also after the caller closes its handle.
    fn keep_memory(&mut self, memory: MemoryId);
    /// Ends that.
    fn release_memory(&mut self, memory: MemoryId);
    /// Ends the process once the request is answered.
    fn exit_process(&mut self);
    /// Maps normal RW heap memory into a free ASLR slot as dynamic code memory (for `ro:1`/`ldr:ro`).
    fn map_code_memory(
        &mut self,
        src: VAddr,
        size: u64,
        bss: Option<(VAddr, u64)>,
    ) -> Result<VAddr, ResultCode> {
        let _ = (src, size, bss);
        Err(ResultCode::new(1, 33))
    }
    /// Sets segment permissions (`rx_size`, `ro_size`, `rw_size`) on mapped dynamic code memory.
    fn protect_code_memory(
        &mut self,
        base: VAddr,
        rx_size: u64,
        ro_size: u64,
        rw_size: u64,
    ) -> Result<(), ResultCode> {
        let _ = (base, rx_size, ro_size, rw_size);
        Err(ResultCode::new(1, 33))
    }
    /// Unmaps dynamic code memory and restores the source heap pages.
    fn unmap_code_memory(
        &mut self,
        base: VAddr,
        src: VAddr,
        size: u64,
        bss: Option<(VAddr, u64)>,
    ) -> Result<(), ResultCode> {
        let _ = (base, src, size, bss);
        Err(ResultCode::new(1, 33))
    }
}

/// The system's part of main memory, from any thread. It has a lock of its own, and never waits for the kernel's.
pub trait SystemMemory: Send + Sync {
    /// Takes `size` bytes, a multiple of the page size, in pieces. They are zero. `None` when there is not enough.
    fn take(&self, size: u64) -> Option<Vec<(nx2_types::PAddr, u64)>>;
    /// Gives back what [`SystemMemory::take`] gave.
    fn give_back(&self, pieces: &[(nx2_types::PAddr, u64)]);
}

/// Signals one event from any thread.
pub trait Signal: Send + Sync {
    /// Signals it. It never waits, also when the same thread is answering a request or is in [`KernelCalls::on_signalled`]'s
    /// function, and it does nothing for an event that is closed.
    fn signal(&self);
}

/// One open session, or one object of a domain.
pub trait Session: Send {
    /// The interface's name, for the log.
    fn name(&self) -> &'static str;
    /// The command's name, for the log, or `None` when it is not known.
    fn command_name(&self, protocol: Protocol, command: u32) -> Option<&'static str>;
    /// A number that tells this session from others, for services that are given their own sessions back.
    fn token(&self) -> u64 {
        0
    }
    /// Answers a request.
    fn request(&mut self, request: &Request<'_>, kernel: &mut dyn KernelCalls) -> Outcome;
    /// The last handle was closed.
    fn close(&mut self, kernel: &mut dyn KernelCalls) {
        let _ = kernel;
    }
}

/// All services of the console.
pub trait Services: Send {
    /// Opens a named port (`sm:` is the only one that a game connects to).
    fn connect(
        &mut self,
        port: &str,
        kernel: &mut dyn KernelCalls,
    ) -> Result<Box<dyn Session>, ResultCode>;
}
