//! The console's processor: a guest thread's registers, and how one is run.
//!
//! The kernel owns a [`ThreadContext`] for each guest thread and one [`Cpu`] for each of the six cores. It calls
//! [`Cpu::run`], which returns with an [`Exit`] when the kernel has something to do. Nothing of a thread lives
//! outside of its context, so a thread that waits is only an entry in a table, and it can go on on another core.
#![forbid(unsafe_code)]

mod context;
mod decoder;
mod float;
mod interpreter;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use nx2_mem::Fault;
use nx2_types::VAddr;

pub use context::{Exclusive, ThreadContext};
pub use decoder::{Decoder, Op, decode, patterns};
pub use float::{reciprocal, reciprocal_root};
pub use interpreter::{Interpreter, arithmetic, atomic_access};

/// Why [`Cpu::run`] returned.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Exit {
    /// `SVC #n`. `pc` is already behind it.
    Svc(u16),
    /// The budget is used up, or [`Halt::request`] was called.
    Preempted,
    /// A memory access that is not allowed. `pc` is at the instruction, and nothing of it was done.
    MemoryFault(Fault),
    /// An instruction that the processor does not have, or that is not written yet. `pc` is at it.
    Undefined(u32),
    /// `BRK #n`. `pc` is at it.
    Breakpoint(u16),
}

/// Asks a core to come back from [`Cpu::run`] soon. Clone it for other threads.
#[derive(Clone, Default)]
pub struct Halt(Arc<AtomicBool>);

impl Halt {
    /// Ends the current run, or the next one when none is going on.
    pub fn request(&self) {
        self.0.store(true, Ordering::Release);
    }
    /// Whether a halt has been requested, without clearing it.
    #[inline]
    #[must_use]
    pub fn is_requested(&self) -> bool {
        self.0.load(Ordering::Acquire)
    }
    /// Whether it was asked for, and takes the request back.
    #[must_use]
    pub fn take(&self) -> bool {
        self.0.load(Ordering::Relaxed) && self.0.swap(false, Ordering::AcqRel)
    }
}

/// One of the console's cores. The interpreter and the recompiler both are one, and do the same.
///
/// A host thread runs each core, so instruction caches are shared inside an implementation.
pub trait Cpu: Send {
    /// Runs the thread until something happens or about `budget` instructions are done.
    fn run(&mut self, thread: &mut ThreadContext, budget: u64) -> Exit;

    /// What ends a run of this core from another thread.
    fn halt(&self) -> Halt;

    /// Forgets what it knows of the code in `size` bytes at `start`, on all cores that share it. The kernel calls
    /// this when code is unmapped, or its permission changes. `IC IVAU` does it by itself.
    fn invalidate(&mut self, start: VAddr, size: u64);
}
