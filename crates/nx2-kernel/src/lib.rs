//! The console's kernel: processes, threads, memory, handles, IPC and system calls.
//!
//! Objects are entries of tables with typed identifiers, and nothing holds another object. A system call returns to
//! the kernel's loop, and a thread that waits is an entry with a reason: there are no fibers.
//!
//! The kernel does not know the services. It hands each request to a [`Services`] that [`Kernel::new`] is given.
#![forbid(unsafe_code)]

pub mod ipc;

use std::sync::Arc;

use nx2_cpu::Cpu;
use nx2_formats::Title;
use nx2_mem::{AddressSpace, PhysicalMemory};
use nx2_types::Clock;

use ipc::Services;

/// The console's cores, and the threads of the host that run them.
pub const CORES: usize = 6;

/// Makes a core for a process's address space: the interpreter or the recompiler. It is called [`CORES`] times.
pub type CpuFactory = Box<dyn Fn(&AddressSpace, Arc<dyn Clock>) -> Box<dyn Cpu> + Send>;

/// Gets a line for each call that is traced.
pub type Trace = Box<dyn FnMut(&str) + Send>;

/// What a kernel is made of.
pub struct Config {
    /// Main memory.
    pub memory: PhysicalMemory,
    /// Makes the cores.
    pub cpu: CpuFactory,
    /// Answers the requests.
    pub services: Box<dyn Services>,
    /// Time.
    pub clock: Arc<dyn Clock>,
    /// Stop at the first system call that is unknown, and do not go on with an error.
    pub strict: bool,
    /// Gets a line for each system call, when they are traced.
    pub trace: Option<Trace>,
}

/// Why a machine stopped.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Stopped {
    /// The game ended by itself.
    Exited,
    /// The game cannot go on: what it said, or what it did that is not allowed.
    Crashed(String),
    /// Something that is not known, with [`Config::strict`].
    Unknown(String),
}

/// The kernel with its one process.
pub struct Kernel {
    #[expect(dead_code, reason = "nothing runs yet")]
    config: Config,
}

impl Kernel {
    /// A kernel without a process.
    #[must_use]
    pub fn new(config: Config) -> Self {
        Self { config }
    }

    /// Loads the title's program and makes its first thread.
    pub fn load(&mut self, title: &Title) -> Result<(), String> {
        Err(format!("{:016x}: the kernel cannot load a program yet", title.program_id))
    }

    /// Runs the cores, each on a thread of its own, until the process ends or `stop` is asked for. It returns when
    /// all threads are back.
    pub fn run(&mut self, stop: &std::sync::atomic::AtomicBool) -> Option<Stopped> {
        let _ = stop;
        Some(Stopped::Exited)
    }
}
