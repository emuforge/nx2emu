//! The console's kernel: processes, threads, memory, handles, IPC and system calls.
//!
//! Objects are entries of tables with typed identifiers, and nothing holds another object. A system call returns to
//! the kernel's loop, and a thread that waits is an entry with a reason: there are no fibers.
//!
//! The kernel does not know the services. It hands each request to a [`Services`] that [`Kernel::new`] is given.
#![forbid(unsafe_code)]

mod bell;
mod blocks;
mod capabilities;
mod describe;
mod events;
mod handles;
pub mod ipc;
mod load;
mod machine;
mod memories;
mod memory;
mod message;
mod pages;
mod process;
mod results;
mod sessions;
mod svc;
#[cfg(test)]
mod tests;
mod threads;
mod waits;
mod work;

use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};

use nx2_cpu::Cpu;
use nx2_formats::Title;
use nx2_mem::{AddressSpace, PhysicalMemory};
use nx2_types::Clock;

use bell::{Bell, Bells, Mail};
use ipc::Services;
use machine::Machine;
use threads::Threads;

/// The console's cores, and the threads of the host that run them.
pub const CORES: usize = 6;

/// How much main memory to give a kernel. The console has 12 GiB. the upstream reference adds 8 GiB for what the console keeps in a
/// graphics server's part (row N80). A page takes no memory of the host before it is written.
pub const MEMORY_SIZE: u64 = 20 << 30;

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

/// Handle for waking all guest cores immediately when shutting down or pausing.
#[derive(Clone)]
pub struct WakeHandle {
    wake: Bells,
    halts: Vec<nx2_cpu::Halt>,
}

impl WakeHandle {
    /// Signals every core's halt flag and rings every idle bell so `Kernel::run` returns promptly.
    pub fn wake_all(&self) {
        for halt in &self.halts {
            halt.request();
        }
        for bell in self.wake.iter() {
            bell.ring();
        }
    }
}

/// The kernel with its one process.
pub struct Kernel {
    wake: Bells,
    cores: Vec<Box<dyn Cpu>>,
    state: State,
}

/// What a kernel has: before, and with a process.
enum State {
    Empty(Config),
    Loaded(Box<Mutex<Machine>>),
    /// While it is loaded, and when that failed.
    Failed,
}

impl Kernel {
    /// A kernel without a process.
    #[must_use]
    pub fn new(config: Config) -> Self {
        let wake = Arc::new(std::array::from_fn(|_| Bell::default()));
        Self { wake, cores: Vec::new(), state: State::Empty(config) }
    }

    /// Loads the title's program and makes its first thread. This works once.
    pub fn load(&mut self, title: &Title) -> Result<(), String> {
        let State::Empty(config) = std::mem::replace(&mut self.state, State::Failed) else {
            return Err("this kernel had a program already".into());
        };
        let seed = config.clock.unix_seconds() as u64 ^ config.clock.ticks() << 32;
        let mut threads = Threads::new(self.wake.clone());
        let process = load::load(title, config.memory.clone(), &mut threads, seed)
            .map_err(|why| format!("{:016x}: {why}", title.program_id))?;
        let core = |_| (config.cpu)(&process.memory.space, config.clock.clone());
        self.cores = (0..CORES).map(core).collect();
        threads.halts = self.cores.iter().map(|core| core.halt()).collect();
        let mail = Mail::new(self.wake.clone());
        mail.halts.set(threads.halts.clone()).unwrap_or_else(|_| unreachable!("it is new"));
        let machine = Machine::new(config, process, threads, Arc::new(mail));
        self.state = State::Loaded(Box::new(Mutex::new(machine)));
        Ok(())
    }

    /// The program's threads: what each does or waits for, and where. For the developer, between two runs.
    #[must_use]
    pub fn threads(&self) -> String {
        let State::Loaded(machine) = &self.state else { return String::new() };
        machine.lock().expect("no panic under the kernel's lock").describe_threads()
    }

    /// Returns a handle that wakes all running and idle cores immediately when stopping.
    #[must_use]
    pub fn wake_handle(&self) -> WakeHandle {
        WakeHandle {
            wake: self.wake.clone(),
            halts: self.cores.iter().map(|core| core.halt()).collect(),
        }
    }

    /// Runs the cores, each on a thread of its own, until the process ends or `stop` is asked for. It returns when
    /// all threads are back: with why the process ended, or with nothing when it can go on.
    pub fn run(&mut self, stop: &AtomicBool) -> Option<Stopped> {
        let State::Loaded(machine) = &self.state else {
            return Some(Stopped::Crashed("no program is loaded".into()));
        };
        let wake = &*self.wake;
        std::thread::scope(|scope| {
            for (number, cpu) in self.cores.iter_mut().enumerate() {
                std::thread::Builder::new()
                    .name(format!("core {number}"))
                    .spawn_scoped(scope, move || {
                        machine::run_core(machine, wake, number, &mut **cpu, stop);
                    })
                    .expect("the system can start a thread");
            }
        });
        machine.lock().expect("no panic under the kernel's lock").stopped.clone()
    }
}
