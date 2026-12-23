//! The machine: wires the parts of nx2emu together. A front end uses this crate and no other.
#![forbid(unsafe_code)]

use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use nx2_cpu::Interpreter;
use nx2_kernel::ipc::{KernelCalls, Services, Session};
use nx2_kernel::{Config, Kernel, MEMORY_SIZE};
use nx2_mem::PhysicalMemory;
use nx2_types::{COUNTER_HZ, Clock, ResultCode};

pub use nx2_formats::{OpenError, Title, open, verify};
pub use nx2_kernel::{Stopped, Trace};

/// How a machine is started.
#[derive(Default)]
pub struct Options {
    /// Stop at the first call that nothing answers.
    pub strict: bool,
    /// Gets a line for each system call. They hold a game's messages.
    pub trace: Option<Trace>,
}

/// A console with a game in it.
pub struct Machine {
    kernel: Kernel,
}

impl Machine {
    /// Loads a game. Nothing runs yet.
    pub fn load(title: &Title, options: Options) -> Result<Self, String> {
        let mut kernel = Kernel::new(Config {
            memory: PhysicalMemory::new(MEMORY_SIZE),
            cpu: Box::new(|space, clock| Box::new(Interpreter::new(space.clone(), clock))),
            services: Box::new(NoServices),
            clock: Arc::new(HostClock(Instant::now())),
            strict: options.strict,
            trace: options.trace,
        });
        kernel.load(title)?;
        Ok(Self { kernel })
    }

    /// Runs until the game ends, or until `stop` is set: then it gives `None`, and can go on with another call.
    pub fn run(&mut self, stop: &AtomicBool) -> Option<Stopped> {
        self.kernel.run(stop)
    }
}

/// Time as the host has it. The counter starts with the machine.
struct HostClock(Instant);

impl Clock for HostClock {
    fn ticks(&self) -> u64 {
        let ticks = self.0.elapsed().as_nanos() * u128::from(COUNTER_HZ) / 1_000_000_000;
        u64::try_from(ticks).expect("a machine does not run for centuries")
    }
    fn unix_seconds(&self) -> i64 {
        let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default();
        i64::try_from(now.as_secs()).expect("the date is in this age")
    }
}

/// Stands in until the kernel has messages: then `nx2_services::Console` comes here.
struct NoServices;

impl Services for NoServices {
    fn connect(
        &mut self,
        _port: &str,
        _kernel: &mut dyn KernelCalls,
    ) -> Result<Box<dyn Session>, ResultCode> {
        Err(ResultCode::new(1, 121))
    }
}
