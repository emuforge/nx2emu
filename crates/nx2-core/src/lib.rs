//! The machine: wires the parts of nx2emu together. A front end uses this crate and no other.
#![forbid(unsafe_code)]

mod no_gpu;
mod spaces;
mod watched;

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use nx2_cpu::Interpreter;
use nx2_gpu::{FrontEnd, GpuPort, NullRenderer, Renderer};
use nx2_kernel::{Config, Kernel, MEMORY_SIZE};
use nx2_mem::PhysicalMemory;
use nx2_services::Console;
use nx2_types::{COUNTER_HZ, Clock};
use nx2_vk::VulkanRenderer;

pub use nx2_formats::{OpenError, Title, open, verify};
pub use nx2_kernel::{CpuFactory, Stopped, Trace};
pub use watched::{Watched, Watcher};

/// What becomes of the command lists.
#[derive(Default)]
pub enum Drawing {
    /// The first list ends the run.
    #[default]
    End,
    /// They run, macros too, with nothing drawn or computed.
    Count,
    /// They are drawn on a card. The last gets the renderer's log.
    Card(nx2_vk::Options, Box<dyn Watcher>, nx2_vk::Log),
}

/// How a machine is started.
#[derive(Default)]
pub struct Options {
    /// Stop at the first call that nothing answers.
    pub strict: bool,
    /// Gets a line for each system call. They hold a game's messages.
    pub trace: Option<Trace>,
    /// What becomes of the command lists.
    pub drawing: Drawing,
    /// The folder for saves. It is made when the game first needs it. Without one, saves last as long as the machine.
    pub saves: Option<PathBuf>,
    /// Makes the processor's cores. Without it, they are the interpreter.
    pub cpu: Option<CpuFactory>,
}

/// A console with a game in it.
pub struct Machine {
    kernel: Kernel,
    /// The first call that needed a graphics processor.
    wanted: Arc<OnceLock<String>>,
    /// The graphics processor's front end.
    front: Option<Arc<FrontEnd>>,
    _saves: Option<Temporary>,
}

/// A folder that goes with the machine.
struct Temporary(PathBuf);

impl Drop for Temporary {
    fn drop(&mut self) {
        // It is not there when nothing was saved.
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

impl Machine {
    /// Loads a game. Nothing runs yet.
    pub fn load(title: &Title, options: Options) -> Result<Self, String> {
        static MACHINES: AtomicU32 = AtomicU32::new(0);
        let number = MACHINES.fetch_add(1, Ordering::Relaxed);
        let name = format!("nx2emu-saves-{}-{number}", std::process::id());
        let temporary = options.saves.is_none().then(|| Temporary(std::env::temp_dir().join(name)));
        let saves = options.saves.or_else(|| temporary.as_ref().map(|folder| folder.0.clone()));
        let clock: Arc<dyn Clock> = Arc::new(HostClock(Instant::now()));
        let memory = PhysicalMemory::new(MEMORY_SIZE);
        let renderer: Option<Box<dyn Renderer>> = match options.drawing {
            Drawing::End => None,
            Drawing::Count => {
                Some(Box::new(NullRenderer::new(memory.clone(), drop).with_clock(clock.clone())))
            }
            Drawing::Card(options, watcher, log) => {
                let renderer = VulkanRenderer::new(memory.clone(), &options, clock.clone(), log)
                    .map_err(|why| why.to_string())?;
                Some(Box::new(Watched::new(renderer, watcher)))
            }
        };
        let front = renderer
            .map(|renderer| Arc::new(FrontEnd::new(clock.clone(), memory.clone(), renderer)));
        let (gpu, wanted): (Arc<dyn GpuPort>, _) = match &front {
            Some(front) => (front.clone(), Arc::default()),
            None => {
                let gpu = no_gpu::NoGpu::new(clock.clone(), memory.clone());
                let wanted = gpu.wanted.clone();
                (Arc::new(gpu), wanted)
            }
        };
        let services = Console::new(nx2_services::Config {
            gpu,
            program_id: title.program_id,
            romfs: title.romfs.clone(),
            romfs_image: Some(nx2_formats::romfs_image(&title.romfs)),
            control: title.control.clone(),
            saves: saves.expect("one of the two"),
            strict: options.strict,
        });
        let mut kernel = Kernel::new(Config {
            memory,
            cpu: options.cpu.unwrap_or_else(|| {
                Box::new(|space, clock| Box::new(Interpreter::new(space.clone(), clock)))
            }),
            services: Box::new(services),
            clock,
            strict: options.strict,
            trace: options.trace,
        });
        kernel.load(title)?;
        Ok(Self { kernel, wanted, front, _saves: temporary })
    }

    /// What the graphics processor's front end did and did not do. Without one there is nothing to say.
    pub fn left_out(&self) -> Option<String> {
        self.front.as_ref().map(|front| front.report())
    }

    /// Runs until the game ends, or until `stop` is set: then it gives `None`, and can go on with another call.
    pub fn run(&mut self, stop: &AtomicBool) -> Option<Stopped> {
        let (halt, done) = (AtomicBool::new(false), AtomicBool::new(false));
        let ended = std::thread::scope(|scope| {
            scope.spawn(|| {
                while !done.load(Ordering::Relaxed) {
                    if stop.load(Ordering::Relaxed) || self.wanted.get().is_some() {
                        halt.store(true, Ordering::Relaxed);
                    }
                    std::thread::sleep(Duration::from_millis(1));
                }
            });
            // Also when a core panics.
            let _done = Done(&done);
            self.kernel.run(&halt)
        });
        let wanted = || self.wanted.get().map(|call| Stopped::Unknown(call.clone()));
        ended.or_else(wanted)
    }
}

/// Sets a flag at the end of its scope.
struct Done<'a>(&'a AtomicBool);

impl Drop for Done<'_> {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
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
