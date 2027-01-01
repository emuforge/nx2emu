//! The machine: wires the parts of nx2emu together. A front end uses this crate and no other.
#![forbid(unsafe_code)]

mod live;
mod no_gpu;
mod spaces;
mod times;
mod watched;

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use nx2_cpu::Interpreter;
use nx2_gpu::{DeviceRanges, Display, FrontEnd, GpuPort, NullRenderer, Renderer, SparseRegions};
use nx2_kernel::{Config, Kernel, MEMORY_SIZE};
use nx2_mem::PhysicalMemory;
use nx2_render::{LoadCallbackStage, LoadEvent, VulkanRenderer};
use nx2_services::{Console, Journal, Profile};
use nx2_types::{COUNTER_HZ, Clock};

pub use live::{BootStage, Live, Start};
pub use nx2_formats::{OpenError, Title, open, verify};
pub use nx2_gpu::DisplaySettings;
pub use nx2_kernel::{CpuFactory, Stopped, Trace};
#[cfg(unix)]
pub use nx2_render::{DmabufFrame, DmabufResult};
pub use nx2_render::{Options as Card, configure_nvidia_shader_disk_cache};
pub use nx2_services::{Applet, SoundOut, hid};
pub use nx2_types::{Anisotropy, GpuAccuracy, MemoryUse, Resolution, Settings, TextureCompression};
pub use times::Times;
pub use watched::{Watched, Watcher};

/// What becomes of the command lists.
#[derive(Default)]
pub enum Drawing {
    /// The first list ends the run.
    #[default]
    End,
    /// They run, macros too, with nothing drawn or computed.
    Count,
    /// They are drawn on a card. The last gets the renderer's log. [`Options::settings`] go before those in here.
    Card(nx2_render::Options, Box<dyn Watcher>, nx2_render::Log),
}

/// Prints `nx2-jit` counts on drop when `NX2EMU_GPU_PROFILE` is set.
struct JitProfileDrop(Arc<nx2_jit::Counts>);

impl Drop for JitProfileDrop {
    fn drop(&mut self) {
        if std::env::var("NX2EMU_GPU_PROFILE")
            .is_ok_and(|value| !value.is_empty() && !value.starts_with('0'))
        {
            eprintln!("JIT counts: {}", self.0);
        }
    }
}

/// The fastest processor for this host: the recompiler, or the interpreter where that does not run.
pub fn fastest_cpu() -> CpuFactory {
    match nx2_jit::Jit::new(nx2_jit::Options::default()) {
        Some(jit) => {
            let _profile = JitProfileDrop(jit.counts());
            Box::new(move |space, clock| {
                let _keep = &_profile;
                jit.core(space, clock)
            })
        }
        None => Box::new(|space, clock| Box::new(Interpreter::new(space.clone(), clock))),
    }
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
    /// What the player chose.
    pub settings: Settings,
    /// The folder for saves. It is made when the game first needs it. Without one, saves last as long as the machine.
    pub saves: Option<PathBuf>,
    /// Makes the processor's cores. Without it, they are the interpreter.
    pub cpu: Option<CpuFactory>,
    /// Where the sound goes. Without it, the game makes sound that nobody hears.
    pub sound: Option<Arc<dyn SoundOut>>,
    /// Gets the times of the clock's start and of each picture.
    pub times: Option<Times>,
}

/// A console with a game in it.
pub struct Machine {
    kernel: Kernel,
    time: Arc<HostClock>,
    pads: hid::Pads,
    applet: Applet,
    display: Arc<Display>,
    /// What the services did not answer.
    journal: Journal,
    /// The first call that needed a graphics processor.
    wanted: Arc<OnceLock<String>>,
    /// The graphics processor's front end.
    front: Option<Arc<FrontEnd>>,
    /// Until it has run.
    times: Option<Times>,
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
        Self::load_with_progress(title, options, &AtomicBool::new(false), &mut |_| {})
    }

    /// Loads a game like [`Machine::load`], reporting startup stages to `on_stage` and cancelling
    /// shader cache builds early if `stop_loading` becomes `true`.
    pub fn load_with_progress(
        title: &Title,
        options: Options,
        stop_loading: &AtomicBool,
        on_stage: &mut (dyn FnMut(BootStage) + Send),
    ) -> Result<Self, String> {
        on_stage(BootStage::Preparing);
        static MACHINES: AtomicU32 = AtomicU32::new(0);
        let number = MACHINES.fetch_add(1, Ordering::Relaxed);
        let name = format!("nx2emu-saves-{}-{number}", std::process::id());
        let temporary = options.saves.is_none().then(|| Temporary(std::env::temp_dir().join(name)));
        let saves = options.saves.or_else(|| temporary.as_ref().map(|folder| folder.0.clone()));
        let time = Arc::new(HostClock::new());
        let clock: Arc<dyn Clock> = time.clone();
        let memory = PhysicalMemory::new(MEMORY_SIZE);
        let sparse_regions = Arc::<SparseRegions>::default();
        let device_ranges = Arc::new(DeviceRanges::new(memory.size()));
        let times = options.times;
        let mut device_name = String::new();
        let renderer: Option<Box<dyn Renderer>> = match options.drawing {
            Drawing::End => None,
            Drawing::Count => {
                Some(Box::new(NullRenderer::new(memory.clone(), drop).with_clock(clock.clone())))
            }
            Drawing::Card(mut card, watcher, log) => {
                on_stage(BootStage::StartingGraphics);
                card.settings = options.settings;
                log(&format!("{:?}", card.settings));
                let has_cache = card.cache.is_some();
                let (regions, ranges) = (sparse_regions.clone(), device_ranges.clone());
                let guest = memory.clone();
                let renderer = VulkanRenderer::new_with_progress(
                    guest,
                    &card,
                    clock.clone(),
                    log,
                    regions,
                    ranges,
                    stop_loading,
                    &mut |event| match event {
                        LoadEvent::DeviceReady(name) => {
                            device_name = name.clone();
                            if has_cache {
                                on_stage(BootStage::ReadingShaderCache { device: name });
                            } else {
                                on_stage(BootStage::LoadingGame { device: name });
                            }
                        }
                        LoadEvent::DiskCache { stage, done, total } => match stage {
                            LoadCallbackStage::Prepare if total > 0 => {
                                on_stage(BootStage::UpdatingShaderCache {
                                    device: device_name.clone(),
                                    done,
                                    total,
                                });
                            }
                            LoadCallbackStage::Prepare => {
                                on_stage(BootStage::ReadingShaderCache {
                                    device: device_name.clone(),
                                });
                            }
                            LoadCallbackStage::Build | LoadCallbackStage::Warm => {
                                on_stage(BootStage::BuildingShaders {
                                    device: device_name.clone(),
                                    done,
                                    total,
                                });
                            }
                            LoadCallbackStage::Complete => {
                                on_stage(BootStage::LoadingGame { device: device_name.clone() });
                            }
                        },
                    },
                )
                .map_err(|why| why.to_string())?;
                Some(Box::new(Watched::new(renderer, watcher, times.clone())))
            }
        };
        if stop_loading.load(Ordering::Relaxed) {
            return Err("cancelled".into());
        }
        on_stage(BootStage::LoadingGame { device: device_name.clone() });
        let front = renderer.map(|renderer| {
            let (regions, ranges) = (sparse_regions.clone(), device_ranges.clone());
            Arc::new(FrontEnd::new(clock.clone(), memory.clone(), renderer, regions, ranges))
        });
        let (gpu, wanted): (Arc<dyn GpuPort>, _) = match &front {
            Some(front) => (front.clone(), Arc::default()),
            None => {
                let gpu = no_gpu::NoGpu::new(clock.clone(), memory.clone());
                let wanted = gpu.wanted.clone();
                (Arc::new(gpu), wanted)
            }
        };
        let config = nx2_services::Config {
            gpu,
            program_id: title.program_id,
            romfs: title.romfs.clone(),
            romfs_image: Some(nx2_formats::romfs_image(&title.romfs)),
            control: title.control.clone(),
            saves: saves.expect("one of the two"),
            sound: options.sound,
            strict: options.strict,
        };
        let mut profile = Profile::default();
        profile.docked = options.settings.docked;
        profile.display.fps_limit = options.settings.fps_limit;
        let services = Console::with_profile(config, profile);
        services.set_sibling_romfs(title.program_romfs.clone());
        let display = services.display().clone();
        let pads = services.pads().clone();
        let applet = services.applet().clone();
        let journal = services.journal().clone();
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
        on_stage(BootStage::StartingGame { device: device_name });
        Ok(Self {
            kernel,
            time,
            pads,
            applet,
            display,
            journal,
            wanted,
            front,
            times,
            _saves: temporary,
        })
    }

    /// What the graphics processor's front end did and did not do. Without one there is nothing to say.
    pub fn left_out(&self) -> Option<String> {
        self.front.as_ref().map(|front| front.report())
    }

    /// What the services did not answer since the last time, each call once.
    #[must_use]
    pub fn unanswered(&self) -> Vec<String> {
        self.journal.take_lines()
    }

    /// The game's threads: what each does or waits for, and where. For the developer, between two runs.
    #[must_use]
    pub fn threads(&self) -> String {
        self.kernel.threads()
    }

    /// The controllers and the touch screen.
    #[must_use]
    pub fn pads(&self) -> &hid::Pads {
        &self.pads
    }

    /// Whether the console is in its dock, and other things that happen around the game.
    #[must_use]
    pub fn applet(&self) -> &Applet {
        &self.applet
    }

    /// How often the display refreshes, and the most pictures a second. A handle that works while the game runs.
    #[must_use]
    pub fn display(&self) -> &Arc<Display> {
        &self.display
    }

    /// Runs until the game ends, or until `stop` is set: then it gives `None`, and can go on with another call.
    /// The console's time stands still in between.
    pub fn run(&mut self, stop: &AtomicBool) -> Option<Stopped> {
        let (halt, done) = (AtomicBool::new(false), AtomicBool::new(false));
        let wake = self.kernel.wake_handle();
        let ended = std::thread::scope(|scope| {
            scope.spawn(|| {
                while !done.load(Ordering::Relaxed) {
                    if (stop.load(Ordering::Relaxed) || self.wanted.get().is_some())
                        && !halt.swap(true, Ordering::Release)
                    {
                        wake.wake_all();
                    }
                    std::thread::sleep(Duration::from_millis(1));
                }
            });
            // Also when a core panics.
            let _done = Done(&done);
            self.time.go_on();
            if let Some(times) = self.times.take() {
                times.note("clock");
            }
            let ended = self.kernel.run(&halt);
            self.time.stand_still();
            ended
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

/// Time as the host has it, but for pauses. The counter starts at 0, and stands still at first.
struct HostClock {
    start: Instant,
    /// Calibrated invariant-TSC tick base when available, avoiding `clock_gettime` vDSO calls.
    tsc_start: Option<u64>,
    /// Pinned lock-free RDTSC parameters read directly by the x86-64 JIT `CNTPCT_EL0` stub.
    fast_clock: Option<Box<nx2_jit::tsc::FastClock>>,
    /// The ticks in all pauses until now.
    lost: AtomicU64,
    /// What it shows during a pause, or [`HostClock::RUNS`].
    paused: AtomicU64,
}

impl HostClock {
    const RUNS: u64 = u64::MAX;

    fn new() -> Self {
        let tsc_start = nx2_jit::tsc::fast_ticks();
        let fast_clock = nx2_jit::tsc::params().zip(tsc_start).map(|((base_tsc, mult), start)| {
            Box::new(nx2_jit::tsc::FastClock::new_paused(base_tsc, mult, start))
        });
        Self {
            start: Instant::now(),
            tsc_start,
            fast_clock,
            lost: AtomicU64::new(0),
            paused: AtomicU64::new(0),
        }
    }
    /// Ticks since the start, pauses included.
    fn all(&self) -> u64 {
        if let (Some(base), Some(now)) = (self.tsc_start, nx2_jit::tsc::fast_ticks()) {
            return now.saturating_sub(base);
        }
        // 31_250_000 Hz * 32 == 1_000_000_000 ns/s, so shifting right by 5 is exact without u128 division.
        const _: () = assert!(COUNTER_HZ * 32 == 1_000_000_000);
        let ticks = self.start.elapsed().as_nanos() >> 5;
        u64::try_from(ticks).expect("a machine does not run for centuries")
    }
    fn go_on(&self) {
        let paused = self.paused.load(Ordering::Acquire);
        if paused != Self::RUNS {
            let lost = self.all() - paused;
            self.lost.store(lost, Ordering::Relaxed);
            if let Some(fast) = &self.fast_clock {
                fast.sub_ticks.store(self.tsc_start.unwrap_or(0) + lost, Ordering::Release);
                fast.paused.store(Self::RUNS, Ordering::Release);
            }
            self.paused.store(Self::RUNS, Ordering::Release);
        }
    }
    fn stand_still(&self) {
        let now = self.ticks();
        if let Some(fast) = &self.fast_clock {
            fast.paused.store(now, Ordering::Release);
        }
        self.paused.store(now, Ordering::Release);
    }
}

impl Clock for HostClock {
    #[inline]
    fn ticks(&self) -> u64 {
        if let Some(fast) = &self.fast_clock
            && let Some(ticks) = fast.ticks_if_running()
        {
            return ticks;
        }
        match self.paused.load(Ordering::Acquire) {
            Self::RUNS => self.all().saturating_sub(self.lost.load(Ordering::Relaxed)),
            paused => paused,
        }
    }
    fn unix_seconds(&self) -> i64 {
        let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default();
        i64::try_from(now.as_secs()).expect("the date is in this age")
    }
    fn fast_clock_addr(&self) -> usize {
        self.fast_clock.as_deref().map_or(0, |fast| std::ptr::from_ref(fast) as usize)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_clock_stands_still_in_a_pause_and_goes_on_from_there() {
        let clock = HostClock::new();
        let wait = || std::thread::sleep(Duration::from_millis(20));
        let ticks = |ms: u64| COUNTER_HZ / 1000 * ms;
        wait();
        assert_eq!(clock.ticks(), 0);
        clock.go_on();
        wait();
        clock.stand_still();
        let paused = clock.ticks();
        assert!(paused >= ticks(20));
        wait();
        assert_eq!(clock.ticks(), paused);
        let before = clock.all();
        clock.go_on();
        let gone = clock.all() - before;
        assert!(clock.ticks() >= paused);
        wait();
        // Nothing of the pause is in it.
        assert!(clock.ticks() >= paused + ticks(20));
        assert!(clock.ticks() <= paused + clock.all() - before + gone);
    }
}
