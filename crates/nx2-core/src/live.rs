//! A console that runs by itself, on its own threads, for a front end that looks at it now and then.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use nx2_gpu::{Display, DisplaySettings, Frame};
#[cfg(unix)]
use nx2_render::DmabufResult;
use nx2_render::{Pictures, Shared, VulkanRenderer};

use crate::{
    Applet, Card, Drawing, Machine, Options, Settings, SoundOut, Stopped, Times, Title, Watcher,
    hid,
};

/// What the console is doing before the game shows its first picture.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum BootStage {
    /// Allocating console memory and preparing to start.
    #[default]
    Preparing,
    /// Opening Vulkan and selecting a graphics card.
    StartingGraphics,
    /// Reading and checking the shader cache on disk.
    ReadingShaderCache {
        /// Graphics card name reported by Vulkan.
        device: String,
    },
    /// Updating cached shaders recorded by an earlier build.
    UpdatingShaderCache {
        /// Graphics card name reported by Vulkan.
        device: String,
        /// Number of shader programs updated so far.
        done: usize,
        /// Total shader programs to update.
        total: usize,
    },
    /// Building cached Vulkan shader pipelines before the game starts.
    BuildingShaders {
        /// Graphics card name reported by Vulkan.
        device: String,
        /// Number of cached pipelines built so far.
        done: usize,
        /// Total cached pipelines to build at boot.
        total: usize,
    },
    /// Loading the game executables and filesystem into console memory.
    LoadingGame {
        /// Graphics card name reported by Vulkan, if a card is used.
        device: String,
    },
    /// Guest CPU is running; waiting for the game to present its first picture.
    StartingGame {
        /// Graphics card name reported by Vulkan, if a card is used.
        device: String,
    },
}

impl BootStage {
    /// Graphics card name once Vulkan has selected one.
    #[must_use]
    pub fn device(&self) -> Option<&str> {
        let name = match self {
            Self::Preparing | Self::StartingGraphics => return None,
            Self::ReadingShaderCache { device }
            | Self::UpdatingShaderCache { device, .. }
            | Self::BuildingShaders { device, .. }
            | Self::LoadingGame { device }
            | Self::StartingGame { device } => device.as_str(),
        };
        (!name.is_empty()).then_some(name)
    }
}

/// How a console is started.
pub struct Start {
    /// The folder for saves.
    pub saves: PathBuf,
    /// Which card draws.
    pub card: Card,
    /// What the player chose.
    pub settings: Settings,
    /// Where the sound goes.
    pub sound: Arc<dyn SoundOut>,
    /// Gets the times of the clock's start and of each picture.
    pub times: Option<Times>,
    /// Called on a thread of the console when there is a new picture or startup progress. It is short.
    pub on_picture: Arc<dyn Fn() + Send + Sync>,
}

/// The console. It is turned off when this goes. Nothing here waits long for the console.
pub struct Live {
    shared: Arc<Common>,
    machine: Option<JoinHandle<()>>,
}

/// Controls and settings updated before asynchronous boot finishes.
#[derive(Default)]
struct Pending {
    pads: [Option<Option<hid::Pad>>; 8],
    docked: Option<bool>,
    fps_limit: Option<u32>,
}

/// Handles populated once [`Machine::load_with_progress`] completes.
struct Ready {
    pads: hid::Pads,
    applet: Applet,
    display: Arc<Display>,
}

#[derive(Default)]
struct Common {
    /// Set to have the machine come back from the game.
    stop: AtomicBool,
    /// Set on shutdown to cancel disk shader cache builds early.
    cancel_load: AtomicBool,
    /// True once [`Machine::load_with_progress`] has completed (successfully or with an error).
    boot_done: AtomicBool,
    stage: Mutex<BootStage>,
    wish: Mutex<Wish>,
    changed: Condvar,
    pictures: OnceLock<Pictures>,
    ready: OnceLock<Ready>,
    pending: Mutex<Pending>,
    /// There is a picture that nobody has read yet.
    new: AtomicBool,
    ended: Mutex<Option<String>>,
}

/// What the front end wants of the machine's thread.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum Wish {
    #[default]
    Pause,
    Run,
    End,
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Says that there is a picture.
struct Newest(Arc<Common>, Arc<dyn Fn() + Send + Sync>);

impl Watcher for Newest {
    fn started(&mut self, renderer: &VulkanRenderer) {
        // There is one renderer for a console.
        let _ = self.0.pictures.set(renderer.pictures());
    }
    fn shown(&mut self, _: &mut VulkanRenderer) {
        self.0.new.store(true, Ordering::Release);
        (self.1)();
    }
}

/// Publishes `machine`'s live control handles and applies any changes queued while booting.
fn attach_ready(shared: &Common, machine: &Machine) {
    let pads = machine.pads().clone();
    let applet = machine.applet().clone();
    let display = machine.display().clone();
    let pending = {
        let mut guard = lock(&shared.pending);
        let _ = shared.ready.set(Ready {
            pads: pads.clone(),
            applet: applet.clone(),
            display: display.clone(),
        });
        std::mem::take(&mut *guard)
    };
    for (player, state) in pending.pads.into_iter().enumerate() {
        if let Some(pad) = state {
            pads.set(player, pad);
        }
    }
    if let Some(docked) = pending.docked {
        applet.set_docked(docked);
    }
    if let Some(fps_limit) = pending.fps_limit {
        display.set(DisplaySettings { fps_limit, ..display.settings() });
    }
    shared.boot_done.store(true, Ordering::Release);
}

/// Runs the machine thread's pause/run/end loop.
fn run_loop(shared: &Common, mut machine: Machine) {
    loop {
        let mut wish = lock(&shared.wish);
        while *wish == Wish::Pause {
            wish = shared.changed.wait(wish).unwrap_or_else(PoisonError::into_inner);
        }
        if *wish == Wish::End {
            return;
        }
        // With the lock, so that a wish that comes now is not lost.
        shared.stop.store(false, Ordering::Relaxed);
        drop(wish);
        if let Some(why) = machine.run(&shared.stop) {
            *lock(&shared.ended) = Some(match why {
                Stopped::Exited => "the game ended".to_owned(),
                Stopped::Crashed(why) => why,
                Stopped::Unknown(call) => format!("nothing answers {call}"),
            });
            return;
        }
    }
}

impl Live {
    /// Turns the console on with a game synchronously. It is paused until [`Live::run`].
    pub fn start(title: &Title, start: Start) -> Result<Self, String> {
        let shared = Arc::new(Common::default());
        let log = Arc::new(|line: &str| eprintln!("{line}"));
        let newest = Box::new(Newest(shared.clone(), start.on_picture));
        let machine = Machine::load(
            title,
            Options {
                drawing: Drawing::Card(start.card, newest, log),
                settings: start.settings,
                saves: Some(start.saves),
                sound: Some(start.sound),
                times: start.times,
                cpu: Some(crate::fastest_cpu()),
                ..Options::default()
            },
        )?;
        *lock(&shared.stage) = BootStage::StartingGame { device: String::new() };
        attach_ready(&shared, &machine);
        let of_thread = shared.clone();
        let thread = std::thread::Builder::new()
            .name("machine".into())
            .spawn(move || run_loop(&of_thread, machine));
        let machine = Some(thread.map_err(|why| why.to_string())?);
        Ok(Self { shared, machine })
    }

    /// Starts the console asynchronously on its worker thread so a window can open immediately and
    /// display [`Live::boot_stage`] progress while Vulkan initializes, cached shaders build, and
    /// the game loads. It is paused until [`Live::run`].
    pub fn start_async(title: Title, start: Start) -> Result<Self, String> {
        let shared = Arc::new(Common::default());
        let of_thread = shared.clone();
        let thread = std::thread::Builder::new().name("machine".into()).spawn(move || {
            let shared = of_thread;
            let on_picture = start.on_picture;
            let log = Arc::new(|line: &str| eprintln!("{line}"));
            let newest = Box::new(Newest(shared.clone(), on_picture.clone()));
            let mut report = |stage: BootStage| {
                let mut current = lock(&shared.stage);
                if *current != stage {
                    *current = stage;
                    drop(current);
                    on_picture();
                }
            };
            let loaded = Machine::load_with_progress(
                &title,
                Options {
                    drawing: Drawing::Card(start.card, newest, log),
                    settings: start.settings,
                    saves: Some(start.saves),
                    sound: Some(start.sound),
                    times: start.times,
                    cpu: Some(crate::fastest_cpu()),
                    ..Options::default()
                },
                &shared.cancel_load,
                &mut report,
            );
            drop(title);
            let machine = match loaded {
                Ok(machine) => machine,
                Err(why) => {
                    shared.boot_done.store(true, Ordering::Release);
                    if !shared.cancel_load.load(Ordering::Acquire) {
                        *lock(&shared.ended) = Some(why);
                        on_picture();
                    }
                    return;
                }
            };
            attach_ready(&shared, &machine);
            on_picture();
            run_loop(&shared, machine);
        });
        let machine = Some(thread.map_err(|why| why.to_string())?);
        Ok(Self { shared, machine })
    }

    fn wish(&self, new: Wish) {
        let mut wish = lock(&self.shared.wish);
        if *wish != Wish::End && *wish != new {
            *wish = new;
            self.shared.stop.store(new != Wish::Run, Ordering::Relaxed);
            self.shared.changed.notify_all();
        }
    }

    /// Lets it run, or pauses it.
    pub fn run(&self, running: bool) {
        self.wish(if running { Wish::Run } else { Wish::Pause });
    }

    /// The controllers and the touch screen, once [`Machine::load_with_progress`] has finished.
    /// Panics if called before boot completes on an asynchronously started [`Live`]; prefer
    /// [`Live::set_pad`] while booting.
    #[must_use]
    pub fn pads(&self) -> &hid::Pads {
        &self.shared.ready.get().expect("machine has finished loading").pads
    }

    /// Updates a player's controller state, buffering the change while asynchronous boot is still
    /// running.
    pub fn set_pad(&self, player: usize, pad: Option<hid::Pad>) {
        if let Some(ready) = self.shared.ready.get() {
            ready.pads.set(player, pad);
            return;
        }
        let mut pending = lock(&self.shared.pending);
        if let Some(ready) = self.shared.ready.get() {
            drop(pending);
            ready.pads.set(player, pad);
        } else if let Some(slot) = pending.pads.get_mut(player) {
            *slot = Some(pad);
        }
    }

    /// Puts the console in its dock, or takes it out: the game then draws for a TV or for the console's own screen.
    pub fn set_docked(&self, docked: bool) {
        if let Some(ready) = self.shared.ready.get() {
            ready.applet.set_docked(docked);
            return;
        }
        let mut pending = lock(&self.shared.pending);
        if let Some(ready) = self.shared.ready.get() {
            drop(pending);
            ready.applet.set_docked(docked);
        } else {
            pending.docked = Some(docked);
        }
    }

    /// Changes how many pictures a second the game can show at most. 0 is no limit.
    pub fn set_fps_limit(&self, fps_limit: u32) {
        if let Some(ready) = self.shared.ready.get() {
            ready.display.set(DisplaySettings { fps_limit, ..ready.display.settings() });
            return;
        }
        let mut pending = lock(&self.shared.pending);
        if let Some(ready) = self.shared.ready.get() {
            drop(pending);
            ready.display.set(DisplaySettings { fps_limit, ..ready.display.settings() });
        } else {
            pending.fps_limit = Some(fps_limit);
        }
    }

    /// Changes how strictly GPU sync fences and non-fence payload queries wait for the host GPU.
    pub fn set_gpu_accuracy(&self, gpu_accuracy: nx2_types::GpuAccuracy) {
        nx2_render::common::settings::set_gpu_accuracy(gpu_accuracy);
    }

    /// Current pre-game startup stage (Vulkan init, shader cache build progress, game load, or
    /// waiting for first frame).
    #[must_use]
    pub fn boot_stage(&self) -> BootStage {
        lock(&self.shared.stage).clone()
    }

    /// Whether the renderer has finished initializing and can be queried for GPU buffer sharing or
    /// DMA-BUF capabilities.
    #[must_use]
    pub fn has_renderer(&self) -> bool {
        self.shared.pictures.get().is_some()
    }

    /// The UUIDs of the card and of its driver, when it can share pictures: [`Live::shared`] is for a window that draws
    /// with the same.
    #[must_use]
    pub fn uuids(&self) -> Option<[[u8; 16]; 2]> {
        self.shared.pictures.get()?.uuids()
    }

    /// The newest picture in a buffer of the card, by the protocol of [`nx2_render::Shared`], and its pixels when asked for.
    pub fn shared(&self, pixels: bool) -> Result<Shared, String> {
        match self.shared.pictures.get() {
            Some(pictures) => pictures.shared(pixels).map_err(|why| why.to_string()),
            None => Ok(Shared::default()),
        }
    }

    /// Whether the graphics card can export linear Linux DRM PRIME DMA-BUF frames for zero-copy
    /// streaming hosts.
    #[must_use]
    pub fn supports_dmabuf(&self) -> bool {
        self.shared.pictures.get().is_some_and(Pictures::supports_dmabuf)
    }

    /// The newest picture in a linear Linux DRM PRIME DMA-BUF, and its pixels when asked for.
    #[cfg(unix)]
    pub fn dmabuf(&self, wants_pixels: bool) -> Result<DmabufResult, String> {
        match self.shared.pictures.get() {
            Some(pictures) => pictures.dmabuf(wants_pixels).map_err(|why| why.to_string()),
            None => Ok(DmabufResult::default()),
        }
    }

    /// Marks DMA-BUF ring slot `id` as no longer read by the host so the renderer can reuse or
    /// retire it.
    #[cfg(unix)]
    pub fn mark_dmabuf_released(&self, id: u32) {
        if let Some(pictures) = self.shared.pictures.get() {
            pictures.mark_dmabuf_released(id);
        }
    }

    /// Stops background DMA-BUF staging when the host is no longer accepting DMA-BUF frames.
    #[cfg(unix)]
    pub fn disable_dmabuf(&self) {
        if let Some(pictures) = self.shared.pictures.get() {
            pictures.disable_dmabuf();
        }
    }

    /// The newest picture through memory, when there is one since the last call.
    #[must_use]
    pub fn picture(&self) -> Option<Frame> {
        if !self.shared.new.swap(false, Ordering::Acquire) {
            return None;
        }
        let frame = self.shared.pictures.get()?.read();
        // The renderer was busy.
        if frame.is_none() {
            self.shared.new.store(true, Ordering::Release);
        }
        frame
    }

    /// How many programs were made for the graphics card so far, and whether one is in work now.
    #[must_use]
    pub fn making(&self) -> (u64, Option<Duration>) {
        self.shared.pictures.get().map(Pictures::making).unwrap_or_default()
    }

    /// Why the game ended, once it has, or why nothing is drawn any more.
    #[must_use]
    pub fn ended(&self) -> Option<String> {
        lock(&self.shared.ended).clone().or_else(|| {
            let why = self.shared.pictures.get()?.failure()?;
            Some(format!("{why}: nothing can be drawn any more"))
        })
    }
}

impl Live {
    /// Turns the console off, and says whether that was done within a time. The graphics driver can be compiling a program,
    /// which nothing stops: then the console's threads end after that.
    pub fn turn_off(&mut self, within: Duration) -> bool {
        self.shared.cancel_load.store(true, Ordering::Release);
        self.wish(Wish::End);
        let start = Instant::now();
        while self.machine.as_ref().is_some_and(|machine| !machine.is_finished()) {
            if start.elapsed() > within {
                return false;
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        // A panic there was printed.
        let _ = self.machine.take().map(JoinHandle::join);
        true
    }
}

/// How long [`Live::drop`] waits for the `machine` thread (including Vulkan teardown and shader
/// cache flushing) to exit cleanly before detaching as a last-resort safeguard against a hung
/// graphics driver.
const DROP_TIMEOUT: Duration = Duration::from_secs(10);

impl Drop for Live {
    /// Turns the console off and waits for the `machine` thread to finish tearing down.
    fn drop(&mut self) {
        if !self.turn_off(DROP_TIMEOUT) {
            eprintln!(
                "nx2emu: machine thread did not stop within {} s during drop",
                DROP_TIMEOUT.as_secs()
            );
            self.machine = None;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dropping_live_waits_past_one_second_for_the_machine_thread_to_finish() {
        let shared = Arc::new(Common::default());
        let finished = Arc::new(AtomicBool::new(false));
        let of_thread = Arc::clone(&shared);
        let thread_finished = Arc::clone(&finished);
        let handle = std::thread::Builder::new()
            .name("machine-test".into())
            .spawn(move || {
                let mut wish = lock(&of_thread.wish);
                while *wish != Wish::End {
                    wish = of_thread.changed.wait(wish).unwrap_or_else(PoisonError::into_inner);
                }
                drop(wish);
                // Simulate Vulkan teardown and shader cache flush exceeding the old 1 s timeout.
                std::thread::sleep(Duration::from_millis(1200));
                thread_finished.store(true, Ordering::Release);
            })
            .expect("test thread spawns");

        let live = Live { shared, machine: Some(handle) };
        drop(live);
        assert!(
            finished.load(Ordering::Acquire),
            "Live::drop must wait for machine teardown instead of detaching after 1 second"
        );
    }

    #[test]
    fn a_late_run_call_does_not_undo_turn_off() {
        let shared = Arc::new(Common::default());
        let live = Live { shared: Arc::clone(&shared), machine: None };
        live.wish(Wish::End);
        live.run(true);
        live.run(false);
        assert!(*lock(&shared.wish) == Wish::End);
        assert!(shared.stop.load(Ordering::Relaxed));
    }
}
