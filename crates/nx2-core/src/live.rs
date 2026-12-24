//! A console that runs by itself, on its own threads, for a front end that looks at it now and then.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use nx2_gpu::{Display, DisplaySettings, Frame};
use nx2_lichii::{Pictures, Shared, VulkanRenderer};

use crate::{
    Applet, Card, Drawing, Machine, Options, SoundOut, Stopped, Times, Title, Watcher, hid,
};

/// How a console is started.
pub struct Start {
    /// The folder for saves.
    pub saves: PathBuf,
    /// Which card draws.
    pub card: Card,
    /// Where the sound goes.
    pub sound: Arc<dyn SoundOut>,
    /// Gets the times of the clock's start and of each picture.
    pub times: Option<Times>,
    /// It starts out of its dock. [`Live::set_docked`] changes it.
    pub handheld: bool,
    /// How often the display refreshes, and the most pictures a second. [`Live::set_display`] changes it.
    pub display: DisplaySettings,
    /// Called on a thread of the console when there is a new picture. It is short.
    pub on_picture: Arc<dyn Fn() + Send + Sync>,
}

/// The console. It is turned off when this goes. Nothing here waits long for the console.
pub struct Live {
    shared: Arc<Common>,
    pads: hid::Pads,
    applet: Applet,
    display: Arc<Display>,
    machine: Option<JoinHandle<()>>,
}

#[derive(Default)]
struct Common {
    /// Set to have the machine come back from the game.
    stop: AtomicBool,
    wish: Mutex<Wish>,
    changed: Condvar,
    pictures: OnceLock<Pictures>,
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

impl Live {
    /// Turns the console on with a game. It is paused until [`Live::run`].
    pub fn start(title: &Title, start: Start) -> Result<Self, String> {
        let shared = Arc::new(Common::default());
        let log = Arc::new(|line: &str| eprintln!("{line}"));
        let newest = Box::new(Newest(shared.clone(), start.on_picture));
        let mut machine = Machine::load(
            title,
            Options {
                drawing: Drawing::Card(start.card, newest, log),
                saves: Some(start.saves),
                sound: Some(start.sound),
                times: start.times,
                handheld: start.handheld,
                display: start.display,
                cpu: Some(crate::fastest_cpu()),
                ..Options::default()
            },
        )?;
        let pads = machine.pads().clone();
        let applet = machine.applet().clone();
        let display = machine.display().clone();
        let of_thread = shared.clone();
        let thread = std::thread::Builder::new().name("machine".into()).spawn(move || {
            let shared = of_thread;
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
        });
        let machine = Some(thread.map_err(|why| why.to_string())?);
        Ok(Self { shared, pads, applet, display, machine })
    }

    fn wish(&self, new: Wish) {
        let mut wish = lock(&self.shared.wish);
        if *wish != new {
            *wish = new;
            self.shared.stop.store(new != Wish::Run, Ordering::Relaxed);
            self.shared.changed.notify_all();
        }
    }

    /// Lets it run, or pauses it.
    pub fn run(&self, running: bool) {
        self.wish(if running { Wish::Run } else { Wish::Pause });
    }

    /// The controllers and the touch screen.
    #[must_use]
    pub fn pads(&self) -> &hid::Pads {
        &self.pads
    }

    /// Puts the console in its dock, or takes it out: the game then draws for a TV or for the console's own screen.
    pub fn set_docked(&self, docked: bool) {
        self.applet.set_docked(docked);
    }

    /// Sets how often the display refreshes, and the most pictures a second. It counts from the next picture on.
    pub fn set_display(&self, display: DisplaySettings) {
        self.display.set(display);
    }

    /// The UUIDs of the card and of its driver, when it can share pictures: [`Live::shared`] is for a window that draws
    /// with the same.
    #[must_use]
    pub fn uuids(&self) -> Option<[[u8; 16]; 2]> {
        self.shared.pictures.get()?.uuids()
    }

    /// The newest picture in a buffer of the card, by the protocol of [`nx2_lichii::Shared`], and its pixels when asked for.
    pub fn shared(&self, pixels: bool) -> Result<Shared, String> {
        match self.shared.pictures.get() {
            Some(pictures) => pictures.shared(pixels).map_err(|why| why.to_string()),
            None => Ok(Shared::default()),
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

    /// How many programs were made for the graphics card so far, and for how long the one that is made now is in work. The
    /// game waits for each.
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

impl Drop for Live {
    /// Turns the console off, and waits a second for that at most.
    fn drop(&mut self) {
        if !self.turn_off(Duration::from_secs(1)) {
            self.machine = None;
        }
    }
}
