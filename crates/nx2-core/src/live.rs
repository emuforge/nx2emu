//! A console that runs by itself, on its own threads, for a front end that looks at it now and then.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;

use nx2_gpu::{Frame, Renderer};
use nx2_vk::VulkanRenderer;

use crate::{Card, Drawing, Machine, Options, Stopped, Title, Watcher, hid};

/// How a console is started.
pub struct Start {
    /// The folder for saves.
    pub saves: PathBuf,
    /// Which card draws.
    pub card: Card,
    /// Called on a thread of the console when there is a new picture. It is short.
    pub on_picture: Arc<dyn Fn() + Send + Sync>,
}

/// The console. It is turned off when this goes.
pub struct Live {
    shared: Arc<Shared>,
    pads: hid::Pads,
    machine: Option<JoinHandle<()>>,
}

#[derive(Default)]
struct Shared {
    /// Set to have the machine come back from the game.
    stop: AtomicBool,
    wish: Mutex<Wish>,
    changed: Condvar,
    picture: Mutex<Option<Frame>>,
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

/// Keeps the newest picture.
struct Newest(Arc<Shared>, Arc<dyn Fn() + Send + Sync>);

impl Watcher for Newest {
    fn shown(&mut self, renderer: &mut VulkanRenderer) {
        if let Some(frame) = renderer.read_frame() {
            *lock(&self.0.picture) = Some(frame);
            (self.1)();
        }
    }
}

impl Live {
    /// Turns the console on with a game. It is paused until [`Live::run`].
    pub fn start(title: &Title, start: Start) -> Result<Self, String> {
        let shared = Arc::new(Shared::default());
        let log = Arc::new(|line: &str| eprintln!("{line}"));
        let newest = Box::new(Newest(shared.clone(), start.on_picture));
        let mut machine = Machine::load(
            title,
            Options {
                drawing: Drawing::Card(start.card, newest, log),
                saves: Some(start.saves),
                cpu: Some(crate::fastest_cpu()),
                ..Options::default()
            },
        )?;
        let pads = machine.pads().clone();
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
        Ok(Self { shared, pads, machine })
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

    /// The newest picture, when there is one since the last call.
    #[must_use]
    pub fn picture(&self) -> Option<Frame> {
        lock(&self.shared.picture).take()
    }

    /// Why the game ended, once it has.
    #[must_use]
    pub fn ended(&self) -> Option<String> {
        lock(&self.shared.ended).clone()
    }
}

impl Drop for Live {
    fn drop(&mut self) {
        self.wish(Wish::End);
        // A panic there was printed.
        let _ = self.machine.take().map(JoinHandle::join);
    }
}
