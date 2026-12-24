//! What the console tells a game about its place on the screen: messages, focus, and whether it is in its dock.

use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use nx2_kernel::ipc::{EventId, KernelCalls, Signal};

/// A message that a game gets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub(crate) enum Message {
    Exit = 4,
    FocusChanged = 15,
    Resume = 16,
    OperationModeChanged = 30,
    PerformanceModeChanged = 31,
    StartupLogoDisappeared = 95,
}

/// What a game knows of its focus.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum Focus {
    In = 1,
    Background = 3,
}

/// What happens to a game that is not in front.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Handling {
    AlwaysSuspend,
    SuspendHomeSleep,
    NoSuspend,
}

/// Events of the console that a game can wait for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Happening {
    /// There is a message.
    Message,
    /// The size of the picture changed with the dock.
    Resolution,
    /// The same moment, for `IApplicationFunctions` 210.
    ModeRefresh,
    SleepLock,
    Hdcp,
    LibraryAppletLaunchable,
    SuspendedTicks,
    GpuError,
    FriendInvitation,
    Notification,
    HealthWarning,
}

struct Known {
    what: Happening,
    event: EventId,
    signal: Arc<dyn Signal>,
}

pub(crate) struct State {
    pub docked: bool,
    /// The most pictures a second, or 0 for no limit.
    pub fps_limit: u32,
    /// The configuration for each performance mode.
    pub performance: [u32; 2],
    pub focus: Focus,
    /// What the game asked to be told.
    pub tell_focus: bool,
    pub tell_operation: bool,
    pub tell_performance: bool,
    pub tell_resume: bool,
    pub fatal_sections: u32,
    /// The game holds back its end to finish something.
    pub exit_locked: bool,
    /// It ended itself.
    pub exited: bool,
    /// It says that it draws now.
    pub running: bool,
    pub vr: bool,
    pub auto_sleep_disabled: bool,
    pub idle_extension: u32,
    pub volumes: [f32; 2],
    in_front: bool,
    handling: Handling,
    exit_asked: bool,
    focus_changed: bool,
    waiting: Vec<Message>,
    known: Vec<Known>,
    /// The preselected user, once.
    pub launch_user: Option<Vec<u8>>,
}

/// The game as the console's applet manager sees it. A handle that is cheap to clone; the front end has one too.
#[derive(Clone)]
pub struct Applet(Arc<Mutex<State>>);

impl Applet {
    pub(crate) fn new(docked: bool, fps_limit: u32, launch_user: Vec<u8>) -> Self {
        Self(Arc::new(Mutex::new(State {
            docked,
            fps_limit,
            performance: [crate::apm::DEFAULT; 2],
            focus: Focus::In,
            tell_focus: true,
            tell_operation: true,
            tell_performance: true,
            tell_resume: false,
            fatal_sections: 0,
            exit_locked: false,
            exited: false,
            running: false,
            vr: false,
            auto_sleep_disabled: false,
            idle_extension: 0,
            // Lichii's, which is where they are from.
            volumes: [0.25, 1.0],
            in_front: true,
            handling: Handling::SuspendHomeSleep,
            exit_asked: false,
            focus_changed: true,
            waiting: Vec::new(),
            known: Vec::new(),
            launch_user: Some(launch_user),
        })))
    }

    pub(crate) fn state(&self) -> MutexGuard<'_, State> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Changes something from the outside, and wakes who waits for it. The lock is let go first, as a signal may need the
    /// kernel, and a service holds the kernel when it takes this lock.
    fn change(&self, change: impl FnOnce(&mut State) -> &'static [Happening]) {
        let mut state = self.state();
        let happened = change(&mut state);
        let message = state.next().is_some();
        let wake: Vec<_> = state
            .known
            .iter()
            .filter(|k| happened.contains(&k.what) || (message && k.what == Happening::Message))
            .map(|k| k.signal.clone())
            .collect();
        drop(state);
        for signal in wake {
            signal.signal();
        }
    }

    /// Puts the console in its dock, or takes it out.
    pub fn set_docked(&self, docked: bool) {
        self.change(|state| {
            if state.docked == docked {
                return &[];
            }
            state.docked = docked;
            if state.tell_operation {
                state.push(Message::OperationModeChanged);
            }
            if state.tell_performance {
                state.push(Message::PerformanceModeChanged);
            }
            &[Happening::Resolution, Happening::ModeRefresh]
        });
    }

    /// Changes how many pictures a second the game can show at most. 0 is no limit.
    pub fn set_fps_limit(&self, fps_limit: u32) {
        self.state().fps_limit = fps_limit;
    }

    /// The game can open another of the console's applets.
    pub(crate) fn launchable(&self) {
        self.change(|_| &[Happening::LibraryAppletLaunchable]);
    }

    /// Tells the game about its focus once more, as after an applet had the screen.
    pub(crate) fn tell_focus(&self) {
        self.change(|state| {
            state.focus_changed = true;
            &[]
        });
    }

    /// Brings the game to the front, or puts something else there.
    pub fn set_in_front(&self, in_front: bool) {
        self.change(|state| {
            if in_front && !state.in_front && state.tell_resume {
                state.push(Message::Resume);
            }
            state.in_front = in_front;
            state.update_focus();
            &[]
        });
    }

    /// Asks the game to end. It decides when.
    pub fn ask_to_exit(&self) {
        self.change(|state| {
            if !state.exit_asked {
                state.exit_asked = true;
                state.push(Message::Exit);
            }
            &[]
        });
    }

    /// Whether the game ended itself. The machine has to stop its process then.
    #[must_use]
    pub fn exited(&self) -> bool {
        self.state().exited
    }

    /// Whether the game holds back its end, such as while it saves.
    #[must_use]
    pub fn exit_locked(&self) -> bool {
        self.state().exit_locked
    }

    /// The event for something, and whether it was made now.
    pub(crate) fn event(&self, what: Happening, kernel: &mut dyn KernelCalls) -> (EventId, bool) {
        let mut state = self.state();
        if let Some(known) = state.known.iter().find(|k| k.what == what) {
            return (known.event, false);
        }
        let event = kernel.create_event();
        let signal = kernel.signaller(event);
        state.known.push(Known { what, event, signal });
        drop(state);
        if what == Happening::Message {
            self.settle(kernel);
        }
        (event, true)
    }

    /// Makes the message event say whether there is a message. A service calls it after each change.
    pub(crate) fn settle(&self, kernel: &mut dyn KernelCalls) {
        let state = self.state();
        let known = state.known.iter().find(|k| k.what == Happening::Message);
        let Some(event) = known.map(|k| k.event) else { return };
        drop(state);
        // Cleared before the messages are looked at, so that one from another thread is not lost in between.
        kernel.clear(event);
        if self.state().next().is_some() {
            kernel.signal(event);
        }
    }

    pub(crate) fn take_message(&self, kernel: &mut dyn KernelCalls) -> Option<Message> {
        let mut state = self.state();
        let message = state.next();
        match message {
            Some(Message::FocusChanged) => state.focus_changed = false,
            Some(message) => state.waiting.retain(|m| *m != message),
            None => {}
        }
        drop(state);
        self.settle(kernel);
        message
    }

    pub(crate) fn push(&self, message: Message, kernel: &mut dyn KernelCalls) {
        self.state().push(message);
        self.settle(kernel);
    }
}

impl State {
    fn push(&mut self, message: Message) {
        if !self.waiting.contains(&message) {
            self.waiting.push(message);
        }
    }

    /// The next message. They come in the console's order and not in that of what happened.
    fn next(&self) -> Option<Message> {
        const ORDER: [Message; 6] = [
            Message::Resume,
            Message::Exit,
            Message::FocusChanged,
            Message::OperationModeChanged,
            Message::PerformanceModeChanged,
            Message::StartupLogoDisappeared,
        ];
        ORDER.into_iter().find(|message| match message {
            Message::FocusChanged => self.tell_focus && self.focus_changed,
            message => self.waiting.contains(message),
        })
    }

    fn update_focus(&mut self) {
        // A game that is suspended in the background never learns that it lost its focus.
        let focus = if self.in_front || self.handling != Handling::NoSuspend {
            Focus::In
        } else {
            Focus::Background
        };
        if focus != self.focus {
            self.focus = focus;
            self.focus_changed = true;
        }
    }

    /// `SetFocusHandlingMode`: whether it is told, and whether it may be suspended.
    pub fn handle_focus(&mut self, tell: bool, suspend: bool) {
        self.tell_focus = tell;
        self.handling = match (self.handling, suspend) {
            (_, false) => Handling::NoSuspend,
            (Handling::NoSuspend, true) => Handling::SuspendHomeSleep,
            (handling, true) => handling,
        };
        self.update_focus();
    }

    /// `SetOutOfFocusSuspendingEnabled`.
    pub fn suspend_out_of_focus(&mut self, enabled: bool) {
        self.handling = match (self.handling, enabled) {
            (_, true) => Handling::AlwaysSuspend,
            (Handling::AlwaysSuspend, false) => Handling::SuspendHomeSleep,
            (handling, false) => handling,
        };
        self.update_focus();
    }

    /// The size of the picture.
    pub fn resolution(&self) -> (i32, i32) {
        if self.docked { (1920, 1080) } else { (1280, 720) }
    }
}
