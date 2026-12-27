//! `hid`: controllers. A game reads their state in memory that it shares with the console.
//!
//! The layout of that memory is the reference, which has it from the first Switch.

use std::collections::{BTreeMap, VecDeque};
use std::sync::{Arc, Mutex, MutexGuard, Weak};
use std::time::Duration;

use nx2_kernel::ipc::{EventId, Give, KernelCalls, MemoryId, Reply, Signal};
use nx2_types::{COUNTER_HZ, Clock, ResultCode};

use crate::framework::{
    Answer, Call, Command, Interface, Out, Params, done, event, fixed, guess, named, real, results,
};
use crate::graphics::Pieces;
use crate::saves::lock;

const SIZE: u64 = 0x4_0000;
/// States that a list keeps.
const ENTRIES: u64 = 17;
/// How often there is a new state of buttons and touches, and one of motion, in ticks: 4 and 5 ms. the upstream reference has them from the
/// number of states in a second on a console.
const EACH: [u64; 2] = [COUNTER_HZ / 250, COUNTER_HZ / 200];
/// Players with a controller that is not a part of the console.
pub const PLAYERS: usize = 8;
/// Where each player's part starts, and its size.
const PADS: u64 = 0x9a00;
const PAD: u64 = 0x5000;
/// In a player's part: the first list of buttons and its size, and the same for motion.
const BUTTONS: u64 = 0x28;
const BUTTONS_SIZE: u64 = 0x350;
const MOTION: u64 = 0x1758;
const MOTION_SIZE: u64 = 0x708;
/// The list of touches, and how many fingers a state has room for.
const TOUCHES: u64 = 0x400;
const FINGERS: usize = 16;
/// How the controllers of the first Switch's kind are held.
const CONDITION: u64 = 0x3_e200;

/// Bits of [`Pad::buttons`].
pub mod buttons {
    #![allow(missing_docs, reason = "each is the name on the button")]
    pub const A: u32 = 1;
    pub const B: u32 = 1 << 1;
    pub const X: u32 = 1 << 2;
    pub const Y: u32 = 1 << 3;
    /// The left stick, pressed.
    pub const LEFT_STICK: u32 = 1 << 4;
    /// The right stick, pressed.
    pub const RIGHT_STICK: u32 = 1 << 5;
    pub const L: u32 = 1 << 6;
    pub const R: u32 = 1 << 7;
    pub const ZL: u32 = 1 << 8;
    pub const ZR: u32 = 1 << 9;
    pub const PLUS: u32 = 1 << 10;
    pub const MINUS: u32 = 1 << 11;
    pub const LEFT: u32 = 1 << 12;
    pub const UP: u32 = 1 << 13;
    pub const RIGHT: u32 = 1 << 14;
    pub const DOWN: u32 = 1 << 15;
}

/// What a player does with the controller.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Pad {
    /// Of [`buttons`].
    pub buttons: u32,
    /// Right and up are positive.
    pub left: [i16; 2],
    /// Right and up are positive.
    pub right: [i16; 2],
    /// How it moves.
    pub motion: Motion,
}

/// How a controller moves. The axes are those of the games: x to the right, y forward and z up, for one that lies flat.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Motion {
    /// In units of the earth's gravity, which is a part of it.
    pub acceleration: [f32; 3],
    /// Turns in a second around each axis.
    pub turning: [f32; 3],
    /// Turns around each axis since the start.
    pub turned: [f32; 3],
    /// Its three axes.
    pub axes: [[f32; 3]; 3],
}

impl Default for Motion {
    /// It lies on a table.
    fn default() -> Self {
        Self {
            acceleration: [0., 0., -1.],
            turning: [0.; 3],
            turned: [0.; 3],
            axes: [[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]],
        }
    }
}

impl Pad {
    /// The buttons, and a bit for each direction of a stick: left, up, right, down.
    fn bits(&self) -> u64 {
        /// A half of the way.
        const FAR: i16 = 0x4000;
        let directions = |[x, y]: [i16; 2]| {
            [x < -FAR, y > FAR, x > FAR, y < -FAR]
                .iter()
                .enumerate()
                .fold(0, |bits, (n, on)| bits | u64::from(*on) << n)
        };
        let buttons = u64::from(self.buttons & 0xffff);
        buttons | directions(self.left) << 16 | directions(self.right) << 20
    }
}

/// A finger on the console's screen.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Touch {
    /// Its number, which stays the same as long as it touches.
    pub finger: u32,
    /// From the left and from the top, on a screen of 1280 by 720.
    pub at: [u32; 2],
}

/// The controller as the game sees it. The numbers are its place in the lists and its bit in the styles.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Style {
    Full,
    TwoHalves,
}

impl Style {
    /// Of those that the game takes.
    fn of(styles: u32) -> Option<Self> {
        match styles {
            _ if styles & 1 != 0 => Some(Self::Full),
            _ if styles & 4 != 0 => Some(Self::TwoHalves),
            _ => None,
        }
    }

    /// Its number in the handles of motors and sensors.
    fn number(self) -> u8 {
        match self {
            Self::Full => 3,
            Self::TwoHalves => 5,
        }
    }
}

/// The players, the console itself (32) and one that is not known (16).
const PLACES: usize = PLAYERS + 2;

/// Where a player's part is in the memory, and what was set for it here.
fn place(player: u32) -> Result<usize, ResultCode> {
    match player {
        0..=7 => Ok(player as usize),
        32 => Ok(PLAYERS),
        16 => Ok(PLAYERS + 1),
        _ => Err(BAD_PLAYER),
    }
}

/// One game's memory.
struct View {
    memory: Pieces,
    /// What it shows of each player.
    shown: [Option<Style>; PLAYERS],
}

impl View {
    fn new(memory: Pieces, hold: u32) -> Self {
        let players = (0..10).flat_map(|n| {
            let buttons = (0..7).map(|n| BUTTONS + n * BUTTONS_SIZE);
            let motion = (0..6).map(|n| MOTION + n * MOTION_SIZE);
            buttons.chain(motion).chain([0x4228]).map(move |at| PADS + n * PAD + at)
        });
        // Controllers for developers, touches, two mice, the keyboard, three buttons of the console, and gestures.
        let others = [0, TOUCHES, 0x3400, 0x3800, 0x4c00, 0x4e00, 0x5000, 0x3_ba00, 0x3_dc00];
        for list in players.chain(others) {
            memory.write(list + 8, ENTRIES);
        }
        memory.write(CONDITION, 1 << 32);
        let view = Self { memory, shown: [None; PLAYERS] };
        view.hold(hold);
        view
    }

    fn hold(&self, hold: u32) {
        self.memory.write(CONDITION + 8, u64::from(hold) | 1 << 32);
    }

    /// Writes what does not change while a controller is there.
    fn connect(&mut self, player: usize, style: Option<Style>, single: bool) {
        /// The colors of a controller's body and buttons, which are ours.
        const COLORS: [u64; 2] = [0xff2d_2d2d, 0xffe6_e6e6];
        const NO_COLOR: u64 = 2;
        const FULL_BATTERY: u64 = 4;
        // It is upright, and has a plus and a minus.
        const PROPERTIES: u64 = 1 << 11 | 1 << 13 | 1 << 14;
        let at = PADS + player as u64 * PAD;
        let there = u64::from(style.is_some());
        let (bit, device, battery) = match style {
            None => (0, 0, [0; 3]),
            Some(Style::Full) => (1, 1, [FULL_BATTERY, 0, 0]),
            Some(Style::TwoHalves) => (4, 0b11_0000, [FULL_BATTERY; 3]),
        };
        let halves = if style == Some(Style::TwoHalves) { 0 } else { NO_COLOR };
        self.memory.write(at + 8, if style.is_some() { COLORS[0] << 32 } else { NO_COLOR });
        self.memory.write(at + 0x10, (COLORS[1] * there) | (halves << 32));
        self.memory.write(at + 0x18, COLORS[0] | COLORS[1] << 32);
        self.memory.write(at + 0x20, COLORS[0] | COLORS[1] << 32);
        self.memory.write(at + 0x4188, device);
        self.memory.write(at + 0x4190, PROPERTIES * there);
        self.memory.write(at + 0x4198, battery[0] << 32);
        self.memory.write(at + 0x41a0, battery[1] | battery[2] << 32);
        // Last, as a game looks at this first.
        self.memory.write(at, bit | u64::from(single) << 32);
        self.shown[player] = style;
    }

    /// Adds a state to a player's list of buttons.
    fn press(&self, player: usize, pad: &Pad, number: u64) {
        let Some(style) = self.shown[player] else { return };
        // Connected, by a cable. For two halves, each of them too.
        let (list, connected) = match style {
            Style::Full => (0, 0b11),
            Style::TwoHalves => (2, 0b11_1111),
        };
        let stick = |[x, y]: [i16; 2]| {
            u64::from(i32::from(x) as u32) | u64::from(i32::from(y) as u32) << 32
        };
        let state = [number, pad.bits(), stick(pad.left), stick(pad.right), connected];
        let at = PADS + player as u64 * PAD;
        self.push(at + BUTTONS + list * BUTTONS_SIZE, number, &state);
    }

    /// Adds a state to a player's lists of motion.
    fn turn(&self, player: usize, motion: &Motion, number: u64) {
        const PASSED: u64 = EACH[1] * 1_000_000_000 / COUNTER_HZ;
        let Some(style) = self.shown[player] else { return };
        let Motion { acceleration, turning, turned, axes } = motion;
        let mut floats = [0_u32; 20];
        let parts = [*acceleration, *turning, *turned, axes[0], axes[1], axes[2]];
        for (float, value) in floats.iter_mut().zip(parts.as_flattened()) {
            *float = value.to_bits();
        }
        // It is connected.
        floats[18] = 1;
        let mut state = [0; 12];
        (state[0], state[1]) = (PASSED, number);
        for (two, value) in floats.as_chunks::<2>().0.iter().zip(&mut state[2..]) {
            *value = u64::from(two[0]) | u64::from(two[1]) << 32;
        }
        let lists = match style {
            Style::Full => 0..1,
            Style::TwoHalves => 2..4,
        };
        let at = PADS + player as u64 * PAD;
        lists.for_each(|list| self.push(at + MOTION + list * MOTION_SIZE, number, &state));
    }

    /// Adds a state to the list of touches: each finger with what is new about it.
    fn touch(&self, fingers: &[(Touch, u32)], number: u64) {
        /// How wide a touch is. A guess.
        const WIDE: u64 = 15;
        let mut state = [0; 2 + FINGERS * 5];
        (state[0], state[1]) = (number, fingers.len() as u64);
        for ((touch, news), words) in fingers.iter().zip(state[2..].as_chunks_mut::<5>().0) {
            // The first is a time, which the upstream reference leaves at zero, and the last an angle.
            words[1] = u64::from(*news) | u64::from(touch.finger) << 32;
            words[2] = u64::from(touch.at[0]) | u64::from(touch.at[1]) << 32;
            words[3] = WIDE | WIDE << 32;
        }
        self.push(TOUCHES, number, &state);
    }

    /// Adds a state to a list.
    fn push(&self, list: u64, number: u64, state: &[u64]) {
        let next = (self.memory.read(list + 0x10) + 1) % ENTRIES;
        let entry = list + 0x20 + next * (state.len() as u64 + 1) * 8;
        // The game takes a state only when its number is the same before and after it.
        self.memory.write(entry, u64::MAX);
        for (n, value) in (1..).zip(state) {
            self.memory.write(entry + n * 8, *value);
        }
        self.memory.write(entry, number << 1);
        let count = self.memory.read(list + 0x18);
        self.memory.write(list + 0x10, next);
        self.memory.write(list + 0x18, (count + 1).min(ENTRIES - 1));
    }
}

/// What a game set for each player's sensor of motion.
#[derive(Clone, Copy)]
struct Sensor {
    on: bool,
    fused: bool,
    fusion: [f32; 2],
    drift: u32,
}

impl Sensor {
    /// From a console, by the upstream reference.
    const FUSION: [f32; 2] = [0.03, 0.4];
    const STANDARD_DRIFT: u32 = 1;
    const NEW: Self =
        Self { on: true, fused: true, fusion: Self::FUSION, drift: Self::STANDARD_DRIFT };
}

/// Which motor: the number of a style, a player, and left (0) or right (1).
type Motor = [u8; 3];
/// How strong and how fast the low part is, and the high part, as floats.
type Shaking = [u8; 16];

/// What a player does.
enum Input {
    Pad(usize, Option<Pad>),
    Touches(Vec<Touch>),
}

struct Known {
    player: u32,
    event: EventId,
    signal: Arc<dyn Signal>,
}

struct State {
    pads: [Option<Pad>; PLAYERS],
    touches: Vec<Touch>,
    /// The fingers of the last state.
    touched: Vec<Touch>,
    /// The number of the last state of buttons and touches, and of motion, and when the next ones are due.
    numbers: [u64; 2],
    due: [u64; 2],
    styles: u32,
    players: Vec<u32>,
    hold: u32,
    views: BTreeMap<u64, View>,
    known: Vec<Known>,
    /// The console's, once a game has asked for the controllers.
    clock: Option<Arc<dyn Clock>>,
    /// What is still to come, by time in ticks of the console's clock.
    coming: VecDeque<(u64, Input)>,
    /// Which player of the game each player of the front end is.
    seats: [usize; PLAYERS],
    /// The game disconnected it. It comes back when a button changes.
    asleep: [bool; PLAYERS],
    /// By the places of [`place`].
    single: [bool; PLACES],
    sensors: [Sensor; PLACES],
    protected: [bool; PLACES],
    handheld: u64,
    may_shake: bool,
    /// What the game last sent to each motor.
    shaking: BTreeMap<Motor, Shaking>,
}

impl State {
    /// Goes on to now: inputs and new states in the order of their times. Returns whom to tell. Each input makes a state, so
    /// that no press is too short.
    fn go_on(&mut self) -> Vec<Arc<dyn Signal>> {
        /// What a host that was late by more than this many states has missed is left out.
        const MOST: u64 = ENTRIES - 1;
        let mut tell = Vec::new();
        let Some(now) = self.clock.as_ref().map(|clock| clock.ticks()) else { return tell };
        for (due, each) in self.due.iter_mut().zip(EACH) {
            *due = (*due).max(now.saturating_sub(MOST * each));
        }
        loop {
            let [buttons, motion] = self.due;
            let next = buttons.min(motion).min(now + 1);
            if let Some((_, input)) = self.coming.pop_front_if(|(at, _)| *at <= next.min(now)) {
                tell.extend(self.take(input));
            } else if next > now {
                return tell;
            } else if buttons <= motion {
                self.due[0] += EACH[0];
                self.press();
            } else {
                self.due[1] += EACH[1];
                self.numbers[1] += 1;
                self.each_pad(|view, player, pad| {
                    let motion =
                        if self.sensors[player].on { pad.motion } else { Motion::default() };
                    view.turn(player, &motion, self.numbers[1]);
                });
            }
        }
    }

    /// Takes an input, makes a state of it, and returns whom to tell.
    fn take(&mut self, input: Input) -> Vec<Arc<dyn Signal>> {
        match input {
            Input::Pad(player, pad) => {
                if let Some(&player) = self.seats.get(player) {
                    let place = &mut self.pads[player];
                    let buttons = |pad: &Option<Pad>| pad.map(|pad| pad.buttons);
                    let wakes = self.asleep[player] && buttons(place) != buttons(&pad);
                    let other = wakes || place.is_some() != pad.is_some();
                    if !other && *place == pad {
                        return Vec::new();
                    }
                    self.asleep[player] &= !wakes;
                    *place = pad;
                    if other {
                        return self.show();
                    }
                }
            }
            Input::Touches(mut touches) => {
                touches.truncate(FINGERS);
                if self.touches == touches {
                    return Vec::new();
                }
                self.touches = touches;
            }
        }
        self.press();
        Vec::new()
    }

    fn each_pad(&self, f: impl Fn(&View, usize, &Pad)) {
        for view in self.views.values() {
            for (player, pad) in self.pads.iter().enumerate() {
                if let Some(pad) = pad {
                    f(view, player, pad);
                }
            }
        }
    }

    /// The controller of a player, unless the game disconnected it.
    fn style(&self, player: usize) -> Option<Style> {
        let known = self.players.contains(&(player as u32));
        let there = known && self.pads[player].is_some() && !self.asleep[player];
        Style::of(self.styles).filter(|_| there)
    }

    /// Whether a motor's controller is there, as the kind that the handle names.
    fn has(&self, [style, player, _]: Motor) -> bool {
        let there = (usize::from(player) < PLAYERS).then(|| self.style(player.into())).flatten();
        there.map(Style::number) == Some(style)
    }

    /// Takes what a motor should do.
    fn shake(&mut self, motor: Motor, how: Shaking) {
        if self.has(motor) {
            self.shaking.insert(motor, how);
        }
    }

    /// Adds a state of buttons and touches. A finger is new in its first state, and has one more when it is gone.
    fn press(&mut self) {
        const NEW: u32 = 1;
        const GONE: u32 = 2;
        self.numbers[0] += 1;
        let number = self.numbers[0];
        self.each_pad(|view, player, pad| view.press(player, pad, number));
        let has = |all: &[Touch], one: &Touch| all.iter().any(|t| t.finger == one.finger);
        let there = self.touches.iter().map(|t| (*t, if has(&self.touched, t) { 0 } else { NEW }));
        let gone = self.touched.iter().filter(|t| !has(&self.touches, t)).map(|t| (*t, GONE));
        let fingers: Vec<_> = there.chain(gone).take(FINGERS).collect();
        self.views.values().for_each(|view| view.touch(&fingers, number));
        self.touched.clone_from(&self.touches);
    }

    /// Makes the memory say who is there, and returns whom to tell.
    fn show(&mut self) -> Vec<Arc<dyn Signal>> {
        let mut changed = [false; PLAYERS];
        let styles: [_; PLAYERS] = std::array::from_fn(|player| self.style(player));
        for view in self.views.values_mut() {
            for (player, changed) in changed.iter_mut().enumerate() {
                let wanted = styles[player];
                if view.shown[player] != wanted {
                    view.connect(player, wanted, self.single[player]);
                    *changed = true;
                }
            }
        }
        self.press();
        let known = self.known.iter();
        let tell = known.filter(|k| changed.get(k.player as usize) == Some(&true));
        tell.map(|k| k.signal.clone()).collect()
    }
}

/// The controllers. A handle that is cheap to clone; the front end has one too.
#[derive(Clone)]
pub struct Pads {
    state: Arc<Mutex<State>>,
    /// Whether states come by themselves. In a test, the test asks for them.
    alone: bool,
}

impl Pads {
    /// The first player has a controller from the start.
    pub(crate) fn new(alone: bool) -> Self {
        let mut pads = [None; PLAYERS];
        pads[0] = Some(Pad::default());
        let state = State {
            pads,
            touches: Vec::new(),
            touched: Vec::new(),
            numbers: [0; 2],
            due: [0; 2],
            styles: 0,
            players: Vec::new(),
            hold: 1,
            views: BTreeMap::new(),
            known: Vec::new(),
            clock: None,
            coming: VecDeque::new(),
            seats: std::array::from_fn(|player| player),
            asleep: [false; PLAYERS],
            single: [false; PLACES],
            sensors: [Sensor::NEW; PLACES],
            protected: [false; PLACES],
            handheld: 0,
            may_shake: true,
            shaking: BTreeMap::new(),
        };
        Self { state: Arc::new(Mutex::new(state)), alone }
    }

    fn state(&self) -> MutexGuard<'_, State> {
        lock(&self.state)
    }

    /// Changes something, and then tells who waits for it, without the lock.
    fn change(&self, change: impl FnOnce(&mut State)) {
        let mut state = self.state();
        change(&mut state);
        let tell = state.show();
        drop(state);
        tell.iter().for_each(|signal| signal.signal());
    }

    /// Brings back what the game disconnected. Returns how many players have a controller, and the first of them.
    pub(crate) fn wake(&self) -> (usize, u32) {
        self.change(|state| state.asleep = [false; PLAYERS]);
        let state = self.state();
        let mut there = (0..PLAYERS).filter(|player| state.style(*player).is_some());
        let first = there.next();
        (usize::from(first.is_some()) + there.count(), first.unwrap_or(0) as u32)
    }

    /// The first game that asks for the memory starts the clock of the states.
    fn start(&self, clock: Arc<dyn Clock>) {
        let mut state = self.state();
        if state.clock.is_some() {
            return;
        }
        state.due = [clock.ticks(); 2];
        state.clock = Some(clock);
        if self.alone {
            let state = Arc::downgrade(&self.state);
            let thread = std::thread::Builder::new().name("inputs".into());
            // Without a thread there is no input, and the game still runs.
            if let Err(error) = thread.spawn(move || Self::run(&state)) {
                eprintln!("no controllers, as their thread did not start: {error}");
            }
        }
    }

    /// Goes on in time until the console is gone. While its clock stands still, so does this.
    fn run(state: &Weak<Mutex<State>>) {
        while let Some(state) = state.upgrade() {
            Self::go_on(&state);
            drop(state);
            std::thread::sleep(Duration::from_millis(2));
        }
    }

    fn go_on(state: &Mutex<State>) {
        let tell = lock(state).go_on();
        tell.iter().for_each(|signal| signal.signal());
    }

    fn at(&self, at: u64, input: Input) {
        let mut state = self.state();
        let place = state.coming.partition_point(|(time, _)| *time <= at);
        state.coming.insert(place, (at, input));
    }

    fn now(&self, input: Input) {
        let tell = self.state().take(input);
        tell.iter().for_each(|signal| signal.signal());
    }

    /// What a player does from a time on, in ticks of the console's clock ([`Clock::ticks`]), or `None` without a controller.
    ///
    /// For tests and recordings. Inputs are taken by time, and those with the same time in the order in which they came. The
    /// game can see them some milliseconds later.
    pub fn set_at(&self, at: u64, player: usize, pad: Option<Pad>) {
        self.at(at, Input::Pad(player, pad));
    }

    /// What a player does from now on, or `None` without a controller. Players count from 0, and there are [`PLAYERS`].
    pub fn set(&self, player: usize, pad: Option<Pad>) {
        self.now(Input::Pad(player, pad));
    }

    /// The fingers on the screen from a time on, as with [`Pads::set_at`].
    pub fn touch_at(&self, at: u64, touches: Vec<Touch>) {
        self.at(at, Input::Touches(touches));
    }

    /// The fingers on the screen from now on: at most 16.
    pub fn touch(&self, touches: Vec<Touch>) {
        self.now(Input::Touches(touches));
    }
}

/// `hid`.
pub struct Controllers(pub(crate) Pads);

impl Controllers {
    /// For parts whose state is always in the memory.
    fn nothing(&mut self, _: &mut Call<'_>) -> Answer {
        done()
    }
    fn create(&mut self, call: &mut Call<'_>) -> Answer {
        call.session(AppletResource {
            pads: self.0.clone(),
            number: crate::framework::token(),
            memory: None,
        })
    }
    fn set_styles(&mut self, call: &mut Call<'_>) -> Answer {
        let styles = call.params().u32()?;
        self.0.change(|state| state.styles = styles);
        done()
    }
    fn styles(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().u32(self.0.state().styles).reply()
    }
    /// The players that the game knows.
    fn set_players(&mut self, call: &mut Call<'_>) -> Answer {
        let data = call.read(0)?;
        let players = data.as_chunks::<4>().0.iter().map(|word| u32::from_le_bytes(*word));
        self.0.change(|state| state.players = players.collect());
        done()
    }
    /// Signalled when a player's controller comes, goes or is another one, and once at the start.
    fn style_event(&mut self, call: &mut Call<'_>) -> Answer {
        let player = call.params().u32()?;
        place(player)?;
        let mut state = self.0.state();
        if let Some(known) = state.known.iter().find(|known| known.player == player) {
            return event(known.event);
        }
        let made = call.kernel.create_event();
        call.kernel.signal(made);
        let signal = call.kernel.signaller(made);
        state.known.push(Known { player, event: made, signal });
        event(made)
    }
    /// Upright (0) or on its side (1), for a half of a controller that is used alone.
    fn set_hold(&mut self, call: &mut Call<'_>) -> Answer {
        let mut params = call.params();
        let (_, hold) = (params.i64()?, params.i64()?);
        let hold = u32::try_from(hold).ok().filter(|h| *h < 2).ok_or(results::UNKNOWN)?;
        let mut state = self.0.state();
        state.hold = hold;
        state.views.values().for_each(|view| view.hold(hold));
        done()
    }
    fn hold(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().u64(self.0.state().hold.into()).reply()
    }
    /// The controller is gone for the game until its player presses or lets go of a button.
    fn disconnect(&mut self, call: &mut Call<'_>) -> Answer {
        let place = place(call.params().u32()?)?;
        self.0.change(|state| {
            if let Some(asleep) = state.asleep.get_mut(place) {
                *asleep = true;
            }
        });
        done()
    }
    /// The four lights that say which player a controller is.
    fn lights(&mut self, call: &mut Call<'_>) -> Answer {
        const LIGHTS: [u64; PLAYERS] = [0b1, 0b11, 0b111, 0b1111, 0b1001, 0b101, 0b1101, 0b110];
        let player = call.params().u32()? as usize;
        Out::new().u64(LIGHTS.get(player).copied().unwrap_or(0)).reply()
    }
    /// Whether the two halves of a player's controller are two controllers. A gamepad is one, and stays one.
    fn set_single(&mut self, call: &Call<'_>, single: bool) -> Result<(), ResultCode> {
        let place = place(call.params().u32()?)?;
        self.0.change(|state| {
            state.single[place] = single;
            for view in state.views.values() {
                let at = PADS + place as u64 * PAD;
                let style = view.memory.read(at) & 0xffff_ffff;
                view.memory.write(at, style | u64::from(single) << 32);
            }
        });
        let state = self.0.state();
        if single && place < PLAYERS && state.style(place) == Some(Style::TwoHalves) {
            call.journal.once("hid: a pair of halves is not made into two controllers".into());
        }
        Ok(())
    }
    fn single(&mut self, call: &mut Call<'_>) -> Answer {
        self.set_single(call, true)?;
        done()
    }
    /// Whether the other half is another player now, and which.
    fn single_with_place(&mut self, call: &mut Call<'_>) -> Answer {
        self.set_single(call, true)?;
        Out::new().bool(false).u32(0).reply()
    }
    fn dual(&mut self, call: &mut Call<'_>) -> Answer {
        self.set_single(call, false)?;
        done()
    }
    /// Only two halves can become one, and there are none here.
    fn merge(&mut self, call: &mut Call<'_>) -> Answer {
        let mut params = call.params();
        place(params.u32()?)?;
        place(params.u32()?)?;
        Err(NOT_HALVES.into())
    }
    fn set_handheld(&mut self, call: &mut Call<'_>) -> Answer {
        let mut params = call.params();
        let (_, mode) = (params.i64()?, params.i64()?);
        let mode = u64::try_from(mode).ok().filter(|mode| *mode < 3).ok_or(results::UNKNOWN)?;
        self.0.state().handheld = mode;
        done()
    }
    fn handheld(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().u64(self.0.state().handheld).reply()
    }
    /// Two players change their controllers.
    fn swap(&mut self, call: &mut Call<'_>) -> Answer {
        let mut params = call.params();
        let (one, other) = (place(params.u32()?)?, place(params.u32()?)?);
        if one >= PLAYERS || other >= PLAYERS {
            return done();
        }
        let mut state = self.0.state();
        state.pads.swap(one, other);
        state.asleep.swap(one, other);
        for seat in &mut state.seats {
            *seat = match *seat {
                seat if seat == one => other,
                seat if seat == other => one,
                seat => seat,
            };
        }
        let mut tell = state.show();
        let known = state.known.iter();
        let both = known.filter(|k| [one, other].contains(&(k.player as usize)));
        tell.extend(both.map(|k| k.signal.clone()));
        drop(state);
        tell.iter().for_each(|signal| signal.signal());
        done()
    }
    fn protect(&mut self, call: &mut Call<'_>) -> Answer {
        let mut params = call.params();
        let on = params.bool()?;
        let place = place(params.u32()?)?;
        self.0.state().protected[place] = on;
        done()
    }
    fn is_protected(&mut self, call: &mut Call<'_>) -> Answer {
        let place = place(call.params().u32()?)?;
        Out::new().bool(self.0.state().protected[place]).reply()
    }
    /// Since version 2 of the console's software the mode is always this one.
    fn communication(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().u64(3).reply()
    }
    fn no(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().bool(false).reply()
    }
    /// Nothing is made of touches, so the list stays empty.
    fn gestures(&mut self, call: &mut Call<'_>) -> Answer {
        call.journal.once("hid: gestures are not recognised".into());
        done()
    }

    /// The sensor that a handle names: a style, a player, and which of two.
    fn sensor<T>(
        &self,
        params: &mut Params<'_>,
        change: impl FnOnce(&mut Sensor, &mut Params<'_>) -> Result<T, ResultCode>,
    ) -> Result<T, ResultCode> {
        let [_, player, index, _] = params.bytes::<4>(4)?;
        let place = place(player.into())?;
        if index > 2 {
            return Err(BAD_SENSOR);
        }
        change(&mut self.0.state().sensors[place], params)
    }
    fn start_motion(&mut self, call: &mut Call<'_>) -> Answer {
        self.sensor(&mut call.params(), |sensor, _| {
            sensor.on = true;
            Ok(())
        })?;
        done()
    }
    /// From then on the states are those of one that lies on a table.
    fn stop_motion(&mut self, call: &mut Call<'_>) -> Answer {
        self.sensor(&mut call.params(), |sensor, _| {
            sensor.on = false;
            Ok(())
        })?;
        done()
    }
    fn is_fused(&mut self, call: &mut Call<'_>) -> Answer {
        Out::new().bool(self.sensor(&mut call.params(), |sensor, _| Ok(sensor.fused))?).reply()
    }
    /// The front end gives motion that is fused already. What a game sets is kept for it, here and below.
    fn fuse(&mut self, call: &mut Call<'_>) -> Answer {
        let mut params = call.params();
        let on = params.bool()?;
        self.sensor(&mut params, |sensor, _| {
            sensor.fused = on;
            Ok(())
        })?;
        done()
    }
    fn set_fusion(&mut self, call: &mut Call<'_>) -> Answer {
        self.sensor(&mut call.params(), |sensor, params| {
            let fusion = [params.f32()?, params.f32()?];
            if !(0. ..=1.).contains(&fusion[0]) {
                return Err(BAD_FUSION);
            }
            sensor.fusion = fusion;
            Ok(())
        })?;
        done()
    }
    fn fusion(&mut self, call: &mut Call<'_>) -> Answer {
        let [one, two] = self.sensor(&mut call.params(), |sensor, _| Ok(sensor.fusion))?;
        Out::new().f32(one).f32(two).reply()
    }
    fn reset_fusion(&mut self, call: &mut Call<'_>) -> Answer {
        self.sensor(&mut call.params(), |sensor, _| {
            (sensor.fused, sensor.fusion) = (true, Sensor::FUSION);
            Ok(())
        })?;
        done()
    }
    fn set_drift(&mut self, call: &mut Call<'_>) -> Answer {
        self.sensor(&mut call.params(), |sensor, params| {
            sensor.drift = params.u32()?;
            Ok(())
        })?;
        done()
    }
    fn drift(&mut self, call: &mut Call<'_>) -> Answer {
        Out::new().u32(self.sensor(&mut call.params(), |sensor, _| Ok(sensor.drift))?).reply()
    }
    fn reset_drift(&mut self, call: &mut Call<'_>) -> Answer {
        self.sensor(&mut call.params(), |it, _| {
            it.drift = Sensor::STANDARD_DRIFT;
            Ok(())
        })?;
        done()
    }
    /// It does not turn.
    fn at_rest(&mut self, call: &mut Call<'_>) -> Answer {
        let [_, player, _, _] = call.params().bytes::<4>(4)?;
        let on = self.sensor(&mut call.params(), |sensor, _| Ok(sensor.on))?;
        let pad = self.0.state().pads.get(usize::from(player)).copied().flatten();
        let turns = pad.is_some_and(|pad| pad.motion.turning != [0.; 3]);
        Out::new().bool(!(on && turns)).reply()
    }
    fn no_sensor_update(&mut self, call: &mut Call<'_>) -> Answer {
        self.sensor(&mut call.params(), |_, _| Ok(()))?;
        Out::new().bool(false).reply()
    }

    fn motor_info(&mut self, call: &mut Call<'_>) -> Answer {
        let [style, _, index] = motor(call.params().bytes::<4>(4)?)?;
        // What kind of motor, and on which side.
        let kind = match style {
            3..=7 => 1,
            8 => 2,
            13 => 3,
            _ => 0,
        };
        let side = if kind == 1 && index < 2 { u32::from(index) + 1 } else { 0 };
        Out::new().u32(kind).u32(side).reply()
    }
    /// What a motor should do is kept for the game. No host's controller shakes yet.
    fn shake(&mut self, call: &mut Call<'_>) -> Answer {
        let mut params = call.params();
        let motor = motor(params.bytes::<4>(4)?)?;
        self.0.state().shake(motor, params.bytes::<16>(4)?);
        done()
    }
    fn shakes(&mut self, call: &mut Call<'_>) -> Answer {
        let motor = motor(call.params().bytes::<4>(4)?)?;
        let how = self.0.state().shaking.get(&motor).copied().unwrap_or_else(|| {
            let still = [0_f32, 160., 0., 320.].map(f32::to_le_bytes);
            std::array::from_fn(|n| still[n / 4][n % 4])
        });
        Out::new().bytes(4, &how).reply()
    }
    fn shake_all(&mut self, call: &mut Call<'_>) -> Answer {
        let (handles, how) = (call.read(0)?, call.read(1)?);
        let (handles, how) = (handles.as_chunks::<4>().0, how.as_chunks::<16>().0);
        if handles.len() != how.len() {
            return Err(NOT_AS_MANY.into());
        }
        for (handle, how) in handles.iter().zip(how) {
            self.0.state().shake(motor(*handle)?, *how);
        }
        done()
    }
    /// The same with a mode, which nothing uses. As in the upstream reference, a handle that is not known is no error.
    fn shake_all_in_mode(&mut self, call: &mut Call<'_>) -> Answer {
        let (Ok(handles), Ok(how)) = (call.read(0), call.read(1)) else { return done() };
        for (handle, how) in handles.as_chunks::<4>().0.iter().zip(how.as_chunks::<16>().0) {
            if let Ok(motor) = motor(*handle) {
                self.0.state().shake(motor, *how);
            }
        }
        done()
    }
    fn permit(&mut self, call: &mut Call<'_>) -> Answer {
        self.0.state().may_shake = call.params().bool()?;
        done()
    }
    fn is_permitted(&mut self, _: &mut Call<'_>) -> Answer {
        Out::new().bool(self.0.state().may_shake).reply()
    }
    /// For the motors of other controllers, which are never there.
    fn shake_other(&mut self, call: &mut Call<'_>) -> Answer {
        motor(call.params().bytes::<4>(4)?)?;
        done()
    }
    fn shake_simply(&mut self, call: &mut Call<'_>) -> Answer {
        let mut params = call.params();
        params.bool()?;
        motor(params.bytes::<4>(4)?)?;
        done()
    }
    fn shakes_other(&mut self, call: &mut Call<'_>) -> Answer {
        motor(call.params().bytes::<4>(4)?)?;
        Out::new().u64(0).reply()
    }
    fn is_mounted(&mut self, call: &mut Call<'_>) -> Answer {
        let motor = motor(call.params().bytes::<4>(4)?)?;
        Out::new().bool(self.0.state().has(motor)).reply()
    }
    /// Switch 2 `SendVibrationValueInMode` (213): accepts either `[mode, handle, value]` or
    /// `[handle, mode, value]` and silently drops unrecognized handles (upstream `hid_server.cpp`).
    fn shake_in_mode(&mut self, call: &mut Call<'_>) -> Answer {
        let raw = call.params().bytes::<24>(4)?;
        let value: Shaking = raw[8..24].try_into().expect("16 bytes");
        let floats_ok =
            value.as_chunks::<4>().0.iter().all(|chunk| f32::from_le_bytes(*chunk).is_finite());
        if floats_ok {
            for offset in [4usize, 0usize] {
                let handle: [u8; 4] = raw[offset..offset + 4].try_into().expect("4 bytes");
                if let Ok(motor) = motor(handle) {
                    self.0.state().shake(motor, value);
                    break;
                }
            }
        }
        done()
    }
    /// Switch 2 `IsOunceVibrationDeviceMounted` (220): unrecognized handles report `false` instead
    /// of returning an error (upstream `hid_server.cpp`).
    fn is_ounce_mounted(&mut self, call: &mut Call<'_>) -> Answer {
        let handle = call.params().bytes::<4>(4)?;
        let mounted = motor(handle).is_ok_and(|motor| self.0.state().has(motor));
        Out::new().bool(mounted).reply()
    }
    fn vibration_list(&mut self, call: &mut Call<'_>) -> Answer {
        call.session(VibrationList)
    }
}

const BAD_PLAYER: ResultCode = ResultCode::new(202, 709);
const BAD_SENSOR: ResultCode = ResultCode::new(202, 107);
const BAD_FUSION: ResultCode = ResultCode::new(202, 423);
const NOT_HALVES: ResultCode = ResultCode::new(202, 601);
const NOT_AS_MANY: ResultCode = ResultCode::new(202, 131);

/// The motor that a handle names.
fn motor([style, player, index, _]: [u8; 4]) -> Result<Motor, ResultCode> {
    if !matches!(style, 3..=8 | 13 | 32 | 33) {
        return Err(ResultCode::new(202, 122));
    }
    place(player.into()).map_err(|_| ResultCode::new(202, 123))?;
    if index > 2 {
        return Err(ResultCode::new(202, 124));
    }
    Ok([style, player, index])
}

impl Interface for Controllers {
    const NAME: &'static str = "hid";
    const CMIF: &'static [Command<Self>] = &[
        real(0, "CreateAppletResource", 8, 0, Self::create),
        fixed(1, "ActivateDebugPad", 8, 0, Self::nothing),
        real(11, "ActivateTouchScreen", 8, 0, Self::nothing),
        fixed(21, "ActivateMouse", 8, 0, Self::nothing),
        named(26, "ActivateDebugMouse"),
        fixed(31, "ActivateKeyboard", 8, 0, Self::nothing),
        named(32, "SendKeyboardLockKeyEvent"),
        named(40, "AcquireXpadIdEventHandle"),
        named(41, "ReleaseXpadIdEventHandle"),
        named(51, "ActivateXpad"),
        named(55, "GetXpadIds"),
        named(56, "ActivateJoyXpad"),
        named(58, "GetJoyXpadLifoHandle"),
        named(59, "GetJoyXpadIds"),
        fixed(60, "ActivateSixAxisSensor", 4, 0, Self::nothing),
        fixed(61, "DeactivateSixAxisSensor", 4, 0, Self::nothing),
        named(62, "GetSixAxisSensorLifoHandle"),
        named(63, "ActivateJoySixAxisSensor"),
        named(64, "DeactivateJoySixAxisSensor"),
        named(65, "GetJoySixAxisSensorLifoHandle"),
        real(66, "StartSixAxisSensor", 16, 0, Self::start_motion),
        real(67, "StopSixAxisSensor", 16, 0, Self::stop_motion),
        real(68, "IsSixAxisSensorFusionEnabled", 16, 1, Self::is_fused),
        real(69, "EnableSixAxisSensorFusion", 16, 0, Self::fuse),
        real(70, "SetSixAxisSensorFusionParameters", 24, 0, Self::set_fusion),
        real(71, "GetSixAxisSensorFusionParameters", 16, 8, Self::fusion),
        real(72, "ResetSixAxisSensorFusionParameters", 16, 0, Self::reset_fusion),
        named(73, "SetAccelerometerParameters"),
        named(74, "GetAccelerometerParameters"),
        named(75, "ResetAccelerometerParameters"),
        named(76, "SetAccelerometerPlayMode"),
        named(77, "GetAccelerometerPlayMode"),
        named(78, "ResetAccelerometerPlayMode"),
        real(79, "SetGyroscopeZeroDriftMode", 16, 0, Self::set_drift),
        real(80, "GetGyroscopeZeroDriftMode", 16, 4, Self::drift),
        real(81, "ResetGyroscopeZeroDriftMode", 16, 0, Self::reset_drift),
        real(82, "IsSixAxisSensorAtRest", 16, 1, Self::at_rest),
        fixed(83, "IsFirmwareUpdateAvailableForSixAxisSensor", 16, 1, Self::no_sensor_update),
        named(84, "EnableSixAxisSensorUnalteredPassthrough"),
        named(85, "IsSixAxisSensorUnalteredPassthroughEnabled"),
        named(86, "StoreSixAxisSensorCalibrationParameter"),
        named(87, "LoadSixAxisSensorCalibrationParameter"),
        named(88, "GetSixAxisSensorIcInformation"),
        named(89, "ResetIsSixAxisSensorDeviceNewlyAssigned"),
        fixed(91, "ActivateGesture", 16, 0, Self::gestures),
        named(92, "SetGestureOutputRanges"),
        real(100, "SetSupportedNpadStyleSet", 16, 0, Self::set_styles),
        real(101, "GetSupportedNpadStyleSet", 8, 4, Self::styles),
        real(102, "SetSupportedNpadIdType", 8, 0, Self::set_players),
        real(103, "ActivateNpad", 8, 0, Self::nothing),
        fixed(104, "DeactivateNpad", 8, 0, Self::nothing),
        real(106, "AcquireNpadStyleSetUpdateEventHandle", 24, 0, Self::style_event),
        real(107, "DisconnectNpad", 16, 0, Self::disconnect),
        real(108, "GetPlayerLedPattern", 4, 8, Self::lights),
        real(109, "ActivateNpadWithRevision", 16, 0, Self::nothing),
        real(120, "SetNpadJoyHoldType", 16, 0, Self::set_hold),
        real(121, "GetNpadJoyHoldType", 8, 8, Self::hold),
        real(122, "SetNpadJoyAssignmentModeSingleByDefault", 16, 0, Self::single),
        real(123, "SetNpadJoyAssignmentModeSingle", 24, 0, Self::single),
        real(124, "SetNpadJoyAssignmentModeDual", 16, 0, Self::dual),
        real(125, "MergeSingleJoyAsDualJoy", 16, 0, Self::merge),
        fixed(126, "StartLrAssignmentMode", 8, 0, Self::nothing),
        fixed(127, "StopLrAssignmentMode", 8, 0, Self::nothing),
        real(128, "SetNpadHandheldActivationMode", 16, 0, Self::set_handheld),
        real(129, "GetNpadHandheldActivationMode", 8, 8, Self::handheld),
        real(130, "SwapNpadAssignment", 16, 0, Self::swap),
        real(131, "IsUnintendedHomeButtonInputProtectionEnabled", 16, 1, Self::is_protected),
        real(132, "EnableUnintendedHomeButtonInputProtection", 16, 0, Self::protect),
        real(133, "SetNpadJoyAssignmentModeSingleWithDestination", 24, 8, Self::single_with_place),
        fixed(134, "SetNpadAnalogStickUseCenterClamp", 16, 0, Self::nothing),
        fixed(135, "SetNpadCaptureButtonAssignment", 24, 0, Self::nothing),
        fixed(136, "ClearNpadCaptureButtonAssignment", 8, 0, Self::nothing),
        named(137, "Unknown137"),
        named(138, "Unknown138"),
        named(139, "Unknown139"),
        named(140, "Unknown140"),
        named(150, "Unknown150"),
        named(151, "Unknown151"),
        named(160, "Unknown160"),
        real(200, "GetVibrationDeviceInfo", 4, 8, Self::motor_info),
        fixed(201, "SendVibrationValue", 32, 0, Self::shake),
        real(202, "GetActualVibrationValue", 16, 16, Self::shakes),
        real(203, "CreateActiveVibrationDeviceList", 0, 0, Self::vibration_list),
        real(204, "PermitVibration", 1, 0, Self::permit),
        real(205, "IsVibrationPermitted", 0, 1, Self::is_permitted),
        fixed(206, "SendVibrationValues", 8, 0, Self::shake_all),
        fixed(207, "SendVibrationGcErmCommand", 24, 0, Self::shake_other),
        fixed(208, "GetActualVibrationGcErmCommand", 16, 8, Self::shakes_other),
        fixed(209, "BeginPermitVibrationSession", 8, 0, Self::nothing),
        fixed(210, "EndPermitVibrationSession", 0, 0, Self::nothing),
        real(211, "IsVibrationDeviceMounted", 16, 1, Self::is_mounted),
        fixed(212, "SendVibrationValueInBool", 16, 0, Self::shake_simply),
        fixed(213, "SendVibrationValueInMode", 32, 0, Self::shake_in_mode),
        fixed(214, "SendVibrationValuesInMode", 16, 0, Self::shake_all_in_mode),
        real(220, "IsOunceVibrationDeviceMounted", 16, 1, Self::is_ounce_mounted),
        named(300, "ActivateConsoleSixAxisSensor"),
        named(301, "StartConsoleSixAxisSensor"),
        named(302, "StopConsoleSixAxisSensor"),
        named(303, "ActivateSevenSixAxisSensor"),
        named(304, "StartSevenSixAxisSensor"),
        named(305, "StopSevenSixAxisSensor"),
        named(306, "InitializeSevenSixAxisSensor"),
        named(307, "FinalizeSevenSixAxisSensor"),
        named(308, "SetSevenSixAxisSensorFusionStrength"),
        named(309, "GetSevenSixAxisSensorFusionStrength"),
        named(310, "ResetSevenSixAxisSensorTimestamp"),
        named(311, "Unknown311"),
        named(312, "Unknown312"),
        guess(320, "EnableNpadImu", 0, 0, Self::nothing),
        guess(321, "DisableNpadImu", 0, 0, Self::nothing),
        named(322, "Unknown322"),
        named(323, "Unknown323"),
        named(324, "Unknown324"),
        named(400, "IsUsbFullKeyControllerEnabled"),
        named(401, "EnableUsbFullKeyController"),
        named(402, "IsUsbFullKeyControllerConnected"),
        named(403, "HasBattery"),
        named(404, "HasLeftRightBattery"),
        named(405, "GetNpadInterfaceType"),
        named(406, "GetNpadLeftRightInterfaceType"),
        named(407, "GetNpadOfHighestBatteryLevel"),
        named(408, "GetNpadOfHighestBatteryLevelForJoyRight"),
        named(500, "GetPalmaConnectionHandle"),
        named(501, "InitializePalma"),
        named(502, "AcquirePalmaOperationCompleteEvent"),
        named(503, "GetPalmaOperationInfo"),
        named(504, "PlayPalmaActivity"),
        named(505, "SetPalmaFrModeType"),
        named(506, "ReadPalmaStep"),
        named(507, "EnablePalmaStep"),
        named(508, "ResetPalmaStep"),
        named(509, "ReadPalmaApplicationSection"),
        named(510, "WritePalmaApplicationSection"),
        named(511, "ReadPalmaUniqueCode"),
        named(512, "SetPalmaUniqueCodeInvalid"),
        named(513, "WritePalmaActivityEntry"),
        named(514, "WritePalmaRgbLedPatternEntry"),
        named(515, "WritePalmaWaveEntry"),
        named(516, "SetPalmaDataBaseIdentificationVersion"),
        named(517, "GetPalmaDataBaseIdentificationVersion"),
        named(518, "SuspendPalmaFeature"),
        named(519, "GetPalmaOperationResult"),
        named(520, "ReadPalmaPlayLog"),
        named(521, "ResetPalmaPlayLog"),
        named(522, "SetIsPalmaAllConnectable"),
        named(523, "SetIsPalmaPairedConnectable"),
        named(524, "PairPalma"),
        named(525, "SetPalmaBoostMode"),
        named(526, "CancelWritePalmaWaveEntry"),
        named(527, "EnablePalmaBoostMode"),
        named(528, "GetPalmaBluetoothAddress"),
        named(529, "SetDisallowedPalmaConnection"),
        named(550, "Unknown550"),
        fixed(1000, "SetNpadCommunicationMode", 16, 0, Self::nothing),
        fixed(1001, "GetNpadCommunicationMode", 8, 8, Self::communication),
        named(1002, "SetTouchScreenConfiguration"),
        fixed(1003, "IsFirmwareUpdateNeededForNotification", 16, 1, Self::no),
        fixed(1004, "SetTouchScreenResolution", 16, 0, Self::nothing),
        named(1005, "Unknown1005"),
        named(1270, "DeleteButtonConfigStorageRight"),
        named(1271, "IsUsingCustomButtonConfig"),
        named(1272, "IsAnyCustomButtonConfigEnabled"),
        named(1273, "SetAllCustomButtonConfigEnabled"),
        named(1274, "SetDefaultButtonConfig"),
        named(1275, "SetAllDefaultButtonConfig"),
        named(1276, "SetHidButtonConfigEmbedded"),
        named(1277, "SetHidButtonConfigFull"),
        named(1278, "SetHidButtonConfigLeft"),
        named(1279, "SetHidButtonConfigRight"),
        named(1280, "GetHidButtonConfigEmbedded"),
        named(1281, "GetHidButtonConfigFull"),
        named(1282, "GetHidButtonConfigLeft"),
        named(1283, "GetHidButtonConfigRight"),
        named(1284, "GetButtonConfigStorageEmbedded"),
        named(1285, "GetButtonConfigStorageFull"),
        named(1286, "GetButtonConfigStorageLeft"),
        named(1287, "GetButtonConfigStorageRight"),
        fixed(3110, "InitializeJcms", 0, 0, Self::nothing),
        fixed(3111, "FinalizeJcms", 0, 0, Self::nothing),
        fixed(3112, "StartJcms", 0, 0, Self::nothing),
        fixed(3113, "StopJcms", 0, 0, Self::nothing),
        fixed(3130, "InitializeNmouse", 0, 0, Self::nothing),
        fixed(3131, "FinalizeNmouse", 0, 0, Self::nothing),
        fixed(3132, "SetNmousePointerRanges", 0, 0, Self::nothing),
        fixed(3139, "InitializeNmouse2", 0, 0, Self::nothing),
        fixed(3140, "SetNmousePointerPosition", 0, 0, Self::nothing),
        fixed(3150, "SetMouseLibraryVersion", 0, 0, Self::nothing),
    ];
}

/// `IAppletResource`: the memory.
pub struct AppletResource {
    pads: Pads,
    number: u64,
    memory: Option<MemoryId>,
}

impl AppletResource {
    fn memory(&mut self, call: &mut Call<'_>) -> Answer {
        let memory = match self.memory {
            Some(memory) => memory,
            None => {
                let memory = call.kernel.create_shared_memory(SIZE, false)?;
                self.memory = Some(memory);
                let pieces = call.kernel.memory_pieces(memory);
                let pieces = Pieces(call.memory().memory().clone(), pieces);
                self.pads.start(call.kernel.clock().clone());
                self.pads.change(|state| {
                    state.views.insert(self.number, View::new(pieces, state.hold));
                });
                memory
            }
        };
        Ok(Reply { copies: vec![Give::Memory(memory)], ..Reply::ok() })
    }
}

impl Interface for AppletResource {
    const NAME: &'static str = "IAppletResource";
    const CMIF: &'static [Command<Self>] = &[real(0, "GetSharedMemoryHandle", 0, 0, Self::memory)];
    fn close(&mut self, kernel: &mut dyn KernelCalls) {
        self.pads.state().views.remove(&self.number);
        if let Some(memory) = self.memory.take() {
            kernel.release_memory(memory);
        }
    }
}

/// `IActiveVibrationDeviceList`.
pub struct VibrationList;

impl VibrationList {
    /// A handle has a style, a player, and which motor of the two.
    fn activate(&mut self, call: &mut Call<'_>) -> Answer {
        let [_, player, motor, _] = call.params().bytes::<4>(4)?;
        match (player, motor) {
            (0..=7 | 16 | 32, 0 | 1) => done(),
            (0..=7 | 16 | 32, _) => Err(ResultCode::new(202, 124).into()),
            _ => Err(ResultCode::new(202, 123).into()),
        }
    }
}

impl Interface for VibrationList {
    const NAME: &'static str = "IActiveVibrationDeviceList";
    const CMIF: &'static [Command<Self>] =
        &[fixed(0, "ActivateVibrationDevice", 4, 0, Self::activate)];
}

#[cfg(test)]
mod tests {
    use nx2_kernel::ipc::Direction;
    use nx2_types::VAddr;

    use super::*;
    use crate::testing::{AT, FakeKernel, Probe, buffer};

    struct Setup {
        kernel: FakeKernel,
        pads: Pads,
        hid: Probe<Controllers>,
        resource: Probe<AppletResource>,
        memory: Pieces,
    }

    fn setup() -> Setup {
        let mut kernel = FakeKernel::new();
        let pads = Pads::new(false);
        let mut hid = Probe::new(Controllers(pads.clone()));
        let mut resource: Probe<AppletResource> = hid.opens(&mut kernel, 0, &[0; 8]);
        let mut handle = || {
            let reply = resource.call(&mut kernel, 0, &[]);
            let [Give::Memory(memory)] = reply.copies[..] else { panic!("a memory") };
            memory
        };
        let memory = handle();
        assert_eq!(handle(), memory);
        let memory = Pieces(kernel.space.memory().clone(), kernel.memory_pieces(memory));
        Setup { kernel, pads, hid, resource, memory }
    }

    impl Setup {
        fn supports(&mut self, players: &[u32], styles: u32) {
            let raw: Vec<u8> = players.iter().flat_map(|p| p.to_le_bytes()).collect();
            self.kernel.space.copy_in(VAddr(AT), &raw).expect("mapped");
            let list = [buffer(0, raw.len() as u64, Direction::In, true)];
            self.hid.gives_with(&mut self.kernel, 102, &[0; 8], &list, &[]);
            let styles = [styles.to_le_bytes().to_vec(), vec![0; 12]].concat();
            self.hid.gives(&mut self.kernel, 100, &styles, &[]);
        }
        /// The last state of a player's list, as a game reads it.
        fn last(&self, player: u64, list: u64) -> Option<[u64; 5]> {
            let at = PADS + player * PAD + BUTTONS + list * BUTTONS_SIZE;
            if self.memory.read(at + 0x18) == 0 {
                return None;
            }
            let entry = at + 0x20 + self.memory.read(at + 0x10) * 0x30;
            let state = [1, 2, 3, 4, 5].map(|n| self.memory.read(entry + n * 8));
            assert_eq!(self.memory.read(entry), state[0] * 2);
            Some(state)
        }
        fn style(&self, player: u64) -> u64 {
            self.memory.read(PADS + player * PAD)
        }
        fn pass(&mut self, ticks: u64) {
            self.kernel.ticks_pass(ticks);
            Pads::go_on(&self.pads.state);
        }
        /// The last touches: a finger and what is new about it, and where.
        fn touches(&self) -> Vec<([u32; 2], [u32; 2])> {
            let entry = TOUCHES + 0x20 + self.memory.read(TOUCHES + 0x10) * 0x298;
            let two = |at| {
                let word = self.memory.read(entry + at);
                [word as u32, (word >> 32) as u32]
            };
            (0..self.memory.read(entry + 0x10))
                .map(|n| (two(0x20 + n * 0x28), two(0x28 + n * 0x28)))
                .collect()
        }
    }

    #[test]
    fn a_game_sees_what_a_player_presses() {
        let mut s = setup();
        assert_eq!((s.memory.size(), s.memory.read(0x408), s.style(0)), (SIZE, 17, 0));
        let event = s.hid.event(&mut s.kernel, 106, &[0; 24]);
        assert!(s.kernel.is_signalled(event));
        s.kernel.clear(event);
        s.supports(&[0, 1, 32], 0b111);
        assert!(s.kernel.is_signalled(event), "it is there now");
        assert_eq!((s.style(0), s.style(1)), (1, 0));
        s.pass(0);
        let first = s.last(0, 0).expect("a state")[0];

        let buttons = buttons::A | buttons::DOWN;
        let motion = Motion { turning: [0.5, 0., 0.], ..Motion::default() };
        let pad = Pad { buttons, left: [-0x7fff, 5], right: [0, 0x7fff], motion };
        s.kernel.clear(event);
        s.pads.set(0, Some(pad));
        assert!(!s.kernel.is_signalled(event));
        let directions = 1 << 16 | 1 << 21;
        let expected = [first + 1, 0x8001 | directions, 0x5_ffff_8001, 0x7fff_0000_0000, 3];
        assert_eq!(s.last(0, 0), Some(expected));
        s.pass(EACH[1]);
        // How it moves. The first of its numbers are the time that passed and the state's number.
        let list = PADS + MOTION;
        let entry = list + 0x20 + s.memory.read(list + 0x10) * 0x68;
        let words: Vec<_> = (0..13).map(|n| s.memory.read(entry + n * 8)).collect();
        assert_eq!(words[..3], [4, 5_000_000, 2]);
        let float = |n: usize| f32::from_bits((words[3 + n / 2] >> (n % 2 * 32)) as u32);
        assert_eq!([2, 3, 9, 13, 17].map(float), [-1., 0.5, 1., 1., 1.]);
        assert_eq!(words[12], 1);
        // 250 states of buttons and 200 of motion in a second, and past the end of the lists.
        assert_eq!(s.last(0, 0).expect("a state")[0], first + 2);
        (0..200).for_each(|_| s.pass(EACH[1]));
        assert_eq!(s.last(0, 0).expect("a state")[..2], [first + 252, expected[1]]);
        assert_eq!(s.memory.read(list + 0x20 + s.memory.read(list + 0x10) * 0x68 + 0x10), 202);
        // A host that was late writes no more than the list has room for.
        s.pass(COUNTER_HZ * 10);
        assert_eq!(s.last(0, 0).expect("a state")[0], first + 252 + ENTRIES);
        assert_eq!(s.memory.read(PADS + BUTTONS + 0x18), 16);

        // A second player comes. One that the game does not know does not.
        s.pads.set(1, Some(Pad::default()));
        s.pads.set(2, Some(Pad::default()));
        s.pads.set(PLAYERS, Some(Pad::default()));
        assert_eq!([0, 1, 2].map(|n| s.style(n)), [1, 1, 0]);
        s.pads.set(0, None);
        assert!(s.kernel.is_signalled(event));
        assert_eq!([0, 1, 2].map(|n| s.style(n)), [0, 1, 0]);
        // A game that takes only two halves.
        s.supports(&[1], 0b1_1100);
        assert_eq!((s.style(1), s.last(1, 2).expect("a state")[4]), (4, 0x3f));

        s.resource.session.close(&mut s.kernel);
        let before = s.memory.read(PADS + PAD + BUTTONS + 2 * BUTTONS_SIZE + 0x10);
        s.pass(COUNTER_HZ);
        assert_eq!(s.memory.read(PADS + PAD + BUTTONS + 2 * BUTTONS_SIZE + 0x10), before);
    }

    #[test]
    fn inputs_come_at_their_time() {
        let mut s = setup();
        s.supports(&[0, 1], 1);
        s.pass(0);
        let press = |buttons| Some(Pad { buttons, ..Pad::default() });
        let now = s.kernel.clock().ticks();
        s.pads.set_at(now + 4 * EACH[0], 0, None);
        s.pads.set_at(now + EACH[0], 0, press(buttons::A));
        s.pads.set_at(now + EACH[0], 1, press(buttons::X));
        s.pads.set_at(now + EACH[0] + 1, 0, press(buttons::B));
        s.pass(EACH[0] - 1);
        assert_eq!((s.last(0, 0).expect("a state")[1], s.style(1)), (0, 0));
        s.pass(EACH[0] + 1);
        // Although nobody looked between them: A, player 2, the state that was due, B, and the next one.
        let list = PADS + BUTTONS;
        let last = s.memory.read(list + 0x10);
        let pressed = [4, 3, 2, 1, 0]
            .map(|n| s.memory.read(list + 0x20 + (last + ENTRIES - n) % ENTRIES * 0x30 + 0x10));
        let [a, b] = [buttons::A, buttons::B].map(u64::from);
        assert_eq!(pressed, [a, a, a, b, b]);
        assert_eq!((s.style(1), s.last(1, 0).expect("a state")[1]), (1, u64::from(buttons::X)));
        assert_eq!(s.style(0), 1);
        s.pass(2 * EACH[0]);
        assert_eq!(s.style(0), 0);
    }

    #[test]
    fn a_game_sees_the_fingers() {
        let mut s = setup();
        let touch = |finger, x| Touch { finger, at: [x, 700] };
        s.pads.touch(vec![touch(3, 20)]);
        assert_eq!(s.touches(), [([1, 3], [20, 700])]);
        s.pads.touch_at(s.kernel.clock().ticks() + 1, vec![touch(3, 25), touch(4, 1279)]);
        s.pass(1);
        assert_eq!(s.touches(), [([0, 3], [25, 700]), ([1, 4], [1279, 700])]);
        s.pads.touch(vec![touch(4, 1279)]);
        assert_eq!(s.touches(), [([0, 4], [1279, 700]), ([2, 3], [25, 700])]);
        s.pass(EACH[0]);
        assert_eq!(s.touches(), [([0, 4], [1279, 700])]);
        s.pads.touch(vec![Touch::default(); 20]);
        assert_eq!(s.touches().len(), FINGERS);
    }

    /// Little-endian words, with zeros up to `size` bytes.
    fn words(words: &[u32], size: usize) -> Vec<u8> {
        let mut data: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
        data.resize(size, 0);
        data
    }

    #[test]
    fn a_disconnected_controller_comes_back_with_a_button() {
        let mut s = setup();
        s.supports(&[0, 1, 32], 1);
        let event = s.hid.event(&mut s.kernel, 106, &[0; 24]);
        s.kernel.clear(event);
        s.hid.gives(&mut s.kernel, 107, &[0; 16], &[]);
        assert!(s.kernel.is_signalled(event));
        assert_eq!((s.style(0), s.memory.read(PADS + 0x4188)), (0, 0));
        s.kernel.clear(event);
        // The front end says every time that it is there, and a stick is no button.
        s.pads.set(0, Some(Pad { left: [0x7fff, 0], ..Pad::default() }));
        assert_eq!((s.style(0), s.kernel.is_signalled(event)), (0, false));
        s.pads.set(0, Some(Pad { buttons: buttons::A, ..Pad::default() }));
        assert_eq!((s.style(0), s.kernel.is_signalled(event)), (1, true));
        assert_eq!(s.last(0, 0).expect("a state")[1], u64::from(buttons::A));
        // One without a controller, and the console itself.
        s.kernel.clear(event);
        s.hid.gives(&mut s.kernel, 107, &words(&[1], 16), &[]);
        s.hid.gives(&mut s.kernel, 107, &words(&[32], 16), &[]);
        assert_eq!((s.style(0), s.kernel.is_signalled(event)), (1, false));
        s.hid.fails(&mut s.kernel, 107, &words(&[9], 16), BAD_PLAYER);
    }

    #[test]
    fn two_players_change_their_controllers() {
        let mut s = setup();
        s.supports(&[0, 1], 1);
        s.hid.gives(&mut s.kernel, 130, &words(&[0, 1], 16), &[]);
        assert_eq!([0, 1].map(|n| s.style(n)), [0, 1]);
        s.pads.set(0, Some(Pad { buttons: buttons::B, ..Pad::default() }));
        assert_eq!([0, 1].map(|n| s.style(n)), [0, 1]);
        assert_eq!(s.last(1, 0).expect("a state")[1], u64::from(buttons::B));
    }

    #[test]
    fn a_game_reads_back_what_it_set() {
        let mut s = setup();
        s.supports(&[0, 32], 1);
        let kernel = &mut s.kernel;
        // Whether two halves are one, in the memory too.
        s.hid.gives(kernel, 122, &[0; 16], &[]);
        assert_eq!(s.memory.read(PADS), 1 | 1 << 32);
        s.hid.gives(kernel, 124, &[0; 16], &[]);
        assert_eq!(s.memory.read(PADS), 1);
        s.hid.gives(kernel, 123, &words(&[32], 24), &[]);
        assert_eq!(s.memory.read(PADS + 8 * PAD), 1 << 32);
        s.hid.gives(kernel, 133, &[0; 24], &[0; 8]);
        assert_eq!(s.memory.read(PADS), 1 | 1 << 32);
        s.hid.fails(kernel, 125, &words(&[0, 1], 16), NOT_HALVES);
        s.hid.gives(kernel, 128, &words(&[0, 0, 2], 16), &[]);
        s.hid.gives(kernel, 129, &[0; 8], &words(&[2], 8));
        s.hid.fails(kernel, 128, &words(&[0, 0, 3], 16), results::UNKNOWN);
        s.hid.gives(kernel, 132, &words(&[1, 32], 16), &[]);
        s.hid.gives(kernel, 131, &words(&[32], 16), &[1, 0, 0, 0]);
        s.hid.gives(kernel, 131, &[0; 16], &[0, 0, 0, 0]);
        s.hid.gives(kernel, 1001, &[0; 8], &words(&[3], 8));
        s.hid.gives(kernel, 108, &words(&[6], 4), &words(&[0b1101], 8));
        s.hid.gives(kernel, 108, &words(&[32], 4), &[0; 8]);

        // Motion: the handle of the first player's full controller.
        let float = f32::to_bits;
        let handle = 3;
        s.hid.gives(kernel, 68, &words(&[handle], 16), &[1, 0, 0, 0]);
        s.hid.gives(kernel, 69, &words(&[0, handle], 16), &[]);
        s.hid.gives(kernel, 68, &words(&[handle], 16), &[0, 0, 0, 0]);
        s.hid.gives(kernel, 70, &words(&[handle, float(0.5), float(2.)], 24), &[]);
        s.hid.gives(kernel, 71, &words(&[handle], 16), &words(&[float(0.5), float(2.)], 8));
        s.hid.fails(kernel, 70, &words(&[handle, float(1.5), 0], 24), BAD_FUSION);
        s.hid.gives(kernel, 72, &words(&[handle], 16), &[]);
        s.hid.gives(kernel, 71, &words(&[handle], 16), &words(&[float(0.03), float(0.4)], 8));
        s.hid.gives(kernel, 68, &words(&[handle], 16), &[1, 0, 0, 0]);
        s.hid.gives(kernel, 79, &words(&[handle, 2], 16), &[]);
        s.hid.gives(kernel, 80, &words(&[handle], 16), &words(&[2], 4));
        s.hid.gives(kernel, 81, &words(&[handle], 16), &[]);
        s.hid.gives(kernel, 80, &words(&[handle], 16), &words(&[1], 4));
        s.hid.gives(kernel, 83, &words(&[handle], 16), &[0, 0, 0, 0]);
        s.hid.fails(kernel, 66, &words(&[handle | 9 << 8], 16), BAD_PLAYER);
        s.hid.fails(kernel, 66, &words(&[handle | 3 << 16], 16), BAD_SENSOR);
        let motion = Motion { turning: [0.5, 0., 0.], ..Motion::default() };
        s.pads.set(0, Some(Pad { motion, ..Pad::default() }));
        s.hid.gives(kernel, 82, &words(&[handle], 16), &[0, 0, 0, 0]);
        s.hid.gives(kernel, 67, &words(&[handle], 16), &[]);
        s.hid.gives(kernel, 82, &words(&[handle], 16), &[1, 0, 0, 0]);
        // Turning is the fourth of the floats behind the time and the number.
        let turning = |s: &mut Setup| {
            s.pass(EACH[1]);
            let list = PADS + MOTION;
            let entry = list + 0x20 + s.memory.read(list + 0x10) * 0x68;
            f32::from_bits((s.memory.read(entry + 0x20) >> 32) as u32)
        };
        assert_eq!(turning(&mut s), 0.);
        s.hid.gives(&mut s.kernel, 66, &words(&[handle], 16), &[]);
        assert_eq!(turning(&mut s), 0.5);
    }

    #[test]
    fn motors_keep_what_they_were_sent() {
        let mut s = setup();
        s.supports(&[0, 1], 1);
        let kernel = &mut s.kernel;
        let [left, right, other] = [3, 3 | 1 << 16, 3 | 1 << 8];
        s.hid.gives(kernel, 200, &words(&[left], 4), &words(&[1, 1], 8));
        s.hid.gives(kernel, 200, &words(&[right], 4), &words(&[1, 2], 8));
        s.hid.gives(kernel, 200, &words(&[8], 4), &words(&[2, 0], 8));
        s.hid.fails(kernel, 200, &words(&[9], 4), ResultCode::new(202, 122));
        s.hid.gives(kernel, 211, &words(&[left], 16), &[1, 0, 0, 0]);
        s.hid.gives(kernel, 211, &words(&[other], 16), &[0, 0, 0, 0]);
        let still = words(&[0, 160_f32.to_bits(), 0, 320_f32.to_bits()], 16);
        s.hid.gives(kernel, 202, &words(&[left], 16), &still);
        s.hid.gives(kernel, 201, &words(&[left, 1, 2, 3, 4], 32), &[]);
        s.hid.gives(kernel, 202, &words(&[left], 16), &words(&[1, 2, 3, 4], 16));
        // Nobody holds this one.
        s.hid.gives(kernel, 201, &words(&[other, 1, 2, 3, 4], 32), &[]);
        s.hid.gives(kernel, 202, &words(&[other], 16), &still);
        for command in [206, 214] {
            let value = |n| [words(&[n; 4], 16), words(&[n + 1; 4], 16)].concat();
            let data = [words(&[left, right], 8), value(command)].concat();
            kernel.space.copy_in(VAddr(AT), &data).expect("mapped");
            let two = [buffer(0, 8, Direction::In, true), buffer(8, 32, Direction::In, true)];
            s.hid.gives_with(kernel, command, &[0; 16], &two, &[]);
            s.hid.gives(kernel, 202, &words(&[right], 16), &words(&[command + 1; 4], 16));
        }
        let uneven = [buffer(0, 8, Direction::In, true), buffer(8, 16, Direction::In, true)];
        assert_eq!(s.hid.full(kernel, 206, &[0; 8], &uneven, &[]).result, NOT_AS_MANY);
        s.hid.gives(kernel, 205, &[], &[1, 0, 0, 0]);
        s.hid.gives(kernel, 204, &[0], &[]);
        s.hid.gives(kernel, 205, &[], &[0, 0, 0, 0]);
        s.hid.gives(kernel, 207, &words(&[8], 24), &[]);
        s.hid.gives(kernel, 208, &words(&[8], 16), &[0; 8]);
        s.hid.gives(kernel, 212, &words(&[1, 13], 16), &[]);
    }

    /// On its own thread, until the console is gone.
    #[test]
    fn states_come_by_themselves() {
        let kernel = FakeKernel::new();
        let pads = Pads::new(true);
        pads.start(kernel.clock().clone());
        kernel.ticks_pass(EACH[0]);
        while pads.state().numbers[0] == 0 {
            std::thread::yield_now();
        }
        let state = Arc::downgrade(&pads.state);
        drop(pads);
        while state.strong_count() > 0 {
            std::thread::yield_now();
        }
    }

    #[test]
    fn answers() {
        let mut s = setup();
        s.supports(&[0], 7);
        let kernel = &mut s.kernel;
        for (command, size) in [
            (1, 8),
            (11, 8),
            (21, 8),
            (31, 8),
            (60, 4),
            (61, 4),
            (66, 16),
            (91, 16),
            (103, 8),
            (104, 8),
            (109, 16),
            (126, 8),
            (127, 8),
            (134, 16),
            (135, 24),
            (136, 8),
            (209, 8),
            (210, 0),
            (214, 16),
            (320, 0),
            (321, 0),
            (1000, 16),
            (1004, 16),
        ] {
            s.hid.gives(kernel, command, &vec![0; size], &[]);
        }
        s.hid.gives(kernel, 1003, &[0; 16], &[0, 0, 0, 0]);
        // What these answer is looked at in the tests above.
        for command in (67..=72).chain(79..=83).chain([107, 108]).chain(122..=125) {
            let _ = s.hid.call(kernel, command, &[0; 24]);
        }
        for command in (128..=133).chain(200..=202).chain(204..=208).chain([
            211, 212, 213, 220, 1001, 3110, 3111, 3112, 3113, 3130, 3131, 3132, 3139, 3140, 3150,
        ]) {
            let _ = s.hid.call(kernel, command, &[0; 32]);
        }
        s.hid.gives(kernel, 101, &[0; 8], &[7, 0, 0, 0]);
        s.hid.gives(kernel, 121, &[0; 8], &1_u64.to_le_bytes());
        s.hid.gives(kernel, 120, &[0; 16], &[]);
        s.hid.gives(kernel, 121, &[0; 8], &[0; 8]);
        assert_eq!([0, 8].map(|n| s.memory.read(CONDITION + n)), [1 << 32, 1 << 32]);
        s.hid.fails(kernel, 120, &[2; 16], results::UNKNOWN);
        s.hid.fails(kernel, 106, &[8; 24], BAD_PLAYER);
        let event = s.hid.event(kernel, 106, &[0; 24]);
        assert_eq!(s.hid.event(kernel, 106, &[0; 24]), event);
        let mut list: Probe<VibrationList> = s.hid.opens(kernel, 203, &[]);
        list.gives(kernel, 0, &[3, 0, 1, 0], &[]);
        list.fails(kernel, 0, &[3, 0, 2, 0], ResultCode::new(202, 124));
        list.fails(kernel, 0, &[3, 9, 1, 0], ResultCode::new(202, 123));
        list.all_tried(kernel);
        s.hid.all_tried(kernel);
    }
}
