//! `hid`: controllers. A game reads their state in memory that it shares with the console.
//!
//! The layout of that memory is Lichii's, which has it from the first Switch.

use std::collections::{BTreeMap, VecDeque};
use std::sync::{Arc, Mutex, MutexGuard};

use nx2_kernel::ipc::{EventId, Give, KernelCalls, MemoryId, Reply, Signal};
use nx2_types::{COUNTER_HZ, Clock, ResultCode};

use crate::framework::{
    Answer, Call, Command, Interface, Out, done, event, fixed, named, real, results,
};
use crate::graphics::Pieces;
use crate::saves::lock;

const SIZE: u64 = 0x4_0000;
/// States that a list keeps.
const ENTRIES: u64 = 17;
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
        let others = [0, 0x400, 0x3400, 0x3800, 0x4c00, 0x4e00, 0x5000, 0x3_ba00, 0x3_dc00];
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
    fn connect(&mut self, player: usize, style: Option<Style>) {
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
        self.memory.write(at, bit);
        self.shown[player] = style;
    }

    /// Adds a state to a player's lists. `passed` is the time since the last one in nanoseconds.
    fn add(&self, player: usize, pad: &Pad, number: u64, passed: u64) {
        let Some(style) = self.shown[player] else { return };
        // Connected, by a cable. For two halves, each of them too.
        let (list, connected, motions) = match style {
            Style::Full => (0, 0b11, 0..1),
            Style::TwoHalves => (2, 0b11_1111, 2..4),
        };
        let at = PADS + player as u64 * PAD;
        let stick = |[x, y]: [i16; 2]| {
            u64::from(i32::from(x) as u32) | u64::from(i32::from(y) as u32) << 32
        };
        let state = [number, pad.bits(), stick(pad.left), stick(pad.right), connected];
        self.push(at + BUTTONS + list * BUTTONS_SIZE, number, &state);

        let Motion { acceleration, turning, turned, axes } = pad.motion;
        let mut floats = [0_u32; 20];
        let parts = [acceleration, turning, turned, axes[0], axes[1], axes[2]];
        for (float, value) in floats.iter_mut().zip(parts.as_flattened()) {
            *float = value.to_bits();
        }
        // It is connected.
        floats[18] = 1;
        let mut state = [0; 12];
        (state[0], state[1]) = (passed, number);
        for (two, value) in floats.as_chunks::<2>().0.iter().zip(&mut state[2..]) {
            *value = u64::from(two[0]) | u64::from(two[1]) << 32;
        }
        motions.for_each(|list| self.push(at + MOTION + list * MOTION_SIZE, number, &state));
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

/// What happens at a time: ticks of the console's clock, a player, and the controller.
type Input = (u64, usize, Option<Pad>);

struct Known {
    player: u32,
    event: EventId,
    signal: Arc<dyn Signal>,
}

struct State {
    pads: [Option<Pad>; PLAYERS],
    /// The number of the next state.
    number: u64,
    styles: u32,
    players: Vec<u32>,
    hold: u32,
    views: BTreeMap<u64, View>,
    known: Vec<Known>,
    /// The console's, once a game has asked for the controllers.
    clock: Option<Arc<dyn Clock>>,
    /// When the last state was added.
    last: u64,
    /// What is still to come, by time.
    coming: VecDeque<Input>,
}

impl State {
    fn now(&self) -> u64 {
        self.clock.as_ref().map_or(0, |clock| clock.ticks())
    }

    /// Takes the inputs whose time has come, and returns whom to tell. Each makes a state, so that no press is too short.
    fn take_inputs(&mut self) -> Vec<Arc<dyn Signal>> {
        let now = self.now();
        let mut tell = Vec::new();
        while let Some((_, player, pad)) = self.coming.pop_front_if(|(at, ..)| *at <= now) {
            let Some(place) = self.pads.get_mut(player) else { continue };
            let other = place.is_some() != pad.is_some();
            *place = pad;
            if other {
                tell.extend(self.show());
            } else {
                self.add();
            }
        }
        tell
    }

    /// Makes the memory say who is there, and returns whom to tell.
    fn show(&mut self) -> Vec<Arc<dyn Signal>> {
        let mut changed = [false; PLAYERS];
        let style = Style::of(self.styles);
        for view in self.views.values_mut() {
            for (player, changed) in changed.iter_mut().enumerate() {
                let wanted = self.pads[player].is_some() && self.players.contains(&(player as u32));
                let wanted = style.filter(|_| wanted);
                if view.shown[player] != wanted {
                    view.connect(player, wanted);
                    *changed = true;
                }
            }
        }
        self.add();
        let known = self.known.iter();
        let tell = known.filter(|k| changed.get(k.player as usize) == Some(&true));
        tell.map(|k| k.signal.clone()).collect()
    }

    /// Adds the state of now to all lists.
    fn add(&mut self) {
        self.number += 1;
        let now = self.now();
        let passed = u128::from(now - self.last.min(now)) * 1_000_000_000 / u128::from(COUNTER_HZ);
        self.last = now;
        for view in self.views.values() {
            for (player, pad) in self.pads.iter().enumerate() {
                if let Some(pad) = pad {
                    view.add(player, pad, self.number, passed as u64);
                }
            }
        }
    }
}

/// The controllers. A handle that is cheap to clone; the front end has one too.
#[derive(Clone)]
pub struct Pads(Arc<Mutex<State>>);

impl Pads {
    /// The first player has a controller from the start.
    pub(crate) fn new() -> Self {
        let mut pads = [None; PLAYERS];
        pads[0] = Some(Pad::default());
        Self(Arc::new(Mutex::new(State {
            pads,
            number: 0,
            styles: 0,
            players: Vec::new(),
            hold: 1,
            views: BTreeMap::new(),
            known: Vec::new(),
            clock: None,
            last: 0,
            coming: VecDeque::new(),
        })))
    }

    fn state(&self) -> MutexGuard<'_, State> {
        lock(&self.0)
    }

    /// Changes something, and then tells who waits for it, without the lock.
    fn change(&self, change: impl FnOnce(&mut State)) {
        let mut state = self.state();
        change(&mut state);
        let tell = state.show();
        drop(state);
        tell.iter().for_each(|signal| signal.signal());
    }

    /// What a player does from a time on, in ticks of the console's clock ([`Clock::ticks`]), or `None` without a controller.
    ///
    /// For tests and recordings. Inputs are looked at with each refresh of the display, by time, and those with the same time
    /// in the order in which they came.
    pub fn set_at(&self, at: u64, player: usize, pad: Option<Pad>) {
        let mut state = self.state();
        let place = state.coming.partition_point(|(time, ..)| *time <= at);
        state.coming.insert(place, (at, player, pad));
    }

    /// What a player does from now on, or `None` without a controller. Players count from 0, and there are [`PLAYERS`].
    pub fn set(&self, player: usize, pad: Option<Pad>) {
        self.change(|state| {
            if let Some(place) = state.pads.get_mut(player) {
                *place = pad;
            }
        });
    }
}

/// Games look at more than the last state, so there is a new one with each refresh of the display.
impl Signal for Pads {
    fn signal(&self) {
        let mut state = self.state();
        let tell = state.take_inputs();
        state.add();
        drop(state);
        tell.iter().for_each(|signal| signal.signal());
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
        // The players, one that is not known (16), and the console itself (32).
        if !matches!(player, 0..=7 | 16 | 32) {
            return Err(BAD_PLAYER.into());
        }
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
    /// The lists of motion are always written.
    fn motion(&mut self, _: &mut Call<'_>) -> Answer {
        done()
    }
    /// No controller shakes yet.
    fn vibrate(&mut self, _: &mut Call<'_>) -> Answer {
        done()
    }
    fn vibration_list(&mut self, call: &mut Call<'_>) -> Answer {
        call.session(VibrationList)
    }
}

const BAD_PLAYER: ResultCode = ResultCode::new(202, 709);

impl Interface for Controllers {
    const NAME: &'static str = "hid";
    const CMIF: &'static [Command<Self>] = &[
        real(0, "CreateAppletResource", 8, 0, Self::create),
        named(1, "ActivateDebugPad"),
        real(11, "ActivateTouchScreen", 8, 0, Self::nothing),
        named(21, "ActivateMouse"),
        named(26, "ActivateDebugMouse"),
        named(31, "ActivateKeyboard"),
        named(32, "SendKeyboardLockKeyEvent"),
        named(40, "AcquireXpadIdEventHandle"),
        named(41, "ReleaseXpadIdEventHandle"),
        named(51, "ActivateXpad"),
        named(55, "GetXpadIds"),
        named(56, "ActivateJoyXpad"),
        named(58, "GetJoyXpadLifoHandle"),
        named(59, "GetJoyXpadIds"),
        named(60, "ActivateSixAxisSensor"),
        named(61, "DeactivateSixAxisSensor"),
        named(62, "GetSixAxisSensorLifoHandle"),
        named(63, "ActivateJoySixAxisSensor"),
        named(64, "DeactivateJoySixAxisSensor"),
        named(65, "GetJoySixAxisSensorLifoHandle"),
        real(66, "StartSixAxisSensor", 16, 0, Self::motion),
        named(67, "StopSixAxisSensor"),
        named(68, "IsSixAxisSensorFusionEnabled"),
        named(69, "EnableSixAxisSensorFusion"),
        named(70, "SetSixAxisSensorFusionParameters"),
        named(71, "GetSixAxisSensorFusionParameters"),
        named(72, "ResetSixAxisSensorFusionParameters"),
        named(73, "SetAccelerometerParameters"),
        named(74, "GetAccelerometerParameters"),
        named(75, "ResetAccelerometerParameters"),
        named(76, "SetAccelerometerPlayMode"),
        named(77, "GetAccelerometerPlayMode"),
        named(78, "ResetAccelerometerPlayMode"),
        named(79, "SetGyroscopeZeroDriftMode"),
        named(80, "GetGyroscopeZeroDriftMode"),
        named(81, "ResetGyroscopeZeroDriftMode"),
        named(82, "IsSixAxisSensorAtRest"),
        named(83, "IsFirmwareUpdateAvailableForSixAxisSensor"),
        named(84, "EnableSixAxisSensorUnalteredPassthrough"),
        named(85, "IsSixAxisSensorUnalteredPassthroughEnabled"),
        named(86, "StoreSixAxisSensorCalibrationParameter"),
        named(87, "LoadSixAxisSensorCalibrationParameter"),
        named(88, "GetSixAxisSensorIcInformation"),
        named(89, "ResetIsSixAxisSensorDeviceNewlyAssigned"),
        named(91, "ActivateGesture"),
        named(92, "SetGestureOutputRanges"),
        real(100, "SetSupportedNpadStyleSet", 16, 0, Self::set_styles),
        real(101, "GetSupportedNpadStyleSet", 8, 4, Self::styles),
        real(102, "SetSupportedNpadIdType", 8, 0, Self::set_players),
        real(103, "ActivateNpad", 8, 0, Self::nothing),
        named(104, "DeactivateNpad"),
        real(106, "AcquireNpadStyleSetUpdateEventHandle", 24, 0, Self::style_event),
        named(107, "DisconnectNpad"),
        named(108, "GetPlayerLedPattern"),
        real(109, "ActivateNpadWithRevision", 16, 0, Self::nothing),
        real(120, "SetNpadJoyHoldType", 16, 0, Self::set_hold),
        real(121, "GetNpadJoyHoldType", 8, 8, Self::hold),
        named(122, "SetNpadJoyAssignmentModeSingleByDefault"),
        named(123, "SetNpadJoyAssignmentModeSingle"),
        named(124, "SetNpadJoyAssignmentModeDual"),
        named(125, "MergeSingleJoyAsDualJoy"),
        named(126, "StartLrAssignmentMode"),
        named(127, "StopLrAssignmentMode"),
        named(128, "SetNpadHandheldActivationMode"),
        named(129, "GetNpadHandheldActivationMode"),
        named(130, "SwapNpadAssignment"),
        named(131, "IsUnintendedHomeButtonInputProtectionEnabled"),
        named(132, "EnableUnintendedHomeButtonInputProtection"),
        named(133, "SetNpadJoyAssignmentModeSingleWithDestination"),
        named(134, "SetNpadAnalogStickUseCenterClamp"),
        named(135, "SetNpadCaptureButtonAssignment"),
        named(136, "ClearNpadCaptureButtonAssignment"),
        named(137, "Unknown137"),
        named(138, "Unknown138"),
        named(139, "Unknown139"),
        named(140, "Unknown140"),
        named(150, "Unknown150"),
        named(151, "Unknown151"),
        named(160, "Unknown160"),
        named(200, "GetVibrationDeviceInfo"),
        named(201, "SendVibrationValue"),
        named(202, "GetActualVibrationValue"),
        real(203, "CreateActiveVibrationDeviceList", 0, 0, Self::vibration_list),
        named(204, "PermitVibration"),
        named(205, "IsVibrationPermitted"),
        named(206, "SendVibrationValues"),
        named(207, "SendVibrationGcErmCommand"),
        named(208, "GetActualVibrationGcErmCommand"),
        named(209, "BeginPermitVibrationSession"),
        named(210, "EndPermitVibrationSession"),
        named(211, "IsVibrationDeviceMounted"),
        named(212, "SendVibrationValueInBool"),
        named(213, "SendVibrationValueInMode"),
        fixed(214, "SendVibrationValuesInMode", 16, 0, Self::vibrate),
        named(220, "IsOunceVibrationDeviceMounted"),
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
        named(320, "EnableNpadImu"),
        named(321, "DisableNpadImu"),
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
        named(1000, "SetNpadCommunicationMode"),
        named(1001, "GetNpadCommunicationMode"),
        named(1002, "SetTouchScreenConfiguration"),
        named(1003, "IsFirmwareUpdateNeededForNotification"),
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
                let clock = call.kernel.clock().clone();
                self.pads.change(|state| {
                    state.clock = Some(clock);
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
        let pads = Pads::new();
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
        // How it moves. The first of its numbers are the time that passed and the state's number.
        let list = PADS + MOTION;
        let entry = list + 0x20 + s.memory.read(list + 0x10) * 0x68;
        let words: Vec<_> = (0..13).map(|n| s.memory.read(entry + n * 8)).collect();
        assert_eq!((words[0], words[2]), ((first + 1) * 2, first + 1));
        let float = |n: usize| f32::from_bits((words[3 + n / 2] >> (n % 2 * 32)) as u32);
        assert_eq!([2, 3, 9, 13, 17].map(float), [-1., 0.5, 1., 1., 1.]);
        assert_eq!(words[12], 1);
        // With each refresh, and past the end of the list.
        (0..40).for_each(|_| s.pads.signal());
        assert_eq!(s.last(0, 0).expect("a state")[..2], [first + 41, expected[1]]);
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
        s.pads.signal();
        assert_eq!(s.memory.read(PADS + PAD + BUTTONS + 2 * BUTTONS_SIZE + 0x10), before);
    }

    #[test]
    fn inputs_come_at_their_time() {
        let mut s = setup();
        s.supports(&[0, 1], 1);
        let press = |buttons| Some(Pad { buttons, ..Pad::default() });
        let now = s.kernel.clock().ticks();
        s.pads.set_at(now + 2 * COUNTER_HZ, 0, None);
        s.pads.set_at(now + COUNTER_HZ, 0, press(buttons::A));
        s.pads.set_at(now + COUNTER_HZ, 1, press(buttons::X));
        s.pads.set_at(now + COUNTER_HZ, 0, press(buttons::B));
        s.pads.signal();
        assert_eq!((s.last(0, 0).expect("a state")[1], s.style(1)), (0, 0));
        s.kernel.seconds_pass(1);
        s.pads.signal();
        // One after the other, although no refresh came between them: A, then player 2, then B, then the refresh.
        let list = PADS + BUTTONS;
        let last = s.memory.read(list + 0x10);
        let pressed = [3, 2, 1, 0]
            .map(|n| s.memory.read(list + 0x20 + (last + ENTRIES - n) % ENTRIES * 0x30 + 0x10));
        assert_eq!(pressed, [buttons::A, buttons::A, buttons::B, buttons::B].map(u64::from));
        assert_eq!((s.style(1), s.last(1, 0).expect("a state")[1]), (1, u64::from(buttons::X)));
        assert_eq!(s.style(0), 1);
        s.kernel.seconds_pass(1);
        s.pads.signal();
        assert_eq!(s.style(0), 0);
    }

    #[test]
    fn answers() {
        let mut s = setup();
        s.supports(&[0], 7);
        let kernel = &mut s.kernel;
        for (command, size) in [(11, 8), (66, 16), (103, 8), (109, 16), (214, 16), (1004, 16)] {
            s.hid.gives(kernel, command, &vec![0; size], &[]);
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
