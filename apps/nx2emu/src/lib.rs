//! nx2emu's standalone mode. **The app is forge's** (`forge-app`): this says what the console is, and joins `nx2-core` to
//! it through a thin layer (`game`). The console runs by itself, on its own threads.
#![forbid(unsafe_code)]

mod game;
mod notice;

use forge_app::standalone::{Axis, Button, Core, Emulator, Opens, Setting, Values};

const fn button(name: &'static str, pad: &'static str) -> Button {
    Button { name, pad }
}

/// The controller's buttons, in the order of the bits of [`nx2_core::hid::buttons`]. Each is where emuforge's mapping puts
/// it, by position.
pub static BUTTONS: [Button; 16] = [
    button("a", "east"),
    button("b", "south"),
    button("x", "north"),
    button("y", "west"),
    button("left_stick", "l3"),
    button("right_stick", "r3"),
    button("l", "l1"),
    button("r", "r1"),
    button("zl", "l2"),
    button("zr", "r2"),
    button("plus", "start"),
    button("minus", "select"),
    button("left", "left"),
    button("up", "up"),
    button("right", "right"),
    button("down", "down"),
];

/// The two sticks.
pub static AXES: [Axis; 4] = [
    Axis { names: ["left_stick_left", "left_stick_right"], pad: "left_x", keys: i16::MAX },
    Axis { names: ["left_stick_down", "left_stick_up"], pad: "left_y", keys: i16::MAX },
    Axis { names: ["right_stick_left", "right_stick_right"], pad: "right_x", keys: i16::MAX },
    Axis { names: ["right_stick_down", "right_stick_up"], pad: "right_y", keys: i16::MAX },
];

/// The settings, by their places.
pub(crate) mod setting {
    pub const DOCKED: usize = 0;
}

static SETTINGS: [Setting; 1] = [Setting {
    name: "docked",
    label: "Console in its dock",
    values: Values::Toggle,
    default: 1,
    at_reset: false,
    on_controls: false,
    excludes: "",
    per_game: true,
}];

const HELP: &str = "\
Games are .nx and .nup files. Saved games are in the data folder (saves/), for all titles.
Programs compiled for the graphics card are there too (programs/), and can be deleted.
Gamepad: by position, so A is on the right and B is below.";

/// What forge-app runs.
pub static EMULATOR: Emulator = Emulator {
    name: "nx2emu",
    version: env!("CARGO_PKG_VERSION"),
    commit: option_env!("EMUFORGE_BUILD_COMMIT"),
    files: &["nx", "nup"],
    buttons: &BUTTONS,
    own_screen: true,
    settings: &SETTINGS,
    help: HELP,
    load: |_, _| Err("a game is opened by its path".into()),
};

/// The core, as a front end takes it.
pub static CORE: Core = Core { emulator: &EMULATOR, opens: Opens::Paths(game::Game::open) };

/// Does all that the desktop app does.
pub fn main() -> std::process::ExitCode {
    forge_app::standalone::main_with_paths(&EMULATOR, game::Game::open)
}
