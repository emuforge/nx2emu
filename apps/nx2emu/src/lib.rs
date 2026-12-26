//! nx2emu's standalone mode. **The app is forge's** (`forge-app`): this says what the console is, and joins `nx2-core` to
//! it through a thin layer (`game`). The console runs by itself, on its own threads.
#![cfg_attr(not(all(target_os = "android", feature = "activity")), forbid(unsafe_code))]
#![deny(unsafe_code)]

mod game;
mod notice;

use std::path::Path;

use forge_app::desktop;
use forge_app::standalone::{Axis, Button, Core, Emulator, Opens, Setting, Values};

/// Embedded brand-free Switch 2 controller diagram SVG.
const CONTROLLER_SVG: &str = include_str!("../../../assets/controller/nx2emu-controller.svg");
/// Embedded controller hotspot and stick layout TOML.
const CONTROLLER_LAYOUT: &str = include_str!("../../../assets/controller/nx2emu-layout.toml");
/// Embedded emulator icon PNG bytes (temporary neutral placeholder until final logo selection).
const ICON_PNG: &[u8] = include_bytes!("../../../packaging/linux/nx2emu.png");
/// Embedded Linux Freedesktop `.desktop` entry.
const DESKTOP_ENTRY: &str = include_str!("../../../packaging/linux/nx2emu.desktop");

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
    pub const RESOLUTION: usize = 0;
    pub const DOCKED: usize = 1;
    pub const FPS_LIMIT: usize = 2;
    pub const ANISOTROPY: usize = 3;
    pub const TEXTURE_COMPRESSION: usize = 4;
    pub const MEMORY_USE: usize = 5;
    pub const ASYNCHRONOUS_SHADERS: usize = 6;
    pub const GPU_ACCURACY: usize = 7;
}

/// The choices of the FPS limit, as numbers. 0 is no limit.
pub(crate) const FPS_LIMITS: [u32; 4] = [0, 30, 40, 60];

/// A setting of the graphics card, for all games. The renderer reads it when a game is opened.
const fn card(name: &'static str, label: &'static str, values: Values, default: i32) -> Setting {
    Setting {
        name,
        label,
        values,
        default,
        at_reset: true,
        on_controls: false,
        excludes: "",
        per_game: false,
    }
}

/// A setting of one game, which changes while it runs.
const fn game(name: &'static str, label: &'static str, values: Values, default: i32) -> Setting {
    Setting { at_reset: false, per_game: true, ..card(name, label, values, default) }
}

/// By the places in [`setting`]. The choices are in the order of `nx2_core`'s lists.
static SETTINGS: [Setting; 8] = [
    // forge-app shows a setting of this name first.
    card("render_scale", "Resolution", Values::Choice(&["1/2", "3/4", "Native", "1.5x"]), 2),
    game("docked", "Console in its dock", Values::Toggle, 1),
    game("fps_limit", "FPS limit", Values::Choice(&["Off", "30", "40", "60"]), 0),
    card(
        "anisotropy",
        "Anisotropic filter",
        Values::Choice(&["Automatic", "Game", "2x", "4x", "8x", "16x"]),
        0,
    ),
    card("texture_compression", "Texture compression", Values::Choice(&["Off", "BC3"]), 1),
    card("memory_use", "Graphics memory", Values::Choice(&["Normal", "High"]), 0),
    card("async_shaders", "Don't wait for shaders", Values::Toggle, 1),
    card("gpu_accuracy", "GPU accuracy", Values::Choice(&["Normal", "High"]), 1),
];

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

/// Desktop integration metadata (app id, icon PNG, `.desktop` entry).
pub static DESKTOP: desktop::App =
    desktop::App { id: "nx2emu", icon: Some(ICON_PNG), entry: Some(DESKTOP_ENTRY) };

/// Integrator assets and canonical identifier exported through `forge-c` v0.2.
pub static ASSETS: forge_c::Assets = forge_c::Assets {
    system_id: "nx2",
    system_name: "Switch 2",
    controller_svg: Some(CONTROLLER_SVG),
    controller_layout: Some(CONTROLLER_LAYOUT),
    icon_png: Some(ICON_PNG),
    license: "GPL-3.0-or-later",
    repository: "emuforge/nx2emu",
    identify: Some(identify_for_c),
};

/// Canonical game identification callback for `forge-c`'s `emuforge_identify`.
///
/// # Errors
/// Returns an error if `path` cannot be opened as a `.nx` or `.nup` container.
pub fn identify_for_c(path: &Path) -> Result<forge_c::Identity, String> {
    let title = nx2_core::open(path).map_err(|why| why.to_string())?;
    let version = if title.display_version.is_empty() {
        title.version.to_string()
    } else {
        title.display_version
    };
    Ok(forge_c::Identity {
        id: format!("{:016x}", title.program_id),
        label: (!title.name.is_empty()).then_some(title.name),
        serial: Some(format!("{:016X}", title.program_id)),
        region: None,
        version: Some(version),
        header_skip: 0,
    })
}

/// Does all that the desktop app does.
#[cfg(not(target_os = "android"))]
pub fn main() -> std::process::ExitCode {
    forge_app::desktop::set(DESKTOP);
    nx2_core::configure_nvidia_shader_disk_cache();
    forge_app::standalone::main_with_paths(&EMULATOR, game::Game::open)
}

/// Android NativeActivity entry point.
#[cfg(all(target_os = "android", feature = "activity"))]
#[allow(unsafe_code)]
#[unsafe(no_mangle)]
pub fn android_main(app: forge_app::standalone::AndroidApp) {
    forge_app::standalone::android_main_with_paths(&EMULATOR, game::Game::open, app);
}
