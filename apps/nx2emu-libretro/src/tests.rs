//! Unit and integration tests for `apps/nx2emu-libretro` (dual-export libretro + `forge-c` v0.2).
//!
//! Verifies `emuforge_hello`, embedded controller SVG, normalized TOML layout parity with every
//! button and stick axis in `nx2emu`, valid 256x256 PNG icon, clean `emuforge_identify` error
//! handling, ABI 0.5 DMA-BUF ring hooks, and libretro `retro_*` system info / load exports.

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::{CStr, CString};

use forge_app::desktop::decode_png;
use forge_c::ffi::INTERFACE;
use forge_c::host::Found;
use forge_libretro::info::Info as LibretroInfo;
use forge_libretro::sys::{API_VERSION, GameInfo, SystemInfo};
use serde_json::Value;

use super::*;

#[test]
fn emuforge_hello_and_assets_expose_nx2_metadata() {
    assert_eq!(emuforge_interface(), INTERFACE);

    let hello_ptr = emuforge_hello();
    assert!(!hello_ptr.is_null());
    // SAFETY: `emuforge_hello` returns a lent NUL-terminated UTF-8 JSON string.
    let hello_str = unsafe { CStr::from_ptr(hello_ptr) }.to_str().expect("valid UTF-8");
    let hello: Value = serde_json::from_str(hello_str).expect("valid hello JSON");

    assert_eq!(hello["abi"], INTERFACE);
    assert_eq!(hello["emulator"]["name"], "nx2emu");
    assert_eq!(hello["emulator"]["system_id"], "nx2");
    assert_eq!(hello["emulator"]["system_name"], "Switch 2");
    assert_eq!(hello["emulator"]["license"], "GPL-3.0-or-later");
    assert_eq!(hello["emulator"]["repository"], "emuforge/nx2emu");
    assert_eq!(hello["emulator"]["opens"], "paths");
    assert_eq!(hello["emulator"]["own_screen"], true);
    assert_eq!(
        hello["buttons_schema"].as_array().expect("buttons array").len(),
        nx2emu::BUTTONS.len()
    );
    assert_eq!(
        hello["settings_schema"].as_array().expect("settings array").len(),
        nx2emu::EMULATOR.settings.len()
    );
    assert_eq!(hello["assets"]["controller_svg"], true);
    assert_eq!(hello["assets"]["controller_layout"], true);
    assert_eq!(hello["assets"]["icon_png"], true);
    assert_eq!(hello["assets"]["identify"], true);
}

#[test]
fn embedded_controller_svg_is_valid_and_brand_free() {
    let svg_ptr = emuforge_controller_svg();
    assert!(!svg_ptr.is_null());
    // SAFETY: `emuforge_controller_svg` returns a lent NUL-terminated UTF-8 string.
    let svg = unsafe { CStr::from_ptr(svg_ptr) }.to_str().expect("valid UTF-8 SVG");

    assert!(svg.contains("<svg"), "must be an SVG document");
    assert!(svg.contains("viewBox=\"0 0 400 260\""), "must use canonical 400x260 viewBox");
    assert!(svg.contains("</svg>"), "must close SVG root element");
    assert!(!svg.contains("<text"), "must use pure vector geometry without external fonts");
    assert!(!svg.to_ascii_lowercase().contains("nintendo"), "must be brand-free");
}

#[test]
fn embedded_controller_layout_matches_every_button_and_axis() {
    let layout_ptr = emuforge_controller_layout();
    assert!(!layout_ptr.is_null());
    // SAFETY: `emuforge_controller_layout` returns a lent NUL-terminated UTF-8 string.
    let layout = unsafe { CStr::from_ptr(layout_ptr) }.to_str().expect("valid UTF-8 layout TOML");

    assert!(layout.contains("version = 1"));
    assert!(layout.contains("emulator = \"nx2emu\""));
    assert!(layout.contains("viewbox = [400, 260]"));

    let mut controls: Vec<BTreeMap<String, String>> = Vec::new();
    let mut sticks: Vec<BTreeMap<String, String>> = Vec::new();
    let mut current: Option<(bool, BTreeMap<String, String>)> = None;

    for raw in layout.lines() {
        let line = raw.split('#').next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        if line == "[[control]]" {
            if let Some((is_stick, map)) = current.take() {
                if is_stick {
                    sticks.push(map);
                } else {
                    controls.push(map);
                }
            }
            current = Some((false, BTreeMap::new()));
            continue;
        }
        if line == "[[stick]]" {
            if let Some((is_stick, map)) = current.take() {
                if is_stick {
                    sticks.push(map);
                } else {
                    controls.push(map);
                }
            }
            current = Some((true, BTreeMap::new()));
            continue;
        }
        if let Some((_, map)) = &mut current
            && let Some((k, v)) = line.split_once('=')
        {
            map.insert(k.trim().to_owned(), v.trim().to_owned());
        }
    }
    if let Some((is_stick, map)) = current.take() {
        if is_stick {
            sticks.push(map);
        } else {
            controls.push(map);
        }
    }

    let unquote = |s: &str| s.trim_matches('"').to_owned();

    // Every button in nx2emu::BUTTONS and every axis direction in nx2emu::AXES must exist once.
    let mut expected: BTreeSet<String> =
        nx2emu::BUTTONS.iter().map(|b| b.name.to_owned()).collect();
    for axis in &nx2emu::AXES {
        expected.insert(axis.names[0].to_owned());
        expected.insert(axis.names[1].to_owned());
    }

    let mut seen = BTreeSet::new();
    for ctrl in &controls {
        let id = unquote(ctrl.get("id").expect("control id"));
        assert!(seen.insert(id.clone()), "duplicate control id in layout TOML: {id}");
        let x: f64 = ctrl.get("x").expect("control x").parse().expect("valid x");
        let y: f64 = ctrl.get("y").expect("control y").parse().expect("valid y");
        assert!((0.0..=1.0).contains(&x), "{id}: x={x} out of [0, 1]");
        assert!((0.0..=1.0).contains(&y), "{id}: y={y} out of [0, 1]");
    }
    assert_eq!(seen, expected, "TOML controls must match every BUTTONS and AXES entry");

    // Verify both sticks match their axis names, click buttons, and circular gate.
    assert_eq!(sticks.len(), 2);
    let stick_by_id: BTreeMap<String, &BTreeMap<String, String>> =
        sticks.iter().map(|s| (unquote(s.get("id").expect("stick id")), s)).collect();

    let left = stick_by_id.get("left").expect("left stick");
    assert_eq!(
        left.get("x_axis").map(String::as_str),
        Some("[\"left_stick_left\", \"left_stick_right\"]")
    );
    assert_eq!(
        left.get("y_axis").map(String::as_str),
        Some("[\"left_stick_down\", \"left_stick_up\"]")
    );
    assert_eq!(left.get("press").map(|s| unquote(s)).as_deref(), Some("left_stick"));
    assert_eq!(left.get("gate").map(|s| unquote(s)).as_deref(), Some("circle"));

    let right = stick_by_id.get("right").expect("right stick");
    assert_eq!(
        right.get("x_axis").map(String::as_str),
        Some("[\"right_stick_left\", \"right_stick_right\"]")
    );
    assert_eq!(
        right.get("y_axis").map(String::as_str),
        Some("[\"right_stick_down\", \"right_stick_up\"]")
    );
    assert_eq!(right.get("press").map(|s| unquote(s)).as_deref(), Some("right_stick"));
    assert_eq!(right.get("gate").map(|s| unquote(s)).as_deref(), Some("circle"));
}

#[test]
fn embedded_icon_png_decodes_to_256x256_rgba() {
    let mut icon_len = 0usize;
    // SAFETY: `icon_len` is a valid writable `usize`.
    let icon_ptr = unsafe { emuforge_icon_png(&raw mut icon_len) };
    assert!(!icon_ptr.is_null());
    assert!(icon_len > 8);
    // SAFETY: `icon_ptr` points to `icon_len` static PNG bytes.
    let icon_bytes = unsafe { std::slice::from_raw_parts(icon_ptr, icon_len) };
    assert_eq!(&icon_bytes[..8], b"\x89PNG\r\n\x1a\n", "icon must start with PNG signature");

    let (rgba, size) = decode_png(icon_bytes).expect("icon PNG must decode cleanly");
    assert_eq!(size, (256, 256));
    assert_eq!(rgba.len(), 256 * 256 * 4);
}

#[test]
fn emuforge_identify_rejects_non_nx_files_cleanly() {
    let dir = std::env::temp_dir().join(format!("nx2emu-libretro-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp dir");
    let bogus = dir.join("not-a-game.bin");
    std::fs::write(&bogus, b"not a valid nx or nup container").expect("write bogus file");

    let found = Found::from_table(forge_c::table!()).expect("build host Found table");
    let err = found.identify(&bogus).expect_err("bogus file must be rejected");
    assert!(err.contains(".nx") || err.contains(".nup"), "unexpected error: {err}");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn libretro_system_info_and_info_file_describe_nx2emu() {
    assert_eq!(retro_api_version(), API_VERSION);

    let mut info = SystemInfo {
        library_name: std::ptr::null(),
        library_version: std::ptr::null(),
        valid_extensions: std::ptr::null(),
        need_fullpath: false,
        block_extract: false,
    };
    // SAFETY: `info` is a valid writable `SystemInfo`.
    unsafe { retro_get_system_info(&raw mut info) };

    assert!(!info.library_name.is_null());
    assert!(!info.library_version.is_null());
    assert!(!info.valid_extensions.is_null());
    assert!(info.need_fullpath, "Switch 2 images must be opened by path");
    assert!(info.block_extract, "Switch 2 images must not be extracted into RAM");

    // SAFETY: `retro_get_system_info` populates static NUL-terminated UTF-8 strings.
    let name = unsafe { CStr::from_ptr(info.library_name) }.to_str().expect("utf-8 name");
    // SAFETY: `retro_get_system_info` populates static NUL-terminated UTF-8 strings.
    let exts = unsafe { CStr::from_ptr(info.valid_extensions) }.to_str().expect("utf-8 exts");
    assert_eq!(name, "nx2emu");
    assert_eq!(exts, "nx|nup");

    let parsed = LibretroInfo::read(&forge_app::libretro::info(nx2emu::CORE));
    assert_eq!(parsed.get("corename"), Some("nx2emu"));
    assert_eq!(parsed.extensions(), ["nx", "nup"]);
    assert!(parsed.needs_path());
    assert!(!parsed.needs_maker_files());
}

#[test]
fn libretro_load_game_rejects_null_and_invalid_files_cleanly() {
    // SAFETY: null GameInfo is explicitly allowed by libretro.h.
    assert!(!unsafe { retro_load_game(std::ptr::null()) });

    let dir = std::env::temp_dir().join(format!("nx2emu-lr-load-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp dir");
    let bogus = dir.join("invalid.nx");
    std::fs::write(&bogus, b"not a valid nx container").expect("write bogus");

    let c_path = CString::new(bogus.to_string_lossy().as_ref()).expect("valid CString");
    let game =
        GameInfo { path: c_path.as_ptr(), data: std::ptr::null(), size: 0, meta: std::ptr::null() };
    // SAFETY: `game` and `c_path` stay alive for the duration of `retro_load_game`.
    assert!(!unsafe { retro_load_game(&raw const game) });

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn emuforge_abi_0_5_dmabuf_ring_screen_host_is_exported() {
    assert!(
        emuforge_interface() >= 5,
        "nx2emu-libretro must export forge-c ABI 0.5+ for async DMA-BUF ring support"
    );

    #[cfg(unix)]
    {
        use std::sync::{Arc, Mutex};

        use forge_app::screen::{
            DRM_FORMAT_ABGR8888, DRM_FORMAT_MOD_LINEAR, DmabufPicture, Screen, ScreenHost,
        };

        #[derive(Default)]
        struct MockDmabufHost {
            ring: bool,
            pushed: Arc<Mutex<Vec<(u64, DmabufPicture)>>>,
            waited: Arc<Mutex<Vec<u64>>>,
            pixels: Vec<u8>,
        }

        impl ScreenHost for MockDmabufHost {
            fn map_pixels(&mut self, width: u32, height: u32) -> &mut [u8] {
                self.pixels.resize(width as usize * height as usize * 4, 0);
                &mut self.pixels
            }

            fn accepts_dmabuf(&self) -> bool {
                true
            }

            fn dmabuf(&mut self, picture: DmabufPicture) -> Result<(), String> {
                self.pushed.lock().unwrap().push((0, picture));
                Ok(())
            }

            fn accepts_dmabuf_ring(&self) -> bool {
                self.ring
            }

            fn dmabuf_push(&mut self, id: u64, picture: DmabufPicture) -> Result<(), String> {
                self.pushed.lock().unwrap().push((id, picture));
                Ok(())
            }

            fn dmabuf_wait(&mut self, id: u64) {
                self.waited.lock().unwrap().push(id);
            }
        }

        let pic = DmabufPicture {
            fd: 42,
            size: (1280, 720),
            offset: 0,
            stride: 5120,
            drm_format: DRM_FORMAT_ABGR8888,
            modifier: DRM_FORMAT_MOD_LINEAR,
        };

        // ABI 0.4 synchronous DMA-BUF host.
        let mut sync_host = MockDmabufHost::default();
        let (mut memory, mut scratch) = (Vec::new(), Vec::new());
        let mut screen = Screen::with_host(&mut sync_host, &mut memory, &mut scratch);
        assert!(screen.accepts_dmabuf());
        assert!(!screen.accepts_dmabuf_ring());
        screen.dmabuf(pic).expect("sync dmabuf succeeds");
        assert!(screen.has_picture());
        assert_eq!(screen.done(), Some((1280, 720)));
        assert_eq!(sync_host.pushed.lock().unwrap().as_slice(), &[(0, pic)]);

        // ABI 0.5 asynchronous DMA-BUF ring host.
        let mut ring_host = MockDmabufHost { ring: true, ..MockDmabufHost::default() };
        let mut screen = Screen::with_host(&mut ring_host, &mut memory, &mut scratch);
        assert!(screen.accepts_dmabuf());
        assert!(screen.accepts_dmabuf_ring());
        screen.dmabuf_push(1, pic).expect("dmabuf_push succeeds");
        screen.dmabuf_wait(1);
        assert!(screen.has_picture());
        assert_eq!(screen.done(), Some((1280, 720)));
        assert_eq!(ring_host.pushed.lock().unwrap().as_slice(), &[(1, pic)]);
        assert_eq!(ring_host.waited.lock().unwrap().as_slice(), &[1]);
    }
}
