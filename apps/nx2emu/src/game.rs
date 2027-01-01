//! The console, as forge-app sees one.

#[cfg(unix)]
use std::collections::VecDeque;
#[cfg(unix)]
use std::os::fd::{AsRawFd, OwnedFd};
use std::path::Path;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use forge_app::screen::Screen;
#[cfg(unix)]
use forge_app::screen::{
    DRM_FORMAT_ABGR8888, DRM_FORMAT_MOD_LINEAR, DmabufPicture, SharedBuffer, SharedPicture,
};
use forge_app::standalone::{Axis, Console, Input, PLAYERS, Pace, SoundFeed, Start};
use nx2_core::{
    Anisotropy, Card, GpuAccuracy, Live, MemoryUse, Resolution, Settings, SoundOut,
    TextureCompression, Times, hid,
};

use crate::notice::Notice;
use crate::{FPS_LIMITS, setting};

/// A game that runs.
pub struct Game {
    live: Option<Live>,
    program_id: u64,
    name: String,
    version: String,
    plugged: [bool; PLAYERS],
    last_pads: [Option<hid::Pad>; PLAYERS],
    /// Width for height of the last picture.
    shape: f64,
    #[cfg(unix)]
    sharing: Sharing,
    #[cfg(unix)]
    dmabuf: DmabufMode,
    #[cfg(unix)]
    dmabuf_in_flight: VecDeque<(u32, Arc<OwnedFd>)>,
    times: Option<Times>,
    sound: Arc<Sound>,
    notice: Notice,
}

/// The app's sound, once it has opened a device.
#[derive(Default)]
struct Sound(Mutex<Option<SoundFeed>>);

impl Sound {
    fn feed<T>(&self, f: impl FnOnce(&SoundFeed) -> T) -> Option<T> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner).as_ref().map(f)
    }
}

/// Without a device it is a full queue that nobody plays, and the game goes on by the console's clock.
impl SoundOut for Sound {
    fn push(&self, samples: &[i16]) {
        self.feed(|feed| feed.push(samples));
    }
    fn queued(&self) -> usize {
        self.feed(SoundFeed::queued).unwrap_or(48_000)
    }
    fn period(&self) -> usize {
        self.feed(SoundFeed::period).unwrap_or(512)
    }
}

/// Whether the renderer's pictures go to the window without a copy through memory.
#[cfg(unix)]
#[derive(Clone, Copy, PartialEq, Eq)]
enum Sharing {
    /// There was no window to ask yet.
    Unknown,
    On,
    Off,
}

/// Whether the renderer's pictures go to a streaming host as Linux DRM PRIME DMA-BUFs.
#[cfg(unix)]
#[derive(Clone, Copy, PartialEq, Eq)]
enum DmabufMode {
    /// Not probed yet.
    Unknown,
    On,
    Off,
}

/// Maximum number of DMA-BUF ring frames kept in flight with an ABI 0.5 streaming host.
#[cfg(unix)]
const MAX_DMABUF_IN_FLIGHT: usize = 2;

const OFF: &str = "the console is off";

/// What a player holds.
fn pad(input: &Input) -> hid::Pad {
    let [left_x, left_y, right_x, right_y, ..] = input.axes;
    hid::Pad {
        buttons: input.buttons,
        left: [left_x, left_y],
        right: [right_x, right_y],
        ..hid::Pad::default()
    }
}

/// The choice at a place of a list, or else the usual one.
fn choice<T: Copy + Default>(of: &[T], place: i32) -> T {
    usize::try_from(place).ok().and_then(|place| of.get(place)).copied().unwrap_or_default()
}

/// The settings from their values in the app, by their places there.
fn settings(values: &[i32]) -> Settings {
    let value = |place: usize| values.get(place).copied().unwrap_or(crate::SETTINGS[place].default);
    Settings {
        docked: value(setting::DOCKED) != 0,
        fps_limit: choice(&FPS_LIMITS, value(setting::FPS_LIMIT)),
        // Not from its row, which is hidden: see `shows_setting`.
        resolution: Resolution::Native,
        anisotropy: choice(&Anisotropy::ALL, value(setting::ANISOTROPY)),
        texture_compression: choice(&TextureCompression::ALL, value(setting::TEXTURE_COMPRESSION)),
        memory_use: choice(&MemoryUse::ALL, value(setting::MEMORY_USE)),
        asynchronous_shaders: value(setting::ASYNCHRONOUS_SHADERS) != 0,
        gpu_accuracy: choice(&GpuAccuracy::ALL, value(setting::GPU_ACCURACY)),
    }
}

impl Game {
    /// Turns the console on with the game at `path`.
    pub fn open(path: &Path, start: &Start) -> Result<Box<dyn Console>, String> {
        let title = nx2_core::open(path).map_err(|why| why.to_string())?;
        let waker = start.waker();
        // For measuring, see `nx2_core::Times`.
        let times = std::env::var_os("NX2EMU_TIMES").map(|file| Times::new(Path::new(&file)));
        let times = times.transpose()?;
        let sound = Arc::<Sound>::default();
        let program_id = title.program_id;
        let name = title.name.clone();
        let version = match title.display_version.as_str() {
            "" => title.version.to_string(),
            version => version.to_owned(),
        };
        let cache = start.folder("programs")?.join(format!("{program_id:016x}"));
        let live = Live::start_async(
            title,
            nx2_core::Start {
                saves: start.folder("saves")?,
                card: Card { cache: Some(cache), ..Card::default() },
                settings: settings(start.settings()),
                sound: sound.clone(),
                times: times.clone(),
                on_picture: Arc::new(move || waker.wake()),
            },
        )?;
        // The app tells a console to run only after it told it to stop.
        live.run(true);
        let mut plugged = [false; PLAYERS];
        plugged[0] = true;
        let mut last_pads = [None; PLAYERS];
        last_pads[0] = Some(hid::Pad::default());
        let notice = Notice::new(&name);
        Ok(Box::new(Self {
            live: Some(live),
            program_id,
            name,
            version,
            plugged,
            last_pads,
            shape: 16.0 / 9.0,
            #[cfg(unix)]
            sharing: Sharing::Unknown,
            #[cfg(unix)]
            dmabuf: DmabufMode::Unknown,
            #[cfg(unix)]
            dmabuf_in_flight: VecDeque::with_capacity(4),
            times,
            sound,
            notice,
        }))
    }

    fn note_shown(&self) {
        if let Some(times) = &self.times {
            times.note("shown");
        }
    }

    /// Whether the window can take the renderer's buffers. Waits until asynchronous renderer
    /// startup finishes so sharing is never latched off before Vulkan opens.
    #[cfg(unix)]
    fn shares(&mut self, screen: &Screen<'_>) -> bool {
        if self.sharing == Sharing::Unknown
            && let Some(window) = screen.sharing()
            && let Some(live) = &self.live
            && live.has_renderer()
        {
            let same = live.uuids().is_some_and(|[device, driver]| window.accepts(device, driver));
            self.sharing = if same { Sharing::On } else { Sharing::Off };
            let how = if same { "stay on the card" } else { "go through memory" };
            eprintln!("video: the pictures {how}");
        }
        self.sharing == Sharing::On
    }

    /// Without a picture of the game, says what the console does while booting or compiling.
    fn notify(&mut self, screen: &mut Screen<'_>) {
        let stage = self.live.as_ref().map(Live::boot_stage).unwrap_or_default();
        let (made, making) = self.live.as_ref().map(Live::making).unwrap_or_default();
        if let Some((size, pixels)) = self.notice.look(&stage, made, making) {
            screen.pixels(size.0, size.1).copy_from_slice(pixels);
        }
    }

    /// The game has a new picture of this size, with its pixels when [`Notice::wants`] them.
    fn came(&mut self, width: u32, height: u32, pixels: Option<Vec<u8>>) {
        self.note_shown();
        self.shape = f64::from(width) / f64::from(height.max(1));
        self.notice.picture(pixels.map(|pixels| ((width, height), pixels)));
    }

    /// Shows the new picture, if there is one, from the renderer's own buffer.
    #[cfg(unix)]
    fn present_shared(&mut self, screen: &mut Screen<'_>) -> Result<(), String> {
        let live = self.live.as_ref().ok_or(OFF)?;
        let (made, making) = live.making();
        let wants = (made > 0 || making.is_some()) && self.notice.wants(made);
        let shared = live.shared(wants)?;
        if !shared.buffers.is_empty() {
            let buffers = shared.buffers.into_iter().map(|buffer| SharedBuffer {
                id: buffer.id,
                memory: buffer.memory,
                allocation: buffer.allocation,
                size: buffer.size,
                dedicated: true,
                ready: buffer.ready,
                released: buffer.released,
            });
            screen.share(buffers.collect())?;
        }
        let Some(picture) = shared.picture else {
            self.notify(screen);
            return Ok(());
        };
        let [width, height] = picture.size;
        self.came(width, height, shared.pixels.map(|frame| frame.rgba));
        screen.shared(SharedPicture {
            id: picture.id,
            size: (width, height),
            offset: 0,
            stride: picture.stride,
        })
    }

    /// Waits for any in-flight ABI 0.5 DMA-BUF ring frames and releases their slots back to the
    /// renderer.
    #[cfg(unix)]
    fn drain_dmabuf_in_flight(&mut self, screen: &mut Screen<'_>) {
        if !self.dmabuf_in_flight.is_empty() {
            if screen.accepts_dmabuf_ring() {
                screen.dmabuf_wait(0);
            }
            if let Some(live) = &self.live {
                for (id, _fd) in self.dmabuf_in_flight.drain(..) {
                    live.mark_dmabuf_released(id);
                }
            } else {
                self.dmabuf_in_flight.clear();
            }
        }
    }

    /// Disables DMA-BUF export for this session, draining any in-flight frames first.
    #[cfg(unix)]
    fn stop_dmabuf(&mut self, screen: &mut Screen<'_>) {
        self.drain_dmabuf_in_flight(screen);
        if let Some(live) = &self.live {
            live.disable_dmabuf();
        }
        self.dmabuf = DmabufMode::Off;
    }

    /// Shows the new picture, if there is one, through a zero-copy Linux DRM PRIME DMA-BUF.
    #[cfg(unix)]
    fn present_dmabuf(&mut self, screen: &mut Screen<'_>) -> Result<(), String> {
        let live = self.live.as_ref().ok_or(OFF)?;
        let (made, making) = live.making();
        let wants = (made > 0 || making.is_some()) && self.notice.wants(made);
        let dmabuf = live.dmabuf(wants)?;
        let Some(frame) = dmabuf.frame else {
            self.notify(screen);
            return Ok(());
        };
        let [width, height] = frame.size;
        let picture = DmabufPicture {
            fd: frame.fd.as_raw_fd(),
            size: (width, height),
            offset: frame.offset,
            stride: frame.stride,
            drm_format: DRM_FORMAT_ABGR8888,
            modifier: DRM_FORMAT_MOD_LINEAR,
        };
        if screen.accepts_dmabuf_ring() {
            if let Err(why) = screen.dmabuf_push(u64::from(frame.id), picture) {
                live.mark_dmabuf_released(frame.id);
                return Err(why);
            }
            self.dmabuf_in_flight.push_back((frame.id, frame.fd));
            while self.dmabuf_in_flight.len() > MAX_DMABUF_IN_FLIGHT {
                if let Some((done_id, _done_fd)) = self.dmabuf_in_flight.pop_front() {
                    screen.dmabuf_wait(u64::from(done_id));
                    live.mark_dmabuf_released(done_id);
                }
            }
        } else {
            let res = screen.dmabuf(picture);
            live.mark_dmabuf_released(frame.id);
            res?;
        }
        self.came(width, height, dmabuf.pixels.map(|p| p.rgba));
        Ok(())
    }
}

impl Console for Game {
    fn data(&self) -> Vec<u8> {
        let mut data = b"nx2 ".to_vec();
        data.extend(self.program_id.to_le_bytes());
        data
    }
    fn about(&self) -> (&'static str, String) {
        ("Version", format!("{}, {:016x}", self.version, self.program_id))
    }
    fn title(&self) -> Option<String> {
        (!self.name.is_empty()).then(|| self.name.clone())
    }
    fn pace(&self) -> Pace {
        Pace::Own
    }
    fn loading(&self) -> bool {
        !self.notice.has_picture()
    }
    fn run(&mut self, running: bool) {
        if let Some(live) = &self.live {
            live.run(running);
        }
    }
    fn turn_off(&mut self) {
        #[cfg(unix)]
        {
            if let Some(live) = &self.live {
                for (id, _fd) in self.dmabuf_in_flight.drain(..) {
                    live.mark_dmabuf_released(id);
                }
                live.disable_dmabuf();
            } else {
                self.dmabuf_in_flight.clear();
            }
        }
        // Wait for clean teardown so Vulkan VRAM and guest memory are freed before returning to
        // the host library or starting another game (the card has no room for two).
        if let Some(mut live) = self.live.take() {
            live.turn_off(Duration::from_secs(10));
        }
    }
    fn axes(&self) -> &'static [Axis] {
        &crate::AXES
    }
    fn plug(&mut self, player: usize, plugged: bool) {
        // The first player always has one, as a game waits for it.
        self.plugged[player] = plugged || player == 0;
    }
    fn step(&mut self, input: &[Input; PLAYERS]) -> Result<(), String> {
        let live = self.live.as_ref().ok_or(OFF)?;
        for (player, (input, plugged)) in input.iter().zip(self.plugged).enumerate() {
            let next = plugged.then(|| pad(input));
            if self.last_pads[player] != next {
                self.last_pads[player] = next;
                live.set_pad(player, next);
            }
        }
        live.ended().map_or(Ok(()), Err)
    }
    fn present(&mut self, screen: &mut Screen<'_>) -> Result<(), String> {
        #[cfg(unix)]
        if screen.accepts_dmabuf() {
            if self.dmabuf == DmabufMode::Unknown
                && let Some(live) = &self.live
                && live.has_renderer()
            {
                let supported = live.supports_dmabuf();
                self.dmabuf = if supported { DmabufMode::On } else { DmabufMode::Off };
                let how = if supported {
                    "streaming pictures stay on the card (DMA-BUF)"
                } else {
                    "DMA-BUF export unavailable; streaming pictures go through memory"
                };
                eprintln!("video: {how}");
            }
            if self.dmabuf == DmabufMode::On {
                match self.present_dmabuf(screen) {
                    Ok(()) => return Ok(()),
                    Err(why) => {
                        eprintln!("video: DMA-BUF unavailable, falling back: {why}");
                        self.stop_dmabuf(screen);
                    }
                }
            }
        } else if self.dmabuf == DmabufMode::On {
            self.drain_dmabuf_in_flight(screen);
            if let Some(live) = &self.live {
                live.disable_dmabuf();
            }
            self.dmabuf = DmabufMode::Unknown;
        }
        #[cfg(unix)]
        if self.shares(screen) {
            match self.present_shared(screen) {
                Ok(()) => return Ok(()),
                Err(why) => {
                    eprintln!("video: the pictures go through memory from now on: {why}");
                    self.sharing = Sharing::Off;
                }
            }
        }
        let live = self.live.as_ref().ok_or(OFF)?;
        if let Some(frame) = live.picture() {
            screen.pixels(frame.width, frame.height).copy_from_slice(&frame.rgba);
            let pixels = self.notice.wants(live.making().0).then_some(frame.rgba);
            self.came(frame.width, frame.height, pixels);
        } else {
            self.notify(screen);
        }
        Ok(())
    }
    fn square(&self) -> f64 {
        self.shape
    }
    fn sound_feed(&mut self, feed: SoundFeed) {
        *self.sound.0.lock().unwrap_or_else(PoisonError::into_inner) = Some(feed);
    }
    fn sound(&self) -> &[i16] {
        &[]
    }
    fn sound_rate(&self) -> f64 {
        48_000.0
    }
    fn frame_rate(&self) -> f64 {
        60.0
    }
    fn shows_setting(&self, setting: usize) -> bool {
        // Away from Native, a program that reads both the scale and the render area is not built, and its draws are left
        // out. Textures are BC3 on cards with less than 20 GiB, whatever is chosen.
        !matches!(setting, setting::RESOLUTION | setting::TEXTURE_COMPRESSION)
    }
    fn set(&mut self, setting: usize, value: i32) {
        let Some(live) = &self.live else { return };
        match setting {
            setting::DOCKED => live.set_docked(value != 0),
            setting::FPS_LIMIT => live.set_fps_limit(choice(&FPS_LIMITS, value)),
            setting::GPU_ACCURACY => live.set_gpu_accuracy(choice(&GpuAccuracy::ALL, value)),
            _ => {}
        }
    }
    fn save(&mut self) -> Result<Vec<u8>, String> {
        Err("nx2emu does not have save states yet".into())
    }
    fn load_state(&mut self, _state: &[u8]) -> Result<(), String> {
        Err("nx2emu does not have save states yet".into())
    }
    fn battery(&self) -> Option<&[u8]> {
        // Saved games are files in the data folder.
        None
    }
}

impl Drop for Game {
    fn drop(&mut self) {
        self.turn_off();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nx2_core::hid::buttons as bit;

    #[test]
    fn each_choice_of_a_setting_has_a_value_and_the_defaults_are_the_cores() {
        assert_eq!(settings(&[]), Settings::default());
        let choices = [
            (setting::RESOLUTION, Resolution::ALL.len()),
            (setting::FPS_LIMIT, FPS_LIMITS.len()),
            (setting::ANISOTROPY, Anisotropy::ALL.len()),
            (setting::TEXTURE_COMPRESSION, TextureCompression::ALL.len()),
            (setting::MEMORY_USE, MemoryUse::ALL.len()),
            (setting::GPU_ACCURACY, GpuAccuracy::ALL.len()),
        ];
        for (place, count) in choices {
            let setting = &crate::SETTINGS[place];
            assert_eq!(setting.values.names().map(|n| n.len()), Some(count), "{}", setting.name);
        }
        let [mut small, mut large] = [[0; 8], [0; 8]];
        (small[setting::FPS_LIMIT], large[setting::FPS_LIMIT]) = (1, 3);
        assert_eq!((settings(&small).fps_limit, settings(&large).fps_limit), (30, 60));
    }

    #[test]
    fn a_key_presses_the_button_of_its_name() {
        let names = [
            ("a", bit::A),
            ("b", bit::B),
            ("x", bit::X),
            ("y", bit::Y),
            ("left_stick", bit::LEFT_STICK),
            ("right_stick", bit::RIGHT_STICK),
            ("l", bit::L),
            ("r", bit::R),
            ("zl", bit::ZL),
            ("zr", bit::ZR),
            ("plus", bit::PLUS),
            ("minus", bit::MINUS),
            ("left", bit::LEFT),
            ("up", bit::UP),
            ("right", bit::RIGHT),
            ("down", bit::DOWN),
        ];
        assert_eq!(names.len(), crate::BUTTONS.len());
        for (place, button) in crate::BUTTONS.iter().enumerate() {
            let input = Input { buttons: 1 << place, axes: [1, 2, 3, 4], ..Input::default() };
            let pad = pad(&input);
            assert!(names.contains(&(button.name, pad.buttons)), "{}", button.name);
            assert_eq!((pad.left, pad.right), ([1, 2], [3, 4]));
        }
    }
}
