//! Headless Switch 2 live session driver over `nx2-core`.
//!
//! Opens `.nx` / `.nup` files strictly read-only, runs `nx2_core::Live` on the
//! fastest host CPU backend with Vulkan rendering, tracks audio peak amplitude,
//! converts presented RGBA frames to 32x24 [`Print`] fingerprints and baseline
//! JPEGs, and maps controller button names onto [`nx2_core::hid::Pad`].

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU16, Ordering};
use std::time::Duration;

use forge_lab::picture::Print;
use jpeg_encoder::{ColorType, Encoder, SamplingFactor};
use nx2_core::{Card, Live, Settings, SoundOut, Start, hid};

use crate::identify::TitleIdentity;

/// Downsampled fingerprint dimensions matching `forge-sweep`.
const PRINT_WIDTH: usize = 32;
const PRINT_HEIGHT: usize = 24;

/// Default JPEG quality matching `forge-sweep`.
pub(crate) const JPEG_QUALITY: u8 = 80;

/// Silent audio sink that records the peak sample amplitude observed across a run.
#[derive(Default)]
pub(crate) struct PeakSoundOut {
    peak: AtomicU16,
}

impl PeakSoundOut {
    /// Highest absolute sample amplitude seen so far.
    pub(crate) fn peak(&self) -> u16 {
        self.peak.load(Ordering::Relaxed)
    }
}

impl SoundOut for PeakSoundOut {
    fn push(&self, samples: &[i16]) {
        let mut best = self.peak.load(Ordering::Relaxed);
        for &sample in samples {
            let mag = sample.unsigned_abs();
            if mag > best {
                best = mag;
            }
        }
        self.peak.fetch_max(best, Ordering::Relaxed);
    }

    fn queued(&self) -> usize {
        // Report a comfortable non-empty queue so audio pacing runs on the console clock.
        48_000
    }

    fn period(&self) -> usize {
        512
    }
}

/// Maps a canonical Switch 2 button name (or common alias) to its bit in [`hid::buttons`].
pub(crate) fn button_bit(name: &str) -> Option<u32> {
    use hid::buttons as b;
    match name.to_ascii_lowercase().as_str() {
        "a" => Some(b::A),
        "b" => Some(b::B),
        "x" => Some(b::X),
        "y" => Some(b::Y),
        "left_stick" | "l3" => Some(b::LEFT_STICK),
        "right_stick" | "r3" => Some(b::RIGHT_STICK),
        "l" | "l1" => Some(b::L),
        "r" | "r1" => Some(b::R),
        "zl" | "l2" => Some(b::ZL),
        "zr" | "r2" => Some(b::ZR),
        "plus" | "start" => Some(b::PLUS),
        "minus" | "select" => Some(b::MINUS),
        "left" => Some(b::LEFT),
        "up" => Some(b::UP),
        "right" => Some(b::RIGHT),
        "down" => Some(b::DOWN),
        _ => None,
    }
}

/// Builds a [`hid::Pad`] with the named buttons pressed.
pub(crate) fn pad_for_buttons(names: &[String]) -> Result<hid::Pad, String> {
    let mut pad = hid::Pad::default();
    for name in names {
        let Some(bit) = button_bit(name) else {
            return Err(format!("unknown Switch 2 button '{name}'"));
        };
        pad.buttons |= bit;
    }
    Ok(pad)
}

/// Downsamples an RGBA8888 picture into a 32x24 [`Print`].
pub(crate) fn print_of_rgba(width: usize, height: usize, rgba: &[u8]) -> Option<Print> {
    if width < PRINT_WIDTH || height < PRINT_HEIGHT || rgba.len() != width * height * 4 {
        return None;
    }
    let mut small = Vec::with_capacity(PRINT_WIDTH * PRINT_HEIGHT * 4);
    for cell in 0..PRINT_WIDTH * PRINT_HEIGHT {
        let (col, row) = (cell % PRINT_WIDTH, cell / PRINT_WIDTH);
        let x_range = col * width / PRINT_WIDTH..(col + 1) * width / PRINT_WIDTH;
        let y_range = row * height / PRINT_HEIGHT..(row + 1) * height / PRINT_HEIGHT;
        let count = x_range.len() * y_range.len();
        let mut sum = [0usize; 3];
        for y in y_range {
            for x in x_range.clone() {
                let off = (y * width + x) * 4;
                sum[0] += usize::from(rgba[off]);
                sum[1] += usize::from(rgba[off + 1]);
                sum[2] += usize::from(rgba[off + 2]);
            }
        }
        small.push((sum[0] / count) as u8);
        small.push((sum[1] / count) as u8);
        small.push((sum[2] / count) as u8);
        small.push(0xFF);
    }
    Print::from_rgba(PRINT_WIDTH as u32, PRINT_HEIGHT as u32, &small)
}

/// Encodes an RGBA8888 frame buffer as a baseline RGB JPEG.
pub(crate) fn encode_jpeg_rgba(
    width: usize,
    height: usize,
    rgba: &[u8],
    quality: u8,
) -> Result<Vec<u8>, String> {
    let expected = width.saturating_mul(height).saturating_mul(4);
    if expected == 0 || rgba.len() != expected {
        return Err("picture dimensions do not match RGBA buffer".into());
    }
    let w = u16::try_from(width).map_err(|e| e.to_string())?;
    let h = u16::try_from(height).map_err(|e| e.to_string())?;
    let mut rgb = Vec::with_capacity(width * height * 3);
    for px in rgba.as_chunks::<4>().0 {
        rgb.extend_from_slice(&px[..3]);
    }
    let mut data = Vec::new();
    let mut encoder = Encoder::new(&mut data, quality);
    encoder.set_sampling_factor(SamplingFactor::R_4_4_4);
    encoder.encode(&rgb, w, h, ColorType::Rgb).map_err(|e| e.to_string())?;
    Ok(data)
}

/// A live headless Switch 2 session running one title.
pub(crate) struct Nx2Session {
    live: Live,
    #[cfg(unix)]
    pub identity: TitleIdentity,
    sound: Arc<PeakSoundOut>,
    last_rgba: Vec<u8>,
    last_size: (usize, usize),
    frames_seen: u64,
}

impl Nx2Session {
    /// Opens `path` read-only and starts a paused `nx2_core::Live` session.
    pub(crate) fn open(
        path: &Path,
        identity: TitleIdentity,
        saves: PathBuf,
        cache: Option<PathBuf>,
    ) -> Result<Self, String> {
        let title = nx2_core::open(path).map_err(|why| why.to_string())?;
        let sound = Arc::<PeakSoundOut>::default();
        let live = Live::start(
            &title,
            Start {
                saves,
                card: Card { cache, ..Card::default() },
                settings: Settings::default(),
                sound: sound.clone(),
                times: None,
                on_picture: Arc::new(|| {}),
            },
        )?;
        live.pads().set(0, Some(hid::Pad::default()));
        #[cfg(not(unix))]
        let _ = identity;
        Ok(Self {
            live,
            #[cfg(unix)]
            identity,
            sound,
            last_rgba: Vec::new(),
            last_size: (0, 0),
            frames_seen: 0,
        })
    }

    /// Resumes (`true`) or pauses (`false`) the live emulation threads.
    pub(crate) fn set_running(&self, running: bool) {
        self.live.run(running);
    }

    /// Sets player 0 buttons to `names`.
    pub(crate) fn set_buttons(&self, names: &[String]) -> Result<(), String> {
        let pad = pad_for_buttons(names)?;
        self.live.pads().set(0, Some(pad));
        Ok(())
    }

    /// Releases all player 0 buttons.
    pub(crate) fn clear_buttons(&self) {
        self.live.pads().set(0, Some(hid::Pad::default()));
    }

    /// Polls for a newly presented frame and updates the cached framebuffer.
    /// Returns `true` when a new frame was captured.
    pub(crate) fn poll_picture(&mut self) -> bool {
        let Some(frame) = self.live.picture() else {
            return false;
        };
        self.last_size = (frame.width as usize, frame.height as usize);
        self.last_rgba = frame.rgba;
        self.frames_seen += 1;
        true
    }

    /// Returns the terminal error string if the console stopped.
    pub(crate) fn ended(&self) -> Option<String> {
        self.live.ended()
    }

    /// Peak audio sample amplitude observed so far.
    pub(crate) fn audio_peak(&self) -> u16 {
        self.sound.peak()
    }

    /// Number of presented frames captured so far.
    #[cfg(unix)]
    pub(crate) fn frames_seen(&self) -> u64 {
        self.frames_seen
    }

    /// Computes a 32x24 [`Print`] of the most recently captured frame, if any.
    pub(crate) fn print(&self) -> Option<Print> {
        let (w, h) = self.last_size;
        print_of_rgba(w, h, &self.last_rgba)
    }

    /// Encodes the most recently captured frame as a JPEG.
    pub(crate) fn encode_jpeg(&self, quality: u8) -> Result<Vec<u8>, String> {
        let (w, h) = self.last_size;
        encode_jpeg_rgba(w, h, &self.last_rgba, quality)
    }

    /// Gracefully turns off the live console threads.
    pub(crate) fn turn_off(&mut self) {
        self.live.turn_off(Duration::from_secs(5));
    }
}
