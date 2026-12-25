//! Decodes the movies of games: packets go in as they are in the game's file, and pictures come out in the order in which
//! they are shown. Which decoder does it is known here only.

#![forbid(unsafe_code)]

mod av1;
mod h264;
mod vp9;

/// A picture with 8 bits for each sample, and color at half the width and height.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Picture {
    /// Its width in pixels.
    pub width: u32,
    /// Its height in pixels.
    pub height: u32,
    /// Rows of `width` samples.
    pub luma: Vec<u8>,
    /// Rows of pairs, blue first. There is one for each two samples of a row, and an odd one has its own.
    pub color: Vec<u8>,
}

/// What turns the packets of a movie into pictures.
pub trait Decoder: Send {
    /// Decodes a packet, and gives the pictures that it shows: mostly one, and none for a hidden one. An error does not
    /// end the movie: the next packet can be a good one.
    fn decode(&mut self, packet: &[u8]) -> Result<Vec<Picture>, String>;
    /// Drains any buffered pictures at end of stream.
    fn drain(&mut self) -> Result<Vec<Picture>, String> {
        Ok(Vec::new())
    }
    /// Forgets what came before. The next packet begins a new movie or another place in it.
    fn reset(&mut self);
}

/// Fallback decoder for formats without a native decoder yet: emits full-frame NV12 neutral black
/// (`Y = 16`, `UV = 128`) sized to the stream so the image buffer never shows uninitialized zeros (green).
struct Blank {
    width: u32,
    height: u32,
}

impl Blank {
    fn new(width: u32, height: u32) -> Self {
        let width = if width == 0 { 1920 } else { width.clamp(16, 4096) };
        let height = if height == 0 { 1080 } else { height.clamp(16, 4096) };
        Self { width, height }
    }
}

impl Decoder for Blank {
    fn decode(&mut self, packet: &[u8]) -> Result<Vec<Picture>, String> {
        if packet.is_empty() {
            return Ok(Vec::new());
        }
        let w = self.width as usize;
        let h = self.height as usize;
        let cw = w.div_ceil(2);
        let ch = h.div_ceil(2);
        Ok(vec![Picture {
            width: self.width,
            height: self.height,
            luma: vec![16; w * h],
            color: vec![128; cw * 2 * ch],
        }])
    }
    fn reset(&mut self) {}
}

/// Makes a decoder for a format with a name such as `video/vp9` or `video/av1`, using `width` and `height` for any
/// fallback frame size when non-zero.
#[must_use]
pub fn decoder_for(format: &str, width: u32, height: u32) -> Option<Box<dyn Decoder>> {
    match format {
        "video/vp9" => Some(Box::new(vp9::Vp9::new())),
        "video/av1" => Some(Box::new(av1::Av1::new())),
        "video/avc" | "video/h264" => Some(Box::new(h264::H264::new())),
        "video/hevc" | "video/vp8" => Some(Box::new(Blank::new(width, height))),
        _ => None,
    }
}

/// Makes a decoder for a format with a name such as `video/vp9`, when there is one.
#[must_use]
pub fn decoder(format: &str) -> Option<Box<dyn Decoder>> {
    decoder_for(format, 0, 0)
}
