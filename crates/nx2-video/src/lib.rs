//! Decodes the movies of games: packets go in as they are in the game's file, and pictures come out in the order in which
//! they are shown. Which decoder does it is known here only.

#![forbid(unsafe_code)]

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
    /// Forgets what came before. The next packet begins a new movie or another place in it.
    fn reset(&mut self);
}

/// Placeholder decoder for formats not yet decoded (emits black frames so games continue past movies).
struct Blank;

impl Decoder for Blank {
    fn decode(&mut self, packet: &[u8]) -> Result<Vec<Picture>, String> {
        if packet.is_empty() {
            return Ok(Vec::new());
        }
        Ok(vec![Picture {
            width: 64,
            height: 64,
            luma: vec![16; 64 * 64],
            color: vec![128; 64 * 32],
        }])
    }
    fn reset(&mut self) {}
}

/// Makes a decoder for a format with a name such as `video/vp9`, when there is one.
#[must_use]
pub fn decoder(format: &str) -> Option<Box<dyn Decoder>> {
    match format {
        "video/vp9" => Some(Box::new(vp9::Vp9::new())),
        "video/av1" => Some(Box::new(Blank)),
        _ => None,
    }
}
