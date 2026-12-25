//! VP9, by the `vp9dec` crate.

use std::panic::{AssertUnwindSafe, catch_unwind};

use vp9dec::{Decoder as Inner, DecoderLimits, Frame, PlaneData};

use crate::{Decoder, Picture};

/// The most that a picture has at VP9's highest level. The size is from the stream, and memory is taken for it.
const LIMITS: DecoderLimits =
    DecoderLimits { max_luma_samples: 35_651_584, max_width: 16_384, max_height: 16_384 };

pub(crate) struct Vp9 {
    /// None after it panicked, until the next reset: nothing says what state it is in.
    inner: Option<Inner>,
}

impl Vp9 {
    pub fn new() -> Self {
        Self { inner: Some(Inner::with_limits(LIMITS)) }
    }

    /// Calls `f`, whose panic is an error here. A decoder that panicked is dropped, and nothing else is shared with `f`.
    fn guard<T>(&mut self, f: impl FnOnce(&mut Inner) -> T) -> Result<T, String> {
        let mut inner = self.inner.take().ok_or("the decoder stopped at an earlier packet")?;
        let guarded = catch_unwind(AssertUnwindSafe(|| (f(&mut inner), inner)));
        let (result, inner) = guarded.map_err(|_| "the decoder panicked, and stops here")?;
        self.inner = Some(inner);
        Ok(result)
    }
}

impl Decoder for Vp9 {
    fn decode(&mut self, packet: &[u8]) -> Result<Vec<Picture>, String> {
        let frames = self.guard(|inner| inner.decode_frame(packet))?;
        let frames = frames.map_err(|why| why.to_string())?;
        frames.into_iter().filter_map(|decoded| decoded.frame).map(picture).collect()
    }

    fn reset(&mut self) {
        *self = Self::new();
    }
}

fn picture(frame: Frame) -> Result<Picture, String> {
    let (PlaneData::U8(luma), PlaneData::U8(blue), PlaneData::U8(red), 1, 1) =
        (frame.y, frame.u, frame.v, frame.subsampling_x, frame.subsampling_y)
    else {
        return Err(format!(
            "pictures of {} bits, with color at 1/{} and 1/{}",
            frame.bit_depth,
            1 << frame.subsampling_x,
            1 << frame.subsampling_y
        ));
    };
    let len = blue.len().min(red.len());
    let mut color = vec![0u8; len * 2];
    crate::interleave_uv_row(&blue[..len], &red[..len], &mut color);
    Ok(Picture { width: frame.width, height: frame.height, luma, color, pts: None })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_panic_ends_the_movie_until_a_reset() {
        let mut decoder = Vp9::new();
        assert_eq!(decoder.guard(|_| 1), Ok(1));
        assert!(decoder.guard(|_| -> () { panic!("made up") }).is_err());
        assert!(decoder.guard(|_| 1).is_err());
        assert!(decoder.decode(&[]).is_err_and(|why| why.contains("earlier")));
        decoder.reset();
        assert_eq!(decoder.guard(|_| 1), Ok(1));
    }
}
