//! AV1, by the `rav1d` (`glycin-ng-rav1d`) crate.

use std::panic::{AssertUnwindSafe, catch_unwind};

use rav1d::{
    Decoder as Inner, Picture as RawPicture, PixelLayout, PlanarImageComponent, Rav1dError,
    Settings,
};

use crate::{Decoder, Picture};

/// The most samples allowed in one frame, matching VP9's highest level.
const MAX_LUMA_SAMPLES: u32 = 35_651_584;
/// Multi-threaded tile/row decode with single-frame delay so each temporal unit outputs promptly.
const THREADS: u32 = 4;

pub(crate) struct Av1 {
    /// None after a panic or open failure, until the next reset.
    inner: Option<Inner>,
}

impl Av1 {
    pub fn new() -> Self {
        let mut settings = Settings::new();
        settings.set_logging(false);
        settings.set_n_threads(THREADS);
        settings.set_max_frame_delay(1);
        settings.set_frame_size_limit(MAX_LUMA_SAMPLES);
        Self { inner: Inner::with_settings(&settings).ok() }
    }

    /// Calls `f`, turning any panic into an error and dropping the decoder until reset.
    fn guard<T>(&mut self, f: impl FnOnce(&mut Inner) -> T) -> Result<T, String> {
        let mut inner = self.inner.take().ok_or("the decoder stopped at an earlier packet")?;
        let guarded = catch_unwind(AssertUnwindSafe(|| (f(&mut inner), inner)));
        let (result, inner) = guarded.map_err(|_| "the decoder panicked, and stops here")?;
        self.inner = Some(inner);
        Ok(result)
    }

    fn collect_ready(inner: &mut Inner, out: &mut Vec<Picture>) -> Result<(), String> {
        loop {
            match inner.get_picture() {
                Ok(pic) => out.push(convert_picture(&pic)?),
                Err(Rav1dError::TryAgain) => return Ok(()),
                Err(err) => return Err(err.to_string()),
            }
        }
    }
}

impl Decoder for Av1 {
    fn decode(&mut self, packet: &[u8]) -> Result<Vec<Picture>, String> {
        if packet.is_empty() {
            return Err("empty AV1 packet".into());
        }
        self.guard(|inner| {
            let mut pictures = Vec::new();
            let mut pending = inner.send_data(packet.to_vec().into_boxed_slice(), None, None, None);
            let mut spins = 0u32;
            loop {
                match pending {
                    Ok(()) => {
                        Self::collect_ready(inner, &mut pictures)?;
                        return Ok(pictures);
                    }
                    Err(Rav1dError::TryAgain) => {
                        Self::collect_ready(inner, &mut pictures)?;
                        spins += 1;
                        if spins > 64 {
                            return Err("AV1 decoder did not consume packet".into());
                        }
                        pending = inner.send_pending_data();
                    }
                    Err(err) => return Err(err.to_string()),
                }
            }
        })?
    }

    fn drain(&mut self) -> Result<Vec<Picture>, String> {
        self.guard(|inner| {
            let mut pictures = Vec::new();
            Self::collect_ready(inner, &mut pictures)?;
            Ok(pictures)
        })?
    }

    fn reset(&mut self) {
        *self = Self::new();
    }
}

fn sample_u8(plane: &[u8], row_offset: usize, col: usize, shift: u32) -> u8 {
    if shift == 0 {
        plane[row_offset + col]
    } else {
        let at = row_offset + col * 2;
        let sample = u16::from_le_bytes([plane[at], plane[at + 1]]);
        (sample >> shift).min(255) as u8
    }
}

fn convert_picture(pic: &RawPicture) -> Result<Picture, String> {
    let width = pic.width();
    let height = pic.height();
    let bpc = pic.bit_depth();
    let shift: u32 = match bpc {
        8 => 0,
        10 => 2,
        12 => 4,
        other => return Err(format!("AV1 picture of unsupported bit depth {other}")),
    };
    let w = width as usize;
    let h = height as usize;
    let y_plane = pic.plane(PlanarImageComponent::Y);
    let y_stride = pic.stride(PlanarImageComponent::Y) as usize;
    let mut luma = Vec::with_capacity(w * h);
    if shift == 0 {
        for row in 0..h {
            let start = row * y_stride;
            luma.extend_from_slice(&y_plane[start..start + w]);
        }
    } else {
        for row in 0..h {
            let start = row * y_stride;
            for col in 0..w {
                luma.push(sample_u8(y_plane, start, col, shift));
            }
        }
    }

    let cw = w.div_ceil(2);
    let ch = h.div_ceil(2);
    let mut color = Vec::with_capacity(cw * 2 * ch);
    match pic.pixel_layout() {
        PixelLayout::I400 => {
            color.resize(cw * 2 * ch, 128);
        }
        PixelLayout::I420 => {
            let u_plane = pic.plane(PlanarImageComponent::U);
            let v_plane = pic.plane(PlanarImageComponent::V);
            let c_stride = pic.stride(PlanarImageComponent::U) as usize;
            if shift == 0 {
                for row in 0..ch {
                    let start = row * c_stride;
                    for col in 0..cw {
                        color.push(u_plane[start + col]);
                        color.push(v_plane[start + col]);
                    }
                }
            } else {
                for row in 0..ch {
                    let start = row * c_stride;
                    for col in 0..cw {
                        color.push(sample_u8(u_plane, start, col, shift));
                        color.push(sample_u8(v_plane, start, col, shift));
                    }
                }
            }
        }
        PixelLayout::I422 => {
            let u_plane = pic.plane(PlanarImageComponent::U);
            let v_plane = pic.plane(PlanarImageComponent::V);
            let c_stride = pic.stride(PlanarImageComponent::U) as usize;
            for row in 0..ch {
                let src_row = (row * 2).min(h.saturating_sub(1));
                let start = src_row * c_stride;
                for col in 0..cw {
                    color.push(sample_u8(u_plane, start, col, shift));
                    color.push(sample_u8(v_plane, start, col, shift));
                }
            }
        }
        PixelLayout::I444 => {
            let u_plane = pic.plane(PlanarImageComponent::U);
            let v_plane = pic.plane(PlanarImageComponent::V);
            let c_stride = pic.stride(PlanarImageComponent::U) as usize;
            for row in 0..ch {
                let src_row = (row * 2).min(h.saturating_sub(1));
                let start = src_row * c_stride;
                for col in 0..cw {
                    let src_col = (col * 2).min(w.saturating_sub(1));
                    color.push(sample_u8(u_plane, start, src_col, shift));
                    color.push(sample_u8(v_plane, start, src_col, shift));
                }
            }
        }
    }

    Ok(Picture { width, height, luma, color })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_panic_ends_the_movie_until_a_reset() {
        let mut decoder = Av1::new();
        assert_eq!(decoder.guard(|_| 1), Ok(1));
        assert!(decoder.guard(|_| -> () { panic!("made up") }).is_err());
        assert!(decoder.guard(|_| 1).is_err());
        assert!(decoder.decode(&[0x12, 0x00]).is_err_and(|why| why.contains("earlier")));
        decoder.reset();
        assert_eq!(decoder.guard(|_| 1), Ok(1));
    }
}
