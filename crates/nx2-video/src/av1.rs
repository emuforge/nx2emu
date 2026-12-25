//! AV1, by the `rav1d` (`glycin-ng-rav1d`) crate.

use std::panic::{AssertUnwindSafe, catch_unwind};

use rav1d::{
    Decoder as Inner, Picture as RawPicture, PixelLayout, PlanarImageComponent, Rav1dError,
    Settings,
};

use crate::{Decoder, PendingPts, Picture, interleave_uv_row};

/// The most samples allowed in one frame, matching VP9's highest level.
const MAX_LUMA_SAMPLES: u32 = 35_651_584;
/// Upper bound on worker threads to avoid cross-CCD lock contention and oversubscribing guest cores.
const MAX_THREADS: u32 = 6;
/// Frame-level thread pipeline depth so multiple frames decode concurrently without stalling.
const MAX_FRAME_DELAY: u32 = 4;

pub(crate) struct Av1 {
    /// None after a panic or open failure, until the next reset.
    inner: Option<Inner>,
    pending_pts: PendingPts,
}

impl Av1 {
    pub fn new() -> Self {
        let threads = std::thread::available_parallelism()
            .map(|n| (n.get() as u32).clamp(1, MAX_THREADS))
            .unwrap_or(4);
        let mut settings = Settings::new();
        settings.set_logging(false);
        settings.set_n_threads(threads);
        settings.set_max_frame_delay(threads.min(MAX_FRAME_DELAY));
        settings.set_frame_size_limit(MAX_LUMA_SAMPLES);
        Self { inner: Inner::with_settings(&settings).ok(), pending_pts: PendingPts::default() }
    }

    /// Calls `f`, turning any panic into an error and dropping the decoder until reset.
    fn guard<T>(&mut self, f: impl FnOnce(&mut Inner) -> T) -> Result<T, String> {
        let mut inner = self.inner.take().ok_or("the decoder stopped at an earlier packet")?;
        let guarded = catch_unwind(AssertUnwindSafe(|| (f(&mut inner), inner)));
        let (result, inner) = guarded.map_err(|_| "the decoder panicked, and stops here")?;
        self.inner = Some(inner);
        Ok(result)
    }

    /// Pulls at most one ready picture without forcing `rav1d` into frame-pipeline drain mode.
    fn take_one(inner: &mut Inner, out: &mut Vec<Picture>) -> Result<(), String> {
        match inner.get_picture() {
            Ok(pic) => {
                out.push(convert_picture(&pic)?);
                Ok(())
            }
            Err(Rav1dError::TryAgain) => Ok(()),
            Err(err) => Err(err.to_string()),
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
                        Self::take_one(inner, &mut pictures)?;
                        return Ok(pictures);
                    }
                    Err(Rav1dError::TryAgain) => {
                        Self::take_one(inner, &mut pictures)?;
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

    fn decode_with_pts(&mut self, packet: &[u8], pts: u64) -> Result<Vec<Picture>, String> {
        self.pending_pts.push(pts);
        let mut pics = self.decode(packet)?;
        for pic in &mut pics {
            pic.pts = self.pending_pts.pop_min().or(Some(pts));
        }
        Ok(pics)
    }

    fn drain(&mut self) -> Result<Vec<Picture>, String> {
        let mut pictures = self.guard(|inner| {
            let mut pictures = Vec::new();
            // If `send_data` cleared rav1d's internal drain flag, the first `get_picture` sets
            // it and may return `TryAgain`; a second call then enters drain mode for delayed frames.
            let mut saw_try_again = false;
            loop {
                match inner.get_picture() {
                    Ok(pic) => {
                        pictures.push(convert_picture(&pic)?);
                        saw_try_again = false;
                    }
                    Err(Rav1dError::TryAgain) => {
                        if saw_try_again {
                            return Ok(pictures);
                        }
                        saw_try_again = true;
                    }
                    Err(err) => return Err(err.to_string()),
                }
            }
        })??;
        for pic in &mut pictures {
            pic.pts = self.pending_pts.pop_min();
        }
        Ok(pictures)
    }

    fn reset(&mut self) {
        self.pending_pts.clear();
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
        if y_stride == w {
            luma.extend_from_slice(&y_plane[..w * h]);
        } else {
            for row in 0..h {
                let start = row * y_stride;
                luma.extend_from_slice(&y_plane[start..start + w]);
            }
        }
    } else {
        luma.resize(w * h, 0);
        for (row, dst) in luma.chunks_exact_mut(w).enumerate() {
            let start = row * y_stride;
            let src = &y_plane[start..start + w * 2];
            for (d, pair) in dst.iter_mut().zip(src.as_chunks::<2>().0) {
                let sample = u16::from_le_bytes(*pair);
                *d = (sample >> shift).min(255) as u8;
            }
        }
    }

    let cw = w.div_ceil(2);
    let ch = h.div_ceil(2);
    let color = match pic.pixel_layout() {
        PixelLayout::I400 => vec![128u8; cw * 2 * ch],
        PixelLayout::I420 => {
            let u_plane = pic.plane(PlanarImageComponent::U);
            let v_plane = pic.plane(PlanarImageComponent::V);
            let c_stride = pic.stride(PlanarImageComponent::U) as usize;
            let mut color = vec![0u8; cw * 2 * ch];
            if shift == 0 {
                for (row, dst) in color.chunks_exact_mut(cw * 2).enumerate() {
                    let start = row * c_stride;
                    interleave_uv_row(
                        &u_plane[start..start + cw],
                        &v_plane[start..start + cw],
                        dst,
                    );
                }
            } else {
                for (row, dst) in color.chunks_exact_mut(cw * 2).enumerate() {
                    let start = row * c_stride;
                    let u_src = &u_plane[start..start + cw * 2];
                    let v_src = &v_plane[start..start + cw * 2];
                    for ((d, up), vp) in dst
                        .as_chunks_mut::<2>()
                        .0
                        .iter_mut()
                        .zip(u_src.as_chunks::<2>().0)
                        .zip(v_src.as_chunks::<2>().0)
                    {
                        d[0] = (u16::from_le_bytes(*up) >> shift).min(255) as u8;
                        d[1] = (u16::from_le_bytes(*vp) >> shift).min(255) as u8;
                    }
                }
            }
            color
        }
        PixelLayout::I422 => {
            let u_plane = pic.plane(PlanarImageComponent::U);
            let v_plane = pic.plane(PlanarImageComponent::V);
            let c_stride = pic.stride(PlanarImageComponent::U) as usize;
            let mut color = vec![0u8; cw * 2 * ch];
            if shift == 0 {
                for (row, dst) in color.chunks_exact_mut(cw * 2).enumerate() {
                    let src_row = (row * 2).min(h.saturating_sub(1));
                    let start = src_row * c_stride;
                    interleave_uv_row(
                        &u_plane[start..start + cw],
                        &v_plane[start..start + cw],
                        dst,
                    );
                }
            } else {
                for (row, dst) in color.chunks_exact_mut(cw * 2).enumerate() {
                    let src_row = (row * 2).min(h.saturating_sub(1));
                    let start = src_row * c_stride;
                    for (col, d) in dst.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                        d[0] = sample_u8(u_plane, start, col, shift);
                        d[1] = sample_u8(v_plane, start, col, shift);
                    }
                }
            }
            color
        }
        PixelLayout::I444 => {
            let u_plane = pic.plane(PlanarImageComponent::U);
            let v_plane = pic.plane(PlanarImageComponent::V);
            let c_stride = pic.stride(PlanarImageComponent::U) as usize;
            let mut color = vec![0u8; cw * 2 * ch];
            for (row, dst) in color.chunks_exact_mut(cw * 2).enumerate() {
                let src_row = (row * 2).min(h.saturating_sub(1));
                let start = src_row * c_stride;
                for (col, d) in dst.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                    let src_col = (col * 2).min(w.saturating_sub(1));
                    d[0] = sample_u8(u_plane, start, src_col, shift);
                    d[1] = sample_u8(v_plane, start, src_col, shift);
                }
            }
            color
        }
    };

    Ok(Picture { width, height, luma, color, pts: None })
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

    #[test]
    fn interleave_uv_row_matches_scalar_across_aligned_and_odd_widths() {
        for len in [0, 1, 15, 16, 17, 31, 32, 33, 49] {
            let u: Vec<u8> = (0..len).map(|i| (i * 3 + 1) as u8).collect();
            let v: Vec<u8> = (0..len).map(|i| (i * 5 + 2) as u8).collect();
            let mut got = vec![0u8; len * 2];
            interleave_uv_row(&u, &v, &mut got);
            let expected: Vec<u8> = u.iter().zip(&v).flat_map(|(&a, &b)| [a, b]).collect();
            assert_eq!(got, expected, "width {len}");
        }
    }
}
