//! H.264 / AVC, by the `rusty_h264-decoder` crate.

use std::panic::{AssertUnwindSafe, catch_unwind};

use rusty_h264_decoder::Decoder as Inner;

use crate::{Decoder, Picture};

pub(crate) struct H264 {
    /// None after a panic, until the next reset.
    inner: Option<Inner>,
}

impl H264 {
    pub fn new() -> Self {
        Self { inner: Some(Inner::new()) }
    }

    fn guard<T>(&mut self, f: impl FnOnce(&mut Inner) -> T) -> Result<T, String> {
        let mut inner = self.inner.take().ok_or("the decoder stopped at an earlier packet")?;
        let guarded = catch_unwind(AssertUnwindSafe(|| (f(&mut inner), inner)));
        let (result, inner) = guarded.map_err(|_| "the decoder panicked, and stops here")?;
        self.inner = Some(inner);
        Ok(result)
    }
}

impl Decoder for H264 {
    fn decode(&mut self, packet: &[u8]) -> Result<Vec<Picture>, String> {
        if packet.is_empty() {
            return Err("empty H.264 packet".into());
        }
        let frame = self.guard(|inner| inner.decode(packet))?;
        let frame = frame.map_err(|why| format!("{why:?}"))?;
        Ok(frame
            .into_iter()
            .map(|frame| {
                let len = frame.u.len().min(frame.v.len());
                let mut color = vec![0u8; len * 2];
                crate::interleave_uv_row(&frame.u[..len], &frame.v[..len], &mut color);
                Picture {
                    width: frame.width as u32,
                    height: frame.height as u32,
                    luma: frame.y,
                    color,
                }
            })
            .collect())
    }

    fn drain(&mut self) -> Result<Vec<Picture>, String> {
        self.guard(|inner| {
            let mut out = Vec::new();
            while let Some(frame) = inner.flush() {
                let len = frame.u.len().min(frame.v.len());
                let mut color = vec![0u8; len * 2];
                crate::interleave_uv_row(&frame.u[..len], &frame.v[..len], &mut color);
                out.push(Picture {
                    width: frame.width as u32,
                    height: frame.height as u32,
                    luma: frame.y,
                    color,
                });
            }
            out
        })
    }

    fn reset(&mut self) {
        *self = Self::new();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_panic_ends_the_movie_until_a_reset() {
        let mut decoder = H264::new();
        assert_eq!(decoder.guard(|_| 1), Ok(1));
        assert!(decoder.guard(|_| -> () { panic!("made up") }).is_err());
        assert!(decoder.guard(|_| 1).is_err());
        assert!(decoder.decode(&[0, 0, 0, 1, 0x09]).is_err_and(|why| why.contains("earlier")));
        decoder.reset();
        assert_eq!(decoder.guard(|_| 1), Ok(1));
    }
}
