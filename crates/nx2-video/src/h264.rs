//! H.264 / AVC, by the `rusty_h264-decoder` crate, with Annex-B / AVCC / length-prefixed NALU
//! conversion matching Lichii's `video_core/host1x/h264_packet.h` and `nx2_gsv.h`.

use std::panic::{AssertUnwindSafe, catch_unwind};

use rusty_h264_decoder::Decoder as Inner;

use crate::{Decoder, PendingPts, Picture};

/// Checks whether a buffer looks like an H.264 bitstream: Annex-B start code, `avcC` decoder
/// configuration record, or 4-byte big-endian length-prefixed NALU sequence.
pub(crate) fn is_h264_stream(data: &[u8]) -> bool {
    if is_annex_b(data) {
        return true;
    }
    if is_avcc_record(data) {
        return true;
    }
    is_length_prefixed(data, 4)
}

fn is_annex_b(data: &[u8]) -> bool {
    data.starts_with(&[0, 0, 1]) || data.starts_with(&[0, 0, 0, 1])
}

/// Checks for an ISO/IEC 14496-15 `avcC` configuration record (`version == 1`, `lengthSizeMinusOne`
/// reserved top 6 bits all 1, `numOfSequenceParameterSets` reserved top 3 bits all 1).
fn is_avcc_record(data: &[u8]) -> bool {
    if data.len() < 7 || data[0] != 1 {
        return false;
    }
    if (data[4] & 0xfc) != 0xfc || (data[5] & 0xe0) != 0xe0 {
        return false;
    }
    let sps_count = usize::from(data[5] & 0x1f);
    if sps_count == 0 {
        return false;
    }
    let mut pos = 6usize;
    for _ in 0..sps_count {
        if pos + 2 > data.len() {
            return false;
        }
        let len = usize::from(u16::from_be_bytes([data[pos], data[pos + 1]]));
        pos += 2;
        if len == 0 || pos + len > data.len() {
            return false;
        }
        if (data[pos] & 0x1f) != 7 {
            return false;
        }
        pos += len;
    }
    if pos >= data.len() {
        return false;
    }
    let pps_count = usize::from(data[pos]);
    pos += 1;
    for _ in 0..pps_count {
        if pos + 2 > data.len() {
            return false;
        }
        let len = usize::from(u16::from_be_bytes([data[pos], data[pos + 1]]));
        pos += 2;
        if len == 0 || pos + len > data.len() {
            return false;
        }
        pos += len;
    }
    pos <= data.len()
}

fn read_nal_length(data: &[u8], pos: usize, nal_len_size: usize) -> Option<usize> {
    let slice = data.get(pos..pos + nal_len_size)?;
    let mut val = 0usize;
    for &b in slice {
        val = (val << 8) | usize::from(b);
    }
    Some(val)
}

fn is_length_prefixed(data: &[u8], nal_len_size: usize) -> bool {
    if !(1..=4).contains(&nal_len_size) || data.len() <= nal_len_size {
        return false;
    }
    let mut pos = 0usize;
    let mut nalus = 0usize;
    while pos < data.len() {
        let Some(len) = read_nal_length(data, pos, nal_len_size) else {
            return false;
        };
        pos += nal_len_size;
        if len == 0 || pos + len > data.len() {
            return false;
        }
        let header = data[pos];
        let nal_type = header & 0x1f;
        // Forbidden zero bit must be 0, and NAL unit type must be in standard range 1..=23.
        if (header & 0x80) != 0 || !(1..=23).contains(&nal_type) {
            return false;
        }
        pos += len;
        nalus += 1;
    }
    nalus > 0 && pos == data.len()
}

/// Converts `avcC` records and MP4 length-prefixed NALUs into Annex-B byte streams.
#[derive(Default)]
struct PacketConverter {
    nal_length_size: Option<usize>,
    extradata_annex_b: Vec<u8>,
    extradata_sent: bool,
}

impl PacketConverter {
    fn convert<'a>(&mut self, packet: &'a [u8], scratch: &'a mut Vec<u8>) -> &'a [u8] {
        scratch.clear();
        if is_avcc_record(packet) {
            self.nal_length_size = Some(usize::from(packet[4] & 0x03) + 1);
            self.extradata_annex_b.clear();
            let sps_count = usize::from(packet[5] & 0x1f);
            let mut pos = 6usize;
            for _ in 0..sps_count {
                let len = usize::from(u16::from_be_bytes([packet[pos], packet[pos + 1]]));
                pos += 2;
                self.extradata_annex_b.extend_from_slice(&[0, 0, 0, 1]);
                self.extradata_annex_b.extend_from_slice(&packet[pos..pos + len]);
                pos += len;
            }
            if pos < packet.len() {
                let pps_count = usize::from(packet[pos]);
                pos += 1;
                for _ in 0..pps_count {
                    if pos + 2 > packet.len() {
                        break;
                    }
                    let len = usize::from(u16::from_be_bytes([packet[pos], packet[pos + 1]]));
                    pos += 2;
                    if pos + len > packet.len() {
                        break;
                    }
                    self.extradata_annex_b.extend_from_slice(&[0, 0, 0, 1]);
                    self.extradata_annex_b.extend_from_slice(&packet[pos..pos + len]);
                    pos += len;
                }
            }
            self.extradata_sent = true;
            scratch.extend_from_slice(&self.extradata_annex_b);
            return scratch.as_slice();
        }
        if is_annex_b(packet) {
            return packet;
        }
        let nal_len_size = self.nal_length_size.unwrap_or(4);
        if !is_length_prefixed(packet, nal_len_size) {
            return packet;
        }
        if !self.extradata_sent && !self.extradata_annex_b.is_empty() {
            scratch.extend_from_slice(&self.extradata_annex_b);
            self.extradata_sent = true;
        }
        let mut pos = 0usize;
        while pos < packet.len() {
            let Some(len) = read_nal_length(packet, pos, nal_len_size) else {
                break;
            };
            pos += nal_len_size;
            if pos + len > packet.len() {
                break;
            }
            scratch.extend_from_slice(&[0, 0, 0, 1]);
            scratch.extend_from_slice(&packet[pos..pos + len]);
            pos += len;
        }
        scratch.as_slice()
    }

    fn reset(&mut self) {
        self.extradata_sent = false;
    }
}

pub(crate) struct H264 {
    /// None after a panic, until the next reset.
    inner: Option<Inner>,
    converter: PacketConverter,
    pending_pts: PendingPts,
}

impl H264 {
    pub fn new() -> Self {
        Self {
            inner: Some(Inner::new()),
            converter: PacketConverter::default(),
            pending_pts: PendingPts::default(),
        }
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
        let mut scratch = Vec::new();
        let converted = self.converter.convert(packet, &mut scratch);
        if converted.is_empty() {
            return Ok(Vec::new());
        }
        let frame = self.guard(|inner| inner.decode(converted))?;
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
                    pts: None,
                }
            })
            .collect())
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
        let mut out = self.guard(|inner| {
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
                    pts: None,
                });
            }
            out
        })?;
        for pic in &mut out {
            pic.pts = self.pending_pts.pop_min();
        }
        Ok(out)
    }

    fn reset(&mut self) {
        self.converter.reset();
        self.pending_pts.clear();
        self.inner = Some(Inner::new());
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

    #[test]
    fn detects_and_converts_avcc_and_length_prefixed_streams() {
        let avcc = [
            0x01, 0x64, 0x00, 0x1f, 0xff, 0xe1, 0x00, 0x04, 0x67, 0x64, 0x00, 0x1f, 0x01, 0x00,
            0x02, 0x68, 0xee,
        ];
        assert!(is_h264_stream(&avcc));
        let mut conv = PacketConverter::default();
        let mut scratch = Vec::new();
        assert_eq!(
            conv.convert(&avcc, &mut scratch),
            &[0, 0, 0, 1, 0x67, 0x64, 0x00, 0x1f, 0, 0, 0, 1, 0x68, 0xee]
        );
        let mp4 = [0x00, 0x00, 0x00, 0x03, 0x65, 0x88, 0x84];
        assert!(is_h264_stream(&mp4));
        assert_eq!(conv.convert(&mp4, &mut scratch), &[0, 0, 0, 1, 0x65, 0x88, 0x84]);
    }
}
