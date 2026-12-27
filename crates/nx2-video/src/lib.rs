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
    /// Presentation timestamp in microseconds when tracked across delayed/reordered frames.
    pub pts: Option<u64>,
}

/// Ordered multiset of pending presentation timestamps for codecs with frame-pipeline delay or
/// B-frame reordering (matching upstream `nx2_video_decoder.cpp` `m_pending_pts`).
#[derive(Default)]
pub(crate) struct PendingPts {
    counts: std::collections::BTreeMap<u64, usize>,
    total: usize,
}

impl PendingPts {
    const MAX: usize = 32;

    pub fn push(&mut self, pts: u64) {
        if self.total >= Self::MAX {
            let _ = self.pop_min();
        }
        *self.counts.entry(pts).or_insert(0) += 1;
        self.total += 1;
    }

    pub fn pop_min(&mut self) -> Option<u64> {
        let (&pts, count) = self.counts.iter_mut().next()?;
        if *count <= 1 {
            self.counts.remove(&pts);
        } else {
            *count -= 1;
        }
        self.total = self.total.saturating_sub(1);
        Some(pts)
    }

    pub fn clear(&mut self) {
        self.counts.clear();
        self.total = 0;
    }
}

/// What turns the packets of a movie into pictures.
pub trait Decoder: Send {
    /// Decodes a packet, and gives the pictures that it shows: mostly one, and none for a hidden one. An error does not
    /// end the movie: the next packet can be a good one.
    fn decode(&mut self, packet: &[u8]) -> Result<Vec<Picture>, String>;
    /// Decodes a packet with its presentation timestamp in microseconds, assigning display-order
    /// timestamps on any emitted pictures when the codec buffers or reorders frames.
    fn decode_with_pts(&mut self, packet: &[u8], pts: u64) -> Result<Vec<Picture>, String> {
        let mut pics = self.decode(packet)?;
        for pic in &mut pics {
            if pic.pts.is_none() {
                pic.pts = Some(pts);
            }
        }
        Ok(pics)
    }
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
            pts: None,
        }])
    }
    fn reset(&mut self) {}
}

/// Converts an NV12 [`Picture`] into packed 8-bit RGBA (or BGRA when `bgra` is true) for the
/// top-left `width x height` region, using limited-range BT.601 YUV conversion.
#[must_use]
pub fn nv12_to_rgba(picture: &Picture, width: u32, height: u32, bgra: bool) -> Vec<u8> {
    let w = (width.min(picture.width)) as usize;
    let h = (height.min(picture.height)) as usize;
    let src_w = picture.width as usize;
    let uv_stride = src_w.next_multiple_of(2);
    let mut out = vec![0u8; w * h * 4];
    for y in 0..h {
        let y_row = y * src_w;
        let uv_row = (y / 2) * uv_stride;
        let dst_row = y * w * 4;
        for x in 0..w {
            let luma = i32::from(picture.luma.get(y_row + x).copied().unwrap_or(16));
            let uv_idx = uv_row + (x & !1);
            let cb = i32::from(picture.color.get(uv_idx).copied().unwrap_or(128)) - 128;
            let cr = i32::from(picture.color.get(uv_idx + 1).copied().unwrap_or(128)) - 128;
            let c = (luma - 16).max(0) * 298;
            let r = ((c + 409 * cr + 128) >> 8).clamp(0, 255) as u8;
            let g = ((c - 100 * cb - 208 * cr + 128) >> 8).clamp(0, 255) as u8;
            let b = ((c + 516 * cb + 128) >> 8).clamp(0, 255) as u8;
            let d = dst_row + x * 4;
            if bgra {
                out[d] = b;
                out[d + 1] = g;
                out[d + 2] = r;
            } else {
                out[d] = r;
                out[d + 1] = g;
                out[d + 2] = b;
            }
            out[d + 3] = 255;
        }
    }
    out
}

/// Checks whether `data` starts with an H.264 Annex-B start code, an `avcC` configuration record,
/// or a valid MP4 4-byte length-prefixed NALU stream (matching upstream `IsH264Stream`).
#[must_use]
pub fn is_h264_stream(data: &[u8]) -> bool {
    h264::is_h264_stream(data)
}

/// Scans a raw configuration buffer for an embedded video MIME string or H.264 bitstream header
/// (matching upstream `INx2VideoSession::Configure`).
#[must_use]
pub fn detect_mime(raw: &[u8]) -> Option<&'static str> {
    const CANDIDATES: &[(&[u8], &str)] = &[
        (b"video/vp9", "video/vp9"),
        (b"video/av01", "video/av1"),
        (b"video/av1", "video/av1"),
        (b"video/avc", "video/avc"),
        (b"video/h264", "video/avc"),
        (b"video/hevc", "video/hevc"),
        (b"video/vp8", "video/vp8"),
    ];
    for &(needle, canonical) in CANDIDATES {
        if raw.windows(needle.len()).any(|w| w.eq_ignore_ascii_case(needle)) {
            return Some(canonical);
        }
    }
    if h264::is_h264_stream(raw) {
        return Some("video/avc");
    }
    None
}

/// Interleaves planar `u` and `v` 8-bit chroma rows into packed NV12 `dst` (`[u0, v0, u1, v1, ...]`).
///
/// Chunked in 16-sample blocks so LLVM auto-vectorizes the interleave without bounds checks.
pub(crate) fn interleave_uv_row(u: &[u8], v: &[u8], dst: &mut [u8]) {
    let len = u.len().min(v.len());
    debug_assert_eq!(dst.len(), len * 2);
    let (u_chunks, u_rem) = u[..len].as_chunks::<16>();
    let (v_chunks, v_rem) = v[..len].as_chunks::<16>();
    let (d_chunks, d_rem) = dst[..len * 2].as_chunks_mut::<32>();
    for ((uc, vc), dc) in u_chunks.iter().zip(v_chunks).zip(d_chunks) {
        for i in 0..16 {
            dc[i * 2] = uc[i];
            dc[i * 2 + 1] = vc[i];
        }
    }
    let (d_pairs, _) = d_rem.as_chunks_mut::<2>();
    for ((&ub, &vb), dp) in u_rem.iter().zip(v_rem).zip(d_pairs) {
        dp[0] = ub;
        dp[1] = vb;
    }
}

/// Makes a decoder for a format with a name such as `video/vp9`, `video/av1`, `video/av01`, or
/// `video/avc`, using `width` and `height` for any fallback frame size when non-zero.
#[must_use]
pub fn decoder_for(format: &str, width: u32, height: u32) -> Option<Box<dyn Decoder>> {
    let lower = format.to_ascii_lowercase();
    if lower.contains("vp9") {
        Some(Box::new(vp9::Vp9::new()))
    } else if lower.contains("av01") || lower.contains("av1") {
        Some(Box::new(av1::Av1::new()))
    } else if lower.contains("avc") || lower.contains("264") {
        Some(Box::new(h264::H264::new()))
    } else if lower.contains("hevc") || lower.contains("265") || lower.contains("vp8") {
        Some(Box::new(Blank::new(width, height)))
    } else {
        None
    }
}

/// Makes a decoder for a format with a name such as `video/vp9`, when there is one.
#[must_use]
pub fn decoder(format: &str) -> Option<Box<dyn Decoder>> {
    decoder_for(format, 0, 0)
}
