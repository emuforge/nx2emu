//! Pictures that a game makes for the display: the graphics server's memory and images.
//!
//! The commands and the 16 words that describe an image are from the upstream reference, which has them from what games send.

use std::collections::{BTreeMap, VecDeque};
use std::sync::{Arc, Mutex};

use nx2_gpu::{Layer, SYNCPOINTS, SpaceId, Syncpoints};
use nx2_mem::AddressSpace;
use nx2_types::{Fence, GpuVa, PAddr, ResultCode, VAddr};
use nx2_video::Picture;

use crate::framework::Call;
use crate::saves::lock;
use crate::spaces::{Hold, Spaces, codes};

/// Pieces of memory, and images, that a session of the server can have.
const MOST: usize = 0x1_0000;

/// A request's words. The addresses in them are not at multiples of 8.
pub(crate) fn words<const N: usize>(call: &Call<'_>) -> Result<[u32; N], ResultCode> {
    let mut params = call.params();
    let mut words = [0; N];
    for word in &mut words {
        *word = params.u32()?;
    }
    Ok(words)
}

/// Two words as one number, the low one first.
pub(crate) fn long(words: &[u32], at: usize) -> u64 {
    u64::from(words[at]) | u64::from(words[at + 1]) << 32
}

/// What the game asks for: always 0, how the tiles lie (2 is in blocks), the size less one, always 0, the block's height,
/// 64 bytes of a row, the format, and one of two kinds of blocks. The rest is 0.
pub(crate) type Wish = [u32; 16];

/// Pixel format of a Switch 2 video decoder image (upstream `Nx2CalculateDecoderImageLayout`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum VideoFormat {
    /// Two-plane NV12 (`wish[1]` = 1 or 4, CPU descriptor kind `0xa`).
    Nv12,
    /// Single-plane BGRA8 (`wish[1]` = 2 or 5, CPU descriptor kind `0x9`).
    Bgra8,
    /// Single-plane RGBA8 (`wish[1]` = 3, 6, or HDR 10..=13, CPU descriptor kind `0x8`).
    Rgba8,
}

impl VideoFormat {
    pub fn from_wish(code: u32) -> Option<Self> {
        match code {
            1 | 4 => Some(Self::Nv12),
            2 | 5 => Some(Self::Bgra8),
            3 | 6 | 10..=13 => Some(Self::Rgba8),
            _ => None,
        }
    }

    pub const fn descriptor_kind(self) -> u32 {
        match self {
            Self::Nv12 => 0xa,
            Self::Bgra8 => 0x9,
            Self::Rgba8 => 0x8,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Shape {
    pub width: u32,
    pub height: u32,
    /// Bytes from one row to the next.
    pub pitch: u64,
    pub block_height_log2: u32,
    pub bytes_per_pixel: u32,
    pub size: u64,
    pub alignment: u64,
}

impl Shape {
    pub fn new(wish: &Wish) -> Self {
        let (width, height) = ((wish[2] & 0xffff) + 1, (wish[2] >> 16) + 1);
        // Format 5 has 16 bits for each color.
        let bytes_per_pixel = if wish[6] == 5 { 8 } else { 4 };
        let least = u64::from(width * bytes_per_pixel).next_multiple_of(64);
        let asked = u64::from(wish[5]) * 64;
        let fits = wish[4] <= 8 && (least..=4096 * 64).contains(&asked);
        let (pitch, block_height_log2) = if fits { (asked, wish[4]) } else { (least, 7) };
        let rows = 1 << block_height_log2;
        let size = pitch * u64::from(height).next_multiple_of(rows);
        // Games put images of the known kinds at any page of their memory.
        let known = fits
            && wish[4] >= 3
            && (wish[0], wish[1], wish[3]) == (0, 2, 0)
            && matches!((wish[6], wish[7]), (1 | 4, 1 | 2))
            && wish[8..].iter().all(|word| *word == 0);
        let alignment = if known { 0x1000 } else { (64 * rows).max(0x1000) };
        Self { width, height, pitch, block_height_log2, bytes_per_pixel, size, alignment }
    }

    /// An image for a movie (upstream `Nx2CalculateDecoderImageLayout`): NV12 (1, 4), BGRA8 (2, 5),
    /// or RGBA8 (3, 6, 10..=13), rows padded to 128, pitch aligned to 64, pool capped at 2 GiB.
    pub fn video(wish: &Wish, count: u32) -> Option<Self> {
        const MOST: u32 = 8192;
        const MAX_POOL_BYTES: u64 = 2 << 30;
        let format = VideoFormat::from_wish(wish[1])?;
        let (width, height) = ((wish[2] & 0xffff) + 1, (wish[2] >> 16) + 1);
        if width > MOST || height > MOST || count > 64 {
            return None;
        }
        let (bytes_per_pixel, pitch, size) = match format {
            VideoFormat::Nv12 => {
                let pitch = u64::from(width).next_multiple_of(64);
                let size = Self::color(pitch, height)
                    + pitch * u64::from(height.div_ceil(2)).next_multiple_of(128);
                (1, pitch, size)
            }
            VideoFormat::Bgra8 | VideoFormat::Rgba8 => {
                let pitch = (u64::from(width) * 4).next_multiple_of(64);
                let size = pitch * u64::from(height).next_multiple_of(128);
                (4, pitch, size)
            }
        };
        let total = size.checked_mul(u64::from(count.max(1)))?;
        if total > MAX_POOL_BYTES {
            return None;
        }
        Some(Self {
            width,
            height,
            pitch,
            block_height_log2: 0,
            bytes_per_pixel,
            size,
            alignment: 0x2000,
        })
    }

    /// Where the color of a movie's image begins.
    fn color(pitch: u64, height: u32) -> u64 {
        pitch * u64::from(height).next_multiple_of(128)
    }

    /// Bytes of `count` images, of which there is at least one.
    pub fn bytes(&self, count: u32) -> Result<u64, ResultCode> {
        self.size.checked_mul(count.max(1).into()).ok_or(codes::BAD_SIZE)
    }
}

struct Memory {
    size: u64,
    /// Where it is in main memory, once the game said so.
    pieces: Vec<(PAddr, u64)>,
    /// Where the game has it, if it is the game's own.
    place: Option<(AddressSpace, VAddr)>,
}

/// Images that lie one after the other in a piece of memory. Each has a number, and the first has that of the pool.
struct Pool {
    wish: Wish,
    shape: Shape,
    count: u32,
    memory: u32,
    /// For the pictures of a movie, and not for the display.
    video: bool,
    /// Set when `MapNativeImage` (426) maps a decoder image for GPU sampling.
    gpu_read: bool,
}

#[derive(Default)]
struct State {
    memories: BTreeMap<u32, Memory>,
    last_memory: u32,
    pools: BTreeMap<u32, Pool>,
    last_image: u32,
}

impl State {
    /// The pool of an image, and where the image lies in its memory.
    fn find(&self, id: u32, video: bool) -> Result<(&Pool, u64), ResultCode> {
        let (first, pool) = self.pools.range(..=id).next_back().ok_or(codes::NOT_THERE)?;
        let index = id - first;
        if index >= pool.count || pool.video != video {
            return Err(codes::NOT_THERE);
        }
        Ok((pool, u64::from(index) * pool.shape.size))
    }
}

/// An image, as the game asked for it, and where it is.
pub(crate) struct Image {
    pub wish: Wish,
    pub shape: Shape,
    pub offset: u64,
    pieces: Vec<(PAddr, u64)>,
}

impl Image {
    /// A graphics address of the image, in one space or in any.
    pub fn address(&self, spaces: &Spaces, space: Option<u32>) -> Option<(SpaceId, GpuVa, Hold)> {
        spaces.find(space, &self.pieces, self.offset, self.shape.size)
    }

    /// The image as a layer, and its pages. `shown` is the size less one of the part that the game drew, or 0 for all of it.
    pub fn layer(&self, spaces: &Spaces, shown: u32) -> Option<(Layer, Hold)> {
        let (space, address, hold) = self.address(spaces, None)?;
        let Shape { width, height, pitch, block_height_log2, bytes_per_pixel, .. } = self.shape;
        let (right, bottom) = ((shown & 0xffff) + 1, (shown >> 16) + 1);
        let part = shown != 0 && right <= width && bottom <= height;
        let (right, bottom) = if part { (right, bottom) } else { (width, height) };
        let layer = Layer {
            address,
            space,
            width,
            height,
            stride: (pitch / u64::from(bytes_per_pixel)) as u32,
            format: self.wish[6],
            block_height_log2,
            crop: [0, 0, right, bottom],
            flip_y: false,
        };
        Some((layer, hold))
    }
}

/// What a session of the server has, for its display sessions too.
#[derive(Default)]
pub(crate) struct Images(Mutex<State>);

impl Images {
    pub fn add_memory(&self, size: u64) -> Result<u32, ResultCode> {
        let state = &mut *lock(&self.0);
        if state.memories.len() >= MOST {
            return Err(codes::NO_ROOM);
        }
        state.last_memory = state.last_memory.checked_add(1).ok_or(codes::NO_ROOM)?;
        state.memories.insert(state.last_memory, Memory { size, pieces: Vec::new(), place: None });
        Ok(state.last_memory)
    }

    pub fn remove_memory(&self, id: u32) -> Result<(), ResultCode> {
        lock(&self.0).memories.remove(&id).map(|_| ()).ok_or(codes::NOT_THERE)
    }

    fn bind(
        &self,
        id: u32,
        pieces: Vec<(PAddr, u64)>,
        place: Option<(AddressSpace, VAddr)>,
    ) -> Result<(), ResultCode> {
        let state = &mut *lock(&self.0);
        let memory = state.memories.get_mut(&id).ok_or(codes::NOT_THERE)?;
        if pieces.iter().map(|(_, size)| size).sum::<u64>() < memory.size {
            return Err(codes::BAD_SIZE);
        }
        (memory.pieces, memory.place) = (pieces, place);
        Ok(())
    }

    /// Memory of the caller becomes that of `id`.
    pub fn bind_own(
        &self,
        id: u32,
        caller: &AddressSpace,
        (first, size): (u64, u64),
    ) -> Result<(), ResultCode> {
        let last = first.checked_add(size).and_then(|end| end.checked_sub(1));
        let pieces = crate::spaces::pieces(caller, first, last.ok_or(codes::BAD_SIZE)?)?;
        self.bind(id, pieces, Some((caller.clone(), VAddr(first))))
    }

    /// A part of what the graphics processor was given becomes the memory of `id`.
    pub fn bind_part(
        &self,
        id: u32,
        spaces: &Spaces,
        (handle, offset, size): (u32, u64, u64),
        (caller, at): (&AddressSpace, u64),
    ) -> Result<(), ResultCode> {
        let pieces = spaces.part(handle, offset, size)?;
        // The game's address for it comes along. The handle decides, should the two not agree.
        let there = at.checked_add(size).and_then(|end| end.checked_sub(1));
        let there = there.and_then(|last| crate::spaces::pieces(caller, at, last).ok());
        let place = (there.as_ref() == Some(&pieces)).then(|| (caller.clone(), VAddr(at)));
        self.bind(id, pieces, place)
    }

    pub fn add_pool(&self, wish: Wish, count: u32, memory: u32) -> Result<u32, ResultCode> {
        self.add(wish, Shape::new(&wish), count, memory, false)
    }

    /// Images for a movie. They have to fit into their memory.
    pub fn add_video(&self, wish: Wish, count: u32, memory: u32) -> Result<u32, ResultCode> {
        let shape = Shape::video(&wish, count).ok_or(codes::BAD_SIZE)?;
        let size = lock(&self.0).memories.get(&memory).ok_or(codes::NOT_THERE)?.size;
        if shape.bytes(count)? > size {
            return Err(codes::BAD_SIZE);
        }
        self.add(wish, shape, count, memory, true)
    }

    fn add(
        &self,
        wish: Wish,
        shape: Shape,
        count: u32,
        memory: u32,
        video: bool,
    ) -> Result<u32, ResultCode> {
        let state = &mut *lock(&self.0);
        if !state.memories.contains_key(&memory) {
            return Err(codes::NOT_THERE);
        }
        let count = count.max(1);
        let there: usize = state.pools.values().map(|pool| pool.count as usize).sum();
        let last = state.last_image.checked_add(count).ok_or(codes::NO_ROOM)?;
        if there + count as usize > MOST {
            return Err(codes::NO_ROOM);
        }
        let first = std::mem::replace(&mut state.last_image, last) + 1;
        state.pools.insert(first, Pool { wish, shape, count, memory, video, gpu_read: false });
        Ok(first)
    }

    pub fn remove_pool(&self, first: u32) -> Result<(), ResultCode> {
        lock(&self.0).pools.remove(&first).map(|_| ()).ok_or(codes::NOT_THERE)
    }

    pub fn is_other_image(&self, id: u32) -> bool {
        lock(&self.0).find(id, false).is_ok()
    }

    pub fn image(&self, id: u32) -> Result<Image, ResultCode> {
        let state = &*lock(&self.0);
        let (pool, offset) = state.find(id, false)?;
        let memory = state.memories.get(&pool.memory);
        Ok(Image {
            wish: pool.wish,
            shape: pool.shape,
            offset,
            pieces: memory.map(|memory| memory.pieces.clone()).unwrap_or_default(),
        })
    }

    pub fn video(&self, id: u32) -> Result<VideoImage, ResultCode> {
        let state = &*lock(&self.0);
        let (pool, offset) = state.find(id, true)?;
        let memory = state.memories.get(&pool.memory);
        let format = VideoFormat::from_wish(pool.wish[1]).unwrap_or(VideoFormat::Nv12);
        Ok(VideoImage {
            wish: pool.wish,
            shape: pool.shape,
            format,
            offset,
            gpu_read: pool.gpu_read,
            pieces: memory.map(|m| m.pieces.clone()).unwrap_or_default(),
            place: memory.and_then(|m| m.place.clone()),
        })
    }

    /// Marks a decoder image pool as GPU-sampled (`MapNativeImage` 426) and returns its image info
    /// together with whether `gpu_read` transitioned from `false` to `true`.
    pub fn mark_video_gpu_read(&self, id: u32) -> Result<(VideoImage, bool), ResultCode> {
        let state = &mut *lock(&self.0);
        let (&first, pool) = state.pools.range_mut(..=id).next_back().ok_or(codes::NOT_THERE)?;
        let index = id - first;
        if index >= pool.count || !pool.video {
            return Err(codes::NOT_THERE);
        }
        let became_gpu_read = !pool.gpu_read;
        pool.gpu_read = true;
        let offset = u64::from(index) * pool.shape.size;
        let wish = pool.wish;
        let shape = pool.shape;
        let format = VideoFormat::from_wish(wish[1]).unwrap_or(VideoFormat::Nv12);
        let memory = state.memories.get(&pool.memory);
        Ok((
            VideoImage {
                wish,
                shape,
                format,
                offset,
                gpu_read: true,
                pieces: memory.map(|m| m.pieces.clone()).unwrap_or_default(),
                place: memory.and_then(|m| m.place.clone()),
            },
            became_gpu_read,
        ))
    }
}

/// An image for a movie, and where it is.
pub(crate) struct VideoImage {
    pub wish: Wish,
    pub shape: Shape,
    pub format: VideoFormat,
    /// Where it lies in its memory.
    pub offset: u64,
    pub gpu_read: bool,
    pub pieces: Vec<(PAddr, u64)>,
    place: Option<(AddressSpace, VAddr)>,
}

/// Swizzles a pitch-linear 4-bpp image into Tegra 16-GOB block-linear (`block_height_log2 = 4`,
/// 64-byte GOB width, 8 rows per GOB, matching upstream `nx2_gsv.h` `SwizzleBlockLinear`).
fn swizzle_block_linear_16gob(linear: &[u8], width: usize, height: usize, dst: &mut [u8]) {
    const GOB_WIDTH: usize = 64;
    const GOB_HEIGHT: usize = 8;
    const GOB_SIZE: usize = GOB_WIDTH * GOB_HEIGHT;
    const BLOCK_HEIGHT_GOBS: usize = 16;
    const BLOCK_HEIGHT_ROWS: usize = GOB_HEIGHT * BLOCK_HEIGHT_GOBS;
    let row_bytes = width * 4;
    let gobs_x = row_bytes.div_ceil(GOB_WIDTH);
    let block_row_bytes = gobs_x * BLOCK_HEIGHT_GOBS * GOB_SIZE;
    for y in 0..height {
        let block_y = y / BLOCK_HEIGHT_ROWS;
        let in_block_y = y % BLOCK_HEIGHT_ROWS;
        let gob_y = in_block_y / GOB_HEIGHT;
        let in_gob_y = in_block_y % GOB_HEIGHT;
        let src_row = y * row_bytes;
        for x_byte in (0..row_bytes).step_by(16) {
            let gob_x = x_byte / GOB_WIDTH;
            let in_gob_x = x_byte % GOB_WIDTH;
            let gob_offset = ((in_gob_x & 0x20) << 3)
                | ((in_gob_y & 0x06) << 5)
                | ((in_gob_x & 0x10) << 1)
                | ((in_gob_y & 0x01) << 4)
                | (in_gob_x & 0x0f);
            let dst_off = block_y * block_row_bytes
                + (gob_x * BLOCK_HEIGHT_GOBS + gob_y) * GOB_SIZE
                + gob_offset;
            let copy = 16.min(row_bytes - x_byte);
            if dst_off + copy <= dst.len() && src_row + x_byte + copy <= linear.len() {
                dst[dst_off..dst_off + copy]
                    .copy_from_slice(&linear[src_row + x_byte..src_row + x_byte + copy]);
            }
        }
    }
}

impl VideoImage {
    /// Where its color lies in its memory (NV12).
    pub fn color(&self) -> u64 {
        self.offset + Shape::color(self.shape.pitch, self.shape.height)
    }

    /// The part of a picture that fits.
    pub fn part(&self, picture: &Picture) -> [u32; 2] {
        [self.shape.width.min(picture.width), self.shape.height.min(picture.height)]
    }

    /// A graphics address of the decoder image if its backing memory is already GPU-mapped.
    pub fn address(&self, spaces: &Spaces, space: Option<u32>) -> Option<(SpaceId, GpuVa, Hold)> {
        spaces.find(space, &self.pieces, self.offset, self.shape.size)
    }

    /// Converts an already-written pitch-linear non-NV12 decoder image in guest memory to 16-GOB
    /// block-linear layout when `MapNativeImage` marks the pool as GPU-sampled.
    pub fn relayout_to_block_linear(&self) {
        if self.format == VideoFormat::Nv12 {
            return;
        }
        let Some((space, start)) = &self.place else { return };
        let (w, h) = (self.shape.width as usize, self.shape.height as usize);
        let pitch = self.shape.pitch as usize;
        let row_bytes = w * 4;
        let mut linear = vec![0u8; row_bytes * h];
        for row in 0..h {
            let at = VAddr(start.0 + self.offset + (row * pitch) as u64);
            if space.copy_out(at, &mut linear[row * row_bytes..(row + 1) * row_bytes]).is_err() {
                return;
            }
        }
        let mut tiled = vec![0u8; self.shape.size as usize];
        swizzle_block_linear_16gob(&linear, w, h, &mut tiled);
        let _ = space.copy_in(VAddr(start.0 + self.offset), &tiled);
    }

    /// Writes that part, as a store of the game would, so that a renderer sees it. Whether the memory was there.
    pub fn write(&self, picture: &Picture) -> bool {
        let Some((space, start)) = &self.place else { return false };
        let [columns, rows] = self.part(picture).map(|n| n as usize);
        match self.format {
            VideoFormat::Nv12 => {
                let width = picture.width as usize;
                let planes = [
                    (self.offset, &picture.luma, width, columns, rows),
                    (
                        self.color(),
                        &picture.color,
                        width.next_multiple_of(2),
                        columns.next_multiple_of(2),
                        rows.div_ceil(2),
                    ),
                ];
                planes.into_iter().all(|(at, data, stride, columns, rows)| {
                    data.chunks_exact(stride.max(1)).take(rows).enumerate().all(|(n, row)| {
                        let at = VAddr(start.0 + at + n as u64 * self.shape.pitch);
                        space.copy_in(at, &row[..columns]).is_ok()
                    })
                })
            }
            VideoFormat::Bgra8 | VideoFormat::Rgba8 => {
                let bgra = self.format == VideoFormat::Bgra8;
                let linear = nx2_video::nv12_to_rgba(picture, columns as u32, rows as u32, bgra);
                if self.gpu_read {
                    let mut tiled = vec![0u8; self.shape.size as usize];
                    swizzle_block_linear_16gob(&linear, columns, rows, &mut tiled);
                    space.copy_in(VAddr(start.0 + self.offset), &tiled).is_ok()
                } else {
                    let row_bytes = columns * 4;
                    linear.chunks_exact(row_bytes.max(1)).take(rows).enumerate().all(|(n, row)| {
                        let at = VAddr(start.0 + self.offset + n as u64 * self.shape.pitch);
                        space.copy_in(at, row).is_ok()
                    })
                }
            }
        }
    }
}

/// The fences of a display session's buffers. A syncpoint goes up by one for each picture whose buffer is free again, in the
/// order in which they were presented.
pub(crate) struct Releases {
    syncpoints: Arc<dyn Syncpoints>,
    id: u32,
    /// The value for the last picture, and which of the ones that are still out are done.
    state: Mutex<(u32, VecDeque<bool>)>,
}

impl Releases {
    pub fn new(syncpoints: Arc<dyn Syncpoints>) -> Result<Arc<Self>, ResultCode> {
        let id = syncpoints.allocate().ok_or(codes::NO_ROOM)?;
        let state = Mutex::new((syncpoints.value(id), VecDeque::new()));
        Ok(Arc::new(Self { syncpoints, id, state }))
    }

    /// A fence for the next picture, and what reaches it.
    pub fn next(self: &Arc<Self>) -> (Fence, Box<dyn FnOnce() + Send>) {
        let state = &mut *lock(&self.state);
        state.0 = state.0.wrapping_add(1);
        state.1.push_back(false);
        let value = state.0;
        let all = self.clone();
        (Fence { id: self.id, value }, Box::new(move || all.done(value)))
    }

    fn done(&self, value: u32) {
        let mut free = 0;
        {
            let (last, out) = &mut *lock(&self.state);
            let behind = last.wrapping_sub(value) as usize;
            let index = out.len() - 1 - behind;
            out[index] = true;
            while out.front() == Some(&true) {
                out.pop_front();
                free += 1;
            }
        }
        (0..free).for_each(|_| self.syncpoints.increment(self.id));
    }
}

impl Drop for Releases {
    fn drop(&mut self) {
        self.syncpoints.free(self.id);
    }
}

/// A fence of a request, which names a syncpoint by the inverse of its number. Any other number is none.
pub(crate) fn fence(id: u32, value: u32) -> Option<Fence> {
    (!id < SYNCPOINTS).then_some(Fence { id: !id, value })
}

#[cfg(test)]
mod tests {
    use nx2_gpu::Present;

    use super::*;
    use crate::display::DisplaySession;
    use crate::graphics::{Graphics, GraphicsServer};
    use crate::testing::{AT, Counters, FakeGpu, FakeKernel, Probe, buffer};
    use nx2_kernel::ipc::Direction;

    fn bytes(words: &[u32]) -> Vec<u8> {
        words.iter().flat_map(|word| word.to_le_bytes()).collect()
    }

    /// Two images of 64 by 32 pixels with a row of 0x140 bytes: 0x2800 bytes each.
    const WISH: Wish = [0, 2, 0x1f_003f, 0, 3, 5, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0];

    #[test]
    fn shapes() {
        let shape = |change: &[(usize, u32)]| {
            let mut wish = WISH;
            change.iter().for_each(|(at, value)| wish[*at] = *value);
            let s = Shape::new(&wish);
            (s.pitch, s.block_height_log2, s.size, s.alignment)
        };
        assert_eq!(shape(&[]), (0x140, 3, 0x2800, 0x1000));
        // A screen of 2560 by 1440.
        assert_eq!(shape(&[(2, 0x59f_09ff), (4, 7), (5, 160)]), (0x2800, 7, 0xf0_0000, 0x1000));
        // 16 bits for each color, and a row that is too short for it: the shape is ours then.
        assert_eq!(shape(&[(6, 5), (5, 8)]), (0x200, 3, 0x4000, 0x1000));
        assert_eq!(shape(&[(6, 5)]), (0x200, 7, 0x1_0000, 0x2000));
        assert_eq!(shape(&[(5, 4097)]), (0x100, 7, 0x8000, 0x2000));
        // A kind of image that is not known.
        assert_eq!(shape(&[(4, 8), (9, 1)]), (0x140, 8, 0x1_4000, 0x4000));
    }

    fn add_memory(kernel: &FakeKernel, spaces: &Spaces, first: u64, last: u64) -> u32 {
        let pieces = crate::spaces::pieces(&kernel.space, first, last).expect("mapped");
        spaces.add_memory(pieces, Arc::new(())).expect("there is room")
    }

    struct Setup {
        kernel: FakeKernel,
        gpu: Arc<FakeGpu>,
        spaces: Arc<Spaces>,
        server: Probe<GraphicsServer>,
        display: Probe<DisplaySession>,
    }

    fn setup() -> Setup {
        let mut kernel = FakeKernel::new();
        let gpu = Arc::new(FakeGpu::default());
        let graphics = Graphics::in_dock(gpu.clone());
        let spaces = graphics.spaces.clone();
        let mut server = Probe::new(GraphicsServer::new(graphics)).tipc();
        let display = server.hands(&mut kernel, 305, &[0; 8]);
        Setup { kernel, gpu, spaces, server, display: display.tipc() }
    }

    fn present(image: u32, shown: u32, fence: Option<(u32, u32)>) -> Vec<u8> {
        let mut words = [0; 23];
        words[3] = image;
        words[5] = shown;
        if let Some((id, value)) = fence {
            (words[20], words[22]) = (!id, value);
        }
        bytes(&words)
    }

    /// What a present answers when its fence is this one.
    fn answer(id: u32, value: u32) -> Vec<u8> {
        bytes(&[0x7fff, 0, !id, 0, value, 0])
    }

    /// The commands of a recorded game's start, in its order.
    #[test]
    fn from_memory_to_the_display() {
        let Setup { mut kernel, gpu, spaces, mut server, mut display } = setup();
        let kernel = &mut kernel;
        let count = |more: &[u32]| [bytes(&WISH), bytes(more)].concat();
        server.gives(kernel, 435, &count(&[2]), &0x5000_u64.to_le_bytes());
        server.gives(kernel, 1510, &count(&[2]), &bytes(&[0x5000, 0, 0x1000, 0]));
        server.gives(kernel, 111, &bytes(&[3, 0x5000, 0]), &bytes(&[1]));
        let handle = add_memory(kernel, &spaces, AT, AT + 0x7fff);
        let part = |id, size, handle, offset| {
            bytes(&[id, AT as u32, (AT >> 32) as u32, size, 0, handle, offset, 0])
        };
        server.gives(kernel, 429, &count(&[2, 1]), &bytes(&[1]));
        server.gives(kernel, 315, &bytes(&[2]), &[]);
        display.fails(kernel, 229, &present(1, 0, None), codes::NOT_MAPPED);
        for (id, size, handle, offset, code) in [
            (9, 0x5000, handle, 0, codes::NOT_THERE),
            (1, 0x5000, 99, 0, codes::NOT_THERE),
            (1, 0x5000, handle, 0x4000, codes::BAD_SIZE),
            (1, 0x4000, handle, 0, codes::BAD_SIZE),
        ] {
            server.fails(kernel, 423, &part(id, size, handle, offset), code);
        }
        server.gives(kernel, 423, &part(1, 0x5000, handle, 0x2000), &[]);
        display.fails(kernel, 229, &present(1, 0, None), codes::NOT_MAPPED);

        let number = spaces.number().expect("there is room");
        let space = spaces.create(40);
        spaces.map(number, (0x1000_0000, 0x1000_7fff), handle, (0, 0)).expect("it fits");
        // The first page is another one's now. What is behind it is where it was.
        spaces.map(number, (0x1000_0000, 0x1000_0fff), handle, (0x7000, 0)).expect("it fits");
        display.gives(kernel, 229, &present(1, 0, Some((5, 7))), &answer(1, 1));
        // Upside down, and two refreshes after the first.
        let mut second = present(2, 0xf_001f, None);
        second[24..28].copy_from_slice(&(1_u32 << 18).to_le_bytes());
        second[40..44].copy_from_slice(&(2_u32 << 16).to_le_bytes());
        display.gives(kernel, 229, &second, &answer(1, 2));
        let presents = std::mem::take(&mut *lock(&gpu.presents));
        let layer = |at, crop, flip_y| Layer {
            address: GpuVa(at),
            space,
            width: 64,
            height: 32,
            stride: 80,
            format: 1,
            block_height_log2: 3,
            crop,
            flip_y,
        };
        let shown: Vec<_> = presents.iter().map(|p| (p.layers.clone(), p.fences.clone())).collect();
        let expected = [
            (vec![layer(0x1000_2000, [0, 0, 64, 32], false)], vec![Fence { id: 5, value: 7 }]),
            (vec![layer(0x1000_4800, [0, 0, 32, 16], true)], vec![]),
        ];
        assert_eq!(shown, expected);
        let intervals: Vec<_> = presents.iter().map(|p| p.interval.as_nanos()).collect();
        assert_eq!(intervals, [16_666_666, 33_333_333]);

        // Queried and mapped: the second image.
        let mut words = [0; 37];
        words[2] = 0x2800;
        words[4..7].copy_from_slice(&[1, 2, 0x1f_003f]);
        (words[8], words[9], words[12], words[13], words[15]) = (3, 5, 1, 1, 0x2800);
        server.gives(kernel, 428, &bytes(&[2]), &bytes(&words));
        words[0] = 0x1000_4800;
        server.gives(kernel, 426, &bytes(&[2, 0, number, 1]), &bytes(&words));
        server.fails(kernel, 426, &bytes(&[2, 0, number + 1, 1]), codes::NOT_MAPPED);
        server.gives(kernel, 427, &bytes(&[2]), &[]);

        for command in [315, 428, 430] {
            server.fails(kernel, command, &bytes(&[3]), codes::NOT_THERE);
        }
        server.gives(kernel, 112, &bytes(&[1]), &[]);
        display.fails(kernel, 229, &present(1, 0, None), codes::NOT_MAPPED);
        server.gives(kernel, 430, &bytes(&[1]), &[]);
        display.fails(kernel, 229, &present(1, 0, None), codes::NOT_THERE);
        server.fails(kernel, 429, &count(&[1, 1]), codes::NOT_THERE);
    }

    /// Memory of the game that it names by its address, also when it is mapped under another handle.
    #[test]
    fn own_memory() {
        let Setup { mut kernel, gpu, spaces, mut server, mut display } = setup();
        let kernel = &mut kernel;
        server.gives(kernel, 111, &bytes(&[3, 0x2800, 0]), &bytes(&[1]));
        let own = |at: u64, size| bytes(&[1, at as u32, (at >> 32) as u32, size, 0]);
        server.fails(kernel, 114, &own(AT + 0x3000, 0x2000), codes::BAD_SIZE);
        server.fails(kernel, 114, &own(AT + 0x3000, 0), codes::BAD_SIZE);
        server.gives(kernel, 114, &own(AT + 0x3000, 0x3000), &[]);
        server.gives(kernel, 429, &[bytes(&WISH), bytes(&[1, 1])].concat(), &bytes(&[1]));
        let handle = add_memory(kernel, &spaces, AT + 0x1000, AT + 0x7fff);
        let number = spaces.number().expect("there is room");
        let _ = spaces.create(40);
        spaces.map(number, (0x2000_0000, 0x2000_5fff), handle, (0x1000, 0)).expect("it fits");
        display.gives(kernel, 229, &present(1, 0, None), &answer(1, 1));
        let presents = std::mem::take(&mut *lock(&gpu.presents));
        assert_eq!(presents[0].layers[0].address, GpuVa(0x2000_1000));
        // A mapping that ends inside of it.
        spaces.map(number, (0x2000_3000, 0x2000_3fff), handle, (0, 0)).expect("it fits");
        display.fails(kernel, 229, &present(1, 0, None), codes::NOT_MAPPED);
    }

    #[test]
    fn a_buffer_is_free_when_the_display_is_done_with_it() {
        let counters = Arc::new(Counters::default());
        counters.increment(1);
        let releases = Releases::new(counters.clone()).expect("one is free");
        let [first, second, third] = [(); 3].map(|()| releases.next());
        assert_eq!([first.0, second.0, third.0].map(|f| (f.id, f.value)), [(1, 2), (1, 3), (1, 4)]);
        assert_eq!(counters.value(1), 1);
        first.1();
        assert_eq!(counters.value(1), 2);
        // Out of order: nothing may say that the second is free before it is.
        third.1();
        assert_eq!(counters.value(1), 2);
        drop(releases);
        assert_eq!(counters.taken(), 1);
        second.1();
        assert_eq!((counters.value(1), counters.taken()), (4, 0));
    }

    /// The display's session is closed while a picture is still shown.
    #[test]
    fn the_last_picture() {
        let Setup { mut kernel, gpu, spaces, mut server, display } = setup();
        let mut display = display;
        let kernel = &mut kernel;
        let handle = add_memory(kernel, &spaces, AT, AT + 0x2fff);
        let number = spaces.number().expect("there is room");
        let _ = spaces.create(40);
        spaces.map(number, (0x1000_0000, 0x1000_2fff), handle, (0, 0)).expect("it fits");
        server.gives(kernel, 111, &bytes(&[3, 0x2800, 0]), &bytes(&[1]));
        server.gives(kernel, 423, &bytes(&[1, 0, 0, 0x3000, 0, handle, 0, 0]), &[]);
        server.gives(kernel, 429, &[bytes(&WISH), bytes(&[1, 1])].concat(), &bytes(&[1]));
        display.gives(kernel, 229, &present(1, 0, None), &answer(1, 1));
        // Two more that a recorder is for: the second takes it over from the first.
        let times =
            |display: &mut Probe<DisplaySession>, kernel: &mut FakeKernel, data: [u32; 3]| {
                let place = [buffer(0x100, 40, Direction::Out, false)];
                let request = bytes(&[0, 0, 0, 2, 0b101, 0, 3, 0]);
                display.gives_with(kernel, 53, &request, &place, &bytes(&data));
                kernel.space.read::<u64>(nx2_types::VAddr(AT + 0x100)).expect("mapped")
            };
        let mut recorded = present(1, 0, None);
        recorded[64] = 3;
        for picture in [2, 3] {
            display.gives(kernel, 229, &recorded, &answer(1, picture));
        }
        let rest = lock(&gpu.presents).split_off(1);
        let mut first = Vec::new();
        for (time, picture) in (77..).zip(rest) {
            assert_eq!(times(&mut display, kernel, [0, 0, 1]), 0);
            (picture.shown)(time);
            first.push(picture.released);
        }
        assert_eq!(times(&mut display, kernel, [16, 0, 0]), 78);
        display.fails(
            kernel,
            53,
            &bytes(&[0, 0, 0, 15, 0, 0, 0, 0]),
            crate::framework::results::UNKNOWN,
        );
        drop(display);
        assert_eq!((gpu.counters.taken(), gpu.counters.value(1)), (1, 0));
        let Present { released, shown, .. } = lock(&gpu.presents).pop().expect("one");
        drop(shown);
        released();
        assert_eq!((gpu.counters.taken(), gpu.counters.value(1)), (1, 1));
        first.into_iter().for_each(|released| released());
        assert_eq!((gpu.counters.taken(), gpu.counters.value(1)), (0, 3));
    }

    /// A handle's memory gets the pictures of a movie where the game has it, and the handle decides where that is.
    #[test]
    fn a_movie_in_memory_of_a_handle() {
        let Setup { kernel, spaces, .. } = setup();
        let handle = add_memory(&kernel, &spaces, AT, AT + 0x7fff);
        let images = Images::default();
        let memory = images.add_memory(0x4000).expect("there is room");
        let mut wish = Wish::default();
        (wish[1], wish[2]) = (1, 1 << 16 | 1);
        let id = images.add_video(wish, 1, memory).expect("it fits");
        let picture =
            Picture { width: 2, height: 2, luma: vec![7; 4], color: vec![8; 2], pts: None };
        assert!(!images.video(id).expect("it is there").write(&picture));
        for (at, there) in [(AT + 0x1000, true), (AT, false), (0, false), (u64::MAX, false)] {
            let part = (handle, 0x1000, 0x4000);
            images.bind_part(memory, &spaces, part, (&kernel.space, at)).expect("it fits");
            assert_eq!(images.video(id).expect("it is there").write(&picture), there);
        }
        assert_eq!(crate::testing::memory(&kernel, 0x1000, 3), [7, 7, 0]);
        assert_eq!(crate::testing::memory(&kernel, 0, 3), [0; 3]);
    }
}
