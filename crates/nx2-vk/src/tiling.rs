//! Puts the pixels of images in blocks on the card, and takes them out: between images and the buffers that stand for guest
//! memory. Then nobody has to wait when an image is used as another one, or as a buffer.

use std::ops::Range;

use ash::vk;
use nx2_types::PAddr;

use crate::buffers::Buffers;
use crate::gpu::Error;
use crate::memory::Purpose;
use crate::record::{Buffer, Garbage, Recorder};
use crate::sparse::Place;
use crate::targets::Piece;
use crate::tiles::{Rect, Tiles};

const PROGRAM: &[u8] = include_bytes!("../shaders/tiles.comp.spv");

/// Bytes that the program handles at once.
pub const PIECE: u64 = 16;

/// A slice of a level of a layer, or a rectangle in one row of its blocks, for the program.
pub struct Slice {
    tiles: Tiles,
    row: u32,
    height: u32,
    /// The bytes and the rows in front of the rectangle, whole GOBs.
    corner: [u32; 2],
    /// Bytes from one row of blocks to the next.
    across: u64,
    /// Where the slice starts in the blocks. That is in front of them when they have only the rectangle.
    at: i64,
    /// Where its rows are.
    pub rows_at: u64,
}

impl Slice {
    /// `start` is where its layer starts in the blocks. The rows go to `rows_at`.
    pub fn new(tiles: Tiles, [row, height, slice]: [u32; 3], start: u64, rows_at: u64) -> Self {
        let (first, across) = tiles.slice(row, height, slice);
        let at = (start + first).cast_signed();
        Self { tiles, row, height, corner: [0; 2], across, at, rows_at }
    }

    /// Rectangles in the first slice of a level, one for each row of blocks: `rect` is cut into those that [`Tiles::runs`]
    /// gives. `place` says where the bytes of a run are in the blocks. All rows go to `rows_at`.
    pub fn of_rect(
        tiles: Tiles,
        [row, height]: [u32; 2],
        rect: &Rect,
        mut place: impl FnMut(Range<u64>) -> u64,
        rows_at: u64,
    ) -> Vec<Self> {
        let (_, across) = tiles.slice(row, height, 0);
        let tall = 8 << tiles.height;
        let wide = rect.x.end - rect.x.start;
        let pitch = u64::from(wide.next_multiple_of(64));
        let runs = tiles.runs([row, height, 0], rect).into_iter();
        let lines = rect.y.start / tall..;
        let parts = runs.zip(lines).map(|(run, line)| {
            let top = rect.y.start.max(line * tall);
            Self {
                tiles,
                row: wide,
                height: rect.y.end.min((line + 1) * tall) - top,
                corner: [rect.x.start, top],
                across,
                at: place(run.clone()).cast_signed() - run.start.cast_signed(),
                rows_at: rows_at + u64::from(top - rect.y.start) * pitch,
            }
        });
        parts.collect()
    }

    /// Bytes from one row to the next, a multiple of the size of every pixel.
    pub fn pitch(&self) -> u32 {
        self.row.next_multiple_of(64)
    }

    /// The numbers go around at 32 bits, so that a start in front of the buffer is right, too.
    fn words(&self, base: u64, to_blocks: bool) -> [u32; 12] {
        let Tiles { height, depth, old, .. } = self.tiles;
        [
            ((base.cast_signed() + self.at) / PIECE.cast_signed()) as u32,
            (self.rows_at / PIECE) as u32,
            self.row,
            self.pitch() / PIECE as u32,
            self.height,
            height,
            height + depth,
            (self.across / PIECE) as u32,
            old.into(),
            to_blocks.into(),
            self.corner[0] / PIECE as u32,
            self.corner[1],
        ]
    }
}

/// A piece of guest memory, the buffer that has it, and the copy from there.
type Copied = (PAddr, vk::Buffer, vk::BufferCopy);

/// The bytes of an image in blocks, as a buffer.
pub struct Blocks {
    /// The buffer, where the image starts in it, and the bytes in front of the part that a set gets.
    buffer: vk::Buffer,
    at: u64,
    base: u64,
    size: u64,
    /// The buffer when it is only for this, and the pieces that are copied to it.
    own: Option<(Buffer, Vec<Copied>)>,
    /// Memory that gets something new.
    written: Vec<(PAddr, u64)>,
    to_blocks: bool,
}

impl Blocks {
    /// The bytes of runs of a place, one behind the other, for commands that write them when `is_written`. `None` when the
    /// card cannot have them so.
    pub fn new(
        recorder: &mut Recorder,
        buffers: &mut Buffers,
        place: &Place,
        runs: &[Range<u64>],
        is_written: bool,
    ) -> Result<Option<Self>, Error> {
        let limits = recorder.gpu.limits;
        let most = u64::from(limits.max_storage_buffer_range);
        let (mut pieces, mut size) = (Vec::new(), 0);
        for run in runs {
            let all = place.pieces(run.clone());
            pieces
                .extend(all.map(|piece| Piece { start: size + piece.start - run.start, ..piece }));
            size += run.end - run.start;
        }
        // A piece in the middle of a row of a GOB would need bytes of two pieces at once.
        let is_odd = |at: u64| !at.is_multiple_of(PIECE);
        if size == 0
            || size.next_multiple_of(PIECE) > most
            || pieces.iter().any(|piece| piece.at.is_some_and(is_odd) || is_odd(piece.start))
        {
            return Ok(None);
        }
        let written = || {
            let pieces = pieces.iter().filter(|_| is_written);
            pieces.filter_map(|piece| Some((PAddr(piece.at?), piece.size))).collect()
        };
        if let [piece] = pieces[..]
            && let Some(at) = piece.at
        {
            let (buffer, at) = buffers.sync(recorder, PAddr(at), size)?;
            let base = at & !(limits.min_storage_buffer_offset_alignment.max(PIECE) - 1);
            if (at - base).is_multiple_of(PIECE) && at - base + size <= most {
                let written = written();
                return Ok(Some(Self {
                    buffer,
                    at: at - base,
                    base,
                    size,
                    own: None,
                    written,
                    to_blocks: is_written,
                }));
            }
        }
        // The first round brings everything to the card, and after it no buffers become one any more.
        let mut copies = Vec::new();
        for _ in 0..2 {
            copies.clear();
            for piece in &pieces {
                let Some(at) = piece.at else { continue };
                let (from, offset) = buffers.sync(recorder, PAddr(at), piece.size)?;
                let copy = vk::BufferCopy {
                    src_offset: offset,
                    dst_offset: piece.start,
                    size: piece.size,
                };
                copies.push((PAddr(at), from, copy));
            }
        }
        use vk::BufferUsageFlags as U;
        let usage = U::STORAGE_BUFFER | U::TRANSFER_SRC | U::TRANSFER_DST;
        let own = recorder.buffer(size.next_multiple_of(PIECE), usage, Purpose::Card)?;
        let written = written();
        Ok(Some(Self {
            buffer: own.handle,
            at: 0,
            base: 0,
            size,
            own: Some((own, copies)),
            written,
            to_blocks: is_written,
        }))
    }

    /// Records it for all slices, whose rows have `bytes` bytes together. `copy` copies between the image and the buffer of
    /// the rows that it gets.
    pub fn run(
        self,
        recorder: &mut Recorder,
        buffers: &mut Buffers,
        slices: &[Slice],
        bytes: u64,
        copy: impl FnOnce(&mut Recorder, vk::Buffer) -> Result<(), Error>,
    ) -> Result<(), Error> {
        use vk::BufferUsageFlags as U;
        let gpu = recorder.gpu.clone();
        let mut program = std::mem::take(&mut recorder.tiler);
        let made = program.make(&gpu, PROGRAM);
        recorder.tiler = program;
        made?;
        let usage = U::STORAGE_BUFFER | U::TRANSFER_SRC | U::TRANSFER_DST;
        let rows = recorder.buffer(bytes, usage, Purpose::Card)?;
        let handle = rows.handle;
        recorder.retire(Garbage::Buffer(rows));
        let pieces = match self.own {
            Some((own, pieces)) => {
                recorder.retire(Garbage::Buffer(own));
                pieces
            }
            None => Vec::new(),
        };
        if !pieces.is_empty() {
            recorder.full_barrier()?;
            let commands = recorder.commands()?;
            let size = self.size.next_multiple_of(PIECE);
            // SAFETY: the buffers live until the commands are done, and the ranges are inside of them.
            unsafe {
                if pieces.iter().map(|piece| piece.2.size).sum::<u64>() < self.size {
                    // Where there is no memory, zeros are read.
                    gpu.device.cmd_fill_buffer(commands, self.buffer, 0, size, 0);
                    recorder.full_barrier()?;
                }
                for same in pieces.chunk_by(|a, b| a.1 == b.1) {
                    let regions: Vec<_> = same.iter().map(|piece| piece.2).collect();
                    gpu.device.cmd_copy_buffer(commands, same[0].1, self.buffer, &regions);
                }
            }
        }
        let mut copy = Some(copy);
        if self.to_blocks
            && let Some(copy) = copy.take()
        {
            copy(recorder, handle)?;
        }
        recorder.full_barrier()?;
        let of = |buffer, offset, range| vk::DescriptorBufferInfo { buffer, offset, range };
        let range = (self.at + self.size).next_multiple_of(PIECE);
        let set = program.set(recorder, of(self.buffer, self.base, range), of(handle, 0, bytes))?;
        for slice in slices {
            let groups = [slice.row.div_ceil(64), slice.height.div_ceil(8)];
            program.run(recorder, set, &slice.words(self.at, self.to_blocks), groups)?;
        }
        recorder.full_barrier()?;
        if let Some(copy) = copy {
            return copy(recorder, handle);
        }
        if !pieces.is_empty() {
            let commands = recorder.commands()?;
            for same in pieces.chunk_by(|a, b| a.1 == b.1) {
                let back = |copy: &vk::BufferCopy| vk::BufferCopy {
                    src_offset: copy.dst_offset,
                    dst_offset: copy.src_offset,
                    size: copy.size,
                };
                let regions: Vec<_> = same.iter().map(|piece| back(&piece.2)).collect();
                // SAFETY: as above.
                unsafe { gpu.device.cmd_copy_buffer(commands, self.buffer, same[0].1, &regions) };
            }
            recorder.full_barrier()?;
        }
        for (at, size) in self.written {
            buffers.written(at, size);
        }
        Ok(())
    }
}
