//! How the pixels of an image lie in memory in blocks.
//!
//! A GOB is 512 bytes: 8 rows of 64 bytes, in pieces of 16. A block is a column of GOBs, and in a volume also of slices.
//! Blocks lie one after another from left to right, and then from top to bottom. The base is the reference
//! `video_core/textures/decoders.cpp`, with the order inside of a GOB that it calls native, that of the Switch 2.

use std::ops::Range;

/// The size of the blocks, and where layers start.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Tiles {
    /// The base-2 logarithm of the GOBs in a block from top to bottom.
    pub height: u32,
    /// The base-2 logarithm of the slices in a block.
    pub depth: u32,
    /// Bytes from one layer to the next.
    pub layer: u64,
    /// Bytes from one row to the next in an image that is not in blocks. 0 when it is in blocks.
    pub pitch: u32,
    /// The base-2 logarithm of the GOBs that the width of an image in blocks is a multiple of.
    pub wide: u32,
    /// The order inside of a GOB is that of the first Switch.
    pub old: bool,
}

/// A rectangle of a slice: columns in bytes, and rows.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Rect {
    pub x: Range<u32>,
    pub y: Range<u32>,
}

/// Where a piece of 16 bytes starts in its GOB.
const fn piece(x: usize, y: usize, is_old: bool) -> usize {
    // Bits 5 and 6 are the other way round on the first Switch when they differ.
    let old = (x & 1) << 5 | (x & 2) << 7 | (y & 1) << 4 | (y & 6) << 5;
    let differ = if is_old { 0 } else { (old >> 5 ^ old >> 6) & 1 };
    old ^ differ << 5 ^ differ << 6
}

impl Tiles {
    /// How many GOBs lie side by side.
    fn gobs(self, row: u32) -> u32 {
        row.div_ceil(64).next_multiple_of(1 << self.wide)
    }

    fn of_slice(self, row: u32, height: u32) -> u64 {
        let block = u64::from(self.gobs(row)) << (9 + self.height + self.depth);
        u64::from(height.div_ceil(8 << self.height)) * block
    }

    /// The blocks of a smaller level of an image that has several, where `height` rows and `slices` slices are left.
    /// Blocks get smaller as long as half of one holds the level.
    pub fn level(self, height: u32, slices: u32) -> Self {
        let less = |mut size: u32, unit: u32, count: u32| {
            while size > 0 && unit << (size - 1) >= count {
                size -= 1;
            }
            size
        };
        Self { height: less(self.height, 8, height), depth: less(self.depth, 1, slices), ..self }
    }

    /// Bytes of one layer, which has `slices` slices with `height` rows of `row` bytes.
    pub fn size(self, row: u32, height: u32, slices: u32) -> u64 {
        if self.pitch != 0 {
            let rows = u64::from(height) * u64::from(slices);
            return (rows * u64::from(self.pitch)).max(u64::from(row));
        }
        self.of_slice(row, height) * u64::from(slices.div_ceil(1 << self.depth))
    }

    /// Takes one slice out of a layer, row after row. `from` has [`Tiles::size`] bytes, and `to` has `row` for each row.
    pub fn rows(self, from: &[u8], to: &mut [u8], row: u32, height: u32, slice: u32) {
        self.take(from, 0, to, [row, height, slice], Rect { x: 0..row, y: 0..height });
    }

    /// Takes a rectangle out of a slice of a layer, row after row, with nothing between the rows. `from` has the bytes of
    /// the layer from `base` on, and what it does not have stays as it is in `to`. The rectangle starts with a GOB.
    pub fn take(
        self,
        from: &[u8],
        base: u64,
        to: &mut [u8],
        [row, height, slice]: [u32; 3],
        rect: Rect,
    ) {
        let wide = (rect.x.end - rect.x.start) as usize;
        if self.pitch != 0 {
            let first = u64::from(slice) * u64::from(height);
            for (line, y) in to.chunks_exact_mut(wide.max(1)).zip(rect.y) {
                let at = (first + u64::from(y)) * u64::from(self.pitch) + u64::from(rect.x.start);
                let at = at.wrapping_sub(base) as usize;
                if let Some(bytes) = at.checked_add(wide).and_then(|end| from.get(at..end)) {
                    line.copy_from_slice(bytes);
                }
            }
            return;
        }
        self.gobs_of([row, height, slice], &rect, |place, x, y, columns, lines| {
            let Some(gob) = place.checked_sub(base).and_then(|at| from.get(at as usize..)) else {
                return;
            };
            let to = &mut to[y * wide + x..];
            match gob.first_chunk::<512>() {
                Some(gob) if (columns, lines) == (64, 8) && self.old => {
                    whole::<true>(gob, to, wide);
                }
                Some(gob) if (columns, lines) == (64, 8) => whole::<false>(gob, to, wide),
                _ => each_piece(columns, lines, self.old, |at, x, y, size| {
                    if let Some(bytes) = gob.get(at..at + size) {
                        to[y * wide + x..][..size].copy_from_slice(bytes);
                    }
                }),
            }
        });
    }

    /// The other way round: puts the rows of a rectangle where they are in memory. What `memory` does not have is lost.
    pub fn put(
        self,
        rows: &[u8],
        memory: &mut [u8],
        base: u64,
        [row, height, slice]: [u32; 3],
        rect: Rect,
    ) {
        let wide = (rect.x.end - rect.x.start) as usize;
        if self.pitch != 0 {
            let first = u64::from(slice) * u64::from(height);
            for (line, y) in rows.chunks_exact(wide.max(1)).zip(rect.y) {
                let at = (first + u64::from(y)) * u64::from(self.pitch) + u64::from(rect.x.start);
                let at = at.wrapping_sub(base) as usize;
                if let Some(bytes) = at.checked_add(wide).and_then(|end| memory.get_mut(at..end)) {
                    bytes.copy_from_slice(line);
                }
            }
            return;
        }
        self.gobs_of([row, height, slice], &rect, |place, x, y, columns, lines| {
            let at = place.checked_sub(base).and_then(|at| memory.get_mut(at as usize..));
            let Some(gob) = at else { return };
            each_piece(columns, lines, self.old, |at, more, line, size| {
                if let Some(bytes) = gob.get_mut(at..at + size) {
                    bytes.copy_from_slice(&rows[(y + line) * wide + x + more..][..size]);
                }
            });
        });
    }

    /// Copies a rectangle of `size` bytes in a row and rows from a slice in blocks to another one, GOB by GOB. `false` when a
    /// GOB of one does not go into a GOB of the other. For each side: its blocks, the size of the slice and its number, the
    /// place of the rectangle in it, and from where on the bytes of the layer are given.
    pub fn copy(
        [from, to]: [(Self, [u32; 3], [u32; 2], u64); 2],
        source: &[u8],
        target: &mut [u8],
        [wide, high]: [u32; 2],
    ) -> bool {
        let (tiles, _, at, _) = from;
        let same = |axis: usize, gob: u32| (at[axis] ^ to.2[axis]).is_multiple_of(gob);
        if tiles.pitch != 0
            || to.0.pitch != 0
            || tiles.old != to.0.old
            || !same(0, 64)
            || !same(1, 8)
        {
            return false;
        }
        let gob = |(tiles, size, at, base): (Self, [u32; 3], [u32; 2], u64), x: u32, y: u32| {
            let x = (at[0] & !63) + x;
            let y = (at[1] & !7) + y;
            (tiles.gob(size, x, y) - base) as usize
        };
        let (left, top) = (at[0] & 63, at[1] & 7);
        let (right, bottom) = (left + wide, top + high);
        for y in (0..bottom).step_by(8) {
            let lines = top.max(y) - y..(bottom - y).min(8);
            for x in (0..right).step_by(64) {
                let columns = left.max(x) - x..(right - x).min(64);
                let source = &source[gob(from, x, y)..][..512];
                let target = &mut target[gob(to, x, y)..][..512];
                if lines.len() == 8 && columns.len() == 64 {
                    target.copy_from_slice(source);
                    continue;
                }
                for line in lines.clone() {
                    for column in columns.start / 16..columns.end.div_ceil(16) {
                        let start = piece(column as usize, line as usize, tiles.old);
                        let part = columns.start.max(column * 16) - column * 16
                            ..(columns.end - column * 16).min(16);
                        let part = start + part.start as usize..start + part.end as usize;
                        target[part.clone()].copy_from_slice(&source[part]);
                    }
                }
            }
        }
        true
    }

    /// Where the GOB is in its layer that has a byte of a row of a slice.
    fn gob(self, [row, height, slice]: [u32; 3], x: u32, y: u32) -> u64 {
        let inside =
            y >> 3 & ((1 << self.height) - 1) | (slice & ((1 << self.depth) - 1)) << self.height;
        u64::from(slice >> self.depth) * self.of_slice(row, height)
            + (u64::from(y >> (3 + self.height)) * u64::from(self.gobs(row)) + u64::from(x / 64))
                * self.block()
            + (u64::from(inside) << 9)
    }

    /// The same for a whole slice.
    pub fn put_rows(self, rows: &[u8], memory: &mut [u8], row: u32, height: u32, slice: u32) {
        self.put(rows, memory, 0, [row, height, slice], Rect { x: 0..row, y: 0..height });
    }

    /// The GOBs side by side in a slice, and its blocks from top to bottom.
    pub fn blocks(self, [row, height, _]: [u32; 3]) -> [u32; 2] {
        [self.gobs(row), height.div_ceil(8 << self.height)]
    }

    /// Where a slice starts in its layer, and the bytes from one row of its blocks to the next.
    pub fn slice(self, row: u32, height: u32, slice: u32) -> (u64, u64) {
        let first = u64::from(slice >> self.depth) * self.of_slice(row, height)
            + (u64::from(slice & ((1 << self.depth) - 1)) << (9 + self.height));
        (first, u64::from(self.gobs(row)) * self.block())
    }

    /// Bytes of a block.
    pub fn block(self) -> u64 {
        512 << (self.height + self.depth)
    }

    /// The runs of whole blocks that a rectangle of a slice lies in, from the start of the layer.
    pub fn runs(self, [row, height, slice]: [u32; 3], rect: &Rect) -> Vec<Range<u64>> {
        let across = u64::from(self.gobs(row)) * self.block();
        let first = u64::from(slice >> self.depth) * self.of_slice(row, height);
        let columns = u64::from(rect.x.start / 64)..u64::from(rect.x.end.div_ceil(64));
        let tall = 8 << self.height;
        (rect.y.start / tall..rect.y.end.div_ceil(tall))
            .map(|y| {
                let line = first + u64::from(y) * across;
                line + columns.start * self.block()..line + columns.end * self.block()
            })
            .collect()
    }

    /// The rectangles of a slice that bytes of its layer are in, as whole blocks. `bytes` lies in the blocks of the slice.
    pub fn rects(self, [row, height, slice]: [u32; 3], bytes: &Range<u64>) -> Vec<Rect> {
        let of_slice = self.of_slice(row, height);
        let first = u64::from(slice >> self.depth) * of_slice;
        let bytes = bytes.start.max(first)..bytes.end.min(first + of_slice);
        if bytes.is_empty() {
            return Vec::new();
        }
        let across = u64::from(self.gobs(row));
        let blocks =
            (bytes.start - first) / self.block()..(bytes.end - first).div_ceil(self.block());
        let tall = 8 << self.height;
        let rect = |x: Range<u64>, y: Range<u64>| Rect {
            x: (x.start as u32 * 64).min(row)..(x.end as u32 * 64).min(row),
            y: (y.start as u32 * tall).min(height)..(y.end as u32 * tall).min(height),
        };
        let (top, left) = (blocks.start / across, blocks.start % across);
        let (bottom, right) = (blocks.end / across, blocks.end % across);
        let all = if top == bottom {
            vec![rect(left..right, top..top + 1)]
        } else {
            // The rest of the first row of blocks, whole rows, and the start of the last one.
            let whole = if left == 0 { top } else { top + 1 };
            let end = if left == 0 { 0 } else { across };
            vec![
                rect(left.min(end)..end, top..top + 1),
                rect(0..across, whole..bottom),
                rect(0..right, bottom..bottom + 1),
            ]
        };
        all.into_iter().filter(|rect| !rect.x.is_empty() && !rect.y.is_empty()).collect()
    }

    /// The GOBs that a rectangle of a slice touches: the place of each in the layer, where it starts in the rectangle, and
    /// how many bytes and rows of it are in there.
    fn gobs_of(
        self,
        [row, height, slice]: [u32; 3],
        rect: &Rect,
        mut each: impl FnMut(u64, usize, usize, usize, usize),
    ) {
        debug_assert!(rect.x.start.is_multiple_of(64) && rect.y.start.is_multiple_of(8));
        let first = u64::from(slice >> self.depth) * self.of_slice(row, height)
            + (u64::from(slice & ((1 << self.depth) - 1)) << (9 + self.height));
        let across = u64::from(self.gobs(row)) * self.block();
        for y in (rect.y.start..rect.y.end).step_by(8) {
            let line = first
                + u64::from(y >> (3 + self.height)) * across
                + (u64::from(y >> 3 & ((1 << self.height) - 1)) << 9);
            let lines = (rect.y.end - y).min(8) as usize;
            for x in (rect.x.start..rect.x.end).step_by(64) {
                each(
                    line + u64::from(x / 64) * self.block(),
                    (x - rect.x.start) as usize,
                    (y - rect.y.start) as usize,
                    (rect.x.end - x).min(64) as usize,
                    lines,
                );
            }
        }
    }
}

/// The pieces of a GOB: the place of each in the GOB, its column and row, and how much of it counts.
fn each_piece(
    columns: usize,
    lines: usize,
    is_old: bool,
    mut each: impl FnMut(usize, usize, usize, usize),
) {
    for y in 0..lines {
        for x in 0..columns.div_ceil(16) {
            each(piece(x, y, is_old), x * 16, y, (columns - x * 16).min(16));
        }
    }
}

/// Takes the rows out of a whole GOB. `wide` bytes are from one row to the next in `to`.
fn whole<const OLD: bool>(gob: &[u8; 512], to: &mut [u8], wide: usize) {
    for y in 0..8 {
        let line = to[y * wide..].first_chunk_mut::<64>().expect("the row has the GOB");
        for (x, line) in line.as_chunks_mut::<16>().0.iter_mut().enumerate() {
            line.copy_from_slice(&gob[piece(x, y, OLD)..][..16]);
        }
    }
}

#[cfg(test)]
pub mod tests {
    use super::{Rect, Tiles};

    /// The place of a byte, bit by bit: x has bits 0 to 3, 6 and 8 of a GOB, and y has 4, 5 and 7 but for the swap.
    pub fn place(x: usize, y: usize, z: usize, row: usize, height: usize, tiles: Tiles) -> usize {
        let (down, deep) = (1 << tiles.height, 1 << tiles.depth);
        let block = 512 * down * deep;
        let wide = row.div_ceil(64);
        let high = height.div_ceil(8 * down);
        let number = (z / deep * high + y / 8 / down) * wide + x / 64;
        let gob = z % deep * down + y / 8 % down;
        let bit = |value: usize, bit: usize| value >> bit & 1;
        // The first Switch has, from the top: x5 y2 y1 x4 y0 x3 x2 x1 x0. The Switch 2 swaps y1 and x4.
        let inside = (x % 16)
            | (bit(y, 0) << 4)
            | (bit(y, 1) << 5)
            | (bit(x, 4) << 6)
            | (bit(y, 2) << 7)
            | (bit(x, 5) << 8);
        number * block + gob * 512 + inside
    }

    #[test]
    fn every_byte_is_taken_from_its_place() {
        for (row, height, slices, tall, deep) in
            [(256 * 4, 144, 1, 4, 0), (70, 33, 1, 0, 0), (200, 40, 5, 1, 1), (12, 9, 7, 2, 2)]
        {
            let tiles =
                Tiles { height: tall, depth: deep, layer: 0, pitch: 0, wide: 0, old: false };
            let size = tiles.size(row, height, slices) as usize;
            let (wide, high) = (row as usize, height as usize);
            let last = (0..high)
                .flat_map(|y| (0..wide).map(move |x| (x, y)))
                .map(|(x, y)| place(x, y, slices as usize - 1, wide, high, tiles));
            assert!(last.max().unwrap() < size);
            // Two bytes of the place: each half in a run of its own.
            for shift in [0, 8, 16] {
                let from: Vec<u8> = (0..size).map(|at| (at >> shift) as u8).collect();
                for slice in 0..slices {
                    let mut to = vec![0; wide * high];
                    tiles.rows(&from, &mut to, row, height, slice);
                    for (at, &byte) in to.iter().enumerate() {
                        let place = place(at % wide, at / wide, slice as usize, wide, high, tiles);
                        assert_eq!(byte, (place >> shift) as u8);
                    }
                }
            }
        }
    }

    #[test]
    fn a_rectangle_is_the_same_part_of_the_rows_and_goes_back_to_its_place() {
        let mut seed = 5u32;
        let mut random = |limit: u32| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) % limit
        };
        for round in 0..200 {
            let (row, height, slices) = (random(700) + 1, random(300) + 1, random(5) + 1);
            let (old, pitch) = (random(2) == 0, if random(5) == 0 { row + random(64) } else { 0 });
            let (tall, depth, wide) = (random(5), random(3), random(3));
            let tiles = Tiles { height: tall, depth, layer: 0, pitch, wide, old };
            let from: Vec<u8> =
                (0..tiles.size(row, height, slices)).map(|_| random(256) as u8).collect();
            let slice = random(slices);
            let mut all = vec![0; (row * height) as usize];
            tiles.rows(&from, &mut all, row, height, slice);

            let (left, top) = (random(row.div_ceil(64)) * 64, random(height.div_ceil(8)) * 8);
            let x = left..left + random(row - left) + 1;
            let rect = Rect { x, y: top..top + random(height - top) + 1 };
            let size = [row, height, slice];
            let pixels = |all: &[u8]| -> Vec<u8> {
                let part =
                    |y: u32| &all[(y * row) as usize..][rect.x.start as usize..rect.x.end as usize];
                rect.y.clone().flat_map(part).copied().collect()
            };
            // From the runs of blocks alone.
            let all_bytes = 0..from.len() as u64;
            let runs = if pitch == 0 { tiles.runs(size, &rect) } else { Vec::from([all_bytes]) };
            let mut to = vec![0; rect.x.len() * rect.y.len()];
            for run in &runs {
                let bytes = &from[run.start as usize..run.end as usize];
                tiles.take(bytes, run.start, &mut to, size, rect.clone());
            }
            assert!(to == pixels(&all), "round {round}: {tiles:?} {size:?} {rect:?}");

            let mut memory = vec![0; from.len()];
            tiles.put(&to, &mut memory, 0, size, rect.clone());
            let mut back = vec![0; all.len()];
            tiles.rows(&memory, &mut back, row, height, slice);
            assert!(pixels(&back) == to, "round {round}: {tiles:?} {size:?} {rect:?}");
            if pitch != 0 {
                continue;
            }

            // The rectangles of a run of bytes have each pixel of theirs that is in one of its blocks.
            let start = random(from.len() as u32);
            let bytes = start..start + random(from.len() as u32 - start) + 1;
            let block = 512usize << (tall + depth);
            let blocks =
                bytes.start as usize / block * block..(bytes.end as usize).next_multiple_of(block);
            let marked: Vec<u8> =
                (0..from.len()).map(|at| u8::from(blocks.contains(&at))).collect();
            let mut wanted = vec![0; all.len()];
            tiles.rows(&marked, &mut wanted, row, height, slice);
            let mut found = vec![0; all.len()];
            for rect in tiles.rects(size, &(bytes.start.into()..bytes.end.into())) {
                for y in rect.y {
                    for x in rect.x.clone() {
                        found[(y * row + x) as usize] += 1;
                    }
                }
            }
            assert!(found == wanted, "round {round}: {tiles:?} {size:?} {bytes:?}");
        }
    }

    #[test]
    fn rows_without_blocks_lie_a_pitch_apart() {
        let tiles = Tiles { pitch: 7, ..Tiles::default() };
        let from: Vec<u8> = (0..28).collect();
        let mut to = vec![0; 6];
        tiles.rows(&from, &mut to, 3, 2, 1);
        assert_eq!((to, tiles.size(3, 2, 2)), (vec![14, 15, 16, 21, 22, 23], 28));
    }
}
