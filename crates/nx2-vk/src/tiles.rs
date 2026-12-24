//! How the pixels of an image lie in memory in blocks.
//!
//! A GOB is 512 bytes: 8 rows of 64 bytes, in pieces of 16. A block is a column of GOBs, and in a volume also of slices.
//! Blocks lie one after another from left to right, and then from top to bottom. The base is Lichii's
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

    /// Goes through a part of a slice in runs of bytes: where each starts in memory, and its place in the part, row after
    /// row. `across` has the part's bytes in a row and starts at a multiple of 16, and `down` has its rows.
    pub fn runs(
        self,
        [row, height, slice]: [u32; 3],
        across: Range<u32>,
        down: Range<u32>,
        mut each: impl FnMut(usize, Range<usize>),
    ) {
        let (left, right) = (across.start as usize, across.end as usize);
        let wide = right - left;
        let lines = (down.start as usize..down.end as usize).enumerate();
        if self.pitch != 0 {
            let first = slice as usize * height as usize;
            for (line, y) in lines {
                let start = (first + y) * self.pitch as usize + left;
                each(start, line * wide..(line + 1) * wide);
            }
            return;
        }
        let of_slice = self.of_slice(row, height) as usize;
        let gob = 9 + self.height;
        let first = (slice as usize >> self.depth) * of_slice
            + ((slice as usize & ((1 << self.depth) - 1)) << gob);
        let blocks = (self.gobs(row) as usize) << (gob + self.depth);
        for (line, y) in lines {
            let start = first
                + (y >> (3 + self.height)) * blocks
                + ((y >> 3 & ((1 << self.height) - 1)) << 9);
            for x in left / 16..right.div_ceil(16) {
                let at = start + ((x >> 2) << (gob + self.depth)) + piece(x & 3, y & 7, self.old);
                let here = line * wide + x * 16 - left;
                each(at, here..(here + 16).min((line + 1) * wide));
            }
        }
    }

    /// The byte of a row and the row where the GOB at a place in memory starts, in an image with one slice.
    pub fn gob(self, row: u32, at: u64) -> [u32; 2] {
        let block = 512u64 << self.height;
        let (number, inside) = (at / block, at % block / 512);
        let across = u64::from(self.gobs(row));
        let down = (number / across) << self.height;
        [(number % across) as u32 * 64, (down + inside) as u32 * 8]
    }
}

#[cfg(test)]
pub mod tests {
    use super::Tiles;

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
                    // In four parts, whose bytes come behind one another.
                    let (middle, half) = (row / 32 * 16, height / 2);
                    for down in [0..half, half..height] {
                        let mut left = vec![0; (middle * down.len() as u32) as usize];
                        let size = [row, height, slice];
                        tiles.runs(size, 0..middle, down.clone(), |there, here| {
                            left[here.clone()].copy_from_slice(&from[there..there + here.len()]);
                        });
                        for (line, y) in down.clone().enumerate() {
                            let line = &left[line * middle as usize..][..middle as usize];
                            to[(y * row) as usize..][..middle as usize].copy_from_slice(line);
                        }
                        let rest = (row - middle) as usize;
                        let mut right = vec![0; rest * down.len()];
                        tiles.runs(size, middle..row, down.clone(), |there, here| {
                            right[here.clone()].copy_from_slice(&from[there..there + here.len()]);
                        });
                        for (line, y) in down.enumerate() {
                            let line = &right[line * rest..][..rest];
                            to[(y * row + middle) as usize..][..rest].copy_from_slice(line);
                        }
                    }
                    for (at, &byte) in to.iter().enumerate() {
                        let place = place(at % wide, at / wide, slice as usize, wide, high, tiles);
                        assert_eq!(byte, (place >> shift) as u8);
                    }
                }
            }
        }
    }

    #[test]
    fn a_gob_is_found_by_its_place() {
        let (row, height) = (900, 300);
        for (tall, wide) in [(0, 0), (4, 0), (2, 3)] {
            let tiles = Tiles { height: tall, wide, ..Tiles::default() };
            for y in (0..height).step_by(8) {
                for x in (0..row).step_by(64) {
                    let mut at = 0;
                    tiles.runs([row, height, 0], x..x + 1, y..y + 1, |there, _| at = there as u64);
                    assert_eq!(tiles.gob(row, at + 300), [x, y]);
                }
            }
        }
    }

    #[test]
    fn rows_without_blocks_lie_a_pitch_apart() {
        let tiles = Tiles { pitch: 7, ..Tiles::default() };
        let from: Vec<u8> = (0..28).collect();
        let mut to = vec![0; 6];
        tiles.runs([3, 2, 1], 0..3, 0..2, |there, here| {
            to[here.clone()].copy_from_slice(&from[there..there + here.len()]);
        });
        assert_eq!((to, tiles.size(3, 2, 2)), (vec![14, 15, 16, 21, 22, 23], 28));
    }
}
