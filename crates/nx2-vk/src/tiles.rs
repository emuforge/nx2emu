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

    /// Takes one slice out of a layer, row after row. `from` has [`Tiles::size`] bytes, and `to` has `row` for each row.
    pub fn rows(self, from: &[u8], to: &mut [u8], row: u32, height: u32, slice: u32) {
        self.runs(row, height, slice, |there, here| {
            if let Some(bytes) = from.get(there..there + here.len()) {
                to[here].copy_from_slice(bytes);
            }
        });
    }

    /// The same the other way round: puts the rows of a slice where they are in memory.
    pub fn put_rows(self, rows: &[u8], memory: &mut [u8], row: u32, height: u32, slice: u32) {
        self.runs(row, height, slice, |there, here| {
            if let Some(bytes) = memory.get_mut(there..there + here.len()) {
                bytes.copy_from_slice(&rows[here]);
            }
        });
    }

    /// The runs of bytes of a slice: where each starts in memory, and its place in the rows.
    fn runs(self, row: u32, height: u32, slice: u32, mut each: impl FnMut(usize, Range<usize>)) {
        let row = row as usize;
        if self.pitch != 0 {
            let first = slice as usize * height as usize;
            for y in 0..height as usize {
                each((first + y) * self.pitch as usize, y * row..(y + 1) * row);
            }
            return;
        }
        let of_slice = self.of_slice(row as u32, height) as usize;
        let gob = 9 + self.height;
        let first = (slice as usize >> self.depth) * of_slice
            + ((slice as usize & ((1 << self.depth) - 1)) << gob);
        let across = (self.gobs(row as u32) as usize) << (gob + self.depth);
        for y in 0..height as usize {
            let line = first
                + (y >> (3 + self.height)) * across
                + ((y >> 3 & ((1 << self.height) - 1)) << 9);
            for x in 0..row.div_ceil(16) {
                let at = line + ((x >> 2) << (gob + self.depth)) + piece(x & 3, y & 7, self.old);
                each(at, y * row + x * 16..y * row + (x * 16 + 16).min(row));
            }
        }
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
    fn rows_without_blocks_lie_a_pitch_apart() {
        let tiles = Tiles { pitch: 7, ..Tiles::default() };
        let from: Vec<u8> = (0..28).collect();
        let mut to = vec![0; 6];
        tiles.rows(&from, &mut to, 3, 2, 1);
        assert_eq!((to, tiles.size(3, 2, 2)), (vec![14, 15, 16, 21, 22, 23], 28));
    }
}
