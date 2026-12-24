//! Textures of which the guest maps only a few blocks.

use std::collections::BTreeMap;

use nx2_gpu::DrawKind;
use nx2_shader::isa::assemble;

use super::draws::*;
use super::*;
use crate::tiles;

/// Where the textures with holes are, in blocks of 64 KiB that the test maps one by one.
pub const HOLES: u64 = 0x20_0000_0000;
pub const BLOCK: u64 = 0x1_0000;
/// The memory that is mapped there.
pub const POOL: u64 = 0x40_0000;
const POOLED: u32 = 48;
pub const TABLES: u64 = 0x24_0000;

/// The engine's state with a map of blocks beside the plain addresses.
pub struct Mapped {
    pub state: State,
    pub blocks: BTreeMap<u64, u64>,
    pub changes: u64,
}

impl Mapped {
    pub fn map(&mut self, block: u64, to: Option<u64>) {
        match to {
            Some(to) => self.blocks.insert(block, to),
            None => self.blocks.remove(&block),
        };
        self.changes += 1;
    }

    /// Where a byte of the texture is.
    fn place(&self, at: u64) -> Option<u64> {
        self.blocks.get(&(at / BLOCK)).map(|to| to + at % BLOCK)
    }
}

impl EngineState for Mapped {
    fn registers(&self) -> &[u32] {
        self.state.registers()
    }
    fn dirty(&self) -> Dirty {
        Dirty::ALL
    }
    fn take_dirty(&mut self) -> Dirty {
        Dirty::ALL
    }
    fn constant_buffer(&self, stage: ShaderStage, bank: u32) -> Option<(GpuVa, u32)> {
        self.state.constant_buffer(stage, bank)
    }
    fn translate(&self, at: GpuVa) -> Option<(PAddr, u64)> {
        match at.0.checked_sub(HOLES) {
            Some(at) => Some((PAddr(self.place(at)?), BLOCK - at % BLOCK)),
            None => self.state.translate(at),
        }
    }
    fn gap(&self, at: GpuVa) -> u64 {
        let here = at.0 - HOLES;
        let next = self.blocks.range(here / BLOCK..).next();
        next.map_or(u64::MAX - at.0, |(block, _)| (block * BLOCK).saturating_sub(here))
    }
    fn page_kind(&self, _: GpuVa) -> u8 {
        0
    }
    fn mappings(&self) -> Mappings {
        Mappings { space: 1, changes: self.changes }
    }
}

/// A8B8G8R8 in blocks.
#[derive(Clone, Copy)]
struct Layout {
    size: [u32; 2],
    levels: u32,
    layers: u32,
    blocks: u32,
}

impl Layout {
    /// A header, whose address is that of the first layer that is seen.
    fn header(self, at: u64, first_layer: u32) -> [u32; 8] {
        let at = at + self.layer() * u64::from(first_layer);
        let kind = if self.layers == 1 { 1 } else { 5 };
        [
            0x08 | 0x2492 << 7 & 0x7_ff80 | 2 << 19 | 3 << 22 | 4 << 25 | 5 << 28,
            at as u32,
            (at >> 32) as u32 | 3 << 21,
            self.blocks << 3 | (self.levels - 1) << 28,
            (self.size[0] - 1) | kind << 23,
            (self.size[1] - 1) | (self.layers - first_layer - 1) << 16 | 1 << 31,
            0,
            (self.levels - 1) << 4,
        ]
    }

    /// The size of a level, the logarithm of its blocks' height, and its bytes.
    fn level(self, level: u32) -> ([u32; 2], u32, u64) {
        let size = self.size.map(|size| (size >> level).max(1));
        // The smallest blocks that hold the level, up to those of the first level.
        let tall = (0..self.blocks).find(|tall| 8 << tall >= size[1]).unwrap_or(self.blocks);
        let bytes = (size[0] * 4).div_ceil(64) * size[1].div_ceil(8 << tall) * (512 << tall);
        (size, tall, bytes.into())
    }

    fn layer(self) -> u64 {
        let all: u64 = (0..self.levels).map(|level| self.level(level).2).sum();
        all.next_multiple_of(512 << self.blocks)
    }

    /// The place of a texel.
    fn place(self, layer: u32, level: u32, [x, y]: [u32; 2]) -> u64 {
        let start: u64 = (0..level).map(|level| self.level(level).2).sum();
        let ([wide, high], tall, _) = self.level(level);
        let tiles = Tiles { height: tall, ..Tiles::default() };
        let (x, y, row) = (x as usize * 4, y as usize, wide as usize * 4);
        let inside = tiles::tests::place(x, y, 0, row, high as usize, tiles) as u64;
        self.layer() * u64::from(layer) + start + inside
    }

    /// A texel that is in a block, as layer, level and place. `None` when the block has none, or none is found soon.
    fn texel_in(self, block: u64, random: &mut Random) -> Option<(u32, u32, [u32; 2])> {
        let layer = (block * BLOCK / self.layer()) as u32;
        let mut start = u64::from(layer) * self.layer();
        for level in 0..self.levels {
            let ([wide, high], tall, bytes) = self.level(level);
            let at = (block * BLOCK).max(start) - start;
            if layer < self.layers && at < bytes {
                let (across, unit) = (u64::from(wide * 4).div_ceil(64), 512u64 << tall);
                let place = at / unit;
                let x = (place % across) as u32 * 16 + random.next(16);
                let y = (place / across) as u32 * (8 << tall) + random.next(8 << tall);
                return Some((layer, level, [x.min(wide - 1), y.min(high - 1)]));
            }
            start += bytes;
        }
        None
    }
}

pub fn header_of(bench: &Bench, index: u64, words: [u32; 8]) {
    let bytes: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    bench.guest.copy_in(PAddr(TABLES + index * 32), &bytes);
    bench.renderer.inner.lock().unwrap().buffers.invalidate(PAddr(TABLES), 0x2000);
}

pub fn tables(state: &mut State) {
    let high = (VA >> 32) as u32;
    state.set(0x1574, high).set(0x1578, (VA + TABLES) as u32).set(0x157c, 7);
    state.set(0x155c, high).set(0x1560, (VA + TABLES + 0x1000) as u32).set(0x1564, 7);
}

#[test]
fn a_texture_with_holes_has_what_is_mapped_and_zeros() {
    // 1 GiB, of which at most 48 blocks of 64 KiB are there.
    let layout = Layout { size: [4096, 2048], levels: 9, layers: 24, blocks: 4 };
    let blocks = layout.layer() * 24 / BLOCK;
    assert!(blocks > 0x4000);
    each_card(&[], |bench| {
        let mut state =
            Mapped { state: drawing(&bench.guest), blocks: BTreeMap::new(), changes: 0 };
        let mut header = [0; 32];
        header[18] = 0xf;
        put_program(&bench.guest, PROGRAMS[1], TEXEL, header);
        tables(&mut state.state);
        let sampler = [2 | 2 << 3 | 2 << 6, 1 | 1 << 4 | 2 << 6, 0xfff << 12, 0, 0, 0, 0, 0];
        header_of(bench, 0x1000 / 32 + 3, sampler);
        bench.guest.copy_in(PAddr(VERTICES), &bytes_of(&corners([0, 0, 64, 48], 0.0).concat()));
        let mut random = Random(9);
        let mut pool: Vec<u8> =
            (0..POOLED as usize * BLOCK as usize).map(|_| random.next(256) as u8).collect();
        bench.guest.copy_in(PAddr(POOL), &pool);
        let draw = Draw {
            kind: DrawKind::Array { first: 0, count: 4 },
            topology: 7,
            first_instance: 0,
            instances: 1,
            inline_indices: &[],
        };
        let (mut there, mut holes) = (0, 0);
        for step in 0..250 {
            // Blocks come and go, and some lead to the same memory. The end of a layer has its small levels.
            for _ in 0..random.next(4) {
                let layer = u64::from(random.next(24));
                let block = match random.next(3) {
                    0 => ((layer + 1) * layout.layer() - 1) / BLOCK,
                    _ => u64::from(random.next(blocks as u32)),
                };
                let to = POOL + u64::from(random.next(POOLED)) * BLOCK;
                state.map(block, Some(to));
            }
            while state.blocks.len() > 40 {
                let index = random.next(state.blocks.len() as u32) as usize;
                let block = *state.blocks.keys().nth(index).unwrap();
                state.map(block, None);
                if random.next(2) == 0 {
                    let layer = layer(VA, [1, 1], [0; 4], false);
                    bench.renderer.present(&[layer], &[], &|_| Some(PAddr(COLOURS)));
                }
            }
            // The guest, the command list and a target write to the memory.
            let at = random.next(POOLED * BLOCK as u32 / 64) as usize * 64;
            match random.next(3) {
                0 => {
                    let value: Vec<u8> = (0..64).map(|_| random.next(256) as u8).collect();
                    bench.renderer.inline_write(PAddr(POOL + at as u64), &value);
                    pool[at..at + 64].copy_from_slice(&value);
                }
                1 => {
                    let at = at & !0xffff;
                    let mut other = State::new();
                    other.colour(0, POOL + at as u64, 0xd5, [64, 32, 1], false);
                    let part = random.next(256) as u8;
                    other.set(0x814, 2 << 4).set(0x10f8, 1 << 4).set(0xd6c, 64 << 16);
                    other.set(0xd70, 32 << 16).values([(f32::from(part) / 255.0).to_bits(); 4]);
                    bench.renderer.clear(&mut other, &Clear { flags: flags(0xf, 0, 0), layers: 1 });
                    pool[at..at + 64 * 32 * 4].fill(part);
                }
                _ => {}
            }
            let index = random.next(state.blocks.len().max(1) as u32) as usize;
            let known = state.blocks.keys().nth(index).copied();
            let block = known.unwrap_or(0) + u64::from(random.next(8) == 0);
            let Some((layer, level, [x, y])) = layout.texel_in(block, &mut random) else {
                continue;
            };
            let place = layout.place(layer, level, [x, y]);
            let texel = match state.place(place) {
                Some(at) => {
                    there += 1;
                    let at = (at - POOL) as usize;
                    [pool[at], pool[at + 1], pool[at + 2], pool[at + 3]]
                }
                None => {
                    holes += 1;
                    [0; 4]
                }
            };
            header_of(bench, 5, layout.header(HOLES, layer));
            let [wide, high] = layout.level(level).0.map(|size| size as f32);
            let place = [(x as f32 + 0.5) / wide, (y as f32 + 0.5) / high, level as f32];
            let mut data = bytes_of(&place);
            data.extend((5u32 | 3 << 20).to_le_bytes());
            bench.renderer.inline_write(PAddr(CONSTANTS + 0x10), &data);
            bench.renderer.draw(&mut state, &draw);
            let seen = bench.target(COLOURS, 0, COLOUR);
            let report = bench.renderer.report();
            assert!(
                seen.as_chunks::<4>().0.iter().all(|pixel| *pixel == texel),
                "step {step}: layer {layer}, level {level}, {x}, {y}: {texel:?} {:?} {report:?}",
                &seen[..4],
            );
        }
        assert!(there > 150 && holes > 10, "{there} and {holes}");
        let used = bench.renderer.memory_use().used;
        // Each first layer that is seen makes an image, and each of the 24 has the blocks that it sees.
        assert!(used < 128 << 20, "{used:#x} bytes for 3 MiB of blocks");
    });
}

#[test]
fn a_program_writes_where_a_texture_is_mapped() {
    let layout = Layout { size: [8192, 4096], levels: 1, layers: 1, blocks: 4 };
    let small = Layout { size: [40, 72], levels: 1, layers: 1, blocks: 0 };
    each_card(&[], |bench| {
        let lines = COPY.lines().map(str::trim).filter(|line| !line.is_empty());
        let program: Vec<u8> = lines
            .flat_map(|line| {
                assemble(line).unwrap_or_else(|why| panic!("{why}")).bits().to_le_bytes()
            })
            .collect();
        bench.guest.copy_in(PAddr(PROGRAMS[0]), &program);
        let mut state = Mapped { state: State::new(), blocks: BTreeMap::new(), changes: 0 };
        let high = (VA >> 32) as u32;
        state.state.set(0x2380, 0x20).set(0x2384, high).set(0x2388, (VA + CONSTANTS) as u32);
        tables(&mut state.state);
        header_of(bench, 0, layout.header(HOLES, 0));
        header_of(bench, 1, small.header(VA + 0x28_0000, 0));
        let mut random = Random(12);
        let mut pool: Vec<u8> =
            (0..POOLED as usize * BLOCK as usize).map(|_| random.next(256) as u8).collect();
        bench.guest.copy_in(PAddr(POOL), &pool);
        // The program goes over the first 40 texels of rows, which are in every eighth block at the left.
        let across = u64::from(layout.size[0]) * 4 / 64 * (512 << 4) / BLOCK;
        let mut qmd = [0u32; 64];
        (qmd[12], qmd[13], qmd[14]) = (1, 1, 1);
        (qmd[18], qmd[19]) = (small.size[0] << 16, 1 | 1 << 16);
        (qmd[48], qmd[49]) = ((VA + PROGRAMS[0]) as u32, high);
        for step in 0..60 {
            if step % 4 == 0 {
                // Each block has memory of its own here, as two programs that write one byte race.
                let line = random.next(8);
                let to = POOL + u64::from(line + random.next(5) * 8) * BLOCK;
                bench.renderer.flush(PAddr(POOL), u64::from(POOLED) * BLOCK);
                state.map(u64::from(line) * across, (random.next(4) != 0).then_some(to));
            }
            // The second image has 72 rows, and what is copied is in both.
            let [from, to] = [0; 2].map(|_: u32| random.next(8) * 128 + random.next(72));
            let words = [from, to, 0, 0];
            let data: Vec<u8> = words.iter().flat_map(|word: &u32| word.to_le_bytes()).collect();
            bench.renderer.inline_write(PAddr(CONSTANTS + 0x10), &data);
            bench.renderer.dispatch(&mut state, &Dispatch { qmd: &qmd });
            for x in 0..small.size[0] {
                let byte_of =
                    |y| state.place(layout.place(0, 0, [x, y])).map(|at| (at - POOL) as usize);
                let texel = byte_of(from).map_or([0; 4], |at| [0, 1, 2, 3].map(|i| pool[at + i]));
                if let Some(at) = byte_of(to) {
                    pool[at..at + 4].copy_from_slice(&texel);
                }
            }
            assert_eq!(bench.renderer.report().left_out.len(), 0, "{:?}", bench.renderer.report());
            if step % 5 == 4 {
                bench.renderer.flush(PAddr(POOL), pool.len() as u64);
                let mut there = vec![0; pool.len()];
                bench.guest.copy_out(PAddr(POOL), &mut there);
                let first = there.iter().zip(&pool).position(|(a, b)| a != b);
                assert_eq!(first, None, "step {step}");
            }
        }
        assert_eq!(bench.renderer.report().launches, 60);
    });
}
