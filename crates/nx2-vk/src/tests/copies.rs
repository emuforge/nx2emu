//! Blits of the 2D class, and copies of the copy engine.

use nx2_gpu::Copy2d;

use super::*;
use crate::tiles::tests::place;

/// A surface of the 2D class.
#[derive(Clone, Copy)]
struct Image {
    at: u64,
    format: u32,
    /// Bytes of a pixel.
    bytes: usize,
    size: [u32; 2],
    /// Bytes from row to row, or 0 for blocks, and then the logarithm of their GOBs.
    pitch: u32,
    height: u32,
}

impl Image {
    fn tiles(&self) -> Tiles {
        Tiles { height: self.height, pitch: self.pitch, ..Tiles::default() }
    }

    /// Where a byte of a pixel is in memory.
    fn place(&self, x: u32, y: u32, byte: usize) -> usize {
        let across = x as usize * self.bytes + byte;
        let inside = if self.pitch != 0 {
            y as usize * self.pitch as usize + across
        } else {
            let [width, height] = self.size.map(|size| size as usize);
            place(across, y as usize, 0, width * self.bytes, height, self.tiles())
        };
        self.at as usize + inside
    }

    fn pixel(&self, memory: &[u8], x: u32, y: u32) -> Vec<u8> {
        (0..self.bytes).map(|byte| memory[self.place(x, y, byte)]).collect()
    }

    fn set(&self, state: &mut State, base: usize) {
        let at = VA + self.at;
        state.set(base, self.format).set(base + 4, u32::from(self.pitch != 0));
        state.set(base + 8, self.height << 4).set(base + 0xc, 1).set(base + 0x14, self.pitch);
        state.set(base + 0x18, self.size[0]).set(base + 0x1c, self.size[1]);
        state.set(base + 0x20, (at >> 32) as u32).set(base + 0x24, at as u32);
    }
}

/// Bits of `SET_PIXELS_FROM_MEMORY_SAMPLE_MODE`.
const CORNER: u32 = 1;
const LINEAR: u32 = 1 << 4;
const ONE: i64 = 1 << 32;

/// The registers for a blit to `to`, a place and a size, from `start`.
fn blit(
    from: &Image,
    to: &Image,
    mode: u32,
    [x, y, wide, high]: [i32; 4],
    start: [i64; 2],
    step: [i64; 2],
) -> State {
    let mut state = State::new();
    from.set(&mut state, 0x230);
    to.set(&mut state, 0x200);
    // The source has no layer, and the destination's is 0.
    state.set(0x240, 0).set(0x210, 0).set(0x2ac, 3).set(0x88c, mode);
    for (index, value) in [x, y, wide, high].into_iter().enumerate() {
        state.set(0x8b0 + index * 4, value as u32);
    }
    for (index, value) in step.into_iter().chain(start).enumerate() {
        state.set(0x8c0 + index * 8, value as u32);
        state.set(0x8c4 + index * 8, (value >> 32) as u32);
    }
    state
}

impl Bench {
    fn blit(&mut self, state: &mut State) {
        assert!(self.renderer.copy(state, Copy2d::Blit));
    }

    fn fill_random(&self, seed: u32) -> Vec<u8> {
        let mut random = Random(seed);
        let bytes: Vec<u8> = (0..MEMORY).map(|_| random.next(256) as u8).collect();
        self.guest.copy_in(PAddr(0), &bytes);
        self.renderer_forgets();
        bytes
    }

    fn renderer_forgets(&self) {
        lock(&self.renderer.inner).buffers.invalidate(PAddr(0), MEMORY);
    }

    fn memory(&mut self) -> Vec<u8> {
        self.renderer.flush(PAddr(0), MEMORY);
        let mut bytes = vec![0; MEMORY as usize];
        self.guest.copy_out(PAddr(0), &mut bytes);
        bytes
    }

    fn images(&self) -> usize {
        lock(&self.renderer.inner).targets.count()
    }
}

/// Bytes of a piece of an image that is in several.
const PIECE: u64 = 0x8000;

/// Where a byte is in memory. Behind its end are images of 8 pieces, the last of which comes first in memory.
fn scattered(at: usize) -> usize {
    let Some(at) = (at as u64).checked_sub(MEMORY) else { return at };
    let (image, offset) = (at / (8 * PIECE), at % (8 * PIECE));
    let piece = 7 - offset / PIECE;
    (0xc0_0000 + image * 16 * PIECE + piece * PIECE + offset % PIECE) as usize
}

#[test]
fn large_pixels_go_from_memory_to_memory_and_nothing_beside_them_changes() {
    each_card(&[], |bench| {
        let mut memory = bench.fill_random(1);
        let mut random = Random(2);
        for round in 0..80 {
            let (format, bytes) = [(0xc0, 16), (0xd5, 4), (0xea, 2), (0xf3, 1)][round % 4];
            let mut image = |at| {
                let size = [random.next(90) + 1, random.next(70) + 1];
                let pitch = (size[0] * bytes as u32).next_multiple_of(64) + 64;
                let pitch = if random.next(4) == 0 { pitch } else { 0 };
                Image { at, format, bytes, size, pitch, height: random.next(5) }
            };
            // Some are in several pieces of memory.
            let places = [[0x10_0000, 0x80_0000], [MEMORY, MEMORY + 8 * PIECE]][round / 4 % 2];
            let (from, to) = (image(places[0]), image(places[1]));
            let wide = random.next(from.size[0].min(to.size[0])) + 1;
            let high = random.next(from.size[1].min(to.size[1])) + 1;
            let mut inside = |size: u32, part| random.next(size - part + 1);
            let [left, top] = [inside(from.size[0], wide), inside(from.size[1], high)];
            let [x, y] = [inside(to.size[0], wide), inside(to.size[1], high)];
            // In half of the rounds only the card has some of the bytes.
            for image in [&from, &to] {
                if random.next(2) == 0 {
                    let at = scattered(image.place(0, 0, 0)) & !3;
                    let value = random.next(1 << 24);
                    bench.renderer.fill(PAddr(at as u64), 4, value);
                    memory[at..at + 4].copy_from_slice(&value.to_le_bytes());
                }
            }
            let start = [left, top].map(|at| i64::from(at) * ONE);
            let area = [x, y, wide, high].map(u32::cast_signed);
            let mut state = blit(&from, &to, CORNER, area, start, [ONE; 2]);
            state.1 = (0..16)
                .map(|piece| {
                    let at = MEMORY + piece * PIECE;
                    [at, scattered(at as usize) as u64, PIECE]
                })
                .collect();
            bench.blit(&mut state);
            let old = memory.clone();
            for (row, column) in (0..high).flat_map(|row| (0..wide).map(move |x| (row, x))) {
                for byte in 0..bytes {
                    let value = old[scattered(from.place(left + column, top + row, byte))];
                    memory[scattered(to.place(x + column, y + row, byte))] = value;
                }
            }
            assert!(bench.memory() == memory, "round {round}");
        }
        assert_eq!(bench.images(), 0);
        let [here, card] = bench.renderer.report().copies;
        assert!(here > 20 && card > 10, "{here} {card}");
    });
}

/// The channels of a pixel of 8 bits each, red first.
fn channels(image: &Image, memory: &[u8], x: u32, y: u32) -> [f64; 4] {
    let pixel = image.pixel(memory, x, y);
    let order = if image.format == 0xcf { [2, 1, 0, 3] } else { [0, 1, 2, 3] };
    order.map(|at| f64::from(pixel[at]))
}

#[test]
fn a_blit_scales_filters_and_converts() {
    each_card(&[], |bench| {
        let memory = bench.fill_random(3);
        let mut random = Random(4);
        for round in 0..60u64 {
            let (from, to) = [(0xd5, 0xcf), (0xcf, 0xd5), (0xd5, 0xd5)][round as usize % 3];
            let mut image = |at, format| {
                let size = [random.next(60) + 4, random.next(60) + 4];
                Image { at, format, bytes: 4, size, pitch: 0, height: random.next(3) }
            };
            let from = image(0x10_0000 + round * 0x1_0000, from);
            let to = image(0x80_0000 + round * 0x1_0000, to);
            let mode = random.next(2) | random.next(2) << 4;
            let mut fixed = |most: u32| {
                i64::from(random.next(most)) << 32 | i64::from(random.next(1 << 16)) << 16
            };
            // Behind the point are values that both the filter and the model have exactly.
            let step = [fixed(3) + ONE / 8, fixed(3) + ONE / 8];
            let start = [fixed(8), fixed(8)];
            let area = [-3, 2, to.size[0].cast_signed(), to.size[1].cast_signed() / 2 + 1];
            let mut state = blit(&from, &to, mode, area, start, step);
            let clip = [1, 3, to.size[0] / 2 + 2, 40];
            let is_clipped = random.next(2);
            state.set(0x290, is_clipped);
            clip.into_iter().enumerate().for_each(|(i, v)| _ = state.set(0x280 + i * 4, v));
            bench.blit(&mut state);
            let after = bench.memory();
            for y in 0..to.size[1] {
                for x in 0..to.size[0] {
                    let at = [i64::from(x) - i64::from(area[0]), i64::from(y) - i64::from(area[1])];
                    let is_in = (0..2).all(|i| (0..i64::from(area[i + 2])).contains(&at[i]))
                        && (is_clipped == 0
                            || (clip[0]..clip[0] + clip[2]).contains(&x)
                                && (clip[1]..clip[1] + clip[3]).contains(&y));
                    if !is_in {
                        assert_eq!(to.pixel(&after, x, y), to.pixel(&memory, x, y), "{x} {y}");
                        continue;
                    }
                    let texel = |x: i64, y: i64| {
                        let most = from.size.map(|size| i64::from(size) - 1);
                        let (x, y) = (x.clamp(0, most[0]), y.clamp(0, most[1]));
                        channels(&from, &memory, x as u32, y as u32)
                    };
                    let middle = if mode & CORNER != 0 { 0.0 } else { 0.5 };
                    let place = [0, 1].map(|i| {
                        let one = ONE as f64;
                        start[i] as f64 / one + step[i] as f64 / one * (at[i] as f64 + middle)
                    });
                    let expected = if mode & LINEAR != 0 {
                        let [u, v] = place.map(|at| at - 0.5);
                        let [a, b] = [u, v].map(|at| at - at.floor());
                        let [i, j] = [u, v].map(|at| at.floor() as i64);
                        let rows = [(0, 1.0 - b), (1, b)];
                        let mut sum = [0.0; 4];
                        for (down, high) in rows {
                            for (right, wide) in [(0, 1.0 - a), (1, a)] {
                                let texel = texel(i + right, j + down);
                                (0..4).for_each(|c| sum[c] += texel[c] * high * wide);
                            }
                        }
                        sum
                    } else {
                        texel(place[0].floor() as i64, place[1].floor() as i64)
                    };
                    let got = channels(&to, &after, x, y);
                    // Vulkan hardware linear filtering quantizes subtexel weights to 8 bits,
                    // allowing up to 1.0 ULP error on 8-bit UNORM channels.
                    let most = if mode & LINEAR != 0 { 1.0 } else { 0.0 };
                    for c in 0..4 {
                        assert!(
                            (got[c] - expected[c]).abs() <= most,
                            "round {round} mode {mode:#x} {x} {y}: {got:?}, not {expected:?}"
                        );
                    }
                }
            }
        }
    });
}

#[test]
fn what_was_drawn_is_copied_on_the_card_also_into_a_level_of_an_array() {
    each_card(&[], |bench| {
        let memory = bench.fill_random(5);
        let (at, size) = (0x10_0000, [64u32, 48]);
        let from = Image { at, format: 0xd5, bytes: 4, size, pitch: 0, height: 0 };
        let mut state = State::new();
        state.colour(0, at, 0xd5, [64, 48, 1], false);
        state.values([1.0f32, 0.0, 1.0, 1.0].map(f32::to_bits));
        bench.renderer.clear(&mut state, &Clear { flags: flags(0xf, 0, 0), layers: 1 });
        // An array of 3 with 3 levels: 128 x 96, 64 x 48 and 32 x 24.
        let shape = Shape {
            at: PAddr(0x80_0000),
            format: vk::Format::R8G8B8A8_UNORM,
            width: 128,
            height: 96,
            layers: 3,
            volume: false,
            levels: 3,
            tiles: Tiles { height: 2, ..Tiles::default() },
            low_stencil: false,
            is_exact: true,
            keeps_pixels: false,
        };
        let array = {
            let mut inner = lock(&bench.renderer.inner);
            let bytes = shape.bytes();
            let size = bytes.end - bytes.start;
            let place = Place::new(vec![Piece { start: 0, at: Some(bytes.start), size }]);
            inner.shaped(shape, Arc::new(place), None, [false; 2]).unwrap().unwrap()
        };
        let images = bench.images();
        let layer = shape.step() + shape.level_bytes(0);
        let height = shape.rows(1).2.height;
        let to = Image { at: 0x80_0000 + layer, height, ..from };
        bench.blit(&mut blit(&from, &to, CORNER, [8, 4, 20, 10], [0; 2], [ONE; 2]));
        assert_eq!(bench.images(), images, "the level is a part of the array");
        assert!(lock(&bench.renderer.inner).targets.is_only_here(array));
        let after = bench.memory();
        for y in 0..48 {
            for x in 0..64 {
                let is_in = (8..28).contains(&x) && (4..14).contains(&y);
                let old = to.pixel(&memory, x, y);
                let expected = if is_in { vec![0xff, 0, 0xff, 0xff] } else { old };
                assert_eq!(to.pixel(&after, x, y), expected, "{x} {y}");
            }
        }
        let start = to.at as usize;
        assert!(after[0x80_0000..start] == memory[0x80_0000..start]);
        // From one level to the next, with half of the size.
        let half = Image { at: to.at + shape.level_bytes(1), size: [32, 24], ..to };
        let half = Image { height: shape.rows(2).2.height, ..half };
        bench.blit(&mut blit(&to, &half, CORNER | LINEAR, [0, 0, 32, 24], [ONE; 2], [ONE * 2; 2]));
        assert_eq!(bench.images(), images);
        let last = bench.memory();
        let sum = |x: u32, y: u32, byte: usize| -> f64 {
            let four = [(0, 0), (1, 0), (0, 1), (1, 1)];
            four.map(|(a, b)| f64::from(last[to.place(x * 2 + a, y * 2 + b, byte)])).iter().sum()
        };
        for (x, y) in (0..24).flat_map(|y| (0..32).map(move |x| (x, y))) {
            for (byte, got) in half.pixel(&last, x, y).into_iter().enumerate() {
                assert!((f64::from(got) - sum(x, y, byte) / 4.0).abs() <= 0.52, "{x} {y}");
            }
        }
    });
}

#[test]
fn a_blit_that_is_not_supported_is_said() {
    each_card(&["graphics card: a blit with operation 1 is not supported yet"], |bench| {
        let image = Image { at: 0, format: 0xd5, bytes: 4, size: [4, 4], pitch: 0, height: 0 };
        let mut state = blit(&image, &image, 0, [0, 0, 4, 4], [0; 2], [ONE; 2]);
        state.set(0x2ac, 1);
        assert!(!bench.renderer.copy(&mut state, Copy2d::Blit));
    });
}

#[test]
fn an_image_is_the_same_when_the_card_loads_it_as_when_the_processor_does() {
    use vk::Format as F;
    each_card(&[], |bench| {
        bench.fill_random(6);
        let mut random = Random(7);
        for (round, format) in [
            F::R8G8B8A8_UNORM,
            F::R16_UINT,
            F::BC1_RGBA_UNORM_BLOCK,
            F::BC7_UNORM_BLOCK,
            F::ASTC_4X4_UNORM_BLOCK,
            F::ASTC_8X5_UNORM_BLOCK,
        ]
        .into_iter()
        .cycle()
        .take(18)
        .enumerate()
        {
            let at = 0x10_0000 + (random.next(4) << 9);
            let [width, height] = [random.next(100) * 2 + 10, random.next(120) + 1];
            let old = random.next(2) == 0;
            let tiles = Tiles { height: random.next(5), old, ..Tiles::default() };
            let volume = round % 5 == 4 && format::block(format) == [1, 1];
            let layers = random.next(4) + 1;
            let shape = Shape {
                at: PAddr(at.into()),
                format,
                width,
                height,
                layers,
                volume,
                levels: random.next(4) + 1,
                tiles,
                low_stencil: false,
                is_exact: true,
                keeps_pixels: false,
            };
            let load = |bench: &Bench| {
                let bytes = shape.bytes();
                let size = bytes.end - bytes.start;
                let place = Place::new(vec![Piece { start: 0, at: Some(bytes.start), size }]);
                let mut inner = lock(&bench.renderer.inner);
                let index = inner.shaped(shape, Arc::new(place), None, [false; 2]);
                let index = index.unwrap().unwrap();
                let Inner { targets, recorder, .. } = &mut *inner;
                targets.target(index).read_all(recorder).unwrap()
            };
            let from = u64::from(at) + shape.bytes().end / 3 % 0x400 * 16;
            bench.renderer.fill(PAddr(from), 0x100, random.next(1 << 24));
            let card = load(bench);
            bench.renderer.flush(PAddr(0), MEMORY);
            {
                let mut inner = lock(&bench.renderer.inner);
                let Inner { targets, recorder, .. } = &mut *inner;
                targets.forget_all(recorder);
            }
            assert!(card == load(bench), "round {round}, {shape:?}");
        }
    });
}

/// One side of a copy of the copy engine.
struct Rows {
    at: u64,
    tiles: Tiles,
    /// Pixels of a row, rows, slices.
    size: [u32; 3],
    /// The first pixel, its row and the slice.
    first: [u32; 3],
}

impl Rows {
    /// Where a byte of a row is in memory.
    fn place(&self, one: u32, x: u32, y: u32) -> usize {
        let across = (self.first[0] * one + x) as usize;
        let y = (self.first[1] + y) as usize;
        let inside = if self.tiles.pitch != 0 {
            y * self.tiles.pitch as usize + across
        } else {
            let [row, height] = [self.size[0] * one, self.size[1]].map(|size| size as usize);
            place(across, y, self.first[2] as usize, row, height, self.tiles)
        };
        scattered(self.at as usize + inside)
    }

    /// The registers of a side, whose address is at `at`.
    fn set(&self, state: &mut State, at: usize, pitch: usize, blocks: usize, origin: usize) {
        let address = VA + self.at;
        state.set(at, (address >> 32) as u32).set(at + 4, address as u32);
        state.set(pitch, self.tiles.pitch);
        let block = 1 << 12 | self.tiles.depth << 8 | self.tiles.height << 4;
        let [width, height, depth] = self.size;
        for (index, value) in [block, width, height, depth, self.first[2]].into_iter().enumerate() {
            state.set(blocks + index * 4, value);
        }
        state.set(origin, self.first[0]).set(origin + 4, self.first[1]);
    }
}

#[test]
fn the_copy_engine_copies_remaps_and_fills_between_rows_and_blocks() {
    each_card(&[], |bench| {
        let mut memory = bench.fill_random(3);
        let mut random = Random(4);
        let mut were_newer = 0;
        for round in 0..240u32 {
            // Bytes of a component, and components of a pixel on both sides.
            let kind = round % 4;
            let (part, parts) = match kind {
                0 => (1, [1; 2]),
                1 => (random.next(4) + 1, [random.next(4) + 1; 2]),
                _ => (random.next(4) + 1, [random.next(4) + 1, random.next(4) + 1]),
            };
            let one = parts.map(|parts| parts * part);
            let length = (random.next(160) + 1) * if random.next(2) == 0 { 4 } else { 1 };
            let lines = random.next(60) + 1;
            let mut side = |at: u64, one: u32| {
                let first = [random.next(9), random.next(9), 0];
                if random.next(2) == 0 {
                    let gap = random.next(3) * 4 + random.next(2);
                    let tiles = Tiles { pitch: length * one + gap, ..Tiles::default() };
                    let at = at + u64::from(random.next(9));
                    return Rows { at, tiles, size: [0; 3], first: [0; 3] };
                }
                let tiles =
                    Tiles { height: random.next(3), depth: random.next(2), ..Tiles::default() };
                let depth = random.next(2) + 1;
                let first = [first[0] * (4 >> (round & 1)), first[1], random.next(depth)];
                let size = [first[0] + length + random.next(9), first[1] + lines + 1, depth];
                Rows { at, tiles, size, first }
            };
            let places = [[0x10_0000, 0x80_0000], [MEMORY, MEMORY + 8 * PIECE]];
            // The images in pieces have to be small.
            let is_small = length * 16 * 80 < 7 * PIECE as u32 / 2;
            let places = places[usize::from(is_small && round / 4 % 2 == 1)];
            let (from, to) = (side(places[0], one[0]), side(places[1], one[1]));
            let constants = [random.next(1 << 24) | 0x5a00_0000, random.next(1 << 24)];
            let wanted: Vec<u32> = (0..parts[1])
                .map(|at| match kind {
                    1 => at,
                    2 => [random.next(parts[0]), 4, 5, 6][random.next(4) as usize],
                    _ => 4,
                })
                .collect();
            for side in [&from, &to] {
                if random.next(2) == 0 {
                    let at = side.place(1, 0, 0) & !3;
                    let value = random.next(1 << 24);
                    bench.renderer.fill(PAddr(at as u64), 4, value);
                    memory[at..at + 4].copy_from_slice(&value.to_le_bytes());
                }
            }
            let mut state = State::new();
            state.1 = (0..16)
                .map(|piece| {
                    let at = MEMORY + piece * PIECE;
                    [at, scattered(at as usize) as u64, PIECE]
                })
                .collect();
            from.set(&mut state, 0x400, 0x410, 0x728, 0x744);
            to.set(&mut state, 0x408, 0x414, 0x70c, 0x74c);
            let is_linear = [&from, &to].map(|side| u32::from(side.tiles.pitch != 0));
            let is_remapped = u32::from(kind != 0);
            let launch = 2 | is_linear[0] << 7 | is_linear[1] << 8 | 1 << 9 | is_remapped << 10;
            let mut how = (part - 1) << 16 | (parts[0] - 1) << 20 | (parts[1] - 1) << 24;
            for (at, from) in wanted.iter().enumerate() {
                how |= from << (4 * at);
            }
            state.set(0x300, launch).set(0x418, length).set(0x41c, lines);
            state.set(0x700, constants[0]).set(0x704, constants[1]).set(0x708, how);
            assert!(bench.renderer.copy(&mut state, Copy2d::Copy), "round {round}");
            let old = memory.clone();
            for (y, x) in (0..lines).flat_map(|y| (0..length).map(move |x| (y, x))) {
                for (at, wanted) in wanted.iter().enumerate() {
                    for byte in 0..part {
                        let target = to.place(one[1], x * one[1] + at as u32 * part + byte, y);
                        let source = if kind == 0 { 0 } else { *wanted };
                        memory[target] = match source {
                            0..4 => old[from.place(one[0], x * one[0] + source * part + byte, y)],
                            4 | 5 => constants[source as usize - 4].to_le_bytes()[byte as usize],
                            _ => continue,
                        };
                    }
                }
            }
            // Before memory is asked for, it is right wherever the renderer does not say otherwise.
            let mut plain = vec![0; memory.len()];
            bench.guest.copy_out(PAddr(0), &mut plain);
            for range in bench.renderer.newer() {
                let range = range.start as usize..range.end as usize;
                were_newer += range.len();
                plain[range.clone()].copy_from_slice(&memory[range]);
            }
            assert!(plain == memory, "round {round}");
            assert!(bench.memory() == memory, "round {round}");
        }
        assert!(were_newer > 0);
        assert_eq!(bench.images(), 0);
        let [here, card] = bench.renderer.report().copies;
        assert!(here > 20 && card > 20, "{here} {card}");
    });
}

#[test]
fn a_copy_takes_what_was_drawn_and_an_image_shows_what_was_copied() {
    each_card(&[], |bench| {
        // A drawn target goes to rows, and from there into another image that is on the card already.
        let size = [100, 40];
        let clear = |at: u64, value: f32| {
            let mut state = State::new();
            state.colour(0, at, 0xd5, [size[0], size[1], 1], false);
            state.set(0x814, 2 << 4).set(0x10f8, 1 << 4);
            state.set(0xd6c, size[0] << 16).set(0xd70, size[1] << 16);
            state.values([value.to_bits(); 4]);
            state
        };
        for (at, value) in [(0x1_0000, 1.0), (0x4_0000, 0.0)] {
            let all = Clear { flags: flags(0xf, 0, 0), layers: 1 };
            bench.renderer.clear(&mut clear(at, value), &all);
        }
        let blocks = |at, first| Rows {
            at,
            tiles: Tiles { height: 2, ..Tiles::default() },
            size: [size[0] * 4, size[1], 1],
            first,
        };
        let pitch = 0x200;
        let rows = |at| Rows {
            at,
            tiles: Tiles { pitch, ..Tiles::default() },
            size: [0; 3],
            first: [0; 3],
        };
        let mut copy = |from: &Rows, to: &Rows| {
            let mut state = State::new();
            from.set(&mut state, 0x400, 0x410, 0x728, 0x744);
            to.set(&mut state, 0x408, 0x414, 0x70c, 0x74c);
            let is_linear = [from, to].map(|side| u32::from(side.tiles.pitch != 0));
            state.set(0x300, 2 | is_linear[0] << 7 | is_linear[1] << 8 | 1 << 9);
            state.set(0x418, 40).set(0x41c, 5);
            assert!(bench.renderer.copy(&mut state, Copy2d::Copy));
        };
        copy(&blocks(0x1_0000, [16, 3, 0]), &rows(0x8_0000));
        copy(&rows(0x8_0000), &blocks(0x4_0000, [80, 7, 0]));
        assert_eq!(bench.renderer.report().copies, [0, 2]);
        // The next clear of a pixel uses the image, which is loaded then.
        let mut state = clear(0x4_0000, 0.0);
        state.set(0xd6c, 1 << 16).set(0xd70, 1 << 16);
        bench.renderer.clear(&mut state, &Clear { flags: flags(0xf, 0, 0), layers: 1 });
        let shown = bench.target(0x4_0000, 0, COLOUR);
        for (at, byte) in shown.iter().enumerate() {
            let (x, y) = (at as u32 % 400, at as u32 / 400);
            let is_copied = (80..120).contains(&x) && (7..12).contains(&y);
            assert_eq!(*byte, if is_copied { 0xff } else { 0 }, "{x} {y}");
        }
    });
}
