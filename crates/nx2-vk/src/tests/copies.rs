//! Blits of the 2D class.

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

#[test]
fn large_pixels_go_from_memory_to_memory_and_nothing_beside_them_changes() {
    each_card(&[], |bench| {
        let mut memory = bench.fill_random(1);
        let mut random = Random(2);
        for round in 0..40 {
            let (format, bytes) = [(0xc0, 16), (0xd5, 4), (0xea, 2), (0xf3, 1)][round % 4];
            let mut image = |at| {
                let size = [random.next(90) + 1, random.next(70) + 1];
                let pitch = (size[0] * bytes as u32).next_multiple_of(64) + 64;
                let pitch = if random.next(4) == 0 { pitch } else { 0 };
                Image { at, format, bytes, size, pitch, height: random.next(5) }
            };
            let (from, to) = (image(0x10_0000), image(0x80_0000));
            let wide = random.next(from.size[0].min(to.size[0])) + 1;
            let high = random.next(from.size[1].min(to.size[1])) + 1;
            let [left, top] =
                [random.next(from.size[0] - wide + 1), random.next(from.size[1] - high + 1)];
            let [x, y] = [random.next(to.size[0] - wide + 1), random.next(to.size[1] - high + 1)];
            let start = [left, top].map(|at| i64::from(at) * ONE);
            let area = [x, y, wide, high].map(u32::cast_signed);
            bench.blit(&mut blit(&from, &to, CORNER, area, start, [ONE; 2]));
            let old = memory.clone();
            for row in 0..high {
                for column in 0..wide {
                    let pixel = from.pixel(&old, left + column, top + row);
                    for (byte, value) in pixel.into_iter().enumerate() {
                        memory[to.place(x + column, y + row, byte)] = value;
                    }
                }
            }
            assert!(bench.memory() == memory, "round {round}");
        }
        assert_eq!(bench.images(), 0);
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
                    let most = if mode & LINEAR != 0 { 0.52 } else { 0.0 };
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
