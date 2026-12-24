//! ASTC textures, which the card's program makes pixels of.

use std::collections::BTreeMap;

use super::draws::*;
use super::holes::{BLOCK, HOLES, Mapped, POOL, tables};
use super::samplers::seen;
use super::*;

/// The numbers of the formats and the pixels of their blocks.
const SIDES: [(u32, [u32; 2]); 14] = [
    (0x40, [4, 4]),
    (0x50, [5, 4]),
    (0x41, [5, 5]),
    (0x51, [6, 5]),
    (0x42, [6, 6]),
    (0x55, [8, 5]),
    (0x52, [8, 6]),
    (0x44, [8, 8]),
    (0x56, [10, 5]),
    (0x57, [10, 6]),
    (0x53, [10, 8]),
    (0x45, [10, 10]),
    (0x54, [12, 10]),
    (0x46, [12, 12]),
];

/// Takes the nearest texel.
const NEAREST: [u32; 8] = [2 | 2 << 3 | 2 << 6, 1 | 1 << 4 | 2 << 6, 0, 0, 0, 0, 0, 0];

/// A header with colours as they are. The size is in pixels.
fn header(format: u32, at: u64, size: [u32; 2], blocks: u32, layers: u32) -> [u32; 8] {
    [
        format | 0x2492 << 7 & 0x7_ff80 | 2 << 19 | 3 << 22 | 4 << 25 | 5 << 28,
        at as u32,
        (at >> 32) as u32 | 3 << 21,
        blocks << 3,
        (size[0] - 1) | if layers == 1 { 1 } else { 5 } << 23,
        (size[1] - 1) | (layers - 1) << 16 | 1 << 31,
        0,
        0,
    ]
}

/// A block of 4 x 4 with two colours of 8 bits for each part and a weight of 2 bits for each pixel, and its pixels.
fn block(random: &mut Random) -> (u128, [[u8; 4]; 16]) {
    // The grid of weights is 4 x 4, there is one pair of colours, and they are given as they are, without alpha.
    let mut bits = 0x42 | 8 << 13;
    let mut ends = [[0u32; 3]; 2];
    for part in 0..3 {
        let (a, b) = (random.next(256), random.next(256));
        // The second colour is not the darker one. Otherwise they are turned around.
        (ends[0][part], ends[1][part]) = (a.min(b), a.max(b));
        bits |= u128::from(ends[0][part]) << (17 + part * 16);
        bits |= u128::from(ends[1][part]) << (25 + part * 16);
    }
    let mut pixels = [[0xff; 4]; 16];
    for (index, pixel) in pixels.iter_mut().enumerate() {
        let weight = random.next(4);
        // Weights go down from the last bit, the lowest bit of each first.
        bits |= u128::from(weight & 1) << (127 - index * 2);
        bits |= u128::from(weight >> 1) << (126 - index * 2);
        let weight = [0, 21, 43, 64][weight as usize];
        for part in 0..3 {
            let sum = ends[0][part] * 257 * (64 - weight) + ends[1][part] * 257 * weight;
            pixel[part] = ((sum + 32) / 64 / 257) as u8;
        }
    }
    (bits, pixels)
}

/// A block of one colour.
fn plain(colour: [u8; 4]) -> [u8; 16] {
    let parts = u64::from_le_bytes(std::array::from_fn(|i| colour[i / 2]));
    (u128::from(parts) << 64 | 0xffff_ffff_ffff_fdfc).to_le_bytes()
}

#[test]
fn blocks_become_the_pixels_that_the_format_says() {
    const IMAGE: u64 = 0x26_0000;
    // 11 x 7 blocks, of which the last ones go over the edges.
    let size = [43, 26];
    each_card(&[], |bench| {
        let mut state = drawing(&bench.guest);
        tables(&mut state);
        let mut random = Random(77);
        let tiles = Tiles { height: 1, ..Tiles::default() };
        let mut memory = vec![0; 0x2000];
        let mut texels = vec![[0; 4]; 44 * 28];
        for (x, y) in (0..7).flat_map(|y| (0..11).map(move |x| (x, y))) {
            let (bits, pixels) = block(&mut random);
            let at = crate::tiles::tests::place(x * 16, y, 0, 11 * 16, 7, tiles);
            memory[at..at + 16].copy_from_slice(&bits.to_le_bytes());
            for (index, pixel) in pixels.into_iter().enumerate() {
                texels[(y * 4 + index / 4) * 44 + x * 4 + index % 4] = pixel;
            }
        }
        bench.guest.copy_in(PAddr(IMAGE), &memory);
        let header = header(0x40, VA + IMAGE, size, 1, 1);
        for step in 0..80 {
            let (x, y) = (random.next(size[0]), random.next(size[1]));
            let place = [(x as f32 + 0.5) / size[0] as f32, (y as f32 + 0.5) / size[1] as f32];
            let pixel = seen(bench, &mut state, header, NEAREST, place);
            let wanted = texels[(y * 44 + x) as usize];
            // The card's program rounds, and the formula cuts off.
            assert!(
                pixel.iter().zip(&wanted).all(|(a, b)| a.abs_diff(*b) <= 1),
                "step {step}: {x}, {y}: {wanted:?} {pixel:?}"
            );
        }
    });
}

#[test]
fn random_blocks_become_what_another_decoder_makes_of_them() {
    const IMAGE: u64 = 0x80_0000;
    // One GOB high, so that each GOB is 4 x 8 blocks of the format.
    let (wide, tall) = (128, 128);
    each_card(&[], |bench| {
        let mut state = drawing(&bench.guest);
        tables(&mut state);
        let mut random = Random(23);
        for (format, side) in SIDES {
            let rows: Vec<u8> = (0..wide * tall * 16).map(|_| random.next(256) as u8).collect();
            let mut memory = vec![0; rows.len()];
            for (at, piece) in rows.as_chunks::<16>().0.iter().enumerate() {
                let (x, y) = (at % wide * 16, at / wide);
                let place = crate::tiles::tests::place(x, y, 0, wide * 16, tall, Tiles::default());
                memory[place..place + 16].copy_from_slice(piece);
            }
            let at = PAddr(IMAGE);
            bench.renderer.inline_write(at, &memory);
            let size = [wide as u32 * side[0], tall as u32 * side[1]];
            seen(bench, &mut state, header(format, VA + IMAGE, size, 0, 1), NEAREST, [0.5; 2]);
            let mut inner = bench.renderer.inner.lock().unwrap();
            let Inner { recorder, targets, .. } = &mut *inner;
            let pixels = targets.read_any(recorder, at, 0, COLOUR).unwrap();
            // An image of the next size is another one at the same place.
            targets.forget_all(recorder);
            drop(inner);
            let mut model = vec![0; pixels.len()];
            super::astc_model::decode(&rows, side, size, &mut model);
            let line = size[0] as usize * 4;
            let mut same = 0;
            for (number, _) in rows.as_chunks::<16>().0.iter().enumerate() {
                let (x, y) = (number % wide, number / wide);
                let lines = (0..side[1] as usize).map(|row| {
                    let start = (y * side[1] as usize + row) * line + x * side[0] as usize * 4;
                    start..start + side[0] as usize * 4
                });
                let lines: Vec<_> = lines.collect();
                // The model gives zeros for a block without colours of 8 bits.
                if lines.iter().all(|line| model[line.clone()].iter().all(|byte| *byte == 0)) {
                    continue;
                }
                same += 1;
                for line in lines {
                    let both = pixels[line.clone()].iter().zip(&model[line.clone()]);
                    assert!(
                        both.clone().all(|(a, b)| a.abs_diff(*b) <= 1),
                        "{side:?}, block {number} {:032x}: {:?} {:?}",
                        u128::from_le_bytes(rows.as_chunks::<16>().0[number]),
                        &pixels[line.clone()],
                        &model[line]
                    );
                }
            }
            assert!(same > 300, "{side:?}: only {same} blocks have colours");
        }
    });
}

#[test]
fn an_image_with_holes_can_have_blocks_too() {
    // 512 x 1024 blocks of 8 x 8 in each of 8 layers. The program sees the first layer.
    let size = [4096, 8192];
    let (row, rows) = (512 * 16, 1024);
    let tiles = Tiles { height: 4, ..Tiles::default() };
    each_card(&[], |bench| {
        let mut state =
            Mapped { state: drawing(&bench.guest), blocks: BTreeMap::new(), changes: 0 };
        tables(&mut state.state);
        let mut random = Random(5);
        let mut colours = vec![[0u8; 4]; (BLOCK / 16) as usize * 8];
        let mut memory = Vec::new();
        for colour in &mut colours {
            *colour = std::array::from_fn(|_| random.next(256) as u8);
            memory.extend(plain(*colour));
        }
        bench.guest.copy_in(PAddr(POOL), &memory);
        let header = header(0x44, HOLES, size, 4, 8);
        let mut there_count = 0;
        for step in 0..60 {
            let block = u64::from(random.next(128));
            let to = POOL + u64::from(random.next(8)) * BLOCK;
            state.map(block, Some(to));
            if step % 3 == 0 {
                let index = random.next(colours.len() as u32) as usize;
                colours[index] = std::array::from_fn(|_| random.next(256) as u8);
                let at = PAddr(POOL + index as u64 * 16);
                bench.renderer.inline_write(at, &plain(colours[index]));
            }
            // A pixel of a block of the format that is in the mapped memory, and then one anywhere.
            let (x, y) = if step % 2 == 0 {
                let place = block * BLOCK / (512 << 4);
                let across = row as u64 / 64;
                let left = (place % across) as u32 * 4 + random.next(4);
                (left * 8 + random.next(8), (place / across) as u32 * 1024 + random.next(1024))
            } else {
                (random.next(size[0]), random.next(size[1]))
            };
            let at = crate::tiles::tests::place(
                x as usize / 8 * 16,
                y as usize / 8,
                0,
                row,
                rows,
                tiles,
            );
            let at = at as u64;
            let there = state.blocks.get(&(at / BLOCK));
            there_count += u32::from(there.is_some());
            let wanted =
                there.map_or([0; 4], |to| colours[((to + at % BLOCK - POOL) / 16) as usize]);
            let place = [(x as f32 + 0.5) / size[0] as f32, (y as f32 + 0.5) / size[1] as f32];
            let pixel = seen(bench, &mut state, header, NEAREST, place);
            // BC3 has 5, 6 and 5 bits for a colour, and 8 for the rest.
            let off = [0, 1, 2, 3].map(|part| pixel[part].abs_diff(wanted[part]));
            let most = [5, 3, 5, 0];
            assert!(
                (0..4).all(|i| off[i] <= most[i]),
                "step {step}: {x}, {y}: {pixel:?} {wanted:?}"
            );
        }
        let used = bench.renderer.memory_use().used;
        assert!(there_count > 30);
        assert!(bench.renderer.inner.lock().unwrap().targets.sparse_bytes() != 0);
        // The buffers for pixels and blocks have 80 MiB, and the A750 needs 12 more. llvmpipe takes 1 MiB for each block.
        assert!(used < 288 << 20, "{used:#x} bytes");
    });
}

#[test]
fn a_large_image_is_bc3_and_close_to_its_pixels() {
    // 4 x 4 pixels for each of 1024 x 1026 blocks, all of whose memory is the same 512 KiB again and again. The size and
    // the last strip are not multiples of what is decoded at once.
    let size = [4094u32, 4101];
    let (row, rows) = (1024 * 16, 1026);
    let tiles = Tiles { height: 4, ..Tiles::default() };
    each_card(&[], |bench| {
        let mut state =
            Mapped { state: drawing(&bench.guest), blocks: BTreeMap::new(), changes: 0 };
        tables(&mut state.state);
        let mut random = Random(99);
        let made: Vec<_> = (0..BLOCK / 16 * 8).map(|_| block(&mut random)).collect();
        let memory: Vec<u8> = made.iter().flat_map(|(bits, _)| bits.to_le_bytes()).collect();
        bench.guest.copy_in(PAddr(POOL), &memory);
        for number in 0..0x120 {
            state.map(number, Some(POOL + number * 5 % 8 * BLOCK));
        }
        let header = header(0x40, HOLES, size, 4, 1);
        for step in 0..60 {
            // The last pixels too.
            let [x, y] =
                size.map(
                    |size| if step % 5 == 0 { size - 1 - step / 5 % 4 } else { random.next(size) },
                );
            let at = crate::tiles::tests::place(
                x as usize / 4 * 16,
                y as usize / 4,
                0,
                row,
                rows,
                tiles,
            ) as u64;
            let to = state.blocks[&(at / BLOCK)] + at % BLOCK - POOL;
            let pixels = &made[(to / 16) as usize].1;
            let wanted = pixels[(y % 4 * 4 + x % 4) as usize];
            let place = [(x as f32 + 0.5) / size[0] as f32, (y as f32 + 0.5) / size[1] as f32];
            let pixel = seen(bench, &mut state, header, NEAREST, place);
            for part in 0..4 {
                // Both ends are moved in by a sixteenth, with a third of the way between colours and a seventh between alphas.
                let range = pixels.iter().map(|p| p[part]).max().unwrap()
                    - pixels.iter().map(|p| p[part]).min().unwrap();
                let most = if part == 3 { range / 14 + 2 } else { range / 4 + 6 };
                assert!(
                    pixel[part].abs_diff(wanted[part]) <= most,
                    "step {step}: {x}, {y}, part {part}: {pixel:?} {wanted:?}, {range}"
                );
            }
        }
        let used = bench.renderer.inner.lock().unwrap().recorder.memory.taken;
        // 16 MiB for the image. Its pixels would have 64.
        assert!(used < 112 << 20, "{used:#x}");
    });
}
