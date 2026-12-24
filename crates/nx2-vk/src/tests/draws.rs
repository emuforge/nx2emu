//! Draws, and targets that are loaded from guest memory. The programs are ours, and the pixels are worked out here.

use nx2_gpu::{DrawKind, IndexFormat};
use nx2_shader::isa::assemble;

use super::*;
use crate::tiles;

const SIZE: [u32; 2] = [64, 48];
const COLOURS: u64 = 0;
const DEPTHS: u64 = 0x10_0000;
const PROGRAMS: [u64; 2] = [0x20_0000, 0x20_1000];
const VERTICES: u64 = 0x21_0000;
const INDICES: u64 = 0x22_0000;
const CONSTANTS: u64 = 0x23_0000;

/// The place goes through, and the colour is in bank 3.
const VERTEX: &str = "
    ALD R0, RZ, 0x80, RZ, more=0x3
    AST RZ, 0x70, RZ, R0, more=0x3
    EXIT PT";
const PIXEL: &str = "
    FADD R0, RZ, c[0x3][0x10]
    FADD R1, RZ, c[0x3][0x14]
    FADD R2, RZ, c[0x3][0x18]
    FADD R3, RZ, c[0x3][0x1c]
    EXIT PT";

/// Puts a program with its header into memory.
fn put_program(guest: &PhysicalMemory, at: u64, text: &str, header: [u32; 32]) {
    let mut bytes: Vec<u8> = header.iter().flat_map(|word| word.to_le_bytes()).collect();
    for line in text.lines().map(str::trim).filter(|line| !line.is_empty()) {
        let bits = assemble(line).unwrap_or_else(|error| panic!("{error}")).bits();
        bytes.extend(bits.to_le_bytes());
    }
    guest.copy_in(PAddr(at), &bytes);
}

/// The state that a program for the console sets once.
fn drawing(guest: &PhysicalMemory) -> State {
    put_program(guest, PROGRAMS[0], VERTEX, [0; 32]);
    let mut header = [0; 32];
    header[18] = 0xf;
    put_program(guest, PROGRAMS[1], PIXEL, header);
    let mut state = State::new();
    let [width, height] = SIZE;
    state.colour(0, COLOURS, 0xd5, [width, height, 1], false);
    state.depth(DEPTHS, 0x0a, [width, height, 1]);
    state.set(0x121c, 1).set(0xff4, width << 16).set(0xff8, height << 16);
    let high = (VA >> 32) as u32;
    for (index, at) in [(1, PROGRAMS[0]), (5, PROGRAMS[1])] {
        let base = 0x2000 + index * 0x40;
        state.set(base, 1 | (index as u32) << 4).set(base + 0x14, high);
        state.set(base + 0x18, (VA + at) as u32);
    }
    // Attribute 0 is four floats from stream 0.
    state.set(0x1160, 1 << 21 | 7 << 27).set(0x1c00, 1 << 12 | 16);
    state.set(0x1c04, high).set(0x1c08, (VA + VERTICES) as u32).set(0x604, 0x1_0000);
    state.set(0x17c8, high).set(0x17cc, (VA + INDICES) as u32);
    state.set(0x17d0, high).set(0x17d4, (VA + INDICES) as u32 + 0xffff);
    state.set(0x2380, 0x20).set(0x2384, high).set(0x2388, (VA + CONSTANTS) as u32);
    // The viewport is the target with y down, and depths from -1 to 1 become 0 to 1.
    state.set(0x192c, 1);
    let half = [width as f32 / 2.0, height as f32 / 2.0, 0.5];
    for (at, value) in half.into_iter().chain(half).enumerate() {
        state.set(0xa00 + at * 4, value.to_bits());
    }
    state.set(0x37c, 1).set(0x191c, 0x900).set(0xdac, 0x1b02).set(0x1a00, 0x1111);
    state
}

/// The corners of a rectangle of pixels at a depth, as a fan around it.
fn corners([left, top, right, bottom]: [u32; 4], depth: f32) -> [[f32; 4]; 4] {
    let x = |x: u32| x as f32 / SIZE[0] as f32 * 2.0 - 1.0;
    let y = |y: u32| y as f32 / SIZE[1] as f32 * 2.0 - 1.0;
    [[left, top], [right, top], [right, bottom], [left, bottom]]
        .map(|[a, b]| [x(a), y(b), depth, 1.0])
}

fn bytes_of(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|value| value.to_le_bytes()).collect()
}

#[test]
fn draws_write_the_pixels_that_a_model_works_out() {
    each_card(&[], |bench| {
        let mut state = drawing(&bench.guest);
        let count = (SIZE[0] * SIZE[1]) as usize;
        let (mut colours, mut depths) = (vec![[0u8; 4]; count], vec![0.0f32; count]);
        let mut random = Random(77);
        for step in 0..160 {
            let (left, top) = (random.next(SIZE[0]), random.next(SIZE[1]));
            let rect = [
                left,
                top,
                left + 1 + random.next(SIZE[0] - left),
                top + 1 + random.next(SIZE[1] - top),
            ];
            // Depths and channels that the formats hold exactly.
            let depth = random.next(17) as f32 / 8.0 - 1.0;
            let colour = [0; 4].map(|_| random.next(256) as u8);
            let see_through = random.next(4) == 0;
            let colour = if see_through { [colour[0], colour[1], colour[2], 0] } else { colour };
            let blends = see_through || random.next(3) == 0;
            let colour = if blends && !see_through {
                [colour[0], colour[1], colour[2], 255]
            } else {
                colour
            };

            // The guest writes the corners, and the command list the constants, also while older draws are not done.
            let first = random.next(8) * 4;
            let corners = corners(rect, depth);
            let place = VERTICES + u64::from(first) * 16;
            // Triangles, a fan, and quads, each with and without indices of all sizes.
            let topology = [4, 6, 7][random.next(3) as usize];
            let order: &[u32] = if topology == 4 { &[0, 1, 2, 0, 2, 3] } else { &[0, 1, 2, 3] };
            let kind = random.next(4);
            let format =
                [IndexFormat::U8, IndexFormat::U16, IndexFormat::U32][kind.min(2) as usize];
            let kind = if kind == 3 {
                let all: Vec<f32> = order.iter().flat_map(|&at| corners[at as usize]).collect();
                bench.guest.copy_in(PAddr(place), &bytes_of(&all));
                bench.renderer.invalidate(PAddr(place), all.len() as u64 * 4);
                DrawKind::Array { first, count: order.len() as u32 }
            } else {
                bench.guest.copy_in(PAddr(place), &bytes_of(&corners.concat()));
                bench.renderer.invalidate(PAddr(place), 64);
                let bytes = [1, 2, 4][kind as usize];
                let list: Vec<u8> =
                    order.iter().flat_map(|at| at.to_le_bytes()[..bytes].to_vec()).collect();
                let start = random.next(5);
                let at = PAddr(INDICES + u64::from(start) * bytes as u64);
                bench.renderer.inline_write(at, &list);
                DrawKind::Indexed {
                    first: start,
                    count: order.len() as u32,
                    base_vertex: first as i32,
                    format,
                }
            };
            let constants = colour.map(|channel| f32::from(channel) / 255.0);
            bench.renderer.inline_write(PAddr(CONSTANTS + 0x10), &bytes_of(&constants));

            let has_scissor = random.next(2) == 0;
            let x = [random.next(SIZE[0]), SIZE[0] - random.next(20)];
            let y = [random.next(SIZE[1]), SIZE[1] - random.next(20)];
            state.set(0xe00, u32::from(has_scissor));
            state.set(0xe04, x[0] | x[1].max(x[0]) << 16).set(0xe08, y[0] | y[1].max(y[0]) << 16);
            let mask = if random.next(3) == 0 { random.next(16) } else { 0xf };
            state.set(0x1a00, (0..4).map(|i| (mask >> i & 1) << (i * 4)).sum());
            // Source alpha and one less it, for both colour and alpha.
            state.set(0x1360, u32::from(blends));
            state.set(0x1340, 1).set(0x1344, 5).set(0x1348, 6);
            let tests = random.next(3) != 0;
            let writes = random.next(2) == 0;
            state.set(0x12cc, u32::from(tests)).set(0x12e8, u32::from(writes)).set(0x130c, 0x206);

            let draw =
                Draw { kind, topology, first_instance: 0, instances: 1, inline_indices: &[] };
            bench.renderer.draw(&mut state, &draw);

            let depth = depth * 0.5 + 0.5;
            for py in rect[1]..rect[3] {
                for px in rect[0]..rect[2] {
                    let inside = (x[0]..x[1]).contains(&px) && (y[0]..y[1]).contains(&py);
                    let at = (py * SIZE[0] + px) as usize;
                    if has_scissor && !inside || tests && depth < depths[at] {
                        continue;
                    }
                    if tests && writes {
                        depths[at] = depth;
                    }
                    for i in (0..4).filter(|i| mask >> i & 1 != 0 && !see_through) {
                        colours[at][i] = colour[i];
                    }
                }
            }
            if step % 40 == 39 {
                assert_eq!(bench.target(COLOURS, 0, COLOUR), colours.concat(), "step {step}");
                let there = bench.target(DEPTHS, 0, vk::ImageAspectFlags::DEPTH);
                assert_eq!(there, bytes_of(&depths), "step {step}");
            }
        }
    });
}

#[test]
fn the_time_in_a_report_is_in_nanoseconds() {
    each_card(&[], |bench| {
        bench.guest.copy_in(PAddr(0), &[7; 40]);
        bench.renderer.query(&Query { timestamp: true, ..payload(0, 5) });
        bench.renderer.query(&Query { kind: QueryKind::Timestamp, ..payload(24, 5) });
        settle(&mut bench.renderer);
        let words: [u64; 5] = std::array::from_fn(|at| bench.guest.read(PAddr(at as u64 * 8)));
        let old = u64::from_le_bytes([7; 8]);
        assert_eq!(words, [5, 3_000_000_000, old, 3_000_000_000, old]);
    });
}

/// An image of random bytes in blocks of 2 GOBs, and its rows.
fn blocks(random: &mut Random, size: [u32; 2]) -> (Vec<u8>, Vec<u8>) {
    let row = size[0] as usize * 4;
    let tiles = Tiles { height: 1, ..Tiles::default() };
    let memory: Vec<u8> =
        (0..tiles.size(row as u32, size[1], 1)).map(|_| random.next(256) as u8).collect();
    let rows = (0..row * size[1] as usize)
        .map(|at| memory[tiles::tests::place(at % row, at / row, 0, row, size[1] as usize, tiles)])
        .collect();
    (memory, rows)
}

#[test]
fn a_target_and_a_picture_are_loaded_when_the_guest_wrote_them() {
    let lost =
        "graphics card: memory was written where a target was drawn, and the drawing is lost";
    each_card(&[lost], |bench| {
        let space = AddressSpace::new(bench.guest.clone(), 36);
        space.map(VAddr(0), PAddr(0), MEMORY, Permission::RW).unwrap();
        let size = [50, 37];
        let mut random = Random(5);
        let at = 0x4000;
        let mut state = State::new();
        state.colour(0, at, 0xd5, [size[0], size[1], 1], false);
        // Blocks of 2 GOBs, and a clear of the first four rows.
        state.set(0x814, 1 << 4).set(0x10f8, 1 << 4).set(0xd6c, size[0] << 16).set(0xd70, 4 << 16);
        let mut picture = layer(VA + at, size, [0; 4], false);
        picture.block_height_log2 = 1;
        let translate = |layer: &Layer| Some(PAddr(layer.address.0 - VA));
        for round in 0..4 {
            let (memory, mut rows) = blocks(&mut random, size);
            space.copy_in(VAddr(at), &memory).unwrap();
            if round != 0 {
                bench.renderer.clear(&mut state, &Clear { flags: flags(0xf, 0, 0), layers: 1 });
                rows[..size[0] as usize * 4 * 4].fill(0);
                assert_eq!(bench.target(at, 0, COLOUR), rows, "round {round}");
            }
            rows.as_chunks_mut::<4>().0.iter_mut().for_each(|pixel| pixel[3] = 0xff);
            bench.renderer.present(&[picture], &[], &translate);
            assert!(bench.renderer.read_frame().unwrap().rgba == rows, "round {round}");
        }
    });
}

#[test]
fn targets_of_different_shapes_over_the_same_memory_see_each_other() {
    each_card(&[], |bench| {
        // Address, format number, bytes of a pixel, blocks, width and height. They overlap in part.
        let shapes = [
            (0u64, 0xd5, 4u32, 0u32, [64u32, 64u32]),
            (0x1000, 0xc9, 8, 1, [40, 48]),
            (0x2000, 0xf3, 1, 2, [130, 70]),
            (0x800, 0xe4, 4, 0, [33, 20]),
        ];
        let mut model = vec![0u8; 0x10000];
        let mut random = Random(9);
        for step in 0..120 {
            let (at, number, bytes, blocks, size) = shapes[random.next(4) as usize];
            let mut state = State::new();
            state.colour(0, at, number, [size[0], size[1], 1], false);
            state.set(0x814, blocks << 4).set(0x10f8, 1 << 4);
            let (left, top) = (random.next(size[0]), random.next(size[1]));
            let rect = if random.next(3) == 0 {
                [0, 0, size[0], size[1]]
            } else {
                [
                    left,
                    top,
                    left + 1 + random.next(size[0] - left),
                    top + 1 + random.next(size[1] - top),
                ]
            };
            state.set(0xd6c, rect[0] | rect[2] << 16).set(0xd70, rect[1] | rect[3] << 16);
            let part = random.next(256) as u8;
            let value = match number {
                0xd5 | 0xf3 => (f32::from(part) / 255.0).to_bits(),
                _ => part.into(),
            };
            let pixel: &[u8] = match number {
                0xc9 => &[part, 0, part, 0, part, 0, part, 0],
                0xe4 => &[part, 0, 0, 0],
                _ => &[part; 4],
            };
            state.values([value; 4]);
            bench.renderer.clear(&mut state, &Clear { flags: flags(0xf, 0, 0), layers: 1 });
            let tiles = Tiles { height: blocks, ..Tiles::default() };
            let row = (size[0] * bytes) as usize;
            for y in rect[1]..rect[3] {
                for x in rect[0] * bytes..rect[2] * bytes {
                    let place = tiles::tests::place(
                        x as usize,
                        y as usize,
                        0,
                        row,
                        size[1] as usize,
                        tiles,
                    );
                    model[at as usize + place] = pixel[(x % bytes) as usize];
                }
            }
            if step % 10 == 9 {
                bench.renderer.flush(PAddr(0), model.len() as u64);
                let mut memory = vec![0; model.len()];
                bench.guest.copy_out(PAddr(0), &mut memory);
                assert!(memory == model, "step {step}");
            }
        }
    });
}

#[test]
fn a_draw_reads_vertices_where_a_target_was_drawn() {
    each_card(&[], |bench| {
        let mut state = drawing(&bench.guest);
        state.set(0x1a00, 0x1111);
        bench.renderer.inline_write(PAddr(CONSTANTS + 0x10), &bytes_of(&[1.0; 4]));
        // The first corners come from clears of a target of four floats, one pixel for each.
        let corners = corners([0, 0, SIZE[0], SIZE[1]], 0.0);
        let mut other = State::new();
        other.colour(0, VERTICES, 0xc0, [64, 1, 1], false);
        // In rows of 64 bytes, as vertices are.
        other.set(0x814, 1 << 12);
        other.set(0x10f8, 1 << 4).set(0xd70, 1 << 16);
        for (x, corner) in (0..4).zip(corners) {
            other.set(0xd6c, x | (x + 1) << 16).values(corner.map(f32::to_bits));
            bench.renderer.clear(&mut other, &Clear { flags: flags(0xf, 0, 0), layers: 1 });
        }
        let draw = Draw {
            kind: DrawKind::Array { first: 0, count: 4 },
            topology: 7,
            first_instance: 0,
            instances: 1,
            inline_indices: &[],
        };
        bench.renderer.draw(&mut state, &draw);
        assert!(bench.target(COLOURS, 0, COLOUR).iter().all(|&byte| byte == 255));
    });
}
