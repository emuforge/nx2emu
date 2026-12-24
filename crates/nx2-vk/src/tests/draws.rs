//! Draws, and targets that are loaded from guest memory. The programs are ours, and the pixels are worked out here.

use nx2_gpu::{DrawKind, IndexFormat};
use nx2_shader::isa::assemble;

use super::*;
use crate::tiles;

const SIZE: [u32; 2] = [64, 48];
pub const COLOURS: u64 = 0;
const DEPTHS: u64 = 0x10_0000;
pub const PROGRAMS: [u64; 2] = [0x20_0000, 0x20_1000];
pub const VERTICES: u64 = 0x21_0000;
const INDICES: u64 = 0x22_0000;
pub const CONSTANTS: u64 = 0x23_0000;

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
pub fn put_program(guest: &PhysicalMemory, at: u64, text: &str, header: [u32; 32]) {
    let mut bytes: Vec<u8> = header.iter().flat_map(|word| word.to_le_bytes()).collect();
    for line in text.lines().map(str::trim).filter(|line| !line.is_empty()) {
        let bits = assemble(line).unwrap_or_else(|error| panic!("{error}")).bits();
        bytes.extend(bits.to_le_bytes());
    }
    guest.copy_in(PAddr(at), &bytes);
}

/// The state that a program for the console sets once.
pub fn drawing(guest: &PhysicalMemory) -> State {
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
pub fn corners([left, top, right, bottom]: [u32; 4], depth: f32) -> [[f32; 4]; 4] {
    let x = |x: u32| x as f32 / SIZE[0] as f32 * 2.0 - 1.0;
    let y = |y: u32| y as f32 / SIZE[1] as f32 * 2.0 - 1.0;
    [[left, top], [right, top], [right, bottom], [left, bottom]]
        .map(|[a, b]| [x(a), y(b), depth, 1.0])
}

pub fn bytes_of(values: &[f32]) -> Vec<u8> {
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
fn a_position_without_depth_and_scale_is_a_place_on_the_screen() {
    each_card(&[], |bench| {
        let mut state = drawing(&bench.guest);
        let vertex = "
            ALD R0, RZ, 0x80, RZ, more=0x1
            AST RZ, 0x70, RZ, R0, more=0x1
            EXIT PT";
        put_program(&bench.guest, PROGRAMS[0], vertex, [0; 32]);
        // The depth is 0 of -1 to 1, so it is 0.5 in the target.
        state.set(0x12cc, 1).set(0x12e8, 1).set(0x130c, 0x207);
        let place = [8, 4, 40, 30];
        bench.guest.copy_in(PAddr(VERTICES), &bytes_of(&corners(place, 9.0).concat()));
        bench.guest.copy_in(PAddr(CONSTANTS + 0x10), &bytes_of(&[1.0; 4]));
        let kind = DrawKind::Array { first: 0, count: 4 };
        let draw = Draw { kind, topology: 7, first_instance: 0, instances: 1, inline_indices: &[] };
        bench.renderer.draw(&mut state, &draw);
        let inside = |i: u32| {
            (place[0]..place[2]).contains(&(i % SIZE[0]))
                && (place[1]..place[3]).contains(&(i / SIZE[0]))
        };
        let all = 0..SIZE[0] * SIZE[1];
        let colours: Vec<u8> = all.clone().flat_map(|i| [u8::from(inside(i)) * 255; 4]).collect();
        assert!(bench.target(COLOURS, 0, COLOUR) == colours);
        let depths: Vec<f32> = all.map(|i| if inside(i) { 0.5 } else { 0.0 }).collect();
        assert!(bench.target(DEPTHS, 0, vk::ImageAspectFlags::DEPTH) == bytes_of(&depths));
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

#[test]
fn what_the_guest_writes_over_a_drawn_image_is_not_undone_by_the_drawing() {
    each_card(&[], |bench| {
        let space = AddressSpace::new(bench.guest.clone(), 36);
        space.map(VAddr(0), PAddr(0), MEMORY, Permission::RW).unwrap();
        // 16 x 8 pixels are one block of 512 bytes, so the two images over it do not have the same pixels.
        const AT: u64 = 0x4000;
        let clear = |bench: &mut Bench, size: [u32; 2], value: u8, all: bool| {
            let mut state = State::new();
            state.colour(0, AT, 0xd5, [size[0], size[1], 1], false);
            let rows = if all { size[1] } else { 1 };
            state.set(0x10f8, 1 << 4).set(0xd6c, size[0] << 16).set(0xd70, rows << 16);
            state.values([(f32::from(value) / 255.0).to_bits(); 4]);
            bench.renderer.clear(&mut state, &Clear { flags: flags(0xf, 0, 0), layers: 1 });
        };
        for round in 0..3u8 {
            let (value, own) = (50 + round, 200 + round);
            clear(bench, [16, 8], value, true);
            let mut wanted = vec![value; 0x200];
            let mut seen = vec![0; 0x200];
            match round {
                // The processor writes all of its bytes, or some.
                0 => wanted.fill(own),
                1 => wanted[0x100..0x140].fill(own),
                // It only reads.
                _ => space.copy_out(VAddr(AT), &mut seen).unwrap(),
            }
            if round == 2 {
                assert!(seen == wanted, "the processor reads what was drawn");
            } else {
                let part = if round == 0 { 0..0x200 } else { 0x100..0x140 };
                space.copy_in(VAddr(AT + part.start as u64), &wanted[part]).unwrap();
            }
            // Another image over the same bytes gets what is there now, but for the row that is cleared.
            clear(bench, [32, 16], 7, false);
            bench.renderer.flush(PAddr(AT), 0x200);
            bench.guest.copy_out(PAddr(AT), &mut seen);
            let cleared = seen.iter().filter(|&&byte| byte == 7).count();
            assert_eq!(cleared, 64, "round {round}");
            let is_right = seen.iter().zip(&wanted).all(|(&seen, &it)| seen == 7 || seen == it);
            assert!(is_right, "round {round}: {seen:?}");
        }
    });
}

#[test]
fn targets_that_only_share_a_page_are_written_back_one_by_one() {
    each_card(&[], |bench| {
        // 16 x 8 pixels are one block of 512 bytes. So eight of them are in a page.
        let clear = |bench: &mut Bench, index: u64, value: f32| {
            let mut state = State::new();
            state.colour(0, 0x1000 + index * 0x200, 0xd5, [16, 8, 1], false);
            state.set(0x10f8, 1 << 4).set(0xd6c, 16 << 16).set(0xd70, 8 << 16);
            state.values([value.to_bits(); 4]);
            bench.renderer.clear(&mut state, &Clear { flags: flags(0xf, 0, 0), layers: 1 });
        };
        for round in [0.2, 0.6] {
            (0..16).for_each(|index| clear(bench, index, round));
            // Commands ask for one of them, and the guest for another one.
            let part = (round * 255.0f32).round() as u8;
            let wanted = 0x1600..0x1800;
            lock(&bench.renderer.inner).run("bytes", |inner| inner.bring_back(&wanted));
            assert_eq!(bench.on_card(0x1600, 0x200), [part; 0x200]);
            bench.renderer.flush(PAddr(0x1a00), 0x200);
            let mut memory = [0; 0x200];
            bench.guest.copy_out(PAddr(0x1a00), &mut memory);
            assert_eq!(memory, [part; 0x200]);
            bench.renderer.flush(PAddr(0x1000), 0x2000);
            let mut memory = [0; 0x2000];
            bench.guest.copy_out(PAddr(0x1000), &mut memory);
            assert!(memory == [part; 0x2000]);
        }
        let report = bench.renderer.report();
        assert_eq!(report.left_out.len(), 0, "{report:?}");
    });
}

#[test]
fn images_whose_blocks_overlap_but_not_their_pixels_are_both_kept() {
    each_card(&[], |bench| {
        // Blocks of 2 GOBs. The first target has 8 rows, so that the second GOB of each block is not its own. The other one
        // has its rows there: it is the second level of nothing that the renderer knows.
        let target = |at: u64, blocks: u32| {
            let mut state = State::new();
            state.colour(0, at, 0xd5, [16, 8, 1], false);
            state.set(0x814, blocks << 4).set(0x10f8, 1 << 4).set(0xd6c, 16 << 16);
            state.set(0xd70, 8 << 16);
            state
        };
        for round in 0..3 {
            let parts = [0x10 + round, 0x80 + round];
            for ((at, blocks), part) in [(0x2000, 1), (0x2200, 0)].into_iter().zip(parts) {
                let mut state = target(at, blocks);
                state.values([(f32::from(part) / 255.0).to_bits(); 4]);
                bench.renderer.clear(&mut state, &Clear { flags: flags(0xf, 0, 0), layers: 1 });
                if part == parts[0] {
                    continue;
                }
                // As after a launch that wrote both.
                let mut inner = lock(&bench.renderer.inner);
                let first = inner.targets.at(PAddr(0x2000)).unwrap();
                inner.targets.target(first).is_current();
                inner.targets.set_only_here(first, true);
                inner.note_owners();
            }
            bench.renderer.flush(PAddr(0x2000), 0x400);
            let mut memory = [0; 0x400];
            bench.guest.copy_out(PAddr(0x2000), &mut memory);
            assert_eq!(memory[..0x200], [parts[0]; 0x200], "round {round}");
            assert_eq!(memory[0x200..], [parts[1]; 0x200], "round {round}");
        }
        let report = bench.renderer.report();
        assert_eq!(report.left_out.len(), 0, "{report:?}");
    });
}

#[test]
fn a_report_that_the_card_has_not_made_is_known_without_waiting() {
    each_card(&[], |bench| {
        bench.guest.copy_in(PAddr(0), &[7; 64]);
        let waits = bench.renderer.report().given.waits;
        bench.renderer.query(&payload(0, 5));
        bench.renderer.query(&payload(8, 6));
        let mut out = [0; 12];
        assert!(bench.renderer.latest(PAddr(4), &mut out));
        let words = [out[..4].to_vec(), out[4..].to_vec()];
        assert_eq!(
            words,
            [vec![0; 4], 6u64.to_le_bytes().to_vec()],
            "and nothing of the old bytes"
        );
        assert_eq!(bench.renderer.report().given.waits, waits);
        // A time is known only when the card is done.
        bench.renderer.query(&Query { timestamp: true, ..payload(16, 5) });
        assert!(!bench.renderer.latest(PAddr(24), &mut out[..8]));
        // What a program or a clear wrote is only on the card.
        bench.renderer.fill(PAddr(0x1000), 64, 9);
        assert!(!bench.renderer.latest(PAddr(0x1000), &mut out[..4]));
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
            if round == 3 {
                // Only a write that is not the processor's loses a drawing, as nobody asks for it before.
                bench.guest.copy_in(PAddr(at), &memory);
                bench.renderer.invalidate(PAddr(at), memory.len() as u64);
            } else {
                space.copy_in(VAddr(at), &memory).unwrap();
            }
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

/// The bytes of a level as rows, from an image in memory. It follows the console's rules for levels by itself.
fn level(
    memory: &[u8],
    [width, height]: [u32; 2],
    bytes: usize,
    blocks: u32,
    level: u32,
) -> Vec<u8> {
    let mut start = 0;
    for at in 0..=level {
        let (row, rows) = (((width >> at).max(1) as usize) * bytes, (height >> at).max(1) as usize);
        // The smallest blocks that hold the level, up to those of the first level.
        let tall = (0..blocks).find(|tall| 8 << tall >= rows).unwrap_or(blocks);
        let tiles = Tiles { height: tall, ..Tiles::default() };
        if at == level {
            return (0..row * rows)
                .map(|i| memory[start + tiles::tests::place(i % row, i / row, 0, row, rows, tiles)])
                .collect();
        }
        start += row.div_ceil(64) * rows.div_ceil(8 << tall) * (512 << tall);
    }
    unreachable!("the loop ends at the level")
}

/// Takes one texel, whose place and level are in bank 3.
pub const TEXEL: &str = "
    FADD R20, RZ, c[0x3][0x10]
    FADD R21, RZ, c[0x3][0x14]
    FADD R28, RZ, c[0x3][0x18]
    TEX.2D.LL R0, R2, PT, R20, R28, c[0x3][0x1c], mask=0xf
    EXIT PT";

const TABLES: u64 = 0x24_0000;
const IMAGE: u64 = 0x26_0000;

/// A draw of all pixels with one texel of a texture, whose place and level go to bank 3.
fn texturing(guest: &PhysicalMemory, texture: [u32; 8]) -> (State, Draw<'static>) {
    let mut state = drawing(guest);
    let mut header = [0; 32];
    header[18] = 0xf;
    put_program(guest, PROGRAMS[1], TEXEL, header);
    let high = (VA >> 32) as u32;
    state.set(0x1574, high).set(0x1578, (VA + TABLES) as u32).set(0x157c, 7);
    state.set(0x155c, high).set(0x1560, (VA + TABLES + 0x1000) as u32).set(0x1564, 7);
    // The nearest texel of the nearest level.
    let sampler = [2 | 2 << 3 | 2 << 6, 1 | 1 << 4 | 2 << 6, 0xfff << 12, 0, 0, 0, 0, 0];
    for (at, words) in [(5 * 32, texture), (0x1000 + 3 * 32, sampler)] {
        let bytes: Vec<u8> = words.iter().flat_map(|word: &u32| word.to_le_bytes()).collect();
        guest.copy_in(PAddr(TABLES + at), &bytes);
    }
    guest.copy_in(PAddr(VERTICES), &bytes_of(&corners([0, 0, 64, 48], 0.0).concat()));
    let kind = DrawKind::Array { first: 0, count: 4 };
    (state, Draw { kind, topology: 7, first_instance: 0, instances: 1, inline_indices: &[] })
}

/// What [`TEXEL`] reads for a pixel of a level.
fn texel_at([x, y]: [u32; 2], [width, height]: [u32; 2], level: u32) -> Vec<u8> {
    let middle = |at: u32, size: u32| (at as f32 + 0.5) / size as f32;
    let mut data = bytes_of(&[middle(x, width), middle(y, height), level as f32]);
    data.extend((5u32 | 3 << 20).to_le_bytes());
    data
}

#[test]
fn a_texture_of_astc_blocks_has_their_colours() {
    each_card(&[], |bench| {
        // 6 x 5 pixels in each of 8 x 8 blocks.
        let (size, levels, tall) = ([48u32, 40u32], 3u32, 2u32);
        let mut random = Random(9);
        let memory: Vec<u8> = (0..0x200)
            .flat_map(|_| {
                let mut block = [0xff; 16];
                block[..2].copy_from_slice(&[0xfc, 0xfd]);
                block[8..].fill_with(|| random.next(256) as u8);
                block
            })
            .collect();
        bench.guest.copy_in(PAddr(IMAGE), &memory);
        let texture = [
            0x51 | 0x2492 << 7 & 0x7_ff80 | 2 << 19 | 3 << 22 | 4 << 25 | 5 << 28,
            (VA + IMAGE) as u32,
            (VA >> 32) as u32 | 3 << 21,
            tall << 3 | (levels - 1) << 28,
            (size[0] - 1) | (1 << 23),
            (size[1] - 1) | (1 << 31),
            0,
            (levels - 1) << 4,
        ];
        let (mut state, draw) = texturing(&bench.guest, texture);
        for step in 0..30 {
            let at = random.next(levels);
            let of_level = size.map(|size| size >> at);
            let [x, y] = of_level.map(|size| random.next(size));
            let data = texel_at([x, y], of_level, at);
            bench.renderer.inline_write(PAddr(CONSTANTS + 0x10), &data);
            bench.renderer.draw(&mut state, &draw);
            let blocks = level(&memory, [8, 8], 16, tall, at);
            let block = &blocks[((y / 5 * (8 >> at) + x / 6) * 16) as usize..][..16];
            // The upper halves of 16 bits, which the card's program rounds.
            let texel = [block[9], block[11], block[13], block[15]];
            let seen = bench.target(COLOURS, 0, COLOUR);
            let seen = seen.as_chunks::<4>().0;
            assert!(
                seen.iter().all(|pixel| pixel.iter().zip(texel).all(|(a, b)| a.abs_diff(b) <= 1)),
                "step {step}: {texel:?} {:?}",
                seen[0]
            );
        }
        assert_eq!(bench.renderer.report().draws, 30);
    });
}

/// Takes the red of the four texels around each pixel's middle, where one texel ends and the next begins.
const GATHER: &str = "
    IPA.PASS R20, PT, 0x1c, RZ
    IPA.PASS R21, PT, 0x1d, RZ
    FMUL R20, R20, c[0x3][0x10]
    FMUL R21, R21, c[0x3][0x14]
    TLD4.2D.R R0, R2, PT, R20, RZ, c[0x3][0x1c], mask=0xf
    EXIT PT";

#[test]
fn four_texels_at_the_middle_of_one_begin_with_it() {
    each_card(&[], |bench| {
        for size in [[64u32, 48u32], [60, 45], [57, 43], [49, 37]] {
            // One block, whose texels have their numbers.
            let row = size[0] as usize * 4;
            let mut memory = vec![0; 0x4000];
            let number =
                |x: u32, y: u32| (x.min(size[0] - 1) * 4) as u8 ^ (y.min(size[1] - 1) * 5) as u8;
            let tiles = Tiles { height: 3, ..Tiles::default() };
            for (y, x) in (0..size[1]).flat_map(|y| (0..size[0]).map(move |x| (y, x))) {
                let at = tiles::tests::place(
                    x as usize * 4,
                    y as usize,
                    0,
                    row,
                    size[1] as usize,
                    tiles,
                );
                memory[at] = number(x, y);
            }
            bench.renderer.inline_write(PAddr(IMAGE), &memory);
            let texture = [
                0x08 | 0x2492 << 7 & 0x7_ff80 | 2 << 19 | 3 << 22 | 4 << 25 | 5 << 28,
                (VA + IMAGE) as u32,
                (VA >> 32) as u32 | 3 << 21,
                3 << 3,
                (size[0] - 1) | (1 << 23),
                (size[1] - 1) | (1 << 31),
                0,
                0,
            ];
            let (mut state, draw) = texturing(&bench.guest, texture);
            let entry: Vec<u8> = texture.iter().flat_map(|word| word.to_le_bytes()).collect();
            bench.renderer.inline_write(PAddr(TABLES + 5 * 32), &entry);
            let mut header = [0; 32];
            header[18] = 0xf;
            put_program(&bench.guest, PROGRAMS[1], GATHER, header);
            let mut data = bytes_of(&[1.0 / size[0] as f32, 1.0 / size[1] as f32, 0.0]);
            data.extend((5u32 | 3 << 20).to_le_bytes());
            bench.renderer.inline_write(PAddr(CONSTANTS + 0x10), &data);
            bench.renderer.draw(&mut state, &draw);
            let seen = bench.target(COLOURS, 0, COLOUR);
            for (at, pixel) in (0..).zip(seen.as_chunks::<4>().0) {
                let (x, y) = (at % SIZE[0], at / SIZE[0]);
                if x < size[0] && y < size[1] {
                    let expected =
                        [[0, 1], [1, 1], [1, 0], [0, 0]].map(|[a, b]| number(x + a, y + b));
                    assert_eq!(*pixel, expected, "{x}, {y} of {size:?}");
                }
            }
        }
    });
}

#[test]
fn a_texture_has_the_texels_of_guest_memory_and_of_targets() {
    each_card(&[], |bench| {
        let (size, levels, blocks) = ([40u32, 72u32], 4u32, 2u32);
        let mut random = Random(31);
        let mut memory: Vec<u8> = (0..0x8000).map(|_| random.next(256) as u8).collect();
        bench.guest.copy_in(PAddr(IMAGE), &memory);
        // A8B8G8R8 with parts of 1, as it is, in blocks.
        let texture = [
            0x08 | 0x2492 << 7 & 0x7_ff80 | 2 << 19 | 3 << 22 | 4 << 25 | 5 << 28,
            (VA + IMAGE) as u32,
            (VA >> 32) as u32 | 3 << 21,
            blocks << 3 | (levels - 1) << 28,
            (size[0] - 1) | (1 << 23),
            (size[1] - 1) | (1 << 31),
            0,
            (levels - 1) << 4,
        ];
        let (mut state, draw) = texturing(&bench.guest, texture);
        for step in 0..60 {
            if step % 6 == 5 {
                // Another colour in a part of the first level, by a clear of a target there.
                let mut other = State::new();
                other.colour(0, IMAGE, 0xd5, [size[0], size[1], 1], false);
                let part = random.next(256) as u8;
                let rows = [random.next(size[1]), size[1]];
                other.set(0x814, blocks << 4).set(0x10f8, 1 << 4).set(0xd6c, size[0] << 16);
                other.set(0xd70, rows[0] | rows[1] << 16);
                other.values([(f32::from(part) / 255.0).to_bits(); 4]);
                bench.renderer.clear(&mut other, &Clear { flags: flags(0xf, 0, 0), layers: 1 });
                let (row, tiles) =
                    (size[0] as usize * 4, Tiles { height: blocks, ..Tiles::default() });
                for y in rows[0] as usize..rows[1] as usize {
                    for x in 0..row {
                        memory[tiles::tests::place(x, y, 0, row, size[1] as usize, tiles)] = part;
                    }
                }
            }
            let at = random.next(levels);
            let (width, height) = (size[0] >> at, size[1] >> at);
            let (x, y) = (random.next(width), random.next(height));
            let data = texel_at([x, y], [width, height], at);
            bench.renderer.inline_write(PAddr(CONSTANTS + 0x10), &data);
            bench.renderer.draw(&mut state, &draw);
            let texels = level(&memory, size, 4, blocks, at);
            let texel = &texels[((y * width + x) * 4) as usize..][..4];
            let seen = bench.target(COLOURS, 0, COLOUR);
            assert!(
                seen.as_chunks::<4>().0.iter().all(|pixel| pixel == texel),
                "step {step}: {texel:?} {:?}",
                &seen[..4]
            );
        }
        assert_eq!(bench.renderer.report().draws, 60);
    });
}

#[test]
fn a_draw_reads_its_own_targets_as_they_were_before_it() {
    each_card(&[], |bench| {
        let [width, height] = SIZE;
        // The depths as a texture, red in all channels.
        let depths = [
            0x2f | 0xfff << 7 | 0x492 << 19,
            (VA + DEPTHS) as u32,
            (VA >> 32) as u32 | 3 << 21,
            0,
            (width - 1) | 1 << 23,
            (height - 1) | 1 << 31,
            0,
            0,
        ];
        let (mut reading, all) = texturing(&bench.guest, depths);
        let mut writing = State(reading.0.clone(), Vec::new());
        // GREATER OR EQUAL, and only the draws that write depths write them. Those have no pixel program.
        writing.set(0x12cc, 1).set(0x12e8, 1).set(0x130c, 0x207).set(0x2000 + 5 * 0x40, 5 << 4);
        reading.set(0x12cc, 1).set(0x12e8, 0).set(0x130c, 0x206);
        let fill = |bench: &mut Bench, rect: [u32; 4], depth: f32| {
            let data = bytes_of(&corners(rect, depth * 2.0 - 1.0).concat());
            bench.renderer.inline_write(PAddr(VERTICES), &data);
        };
        let mut model = vec![[0u8; 4]; (width * height) as usize];
        for (step, [left, right]) in
            [[0.25f32, 0.75], [0.875, 0.375], [0.5, 0.625]].iter().enumerate()
        {
            for (rect, depth) in [([0, 0, 32, height], left), ([32, 0, width, height], right)] {
                fill(bench, rect, *depth);
                bench.renderer.draw(&mut writing, &all);
            }
            for (at, depth) in [([40, 7], right), ([3, 40], left)] {
                fill(bench, [0, 0, width, height], 0.5);
                let data = texel_at(at, SIZE, 0);
                bench.renderer.inline_write(PAddr(CONSTANTS + 0x10), &data);
                bench.renderer.draw(&mut reading, &all);
                for (pixel, i) in model.iter_mut().zip(0..) {
                    if 0.5 >= if i % width < 32 { *left } else { *right } {
                        *pixel = [(depth * 255.0).round() as u8; 4];
                    }
                }
                assert_eq!(bench.target(COLOURS, 0, COLOUR), model.concat(), "step {step}");
            }
        }

        // Now it writes the depths, too: 0.5 over all but 0.625.
        reading.set(0x12e8, 1);
        for red in [159, 128] {
            let at = if red == 159 { [40, 7] } else { [3, 40] };
            bench.renderer.inline_write(PAddr(CONSTANTS + 0x10), &texel_at(at, SIZE, 0));
            bench.renderer.draw(&mut reading, &all);
            for (pixel, _) in model.iter_mut().zip(0..).filter(|(_, i)| i % width < 32) {
                *pixel = [red; 4];
            }
            assert_eq!(bench.target(COLOURS, 0, COLOUR), model.concat(), "{red}");
        }

        // The colours as a texture: what is on the right goes everywhere, and then a draw that keeps them.
        let colours =
            [depths[0] & !0x7_ffff | 0x08 | 0x2492 << 7 & 0x7_ff80, (VA + COLOURS) as u32];
        let words = colours.into_iter().chain(depths[2..].iter().copied());
        let data: Vec<u8> = words.flat_map(u32::to_le_bytes).collect();
        bench.renderer.inline_write(PAddr(TABLES + 5 * 32), &data);
        bench.renderer.inline_write(PAddr(CONSTANTS + 0x10), &texel_at([40, 7], SIZE, 0));
        let right = model[40];
        assert_ne!(right, model[0]);
        reading.set(0x12cc, 0);
        bench.renderer.draw(&mut reading, &all);
        model.fill(right);
        assert_eq!(bench.target(COLOURS, 0, COLOUR), model.concat());
        let draws = bench.renderer.report().draws;
        bench.renderer.draw(reading.set(0x1a00, 0), &all);
        let report = bench.renderer.report();
        assert!(report.draws == draws + 1 && report.left_out.is_empty(), "{report:?}");
        assert_eq!(bench.target(COLOURS, 0, COLOUR), model.concat());
    });
}

/// Adds the invocation's number and a constant to its word of a buffer.
const ADD: &str = "
    S2R R0, 0x21
    SHF.L.U32 R1, R0, 0x2, RZ
    IADD3 R2, P0, PT, R1, c[0x3][0x10], RZ, !PT, !PT
    IADD3.X R3, PT, PT, RZ, c[0x3][0x14], RZ, P0, !PT
    LDG.A64.UR64.B32 R4, PT, R2, URZ, 0x0, PT
    IADD3 R4, PT, PT, R4, c[0x3][0x1c], R0, !PT, !PT
    STG.A64.UR64.B32 R2, URZ, 0x0, R4
    EXIT PT";

#[test]
fn launches_see_what_was_written_before_them_and_the_guest_sees_what_they_wrote() {
    const WORDS: usize = 32;
    each_card(&[], |bench| {
        let bytes: Vec<u8> = ADD
            .lines()
            .map(str::trim)
            .filter(|line| !line.is_empty())
            .flat_map(|line| {
                assemble(line).unwrap_or_else(|why| panic!("{why}")).bits().to_le_bytes()
            })
            .collect();
        bench.guest.copy_in(PAddr(PROGRAMS[0]), &bytes);
        let mut state = State::new();
        let high = (VA >> 32) as u32;
        state.set(0x2380, 0x20).set(0x2384, high).set(0x2388, (VA + CONSTANTS) as u32);
        let mut qmd = [0u32; 64];
        (qmd[12], qmd[13], qmd[14]) = (1, 1, 1);
        (qmd[18], qmd[19]) = ((WORDS as u32) << 16, 1 | 1 << 16);
        (qmd[48], qmd[49]) = ((VA + PROGRAMS[0]) as u32, high);
        let mut random = Random(4);
        // Two buffers, the second not at the start of a page, and both seen through several launches.
        let places = [0x30_0000u64, 0x31_0040];
        let mut model = [[0u32; WORDS]; 2];
        for step in 0..80 {
            let which = random.next(2) as usize;
            let (at, words) = (places[which], &mut model[which]);
            match random.next(5) {
                0 => {
                    let (index, value) = (random.next(WORDS as u32) as usize, random.next(1 << 30));
                    let place = PAddr(at + index as u64 * 4);
                    bench.renderer.inline_write(place, &value.to_le_bytes());
                    words[index] = value;
                }
                1 => {
                    bench.renderer.flush(PAddr(at), WORDS as u64 * 4);
                    let mut there = [0; WORDS * 4];
                    bench.guest.copy_out(PAddr(at), &mut there);
                    let expected: Vec<u8> =
                        words.iter().flat_map(|word| word.to_le_bytes()).collect();
                    assert_eq!(there[..], expected, "step {step}");
                }
                _ => {
                    let more = random.next(1000);
                    let pointer = [(VA + at) as u32, high, WORDS as u32 * 4, more];
                    let data: Vec<u8> =
                        pointer.iter().flat_map(|word| word.to_le_bytes()).collect();
                    bench.renderer.inline_write(PAddr(CONSTANTS + 0x10), &data);
                    bench.renderer.dispatch(&mut state, &Dispatch { qmd: &qmd });
                    for (index, word) in words.iter_mut().enumerate() {
                        *word = word.wrapping_add(index as u32 + more);
                    }
                }
            }
        }
        assert!(bench.renderer.report().launches > 30);
    });
}

#[test]
fn constants_are_as_they_are_now_and_zeros_behind_their_end() {
    // Stores words of bank 3 from 0x20 on where 0x10 points to.
    const READ: [u32; 6] = [0x20, 0x28, 0x34, 0x80, 0x400, 0xfffc];
    const TO: u64 = 0x30_0000;
    let mut text = "
        IADD3 R2, PT, PT, RZ, c[0x3][0x10], RZ, !PT, !PT
        IADD3 R3, PT, PT, RZ, c[0x3][0x14], RZ, !PT, !PT\n"
        .to_owned();
    for (index, from) in READ.iter().enumerate() {
        text += &format!("IADD3 R4, PT, PT, RZ, c[0x3][{from:#x}], RZ, !PT, !PT\n");
        text += &format!("STG.A64.UR64.B32 R2, URZ, {:#x}, R4\n", index * 4);
    }
    text += "EXIT PT";
    each_card(&[], |bench| {
        let lines = text.lines().map(str::trim).filter(|line| !line.is_empty());
        let words = lines.map(|line| assemble(line).unwrap_or_else(|why| panic!("{line}: {why}")));
        let program: Vec<u8> = words.flat_map(|word| word.bits().to_le_bytes()).collect();
        bench.guest.copy_in(PAddr(PROGRAMS[0]), &program);
        let bytes = |words: &[u32]| -> Vec<u8> {
            words.iter().flat_map(|word| word.to_le_bytes()).collect()
        };
        let high = (VA >> 32) as u32;
        let mut state = State::new();
        state.set(0x2384, high).set(0x2388, (VA + CONSTANTS) as u32);
        let mut qmd = [0u32; 64];
        (qmd[12], qmd[13], qmd[14]) = (1, 1, 1);
        (qmd[18], qmd[19]) = (1 << 16, 1 | 1 << 16);
        (qmd[48], qmd[49]) = ((VA + PROGRAMS[0]) as u32, high);
        // Something is in memory at each place, also behind the end.
        let mut model: Vec<u32> = (0..0x4000).map(|word| word + 1000).collect();
        model[4..7].copy_from_slice(&[(VA + TO) as u32, high, READ.len() as u32 * 4]);
        bench.renderer.inline_write(PAddr(CONSTANTS), &bytes(&model));
        let run = |bench: &mut Bench, state: &mut State, model: &[u32], end: u32| {
            state.set(0x2380, end);
            bench.renderer.dispatch(state, &Dispatch { qmd: &qmd });
            bench.renderer.flush(PAddr(TO), READ.len() as u64 * 4);
            let there: [u32; READ.len()] =
                std::array::from_fn(|at| bench.guest.read(PAddr(TO + at as u64 * 4)));
            let wanted = READ.map(|at| if at < end { model[at as usize / 4] } else { 0 });
            assert_eq!(there, wanted, "{end:#x}");
        };
        for end in [0x20, 0x30, 0x38, 0x100, 0x404, 0x1_0000, 0x30] {
            run(bench, &mut state, &model, end);
        }
        // Nothing changed, so later commands take the same copy.
        let uploaded = bench.renderer.report().given.uploaded;
        (0..3).for_each(|_| run(bench, &mut state, &model, 0x1_0000));
        assert!(bench.renderer.report().given.uploaded - uploaded < 0x4000);
        for round in 0..4 {
            model[8] = round;
            let word = PAddr(CONSTANTS + 0x20);
            if round % 2 == 0 {
                bench.renderer.inline_write(word, &round.to_le_bytes());
            } else {
                bench.guest.copy_in(word, &round.to_le_bytes());
                bench.renderer.invalidate(word, 4);
            }
            run(bench, &mut state, &model, 0x1_0000);
        }
        // The card writes a time there, which commands before it is done may miss, but none after it.
        bench.renderer.query(&Query { timestamp: true, ..payload(CONSTANTS + 0x20, 5) });
        state.set(0x2380, 0x1_0000);
        bench.renderer.dispatch(&mut state, &Dispatch { qmd: &qmd });
        settle(&mut bench.renderer);
        (model[8], model[9], model[10], model[11]) = (5, 0, 3_000_000_000, 0);
        bench.renderer.dispatch(&mut state, &Dispatch { qmd: &qmd });
        bench.renderer.flush(PAddr(TO), 8);
        let there: [u32; 2] = std::array::from_fn(|at| bench.guest.read(PAddr(TO + at as u64 * 4)));
        assert_eq!(there, [model[8], model[10]]);
    });
}

/// Copies a texel of one image to two others: with `SULD`, and as a texture. The places and handles are in bank 3.
pub const COPY: &str = "
    S2R R0, 0x21
    IADD3 R1, PT, PT, RZ, c[0x3][0x10], RZ, !PT, !PT
    IADD3 R2, PT, PT, RZ, R0, RZ, !PT, !PT
    IADD3 R3, PT, PT, RZ, c[0x3][0x14], RZ, !PT, !PT
    IADD3 R8, PT, PT, RZ, c[0x3][0x18], RZ, !PT, !PT
    IADD3 R9, PT, PT, RZ, c[0x3][0x1c], RZ, !PT, !PT
    SULD.P.2D R4, PT, R0, R8, mask=0xf
    TLD.2D.LZ R12, R14, PT, R0, RZ, c[0x3][0x18], mask=0xf
    SUST.P.2D R2, R4, R9, mask=0xf
    SUST.P.2D R2, R12, R8, mask=0xf
    EXIT PT";

#[test]
fn a_program_reads_and_writes_images_that_the_guest_and_targets_see() {
    const IMAGES: [(u64, u32); 2] = [(0x26_0000, 2), (0x28_0000, 0)];
    let size = [40u32, 72u32];
    each_card(&[], |bench| {
        let program: Vec<u8> = COPY
            .lines()
            .map(str::trim)
            .filter(|line| !line.is_empty())
            .flat_map(|line| {
                assemble(line).unwrap_or_else(|why| panic!("{why}")).bits().to_le_bytes()
            })
            .collect();
        bench.guest.copy_in(PAddr(PROGRAMS[0]), &program);
        let mut state = State::new();
        let high = (VA >> 32) as u32;
        state.set(0x2380, 0x20).set(0x2384, high).set(0x2388, (VA + CONSTANTS) as u32);
        state.set(0x1574, high).set(0x1578, (VA + TABLES) as u32).set(0x157c, 7);
        state.set(0x155c, high).set(0x1560, (VA + TABLES + 0x1000) as u32).set(0x1564, 7);
        let mut random = Random(77);
        let mut memory = Vec::new();
        for (index, (at, blocks)) in IMAGES.into_iter().enumerate() {
            let bytes: Vec<u8> = (0..0x8000).map(|_| random.next(256) as u8).collect();
            bench.guest.copy_in(PAddr(at), &bytes);
            memory.push(bytes);
            // A8B8G8R8 with sRGB, which an image does not have.
            let texture = [
                0x08 | 0x2492 << 7 & 0x7_ff80 | 2 << 19 | 3 << 22 | 4 << 25 | 5 << 28,
                (VA + at) as u32,
                high | 3 << 21,
                blocks << 3,
                (size[0] - 1) | (1 << 23),
                (size[1] - 1) | (1 << 31),
                0,
                0,
            ];
            let bytes: Vec<u8> = texture.iter().flat_map(|word: &u32| word.to_le_bytes()).collect();
            bench.guest.copy_in(PAddr(TABLES + index as u64 * 32), &bytes);
        }
        let mut qmd = [0u32; 64];
        (qmd[12], qmd[13], qmd[14]) = (1, 1, 1);
        (qmd[18], qmd[19]) = (size[0] << 16, 1 | 1 << 16);
        (qmd[48], qmd[49]) = ((VA + PROGRAMS[0]) as u32, high);
        let row = size[0] as usize * 4;
        let place = |x, y, blocks| {
            let tiles = Tiles { height: blocks, ..Tiles::default() };
            tiles::tests::place(x, y, 0, row, size[1] as usize, tiles)
        };
        for step in 0..60 {
            if step % 5 == 4 {
                let mut other = State::new();
                other.colour(0, IMAGES[0].0, 0xd5, [size[0], size[1], 1], false);
                let (part, top) = (random.next(256) as u8, random.next(size[1]));
                other.set(0x814, IMAGES[0].1 << 4).set(0x10f8, 1 << 4).set(0xd6c, size[0] << 16);
                other.set(0xd70, top | size[1] << 16);
                other.values([(f32::from(part) / 255.0).to_bits(); 4]);
                bench.renderer.clear(&mut other, &Clear { flags: flags(0xf, 0, 0), layers: 1 });
                for y in top as usize..size[1] as usize {
                    (0..row).for_each(|x| memory[0][place(x, y, IMAGES[0].1)] = part);
                }
            }
            let [from, to] = [0; 2].map(|_: u32| random.next(size[1]));
            let words = [from, to, 0, 1];
            let data: Vec<u8> = words.iter().flat_map(|word: &u32| word.to_le_bytes()).collect();
            bench.renderer.inline_write(PAddr(CONSTANTS + 0x10), &data);
            bench.renderer.dispatch(&mut state, &Dispatch { qmd: &qmd });
            for x in 0..row {
                let byte = memory[0][place(x, from as usize, IMAGES[0].1)];
                for (memory, (_, blocks)) in memory.iter_mut().zip(IMAGES) {
                    memory[place(x, to as usize, blocks)] = byte;
                }
            }
            assert_eq!(bench.renderer.report().left_out.len(), 0, "{:?}", bench.renderer.report());
            if step % 7 == 6 {
                for (memory, (at, blocks)) in memory.iter().zip(IMAGES) {
                    bench.renderer.flush(PAddr(at), 0x8000);
                    let mut there = vec![0; 0x8000];
                    bench.guest.copy_out(PAddr(at), &mut there);
                    assert!(there == *memory, "step {step}, blocks {blocks}");
                }
            }
        }
        let report = bench.renderer.report();
        assert_eq!(report.launches, 60, "{report:?}");
    });
}

#[test]
fn an_image_that_has_little_memory_takes_little_on_the_card() {
    const FAR: u64 = 0x1000_0000;
    /// Two pieces of 128 x 128 pixels, with 0x20_0000 bytes from one row of blocks to the next.
    const PIECES: [[u64; 3]; 2] =
        [[FAR, 0x30_0000, 0x1_0000], [FAR + 0x20_0000, 0x34_0000, 0x1_0000]];
    let size = [4096u32, 2048u32];
    each_card(&[], |bench| {
        let program: Vec<u8> = COPY
            .lines()
            .map(str::trim)
            .filter(|line| !line.is_empty())
            .flat_map(|line| {
                assemble(line).unwrap_or_else(|why| panic!("{why}")).bits().to_le_bytes()
            })
            .collect();
        bench.guest.copy_in(PAddr(PROGRAMS[0]), &program);
        let mut state = State::new();
        state.1 = PIECES.to_vec();
        let high = (VA >> 32) as u32;
        state.set(0x2380, 0x20).set(0x2384, high).set(0x2388, (VA + CONSTANTS) as u32);
        state.set(0x1574, high).set(0x1578, (VA + TABLES) as u32).set(0x157c, 7);
        state.set(0x155c, high).set(0x1560, (VA + TABLES + 0x1000) as u32).set(0x1564, 7);
        let texture = [
            0x08 | 0x2492 << 7 & 0x7_ff80 | 2 << 19 | 3 << 22 | 4 << 25 | 5 << 28,
            (VA + FAR) as u32,
            ((VA + FAR) >> 32) as u32 | 3 << 21,
            4 << 3,
            (size[0] - 1) | (1 << 23),
            (size[1] - 1) | (1 << 31),
            0,
            0,
        ];
        let bytes: Vec<u8> = texture.iter().flat_map(|word: &u32| word.to_le_bytes()).collect();
        bench.guest.copy_in(PAddr(TABLES), &bytes);
        let mut random = Random(5);
        let mut memory: Vec<Vec<u8>> = Vec::new();
        for [_, place, size] in PIECES {
            let bytes: Vec<u8> = (0..size).map(|_| random.next(256) as u8).collect();
            bench.guest.copy_in(PAddr(place), &bytes);
            memory.push(bytes);
        }
        let mut qmd = [0u32; 64];
        (qmd[12], qmd[13], qmd[14]) = (1, 1, 1);
        (qmd[18], qmd[19]) = (40 << 16, 1 | 1 << 16);
        (qmd[48], qmd[49]) = ((VA + PROGRAMS[0]) as u32, high);
        let tiles = Tiles { height: 4, ..Tiles::default() };
        let row = size[0] as usize * 4;
        let place = |x, y| tiles::tests::place(x, y, 0, row, 128, tiles);
        for step in 0..12u32 {
            // Rows from 256 on have no memory, and are zero.
            let from = if step % 4 == 3 { 300 } else { random.next(256) };
            let to = random.next(256);
            let words = [from, to, 0, 0];
            let data: Vec<u8> = words.iter().flat_map(|word: &u32| word.to_le_bytes()).collect();
            bench.renderer.inline_write(PAddr(CONSTANTS + 0x10), &data);
            bench.renderer.dispatch(&mut state, &Dispatch { qmd: &qmd });
            for x in 0..160 {
                let at = place(x, from as usize % 128);
                let byte = memory.get(from as usize / 128).map_or(0, |memory| memory[at]);
                memory[to as usize / 128][place(x, to as usize % 128)] = byte;
            }
            assert_eq!(bench.renderer.report().left_out.len(), 0, "{:?}", bench.renderer.report());
        }
        for (memory, [_, place, size]) in memory.iter().zip(PIECES) {
            bench.renderer.flush(PAddr(place), size);
            let mut there = vec![0; size as usize];
            bench.guest.copy_out(PAddr(place), &mut there);
            assert!(there == *memory);
        }
        assert_eq!(bench.renderer.report().launches, 12);
        if lock(&bench.renderer.inner).gpu.sparse.is_some() {
            assert!(bench.renderer.memory_use().used < 16 << 20);
        }
    });
}

#[test]
fn indices_can_be_in_several_pieces_of_memory() {
    const FAR: u64 = 0x4000_0000;
    // The first two of the four are in one piece.
    const PLACES: [u64; 2] = [0x30_0000, 0x34_0000];
    each_card(&[], |bench| {
        for (format, bytes) in
            [(IndexFormat::U8, 1), (IndexFormat::U16, 2), (IndexFormat::U32, 4_usize)]
        {
            let half = bytes as u64 * 2;
            let mut state = drawing(&bench.guest);
            state.1 = vec![[FAR, PLACES[0], half], [FAR + half, PLACES[1], half]];
            state.set(0x17c8, ((VA + FAR) >> 32) as u32).set(0x17cc, (VA + FAR) as u32);
            state.set(0x17d0, ((VA + FAR) >> 32) as u32).set(0x17d4, (VA + FAR) as u32 + 0xffff);
            bench.guest.copy_in(PAddr(CONSTANTS + 0x10), &bytes_of(&[1.0, 0.0, 0.0, 1.0]));
            for (size, base) in [(16, 0_u32), (32, 4), (48, 1)] {
                let corners = bytes_of(&corners([0, 0, size, size], 0.0).concat());
                bench.renderer.inline_write(PAddr(VERTICES + u64::from(base) * 16), &corners);
                let list: Vec<u8> = (base..base + 4)
                    .flat_map(|index| index.to_le_bytes()[..bytes].to_vec())
                    .collect();
                bench.renderer.inline_write(PAddr(PLACES[0]), &list[..bytes * 2]);
                bench.renderer.inline_write(PAddr(PLACES[1]), &list[bytes * 2..]);
                let kind = DrawKind::Indexed { first: 0, count: 4, base_vertex: 0, format };
                let draw = Draw {
                    kind,
                    topology: 7,
                    first_instance: 0,
                    instances: 1,
                    inline_indices: &[],
                };
                bench.renderer.draw(&mut state, &draw);
            }
            let seen = bench.target(COLOURS, 0, COLOUR);
            for (at, pixel) in seen.as_chunks::<4>().0.iter().enumerate() {
                let (x, y) = (at as u32 % SIZE[0], at as u32 / SIZE[0]);
                let expected = if x < 48 && y < 48 { [255, 0, 0, 255] } else { [0; 4] };
                assert_eq!(*pixel, expected, "{format:?} {x}, {y}");
            }
            let report = bench.renderer.report();
            assert!(report.left_out.is_empty(), "{report:?}");
        }
    });
}

#[test]
fn vertices_can_be_in_several_pieces_of_memory() {
    // The first three corners are in one piece, the last is in another, and behind it is nothing.
    const FAR: u64 = 0x4000_0000;
    const PLACES: [u64; 2] = [0x30_0000, 0x34_0000];
    let draw = Draw {
        kind: DrawKind::Array { first: 0, count: 4 },
        topology: 7,
        first_instance: 0,
        instances: 1,
        inline_indices: &[],
    };
    each_card(&[], |bench| {
        let mut state = drawing(&bench.guest);
        state.1 = vec![[FAR, PLACES[0], 48], [FAR + 48, PLACES[1], 0x1000]];
        state.set(0x1c04, ((VA + FAR) >> 32) as u32).set(0x1c08, (VA + FAR) as u32);
        let colour = [255, 0, 0, 255];
        bench.guest.copy_in(PAddr(CONSTANTS + 0x10), &bytes_of(&[1.0, 0.0, 0.0, 1.0]));
        for size in [16, 32, 48] {
            let bytes = bytes_of(&corners([0, 0, size, size], 0.0).concat());
            // The second time and later, it is written as a command would, between draws.
            bench.renderer.inline_write(PAddr(PLACES[0]), &bytes[..48]);
            bench.renderer.inline_write(PAddr(PLACES[1]), &bytes[48..]);
            bench.renderer.draw(&mut state, &draw);
        }
        let seen = bench.target(COLOURS, 0, COLOUR);
        for (at, pixel) in seen.as_chunks::<4>().0.iter().enumerate() {
            let (x, y) = (at as u32 % SIZE[0], at as u32 / SIZE[0]);
            let expected = if x < 48 && y < 48 { colour } else { [0; 4] };
            assert_eq!(*pixel, expected, "{x}, {y}: {:?}", bench.renderer.report());
        }
        assert!(bench.renderer.report().left_out.is_empty());
    });
}

/// Attribute 1 has only its y. Attribute 2 is left out when bank 3 says so.
const PARTS: &str = "
    ALD R0, RZ, 0x80, RZ, more=0x3
    AST RZ, 0x70, RZ, R0, more=0x3
    FADD R4, RZ, c[0x3][0x10]
    AST RZ, 0x94, RZ, R4
    ISETP.NE.U32.AND P0, PT, RZ, c[0x3][0x14], PT, PT
    @P0 EXIT PT
    AST RZ, 0xa0, RZ, R4
    AST RZ, 0xac, RZ, R4
    EXIT PT";

#[test]
fn what_a_vertex_program_does_not_write_is_0_and_1_for_w() {
    let pixel = "
        IPA.CONSTANT R0, PT, 0x24, RZ
        IPA.CONSTANT R1, PT, 0x27, RZ
        IPA.CONSTANT R2, PT, 0x28, RZ
        IPA.CONSTANT R3, PT, 0x2b, RZ
        EXIT PT";
    each_card(&[], |bench| {
        let mut state = drawing(&bench.guest);
        let mut header = [0; 32];
        // Attributes 1 and 2 are those of one corner.
        (header[6], header[18]) = (0x55_5500, 0xf);
        put_program(&bench.guest, PROGRAMS[0], PARTS, [0; 32]);
        put_program(&bench.guest, PROGRAMS[1], pixel, header);
        let [width, height] = SIZE;
        let place = corners([0, 0, width, height], 0.5).concat();
        bench.guest.copy_in(PAddr(VERTICES), &bytes_of(&place));
        let kind = DrawKind::Array { first: 0, count: 4 };
        let draw = Draw { kind, topology: 7, first_instance: 0, instances: 1, inline_indices: &[] };
        for (left_out, expected) in [(1, [0, 255, 0, 255]), (0, [0, 255, 51, 51])] {
            let words = [0.2f32.to_le_bytes(), u32::to_le_bytes(left_out)].concat();
            bench.renderer.inline_write(PAddr(CONSTANTS + 0x10), &words);
            bench.renderer.draw(&mut state, &draw);
            assert_eq!(bench.target(COLOURS, 0, COLOUR)[..4], expected);
        }
    });
}

/// An array of 3 layers with 3 levels, and the parts of it that are targets of their own.
fn array() -> Shape {
    Shape {
        at: PAddr(IMAGE),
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
    }
}

/// One level of one layer of an image, as an image. `less` is how many of its rows are missing.
fn one_part(all: &Shape, level: u32, layer: u32, less: u32) -> Shape {
    let start: u64 = (0..level).map(|level| all.level_bytes(level)).sum();
    let [width, height, _] = all.level(level);
    Shape {
        at: PAddr(all.at.0 + all.step() * u64::from(layer) + start),
        width,
        height: height - less,
        layers: 1,
        levels: 1,
        tiles: all.rows(level).2,
        ..*all
    }
}

/// The image that the renderer has for a shape, which can have more layers and levels, and the bytes of all of them.
fn pixels_of(bench: &Bench, shape: Shape) -> (Shape, Vec<u8>) {
    let mut inner = lock(&bench.renderer.inner);
    let bytes = shape.bytes();
    let size = bytes.end - bytes.start;
    let place = Place::new(vec![Piece { start: 0, at: Some(bytes.start), size }]);
    let index = inner.shaped(shape, Arc::new(place), None, [false; 2]).unwrap().unwrap();
    let inner = &mut *inner;
    let target = inner.targets.target(index);
    (target.shape, target.read_all(&mut inner.recorder).unwrap())
}

/// The same from memory.
fn pixels_in(memory: &[u8], shape: &Shape) -> Vec<u8> {
    let mut start = shape.at.0 as usize;
    let mut all = Vec::new();
    for level in 0..shape.levels {
        let (row, rows, tiles) = shape.rows(level);
        for layer in 0..u64::from(shape.layers) {
            let from = &memory[start + (layer * shape.step()) as usize..];
            let place = |i: u32| {
                let (x, y) = ((i % row) as usize, (i / row) as usize);
                tiles::tests::place(x, y, 0, row as usize, rows as usize, tiles)
            };
            all.extend((0..row * rows).map(|i| from[place(i)]));
        }
        start += shape.level_bytes(level) as usize;
    }
    all
}

/// A state with a target of a shape that has one level.
fn target_of(shape: &Shape, number: u32) -> State {
    let mut state = State::new();
    state.colour(0, shape.at.0, number, [shape.width, shape.height, shape.layers], false);
    state.set(0x814, shape.tiles.height << 4).set(0x81c, (shape.step() / 4) as u32);
    state.set(0x10f8, 1 << 4);
    state
}

#[test]
fn layers_and_levels_that_are_drawn_one_by_one_are_read_as_one_image_without_memory() {
    each_card(&[], |bench| {
        let shape = array();
        let mut expected = Vec::new();
        for level in 0..3 {
            for layer in 0..3 {
                let part = one_part(&shape, level, layer, 0);
                let mut state = target_of(&part, 0xd5);
                let value = (level * 3 + layer + 1) as u8 * 16;
                state.values([(f32::from(value) / 255.0).to_bits(); 4]);
                state.set(0xd6c, part.width << 16).set(0xd70, part.height << 16);
                bench.renderer.clear(&mut state, &Clear { flags: flags(0xf, 0, 0), layers: 1 });
                expected.resize(expected.len() + (part.width * part.height * 4) as usize, value);
            }
        }
        assert!(pixels_of(bench, shape) == (shape, expected.clone()));
        // One of them again, and the whole gets only that.
        let part = one_part(&shape, 1, 2, 0);
        let mut state = target_of(&part, 0xd5);
        state.values([1f32.to_bits(); 4]);
        state.set(0xd6c, 32 << 16).set(0xd70, part.height << 16);
        bench.renderer.clear(&mut state, &Clear { flags: flags(0xf, 0, 0), layers: 1 });
        let size = (part.width * part.height * 4) as usize;
        let start = 3 * (shape.width * shape.height * 4) as usize + 2 * size;
        for row in expected[start..start + size].chunks_exact_mut(part.width as usize * 4) {
            row[..32 * 4].fill(255);
        }
        assert!(pixels_of(bench, shape) == (shape, expected.clone()));
        let report = bench.renderer.report();
        assert_eq!((report.stored.len(), report.loaded.len()), (0, 0), "{report:?}");
        assert_eq!(report.shared, 10);
    });
}

#[test]
fn an_image_and_targets_that_are_parts_of_it_have_the_same_pixels() {
    each_card(&[], |bench| {
        let whole = array();
        let layer = |layer: u32| Shape {
            at: PAddr(whole.at.0 + whole.step() * u64::from(layer)),
            layers: 1,
            ..whole
        };
        let two = Shape { layers: 2, ..layer(1) };
        let first =
            Shape { levels: 1, tiles: Tiles { layer: whole.step(), ..whole.tiles }, ..whole };
        let end = whole.bytes().end as usize;
        let mut random = Random(77);
        let mut memory = vec![0; end];
        for byte in &mut memory[IMAGE as usize..] {
            *byte = random.next(256) as u8;
        }
        bench.guest.copy_in(PAddr(IMAGE), &memory[IMAGE as usize..]);
        for step in 0..400 {
            let (level, at) = (random.next(3), random.next(3));
            // Some have fewer rows, but as many blocks.
            let part = one_part(&whole, level, at, random.next(2) * 3);
            match random.next(8) {
                0..=3 => {
                    let shape = if random.next(4) == 0 { first } else { part };
                    let number = [0xd5, 0xe4][random.next(2) as usize];
                    let mut state = target_of(&shape, number);
                    let value = random.next(256) as u8;
                    let (bits, pixel) = match number {
                        0xd5 => ((f32::from(value) / 255.0).to_bits(), [value; 4]),
                        _ => (value.into(), [value, 0, 0, 0]),
                    };
                    state.values([bits; 4]);
                    let mut rect = [0, 0, shape.width, shape.height];
                    if random.next(3) != 0 {
                        rect[0] = random.next(shape.width);
                        rect[3] = 1 + random.next(shape.height);
                    }
                    state.set(0xd6c, rect[0] | rect[2] << 16).set(0xd70, rect[1] | rect[3] << 16);
                    let start = random.next(shape.layers);
                    let layers = 1 + random.next(shape.layers - start);
                    let clear = Clear { flags: flags(0xf, 0, start), layers };
                    bench.renderer.clear(&mut state, &clear);
                    let (row, rows, tiles) = shape.rows(0);
                    for layer in start..start + layers {
                        let from = (shape.at.0 + shape.step() * u64::from(layer)) as usize;
                        for y in rect[1]..rect[3] {
                            for x in rect[0] * 4..rect[2] * 4 {
                                let (row, rows) = (row as usize, rows as usize);
                                let (x, y) = (x as usize, y as usize);
                                let place = tiles::tests::place(x, y, 0, row, rows, tiles);
                                memory[from + place] = pixel[x % 4];
                            }
                        }
                    }
                }
                4 => {
                    let start = IMAGE + u64::from(random.next((end as u64 - IMAGE) as u32 - 64));
                    let bytes: Vec<u8> = (0..64).map(|_| random.next(256) as u8).collect();
                    bench.renderer.inline_write(PAddr(start), &bytes);
                    memory[start as usize..][..64].copy_from_slice(&bytes);
                }
                5 if random.next(4) == 0 => {
                    bench.renderer.flush(PAddr(IMAGE), end as u64 - IMAGE);
                    let mut seen = vec![0; end - IMAGE as usize];
                    bench.guest.copy_out(PAddr(IMAGE), &mut seen);
                    assert!(seen == memory[IMAGE as usize..], "step {step}: memory");
                }
                _ => {
                    let shape = [whole, layer(at), two, first, part][random.next(5) as usize];
                    let (found, seen) = pixels_of(bench, shape);
                    assert!(seen == pixels_in(&memory, &found), "step {step}: {shape:?}");
                }
            }
        }
        assert!(bench.renderer.report().shared > 100);
    });
}

#[test]
fn layers_of_depths_that_are_drawn_one_by_one_are_read_as_one_image_without_memory() {
    each_card(&[], |bench| {
        for (number, format) in [(0x13, vk::Format::D16_UNORM), (0xa, vk::Format::D32_SFLOAT)] {
            let all = Shape { format, levels: 1, ..array() };
            let depths = [0.25f32, 0.5, 0.75];
            for (layer, depth) in (0..).zip(depths) {
                let part = one_part(&all, 0, layer, 0);
                let mut state = State::new();
                state.depth(part.at.0, number, [part.width, part.height, 1]);
                state.set(0xfec, part.tiles.height << 4).set(0xd90, depth.to_bits());
                state.set(0xd6c, part.width << 16).set(0xd70, part.height << 16);
                bench.renderer.clear(&mut state, &Clear { flags: 1, layers: 1 });
            }
            let mut inner = lock(&bench.renderer.inner);
            let bytes = all.bytes();
            let size = bytes.end - bytes.start;
            let place = Place::new(vec![Piece { start: 0, at: Some(bytes.start), size }]);
            let index = inner.shaped(all, Arc::new(place), None, [false; 2]).unwrap().unwrap();
            let inner = &mut *inner;
            let target = inner.targets.target(index);
            for (layer, depth) in (0..).zip(depths) {
                let seen = target.read(&mut inner.recorder, layer, vk::ImageAspectFlags::DEPTH);
                let pixel = match number {
                    0x13 => ((depth * 65535.0).round() as u16).to_le_bytes().to_vec(),
                    _ => depth.to_le_bytes().to_vec(),
                };
                let seen = seen.unwrap();
                assert!(
                    seen.chunks_exact(pixel.len()).all(|it| it == pixel),
                    "{number:#x} {layer}"
                );
            }
            // The next format is over the same memory.
            assert_eq!(inner.report.loaded.len(), 0);
            inner.targets.forget_all(&mut inner.recorder);
        }
        let report = bench.renderer.report();
        assert_eq!((report.stored.len(), report.shared), (0, 6), "{report:?}");
    });
}
