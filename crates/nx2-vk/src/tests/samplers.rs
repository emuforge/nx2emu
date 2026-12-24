//! What samplers do besides taking one texel.

use nx2_gpu::DrawKind;

use super::draws::*;
use super::holes::{header_of, tables};
use super::*;

const IMAGE: u64 = 0x26_0000;

/// The colour of a draw that takes a texture at a place, with the header and the sampler that are given.
fn taken(bench: &mut Bench, header: [u32; 8], sampler: [u32; 8], place: [f32; 2]) -> [u8; 4] {
    let mut state = drawing(&bench.guest);
    tables(&mut state);
    seen(bench, &mut state, header, sampler, place)
}

/// The same with a state that has the tables and a target.
pub fn seen(
    bench: &mut Bench,
    state: &mut dyn EngineState,
    header: [u32; 8],
    sampler: [u32; 8],
    place: [f32; 2],
) -> [u8; 4] {
    let mut program = [0; 32];
    program[18] = 0xf;
    put_program(&bench.guest, PROGRAMS[1], TEXEL, program);
    header_of(bench, 5, header);
    header_of(bench, 0x1000 / 32 + 3, sampler);
    bench.guest.copy_in(PAddr(VERTICES), &bytes_of(&corners([0, 0, 64, 48], 0.0).concat()));
    let mut data = bytes_of(&[place[0], place[1], 0.0]);
    data.extend((5u32 | 3 << 20).to_le_bytes());
    bench.renderer.inline_write(PAddr(CONSTANTS + 0x10), &data);
    let draw = Draw {
        kind: DrawKind::Array { first: 0, count: 4 },
        topology: 7,
        first_instance: 0,
        instances: 1,
        inline_indices: &[],
    };
    bench.renderer.draw(state, &draw);
    assert!(bench.renderer.report().left_out.is_empty(), "{:?}", bench.renderer.report());
    let seen = bench.target(COLOURS, 0, COLOUR);
    let pixels = seen.as_chunks::<4>().0;
    assert!(pixels.iter().all(|pixel| *pixel == pixels[0]));
    pixels[0]
}

/// The header of 4 x 4 texels in one GOB.
fn header(format: u32, part: u32, sources: [u32; 4], is_srgb: bool) -> [u32; 8] {
    let sources = sources.iter().zip([19, 22, 25, 28]).map(|(source, at)| source << at);
    [
        format | (0x249 * part) << 7 | sources.sum::<u32>(),
        (VA + IMAGE) as u32,
        (VA >> 32) as u32 | 3 << 21,
        0,
        3 | u32::from(is_srgb) << 22 | 1 << 23,
        3 | 1 << 31,
        0,
        0,
    ]
}

#[test]
fn a_border_has_the_colour_of_the_sampler() {
    each_card(&[], |bench| {
        let colour = [51, 102, 153, 204].map(|part| (part as f32 / 255.0).to_bits());
        let [r, g, b, a] = colour;
        // The border on all sides, and a colour of its own for sRGB: 188, 0 and 255.
        let own = [3 | 3 << 3 | 3 << 6 | 1 << 13, 1 | 1 << 4 | 2 << 6, 188 << 24, 255 << 20];
        let sampler = [own[0], own[1], own[2], own[3], r, g, b, a];
        let plain = [2, 3, 4, 5];
        let outside = [-0.5, 0.5];
        assert_eq!(taken(bench, header(8, 2, plain, false), sampler, outside), [51, 102, 153, 204]);
        assert_eq!(taken(bench, header(8, 2, plain, false), sampler, [0.5, 0.5]), [0; 4]);
        let turned = header(8, 2, [4, 3, 2, 5], false);
        assert_eq!(taken(bench, turned, sampler, outside), [153, 102, 51, 204]);
        let [r, g, b, a] = taken(bench, header(8, 2, plain, true), sampler, outside);
        // 188 of sRGB is 128.3 of 255 in linear light.
        assert!((127..=129).contains(&r) && (g, b, a) == (0, 255, 204), "{r} {g} {b} {a}");
        // Vulkan's own colours, and none at all for a way that has no border.
        let white =
            [own[0] & !(1 << 13), own[1], 0, 0, 0x3f80_0000, 0x3f80_0000, 0x3f80_0000, 0x3f80_0000];
        assert_eq!(taken(bench, header(8, 2, plain, false), white, outside), [255; 4]);
        let edge = [2 | 2 << 3 | 2 << 6, own[1], 0, 0, colour[0], colour[1], colour[2], colour[3]];
        assert_eq!(taken(bench, header(8, 2, plain, false), edge, outside), [0; 4]);
    });
}

#[test]
fn a_sampler_takes_the_least_or_the_most_of_the_texels() {
    each_card(&[], |bench| {
        // Rows of a GOB are 16 bytes apart within its halves, so each texel is written by its place.
        let texels: [[u8; 4]; 4] = [[9, 40, 1, 1], [200, 70, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1]];
        let mut gob = vec![0; 512];
        for (y, row) in texels.iter().enumerate() {
            for (x, texel) in row.iter().enumerate() {
                gob[crate::tiles::tests::place(x, y, 0, 4, 4, Tiles::default())] = *texel;
            }
        }
        bench.guest.copy_in(PAddr(IMAGE), &gob);
        // The corner between the first two texels of the first two rows.
        let corner = [0.25, 0.25];
        for (mode, wanted) in [(0u32, 80), (1, 9), (2, 200)] {
            let sampler = [2 | 2 << 3 | 2 << 6, 2 | 2 << 4 | 2 << 6 | mode << 10, 0, 0, 0, 0, 0, 0];
            let [r, ..] = taken(bench, header(0x1d, 2, [2, 0, 0, 7], false), sampler, corner);
            assert!(r.abs_diff(wanted) <= 1, "mode {mode}: {r}");
        }
    });
}

#[test]
fn images_that_no_picture_uses_make_room_for_others() {
    const TEXELS: u64 = 0x40_0000;
    const EACH: u64 = 0x4_0000;
    const FAR: PAddr = PAddr(0xc0_0000);
    each_card(&[], |bench| {
        let mut state = drawing(&bench.guest);
        tables(&mut state);
        let mut random = Random(3);
        // Textures of 256 x 256 with one colour each: 256 KiB.
        let colours: Vec<[u8; 4]> =
            (0..24).map(|_| std::array::from_fn(|_| random.next(256) as u8)).collect();
        let texture = |index: usize| {
            let at = VA + TEXELS + index as u64 * EACH;
            [
                0x08 | 0x2492 << 7 & 0x7_ff80 | 2 << 19 | 3 << 22 | 4 << 25 | 5 << 28,
                at as u32,
                (at >> 32) as u32 | 3 << 21,
                4 << 3,
                255 | 1 << 23,
                255 | 1 << 31,
                0,
                0,
            ]
        };
        for (index, colour) in colours.iter().enumerate() {
            let at = PAddr(TEXELS + index as u64 * EACH);
            bench.guest.copy_in(at, &colour.repeat(256 * 256));
        }
        let nearest = [2 | 2 << 3 | 2 << 6, 1 | 1 << 4 | 2 << 6, 0xfff << 12, 0, 0, 0, 0, 0];
        let taken = |bench: &Bench| bench.renderer.inner.lock().unwrap().recorder.memory.taken;
        // A target that only the card has, and that nothing uses again.
        let mut other = State::new();
        other.colour(0, FAR.0, 0xd5, [64, 48, 1], false);
        other.values([51, 102, 153, 204].map(|part| (part as f32 / 255.0).to_bits()));
        bench.renderer.clear(&mut other, &Clear { flags: flags(0xf, 0, 0), layers: 1 });
        seen(bench, &mut state, texture(0), nearest, [0.5; 2]);
        let base = taken(bench);
        bench.renderer.inner.lock().unwrap().limits = [base + 6 * EACH, base + 10 * EACH];
        let mut most = 0;
        for round in 0..240usize {
            // A few textures at a time, and later others.
            let index = (round / 40 * 4 + round % 4) % colours.len();
            let seen = seen(bench, &mut state, texture(index), nearest, [0.5; 2]);
            assert_eq!(seen, colours[index], "round {round}");
            bench.renderer.present(&[], &[], &|_| None);
            most = most.max(taken(bench));
        }
        // Without any memory left, a draw drops what no draw of this picture used.
        let few = taken(bench) + EACH / 2;
        {
            let mut inner = bench.renderer.inner.lock().unwrap();
            (inner.limits, inner.recorder.memory.most) = ([u64::MAX; 2], few);
        }
        for (index, colour) in colours.iter().enumerate().take(12) {
            let seen = seen(bench, &mut state, texture(index), nearest, [0.5; 2]);
            assert_eq!(seen, *colour, "texture {index}");
            bench.renderer.present(&[], &[], &|_| None);
        }
        let report = bench.renderer.report();
        assert!(report.dropped >= 12, "{report:?}");
        assert!(most < base + 14 * EACH, "{base:#x} {most:#x}");
        bench.renderer.flush(FAR, 4);
        let mut bytes = [0; 4];
        bench.guest.copy_out(FAR, &mut bytes);
        assert_eq!(bytes, [51, 102, 153, 204]);
        // It went to memory when it was dropped, and not only now.
        assert_eq!(report.stored.len(), 1, "{report:?}");
    });
}
