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
