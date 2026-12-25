//! Task and mesh programs. The evaluator runs them, a plain rasterizer here draws what they leave, and each pixel is compared.

use super::*;
use nx2_shader::eval::Words;
use nx2_shader::ir::Space;

const TASKS: u32 = 2;
const VERTICES: usize = 40;
const PRIMITIVES: usize = 36;
/// Where the bank has two coordinates for each vertex, and three corners for each primitive.
const PLACES: usize = 0x400;
const CORNERS: usize = 0x4000;
/// The bytes of the bank.
const END: usize = 0x5000;
/// How many mesh workgroups have places of their own.
const GROUPS: usize = 8;

/// Each lane writes a word, from the bank and from memory, also from behind the ends of both, and the first two write the number of workgroups and where the task's places start.
const TASK: &str = "
    S2R R0, 0x0
    ISBERD.B32.ATTR R1, RZ, 0x0
    SHF.L.U32 R2, R0, 0x2, RZ
    LDC.B32 R3, R2, c[0x0][0x40]
    IMAD.U32 R3, PT, R3, 0x10dcd, R1, P0
    LDC.B32 R7, R2, c[0x0][0x6000]
    ULDC.B64 UR4, c[0x0][0x20]
    LDG.UR64.B32 R8, PT, R2, UR4, 0x200, PT
    LDG.UR64.B32 R9, PT, R2, UR4, 0xa000, PT
    IADD3 R3, PT, PT, R3, R7, R8, !PT, !PT
    IADD3 R3, PT, PT, R3, R9, RZ, !PT, !PT
    ISBEWR.B32.ATTR.O R2, 0x10, R3
    ISETP.U32.AND.EQ P0, PT, R0, 0x1, PT, PT
    ISETP.U32.AND.EQ P1, PT, R0, RZ, PT, PT
    SHF.L.U32 R4, R1, 0x2, RZ
    LDC.B32 R5, R4, c[0x0][0x0]
    @P0 ISBEWR.B32.ATTR.O RZ, 0x4, R5
    @!P1 EXIT PT
    SHF.L.U32 R6, R1, 0x2, RZ
    ISBEWR.B32.ATTR.O RZ, 0xc, R6
    EXIT PT";

/// Each lane writes one vertex and one primitive, and those that have one a second of each, behind the first 32. Lane 3 writes
/// the number of primitives.
const MESH: &str = "
    S2R R0, 0x0
    ISBERD.B32.ATTR R1, RZ, 0x0
    ISBERD.B32.ATTR R2, RZ, 0xc
    IADD3 R3, PT, PT, R1, R2, RZ, !PT, !PT
    LOP3 R3, PT, R3, 0x7, RZ, 0xc0, !PT
    SHF.L.U32 R4, R0, 0x2, RZ
    ISBERD.B32.ATTR R5, R4, 0x10
    LOP3 R6, PT, R1, 0x1f, RZ, 0xc0, !PT
    SHFL.IDX R7, PT, R5, R6, 0x1f
    IMAD.U32 R8, PT, R3, 0x140, RZ, P0
    IMAD.U32 R8, PT, R0, 0x8, R8, P0
    MOV R9, R4, lanes=0xf
    MOV R10, R0, lanes=0xf
    ISETP.U32.AND.EQ P1, PT, R0, 0x3, PT, PT
    IADD3 R11, PT, PT, R5, 0x5, RZ, !PT, !PT
    LOP3 R11, PT, R11, 0x7, RZ, 0xc0, !PT
    SHFL.IDX R11, PT, R11, 0x3, 0x1f
    IADD3 R11, PT, PT, R11, 0x1c, RZ, !PT, !PT
    @P1 ISBEWR.B32.MAP.O RZ, 0x3, R11
VERTEX:
    LDC.B64 R12, R8, c[0x0][0x400]
    ISBEWR.B32.ATTR.SKEW.O R9, 0x0, R12
    ISBEWR.B32.ATTR.SKEW.O R9, 0x80, R13
    MOV R14, 0x3f000000, lanes=0xf
    ISBEWR.B32.ATTR.SKEW.O R9, 0x100, R14
    MOV R14, 0x3f800000, lanes=0xf
    ISBEWR.B32.ATTR.SKEW.O R9, 0x180, R14
    IMAD.U32 R15, PT, R7, R10, R5, P0
    SHF.R.U32.HI R15, RZ, 0x8, R15
    I2F.U.TO_F32.FROM_32 R15, R15
    ISBEWR.B32.ATTR.SKEW.O R9, 0x200, R15
    IADD3 R16, PT, PT, R10, R1, RZ, !PT, !PT
    I2F.U.TO_F32.FROM_32 R16, R16
    ISBEWR.B32.ATTR.SKEW.O R9, 0x280, R16
    ISETP.U32.AND.GE P2, PT, R10, 0x20, PT, PT
    @P2 BRA %PRIMITIVE, PT
    IADD3 R10, PT, PT, R10, 0x20, RZ, !PT, !PT
    IADD3 R8, PT, PT, R8, 0x100, RZ, !PT, !PT
    IADD3 R9, PT, PT, R9, 0x300, RZ, !PT, !PT
    ISETP.U32.AND.LT P3, PT, R10, 0x28, PT, PT
    @P3 BRA %VERTEX, PT
PRIMITIVE:
    MOV R10, R0, lanes=0xf
    MOV R9, R4, lanes=0xf
AGAIN:
    IMAD.U32 R17, PT, R3, 0x24, R10, P0
    IMAD.U32 R17, PT, R17, 0xc, RZ, P0
    LDC.B64 R18, R17, c[0x0][0x4000]
    LDC.B32 R20, R17, c[0x0][0x4008]
    IMAD.U32 R21, PT, R10, 0x3, RZ, P0
    ISBEWR.U8.MAP.O R21, 0x4, R18
    ISBEWR.U8.MAP.O R21, 0x5, R19
    ISBEWR.U8.MAP.O R21, 0x6, R20
    IMAD.U32 R22, PT, R7, 0x3039, R10, P0
    SHF.R.U32.HI R22, RZ, 0x9, R22
    I2F.U.TO_F32.FROM_32 R22, R22
    ISBEWR.B32.ATTR.SKEW.O R9, 0x600, R22
    I2F.U.TO_F32.FROM_32 R23, R10
    ISBEWR.B32.ATTR.SKEW.O R9, 0x680, R23
    IADD3 R10, PT, PT, R10, 0x20, RZ, !PT, !PT
    IADD3 R9, PT, PT, R9, 0x100, RZ, !PT, !PT
    ISETP.U32.AND.LT P3, PT, R10, 0x24, PT, PT
    @P3 BRA %AGAIN, PT
    EXIT PT";

const PIXEL: &str = "
    IPA.CONSTANT R0, PT, 0x20, RZ
    IPA.CONSTANT R1, PT, 0x21, RZ
    IPA.CONSTANT R2, PT, 0x25, RZ
    IPA.CONSTANT R3, PT, 0x27, RZ
    EXIT PT";

/// A header whose output map has PrimitiveId to position as bits, and four bits for each generic attribute.
pub fn header(system: u8, generic: u128) -> [u32; 32] {
    let mut bytes = [0; 128];
    bytes[53] = system;
    bytes[54..70].copy_from_slice(&generic.to_le_bytes());
    let words = bytes.as_chunks().0;
    std::array::from_fn(|at| u32::from_le_bytes(words[at]))
}

/// Runs a workgroup in plain Rust.
fn run(stage: Stage, drawn: &mut Drawn, group: u32, words: &mut Words) {
    let program = lift::lift(stage, drawn, true).expect("the program can be lifted");
    let place = |lane| Place { local: [lane as u32, 0, 0], group: [group, 0, 0] };
    let places: Vec<Place> = (0..LANES).map(place).collect();
    eval::run(&program, &places, drawn, words, 1 << 20).expect("the program ends");
}

/// Which pixels a triangle covers, whose corners are in 256ths of a pixel. `None` is one whose middle is on an edge.
fn covers(corners: [[i64; 2]; 3], [x, y]: [usize; 2]) -> Option<bool> {
    let (x, y) = (x as i64 * 256 + 128, y as i64 * 256 + 128);
    let side = |a: [i64; 2], b: [i64; 2]| (b[0] - a[0]) * (y - a[1]) - (b[1] - a[1]) * (x - a[0]);
    let [a, b, c] = corners;
    let sides = [side(a, b), side(b, c), side(c, a)];
    let area = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
    if area == 0 {
        return Some(false);
    }
    let is_outside = sides.iter().any(|side| side * area < 0);
    if is_outside { Some(false) } else { (!sides.contains(&0)).then_some(true) }
}

#[test]
fn tasks_and_meshes() {
    let gpu = Gpu::new();
    // Lanes see each other only in a subgroup of 32.
    let has_lanes = gpu.as_ref().is_some_and(|gpu| gpu.host.subgroup32);
    let mesh_text = if has_lanes {
        MESH.to_owned()
    } else {
        MESH.replace("SHFL.IDX R7, PT, R5, R6, 0x1f", "MOV R7, R1, lanes=0xf")
            .replace("SHFL.IDX R11, PT, R11, 0x3, 0x1f", "MOV R11, R11, lanes=0xf")
    };
    let mut unclear = 0;
    let mut drawn_pixels = 0;
    let mut compared = [0; 2];
    for round in rounds(12) {
        let mut random = Random(seed(7000) + u64::from(round));
        let mut bank: Vec<u32> = (0..END / 4).map(|_| random.next()).collect();
        (bank[POINTER as usize / 4], bank[POINTER as usize / 4 + 1]) =
            (MEMORY as u32, (MEMORY >> 32) as u32);
        for (at, count) in (0..TASKS).enumerate() {
            bank[at] = random.below(3) + u32::from(round % 4 != 0) * (count % 2);
        }
        for place in &mut bank[PLACES / 4..][..GROUPS * VERTICES * 2] {
            // From -1 to 1 in steps of a sixteenth of a pixel, moved so that the middle of a pixel is seldom on an edge.
            *place = ((*place % 128) as f32 / 64.0 - 1.0 + 1.0 / 128.0).to_bits();
        }
        for corner in &mut bank[CORNERS / 4..][..GROUPS * PRIMITIVES * 3] {
            // The upper bits do not count. A few name vertices that are not there.
            let vertex =
                if *corner % 64 == 0 { VERTICES as u32 } else { *corner / 64 % VERTICES as u32 };
            *corner = *corner << 8 | vertex;
        }
        // Triangles, SET_MESH_SHADER_B with the threads, and SET_MESH_INIT_SHADER with 2 lines of 128 bytes.
        let mesh = [
            4 | (VERTICES as u32) << 4 | (PRIMITIVES as u32) << 13,
            32 << 20,
            32 | 2 << 12 | 2 << 22,
        ];
        let of_primitives = header(0, 0xa0);
        let drawn = |text: &str, header| Drawn {
            code: program(text),
            header,
            bank: bank.clone(),
            second: TexelKind::Float,
            mesh,
            of_primitives: Some(of_primitives),
            state: State::default(),
        };
        let mut pixel_header = [0; 32];
        // Two flat components of input 0, and the second and fourth of input 1. All of the first colour.
        (pixel_header[6], pixel_header[18]) = (0x4405, 0xf);
        let mut programs = [
            (Stage::Task, drawn(TASK, [0; 32])),
            (Stage::Mesh, drawn(&mesh_text, header(0xf0, 3))),
            (Stage::Fragment, drawn(PIXEL, pixel_header)),
        ];
        // With descriptors, and by address.
        let ways = [false, true].map(|meshes_by_address| -> Vec<Translation> {
            (0..)
                .zip(&mut programs)
                .map(|(set, (stage, drawn))| {
                    let host = gpu.as_ref().map_or(HostProfile::default(), |gpu| gpu.host);
                    let host = HostProfile { meshes_by_address, ..host };
                    let made = translate(*stage, set, drawn, &host).expect("a translation");
                    validate(&made.spirv);
                    made
                })
                .collect()
        });
        for way in &ways {
            assert_eq!((way[1].outputs, way[1].primitive_outputs), (0xa3, 0xa0));
        }

        // For each pixel its values, or that it is not clear which they are.
        let mut expected = vec![Some([CLEAR; 4]); SIDE * SIDE];
        for task in 0..TASKS {
            let mut payload = Words::new();
            run(Stage::Task, &mut programs[0].1, task, &mut payload);
            let groups = payload.get(&(Space::Payload, None, 1)).copied().unwrap_or(0);
            for group in 0..groups {
                let mut words = payload.clone();
                run(Stage::Mesh, &mut programs[1].1, group, &mut words);
                let word = |space, at: usize| words[&(space, None, at as u32)];
                for primitive in 0..(word(Space::Map, 3) as usize).min(PRIMITIVES) {
                    let corners =
                        [0, 1, 2].map(|at| word(Space::Map, 4 + 3 * primitive + at) as usize);
                    if corners.iter().any(|&corner| corner >= VERTICES) {
                        continue;
                    }
                    let line = |of: usize, line: usize| {
                        f32::from_bits(word(Space::Lines, of / 32 * 6 * 32 + line * 32 + of % 32))
                    };
                    let places = corners.map(|at| {
                        [0, 1]
                            .map(|axis| ((line(at, axis) + 1.0) * 0.5 * SIDE as f32 * 256.0) as i64)
                    });
                    let more = |line: usize| {
                        let at = 2 * 6 * 32 + primitive / 32 * 2 * 32 + line * 32 + primitive % 32;
                        f32::from_bits(word(Space::Lines, at))
                    };
                    // What is the same for the whole triangle comes from its first corner.
                    let color = [line(corners[0], 4), line(corners[0], 5), more(0), more(1)];
                    for (at, pixel) in expected.iter_mut().enumerate() {
                        match covers(places, [at % SIDE, at / SIDE]) {
                            Some(true) => *pixel = Some(color),
                            Some(false) => {}
                            None => *pixel = None,
                        }
                    }
                }
            }
        }
        unclear += expected.iter().filter(|pixel| pixel.is_none()).count();
        drawn_pixels += expected.iter().flatten().filter(|pixel| pixel[0] != CLEAR).count();
        let Some(gpu) = gpu.as_ref().filter(|gpu| gpu.meshes.is_some()) else { continue };
        for (by_address, translations) in [false, true].into_iter().zip(&ways) {
            if !(if by_address { gpu.has_addresses } else { gpu.has_mesh_sets }) {
                continue;
            }
            compared[usize::from(by_address)] += 1;
            let name = format!("Mesh {round}, by address: {by_address}");
            let [color, ..] = gpu.draw(
                &programs.iter().map(|(stage, _)| *stage).zip(translations).collect::<Vec<_>>(),
                &bank,
                &What::Meshes(TASKS),
                TexelKind::Float,
                &name,
            );
            let found = color.as_chunks::<4>().0.iter().map(|pixel| pixel.map(f32::from_bits));
            for (at, (expected, found)) in expected.iter().zip(found).enumerate() {
                let Some(expected) = expected else { continue };
                let place = (at % SIDE, at / SIDE);
                assert_eq!(*expected, found, "{}: {name}, pixel {place:?}", gpu.name);
            }
        }
    }
    assert!(drawn_pixels > 0, "nothing was drawn");
    let [with_sets, by_address] = compared;
    eprintln!(
        "{}: meshes from seed {}: {with_sets} rounds with descriptors and {by_address} by address; {drawn_pixels} pixels drawn, and {unclear} not compared, as an edge goes through their middle",
        name_of(gpu.as_ref()),
        seed(7000)
    );
}

/// A mesh program without a task program draws one point, 4 pixels wide. The pixel program gives the place inside of it.
#[test]
fn a_point() {
    let mesh = "
        S2R R0, 0x0
        ISETP.U32.AND.NE P0, PT, R0, RZ, PT, PT
        @P0 EXIT PT
        MOV R1, 0x40800000, lanes=0xf
        ISBEWR.B32.ATTR.SKEW.O RZ, 0x0, R1
        ISBEWR.B32.ATTR.SKEW.O RZ, 0x80, RZ
        ISBEWR.B32.ATTR.SKEW.O RZ, 0x100, RZ
        MOV R1, 0x3f000000, lanes=0xf
        ISBEWR.B32.ATTR.SKEW.O RZ, 0x180, R1
        MOV R1, 0x3f800000, lanes=0xf
        ISBEWR.B32.ATTR.SKEW.O RZ, 0x200, R1
        ISBEWR.U8.MAP.O RZ, 0x4, RZ
        MOV R1, 0x1, lanes=0xf
        ISBEWR.B32.MAP.O RZ, 0x3, R1
        EXIT PT";
    let pixel = "
        IPA.PASS R0, PT, 0xb8, RZ
        IPA.PASS R1, PT, 0xb9, RZ
        MOV R2, RZ, lanes=0xf
        MOV R3, RZ, lanes=0xf
        EXIT PT";
    let gpu = Gpu::new();
    let mut pixel_header = [0; 32];
    pixel_header[18] = 0xf;
    let programs = [(Stage::Mesh, mesh, header(0xf8, 0)), (Stage::Fragment, pixel, pixel_header)];
    let translations = programs.map(|(stage, text, header)| {
        let mut drawn = Drawn {
            code: program(text),
            header,
            bank: Vec::new(),
            second: TexelKind::Float,
            // Points, one of them, from 32 lanes.
            mesh: [1 << 4 | 1 << 13, 32 << 20, 0],
            of_primitives: None,
            state: State::default(),
        };
        let host = gpu.as_ref().map_or(HostProfile::default(), |gpu| gpu.host);
        let made = translate(stage, set(stage), &mut drawn, &host).expect("a translation");
        validate(&made.spirv);
        (stage, made)
    });
    // Mesa's compiler for Intel crashes when a mesh program and `PointCoord` are in one pipeline.
    let is_intel = |gpu: &Gpu| gpu.has_faults && !gpu.is_llvmpipe;
    let Some(gpu) = gpu.as_ref().filter(|gpu| gpu.meshes.is_some() && !is_intel(gpu)) else {
        eprintln!("{}: a point is not compared", name_of(gpu.as_ref()));
        return;
    };
    let shaders = translations.each_ref().map(|(stage, made)| (*stage, made));
    let [color, ..] = gpu.draw(&shaders, &[], &What::Meshes(1), TexelKind::Float, "A point");
    for (at, pixel) in color.as_chunks::<4>().0.iter().enumerate() {
        let place = [at % SIDE, at / SIDE];
        let inside = place.iter().all(|place| (2..6).contains(place));
        let [x, y] = place.map(|place| (place as f32 - 1.5) / 4.0);
        let expected = if inside { [x, y, 0.0, 0.0] } else { [CLEAR; 4] };
        assert_eq!(pixel.map(f32::from_bits), expected, "{}: pixel {place:?}", gpu.name);
    }
    eprintln!("{}: a point", gpu.name);
}
