//! What the state adds to a program: `Environment`'s answers that are not about the program itself.

use super::{CLEAR, Drawn, Gpu, SIDE, What, name_of, program, set, validate};
use nx2_shader::{AlphaTest, Comparison, HostProfile, Stage, TexelKind, Translation, translate};

#[derive(Clone, Copy, Default)]
pub struct State {
    pub times_w: u32,
    pub undoes_w: bool,
    pub alpha_test: Option<AlphaTest>,
    pub has_two_sources: bool,
    pub point_size: Option<u32>,
    pub is_y_negated: bool,
}

/// The place, and a generic output from another attribute.
const VERTEX: &str = "
    ALD R4, RZ, 0x80, RZ, more=0x3
    ALD R8, RZ, 0x90, RZ, more=0x3
    AST RZ, 0x70, RZ, R4, more=0x3
    AST RZ, 0x80, RZ, R8, more=0x3
    EXIT PT";

fn made(
    gpu: Option<&Gpu>,
    stage: Stage,
    text: &str,
    header: [u32; 32],
    state: State,
) -> Translation {
    let mut drawn = Drawn {
        code: program(text),
        header,
        bank: Vec::new(),
        second: TexelKind::Float,
        // For a mesh program: points, one of them, from 32 lanes.
        mesh: [1 << 4 | 1 << 13, 32 << 20, 0],
        of_primitives: None,
        state,
    };
    let host = gpu.map_or(HostProfile::default(), |gpu| gpu.host);
    let made = translate(stage, set(stage), &mut drawn, &host).expect("a translation");
    validate(&made.spirv);
    made
}

/// A header of a pixel program with these ways to interpolate input 0, and all of the first colour.
fn pixel_header(input: u32) -> [u32; 32] {
    let mut header = [0; 32];
    (header[6], header[18]) = (input, 0xf);
    header
}

/// Corners of a triangle over the whole picture, with a w each. The generic input is the place on the screen.
fn corners(w: [f32; 3]) -> [super::Vertex; 3] {
    let places = [[-1.0, -1.0], [3.0, -1.0], [-1.0, 3.0]];
    [0, 1, 2].map(|at| {
        let ([x, y], w) = (places[at], w[at]);
        [[x * w, y * w, 0.5 * w, w].map(f32::to_bits), [x, y, 0.0, 1.0].map(f32::to_bits), [0; 4]]
    })
}

/// What is in proportion on the screen stays so when it is written times w.
#[test]
fn in_proportion_on_the_screen() {
    let pixel = "
        IPA.PASS R0, PT, 0x20, RZ
        IPA.PASS R1, PT, 0x21, RZ
        MOV R2, RZ, lanes=0xf
        MOV R3, RZ, lanes=0xf
        EXIT PT";
    let gpu = Gpu::new();
    let vertices = corners([1.0, 2.0, 5.0]);
    for scaled in [false, true] {
        let state = State { times_w: u32::from(scaled), undoes_w: scaled, ..State::default() };
        let vertex = made(gpu.as_ref(), Stage::Vertex, VERTEX, [0; 32], state);
        let pixel = made(gpu.as_ref(), Stage::Fragment, pixel, pixel_header(0b1111), state);
        let Some(gpu) = &gpu else { continue };
        // llvmpipe has NaN in some pixels of what the host interpolates on the screen.
        if gpu.is_llvmpipe && !scaled {
            continue;
        }
        let shaders = [(Stage::Vertex, &vertex), (Stage::Fragment, &pixel)];
        let what = What::Triangle(&vertices);
        let [color, ..] = gpu.draw(&shaders, &[], &what, TexelKind::Float, "On the screen");
        for (at, pixel) in color.as_chunks::<4>().0.iter().enumerate() {
            for (part, place) in [at % SIDE, at / SIDE].into_iter().enumerate() {
                let expected = (place as f32 + 0.5) / SIDE as f32 * 2.0 - 1.0;
                let found = f32::from_bits(pixel[part]);
                assert!(
                    (found - expected).abs() < 1e-3,
                    "{}: scaled: {scaled}, pixel {at}, part {part}: {found} for {expected}",
                    gpu.name
                );
            }
        }
    }
    eprintln!("{}: in proportion on the screen", name_of(gpu.as_ref()));
}

/// Whether a column is drawn.
type Passes = fn(usize) -> bool;

/// The alpha is the column, and column 3 is the one that it is compared with.
#[test]
fn an_alpha_test() {
    let pixel = "
        IPA.PASS R3, PT, 0x1c, RZ
        MOV R0, RZ, lanes=0xf
        MOV R1, RZ, lanes=0xf
        S2R R2, 0x12
        EXIT PT";
    let ways: [(Comparison, Passes); 7] = [
        (Comparison::Never, |_| false),
        (Comparison::Less, |x| x < 3),
        (Comparison::Equal, |x| x == 3),
        (Comparison::LessEqual, |x| x <= 3),
        (Comparison::Greater, |x| x > 3),
        (Comparison::NotEqual, |x| x != 3),
        (Comparison::GreaterEqual, |x| x >= 3),
    ];
    let gpu = Gpu::new();
    let vertices = corners([1.0; 3]);
    let vertex = made(gpu.as_ref(), Stage::Vertex, VERTEX, [0; 32], State::default());
    for (round, (how, passes)) in ways.into_iter().enumerate() {
        let test = AlphaTest { how, with: 3.5_f32.to_bits() };
        let is_y_negated = round % 2 == 1;
        let state = State { alpha_test: Some(test), is_y_negated, ..State::default() };
        let pixel = made(gpu.as_ref(), Stage::Fragment, pixel, pixel_header(0), state);
        let Some(gpu) = &gpu else { continue };
        let shaders = [(Stage::Vertex, &vertex), (Stage::Fragment, &pixel)];
        let what = What::Triangle(&vertices);
        let [color, _, depth] = gpu.draw(&shaders, &[], &what, TexelKind::Float, "An alpha test");
        for (at, pixel) in color.as_chunks::<4>().0.iter().enumerate() {
            let x = at % SIDE;
            let y = if is_y_negated { -1.0 } else { 1.0 };
            let (color, far) =
                if passes(x) { ([0.0, 0.0, y, x as f32 + 0.5], 0.5) } else { ([CLEAR; 4], 1.0) };
            let found = (pixel.map(f32::from_bits), f32::from_bits(depth[at]));
            assert_eq!(found, (color, far), "{}: {how:?}, pixel {at}", gpu.name);
        }
    }
    eprintln!("{}: an alpha test", name_of(gpu.as_ref()));
}

/// Both colours are of location 0, also when the program writes only the first.
#[test]
fn two_sources() {
    let pixel = "
        MOV R0, RZ, lanes=0xf
        MOV R1, RZ, lanes=0xf
        MOV R2, RZ, lanes=0xf
        MOV R3, RZ, lanes=0xf
        EXIT PT";
    let state = State { has_two_sources: true, ..State::default() };
    let made = made(None, Stage::Fragment, pixel, pixel_header(0), state);
    let mut found = [0; 3];
    let mut at = 5;
    while at < made.spirv.len() {
        let words = &made.spirv[at..][..(made.spirv[at] >> 16) as usize];
        // OpDecorate with Location and Index.
        match words {
            [first, _, 30, 0] if first & 0xffff == 71 => found[0] += 1,
            [first, _, 32, 0] if first & 0xffff == 71 => found[1] += 1,
            [first, _, 32, 1] if first & 0xffff == 71 => found[2] += 1,
            _ => {}
        }
        at += words.len();
    }
    assert_eq!(found, [8, 4, 4]);
}

/// A point without a size of its own has the state's. From a mesh program it is drawn, 4 pixels wide.
#[test]
fn the_size_of_a_point() {
    let mesh = "
        S2R R0, 0x0
        ISETP.U32.AND.NE P0, PT, R0, RZ, PT, PT
        @P0 EXIT PT
        ISBEWR.B32.ATTR.SKEW.O RZ, 0x0, RZ
        ISBEWR.B32.ATTR.SKEW.O RZ, 0x80, RZ
        MOV R1, 0x3f000000, lanes=0xf
        ISBEWR.B32.ATTR.SKEW.O RZ, 0x100, R1
        MOV R1, 0x3f800000, lanes=0xf
        ISBEWR.B32.ATTR.SKEW.O RZ, 0x180, R1
        ISBEWR.U8.MAP.O RZ, 0x4, RZ
        MOV R1, 0x1, lanes=0xf
        ISBEWR.B32.MAP.O RZ, 0x3, R1
        EXIT PT";
    let pixel = "
        MOV R0, RZ, lanes=0xf
        MOV R1, RZ, lanes=0xf
        MOV R2, RZ, lanes=0xf
        MOV R3, RZ, lanes=0xf
        EXIT PT";
    let gpu = Gpu::new();
    let state = State { point_size: Some(4.0_f32.to_bits()), ..State::default() };
    made(gpu.as_ref(), Stage::Vertex, VERTEX, [0; 32], state);
    let mesh = made(gpu.as_ref(), Stage::Mesh, mesh, super::mesh::header(0xf0, 0), state);
    let pixel = made(gpu.as_ref(), Stage::Fragment, pixel, pixel_header(0), State::default());
    let Some(gpu) = gpu.as_ref().filter(|gpu| gpu.meshes.is_some()) else { return };
    let shaders = [(Stage::Mesh, &mesh), (Stage::Fragment, &pixel)];
    let [color, ..] = gpu.draw(&shaders, &[], &What::Meshes(1), TexelKind::Float, "A size");
    for (at, pixel) in color.as_chunks::<4>().0.iter().enumerate() {
        let inside = [at % SIDE, at / SIDE].iter().all(|place| (2..6).contains(place));
        let expected = if inside { [0.0; 4] } else { [CLEAR; 4] };
        assert_eq!(pixel.map(f32::from_bits), expected, "{}: pixel {at}", gpu.name);
    }
    eprintln!("{}: the size of a point", gpu.name);
}
