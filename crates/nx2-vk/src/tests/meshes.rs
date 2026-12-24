//! Draws of task and mesh programs, with plain draws between them. A model works out the pixels.

use nx2_gpu::DrawKind;

use super::draws::{
    COLOURS, CONSTANTS, PROGRAMS, VERTICES, bytes_of, corners, drawing, put_program,
};
use super::*;

const SIZE: [u32; 2] = [64, 48];
const TASK: u64 = 0x20_2000;
/// The mesh program behind the task program, the same without one, the pixel program and the header for whole primitives.
const MESHES: [u64; 2] = [0x20_3000, 0x20_4000];
const PIXEL: u64 = 0x20_5000;
const HEADER: u64 = 0x20_6000;
/// What the mesh programs read: [`RECTANGLES`] with 128 bytes each, how many mesh workgroups each task starts, and a pointer.
const BANK: u64 = 0x24_0000;
const GROUPS: u64 = 0x400;
const POINTER: u64 = 0x410;
/// What the pointer goes to: two channels for each rectangle, 128 bytes apart.
const MORE: u64 = 0x25_0000;
const RECTANGLES: u32 = 4;

/// A task starts mesh workgroups for its two rectangles.
const TASK_TEXT: &str = "
    S2R R0, 0x0
    ISETP.U32.AND.NE P0, PT, R0, RZ, PT, PT
    @P0 EXIT PT
    ISBERD.B32.ATTR R1, RZ, 0x0
    SHF.L.U32 R2, R1, 0x2, RZ
    LDC.B32 R3, R2, c[0x3][0x400]
    ISBEWR.B32.ATTR.O RZ, 0x4, R3
    SHF.L.U32 R4, R1, 0x1, RZ
    ISBEWR.B32.ATTR.O RZ, 0xc, R4
    EXIT PT";

/// A workgroup makes one rectangle of four vertices and two triangles. Red and green are of the vertices, and blue and alpha
/// of the triangles, through the pointer.
const MESH_TEXT: &str = "
    S2R R0, 0x0
    ISBERD.B32.ATTR R1, RZ, 0x0
    ISBERD.B32.ATTR R2, RZ, 0xc
    IADD3 R1, PT, PT, R1, R2, RZ, !PT, !PT
    SHF.L.U32 R3, R1, 0x7, RZ
    ISETP.U32.AND.EQ P0, PT, R0, RZ, PT, PT
    MOV R4, 0x2, lanes=0xf
    @P0 ISBEWR.B32.MAP.O RZ, 0x3, R4
    ISETP.U32.AND.GE P1, PT, R0, 0x4, PT, PT
    @P1 EXIT PT
    SHF.L.U32 R5, R0, 0x4, RZ
    IADD3 R5, PT, PT, R5, R3, RZ, !PT, !PT
    LDC.B64 R6, R5, c[0x3][0x0]
    LDC.B64 R8, R5, c[0x3][0x8]
    SHF.L.U32 R10, R0, 0x2, RZ
    ISBEWR.B32.ATTR.SKEW.O R10, 0x0, R6
    ISBEWR.B32.ATTR.SKEW.O R10, 0x80, R7
    ISBEWR.B32.ATTR.SKEW.O R10, 0x100, R8
    ISBEWR.B32.ATTR.SKEW.O R10, 0x180, R9
    LDC.B64 R12, R3, c[0x3][0x40]
    ISBEWR.B32.ATTR.SKEW.O R10, 0x200, R12
    ISBEWR.B32.ATTR.SKEW.O R10, 0x280, R13
    ISETP.U32.AND.GE P2, PT, R0, 0x2, PT, PT
    @P2 EXIT PT
    ULDC.B64 UR4, c[0x3][0x410]
    LDG.UR64.B32 R14, PT, R3, UR4, 0x0, PT
    LDG.UR64.B32 R15, PT, R3, UR4, 0x4, PT
    ISBEWR.B32.ATTR.SKEW.O R10, 0x300, R14
    ISBEWR.B32.ATTR.SKEW.O R10, 0x380, R15
    IMAD.U32 R16, PT, R0, 0x3, RZ, P0
    IADD3 R17, PT, PT, R0, 0x1, RZ, !PT, !PT
    IADD3 R18, PT, PT, R0, 0x2, RZ, !PT, !PT
    ISBEWR.U8.MAP.O R16, 0x4, RZ
    ISBEWR.U8.MAP.O R16, 0x5, R17
    ISBEWR.U8.MAP.O R16, 0x6, R18
    EXIT PT";

const PIXEL_TEXT: &str = "
    IPA.CONSTANT R0, PT, 0x20, RZ
    IPA.CONSTANT R1, PT, 0x21, RZ
    IPA.CONSTANT R2, PT, 0x24, RZ
    IPA.CONSTANT R3, PT, 0x25, RZ
    EXIT PT";

/// A header whose output map has the position, or not, and four bits for each generic attribute.
fn header(position: bool, generic: u16) -> [u32; 32] {
    let mut header = [0; 32];
    // Bytes 53, 54 and 55.
    header[13] = (u32::from(position) * 0xf0) << 8 | u32::from(generic) << 16;
    header
}

fn slot(state: &mut State, index: usize, at: Option<u64>) {
    let (base, at) = (0x2000 + index * 0x40, at.map(|at| VA + at));
    state.set(base, u32::from(at.is_some()) | (index as u32) << 4);
    let at = at.unwrap_or(0);
    state.set(base + 0x14, (at >> 32) as u32).set(base + 0x18, at as u32);
}

#[test]
fn meshes_draw_what_a_model_works_out() {
    each_card(&[], |bench| {
        if lock(&bench.renderer.inner).gpu.meshes.is_none() {
            println!("without mesh programs");
            return;
        }
        let mut state = drawing(&bench.guest);
        put_program(&bench.guest, TASK, TASK_TEXT, [0; 32]);
        put_program(&bench.guest, MESHES[0], MESH_TEXT, header(true, 3));
        let alone = MESH_TEXT.replace("ISBERD.B32.ATTR R2, RZ, 0xc", "MOV R2, RZ, lanes=0xf");
        put_program(&bench.guest, MESHES[1], &alone, header(true, 3));
        put_program(&bench.guest, HEADER, "", header(false, 0x30));
        let mut of_pixels = [0; 32];
        // The first two components of inputs 0 and 1 are flat.
        (of_pixels[6], of_pixels[18]) = (0x505, 0xf);
        put_program(&bench.guest, PIXEL, PIXEL_TEXT, of_pixels);
        state
            .set(0x1150, 4 | 4 << 4 | 2 << 13)
            .set(0x1154, 32 << 20)
            .set(0x1158, 32 | 1 << 12 | 1 << 22);
        // Its size is behind it.
        let pointer = [(VA + MORE) as u32, (VA >> 32) as u32, 0x200, 0];
        let pointer: Vec<u8> = pointer.iter().flat_map(|word| word.to_le_bytes()).collect();
        bench.renderer.inline_write(PAddr(BANK + POINTER), &pointer);

        let mut pixels = vec![[0u8; 4]; (SIZE[0] * SIZE[1]) as usize];
        let mut random = Random(4711);
        for step in 0..120 {
            let mut rectangles = Vec::new();
            for index in 0..RECTANGLES {
                let (left, top) = (random.next(SIZE[0]), random.next(SIZE[1]));
                let rectangle = [
                    left,
                    top,
                    left + 1 + random.next(SIZE[0] - left),
                    top + 1 + random.next(SIZE[1] - top),
                ];
                let colour = [0; 4].map(|_| random.next(256) as u8);
                rectangles.push((rectangle, colour));
                let channels = colour.map(|channel| f32::from(channel) / 255.0);
                let words = [&corners(rectangle, 0.0).concat()[..], &channels[..2]].concat();
                let at = u64::from(index) * 0x80;
                bench.renderer.inline_write(PAddr(BANK + at), &bytes_of(&words));
                bench.renderer.inline_write(PAddr(MORE + at), &bytes_of(&channels[2..]));
            }
            let kind = random.next(3);
            let mut drawn: Vec<u32> = Vec::new();
            let kind = if kind == 2 {
                // A plain draw of the first one.
                let (rectangle, colour) = rectangles[0];
                bench.guest.copy_in(PAddr(VERTICES), &bytes_of(&corners(rectangle, 0.0).concat()));
                bench.renderer.invalidate(PAddr(VERTICES), 64);
                let channels = colour.map(|channel| f32::from(channel) / 255.0);
                bench.renderer.inline_write(PAddr(CONSTANTS + 0x10), &bytes_of(&channels));
                slot(&mut state, 1, Some(PROGRAMS[0]));
                slot(&mut state, 3, None);
                slot(&mut state, 4, None);
                slot(&mut state, 5, Some(PROGRAMS[1]));
                state.set(0x2380, 0x20).set(0x2388, (VA + CONSTANTS) as u32);
                drawn.push(0);
                DrawKind::Array { first: 0, count: 4 }
            } else {
                let has_task = kind == 1;
                slot(&mut state, 1, Some(if has_task { TASK } else { MESHES[1] }));
                slot(&mut state, 3, has_task.then_some(MESHES[0]));
                slot(&mut state, 4, Some(HEADER));
                slot(&mut state, 5, Some(PIXEL));
                state.set(0x2380, 0x420).set(0x2388, (VA + BANK) as u32);
                let count = if has_task {
                    let groups = [random.next(3), random.next(3)];
                    for (task, groups) in (0..).zip(groups) {
                        drawn.extend((0..groups).map(|group| task * 2 + group));
                    }
                    let bytes = groups.map(u32::to_le_bytes).concat();
                    bench.renderer.inline_write(PAddr(BANK + GROUPS), &bytes);
                    2
                } else {
                    let count = 1 + random.next(RECTANGLES);
                    drawn.extend(0..count);
                    count
                };
                DrawKind::Mesh { first: 0, count }
            };
            let topology = if matches!(kind, DrawKind::Mesh { .. }) { 0 } else { 7 };
            let draw =
                Draw { kind, topology, first_instance: 0, instances: 1, inline_indices: &[] };
            bench.renderer.draw(&mut state, &draw);
            for index in drawn {
                let ([left, top, right, bottom], colour) = rectangles[index as usize];
                for y in top..bottom {
                    pixels[(y * SIZE[0] + left) as usize..(y * SIZE[0] + right) as usize]
                        .fill(colour);
                }
            }
            if step % 20 == 19 {
                assert_eq!(bench.target(COLOURS, 0, COLOUR), pixels.concat(), "step {step}");
            }
        }
    });
}
