use super::lift;
use crate::eval::{Memory, Place, Words, run};
use crate::isa::assemble;
use crate::{
    ComputeSizes, Environment, Error, HostProfile, Resource, Stage, TexelKind, TextureKind,
    translate,
};
use std::collections::BTreeMap;

/// A program, 32 words of bank 0, and memory by address. The words at 0x10 and 0x18 are pointers.
struct World {
    code: Vec<u128>,
    memory: BTreeMap<u64, u32>,
}

impl World {
    fn new(text: &str) -> Self {
        let code = text.lines().map(str::trim).filter(|line| !line.is_empty());
        let code = code.map(|line| assemble(line).unwrap_or_else(|e| panic!("{e}")).bits());
        Self { code: code.collect(), memory: BTreeMap::new() }
    }

    /// Runs one invocation, and gives what is at 0x1_0000_0000.
    fn run(mut self) -> u32 {
        let program = lift(Stage::Compute, &mut self, true).unwrap();
        run(&program, &[Place::default()], &mut self, &mut Words::new(), 1000).unwrap();
        self.memory[&0x1_0000_0000]
    }
}

impl Environment for World {
    fn header(&self) -> &[u32; 32] {
        &[0; 32]
    }
    fn instruction(&mut self, offset: u32) -> Option<u128> {
        self.code.get(offset as usize / 16).copied()
    }
    fn constant(&mut self, _: u32, offset: u32) -> Option<u32> {
        Some(match offset {
            0x14 | 0x1c => 1,
            0x18 => 0x1000,
            _ => 0,
        })
    }
    fn texture(&mut self, _: u32) -> Option<(TextureKind, TexelKind)> {
        None
    }
    fn is_pointer(&mut self, _: u32, offset: u32) -> bool {
        matches!(offset, 0x10 | 0x18)
    }
    fn compute(&self) -> ComputeSizes {
        ComputeSizes { workgroup: [1; 3], ..ComputeSizes::default() }
    }
    fn mesh(&self) -> [u32; 3] {
        [0; 3]
    }
}

impl Memory for World {
    fn constant(&mut self, bank: u8, offset: u32) -> u32 {
        Environment::constant(self, bank.into(), offset).unwrap()
    }
    fn load(&mut self, address: u64, _: u8) -> Option<u32> {
        self.memory.get(&address).copied()
    }
    fn store(&mut self, address: u64, _: u8, value: u32) -> bool {
        self.memory.insert(address, value);
        true
    }
}

const POINTER: &str = "ULDC.B64 UR4, c[0x0][0x10]\n";
const DONE: &str = "\nSTG.UR64.B32 RZ, UR4, 0x0, R0\nEXIT PT";

fn result(text: &str) -> u32 {
    World::new(&format!("{POINTER}{text}{DONE}")).run()
}

/// Calls that never return, more of them in a row than any stack of calls has, and a return by a copy of the link.
#[test]
fn a_return_goes_where_its_register_says() {
    let mut text = String::from("MOV R0, 0x1, lanes=0xf\n");
    for _ in 0..40 {
        text += "CALL.REL.NOINC 0x0, PT\nIADD3 R0, PT, PT, R0, 0x1, RZ, !PT, !PT\n";
    }
    assert_eq!(result(&text), 41);

    // By offset: 0x20 calls 0x60 and returns to 0x30, and that skips the function. The function ends at 0x80.
    let copied = "MOV R4, 0x30, lanes=0xf
        CALL.REL.NOINC 0x30, PT
        IADD3 R0, PT, PT, R0, 0x5, RZ, !PT, !PT
        BRA 0x40, PT
        NOP
        MOV R6, R4, lanes=0xf
        IADD3 R0, PT, PT, R0, 0x7, RZ, !PT, !PT
        RET.REL.NODEC R6, -0x90, PT";
    assert_eq!(result(copied), 12);
}

/// Results worked out by hand.
#[test]
fn instructions_have_these_results() {
    let mov = |register: u32, value: u32| format!("MOV R{register}, {value:#x}, lanes=0xf\n");
    // 0x1_ffff_ffff + 1 in two words.
    let pair = mov(2, !0) + &mov(3, 1);
    let carry = "IADD3 R4, P0, PT, R2, 0x1, RZ, !PT, !PT\nIADD3.X R0, PT, PT, R3, RZ, RZ, P0, !PT";
    assert_eq!(result(&(pair + carry)), 2);
    // 5 - 5 has a carry, as 5 + !5 + 1 is 2^32.
    let minus = mov(2, 5) + "IADD3 R4, P0, PT, R2, -R2, RZ, !PT, !PT\nSEL R0, RZ, 0x7, !P0";
    assert_eq!(result(&minus), 7);
    let bytes = mov(2, 0x8877_6655) + &mov(3, 0x4433_2211) + "PRMT R0, R2, 0xb074, R3";
    assert_eq!(result(&bytes), 0xff55_4411);
    let shift = mov(2, 0x8000_0001) + &mov(3, 0xf000_0003);
    assert_eq!(result(&(shift.clone() + "SHF.R.U64 R0, R2, 0x4, R3")), 0x3800_0000);
    assert_eq!(result(&(shift.clone() + "SHF.R.S32.HI R0, RZ, 0x4, R3")), 0xff00_0000);
    assert_eq!(result(&(shift + "SHF.L.U64.HI R0, R2, 0x4, R3")), 0x38);
    assert_eq!(result(&(mov(2, 0xc) + "LOP3 R0, PT, R2, 0xa, RZ, 0x3c, !PT")), 6);
    assert_eq!(result(&(mov(2, 0x4b00_0000) + "F2I.S.TO_32.FROM_F32.RZ R0, -R2")), 0xff80_0000);
}

/// An instruction that writes its own guard still runs as a whole.
#[test]
fn a_guard_is_read_once() {
    let text = "MOV R2, 0xffffffff, lanes=0xf
        MOV R0, 0x3, lanes=0xf
        PLOP3 P0, PT, PT, PT, PT, 0xff, 0xff
        @P0 IADD3 R0, P0, PT, RZ, 0x4, RZ, !PT, !PT";
    assert_eq!(result(text), 4);
}

#[test]
fn an_address_needs_one_pointer() {
    let host = HostProfile::default();
    let translated = |text: &str| translate(Stage::Compute, 0, &mut World::new(text), &host);
    let one = translated(&format!("{POINTER}{DONE}")).unwrap();
    let constants = Resource::ConstantBuffer { bank: 0, size: 0x18 };
    let buffer = Resource::StorageBuffer { bank: 0, offset: 0x10, written: true };
    assert!(one.resources.contains(&constants) && one.resources.contains(&buffer));
    assert_eq!((one.resources.len(), one.unstructured_blocks), (2, 0));

    let two = "ULDC.B64 UR4, c[0x0][0x10]\nULDC.B64 UR6, c[0x0][0x18]\nISETP.U32.AND.EQ P0, PT, R0, c[0x0][0x20], PT, PT
        MOV R2, UR4, lanes=0xf\nMOV R3, UR5, lanes=0xf\n@P0 MOV R2, UR6, lanes=0xf\n@P0 MOV R3, UR7, lanes=0xf
        STG.A64.UR64.B32 R2, URZ, 0x0, R0\nEXIT PT";
    let error = translated(two).unwrap_err().to_string();
    assert!(error.contains("2 pointers"), "{error}");
}

#[test]
fn what_is_not_translated_is_named() {
    let refused = |text: &str| lift(Stage::Compute, &mut World::new(text), true).unwrap_err();
    for text in [
        "FMUL.RM.D2 R0, R0, R0",
        "S2R R0, 0x50",
        "BRX R2, 0x0, PT",
        "TXD.2D R0, RZ, PT, R2, RZ, mask=0x1",
    ] {
        let Error::Instruction { offset, name, unknown, .. } =
            refused(&format!("NOP\n{text}\nEXIT PT"))
        else {
            panic!("{text}");
        };
        assert_eq!((offset, unknown), (16, 0), "{text}");
        assert!(name.is_some_and(|name| text.starts_with(name)), "{text}: {name:?}");
    }
    let Error::Instruction { unknown, .. } = refused("CSMTEST P0, PT, PT, test=0x5\nEXIT PT")
    else {
        panic!("it is an instruction");
    };
    assert_eq!(unknown, 5 << 32);
    assert!(matches!(refused("NOP"), Error::Other(_)));
}

/// Random bits, and more often those at the ends of ranges.
fn random(state: &mut u64) -> u32 {
    *state = state.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(0x1405_7b7e_f767_814f);
    let bits = (*state >> 33) as u32;
    let ends = [0, 0x8000_0000, 1, 0x7f7f_ffff, 0x7f80_0000, 0x0080_0000, 0x3f80_0000, 0x7fc0_0000];
    match bits & 7 {
        0 => ends[(bits >> 3) as usize % 8],
        // Around the exponents that a half has.
        1..=5 => ((bits >> 3) % (45 << 23)) + (98 << 23) + ((bits & 1) << 31),
        _ => (*state >> 20) as u32,
    }
}

/// An exact number in units of 2^-48, or `None` for a half that is infinite or not a number.
fn exact(half: u32) -> Option<i128> {
    let (exponent, digits) = (half >> 10 & 31, i128::from(half & 0x3ff));
    let size = match exponent {
        31 => return None,
        0 => digits << 24,
        _ => (digits + 1024) << (23 + exponent),
    };
    Some(if half & 0x8000 != 0 { -size } else { size })
}

/// The half for an exact number that is not zero, found by looking at all of them.
fn rounded(number: i128, to: &str) -> u32 {
    let sign = if number < 0 { 0x8000 } else { 0 };
    let size = number.abs();
    let (mut low, mut high) = (0, 0x7c00);
    let value = |half| if half == 0x7c00 { 1 << 64 } else { exact(half).unwrap() };
    while high - low > 1 {
        let middle = (low + high) / 2;
        if value(middle) <= size { low = middle } else { high = middle }
    }
    let up = match to {
        "" => {
            let twice = 2 * size;
            let middle = value(low) + value(high);
            twice > middle || twice == middle && low & 1 == 1
        }
        "RM" => sign != 0 && value(low) != size,
        "RP" => sign == 0 && value(low) != size,
        _ => false,
    };
    sign | if up { high } else { low }
}

#[test]
fn halves_are_rounded_once() {
    let mov = |register: u32, value: u32| format!("MOV R{register}, {value:#x}, lanes=0xf\n");
    let mut state = 7;
    for at in 0..0x1_0000_u32 {
        if at % 37 != 0 && at & 0x7c00 != 0 && at & 0x7c00 != 0x7c00 {
            continue;
        }
        let wide = f32::from_bits(result(&(mov(2, at) + "F2F.TO_F32.FROM_F16 R0, R2")));
        match exact(at) {
            Some(number) => {
                assert_eq!(f64::from(wide), number as f64 / 2_f64.powi(48), "{at:#x}");
                assert_eq!(wide.is_sign_negative(), at & 0x8000 != 0);
            }
            None => assert!(if at & 0x3ff == 0 { wide.is_infinite() } else { wide.is_nan() }),
        }
    }
    for _ in 0..4000 {
        let bits = random(&mut state);
        let x = f64::from(f32::from_bits(bits));
        for to in ["", "RM", "RP", "RZ"] {
            let dot = if to.is_empty() { "" } else { "." };
            let text = format!("F2F.TO_F16.FROM_F32{dot}{to} R0, R2");
            let half = result(&(mov(2, bits) + &text));
            // Units of 2^-48 cut a small number off, so what is left of it is kept as one more.
            let units = x * 2_f64.powi(48);
            let expected = if x.is_nan() {
                0x7e00
            } else if x.is_infinite() || x == 0.0 {
                bits >> 16 & 0x8000 | if x == 0.0 { 0 } else { 0x7c00 }
            } else if units.abs() < 1.0 {
                rounded(units.signum() as i128, to)
            } else {
                rounded((units as i128).clamp(-(1 << 70), 1 << 70), to)
            };
            assert_eq!(half, expected, "{bits:#x} {to}: {half:#x} {expected:#x}");
        }
        let [a, b, c] = [0; 3].map(|_: u32| random(&mut state) >> 13 & 0xffff);
        let values = mov(2, a) + &mov(3, b) + &mov(4, c);
        let (Some(x), Some(y), Some(z)) = (exact(a), exact(b), exact(c)) else { continue };
        let product = (x >> 24) * (y >> 24);
        for (text, number) in [
            ("HADD2 R0, R2, R3", x + y),
            ("HMUL2 R0, R2, R3", product),
            ("HFMA2 R0, R2, R3, R4", product + z),
        ] {
            let half = result(&(values.clone() + text)) & 0xffff;
            let expected = if number == 0 { half & 0x8000 } else { rounded(number, "") };
            assert_eq!(half, expected, "{text}: {a:#x} {b:#x} {c:#x}");
        }
    }
}

#[test]
fn a_part_of_a_register_becomes_a_float() {
    let values = "MOV R2, 0x80017ffe, lanes=0xf\n".to_owned();
    for (text, expected) in [
        ("I2F.U.TO_F32.FROM_16 R0, R2", 32766.0),
        ("I2F.U.TO_F32.FROM_16 R0, R2.P1", 32769.0),
        ("I2F.S.TO_F32.FROM_16 R0, R2.P1", -32767.0),
        ("I2F.U.TO_F32.FROM_8 R0, R2", 254.0),
        ("I2F.U.TO_F32.FROM_8 R0, R2.P1", 127.0),
        ("I2F.S.TO_F32.FROM_8 R0, R2.P3", -128.0),
    ] {
        assert_eq!(f32::from_bits(result(&(values.clone() + text))), expected, "{text}");
    }
}

#[test]
fn floats_are_rounded_as_the_instruction_says() {
    let mov = |register: u32, value: u32| format!("MOV R{register}, {value:#x}, lanes=0xf\n");
    let nearest = |number: f64, to: &str| {
        let float = number as f32;
        let wide = f64::from(float);
        let wrong = match to {
            "RM" => wide > number,
            "RP" => wide < number,
            _ => wide.abs() > number.abs(),
        };
        match (wrong, wide > number) {
            (true, true) => float.next_down(),
            (true, false) => float.next_up(),
            _ => float,
        }
    };
    let mut state = 3;
    for _ in 0..4000 {
        let (a, b) = (random(&mut state), random(&mut state));
        let values = mov(2, a) + &mov(3, b);
        let (x, y) = (f64::from(f32::from_bits(a)), f64::from(f32::from_bits(b)));
        for to in ["RM", "RP", "RZ"] {
            let float = |text: String| f32::from_bits(result(&(values.clone() + &text)));
            // A product of two floats is exact in 64 bits, and so is a sum of two that are not too far apart.
            let product = float(format!("FMUL.{to} R0, R2, R3"));
            let expected = nearest(x * y, to);
            let same = product == expected || product.is_nan() && expected.is_nan();
            assert!(same, "{a:#x} * {b:#x} {to}: {product:e} {expected:e}");
            let flushed = |x: f32| if x.is_subnormal() { 0.0_f32.copysign(x) } else { x };
            // Also products near the least normal number, and near 2^-79.
            let exponent = |product: i32| {
                let exponent = (127 + product - (a >> 23 & 255) as i32).clamp(1, 254);
                b & 0x807f_ffff | (exponent as u32) << 23
            };
            for b in [b, exponent(0), exponent(1), exponent(27), exponent(47), exponent(49)] {
                let values = mov(2, a) + &mov(3, b);
                let product = float(values + &format!("FMUL.{to}.FTZ R0, R2, R3"));
                let [x, y] = [a, b].map(|x| f64::from(flushed(f32::from_bits(x))));
                let expected = flushed(nearest(x * y, to));
                let same = product.to_bits() == expected.to_bits()
                    || product.is_nan() && expected.is_nan();
                assert!(same, "{a:#x} * {b:#x} FTZ.{to}: {product:e} {expected:e}");
            }
            let far = (a >> 23 & 255).abs_diff(b >> 23 & 255) > 28;
            if !far || x == 0.0 || y == 0.0 {
                let sum = float(format!("FADD.{to} R0, R2, R3"));
                let expected = nearest(x + y, to);
                let same = sum == expected || sum.is_nan() && expected.is_nan();
                assert!(same, "{a:#x} + {b:#x} {to}: {sum:e} {expected:e}");
            }
            let whole = float(format!("I2F.S.TO_F32.FROM_32.{to} R0, R2"));
            assert_eq!(whole, nearest(f64::from(a as i32), to), "{a:#x} {to}");
            let whole = float(format!("I2F.U.TO_F32.FROM_32.{to} R0, R2"));
            assert_eq!(whole, nearest(f64::from(a), to), "{a:#x} {to}");
        }
    }
    // Whole numbers, whose product and sum are exact in 128 bits.
    for _ in 0..8000 {
        let mut whole = |most: u32| {
            let word = random(&mut state);
            let float = ((word >> 8) as f32) * f32::from_bits((127 + (word & 255) % most) << 23);
            if word & 0x80 != 0 { -float } else { float }
        };
        let [a, b, c] = [whole(20), whole(20), whole(70)];
        let exact = a as i128 * b as i128 + c as i128;
        let values = [a, b, c].map(f32::to_bits);
        let values = mov(2, values[0]) + &mov(3, values[1]) + &mov(4, values[2]);
        let near = exact as f32;
        let wide = near as i128;
        let expected = if wide.abs() <= exact.abs() {
            near
        } else if exact > 0 {
            near.next_down()
        } else {
            near.next_up()
        };
        let fused = f32::from_bits(result(&(values + "FFMA.RZ R0, R2, R3, R4")));
        assert_eq!(fused, expected, "{a:e} * {b:e} + {c:e}");
    }
    assert_eq!(result(&(mov(2, 0x3f80_0000) + "FADD.RM R0, R2, -R2")), 0x8000_0000);
    assert_eq!(result(&(mov(2, 0x3f80_0000) + "FADD.RP R0, R2, -R2")), 0);
}

/// Lanes meet in one place only where they can go apart around a barrier.
#[test]
fn a_barrier_that_all_lanes_pass_stays_where_it_is() {
    let meets = |least: &str, inside: &str| {
        let text = format!(
            "S2R R0, 0x21
            MOV R1, RZ, lanes=0xf
            MOV R2, RZ, lanes=0xf
            BAR.SYNC
            {inside}
            IADD3 R2, PT, PT, R2, 0x3, RZ, !PT, !PT
            IADD3 R1, PT, PT, R1, 0x1, RZ, !PT, !PT
            ISETP.U32.AND.LT P0, PT, R1, {least}, PT, PT
            @P0 BRA -0x70, PT
            EXIT PT"
        );
        let program = lift(Stage::Compute, &mut World::new(&text), true).unwrap();
        let mut values = program.blocks.iter().flat_map(|block| &block.instructions);
        values.any(|&value| program.op(value) == crate::ir::Op::Meet)
    };
    let own = "ISETP.U32.AND.LT P1, PT, R0, 0x4, PT, PT";
    let skip = &format!("{own}\n@P1 BRA 0x10, PT");
    let end = &format!("{own}\n@P1 EXIT PT");
    let nothing = "NOP\nNOP";
    for least in ["0x4", "c[0x0][0x20]"] {
        assert!(!meets(least, nothing));
        assert!(!meets(least, skip));
        assert!(meets(least, end));
    }
    // The lane says how often, by itself or through what a branch left.
    assert!(meets("R0", nothing));
    assert!(meets("R2", skip));
}

#[test]
fn bindless_bda_spirv_validates_for_buffers_textures_images_and_push_constants() {
    use std::io::Write;
    use std::process::{Command, Stdio};

    struct BindlessWorld {
        code: Vec<u128>,
        in_pixels: bool,
    }
    impl BindlessWorld {
        fn new(text: &str, in_pixels: bool) -> Self {
            let code = text
                .lines()
                .map(str::trim)
                .filter(|line| !line.is_empty())
                .map(|line| assemble(line).unwrap_or_else(|e| panic!("{e}")).bits())
                .collect();
            Self { code, in_pixels }
        }
    }
    impl Environment for BindlessWorld {
        fn header(&self) -> &[u32; 32] {
            &[0; 32]
        }
        fn instruction(&mut self, offset: u32) -> Option<u128> {
            self.code.get(offset as usize / 16).copied()
        }
        fn constant(&mut self, bank: u32, offset: u32) -> Option<u32> {
            Some(match (bank, offset) {
                (0, 0x10) => 0x0,
                (0, 0x14) => 0x1,
                (0, 0x20) => 0x100,
                (0, 0x24) => 0x200,
                (0, 0x28) => 0x300,
                (0, 0x2c) => 0x400,
                _ => 0,
            })
        }
        fn texture(&mut self, handle: u32) -> Option<(TextureKind, TexelKind)> {
            Some(match handle {
                0x100 => (TextureKind::D2, TexelKind::Float),
                0x200 => (TextureKind::D2, TexelKind::Uint),
                0x300 => (TextureKind::D2Array, TexelKind::Float),
                0x400 => (TextureKind::D2, TexelKind::Uint),
                _ => (TextureKind::D2, TexelKind::Float),
            })
        }
        fn is_pointer(&mut self, bank: u32, offset: u32) -> bool {
            bank == 0 && offset == 0x10
        }
        fn compute(&self) -> ComputeSizes {
            ComputeSizes { workgroup: [8, 1, 1], ..ComputeSizes::default() }
        }
        fn mesh(&self) -> [u32; 3] {
            [0; 3]
        }
        fn is_in_pixels(&mut self) -> bool {
            self.in_pixels
        }
    }

    fn validate_spirv(name: &str, spirv: &[u32]) {
        let mut child = match Command::new("spirv-val")
            .args(["--target-env", "vulkan1.2", "-"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
        {
            Ok(child) => child,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return,
            Err(err) => panic!("failed to spawn spirv-val: {err}"),
        };
        let bytes: Vec<u8> = spirv.iter().flat_map(|w| w.to_le_bytes()).collect();
        child.stdin.as_mut().unwrap().write_all(&bytes).unwrap();
        let output = child.wait_with_output().unwrap();
        assert!(
            output.status.success(),
            "spirv-val failed for {name}:\n{}",
            String::from_utf8_lossy(&output.stderr)
        );
    }

    let host = HostProfile {
        bindless_bda: true,
        bindless_first_row: 3,
        formatless_reads: true,
        nonuniform_indexing: true,
        rescaling: Some(crate::Rescaling {
            up_scale: 2,
            down_shift: 0,
            first_texture: 0,
            first_image: 0,
        }),
        ..HostProfile::default()
    };

    // 1. Compute shader: out-of-order CB banks (2 then 0), SSBO read+write, 2D Texture sample,
    //    StorageImage read (SULD), StorageImage write (SUST), StorageImage atomic (SUATOM), and BAR.SYNC.
    let compute_asm = "
        LDC.B32 R10, RZ, c[0x2][0x0]
        ULDC.B64 UR4, c[0x0][0x10]
        MOV R2, RZ, lanes=0xf
        MOV R3, RZ, lanes=0xf
        TEX.2D.LZ R4, RZ, PT, R2, RZ, c[0x0][0x20], mask=0x1
        MOV R8, c[0x0][0x24], lanes=0xf
        SULD.P.2D.STRONG_SYS.LU R12, PT, R2, R8, mask=0x1
        SUST.P.2D.STRONG_SYS.LU R2, R12, R8, mask=0x1
        MOV R9, c[0x0][0x2c], lanes=0xf
        SUATOM.2D.U32.STRONG_SYS.LU.ADD R16, PT, R2, R10, R9
        BAR.SYNC
        IADD3 R0, PT, PT, R4, R12, R16, !PT, !PT
        STG.UR64.B32 RZ, UR4, 0x0, R0
        EXIT PT
    ";
    let mut world = BindlessWorld::new(compute_asm, false);
    let tr = translate(Stage::Compute, 0, &mut world, &host).expect("compute bindless_bda");
    assert_eq!(tr.first_row, Some(3));
    validate_spirv("compute_bindless_bda", &tr.spirv);

    // 2. Vertex shader combining CB, Texture (TLD -> rescaling), AND RenderArea (is_in_pixels) in ONE push constant block.
    let vertex_asm = "
        LDC.B32 R2, RZ, c[0x0][0x0]
        MOV R3, RZ, lanes=0xf
        TLD.2D.LZ R4, RZ, PT, R2, RZ, c[0x0][0x20], mask=0x1
        AST RZ, 0x70, RZ, R4, more=0x0
        AST RZ, 0x74, RZ, R4, more=0x0
        AST RZ, 0x78, RZ, R4, more=0x0
        AST RZ, 0x7c, RZ, R4, more=0x0
        EXIT PT
    ";
    let mut vworld = BindlessWorld::new(vertex_asm, true);
    let vtr = translate(Stage::Vertex, 0, &mut vworld, &host).expect("vertex bindless_bda");
    assert!(vtr.reads_rescaling);
    assert!(vtr.reads_render_area);
    validate_spirv("vertex_bindless_bda", &vtr.spirv);

    // 3. Fragment shader with depth texture + color 2D array texture + rescaling + non-zero first_row.
    let frag_asm = "
        MOV R2, RZ, lanes=0xf
        MOV R3, RZ, lanes=0xf
        MOV R4, RZ, lanes=0xf
        TEX.2D.DC.LZ R8, RZ, PT, R2, R4, c[0x0][0x20], mask=0x1
        TEX.ARRAY_2D.LZ R12, RZ, PT, R2, R4, c[0x0][0x28], mask=0x1
        FADD R0, R8, R12
        EXIT PT
    ";
    let mut fworld = BindlessWorld::new(frag_asm, false);
    let ftr = translate(Stage::Fragment, 0, &mut fworld, &host).expect("fragment bindless_bda");
    validate_spirv("fragment_bindless_bda", &ftr.spirv);
}
