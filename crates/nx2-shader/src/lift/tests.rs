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

    // A select between two valid storage buffer pointers now routes dynamically between both.
    let two = "ULDC.B64 UR4, c[0x0][0x10]\nULDC.B64 UR6, c[0x0][0x18]\nISETP.U32.AND.EQ P0, PT, R0, c[0x0][0x20], PT, PT
        MOV R2, UR4, lanes=0xf\nMOV R3, UR5, lanes=0xf\n@P0 MOV R2, UR6, lanes=0xf\n@P0 MOV R3, UR7, lanes=0xf
        STG.A64.UR64.B32 R2, URZ, 0x0, R0\nEXIT PT";
    let routed = translated(two).unwrap();
    assert!(routed.resources.contains(&Resource::StorageBuffer {
        bank: 0,
        offset: 0x10,
        written: true,
    }));
    assert!(routed.resources.contains(&Resource::StorageBuffer {
        bank: 0,
        offset: 0x18,
        written: true,
    }));
    validate_spirv("multi_pointer_ssbo", &routed.spirv);

    // An address with zero pointers is still refused.
    let zero = "MOV R2, 0x100, lanes=0xf\nMOV R3, RZ, lanes=0xf\nSTG.A64.UR64.B32 R2, URZ, 0x0, R0\nEXIT PT";
    let error = translated(zero).unwrap_err().to_string();
    assert!(error.contains("0 pointers"), "{error}");
}

#[test]
fn what_is_not_translated_is_named() {
    let refused = |text: &str| lift(Stage::Compute, &mut World::new(text), true).unwrap_err();
    for text in ["FMUL.RM.D2 R0, R0, R0", "S2R R0, 0x50", "BRX R2, 0x0, PT", "DADD R0, R0, R0"] {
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

fn validate_spirv(name: &str, spirv: &[u32]) {
    use std::io::Write;
    use std::process::{Command, Stdio};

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

#[test]
fn bindless_bda_spirv_validates_for_buffers_textures_images_and_push_constants() {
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

#[test]
fn priority_1a_and_1b_parity_fixes_validate() {
    struct RichWorld {
        code: Vec<u128>,
        header: [u32; 32],
        mesh_regs: [u32; 3],
        in_pixels: bool,
        converts_depth: bool,
        quantize_d24: bool,
        consts: BTreeMap<(u32, u32), u32>,
        textures: BTreeMap<u32, (TextureKind, TexelKind)>,
        memory: BTreeMap<u64, u32>,
    }
    impl RichWorld {
        fn new(text: &str) -> Self {
            let code = text
                .lines()
                .map(str::trim)
                .filter(|line| !line.is_empty())
                .map(|line| assemble(line).unwrap_or_else(|e| panic!("{line}: {e}")).bits())
                .collect();
            let mut consts = BTreeMap::new();
            consts.insert((0, 0x10), 0x0);
            consts.insert((0, 0x14), 0x1);
            consts.insert((0, 0x18), 0x1000);
            consts.insert((0, 0x1c), 0x1);
            consts.insert((0, 0x20), 0x100);
            consts.insert((0, 0x24), 0x200);
            consts.insert((0, 0x28), 0x300);
            consts.insert((0, 0x2c), 0x400);
            consts.insert((0, 0x40), 0x1111_2222);
            consts.insert((0, 0x44), 0x3333_4444);
            consts.insert((0, 0x48), 0x5555_6666);
            consts.insert((0, 0x4c), 0x7777_8888);
            let mut textures = BTreeMap::new();
            textures.insert(0x100, (TextureKind::D2, TexelKind::Float));
            textures.insert(0x200, (TextureKind::D2Rect, TexelKind::Float));
            textures.insert(0x300, (TextureKind::Buffer, TexelKind::Uint));
            textures.insert(0x400, (TextureKind::D2, TexelKind::Uint));
            Self {
                code,
                header: [0; 32],
                mesh_regs: [0; 3],
                in_pixels: false,
                converts_depth: false,
                quantize_d24: false,
                consts,
                textures,
                memory: BTreeMap::new(),
            }
        }
    }
    impl Environment for RichWorld {
        fn header(&self) -> &[u32; 32] {
            &self.header
        }
        fn instruction(&mut self, offset: u32) -> Option<u128> {
            self.code.get(offset as usize / 16).copied()
        }
        fn constant(&mut self, bank: u32, offset: u32) -> Option<u32> {
            Some(self.consts.get(&(bank, offset)).copied().unwrap_or(0))
        }
        fn texture(&mut self, handle: u32) -> Option<(TextureKind, TexelKind)> {
            self.textures.get(&handle).copied()
        }
        fn is_pointer(&mut self, bank: u32, offset: u32) -> bool {
            bank == 0 && matches!(offset, 0x10 | 0x18)
        }
        fn compute(&self) -> ComputeSizes {
            ComputeSizes { workgroup: [32, 1, 1], shared: 4096, local: 256 }
        }
        fn mesh(&self) -> [u32; 3] {
            self.mesh_regs
        }
        fn is_in_pixels(&mut self) -> bool {
            self.in_pixels
        }
        fn converts_depth(&self) -> bool {
            self.converts_depth
        }
        fn quantizes_frag_depth_d24(&self) -> bool {
            self.quantize_d24
        }
    }
    impl Memory for RichWorld {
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

    // 1. LDC.B128 and negative indexed LDC displacement CPU eval.
    let mut w128 = RichWorld::new(
        "ULDC.B64 UR4, c[0x0][0x10]
         LDC.B128 R4, RZ, c[0x0][0x40]
         MOV R8, 0x4c, lanes=0xf
         LDC.B32 R9, R8, c[0x0][0xfffc]
         IADD3 R0, PT, PT, R4, R5, R6, !PT, !PT
         IADD3 R0, PT, PT, R0, R7, R9, !PT, !PT
         STG.UR64.B32 RZ, UR4, 0x0, R0
         EXIT PT",
    );
    let prog = lift(Stage::Compute, &mut w128, true).unwrap();
    run(&prog, &[Place::default()], &mut w128, &mut Words::new(), 1000).unwrap();
    let expected = 0x1111_2222_u32
        .wrapping_add(0x3333_4444)
        .wrapping_add(0x5555_6666)
        .wrapping_add(0x7777_8888)
        .wrapping_add(0x5555_6666);
    assert_eq!(w128.memory[&0x1_0000_0000], expected);

    // 2. Compute: SUATOM.CAS, loop-invariant bindless texture handle (Op::Phi), sub-word STG.B8/B16,
    //    R2UR broadcast, TXD.2D, TLD.MS, TLD4.PTP, non-fragment implicit-LOD TEX, TextureKind::Buffer,
    //    BRA.DIV/BRA.CONV/BMOV, Wave64 partitioning.
    let compute_rich = "
        ULDC.B64 UR4, c[0x0][0x10]
        S2R R0, 0x0
        R2UR UR6, PT, R0
        MOV R2, RZ, lanes=0xf
        MOV R3, RZ, lanes=0xf
        MOV R4, RZ, lanes=0xf
        MOV R5, RZ, lanes=0xf
        MOV R6, RZ, lanes=0xf
        MOV R7, RZ, lanes=0xf
        MOV R10, c[0x0][0x20], lanes=0xf
        MOV R11, RZ, lanes=0xf
        MOV R12, RZ, lanes=0xf
        TEX.2D R14, RZ, PT, R2, R10, mask=0x1
        IADD3 R12, PT, PT, R12, R14, RZ, !PT, !PT
        IADD3 R11, PT, PT, R11, 0x1, RZ, !PT, !PT
        ISETP.U32.AND.LT P0, PT, R11, 0x2, PT, PT
        @P0 BRA -0x40, PT
        TEX.2D.NDV.LZ R15, RZ, PT, R2, RZ, c[0x0][0x24], mask=0x1
        TXD.2D R16, RZ, PT, R2, R4, c[0x0][0x20], mask=0x1
        TLD.2D.MS R17, RZ, PT, R2, R4, c[0x0][0x20], mask=0x1
        TLD.1D.LZ R18, RZ, PT, R2, RZ, c[0x0][0x28], mask=0x1
        MOV R19, c[0x0][0x2c], lanes=0xf
        SUATOM.CAS.2D.U32.STRONG_SYS.LU R20, PT, R2, R12, R19
        STG.UR64.U8 RZ, UR4, 0x0, R20
        STG.UR64.U16 RZ, UR4, 0x4, R15
        STS.U8 R2, 0x0, R16
        IADD3 R21, PT, PT, R17, R18, UR6, !PT, !PT
        STG.UR64.B32 RZ, UR4, 0x8, R21
        EXIT PT
    ";
    let wave64_host = HostProfile {
        formatless_reads: true,
        warp_size_potentially_larger_than_guest: true,
        ..HostProfile::default()
    };
    let mut cw = RichWorld::new(compute_rich);
    let prepared = crate::prepare(Stage::Compute, &mut cw, &wave64_host).unwrap();
    let summary = prepared.summary(&mut cw, &wave64_host).unwrap();
    let emitted = prepared.emit(0, &mut cw, &wave64_host).unwrap();
    assert_eq!(summary.resources.len(), emitted.resources.len());
    assert!(emitted.spirv.len() > 20);
    validate_spirv("compute_priority_1a_1b_wave64", &emitted.spirv);

    // 3. Vertex: non-BDA merged Rescaling + RenderArea PushConstant, ClipDistance, Layer,
    //    ViewportIndex, BaseInstance (vertex_instance_id=false), convert_depth_mode.
    let vertex_rich = "
        ALD R2, RZ, 0x2fc, RZ, more=0x0
        LDC.B32 R3, RZ, c[0x0][0x0]
        TLD.2D.LZ R4, RZ, PT, R2, RZ, c[0x0][0x20], mask=0x1
        AST RZ, 0x64, RZ, R2, more=0x0
        AST RZ, 0x68, RZ, R2, more=0x0
        AST RZ, 0x70, RZ, R4, more=0x0
        AST RZ, 0x74, RZ, R4, more=0x0
        AST RZ, 0x78, RZ, R4, more=0x0
        AST RZ, 0x7c, RZ, R4, more=0x0
        AST RZ, 0x2c0, RZ, R4, more=0x0
        EXIT PT
    ";
    let mut vw = RichWorld::new(vertex_rich);
    vw.in_pixels = true;
    vw.converts_depth = true;
    let non_bda_rescaling = HostProfile {
        vertex_instance_id: false,
        native_ndc: false,
        rescaling: Some(crate::Rescaling {
            up_scale: 2,
            down_shift: 0,
            first_texture: 0,
            first_image: 0,
        }),
        ..HostProfile::default()
    };
    let vtr = translate(Stage::Vertex, 0, &mut vw, &non_bda_rescaling).unwrap();
    assert!(vtr.reads_rescaling && vtr.reads_render_area);
    validate_spirv("vertex_merged_push_and_outputs", &vtr.spirv);

    // 4. Fragment: Flat SubgroupLocalInvocationId, SampleId, HelperInvocation, PrimitiveId,
    //    Layer, ViewportIndex, quantize_frag_depth_d24, OpKill fallback (demote_to_helper=false).
    let frag_rich = "
        S2R R2, 0x0
        S2R R3, 0x13
        PIXLD.MY_INDEX R4, PT
        IPA.PASS R5, PT, 0x18, RZ
        IPA.PASS R6, PT, 0x19, RZ
        IPA.PASS R7, PT, 0x1a, RZ
        IADD3 R0, PT, PT, R2, R3, R4, !PT, !PT
        IADD3 R0, PT, PT, R0, R5, R6, !PT, !PT
        IADD3 R0, PT, PT, R0, R7, RZ, !PT, !PT
        ISETP.U32.AND.EQ P0, PT, R0, RZ, PT, PT
        @P0 KILL PT
        MOV R5, 0x3f000000, lanes=0xf
        EXIT PT
    ";
    let mut fw = RichWorld::new(frag_rich);
    fw.header[18] = 0xf; // RT0 RGBA
    fw.header[19] = 2; // omap_depth (R5)
    fw.quantize_d24 = true;
    let frag_host = HostProfile { demote_to_helper: false, ..HostProfile::default() };
    let ftr = translate(Stage::Fragment, 0, &mut fw, &frag_host).unwrap();
    validate_spirv("fragment_builtins_d24_opkill", &ftr.spirv);

    // 5. Task & Mesh prologue (`EmitMeshPrologue`) validation.
    let task_asm = "
        MOV R2, 0x1, lanes=0xf
        STS.B32 R2, 0x0, R2
        BAR.SYNC
        EXIT PT
    ";
    let mut tw = RichWorld::new(task_asm);
    tw.mesh_regs = [0, 0, 32 | (1 << 12) | (1 << 22)];
    let ttr = translate(Stage::Task, 0, &mut tw, &HostProfile::default()).unwrap();
    validate_spirv("task_prologue", &ttr.spirv);

    let mesh_asm = "
        BAR.SYNC
        EXIT PT
    ";
    let mut mw = RichWorld::new(mesh_asm);
    mw.mesh_regs = [4 | (3 << 4) | (1 << 13), 32 << 20, 32 | (1 << 12) | (1 << 22)];
    mw.header[13] = 0xf0 << 8; // bytes[53] = 0xf0 (Position XYZW)
    let mtr = translate(Stage::Mesh, 0, &mut mw, &HostProfile::default()).unwrap();
    validate_spirv("mesh_prologue", &mtr.spirv);
}

#[test]
fn tensor_ldsm_movm_hmma_eval_and_spirv_validate() {
    fn f32_to_f16(x: f32) -> u16 {
        if x == 0.0 {
            return if x.is_sign_negative() { 0x8000 } else { 0 };
        }
        let bits = x.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
        let mant = bits & 0x7f_ffff;
        sign | ((exp as u16) << 10) | ((mant >> 13) as u16)
    }
    fn f16_to_f32(h: u16) -> f32 {
        let sign = u32::from(h & 0x8000) << 16;
        let exp = u32::from((h >> 10) & 0x1f);
        let mant = u32::from(h & 0x3ff);
        if exp == 0 && mant == 0 {
            return f32::from_bits(sign);
        }
        f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
    }

    struct TensorWorld {
        code: Vec<u128>,
        memory: BTreeMap<u64, u32>,
    }
    impl TensorWorld {
        fn new(text: &str) -> Self {
            let code = text
                .lines()
                .map(str::trim)
                .filter(|line| !line.is_empty())
                .map(|line| assemble(line).unwrap_or_else(|e| panic!("{line}: {e}")).bits())
                .collect();
            Self { code, memory: BTreeMap::new() }
        }
    }
    impl Environment for TensorWorld {
        fn header(&self) -> &[u32; 32] {
            &[0; 32]
        }
        fn instruction(&mut self, offset: u32) -> Option<u128> {
            self.code.get(offset as usize / 16).copied()
        }
        fn constant(&mut self, _: u32, offset: u32) -> Option<u32> {
            Some(match offset {
                0x14 => 1,
                _ => 0,
            })
        }
        fn texture(&mut self, _: u32) -> Option<(TextureKind, TexelKind)> {
            None
        }
        fn is_pointer(&mut self, _: u32, offset: u32) -> bool {
            offset == 0x10
        }
        fn compute(&self) -> ComputeSizes {
            ComputeSizes { workgroup: [32, 1, 1], shared: 4096, local: 0 }
        }
        fn mesh(&self) -> [u32; 3] {
            [0; 3]
        }
    }
    impl Memory for TensorWorld {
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

    // Build a 16x16 A matrix (all 1.0 in f16) and a 16x8 B matrix (all 2.0 in f16) in global memory,
    // copy via LDGSTS + DEPBAR to shared memory, load with LDSM.M88.X4 and LDSM.MT88.X2,
    // multiply with HMMA.M16N8K16.TO_F16 (C = 0.5 -> D = 16 * 1.0 * 2.0 + 0.5 = 32.5!),
    // also test MOVM.MT88, and store each lane's D0/D1 to global output.
    let one_pair = u32::from(f32_to_f16(1.0)) | (u32::from(f32_to_f16(1.0)) << 16);
    let two_pair = u32::from(f32_to_f16(2.0)) | (u32::from(f32_to_f16(2.0)) << 16);
    let half_pair = u32::from(f32_to_f16(0.5)) | (u32::from(f32_to_f16(0.5)) << 16);

    let asm = format!(
        "ULDC.B64 UR4, c[0x0][0x10]
         S2R R0, 0x0
         SHF.L.U32 R1, R0, 0x4, RZ
         IADD3 R2, PT, PT, R1, UR4, RZ, !PT, !PT
         MOV R3, UR5, lanes=0xf
         LDGSTS.A64.BYPASS.B128 R2, URZ, 0x0, 0x0, R1, PT
         LDGSTS.A64.BYPASS.B128 R2, URZ, 0x20, 0x200, R1, PT
         DEPBAR.LE 0x0, 0x0, 0x0
         BAR.SYNC
         LDSM.4.M88 R4, R1, 0x0
         LDSM.2.MT88 R8, R1, 0x200
         MOV R10, {half_pair:#x}, lanes=0xf
         MOV R11, {half_pair:#x}, lanes=0xf
         HMMA.M16N8K16.TO_F16.F16 R12, R4, R8, R10
         MOVM.MT88 R14, R12
         SHF.L.U32 R15, R0, 0x3, RZ
         STG.UR64.B32 R15, UR4, 0x400, R12
         STG.UR64.B32 R15, UR4, 0x404, R13
         EXIT PT"
    );
    let mut world = TensorWorld::new(&asm);
    // Global 0x000..0x200 (512 bytes = 128 u32 words): A = 1.0
    for w in 0..128_u64 {
        world.memory.insert(0x1_0000_0000 + w * 4, one_pair);
    }
    // Global 0x200..0x400 (512 bytes = 128 u32 words): B = 2.0 (32 lanes * 16 bytes)
    for w in 0..128_u64 {
        world.memory.insert(0x1_0000_0200 + w * 4, two_pair);
    }

    let program = lift(Stage::Compute, &mut world, true).unwrap();
    let places: Vec<Place> = (0..32).map(|x| Place { local: [x, 0, 0], group: [0; 3] }).collect();
    run(&program, &places, &mut world, &mut Words::new(), 1000).unwrap();
    for lane in 0..32_u64 {
        let d0 = world.memory[&(0x1_0000_0400 + lane * 8)];
        let d1 = world.memory[&(0x1_0000_0404 + lane * 8)];
        for word in [d0, d1] {
            let lo = f16_to_f32((word & 0xffff) as u16);
            let hi = f16_to_f32((word >> 16) as u16);
            assert_eq!((lo, hi), (32.5, 32.5), "lane {lane}: {word:#010x}");
        }
    }

    // Validate software HMMA SPIR-V (used on all Vulkan devices without coop matrix).
    let sw_tr = translate(Stage::Compute, 0, &mut world, &HostProfile::default()).unwrap();
    assert!(!sw_tr.uses_cooperative_matrix);
    validate_spirv("hmma_software_compute", &sw_tr.spirv);

    // Validate native SPV_KHR_cooperative_matrix SPIR-V on the FULL DLSS pattern
    // (LDGSTS + DEPBAR + BAR.SYNC + LDSM + HMMA + MOVM + STG) under both SSBO and bindless_bda!
    let coop_host = HostProfile { cooperative_matrix: Some([16, 8, 16]), ..HostProfile::default() };
    let coop_tr = translate(Stage::Compute, 0, &mut world, &coop_host).unwrap();
    assert!(coop_tr.uses_cooperative_matrix);
    validate_spirv("hmma_cooperative_matrix_dlss_ssbo", &coop_tr.spirv);

    let coop_bda_host = HostProfile {
        bindless_bda: true,
        cooperative_matrix: Some([16, 8, 16]),
        ..HostProfile::default()
    };
    let coop_bda_tr = translate(Stage::Compute, 0, &mut world, &coop_bda_host).unwrap();
    assert!(coop_bda_tr.uses_cooperative_matrix);
    validate_spirv("hmma_cooperative_matrix_dlss_bda", &coop_bda_tr.spirv);
}

#[test]
fn bindless_bda_sorts_out_of_order_ssbos_to_match_summary() {
    // Access SSBO at c[0][0x18] BEFORE SSBO at c[0][0x10]. Both summary() and bindless_bda
    // patch_bindless_rows() must assign canonical sorted rows: CB(0)=row 0, SSBO(0,0x10)=row 1,
    // SSBO(0,0x18)=row 2.
    let asm = "
        ULDC.B64 UR4, c[0x0][0x18]
        ULDC.B64 UR6, c[0x0][0x10]
        LDG.UR64.B32 R2, PT, RZ, UR4, 0x0, PT
        STG.UR64.B32 RZ, UR6, 0x0, R2
        EXIT PT
    ";
    let mut world = World::new(asm);
    let host = HostProfile { bindless_bda: true, bindless_first_row: 10, ..HostProfile::default() };
    let prep = crate::prepare(Stage::Compute, &mut world, &host).unwrap();
    let sum = prep.summary(&mut world, &host).unwrap();
    let em = prep.emit(0, &mut world, &host).unwrap();
    validate_spirv("out_of_order_ssbos_bda", &em.spirv);

    // summary() lists SSBOs in canonical (bank, offset) order: 0x10 before 0x18.
    let sum_ssbos: Vec<_> = sum
        .resources
        .iter()
        .filter_map(|r| match *r {
            Resource::StorageBuffer { bank, offset, .. } => Some((bank, offset)),
            _ => None,
        })
        .collect();
    assert_eq!(sum_ssbos, vec![(0, 0x10), (0, 0x18)]);

    // In emitted SPIR-V, the first OpConstant row placeholder after CB(0) (which is for SSBO 0x18,
    // encountered first) must be patched to row 12 (10 + 2), and SSBO 0x10 to row 11 (10 + 1).
    let mut row_consts = Vec::new();
    let mut at = 5;
    while at < em.spirv.len() {
        let code = em.spirv[at] & 0xffff;
        let len = (em.spirv[at] >> 16) as usize;
        if code == 54 || len == 0 {
            break;
        }
        if code == 43 && len == 4 && (10..=12).contains(&em.spirv[at + 3]) {
            row_consts.push(em.spirv[at + 3]);
        }
        at += len;
    }
    assert_eq!(row_consts, vec![10, 12, 11]);
}

#[test]
fn predicated_tld4_ptp_indexed_ipa_and_indirect_ssbo_validate() {
    struct Env {
        header: [u32; 32],
        code: Vec<u128>,
    }
    impl Env {
        fn new(asm: &str, header6: u32) -> Self {
            let mut header = [0; 32];
            header[6] = header6;
            let code = asm
                .lines()
                .map(str::trim)
                .filter(|line| !line.is_empty())
                .map(|line| assemble(line).unwrap_or_else(|e| panic!("{e}")).bits())
                .collect();
            Self { header, code }
        }
    }
    impl Environment for Env {
        fn header(&self) -> &[u32; 32] {
            &self.header
        }
        fn instruction(&mut self, offset: u32) -> Option<u128> {
            self.code.get(offset as usize / 16).copied()
        }
        fn constant(&mut self, _: u32, _: u32) -> Option<u32> {
            Some(0)
        }
        fn texture(&mut self, _: u32) -> Option<(TextureKind, TexelKind)> {
            Some((TextureKind::D2, TexelKind::Float))
        }
        fn is_pointer(&mut self, _: u32, offset: u32) -> bool {
            matches!(offset, 0x10 | 0x60)
        }
        fn compute(&self) -> ComputeSizes {
            ComputeSizes { workgroup: [1; 3], ..ComputeSizes::default() }
        }
        fn mesh(&self) -> [u32; 3] {
            [0; 3]
        }
    }

    // 1. Predicated TLD4.SCR.2D.PTP.R with ConstOffsets (0x20) + predicated offset loads.
    let ptp_asm = "
        ISETP.U32.AND.NE P1, PT, R0, RZ, PT, PT
        @!P1 IMAD.U32 R16, PT, RZ, RZ, 0xfffeffff, !PT
        @!P1 IMAD.U32 R17, PT, RZ, RZ, 0xfffcfffd, !PT
        @!P1 TLD4.SCR.2D.PTP.R R24, R14, PT, R6, R16, c[0x0][0x1f0], mask=0xf
        ULDC.B64 UR4, c[0x0][0x10]
        STG.UR64.B32 RZ, UR4, 0x0, R24
        EXIT PT
    ";
    let mut env = Env::new(ptp_asm, 0);
    for (name, host) in [
        ("tld4_ptp_ssbo", HostProfile::default()),
        ("tld4_ptp_bda", HostProfile { bindless_bda: true, ..HostProfile::default() }),
    ] {
        let tr = translate(Stage::Compute, 0, &mut env, &host).unwrap();
        validate_spirv(name, &tr.spirv);
    }

    // 2. Indexed fragment IPA with uniform byte offset register (UR4 = UR5 << 4).
    let ipa_asm = "
        ULDC.B32 UR5, c[0x0][0x20]
        USHF.L.U32 UR4, UR5, 0x4, URZ
        IPA.PASS R0, PT, UR4, 0x20, RZ
        IPA.PASS R1, PT, UR4, 0x21, RZ
        EXIT PT
    ";
    let mut env = Env::new(ipa_asm, 0xaaaa_aaaa);
    let tr = translate(Stage::Fragment, 0, &mut env, &HostProfile::default()).unwrap();
    validate_spirv("indexed_ipa_fragment", &tr.spirv);

    // 3. Indirect 64-bit storage pointer loaded from a holder SSBO at byte offset 0x8.
    let ind_asm = "
        ULDC.B64 UR8, c[0x0][0x60]
        LDG.A64.UR64.B64.CONSTANT R12, PT, RZ, UR8, 0x8, PT
        LDG.E.B32 R4, PT, R12, 0x10, PT
        STG.E.B32 R12, 0x14, R4
        EXIT PT
    ";
    let mut env = Env::new(ind_asm, 0);
    for (name, host) in [
        ("indirect_ssbo_std", HostProfile { storage_alignment: 16, ..HostProfile::default() }),
        (
            "indirect_ssbo_bda",
            HostProfile { bindless_bda: true, storage_alignment: 16, ..HostProfile::default() },
        ),
    ] {
        let prep = crate::prepare(Stage::Compute, &mut env, &host).unwrap();
        let sum = prep.summary_detailed(&mut env, &host).unwrap();
        let em = prep.emit_detailed(0, &mut env, &host).unwrap();
        validate_spirv(name, &em.translation.spirv);
        let sum_ssbos: Vec<_> = sum
            .translation
            .resources
            .iter()
            .zip(&sum.resource_indirect_offsets)
            .filter_map(|(r, &ind)| match *r {
                Resource::StorageBuffer { bank, offset, written } => {
                    Some((bank, offset, ind, written))
                }
                _ => None,
            })
            .collect();
        // Holder (u32::MAX, read-only) sorted before indirect (0x8, written).
        assert_eq!(sum_ssbos, vec![(0, 0x60, u32::MAX, false), (0, 0x60, 0x8, true)]);
    }
}

#[test]
fn handle_programs_and_dynamic_pointer_tables() {
    struct Env {
        header: [u32; 32],
        code: Vec<u128>,
    }
    impl Env {
        fn new(asm: &str, header18: u32) -> Self {
            let mut header = [0; 32];
            header[18] = header18;
            let code = asm
                .lines()
                .map(str::trim)
                .filter(|line| !line.is_empty())
                .map(|line| assemble(line).unwrap_or_else(|e| panic!("{line}: {e}")).bits())
                .collect();
            Self { header, code }
        }
    }
    impl Environment for Env {
        fn header(&self) -> &[u32; 32] {
            &self.header
        }
        fn instruction(&mut self, offset: u32) -> Option<u128> {
            self.code.get(offset as usize / 16).copied()
        }
        fn constant(&mut self, _: u32, _: u32) -> Option<u32> {
            Some(0)
        }
        fn texture(&mut self, _: u32) -> Option<(TextureKind, TexelKind)> {
            Some((TextureKind::D2, TexelKind::Float))
        }
        fn is_pointer(&mut self, bank: u32, offset: u32) -> bool {
            (bank == 2 && offset == 0x10)
                || (bank == 4 && matches!(offset, 0xe0 | 0xf0 | 0x100))
                || (bank == 0 && offset == 0x10)
        }
        fn compute(&self) -> ComputeSizes {
            ComputeSizes { workgroup: [64, 1, 1], shared: 0, local: 0 }
        }
        fn mesh(&self) -> [u32; 3] {
            [0; 3]
        }
    }

    // 1. Handle program compiled from an SSBO-loaded texture handle (LDG -> R2UR -> TEX.SCR).
    let hp_asm = "
        ULDC.B64 UR8, c[0x2][0x10]
        LDG.A64.UR64.B32 R4, PT, RZ, UR8, 0x20, PT
        R2UR UR4, PT, R4
        MOV R6, 0x3f000000, lanes=0xf
        MOV R7, 0x3f000000, lanes=0xf
        TEX.SCR.2D.LZ R0, R2, PT, R6, RZ, UR4, mask=0xf
        EXIT PT
    ";
    let mut env = Env::new(hp_asm, 0xf);
    for (name, host) in [
        ("hp_ssbo_std", HostProfile { storage_alignment: 16, ..HostProfile::default() }),
        (
            "hp_ssbo_bda",
            HostProfile { bindless_bda: true, storage_alignment: 16, ..HostProfile::default() },
        ),
    ] {
        let prep = crate::prepare(Stage::Fragment, &mut env, &host).unwrap();
        let sum = prep.summary_detailed(&mut env, &host).unwrap();
        let em = prep.emit_detailed(0, &mut env, &host).unwrap();
        assert_eq!(sum.handle_programs.len(), 1);
        assert_eq!(sum.handle_programs, em.handle_programs);
        assert_eq!(sum.translation.resources.len(), em.translation.resources.len());
        assert!(sum.resource_handle_programs.contains(&0));
        validate_spirv(name, &em.translation.spirv);
    }

    // 2. Dynamic c[4][0xe0 + idx * 16] pointer table routed via branchless BDA OpSelect / std if-else.
    let dyn_asm = "
        S2R R0, 0x0
        ULDC.B32 UR5, c[0x0][0x20]
        USHF.L.U32 UR4, UR5, 0x4, URZ
        ULDC.B64 UR6, UR4, c[0x4][0xe0]
        LDG.A64.UR64.B32 R2, PT, RZ, UR6, 0x0, PT
        STG.UR64.B32 RZ, UR6, 0x4, R2
        EXIT PT
    ";
    let mut env = Env::new(dyn_asm, 0);
    for (name, host) in [
        ("dyn_ptr_table_std", HostProfile { storage_alignment: 16, ..HostProfile::default() }),
        (
            "dyn_ptr_table_bda",
            HostProfile { bindless_bda: true, storage_alignment: 16, ..HostProfile::default() },
        ),
    ] {
        let prep = crate::prepare(Stage::Compute, &mut env, &host).unwrap();
        let sum = prep.summary_detailed(&mut env, &host).unwrap();
        let em = prep.emit_detailed(0, &mut env, &host).unwrap();
        let ssbo_offsets: Vec<_> = sum
            .translation
            .resources
            .iter()
            .filter_map(|r| match *r {
                Resource::StorageBuffer { bank: 4, offset, .. } => Some(offset),
                _ => None,
            })
            .collect();
        assert_eq!(ssbo_offsets, vec![0xe0, 0xf0, 0x100]);
        assert_eq!(sum.translation.resources.len(), em.translation.resources.len());
        validate_spirv(name, &em.translation.spirv);
    }

    // 3. Separate @!P1 instructions with non-deduplicated Op::Invert guards on TLD4.SCR.2D.PTP.R.
    let inv_guard_asm = "
        ISETP.U32.AND.NE P1, PT, R0, RZ, PT, PT
        @!P1 IMAD.U32 R16, PT, RZ, RZ, 0xfffeffff, !PT
        MOV R8, 0x1, lanes=0xf
        @!P1 IMAD.U32 R17, PT, RZ, RZ, 0xfffcfffd, !PT
        @!P1 TLD4.SCR.2D.PTP.R R24, R14, PT, R6, R16, c[0x0][0x1f0], mask=0xf
        ULDC.B64 UR4, c[0x0][0x10]
        STG.UR64.B32 RZ, UR4, 0x0, R24
        EXIT PT
    ";
    let mut env = Env::new(inv_guard_asm, 0);
    for (name, host) in [
        ("tld4_ptp_inv_guard_std", HostProfile::default()),
        ("tld4_ptp_inv_guard_bda", HostProfile { bindless_bda: true, ..HostProfile::default() }),
    ] {
        let tr = translate(Stage::Compute, 0, &mut env, &host).unwrap();
        validate_spirv(name, &tr.spirv);
    }

    // 4. F2IP.U8 (packed float-to-u8 with RN and TRUNC rounding, clamping, NaN -> 0, single/pair).
    let f2ip_bits: [u128; 3] = [
        0x000f_c400_0000_04ff_0000_0027_2829_7243,
        0x000f_e400_0000_c4ff_0000_0009_ff09_7243,
        0x000f_e200_0000_c4ff_0000_0016_ffdf_7243,
    ];
    for bits in f2ip_bits {
        let inst = crate::isa::decode(bits).unwrap();
        assert_eq!(inst.op(), crate::isa::Op::F2ip);
    }
    let f2ip_asm = "
        ULDC.B64 UR4, c[0x0][0x10]
        LDG.A64.UR64.B32 R10, PT, RZ, UR4, 0x0, PT
        LDG.A64.UR64.B32 R11, PT, RZ, UR4, 0x4, PT
        F2IP.U8 R12, R10, R11, RZ
        F2IP.U8.RZ R13, RZ, R10, RZ
        STG.UR64.B32 RZ, UR4, 0x8, R12
        STG.UR64.B32 RZ, UR4, 0xc, R13
        EXIT PT
    ";
    let mut env = Env::new(f2ip_asm, 0);
    for (name, host) in [
        ("f2ip_u8_std", HostProfile::default()),
        ("f2ip_u8_bda", HostProfile { bindless_bda: true, ..HostProfile::default() }),
    ] {
        let tr = translate(Stage::Compute, 0, &mut env, &host).unwrap();
        validate_spirv(name, &tr.spirv);
    }

    // Evaluate F2IP.U8 semantics on normal, negative, overflow, and NaN inputs.
    struct F2ipMem {
        code: Vec<u128>,
        words: [u32; 4],
    }
    impl Environment for F2ipMem {
        fn header(&self) -> &[u32; 32] {
            &[0; 32]
        }
        fn instruction(&mut self, offset: u32) -> Option<u128> {
            self.code.get(offset as usize / 16).copied()
        }
        fn constant(&mut self, _: u32, offset: u32) -> Option<u32> {
            Some(if offset == 0x10 { 0x1000 } else { 0 })
        }
        fn texture(&mut self, _: u32) -> Option<(TextureKind, TexelKind)> {
            None
        }
        fn is_pointer(&mut self, _: u32, offset: u32) -> bool {
            offset == 0x10
        }
        fn compute(&self) -> ComputeSizes {
            ComputeSizes { workgroup: [1, 1, 1], shared: 0, local: 0 }
        }
        fn mesh(&self) -> [u32; 3] {
            [0; 3]
        }
    }
    impl Memory for F2ipMem {
        fn constant(&mut self, bank: u8, offset: u32) -> u32 {
            Environment::constant(self, bank.into(), offset).unwrap()
        }
        fn load(&mut self, address: u64, _: u8) -> Option<u32> {
            let idx = ((address - 0x1000) / 4) as usize;
            self.words.get(idx).copied()
        }
        fn store(&mut self, address: u64, _: u8, value: u32) -> bool {
            let idx = ((address - 0x1000) / 4) as usize;
            if let Some(slot) = self.words.get_mut(idx) {
                *slot = value;
                return true;
            }
            false
        }
    }
    let f2ip_code: Vec<u128> = f2ip_asm
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .map(|line| assemble(line).unwrap_or_else(|e| panic!("{line}: {e}")).bits())
        .collect();
    for (a, b, exp_pair, exp_trunc) in [
        (100.6_f32, 200.4_f32, (101 << 8) | 200, 100),
        (-5.0_f32, 300.0_f32, 255, 0),
        (f32::NAN, 12.5_f32, 12, 0),
        (255.9_f32, f32::NAN, 255 << 8, 255),
    ] {
        let mut mem = F2ipMem { code: f2ip_code.clone(), words: [a.to_bits(), b.to_bits(), 0, 0] };
        let program = lift(Stage::Compute, &mut mem, true).unwrap();
        run(&program, &[Place::default()], &mut mem, &mut Words::new(), 1000).unwrap();
        assert_eq!(mem.words[2], exp_pair, "F2IP.U8({a}, {b})");
        assert_eq!(mem.words[3], exp_trunc, "F2IP.U8.RZ({a})");
    }
}
