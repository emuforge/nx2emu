//! Maxwell swizzled texel fetch translator (`TLDS`).
//!
//! Ported 1:1 from the upstream reference `frontend/maxwell/translate/impl/texture_load_swizzled.cpp`.

use crate::environment::Environment;
use crate::exception::{throw_logic_error, throw_not_implemented};
use crate::frontend::ir::{F32, Reg, TextureInstInfo, U32, Value};
use crate::frontend::maxwell::translate::{TranslatorVisitor, bit, bits};
use crate::shader_info::TextureType;

const PRECISION_F16: bool = false;
const PRECISION_F32: bool = true;

const R: u32 = 1;
const G: u32 = 2;
const B: u32 = 4;
const A: u32 = 8;

const RG_LUT: [u32; 8] = [R, G, B, A, R | G, R | A, G | A, B | A];

const RGBA_LUT: [u32; 5] = [R | G | B, R | G | A, R | B | A, G | B | A, R | G | B | A];

struct Encoding {
    precision: bool,
    dest_reg_b: Reg,
    dest_reg_a: Reg,
    src_reg_a: Reg,
    src_reg_b: Reg,
    cbuf_offset: u64,
    swizzle: u64,
    encoding: u64,
}

impl Encoding {
    fn decode(insn: u64) -> Self {
        Self {
            precision: bit(insn, 59),
            dest_reg_b: Reg::from_u32(bits(insn, 28, 8) as u32),
            dest_reg_a: Reg::from_u32(bits(insn, 0, 8) as u32),
            src_reg_a: Reg::from_u32(bits(insn, 8, 8) as u32),
            src_reg_b: Reg::from_u32(bits(insn, 20, 8) as u32),
            cbuf_offset: bits(insn, 36, 13),
            swizzle: bits(insn, 50, 3),
            encoding: bits(insn, 53, 4),
        }
    }
}

fn check_alignment(reg: Reg, alignment: usize) {
    if !reg.is_aligned(alignment) {
        throw_not_implemented(format!("Unaligned source register {reg}"));
    }
}

fn make_offset<E: Environment + ?Sized>(v: &mut TranslatorVisitor<'_, '_, E>, reg: Reg) -> Value {
    let value = v.x(reg);
    let off0 = v.ir.imm32(0);
    let off4 = v.ir.imm32(4);
    let four = v.ir.imm32(4);
    let x = v.ir.bit_field_extract(value, off0, four, true);
    let y = v.ir.bit_field_extract(value, off4, four, true);
    v.ir.composite_construct_2(x, y)
}

fn sample<E: Environment + ?Sized>(v: &mut TranslatorVisitor<'_, '_, E>, insn: u64) -> Value {
    let tlds = Encoding::decode(insn);
    let handle = v.ir.imm32((tlds.cbuf_offset as u32) * 4);
    let reg_a = tlds.src_reg_a;
    let reg_b = tlds.src_reg_b;
    let mut lod = v.ir.imm32(0);
    let mut offsets = Value::Void;
    let mut multisample = Value::Void;

    let (texture_type, coords) = match tlds.encoding {
        0 => (TextureType::Color1D, v.x(reg_a)),
        1 => {
            let coords = v.x(reg_a);
            lod = v.x(reg_b);
            (TextureType::Color1D, coords)
        }
        2 => {
            let x = v.x(reg_a);
            let y = v.x(reg_b);
            (TextureType::Color2D, v.ir.composite_construct_2(x, y))
        }
        4 => {
            check_alignment(reg_a, 2);
            let x = v.x(reg_a);
            let y = v.x(reg_a.offset(1));
            let coords = v.ir.composite_construct_2(x, y);
            offsets = make_offset(v, reg_b);
            (TextureType::Color2D, coords)
        }
        5 => {
            check_alignment(reg_a, 2);
            let x = v.x(reg_a);
            let y = v.x(reg_a.offset(1));
            let coords = v.ir.composite_construct_2(x, y);
            lod = v.x(reg_b);
            (TextureType::Color2D, coords)
        }
        6 => {
            check_alignment(reg_a, 2);
            let x = v.x(reg_a);
            let y = v.x(reg_a.offset(1));
            let coords = v.ir.composite_construct_2(x, y);
            multisample = v.x(reg_b);
            (TextureType::Color2D, coords)
        }
        7 => {
            check_alignment(reg_a, 2);
            let x = v.x(reg_a);
            let y = v.x(reg_a.offset(1));
            let z = v.x(reg_b);
            (TextureType::Color3D, v.ir.composite_construct_3(x, y, z))
        }
        8 => {
            check_alignment(reg_b, 2);
            let raw_a = v.x(reg_a);
            let off = v.ir.imm32(0);
            let cnt = v.ir.imm32(16);
            let array = v.ir.bit_field_extract(raw_a, off, cnt, false);
            let x = v.x(reg_b);
            let y = v.x(reg_b.offset(1));
            (TextureType::ColorArray2D, v.ir.composite_construct_3(x, y, array))
        }
        12 => {
            check_alignment(reg_a, 2);
            check_alignment(reg_b, 2);
            let x = v.x(reg_a);
            let y = v.x(reg_a.offset(1));
            let coords = v.ir.composite_construct_2(x, y);
            lod = v.x(reg_b);
            offsets = make_offset(v, reg_b.offset(1));
            (TextureType::Color2D, coords)
        }
        other => throw_not_implemented(format!("Illegal encoding {other}")),
    };

    let mut info = TextureInstInfo::default();
    if tlds.precision == PRECISION_F16 {
        info.set_relaxed_precision(true);
    }
    info.set_ty(texture_type);
    v.ir.image_fetch(handle, coords, offsets, lod, multisample, info)
}

fn swizzle(insn: u64) -> u32 {
    let tlds = Encoding::decode(insn);
    let encoding = tlds.swizzle as usize;
    if tlds.dest_reg_b == Reg::RZ {
        if encoding >= RG_LUT.len() {
            throw_not_implemented(format!("Illegal RG encoding {encoding}"));
        }
        RG_LUT[encoding]
    } else {
        if encoding >= RGBA_LUT.len() {
            throw_not_implemented(format!("Illegal RGBA encoding {encoding}"));
        }
        RGBA_LUT[encoding]
    }
}

fn extract<E: Environment + ?Sized>(
    v: &mut TranslatorVisitor<'_, '_, E>,
    sample: Value,
    component: usize,
) -> F32 {
    v.ir.composite_extract(sample, component)
}

fn reg_store_component_32(insn: u64, index: usize) -> Reg {
    let tlds = Encoding::decode(insn);
    match index {
        0 => tlds.dest_reg_a,
        1 => {
            check_alignment(tlds.dest_reg_a, 2);
            tlds.dest_reg_a.offset(1)
        }
        2 => tlds.dest_reg_b,
        3 => {
            check_alignment(tlds.dest_reg_b, 2);
            tlds.dest_reg_b.offset(1)
        }
        _ => throw_logic_error(format!("Invalid store index {index}")),
    }
}

fn store_32<E: Environment + ?Sized>(
    v: &mut TranslatorVisitor<'_, '_, E>,
    insn: u64,
    sample: Value,
) {
    let mask = swizzle(insn);
    let mut store_index = 0usize;
    for component in 0..4usize {
        if ((mask >> component) & 1) == 0 {
            continue;
        }
        let dest = reg_store_component_32(insn, store_index);
        let val = extract(v, sample, component);
        v.set_f(dest, val);
        store_index += 1;
    }
}

fn pack<E: Environment + ?Sized>(v: &mut TranslatorVisitor<'_, '_, E>, lhs: F32, rhs: F32) -> U32 {
    let vec = v.ir.composite_construct_2(lhs, rhs);
    v.ir.pack_half_2x16(vec)
}

fn store_16<E: Environment + ?Sized>(
    v: &mut TranslatorVisitor<'_, '_, E>,
    insn: u64,
    sample: Value,
) {
    let mask = swizzle(insn);
    let mut store_index = 0usize;
    let mut swizzled = [Value::Void; 4];
    for component in 0..4usize {
        if ((mask >> component) & 1) == 0 {
            continue;
        }
        swizzled[store_index] = extract(v, sample, component);
        store_index += 1;
    }
    let zero = v.ir.imm32_f32(0.0);
    let tlds = Encoding::decode(insn);
    match store_index {
        1 => {
            let packed = pack(v, swizzled[0], zero);
            v.set_x(tlds.dest_reg_a, packed);
        }
        2..=4 => {
            let packed_a = pack(v, swizzled[0], swizzled[1]);
            v.set_x(tlds.dest_reg_a, packed_a);
            match store_index {
                2 => {}
                3 => {
                    let packed_b = pack(v, swizzled[2], zero);
                    v.set_x(tlds.dest_reg_b, packed_b);
                }
                4 => {
                    let packed_b = pack(v, swizzled[2], swizzled[3]);
                    v.set_x(tlds.dest_reg_b, packed_b);
                }
                _ => {}
            }
        }
        _ => {}
    }
}

#[allow(non_snake_case)]
impl<'a, 'b, E: Environment + ?Sized> TranslatorVisitor<'a, 'b, E> {
    pub fn TLDS(&mut self, insn: u64) {
        let sampled = sample(self, insn);
        if Encoding::decode(insn).precision == PRECISION_F32 {
            store_32(self, insn, sampled);
        } else {
            store_16(self, insn, sampled);
        }
    }
}
