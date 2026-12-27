//! Maxwell swizzled texture gather translator (`TLD4S`).
//!
//! Ported 1:1 from the upstream reference `frontend/maxwell/translate/impl/texture_gather_swizzled.cpp`.

use crate::environment::Environment;
use crate::exception::{throw_logic_error, throw_not_implemented};
use crate::frontend::ir::{F32, Reg, TextureInstInfo, U32, Value};
use crate::frontend::maxwell::translate::{TranslatorVisitor, bit, bits};
use crate::shader_info::TextureType;

const PRECISION_F32: bool = false;
const PRECISION_F16: bool = true;

struct Encoding {
    precision: bool,
    component_type: u32,
    aoffi: bool,
    dc: bool,
    dest_reg_b: Reg,
    dest_reg_a: Reg,
    src_reg_a: Reg,
    src_reg_b: Reg,
    cbuf_offset: u64,
}

impl Encoding {
    fn decode(insn: u64) -> Self {
        Self {
            precision: bit(insn, 55),
            component_type: bits(insn, 52, 2) as u32,
            aoffi: bit(insn, 51),
            dc: bit(insn, 50),
            dest_reg_b: Reg::from_u32(bits(insn, 28, 8) as u32),
            dest_reg_a: Reg::from_u32(bits(insn, 0, 8) as u32),
            src_reg_a: Reg::from_u32(bits(insn, 8, 8) as u32),
            src_reg_b: Reg::from_u32(bits(insn, 20, 8) as u32),
            cbuf_offset: bits(insn, 36, 13),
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
    let off8 = v.ir.imm32(8);
    let six = v.ir.imm32(6);
    let x = v.ir.bit_field_extract(value, off0, six, true);
    let y = v.ir.bit_field_extract(value, off8, six, true);
    v.ir.composite_construct_2(x, y)
}

fn sample<E: Environment + ?Sized>(v: &mut TranslatorVisitor<'_, '_, E>, insn: u64) -> Value {
    let tld4s = Encoding::decode(insn);
    let handle = v.ir.imm32((tld4s.cbuf_offset as u32) * 4);
    let reg_a = tld4s.src_reg_a;
    let reg_b = tld4s.src_reg_b;
    let mut info = TextureInstInfo::default();
    if tld4s.precision == PRECISION_F16 {
        info.set_relaxed_precision(true);
    }
    info.set_gather_component(tld4s.component_type);
    info.set_ty(TextureType::Color2D);
    info.set_is_depth(tld4s.dc);

    if tld4s.aoffi {
        check_alignment(reg_a, 2);
        let x = v.f(reg_a);
        let y = v.f(reg_a.offset(1));
        let coords = v.ir.composite_construct_2(x, y);
        let offset = make_offset(v, reg_b);
        if tld4s.dc {
            check_alignment(reg_b, 2);
            let dref = v.f(reg_b.offset(1));
            return v.ir.image_gather_dref(handle, coords, offset, Value::Void, dref, info);
        }
        return v.ir.image_gather(handle, coords, offset, Value::Void, info);
    }
    if tld4s.dc {
        check_alignment(reg_a, 2);
        let x = v.f(reg_a);
        let y = v.f(reg_a.offset(1));
        let coords = v.ir.composite_construct_2(x, y);
        let dref = v.f(reg_b);
        return v.ir.image_gather_dref(handle, coords, Value::Void, Value::Void, dref, info);
    }
    let x = v.f(reg_a);
    let y = v.f(reg_b);
    let coords = v.ir.composite_construct_2(x, y);
    v.ir.image_gather(handle, coords, Value::Void, Value::Void, info)
}

fn reg_store_component_32(insn: u64, index: usize) -> Reg {
    let tld4s = Encoding::decode(insn);
    match index {
        0 => tld4s.dest_reg_a,
        1 => {
            check_alignment(tld4s.dest_reg_a, 2);
            tld4s.dest_reg_a.offset(1)
        }
        2 => tld4s.dest_reg_b,
        3 => {
            check_alignment(tld4s.dest_reg_b, 2);
            tld4s.dest_reg_b.offset(1)
        }
        _ => throw_logic_error(format!("Invalid store index {index}")),
    }
}

fn store_32<E: Environment + ?Sized>(
    v: &mut TranslatorVisitor<'_, '_, E>,
    insn: u64,
    sample: Value,
) {
    for component in 0..4usize {
        let dest = reg_store_component_32(insn, component);
        let val = v.ir.composite_extract(sample, component);
        v.set_f(dest, val);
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
    let mut swizzled = [Value::Void; 4];
    for (component, slot) in swizzled.iter_mut().enumerate() {
        *slot = v.ir.composite_extract(sample, component);
    }
    let tld4s = Encoding::decode(insn);
    let packed_a = pack(v, swizzled[0], swizzled[1]);
    let packed_b = pack(v, swizzled[2], swizzled[3]);
    v.set_x(tld4s.dest_reg_a, packed_a);
    v.set_x(tld4s.dest_reg_b, packed_b);
}

#[allow(non_snake_case)]
impl<'a, 'b, E: Environment + ?Sized> TranslatorVisitor<'a, 'b, E> {
    pub fn TLD4S(&mut self, insn: u64) {
        let sampled = sample(self, insn);
        if Encoding::decode(insn).precision == PRECISION_F32 {
            store_32(self, insn, sampled);
        } else {
            store_16(self, insn, sampled);
        }
    }
}
