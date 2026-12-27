//! Maxwell texture gather translators (`TLD4`, `TLD4_b`).
//!
//! Ported 1:1 from the upstream reference `frontend/maxwell/translate/impl/texture_gather.cpp`.

use crate::environment::Environment;
use crate::exception::throw_not_implemented;
use crate::frontend::ir::{F32, FpControl, Pred, Reg, TextureInstInfo, U32, Value};
use crate::frontend::maxwell::translate::tex_surf_ops::post_inc_reg;
use crate::frontend::maxwell::translate::{TranslatorVisitor, bit, bits};
use crate::shader_info::TextureType;

const TEX_1D: u64 = 0;
const TEX_ARRAY_1D: u64 = 1;
const TEX_2D: u64 = 2;
const TEX_ARRAY_2D: u64 = 3;
const TEX_3D: u64 = 4;
const TEX_ARRAY_3D: u64 = 5;
const TEX_CUBE: u64 = 6;
const TEX_ARRAY_CUBE: u64 = 7;

const OFFSET_NONE: u64 = 0;
const OFFSET_AOFFI: u64 = 1;
const OFFSET_PTP: u64 = 2;

fn get_type(ty: u64) -> TextureType {
    match ty {
        TEX_1D => TextureType::Color1D,
        TEX_ARRAY_1D => TextureType::ColorArray1D,
        TEX_2D => TextureType::Color2D,
        TEX_ARRAY_2D => TextureType::ColorArray2D,
        TEX_3D => TextureType::Color3D,
        TEX_ARRAY_3D => throw_not_implemented("3D array texture type"),
        TEX_CUBE => TextureType::ColorCube,
        TEX_ARRAY_CUBE => TextureType::ColorArrayCube,
        _ => throw_not_implemented(format!("Invalid texture type {ty}")),
    }
}

fn make_coords<E: Environment + ?Sized>(
    v: &mut TranslatorVisitor<'_, '_, E>,
    reg: Reg,
    ty: u64,
) -> Value {
    let read_array = |v: &mut TranslatorVisitor<'_, '_, E>| -> F32 {
        let raw = v.x(reg);
        v.ir.convert_u_to_f(32, 16, raw, FpControl::default())
    };
    match ty {
        TEX_1D => v.f(reg),
        TEX_ARRAY_1D => {
            let x = v.f(reg.offset(1));
            let a = read_array(v);
            v.ir.composite_construct_2(x, a)
        }
        TEX_2D => {
            let x = v.f(reg);
            let y = v.f(reg.offset(1));
            v.ir.composite_construct_2(x, y)
        }
        TEX_ARRAY_2D => {
            let x = v.f(reg.offset(1));
            let y = v.f(reg.offset(2));
            let a = read_array(v);
            v.ir.composite_construct_3(x, y, a)
        }
        TEX_3D => {
            let x = v.f(reg);
            let y = v.f(reg.offset(1));
            let z = v.f(reg.offset(2));
            v.ir.composite_construct_3(x, y, z)
        }
        TEX_ARRAY_3D => throw_not_implemented("3D array texture type"),
        TEX_CUBE => {
            let x = v.f(reg);
            let y = v.f(reg.offset(1));
            let z = v.f(reg.offset(2));
            v.ir.composite_construct_3(x, y, z)
        }
        TEX_ARRAY_CUBE => {
            let x = v.f(reg.offset(1));
            let y = v.f(reg.offset(2));
            let z = v.f(reg.offset(3));
            let a = read_array(v);
            v.ir.composite_construct_4(x, y, z, a)
        }
        _ => throw_not_implemented(format!("Invalid texture type {ty}")),
    }
}

fn make_offset<E: Environment + ?Sized>(
    v: &mut TranslatorVisitor<'_, '_, E>,
    reg: &mut Reg,
    ty: u64,
) -> Value {
    let r = post_inc_reg(reg);
    let value = v.x(r);
    let six = v.ir.imm32(6);
    match ty {
        TEX_1D | TEX_ARRAY_1D => {
            let off0 = v.ir.imm32(0);
            v.ir.bit_field_extract(value, off0, six, true)
        }
        TEX_2D | TEX_ARRAY_2D => {
            let off0 = v.ir.imm32(0);
            let off8 = v.ir.imm32(8);
            let x = v.ir.bit_field_extract(value, off0, six, true);
            let y = v.ir.bit_field_extract(value, off8, six, true);
            v.ir.composite_construct_2(x, y)
        }
        TEX_3D | TEX_ARRAY_3D => {
            let off0 = v.ir.imm32(0);
            let off8 = v.ir.imm32(8);
            let off16 = v.ir.imm32(16);
            let x = v.ir.bit_field_extract(value, off0, six, true);
            let y = v.ir.bit_field_extract(value, off8, six, true);
            let z = v.ir.bit_field_extract(value, off16, six, true);
            v.ir.composite_construct_3(x, y, z)
        }
        TEX_CUBE | TEX_ARRAY_CUBE => throw_not_implemented("Illegal offset on CUBE sample"),
        _ => throw_not_implemented(format!("Invalid texture type {ty}")),
    }
}

fn make_offset_ptp<E: Environment + ?Sized>(
    v: &mut TranslatorVisitor<'_, '_, E>,
    reg: &mut Reg,
) -> (Value, Value) {
    let r1 = post_inc_reg(reg);
    let r2 = post_inc_reg(reg);
    let value1 = v.x(r1);
    let value2 = v.x(r2);
    let bitsize = v.ir.imm32(6);
    let make_vector = |v: &mut TranslatorVisitor<'_, '_, E>, value: U32| -> Value {
        let off0 = v.ir.imm32(0);
        let off8 = v.ir.imm32(8);
        let off16 = v.ir.imm32(16);
        let off24 = v.ir.imm32(24);
        let e0 = v.ir.bit_field_extract(value, off0, bitsize, true);
        let e1 = v.ir.bit_field_extract(value, off8, bitsize, true);
        let e2 = v.ir.bit_field_extract(value, off16, bitsize, true);
        let e3 = v.ir.bit_field_extract(value, off24, bitsize, true);
        v.ir.composite_construct_4(e0, e1, e2, e3)
    };
    let v1 = make_vector(v, value1);
    let v2 = make_vector(v, value2);
    (v1, v2)
}

fn translate_tld4<E: Environment + ?Sized>(
    v: &mut TranslatorVisitor<'_, '_, E>,
    insn: u64,
    component_type: u32,
    offset_type: u64,
    is_bindless: bool,
) {
    let _ndv = bit(insn, 35);
    let _nodep = bit(insn, 49);
    let dc = bit(insn, 50);
    let sparse_pred = Pred::from_u32(bits(insn, 51, 3) as u32);
    let mut dest_reg = Reg::from_u32(bits(insn, 0, 8) as u32);
    let coord_reg = Reg::from_u32(bits(insn, 8, 8) as u32);
    let mut meta_reg = Reg::from_u32(bits(insn, 20, 8) as u32);
    let ty = bits(insn, 28, 3);
    let mask = bits(insn, 31, 4);
    let cbuf_offset = bits(insn, 36, 13);

    let coords = make_coords(v, coord_reg, ty);

    let handle = if !is_bindless {
        v.ir.imm32((cbuf_offset as u32) * 4)
    } else {
        let r = post_inc_reg(&mut meta_reg);
        v.x(r)
    };
    let (offset, offset2) = match offset_type {
        OFFSET_NONE => (Value::Void, Value::Void),
        OFFSET_AOFFI => (make_offset(v, &mut meta_reg, ty), Value::Void),
        OFFSET_PTP => make_offset_ptp(v, &mut meta_reg),
        _ => throw_not_implemented(format!("Invalid offset type {offset_type}")),
    };
    let dref = if dc {
        let r = post_inc_reg(&mut meta_reg);
        v.f(r)
    } else {
        Value::Void
    };

    let mut info = TextureInstInfo::default();
    info.set_ty(get_type(ty));
    info.set_is_depth(dc);
    info.set_gather_component(component_type);

    let sample = if !dc {
        v.ir.image_gather(handle, coords, offset, offset2, info)
    } else {
        v.ir.image_gather_dref(handle, coords, offset, offset2, dref, info)
    };

    for element in 0..4usize {
        if ((mask >> element) & 1) == 0 {
            continue;
        }
        let val = v.ir.composite_extract(sample, element);
        v.set_f(dest_reg, val);
        dest_reg = dest_reg.offset(1);
    }
    if sparse_pred != Pred::PT {
        let sparse = v.ir.get_sparse_from_op(sample);
        let not_sparse = v.ir.logical_not(sparse);
        v.ir.set_pred(sparse_pred, not_sparse);
    }
}

#[allow(non_snake_case)]
impl<'a, 'b, E: Environment + ?Sized> TranslatorVisitor<'a, 'b, E> {
    pub fn TLD4(&mut self, insn: u64) {
        let component = bits(insn, 56, 2) as u32;
        let offset = bits(insn, 54, 2);
        translate_tld4(self, insn, component, offset, false);
    }

    pub fn TLD4_b(&mut self, insn: u64) {
        let component = bits(insn, 38, 2) as u32;
        let offset = bits(insn, 36, 2);
        translate_tld4(self, insn, component, offset, true);
    }
}
