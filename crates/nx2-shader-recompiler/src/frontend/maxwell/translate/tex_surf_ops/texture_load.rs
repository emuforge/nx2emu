//! Maxwell texel fetch translators (`TLD`, `TLD_b`).
//!
//! Ported 1:1 from the upstream reference `frontend/maxwell/translate/impl/texture_load.cpp`.

use crate::environment::Environment;
use crate::exception::throw_not_implemented;
use crate::frontend::ir::{Pred, Reg, TextureInstInfo, U32, Value};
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
    let read_array = |v: &mut TranslatorVisitor<'_, '_, E>| -> U32 {
        let raw = v.x(reg);
        let off = v.ir.imm32(0);
        let cnt = v.ir.imm32(16);
        v.ir.bit_field_extract(raw, off, cnt, false)
    };
    match ty {
        TEX_1D => v.x(reg),
        TEX_ARRAY_1D => {
            let x = v.x(reg.offset(1));
            let a = read_array(v);
            v.ir.composite_construct_2(x, a)
        }
        TEX_2D => {
            let x = v.x(reg);
            let y = v.x(reg.offset(1));
            v.ir.composite_construct_2(x, y)
        }
        TEX_ARRAY_2D => {
            let x = v.x(reg.offset(1));
            let y = v.x(reg.offset(2));
            let a = read_array(v);
            v.ir.composite_construct_3(x, y, a)
        }
        TEX_3D => {
            let x = v.x(reg);
            let y = v.x(reg.offset(1));
            let z = v.x(reg.offset(2));
            v.ir.composite_construct_3(x, y, z)
        }
        TEX_ARRAY_3D => throw_not_implemented("3D array texture type"),
        TEX_CUBE => {
            let x = v.x(reg);
            let y = v.x(reg.offset(1));
            let z = v.x(reg.offset(2));
            v.ir.composite_construct_3(x, y, z)
        }
        TEX_ARRAY_CUBE => {
            let x = v.x(reg.offset(1));
            let y = v.x(reg.offset(2));
            let z = v.x(reg.offset(3));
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
    let four = v.ir.imm32(4);
    match ty {
        TEX_1D | TEX_ARRAY_1D => {
            let off0 = v.ir.imm32(0);
            v.ir.bit_field_extract(value, off0, four, true)
        }
        TEX_2D | TEX_ARRAY_2D => {
            let off0 = v.ir.imm32(0);
            let off4 = v.ir.imm32(4);
            let x = v.ir.bit_field_extract(value, off0, four, true);
            let y = v.ir.bit_field_extract(value, off4, four, true);
            v.ir.composite_construct_2(x, y)
        }
        TEX_3D | TEX_ARRAY_3D => {
            let off0 = v.ir.imm32(0);
            let off4 = v.ir.imm32(4);
            let off8 = v.ir.imm32(8);
            let x = v.ir.bit_field_extract(value, off0, four, true);
            let y = v.ir.bit_field_extract(value, off4, four, true);
            let z = v.ir.bit_field_extract(value, off8, four, true);
            v.ir.composite_construct_3(x, y, z)
        }
        TEX_CUBE | TEX_ARRAY_CUBE => throw_not_implemented("Illegal offset on CUBE sample"),
        _ => throw_not_implemented(format!("Invalid texture type {ty}")),
    }
}

fn translate_tld<E: Environment + ?Sized>(
    v: &mut TranslatorVisitor<'_, '_, E>,
    insn: u64,
    is_bindless: bool,
) {
    let _nodep = bit(insn, 49);
    let has_lod = bit(insn, 55);
    let has_multisample = bit(insn, 50);
    let aoffi = bit(insn, 35);
    let clamp = bit(insn, 54);
    let sparse_pred = Pred::from_u32(bits(insn, 51, 3) as u32);
    let mut dest_reg = Reg::from_u32(bits(insn, 0, 8) as u32);
    let coord_reg = Reg::from_u32(bits(insn, 8, 8) as u32);
    let mut meta_reg = Reg::from_u32(bits(insn, 20, 8) as u32);
    let ty = bits(insn, 28, 3);
    let mask = bits(insn, 31, 4);
    let cbuf_offset = bits(insn, 36, 13);

    let coords = make_coords(v, coord_reg, ty);

    let handle = if is_bindless {
        let r = post_inc_reg(&mut meta_reg);
        v.x(r)
    } else {
        v.ir.imm32((cbuf_offset as u32) * 4)
    };
    let lod = if has_lod {
        let r = post_inc_reg(&mut meta_reg);
        v.x(r)
    } else {
        v.ir.imm32(0)
    };
    let offset = if aoffi { make_offset(v, &mut meta_reg, ty) } else { Value::Void };
    let multisample = if has_multisample {
        let r = post_inc_reg(&mut meta_reg);
        v.x(r)
    } else {
        Value::Void
    };
    if clamp {
        throw_not_implemented("TLD.CL - CLAMP is not implemented");
    }

    let mut info = TextureInstInfo::default();
    info.set_ty(get_type(ty));
    let sample = v.ir.image_fetch(handle, coords, offset, lod, multisample, info);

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
    pub fn TLD(&mut self, insn: u64) {
        translate_tld(self, insn, false);
    }

    pub fn TLD_b(&mut self, insn: u64) {
        translate_tld(self, insn, true);
    }
}
