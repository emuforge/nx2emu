//! Maxwell texture sample translators (`TEX`, `TEX_b`).
//!
//! Ported 1:1 from the upstream reference `frontend/maxwell/translate/impl/texture_fetch.cpp`.

use crate::environment::Environment;
use crate::exception::throw_not_implemented;
use crate::frontend::ir::{F32, FpControl, Pred, Reg, TextureInstInfo, Value};
use crate::frontend::maxwell::translate::tex_surf_ops::post_inc_reg;
use crate::frontend::maxwell::translate::{TranslatorVisitor, bit, bits};
use crate::shader_info::TextureType;

const BLOD_NONE: u64 = 0;
const BLOD_LZ: u64 = 1;
const BLOD_LB: u64 = 2;
const BLOD_LL: u64 = 3;
const BLOD_LBA: u64 = 6;
const BLOD_LLA: u64 = 7;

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

fn make_lod<E: Environment + ?Sized>(
    v: &mut TranslatorVisitor<'_, '_, E>,
    reg: &mut Reg,
    blod: u64,
) -> F32 {
    match blod {
        BLOD_NONE | BLOD_LZ => v.ir.imm32_f32(0.0),
        BLOD_LB | BLOD_LL | BLOD_LBA | BLOD_LLA => {
            let r = post_inc_reg(reg);
            v.f(r)
        }
        _ => throw_not_implemented(format!("Invalid blod {blod}")),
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

const fn has_explicit_lod(blod: u64) -> bool {
    matches!(blod, BLOD_LL | BLOD_LLA | BLOD_LZ)
}

fn translate_tex<E: Environment + ?Sized>(
    v: &mut TranslatorVisitor<'_, '_, E>,
    insn: u64,
    aoffi: bool,
    blod: u64,
    lc: bool,
    cbuf_offset: Option<u32>,
) {
    let ndv = bit(insn, 35);
    let _nodep = bit(insn, 49);
    let dc = bit(insn, 50);
    let sparse_pred = Pred::from_u32(bits(insn, 51, 3) as u32);
    let mut dest_reg = Reg::from_u32(bits(insn, 0, 8) as u32);
    let coord_reg = Reg::from_u32(bits(insn, 8, 8) as u32);
    let mut meta_reg = Reg::from_u32(bits(insn, 20, 8) as u32);
    let ty = bits(insn, 28, 3);
    let mask = bits(insn, 31, 4);

    if lc {
        throw_not_implemented("LC");
    }
    let coords = make_coords(v, coord_reg, ty);

    let handle = match cbuf_offset {
        Some(offset) => v.ir.imm32(offset),
        None => {
            let r = post_inc_reg(&mut meta_reg);
            v.x(r)
        }
    };
    let lod = make_lod(v, &mut meta_reg, blod);
    let offset = if aoffi { make_offset(v, &mut meta_reg, ty) } else { Value::Void };
    let dref = if dc {
        let r = post_inc_reg(&mut meta_reg);
        v.f(r)
    } else {
        Value::Void
    };
    let lod_clamp = Value::Void;

    let mut info = TextureInstInfo::default();
    info.set_ty(get_type(ty));
    info.set_is_depth(dc);
    info.set_has_bias(blod == BLOD_LB || blod == BLOD_LBA);
    info.set_has_lod_clamp(lc);
    info.set_ndv_is_active(ndv);

    let sample = if !dc {
        if has_explicit_lod(blod) {
            v.ir.image_sample_explicit_lod(handle, coords, lod, offset, info)
        } else {
            v.ir.image_sample_implicit_lod(handle, coords, lod, offset, lod_clamp, info)
        }
    } else if has_explicit_lod(blod) {
        v.ir.image_sample_dref_explicit_lod(handle, coords, dref, lod, offset, info)
    } else {
        v.ir.image_sample_dref_implicit_lod(handle, coords, dref, lod, offset, lod_clamp, info)
    };

    for element in 0..4usize {
        if ((mask >> element) & 1) == 0 {
            continue;
        }
        let value = if dc {
            if element < 3 { sample } else { v.ir.imm32_f32(1.0) }
        } else {
            v.ir.composite_extract(sample, element)
        };
        v.set_f(dest_reg, value);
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
    pub fn TEX(&mut self, insn: u64) {
        let aoffi = bit(insn, 54);
        let blod = bits(insn, 55, 3);
        let lc = bit(insn, 58);
        let cbuf_offset = (bits(insn, 36, 13) as u32) * 4;

        translate_tex(self, insn, aoffi, blod, lc, Some(cbuf_offset));
    }

    pub fn TEX_b(&mut self, insn: u64) {
        let aoffi = bit(insn, 36);
        let blod = bits(insn, 37, 3);
        let lc = bit(insn, 40);

        translate_tex(self, insn, aoffi, blod, lc, None);
    }
}
