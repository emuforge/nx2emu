//! Maxwell texture gradient sample translators (`TXD`, `TXD_b`).
//!
//! Ported 1:1 from the upstream reference `frontend/maxwell/translate/impl/texture_gradient.cpp`.

use crate::environment::Environment;
use crate::exception::throw_not_implemented;
use crate::frontend::ir::{F32, FpControl, Pred, Reg, TextureInstInfo, Value};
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

fn make_offset<E: Environment + ?Sized>(
    v: &mut TranslatorVisitor<'_, '_, E>,
    reg: Reg,
    has_lod_clamp: bool,
    num_derivatives: u32,
) -> Value {
    let value = v.x(reg);
    let base = if has_lod_clamp { 12u32 } else { 16u32 };
    let four = v.ir.imm32(4);
    if num_derivatives == 1 {
        // A 1D image takes one offset, as TEX's offsets have.
        let off = v.ir.imm32(base);
        return v.ir.bit_field_extract(value, off, four, true);
    }
    let off0 = v.ir.imm32(base);
    let off1 = v.ir.imm32(base + 4);
    let x = v.ir.bit_field_extract(value, off0, four, true);
    let y = v.ir.bit_field_extract(value, off1, four, true);
    v.ir.composite_construct_2(x, y)
}

fn translate_txd<E: Environment + ?Sized>(
    v: &mut TranslatorVisitor<'_, '_, E>,
    insn: u64,
    is_bindless: bool,
) {
    let _nodep = bit(insn, 49);
    let aoffi = bit(insn, 35);
    let has_lod_clamp = bit(insn, 50);
    let sparse_pred = Pred::from_u32(bits(insn, 51, 3) as u32);
    let mut dest_reg = Reg::from_u32(bits(insn, 0, 8) as u32);
    let coord_reg = Reg::from_u32(bits(insn, 8, 8) as u32);
    let derivative_reg = Reg::from_u32(bits(insn, 20, 8) as u32);
    let ty = bits(insn, 28, 3);
    let mask = bits(insn, 31, 4);
    let cbuf_offset = bits(insn, 36, 13);

    if has_lod_clamp {
        throw_not_implemented("TXD.LC - CLAMP is not implemented");
    }

    let mut base_reg = coord_reg;
    let handle = if is_bindless {
        let r = post_inc_reg(&mut base_reg);
        v.x(r)
    } else {
        v.ir.imm32((cbuf_offset as u32) * 4)
    };

    let read_array = |v: &mut TranslatorVisitor<'_, '_, E>, last_reg: Reg| -> F32 {
        let base = v.ir.imm32(0);
        let count = v.ir.imm32(if has_lod_clamp { 12 } else { 16 });
        let raw = v.x(last_reg);
        let array_index = v.ir.bit_field_extract(raw, base, count, false);
        v.ir.convert_u_to_f(32, 16, array_index, FpControl::default())
    };

    let (coords, num_derivatives, last_reg) = match ty {
        TEX_1D => {
            let coords = v.f(base_reg);
            (coords, 1u32, base_reg.offset(1))
        }
        TEX_ARRAY_1D => {
            let last_reg = base_reg.offset(1);
            let x = v.f(base_reg);
            let a = read_array(v, last_reg);
            (v.ir.composite_construct_2(x, a), 1u32, last_reg)
        }
        TEX_2D => {
            let last_reg = base_reg.offset(2);
            let x = v.f(base_reg);
            let y = v.f(base_reg.offset(1));
            (v.ir.composite_construct_2(x, y), 2u32, last_reg)
        }
        TEX_ARRAY_2D => {
            let last_reg = base_reg.offset(2);
            let x = v.f(base_reg);
            let y = v.f(base_reg.offset(1));
            let a = read_array(v, last_reg);
            (v.ir.composite_construct_3(x, y, a), 2u32, last_reg)
        }
        _ => throw_not_implemented("Invalid texture type"),
    };

    let derivatives = match num_derivatives {
        1 => {
            let d0 = v.f(derivative_reg);
            let d1 = v.f(derivative_reg.offset(1));
            v.ir.composite_construct_2(d0, d1)
        }
        2 => {
            let d0 = v.f(derivative_reg);
            let d1 = v.f(derivative_reg.offset(1));
            let d2 = v.f(derivative_reg.offset(2));
            let d3 = v.f(derivative_reg.offset(3));
            v.ir.composite_construct_4(d0, d1, d2, d3)
        }
        _ => throw_not_implemented("Invalid texture type"),
    };

    let offset =
        if aoffi { make_offset(v, last_reg, has_lod_clamp, num_derivatives) } else { Value::Void };

    let lod_clamp = if has_lod_clamp {
        // LOD clamp is fixed point 4.8; convert to float.
        let conv4_8fixp_f = v.ir.imm32_f32((1u32 << 8) as f32);
        let raw = v.x(last_reg);
        let off = v.ir.imm32(20);
        let cnt = v.ir.imm32(12);
        let extracted = v.ir.bit_field_extract(raw, off, cnt, false);
        let fixp_lc = v.ir.convert_u_to_f(32, 16, extracted, FpControl::default());
        v.ir.fp_mul(fixp_lc, conv4_8fixp_f, FpControl::default())
    } else {
        Value::Void
    };

    let mut info = TextureInstInfo::default();
    info.set_ty(get_type(ty));
    info.set_num_derivatives(num_derivatives);
    info.set_has_lod_clamp(has_lod_clamp);
    let sample = v.ir.image_gradient(handle, coords, derivatives, offset, lod_clamp, info);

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
    pub fn TXD(&mut self, insn: u64) {
        translate_txd(self, insn, false);
    }

    pub fn TXD_b(&mut self, insn: u64) {
        translate_txd(self, insn, true);
    }
}
