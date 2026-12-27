//! Maxwell texture mipmap level query translators (`TMML`, `TMML_b`).
//!
//! Ported 1:1 from the upstream reference `frontend/maxwell/translate/impl/texture_mipmap_level.cpp`.

use crate::environment::Environment;
use crate::exception::throw_not_implemented;
use crate::frontend::ir::{FpControl, Reg, TextureInstInfo, Value};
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
    // The ISA reads an array component here, but high-level shading languages do not
    // need it for LOD queries, so drop it.
    match ty {
        TEX_1D => v.f(reg),
        TEX_ARRAY_1D => v.f(reg.offset(1)),
        TEX_2D => {
            let x = v.f(reg);
            let y = v.f(reg.offset(1));
            v.ir.composite_construct_2(x, y)
        }
        TEX_ARRAY_2D => {
            let x = v.f(reg.offset(1));
            let y = v.f(reg.offset(2));
            v.ir.composite_construct_2(x, y)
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
            v.ir.composite_construct_3(x, y, z)
        }
        _ => throw_not_implemented(format!("Invalid texture type {ty}")),
    }
}

fn translate_tmml<E: Environment + ?Sized>(
    v: &mut TranslatorVisitor<'_, '_, E>,
    insn: u64,
    is_bindless: bool,
) {
    let _nodep = bit(insn, 49);
    let _ndv = bit(insn, 35);
    let mut dest_reg = Reg::from_u32(bits(insn, 0, 8) as u32);
    let coord_reg = Reg::from_u32(bits(insn, 8, 8) as u32);
    let mut meta_reg = Reg::from_u32(bits(insn, 20, 8) as u32);
    let ty = bits(insn, 28, 3);
    let mask = bits(insn, 31, 4);
    let cbuf_offset = bits(insn, 36, 13);

    if (mask & 0b1100) != 0 {
        throw_not_implemented("TMML BA results are not implemented");
    }
    let coords = make_coords(v, coord_reg, ty);

    let handle = if is_bindless {
        let r = post_inc_reg(&mut meta_reg);
        v.x(r)
    } else {
        v.ir.imm32((cbuf_offset as u32) * 4)
    };
    let mut info = TextureInstInfo::default();
    info.set_ty(get_type(ty));
    let sample = v.ir.image_query_lod(handle, coords, info);

    for element in 0..4usize {
        if ((mask >> element) & 1) == 0 {
            continue;
        }
        let value = v.ir.composite_extract(sample, element ^ 1);
        let scale = v.ir.imm32_f32(256.0);
        let scaled = v.ir.fp_mul(value, scale, FpControl::default());
        let fixed = if element == 0 {
            v.ir.convert_f_to_s(32, scaled)
        } else {
            v.ir.convert_f_to_u(32, scaled)
        };
        let mask16 = v.ir.imm32(0xffff);
        let masked = v.ir.bitwise_and(fixed, mask16);
        v.set_x(dest_reg, masked);
        dest_reg = dest_reg.offset(1);
    }
}

#[allow(non_snake_case)]
impl<'a, 'b, E: Environment + ?Sized> TranslatorVisitor<'a, 'b, E> {
    pub fn TMML(&mut self, insn: u64) {
        translate_tmml(self, insn, false);
    }

    pub fn TMML_b(&mut self, insn: u64) {
        translate_tmml(self, insn, true);
    }
}
