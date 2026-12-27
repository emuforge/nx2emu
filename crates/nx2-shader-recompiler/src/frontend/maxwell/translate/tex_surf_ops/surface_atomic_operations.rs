//! Maxwell surface atomic operation translators (`SUATOM`, `SURED`).
//!
//! Ported 1:1 from the upstream reference `frontend/maxwell/translate/impl/surface_atomic_operations.cpp`.

use crate::environment::Environment;
use crate::exception::throw_not_implemented;
use crate::frontend::ir::{IREmitter, Reg, TextureInstInfo, U32, Value};
use crate::frontend::maxwell::translate::{TranslatorVisitor, bit, bits};
use crate::shader_info::{ImageFormat, TextureType};

const TYPE_1D: u64 = 0;
const TYPE_1D_BUFFER: u64 = 1;
const TYPE_1D_ARRAY: u64 = 2;
const TYPE_2D: u64 = 3;
const TYPE_2D_ARRAY: u64 = 4;
const TYPE_3D: u64 = 5;

// Note: GPU disassembly orders S64 after F16x2FTZRN, but the upstream reference keeps this exact
// encoding order for compatibility. Keep 1:1 with the upstream reference.
const SIZE_U32: u64 = 0;
const SIZE_S32: u64 = 1;
const SIZE_SD32: u64 = 6;

const ATOMIC_ADD: u64 = 0;
const ATOMIC_MIN: u64 = 1;
const ATOMIC_MAX: u64 = 2;
const ATOMIC_INC: u64 = 3;
const ATOMIC_DEC: u64 = 4;
const ATOMIC_AND: u64 = 5;
const ATOMIC_OR: u64 = 6;
const ATOMIC_XOR: u64 = 7;
const ATOMIC_EXCH: u64 = 8;

const CLAMP_IGN: u64 = 0;

fn get_type(ty: u64) -> TextureType {
    match ty {
        TYPE_1D => TextureType::Color1D,
        TYPE_1D_BUFFER => TextureType::Buffer,
        TYPE_1D_ARRAY => TextureType::ColorArray1D,
        TYPE_2D => TextureType::Color2D,
        TYPE_2D_ARRAY => TextureType::ColorArray2D,
        TYPE_3D => TextureType::Color3D,
        _ => throw_not_implemented(format!("Invalid type {ty}")),
    }
}

fn make_coords<E: Environment + ?Sized>(
    v: &mut TranslatorVisitor<'_, '_, E>,
    reg: Reg,
    ty: u64,
) -> Value {
    let array = |v: &mut TranslatorVisitor<'_, '_, E>, index: i32| -> U32 {
        let val = v.x(reg.offset(index));
        let off = v.ir.imm32(0);
        let cnt = v.ir.imm32(16);
        v.ir.bit_field_extract(val, off, cnt, false)
    };
    match ty {
        TYPE_1D | TYPE_1D_BUFFER => v.x(reg),
        TYPE_1D_ARRAY => {
            let x = v.x(reg);
            let a = array(v, 1);
            v.ir.composite_construct_2(x, a)
        }
        TYPE_2D => {
            let x = v.x(reg);
            let y = v.x(reg.offset(1));
            v.ir.composite_construct_2(x, y)
        }
        TYPE_2D_ARRAY => {
            let x = v.x(reg);
            let y = v.x(reg.offset(1));
            let a = array(v, 2);
            v.ir.composite_construct_3(x, y, a)
        }
        TYPE_3D => {
            let x = v.x(reg);
            let y = v.x(reg.offset(1));
            let z = v.x(reg.offset(2));
            v.ir.composite_construct_3(x, y, z)
        }
        _ => throw_not_implemented(format!("Invalid type {ty}")),
    }
}

fn apply_atomic_op(
    ir: &mut IREmitter<'_>,
    handle: U32,
    coords: Value,
    op_b: Value,
    info: TextureInstInfo,
    op: u64,
    is_signed: bool,
) -> Value {
    match op {
        ATOMIC_ADD => ir.image_atomic_iadd(handle, coords, op_b, info),
        ATOMIC_MIN => ir.image_atomic_imin(handle, coords, op_b, is_signed, info),
        ATOMIC_MAX => ir.image_atomic_imax(handle, coords, op_b, is_signed, info),
        ATOMIC_INC => ir.image_atomic_inc(handle, coords, op_b, info),
        ATOMIC_DEC => ir.image_atomic_dec(handle, coords, op_b, info),
        ATOMIC_AND => ir.image_atomic_and(handle, coords, op_b, info),
        ATOMIC_OR => ir.image_atomic_or(handle, coords, op_b, info),
        ATOMIC_XOR => ir.image_atomic_xor(handle, coords, op_b, info),
        ATOMIC_EXCH => ir.image_atomic_exchange(handle, coords, op_b, info),
        _ => throw_not_implemented(format!("Atomic Operation {op}")),
    }
}

fn format_of(size: u64) -> ImageFormat {
    match size {
        SIZE_U32 | SIZE_S32 | SIZE_SD32 => ImageFormat::R32_UINT,
        _ => throw_not_implemented(format!("Invalid size {size}")),
    }
}

const fn is_size_int32(size: u64) -> bool {
    matches!(size, SIZE_U32 | SIZE_S32 | SIZE_SD32)
}

#[allow(clippy::too_many_arguments)]
fn image_atom_op<E: Environment + ?Sized>(
    v: &mut TranslatorVisitor<'_, '_, E>,
    dest_reg: Reg,
    operand_reg: Reg,
    coord_reg: Reg,
    bindless_reg: Reg,
    op: u64,
    clamp: u64,
    size: u64,
    ty: u64,
    bound_offset: u64,
    is_bindless: bool,
    write_result: bool,
) {
    if clamp != CLAMP_IGN {
        throw_not_implemented(format!("Clamp {clamp}"));
    }
    if !is_size_int32(size) {
        throw_not_implemented(format!("Size {size}"));
    }
    let is_signed = size == SIZE_S32;
    let format = format_of(size);
    let tex_type = get_type(ty);
    let coords = make_coords(v, coord_reg, ty);

    let handle =
        if is_bindless { v.x(bindless_reg) } else { v.ir.imm32((bound_offset as u32) * 4) };
    let mut info = TextureInstInfo::default();
    info.set_ty(tex_type);
    info.set_image_format(format);

    let op_b = v.x(operand_reg);
    let color = apply_atomic_op(&mut v.ir, handle, coords, op_b, info, op, is_signed);

    if write_result {
        v.set_x(dest_reg, color);
    }
}

#[allow(non_snake_case)]
impl<'a, 'b, E: Environment + ?Sized> TranslatorVisitor<'a, 'b, E> {
    pub fn SUATOM(&mut self, insn: u64) {
        let is_bindless = bit(insn, 54);
        let op = bits(insn, 29, 4);
        let ty = bits(insn, 33, 3);
        let size = bits(insn, 51, 3);
        let clamp = bits(insn, 49, 2);
        let dest_reg = Reg::from_u32(bits(insn, 0, 8) as u32);
        let coord_reg = Reg::from_u32(bits(insn, 8, 8) as u32);
        let operand_reg = Reg::from_u32(bits(insn, 20, 8) as u32);
        let bound_offset = bits(insn, 36, 13);
        let bindless_reg = Reg::from_u32(bits(insn, 39, 8) as u32);

        image_atom_op(
            self,
            dest_reg,
            operand_reg,
            coord_reg,
            bindless_reg,
            op,
            clamp,
            size,
            ty,
            bound_offset,
            is_bindless,
            true,
        );
    }

    pub fn SURED(&mut self, insn: u64) {
        let is_bound = bit(insn, 51);
        let op = bits(insn, 24, 3);
        let ty = bits(insn, 33, 3);
        let size = bits(insn, 20, 3);
        let clamp = bits(insn, 49, 2);
        let operand_reg = Reg::from_u32(bits(insn, 0, 8) as u32);
        let coord_reg = Reg::from_u32(bits(insn, 8, 8) as u32);
        let bound_offset = bits(insn, 36, 13);
        let bindless_reg = Reg::from_u32(bits(insn, 39, 8) as u32);

        image_atom_op(
            self,
            Reg::RZ,
            operand_reg,
            coord_reg,
            bindless_reg,
            op,
            clamp,
            size,
            ty,
            bound_offset,
            !is_bound,
            false,
        );
    }
}
