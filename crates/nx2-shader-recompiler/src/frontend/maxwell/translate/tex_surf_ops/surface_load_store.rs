//! Maxwell surface load and store translators (`SULD`, `SUST`).
//!
//! Ported 1:1 from the upstream reference `frontend/maxwell/translate/impl/surface_load_store.cpp`.

use crate::environment::Environment;
use crate::exception::throw_not_implemented;
use crate::frontend::ir::{IREmitter, Reg, TextureInstInfo, U32, Value};
use crate::frontend::maxwell::translate::{TranslatorVisitor, bit, bits};
use crate::shader_info::{ImageFormat, TextureType};
use crate::stage::Stage;

const TYPE_1D: u64 = 0;
const TYPE_BUFFER_1D: u64 = 1;
const TYPE_ARRAY_1D: u64 = 2;
const TYPE_2D: u64 = 3;
const TYPE_ARRAY_2D: u64 = 4;
const TYPE_3D: u64 = 5;

const R: u32 = 1 << 0;
const G: u32 = 1 << 1;
const B: u32 = 1 << 2;
const A: u32 = 1 << 3;

const MASK: [u32; 16] = [
    0,
    R,
    G,
    R | G,
    B,
    R | B,
    G | B,
    R | G | B,
    A,
    R | A,
    G | A,
    R | G | A,
    B | A,
    R | B | A,
    G | B | A,
    R | G | B | A,
];

const SIZE_U8: u64 = 0;
const SIZE_S8: u64 = 1;
const SIZE_U16: u64 = 2;
const SIZE_S16: u64 = 3;
const SIZE_B32: u64 = 4;
const SIZE_B64: u64 = 5;
const SIZE_B128: u64 = 6;

const CLAMP_IGN: u64 = 0;

const LOAD_CACHE_CA: u64 = 0;
const LOAD_CACHE_CG: u64 = 1;

const STORE_CACHE_WB: u64 = 0;
const STORE_CACHE_CG: u64 = 1;

fn format_of(size: u64) -> ImageFormat {
    match size {
        SIZE_U8 => ImageFormat::R8_UINT,
        SIZE_S8 => ImageFormat::R8_SINT,
        SIZE_U16 => ImageFormat::R16_UINT,
        SIZE_S16 => ImageFormat::R16_SINT,
        SIZE_B32 => ImageFormat::R32_UINT,
        SIZE_B64 => ImageFormat::R32G32_UINT,
        SIZE_B128 => ImageFormat::R32G32B32A32_UINT,
        _ => throw_not_implemented(format!("Invalid size {size}")),
    }
}

fn size_in_regs(size: u64) -> i32 {
    match size {
        SIZE_U8 | SIZE_S8 | SIZE_U16 | SIZE_S16 | SIZE_B32 => 1,
        SIZE_B64 => 2,
        SIZE_B128 => 4,
        _ => throw_not_implemented(format!("Invalid size {size}")),
    }
}

fn get_type(ty: u64) -> TextureType {
    match ty {
        TYPE_1D => TextureType::Color1D,
        TYPE_BUFFER_1D => TextureType::Buffer,
        TYPE_ARRAY_1D => TextureType::ColorArray1D,
        TYPE_2D => TextureType::Color2D,
        TYPE_ARRAY_2D => TextureType::ColorArray2D,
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
        TYPE_1D | TYPE_BUFFER_1D => v.x(reg),
        TYPE_ARRAY_1D => {
            let x = v.x(reg);
            let a = array(v, 1);
            v.ir.composite_construct_2(x, a)
        }
        TYPE_2D => {
            let x = v.x(reg);
            let y = v.x(reg.offset(1));
            v.ir.composite_construct_2(x, y)
        }
        TYPE_ARRAY_2D => {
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

fn swizzle_mask(swizzle: u64) -> u32 {
    if swizzle == 0 || (swizzle as usize) >= MASK.len() {
        throw_not_implemented(format!("Invalid swizzle {swizzle}"));
    }
    MASK[swizzle as usize]
}

fn make_color(ir: &mut IREmitter<'_>, reg: Reg, mask: u32) -> Value {
    let mut colors = [Value::Void; 4];
    let mut source: i32 = 0;
    for (component, slot) in colors.iter_mut().enumerate() {
        if ((mask >> component) & 1) != 0 {
            *slot = ir.get_reg(reg.offset(source));
            source += 1;
        } else {
            *slot = ir.imm32(0);
        }
    }
    ir.composite_construct_4(colors[0], colors[1], colors[2], colors[3])
}

#[allow(non_snake_case)]
impl<'a, 'b, E: Environment + ?Sized> TranslatorVisitor<'a, 'b, E> {
    pub fn SULD(&mut self, insn: u64) {
        let is_bound = bit(insn, 51);
        let d = bit(insn, 52);
        let ba = bit(insn, 23);
        let ty_raw = bits(insn, 33, 3);
        let cache = bits(insn, 24, 2);
        let size = bits(insn, 20, 3);
        let swizzle = bits(insn, 20, 4);
        let clamp = bits(insn, 49, 2);
        let mut dest_reg = Reg::from_u32(bits(insn, 0, 8) as u32);
        let coord_reg = Reg::from_u32(bits(insn, 8, 8) as u32);
        let bound_offset = bits(insn, 36, 13);
        let bindless_reg = Reg::from_u32(bits(insn, 39, 8) as u32);

        if clamp != CLAMP_IGN {
            throw_not_implemented(format!("Clamp {clamp}"));
        }
        if cache != LOAD_CACHE_CA && cache != LOAD_CACHE_CG {
            throw_not_implemented(format!("Cache {cache}"));
        }
        let is_typed = d;
        if is_typed && ba {
            throw_not_implemented("BA");
        }

        let format = if is_typed { format_of(size) } else { ImageFormat::Typeless };
        let tex_type = get_type(ty_raw);
        let coords = make_coords(self, coord_reg, ty_raw);
        let handle =
            if is_bound { self.ir.imm32((bound_offset as u32) * 4) } else { self.x(bindless_reg) };
        let mut info = TextureInstInfo::default();
        info.set_ty(tex_type);
        info.set_image_format(format);

        let result = self.ir.image_read(handle, coords, info);
        if is_typed {
            let num_regs = size_in_regs(size);
            for i in 0..num_regs {
                let elem = self.ir.composite_extract(result, i as usize);
                self.set_x(dest_reg.offset(i), elem);
            }
        } else {
            let mask = swizzle_mask(swizzle);
            let num_bits = mask.count_ones() as usize;
            let align = if num_bits == 3 { 4 } else { num_bits };
            if !dest_reg.is_aligned(align) {
                throw_not_implemented("Unaligned destination register");
            }
            for component in 0..4usize {
                if ((mask >> component) & 1) == 0 {
                    continue;
                }
                let elem = self.ir.composite_extract(result, component);
                self.set_x(dest_reg, elem);
                dest_reg = dest_reg.offset(1);
            }
        }
    }

    pub fn SUST(&mut self, insn: u64) {
        let is_bound = bit(insn, 51);
        let d = bit(insn, 52);
        let ba = bit(insn, 23);
        let ty_raw = bits(insn, 33, 3);
        let cache = bits(insn, 24, 2);
        let size = bits(insn, 20, 3);
        let swizzle = bits(insn, 20, 4);
        let clamp = bits(insn, 49, 2);
        let data_reg = Reg::from_u32(bits(insn, 0, 8) as u32);
        let coord_reg = Reg::from_u32(bits(insn, 8, 8) as u32);
        let bound_offset = bits(insn, 36, 13);
        let bindless_reg = Reg::from_u32(bits(insn, 39, 8) as u32);

        if clamp != CLAMP_IGN {
            throw_not_implemented(format!("Clamp {clamp}"));
        }
        if cache != STORE_CACHE_WB && cache != STORE_CACHE_CG {
            throw_not_implemented(format!("Cache {cache}"));
        }
        let is_typed = d;
        let byte_address = is_typed && ba;
        if byte_address
            && (!self.env.has_native_instructions()
                || self.env.shader_stage() != Stage::Compute
                || !is_bound
                || size != SIZE_B32
                || ty_raw != TYPE_2D
                || cache != STORE_CACHE_WB)
        {
            throw_not_implemented("BA");
        }
        let format = if is_typed { format_of(size) } else { ImageFormat::Typeless };
        let tex_type = get_type(ty_raw);
        let coords = make_coords(self, coord_reg, ty_raw);
        let handle =
            if is_bound { self.ir.imm32((bound_offset as u32) * 4) } else { self.x(bindless_reg) };
        let mut info = TextureInstInfo::default();
        info.set_ty(tex_type);
        info.set_image_format(format);

        let color = if is_typed {
            info.set_image_byte_address(byte_address);
            info.set_image_coherent(byte_address);
            let mask = (1u32 << size_in_regs(size)) - 1;
            make_color(&mut self.ir, data_reg, mask)
        } else {
            let mask = swizzle_mask(swizzle);
            // The source registers hold the selected channels in order, as SULD's destination does;
            // channels outside the mask are written as zero.
            make_color(&mut self.ir, data_reg, mask)
        };
        self.ir.image_write(handle, coords, color, info);
    }
}
