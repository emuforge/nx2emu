//! Maxwell swizzled texture sample translator (`TEXS`).
//!
//! Ported 1:1 from the upstream reference `frontend/maxwell/translate/impl/texture_fetch_swizzled.cpp`.

use crate::environment::Environment;
use crate::exception::{throw_logic_error, throw_not_implemented};
use crate::frontend::ir::{F32, FpControl, Reg, TextureInstInfo, Type, U32, Value};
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
    encoding: u64,
    dest_reg_b: Reg,
    dest_reg_a: Reg,
    src_reg_a: Reg,
    src_reg_b: Reg,
    cbuf_offset: u64,
    swizzle: u64,
}

impl Encoding {
    fn decode(insn: u64) -> Self {
        Self {
            precision: bit(insn, 59),
            encoding: bits(insn, 53, 4),
            dest_reg_b: Reg::from_u32(bits(insn, 28, 8) as u32),
            dest_reg_a: Reg::from_u32(bits(insn, 0, 8) as u32),
            src_reg_a: Reg::from_u32(bits(insn, 8, 8) as u32),
            src_reg_b: Reg::from_u32(bits(insn, 20, 8) as u32),
            cbuf_offset: bits(insn, 36, 13),
            swizzle: bits(insn, 50, 3),
        }
    }
}

fn check_alignment(reg: Reg, alignment: usize) {
    if !reg.is_aligned(alignment) {
        throw_not_implemented(format!("Unaligned source register {reg}"));
    }
}

fn composite_2<E: Environment + ?Sized>(
    v: &mut TranslatorVisitor<'_, '_, E>,
    r0: Reg,
    r1: Reg,
) -> Value {
    let f0 = v.f(r0);
    let f1 = v.f(r1);
    v.ir.composite_construct_2(f0, f1)
}

fn composite_3<E: Environment + ?Sized>(
    v: &mut TranslatorVisitor<'_, '_, E>,
    r0: Reg,
    r1: Reg,
    r2: Reg,
) -> Value {
    let f0 = v.f(r0);
    let f1 = v.f(r1);
    let f2 = v.f(r2);
    v.ir.composite_construct_3(f0, f1, f2)
}

fn read_array<E: Environment + ?Sized>(v: &mut TranslatorVisitor<'_, '_, E>, value: U32) -> F32 {
    let off = v.ir.imm32(0);
    let cnt = v.ir.imm32(16);
    let extracted = v.ir.bit_field_extract(value, off, cnt, false);
    v.ir.convert_u_to_f(32, 16, extracted, FpControl::default())
}

fn sample<E: Environment + ?Sized>(v: &mut TranslatorVisitor<'_, '_, E>, insn: u64) -> Value {
    let texs = Encoding::decode(insn);
    let handle = v.ir.imm32((texs.cbuf_offset as u32) * 4);
    let zero = v.ir.imm32_f32(0.0);
    let reg_a = texs.src_reg_a;
    let reg_b = texs.src_reg_b;
    let mut info = TextureInstInfo::default();
    if texs.precision == PRECISION_F16 {
        info.set_relaxed_precision(true);
    }
    match texs.encoding {
        0 => {
            // 1D.LZ
            info.set_ty(TextureType::Color1D);
            let coords = v.f(reg_a);
            v.ir.image_sample_explicit_lod(handle, coords, zero, Value::Void, info)
        }
        1 => {
            // 2D
            info.set_ty(TextureType::Color2D);
            let coords = composite_2(v, reg_a, reg_b);
            v.ir.image_sample_implicit_lod(
                handle,
                coords,
                Value::Void,
                Value::Void,
                Value::Void,
                info,
            )
        }
        2 => {
            // 2D.LZ
            info.set_ty(TextureType::Color2D);
            let coords = composite_2(v, reg_a, reg_b);
            v.ir.image_sample_explicit_lod(handle, coords, zero, Value::Void, info)
        }
        3 => {
            // 2D.LL
            check_alignment(reg_a, 2);
            info.set_ty(TextureType::Color2D);
            let coords = composite_2(v, reg_a, reg_a.offset(1));
            let lod = v.f(reg_b);
            v.ir.image_sample_explicit_lod(handle, coords, lod, Value::Void, info)
        }
        4 => {
            // 2D.DC
            check_alignment(reg_a, 2);
            info.set_ty(TextureType::Color2D);
            info.set_is_depth(true);
            let coords = composite_2(v, reg_a, reg_a.offset(1));
            let dref = v.f(reg_b);
            v.ir.image_sample_dref_implicit_lod(
                handle,
                coords,
                dref,
                Value::Void,
                Value::Void,
                Value::Void,
                info,
            )
        }
        5 => {
            // 2D.LL.DC
            check_alignment(reg_a, 2);
            check_alignment(reg_b, 2);
            info.set_ty(TextureType::Color2D);
            info.set_is_depth(true);
            let coords = composite_2(v, reg_a, reg_a.offset(1));
            let dref = v.f(reg_b.offset(1));
            let lod = v.f(reg_b);
            v.ir.image_sample_dref_explicit_lod(handle, coords, dref, lod, Value::Void, info)
        }
        6 => {
            // 2D.LZ.DC
            check_alignment(reg_a, 2);
            info.set_ty(TextureType::Color2D);
            info.set_is_depth(true);
            let coords = composite_2(v, reg_a, reg_a.offset(1));
            let dref = v.f(reg_b);
            v.ir.image_sample_dref_explicit_lod(handle, coords, dref, zero, Value::Void, info)
        }
        7 => {
            // ARRAY_2D
            check_alignment(reg_a, 2);
            info.set_ty(TextureType::ColorArray2D);
            let x = v.f(reg_a.offset(1));
            let y = v.f(reg_b);
            let arr_raw = v.x(reg_a);
            let arr = read_array(v, arr_raw);
            let coords = v.ir.composite_construct_3(x, y, arr);
            v.ir.image_sample_implicit_lod(
                handle,
                coords,
                Value::Void,
                Value::Void,
                Value::Void,
                info,
            )
        }
        8 => {
            // ARRAY_2D.LZ
            check_alignment(reg_a, 2);
            info.set_ty(TextureType::ColorArray2D);
            let x = v.f(reg_a.offset(1));
            let y = v.f(reg_b);
            let arr_raw = v.x(reg_a);
            let arr = read_array(v, arr_raw);
            let coords = v.ir.composite_construct_3(x, y, arr);
            v.ir.image_sample_explicit_lod(handle, coords, zero, Value::Void, info)
        }
        9 => {
            // ARRAY_2D.LZ.DC
            check_alignment(reg_a, 2);
            check_alignment(reg_b, 2);
            info.set_ty(TextureType::ColorArray2D);
            info.set_is_depth(true);
            let x = v.f(reg_a.offset(1));
            let y = v.f(reg_b);
            let arr_raw = v.x(reg_a);
            let arr = read_array(v, arr_raw);
            let coords = v.ir.composite_construct_3(x, y, arr);
            let dref = v.f(reg_b.offset(1));
            v.ir.image_sample_dref_explicit_lod(handle, coords, dref, zero, Value::Void, info)
        }
        10 => {
            // 3D
            check_alignment(reg_a, 2);
            info.set_ty(TextureType::Color3D);
            let coords = composite_3(v, reg_a, reg_a.offset(1), reg_b);
            v.ir.image_sample_implicit_lod(
                handle,
                coords,
                Value::Void,
                Value::Void,
                Value::Void,
                info,
            )
        }
        11 => {
            // 3D.LZ
            check_alignment(reg_a, 2);
            info.set_ty(TextureType::Color3D);
            let coords = composite_3(v, reg_a, reg_a.offset(1), reg_b);
            v.ir.image_sample_explicit_lod(handle, coords, zero, Value::Void, info)
        }
        12 => {
            // CUBE
            check_alignment(reg_a, 2);
            info.set_ty(TextureType::ColorCube);
            let coords = composite_3(v, reg_a, reg_a.offset(1), reg_b);
            v.ir.image_sample_implicit_lod(
                handle,
                coords,
                Value::Void,
                Value::Void,
                Value::Void,
                info,
            )
        }
        13 => {
            // CUBE.LL
            check_alignment(reg_a, 2);
            check_alignment(reg_b, 2);
            info.set_ty(TextureType::ColorCube);
            let coords = composite_3(v, reg_a, reg_a.offset(1), reg_b);
            let lod = v.f(reg_b.offset(1));
            v.ir.image_sample_explicit_lod(handle, coords, lod, Value::Void, info)
        }
        other => throw_not_implemented(format!("Illegal encoding {other}")),
    }
}

fn swizzle(insn: u64) -> u32 {
    let texs = Encoding::decode(insn);
    let encoding = texs.swizzle as usize;
    if texs.dest_reg_b == Reg::RZ {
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
    let is_shadow = sample.ty(v.ir.arena) == Type::F32;
    if is_shadow {
        if component == 3 { v.ir.imm32_f32(1.0) } else { sample }
    } else {
        v.ir.composite_extract(sample, component)
    }
}

fn reg_store_component_32(insn: u64, index: usize) -> Reg {
    let texs = Encoding::decode(insn);
    match index {
        0 => texs.dest_reg_a,
        1 => {
            check_alignment(texs.dest_reg_a, 2);
            texs.dest_reg_a.offset(1)
        }
        2 => texs.dest_reg_b,
        3 => {
            check_alignment(texs.dest_reg_b, 2);
            texs.dest_reg_b.offset(1)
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
    let texs = Encoding::decode(insn);
    match store_index {
        1 => {
            let packed = pack(v, swizzled[0], zero);
            v.set_x(texs.dest_reg_a, packed);
        }
        2..=4 => {
            let packed_a = pack(v, swizzled[0], swizzled[1]);
            v.set_x(texs.dest_reg_a, packed_a);
            match store_index {
                2 => {}
                3 => {
                    let packed_b = pack(v, swizzled[2], zero);
                    v.set_x(texs.dest_reg_b, packed_b);
                }
                4 => {
                    let packed_b = pack(v, swizzled[2], swizzled[3]);
                    v.set_x(texs.dest_reg_b, packed_b);
                }
                _ => {}
            }
        }
        _ => {}
    }
}

#[allow(non_snake_case)]
impl<'a, 'b, E: Environment + ?Sized> TranslatorVisitor<'a, 'b, E> {
    pub fn TEXS(&mut self, insn: u64) {
        let sampled = sample(self, insn);
        if Encoding::decode(insn).precision == PRECISION_F32 {
            store_32(self, insn, sampled);
        } else {
            store_16(self, insn, sampled);
        }
    }
}
