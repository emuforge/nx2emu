//! SPIR-V type conversion emitters (ported from upstream `emit_spirv_convert.cpp`).

use crate::backend::sirit::{Id, spv};
use crate::backend::spirv::emit_context::EmitContext;
use crate::frontend::ir::{FpRounding, InstRef, IrArena};

fn extract_u16(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    if ctx.profile.support_int16 {
        let ty = ctx.u16_id;
        ctx.op_u_convert(ty, value)
    } else {
        let ty = ctx.u32[1];
        let zero = ctx.u32_zero_value;
        let sixteen = ctx.const_u32(16);
        ctx.op_bit_field_u_extract(ty, value, zero, sixteen)
    }
}

fn extract_s16(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    if ctx.profile.support_int16 {
        let ty = ctx.s16_id;
        ctx.op_s_convert(ty, value)
    } else {
        let ty = ctx.u32[1];
        let zero = ctx.u32_zero_value;
        let sixteen = ctx.const_u32(16);
        ctx.op_bit_field_s_extract(ty, value, zero, sixteen)
    }
}

fn extract_u8(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    if ctx.profile.support_int8 {
        let ty = ctx.u8_id;
        ctx.op_u_convert(ty, value)
    } else {
        let ty = ctx.u32[1];
        let zero = ctx.u32_zero_value;
        let eight = ctx.const_u32(8);
        ctx.op_bit_field_u_extract(ty, value, zero, eight)
    }
}

fn extract_s8(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    if ctx.profile.support_int8 {
        let ty = ctx.s8_id;
        ctx.op_s_convert(ty, value)
    } else {
        let ty = ctx.u32[1];
        let zero = ctx.u32_zero_value;
        let eight = ctx.const_u32(8);
        ctx.op_bit_field_s_extract(ty, value, zero, eight)
    }
}

fn convert_to_half(ctx: &mut EmitContext<'_>, value: Id, rounding: FpRounding) -> Id {
    let f16_1 = ctx.f16[1];
    let f16_2 = ctx.f16[2];
    let f32_1 = ctx.f32[1];
    let u32_1 = ctx.u32[1];
    let u1 = ctx.u1;
    let half = ctx.op_f_convert(f16_1, value);
    if matches!(rounding, FpRounding::DontCare | FpRounding::RN) {
        return half;
    }
    let back = ctx.op_f_convert(f32_1, half);
    ctx.decorate(half, spv::Decoration::NoContraction, &[]);
    ctx.decorate(back, spv::Decoration::NoContraction, &[]);
    let zero_f16 = ctx.constant(f16_1, 0u16);
    let pair = ctx.op_composite_construct(f16_2, &[half, zero_f16]);
    let bits = ctx.op_bitcast(u32_1, pair);
    let one = ctx.const_u32(1);
    let smaller = ctx.op_i_sub(u32_1, bits, one);
    let corrected = if rounding == FpRounding::RZ {
        let abs_back = ctx.op_f_abs(f32_1, back);
        let abs_val = ctx.op_f_abs(f32_1, value);
        let away = ctx.op_f_ord_greater_than(u1, abs_back, abs_val);
        ctx.op_select(u32_1, away, smaller, bits)
    } else {
        let floor = rounding == FpRounding::RM;
        let adjust = if floor {
            ctx.op_f_ord_greater_than(u1, back, value)
        } else {
            ctx.op_f_ord_less_than(u1, back, value)
        };
        let f32_zero = ctx.f32_zero_value;
        let negative = ctx.op_f_ord_less_than(u1, value, f32_zero);
        let larger = ctx.op_i_add(u32_1, bits, one);
        let neighbor = if floor {
            ctx.op_select(u32_1, negative, larger, smaller)
        } else {
            ctx.op_select(u32_1, negative, smaller, larger)
        };
        ctx.op_select(u32_1, adjust, neighbor, bits)
    };
    let cast = ctx.op_bitcast(f16_2, corrected);
    ctx.op_composite_extract(f16_1, cast, &[0])
}

pub fn emit_convert_s16_f16(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    let u32_1 = ctx.u32[1];
    if ctx.profile.support_int16 {
        let u16_ty = ctx.u16_id;
        let conv = ctx.op_convert_f_to_s(u16_ty, value);
        ctx.op_s_convert(u32_1, conv)
    } else {
        let conv = ctx.op_convert_f_to_s(u32_1, value);
        extract_s16(ctx, conv)
    }
}

pub fn emit_convert_s16_f32(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    emit_convert_s16_f16(ctx, value)
}

pub fn emit_convert_s16_f64(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    emit_convert_s16_f16(ctx, value)
}

pub fn emit_convert_s32_f16(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    let u32_1 = ctx.u32[1];
    ctx.op_convert_f_to_s(u32_1, value)
}

pub fn emit_convert_s32_f32(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    let u32_1 = ctx.u32[1];
    if ctx.profile.has_broken_signed_operations {
        let s32_1 = ctx.s32[1];
        let conv = ctx.op_convert_f_to_s(s32_1, value);
        ctx.op_bitcast(u32_1, conv)
    } else {
        ctx.op_convert_f_to_s(u32_1, value)
    }
}

pub fn emit_convert_s32_f64(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    let u32_1 = ctx.u32[1];
    ctx.op_convert_f_to_s(u32_1, value)
}

pub fn emit_convert_s64_f16(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    let u64_ty = ctx.u64_id;
    ctx.op_convert_f_to_s(u64_ty, value)
}

pub fn emit_convert_s64_f32(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    let u64_ty = ctx.u64_id;
    ctx.op_convert_f_to_s(u64_ty, value)
}

pub fn emit_convert_s64_f64(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    let u64_ty = ctx.u64_id;
    ctx.op_convert_f_to_s(u64_ty, value)
}

pub fn emit_convert_u16_f16(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    let u32_1 = ctx.u32[1];
    if ctx.profile.support_int16 {
        let u16_ty = ctx.u16_id;
        let conv = ctx.op_convert_f_to_u(u16_ty, value);
        ctx.op_u_convert(u32_1, conv)
    } else {
        let conv = ctx.op_convert_f_to_u(u32_1, value);
        extract_u16(ctx, conv)
    }
}

pub fn emit_convert_u16_f32(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    emit_convert_u16_f16(ctx, value)
}

pub fn emit_convert_u16_f64(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    emit_convert_u16_f16(ctx, value)
}

pub fn emit_convert_u32_f16(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    let u32_1 = ctx.u32[1];
    ctx.op_convert_f_to_u(u32_1, value)
}

pub fn emit_convert_u32_f32(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    let u32_1 = ctx.u32[1];
    ctx.op_convert_f_to_u(u32_1, value)
}

pub fn emit_convert_u32_f64(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    let u32_1 = ctx.u32[1];
    ctx.op_convert_f_to_u(u32_1, value)
}

pub fn emit_convert_u64_f16(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    let u64_ty = ctx.u64_id;
    ctx.op_convert_f_to_u(u64_ty, value)
}

pub fn emit_convert_u64_f32(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    let u64_ty = ctx.u64_id;
    ctx.op_convert_f_to_u(u64_ty, value)
}

pub fn emit_convert_u64_f64(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    let u64_ty = ctx.u64_id;
    ctx.op_convert_f_to_u(u64_ty, value)
}

pub fn emit_convert_u64_u32(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    let u64_ty = ctx.u64_id;
    ctx.op_u_convert(u64_ty, value)
}

pub fn emit_convert_u32_u64(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    let u32_1 = ctx.u32[1];
    ctx.op_u_convert(u32_1, value)
}

pub fn emit_convert_f16_f32(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    inst: InstRef,
    value: Id,
) -> Id {
    let rounding = arena.inst(inst).fp_control().rounding;
    let result = convert_to_half(ctx, value, rounding);
    if cfg!(target_os = "android") {
        result
    } else {
        let u1 = ctx.u1;
        let f16_1 = ctx.f16[1];
        let is_nan = ctx.op_is_nan(u1, result);
        let zero = ctx.constant(f16_1, 0u16);
        ctx.op_select(f16_1, is_nan, zero, result)
    }
}

pub fn emit_convert_f32_f16(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    let f32_1 = ctx.f32[1];
    ctx.op_f_convert(f32_1, value)
}

pub fn emit_convert_f32_f64(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    let f32_1 = ctx.f32[1];
    ctx.op_f_convert(f32_1, value)
}

pub fn emit_convert_f64_f32(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    let f64_1 = ctx.f64[1];
    ctx.op_f_convert(f64_1, value)
}

pub fn emit_convert_f16_s8(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    let f16_1 = ctx.f16[1];
    let ext = extract_s8(ctx, value);
    ctx.op_convert_s_to_f(f16_1, ext)
}

pub fn emit_convert_f16_s16(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    let f16_1 = ctx.f16[1];
    let ext = extract_s16(ctx, value);
    ctx.op_convert_s_to_f(f16_1, ext)
}

pub fn emit_convert_f16_s32(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    let f16_1 = ctx.f16[1];
    ctx.op_convert_s_to_f(f16_1, value)
}

pub fn emit_convert_f16_s64(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    let f16_1 = ctx.f16[1];
    ctx.op_convert_s_to_f(f16_1, value)
}

pub fn emit_convert_f16_u8(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    let f16_1 = ctx.f16[1];
    let ext = extract_u8(ctx, value);
    ctx.op_convert_u_to_f(f16_1, ext)
}

pub fn emit_convert_f16_u16(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    let f16_1 = ctx.f16[1];
    let ext = extract_u16(ctx, value);
    ctx.op_convert_u_to_f(f16_1, ext)
}

pub fn emit_convert_f16_u32(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    let f16_1 = ctx.f16[1];
    ctx.op_convert_u_to_f(f16_1, value)
}

pub fn emit_convert_f16_u64(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    let f16_1 = ctx.f16[1];
    ctx.op_convert_u_to_f(f16_1, value)
}

pub fn emit_convert_f32_s8(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    let f32_1 = ctx.f32[1];
    let ext = extract_s8(ctx, value);
    ctx.op_convert_s_to_f(f32_1, ext)
}

pub fn emit_convert_f32_s16(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    let f32_1 = ctx.f32[1];
    let ext = extract_s16(ctx, value);
    ctx.op_convert_s_to_f(f32_1, ext)
}

pub fn emit_convert_f32_s32(ctx: &mut EmitContext<'_>, mut value: Id) -> Id {
    if ctx.profile.has_broken_signed_operations {
        let s32_1 = ctx.s32[1];
        value = ctx.op_bitcast(s32_1, value);
    }
    let f32_1 = ctx.f32[1];
    ctx.op_convert_s_to_f(f32_1, value)
}

pub fn emit_convert_f32_s64(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    let f32_1 = ctx.f32[1];
    ctx.op_convert_s_to_f(f32_1, value)
}

pub fn emit_convert_f32_u8(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    let f32_1 = ctx.f32[1];
    let ext = extract_u8(ctx, value);
    ctx.op_convert_u_to_f(f32_1, ext)
}

pub fn emit_convert_f32_u16(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    let f32_1 = ctx.f32[1];
    let ext = extract_u16(ctx, value);
    ctx.op_convert_u_to_f(f32_1, ext)
}

pub fn emit_convert_f32_u32(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    let f32_1 = ctx.f32[1];
    ctx.op_convert_u_to_f(f32_1, value)
}

pub fn emit_convert_f32_u64(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    let f32_1 = ctx.f32[1];
    ctx.op_convert_u_to_f(f32_1, value)
}

pub fn emit_convert_f64_s8(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    let f64_1 = ctx.f64[1];
    let ext = extract_s8(ctx, value);
    ctx.op_convert_s_to_f(f64_1, ext)
}

pub fn emit_convert_f64_s16(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    let f64_1 = ctx.f64[1];
    let ext = extract_s16(ctx, value);
    ctx.op_convert_s_to_f(f64_1, ext)
}

pub fn emit_convert_f64_s32(ctx: &mut EmitContext<'_>, mut value: Id) -> Id {
    if ctx.profile.has_broken_signed_operations {
        let s32_1 = ctx.s32[1];
        value = ctx.op_bitcast(s32_1, value);
    }
    let f64_1 = ctx.f64[1];
    ctx.op_convert_s_to_f(f64_1, value)
}

pub fn emit_convert_f64_s64(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    let f64_1 = ctx.f64[1];
    ctx.op_convert_s_to_f(f64_1, value)
}

pub fn emit_convert_f64_u8(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    let f64_1 = ctx.f64[1];
    let ext = extract_u8(ctx, value);
    ctx.op_convert_u_to_f(f64_1, ext)
}

pub fn emit_convert_f64_u16(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    let f64_1 = ctx.f64[1];
    let ext = extract_u16(ctx, value);
    ctx.op_convert_u_to_f(f64_1, ext)
}

pub fn emit_convert_f64_u32(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    let f64_1 = ctx.f64[1];
    ctx.op_convert_u_to_f(f64_1, value)
}

pub fn emit_convert_f64_u64(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    let f64_1 = ctx.f64[1];
    ctx.op_convert_u_to_f(f64_1, value)
}

pub fn emit_convert_u16_u32(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    if ctx.profile.support_int16 {
        let u16_ty = ctx.u16_id;
        ctx.op_u_convert(u16_ty, value)
    } else {
        let u32_1 = ctx.u32[1];
        let zero = ctx.u32_zero_value;
        let sixteen = ctx.const_u32(16);
        ctx.op_bit_field_u_extract(u32_1, value, zero, sixteen)
    }
}

pub fn emit_convert_u32_u16(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    if ctx.profile.support_int16 {
        let u32_1 = ctx.u32[1];
        ctx.op_u_convert(u32_1, value)
    } else {
        extract_u16(ctx, value)
    }
}

pub fn emit_convert_u8_u32(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    if ctx.profile.support_int8 {
        let u8_ty = ctx.u8_id;
        ctx.op_u_convert(u8_ty, value)
    } else {
        extract_u8(ctx, value)
    }
}

pub fn emit_convert_u32_u8(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    let u32_1 = ctx.u32[1];
    if ctx.profile.support_int8 {
        ctx.op_u_convert(u32_1, value)
    } else {
        let zero = ctx.u32_zero_value;
        let eight = ctx.const_u32(8);
        ctx.op_bit_field_u_extract(u32_1, value, zero, eight)
    }
}

pub fn emit_convert_s32_s8(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    let u32_1 = ctx.u32[1];
    if ctx.profile.support_int8 {
        ctx.op_s_convert(u32_1, value)
    } else {
        let zero = ctx.u32_zero_value;
        let eight = ctx.const_u32(8);
        ctx.op_bit_field_s_extract(u32_1, value, zero, eight)
    }
}

pub fn emit_convert_s32_s16(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    let u32_1 = ctx.u32[1];
    if ctx.profile.support_int16 {
        ctx.op_s_convert(u32_1, value)
    } else {
        let zero = ctx.u32_zero_value;
        let sixteen = ctx.const_u32(16);
        ctx.op_bit_field_s_extract(u32_1, value, zero, sixteen)
    }
}
