//! SPIR-V floating-point emitters (ported from upstream `emit_spirv_floating_point.cpp`).

use crate::backend::sirit::{Id, Module, spv};
use crate::backend::spirv::emit_context::EmitContext;
use crate::frontend::ir::{InstRef, IrArena};

fn decorate(ctx: &mut EmitContext<'_>, arena: &IrArena, inst: InstRef, op: Id) -> Id {
    if arena.inst(inst).fp_control().no_contraction {
        ctx.decorate(op, spv::Decoration::NoContraction, &[]);
    }
    op
}

fn clamp(ctx: &mut EmitContext<'_>, ty: Id, value: Id, min_val: Id, max_val: Id) -> Id {
    let maxed = ctx.op_n_max(ty, value, min_val);
    ctx.op_n_min(ty, maxed, max_val)
}

fn fp_ord_not_equal(ctx: &mut EmitContext<'_>, lhs: Id, rhs: Id) -> Id {
    let u1 = ctx.u1;
    if ctx.profile.ignore_nan_fp_comparisons {
        let comp = ctx.op_f_ord_equal(u1, lhs, rhs);
        let lhs_nan = ctx.op_is_nan(u1, lhs);
        let lhs_not_nan = ctx.op_logical_not(u1, lhs_nan);
        let rhs_nan = ctx.op_is_nan(u1, rhs);
        let rhs_not_nan = ctx.op_logical_not(u1, rhs_nan);
        let both = ctx.op_logical_and(u1, comp, lhs_not_nan);
        ctx.op_logical_and(u1, both, rhs_not_nan)
    } else {
        ctx.op_f_ord_not_equal(u1, lhs, rhs)
    }
}

fn fp_unord_compare(
    comp_fn: fn(&mut Module, Id, Id, Id) -> Id,
    ctx: &mut EmitContext<'_>,
    lhs: Id,
    rhs: Id,
) -> Id {
    let u1 = ctx.u1;
    if ctx.profile.ignore_nan_fp_comparisons {
        let lhs_nan = ctx.op_is_nan(u1, lhs);
        let rhs_nan = ctx.op_is_nan(u1, rhs);
        let comp = comp_fn(&mut ctx.module, u1, lhs, rhs);
        let or1 = ctx.op_logical_or(u1, comp, lhs_nan);
        ctx.op_logical_or(u1, or1, rhs_nan)
    } else {
        comp_fn(&mut ctx.module, u1, lhs, rhs)
    }
}

pub fn emit_fp_abs16(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    let ty = ctx.f16[1];
    ctx.op_f_abs(ty, value)
}

pub fn emit_fp_abs32(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    let ty = ctx.f32[1];
    ctx.op_f_abs(ty, value)
}

pub fn emit_fp_abs64(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    let ty = ctx.f64[1];
    ctx.op_f_abs(ty, value)
}

pub fn emit_fp_add16(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    inst: InstRef,
    a: Id,
    b: Id,
) -> Id {
    let ty = ctx.f16[1];
    let op = ctx.op_f_add(ty, a, b);
    decorate(ctx, arena, inst, op)
}

pub fn emit_fp_add32(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    inst: InstRef,
    a: Id,
    b: Id,
) -> Id {
    let ty = ctx.f32[1];
    let op = ctx.op_f_add(ty, a, b);
    decorate(ctx, arena, inst, op)
}

pub fn emit_fp_add64(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    inst: InstRef,
    a: Id,
    b: Id,
) -> Id {
    let ty = ctx.f64[1];
    let op = ctx.op_f_add(ty, a, b);
    decorate(ctx, arena, inst, op)
}

pub fn emit_fp_fma16(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    inst: InstRef,
    a: Id,
    b: Id,
    c: Id,
) -> Id {
    let ty = ctx.f16[1];
    let op = ctx.op_fma(ty, a, b, c);
    decorate(ctx, arena, inst, op)
}

pub fn emit_fp_fma32(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    inst: InstRef,
    a: Id,
    b: Id,
    c: Id,
) -> Id {
    let ty = ctx.f32[1];
    let op = ctx.op_fma(ty, a, b, c);
    decorate(ctx, arena, inst, op)
}

pub fn emit_fp_fma64(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    inst: InstRef,
    a: Id,
    b: Id,
    c: Id,
) -> Id {
    let ty = ctx.f64[1];
    let op = ctx.op_fma(ty, a, b, c);
    decorate(ctx, arena, inst, op)
}

pub fn emit_fp_max32(ctx: &mut EmitContext<'_>, a: Id, b: Id) -> Id {
    let ty = ctx.f32[1];
    ctx.op_n_max(ty, a, b)
}

pub fn emit_fp_max64(ctx: &mut EmitContext<'_>, a: Id, b: Id) -> Id {
    let ty = ctx.f64[1];
    ctx.op_n_max(ty, a, b)
}

pub fn emit_fp_min32(ctx: &mut EmitContext<'_>, a: Id, b: Id) -> Id {
    let ty = ctx.f32[1];
    ctx.op_n_min(ty, a, b)
}

pub fn emit_fp_min64(ctx: &mut EmitContext<'_>, a: Id, b: Id) -> Id {
    let ty = ctx.f64[1];
    ctx.op_n_min(ty, a, b)
}

pub fn emit_fp_mul16(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    inst: InstRef,
    a: Id,
    b: Id,
) -> Id {
    let ty = ctx.f16[1];
    let op = ctx.op_f_mul(ty, a, b);
    decorate(ctx, arena, inst, op)
}

pub fn emit_fp_mul32(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    inst: InstRef,
    a: Id,
    b: Id,
) -> Id {
    let ty = ctx.f32[1];
    let op = ctx.op_f_mul(ty, a, b);
    decorate(ctx, arena, inst, op)
}

pub fn emit_fp_mul64(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    inst: InstRef,
    a: Id,
    b: Id,
) -> Id {
    let ty = ctx.f64[1];
    let op = ctx.op_f_mul(ty, a, b);
    decorate(ctx, arena, inst, op)
}

pub fn emit_fp_neg16(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    let ty = ctx.f16[1];
    ctx.op_f_negate(ty, value)
}

pub fn emit_fp_neg32(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    let ty = ctx.f32[1];
    ctx.op_f_negate(ty, value)
}

pub fn emit_fp_neg64(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    let ty = ctx.f64[1];
    ctx.op_f_negate(ty, value)
}

pub fn emit_fp_sin(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    let ty = ctx.f32[1];
    ctx.op_sin(ty, value)
}

pub fn emit_fp_cos(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    let ty = ctx.f32[1];
    ctx.op_cos(ty, value)
}

pub fn emit_fp_exp2(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    let ty = ctx.f32[1];
    ctx.op_exp2(ty, value)
}

pub fn emit_fp_tanh(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    // MUFU.TANH (native programs). A series near zero avoids cancellation of
    // (1 - e^-2x) / (1 + e^-2x); tiny inputs (subnormals included) return themselves.
    let f32_ty = ctx.f32[1];
    let u32_ty = ctx.u32[1];
    let u1 = ctx.u1;
    let bits = ctx.op_bitcast(u32_ty, value);
    let abs_mask = ctx.const_u32(0x7fff_ffff);
    let absolute_bits = ctx.op_bitwise_and(u32_ty, bits, abs_mask);
    let absolute = ctx.op_bitcast(f32_ty, absolute_bits);
    let square = ctx.op_f_mul(f32_ty, absolute, absolute);
    let c_fifth_1 = ctx.const_f32(-17.0 / 315.0);
    let c_fifth_0 = ctx.const_f32(2.0 / 15.0);
    let sq_fifth = ctx.op_f_mul(f32_ty, square, c_fifth_1);
    let fifth = ctx.op_f_add(f32_ty, c_fifth_0, sq_fifth);
    let c_third = ctx.const_f32(-1.0 / 3.0);
    let sq_third = ctx.op_f_mul(f32_ty, square, fifth);
    let third = ctx.op_f_add(f32_ty, c_third, sq_third);
    let cube = ctx.op_f_mul(f32_ty, absolute, square);
    let cube_third = ctx.op_f_mul(f32_ty, cube, third);
    let polynomial = ctx.op_f_add(f32_ty, absolute, cube_third);
    let exp_scale = ctx.const_f32(-2.885_39);
    let exp_arg = ctx.op_f_mul(f32_ty, absolute, exp_scale);
    let exponential = ctx.op_exp2(f32_ty, exp_arg);
    let one = ctx.const_f32(1.0);
    let num = ctx.op_f_sub(f32_ty, one, exponential);
    let den = ctx.op_f_add(f32_ty, one, exponential);
    let magnitude = ctx.op_f_div(f32_ty, num, den);
    let small_lim = ctx.const_u32(0x3d80_0000);
    let small = ctx.op_u_less_than(u1, absolute_bits, small_lim);
    let selected_f = ctx.op_select(f32_ty, small, polynomial, magnitude);
    let selected = ctx.op_bitcast(u32_ty, selected_f);
    let tiny_lim = ctx.const_u32(0x3980_0000);
    let tiny = ctx.op_u_less_than(u1, absolute_bits, tiny_lim);
    let preserved = ctx.op_select(u32_ty, tiny, absolute_bits, selected);
    let sign_mask = ctx.const_u32(0x8000_0000);
    let sign = ctx.op_bitwise_and(u32_ty, bits, sign_mask);
    let combined = ctx.op_bitwise_or(u32_ty, preserved, sign);
    ctx.op_bitcast(f32_ty, combined)
}

pub fn emit_fp_log2(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    let ty = ctx.f32[1];
    ctx.op_log2(ty, value)
}

pub fn emit_fp_recip32(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    let ty = ctx.f32[1];
    let one = ctx.const_f32(1.0);
    ctx.op_f_div(ty, one, value)
}

pub fn emit_fp_recip64(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    let ty = ctx.f64[1];
    let one = ctx.constant(ty, 1.0_f64);
    ctx.op_f_div(ty, one, value)
}

pub fn emit_fp_recip_sqrt32(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    let ty = ctx.f32[1];
    ctx.op_inverse_sqrt(ty, value)
}

pub fn emit_fp_recip_sqrt64(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    let ty = ctx.f64[1];
    ctx.op_inverse_sqrt(ty, value)
}

pub fn emit_fp_sqrt(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    let ty = ctx.f32[1];
    ctx.op_sqrt(ty, value)
}

pub fn emit_fp_saturate16(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    let ty = ctx.f16[1];
    let zero = ctx.constant(ty, 0u16);
    let one = ctx.constant(ty, 0x3c00u16);
    clamp(ctx, ty, value, zero, one)
}

pub fn emit_fp_saturate32(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    let ty = ctx.f32[1];
    let zero = ctx.const_f32(0.0);
    let one = ctx.const_f32(1.0);
    clamp(ctx, ty, value, zero, one)
}

pub fn emit_fp_saturate64(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    let ty = ctx.f64[1];
    let zero = ctx.constant(ty, 0.0_f64);
    let one = ctx.constant(ty, 1.0_f64);
    clamp(ctx, ty, value, zero, one)
}

pub fn emit_fp_clamp16(ctx: &mut EmitContext<'_>, value: Id, min_val: Id, max_val: Id) -> Id {
    let ty = ctx.f16[1];
    clamp(ctx, ty, value, min_val, max_val)
}

pub fn emit_fp_clamp32(ctx: &mut EmitContext<'_>, value: Id, min_val: Id, max_val: Id) -> Id {
    let ty = ctx.f32[1];
    clamp(ctx, ty, value, min_val, max_val)
}

pub fn emit_fp_clamp64(ctx: &mut EmitContext<'_>, value: Id, min_val: Id, max_val: Id) -> Id {
    let ty = ctx.f64[1];
    clamp(ctx, ty, value, min_val, max_val)
}

pub fn emit_fp_round_even16(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    let ty = ctx.f16[1];
    ctx.op_round_even(ty, value)
}

pub fn emit_fp_round_even32(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    let ty = ctx.f32[1];
    ctx.op_round_even(ty, value)
}

pub fn emit_fp_round_even64(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    let ty = ctx.f64[1];
    ctx.op_round_even(ty, value)
}

pub fn emit_fp_floor16(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    let ty = ctx.f16[1];
    ctx.op_floor(ty, value)
}

pub fn emit_fp_floor32(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    let ty = ctx.f32[1];
    ctx.op_floor(ty, value)
}

pub fn emit_fp_floor64(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    let ty = ctx.f64[1];
    ctx.op_floor(ty, value)
}

pub fn emit_fp_ceil16(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    let ty = ctx.f16[1];
    ctx.op_ceil(ty, value)
}

pub fn emit_fp_ceil32(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    let ty = ctx.f32[1];
    ctx.op_ceil(ty, value)
}

pub fn emit_fp_ceil64(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    let ty = ctx.f64[1];
    ctx.op_ceil(ty, value)
}

pub fn emit_fp_trunc16(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    let ty = ctx.f16[1];
    ctx.op_trunc(ty, value)
}

pub fn emit_fp_trunc32(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    let ty = ctx.f32[1];
    ctx.op_trunc(ty, value)
}

pub fn emit_fp_trunc64(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    let ty = ctx.f64[1];
    ctx.op_trunc(ty, value)
}

pub fn emit_fp_ord_equal(ctx: &mut EmitContext<'_>, lhs: Id, rhs: Id) -> Id {
    let u1 = ctx.u1;
    ctx.op_f_ord_equal(u1, lhs, rhs)
}

pub fn emit_fp_unord_equal(ctx: &mut EmitContext<'_>, lhs: Id, rhs: Id) -> Id {
    fp_unord_compare(Module::op_f_unord_equal, ctx, lhs, rhs)
}

pub fn emit_fp_ord_not_equal(ctx: &mut EmitContext<'_>, lhs: Id, rhs: Id) -> Id {
    fp_ord_not_equal(ctx, lhs, rhs)
}

pub fn emit_fp_unord_not_equal(ctx: &mut EmitContext<'_>, lhs: Id, rhs: Id) -> Id {
    let u1 = ctx.u1;
    ctx.op_f_unord_not_equal(u1, lhs, rhs)
}

pub fn emit_fp_ord_less_than(ctx: &mut EmitContext<'_>, lhs: Id, rhs: Id) -> Id {
    let u1 = ctx.u1;
    ctx.op_f_ord_less_than(u1, lhs, rhs)
}

pub fn emit_fp_unord_less_than(ctx: &mut EmitContext<'_>, lhs: Id, rhs: Id) -> Id {
    fp_unord_compare(Module::op_f_unord_less_than, ctx, lhs, rhs)
}

pub fn emit_fp_ord_greater_than(ctx: &mut EmitContext<'_>, lhs: Id, rhs: Id) -> Id {
    let u1 = ctx.u1;
    ctx.op_f_ord_greater_than(u1, lhs, rhs)
}

pub fn emit_fp_unord_greater_than(ctx: &mut EmitContext<'_>, lhs: Id, rhs: Id) -> Id {
    fp_unord_compare(Module::op_f_unord_greater_than, ctx, lhs, rhs)
}

pub fn emit_fp_ord_less_than_equal(ctx: &mut EmitContext<'_>, lhs: Id, rhs: Id) -> Id {
    let u1 = ctx.u1;
    ctx.op_f_ord_less_than_equal(u1, lhs, rhs)
}

pub fn emit_fp_unord_less_than_equal(ctx: &mut EmitContext<'_>, lhs: Id, rhs: Id) -> Id {
    fp_unord_compare(Module::op_f_unord_less_than_equal, ctx, lhs, rhs)
}

pub fn emit_fp_ord_greater_than_equal(ctx: &mut EmitContext<'_>, lhs: Id, rhs: Id) -> Id {
    let u1 = ctx.u1;
    ctx.op_f_ord_greater_than_equal(u1, lhs, rhs)
}

pub fn emit_fp_unord_greater_than_equal(ctx: &mut EmitContext<'_>, lhs: Id, rhs: Id) -> Id {
    fp_unord_compare(Module::op_f_unord_greater_than_equal, ctx, lhs, rhs)
}

pub fn emit_fp_is_nan(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    let u1 = ctx.u1;
    ctx.op_is_nan(u1, value)
}
