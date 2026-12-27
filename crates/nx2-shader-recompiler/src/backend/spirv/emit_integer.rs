//! SPIR-V integer arithmetic, bitfield, and comparison emitters (ported from upstream `emit_spirv_integer.cpp`).

use crate::backend::sirit::Id;
use crate::backend::spirv::emit_context::EmitContext;
use crate::frontend::ir::{InstRef, IrArena, Opcode};

fn set_zero_flag(ctx: &mut EmitContext<'_>, arena: &mut IrArena, inst: InstRef, result: Id) {
    if let Some(zero) = arena.get_associated_pseudo_operation(inst, Opcode::GetZeroFromOp) {
        let u1 = ctx.u1;
        let zero_val = ctx.u32_zero_value;
        let def = ctx.op_i_equal(u1, result, zero_val);
        arena.inst_mut(zero).set_definition(def.value);
    }
}

fn set_sign_flag(ctx: &mut EmitContext<'_>, arena: &mut IrArena, inst: InstRef, result: Id) {
    if let Some(sign) = arena.get_associated_pseudo_operation(inst, Opcode::GetSignFromOp) {
        let u1 = ctx.u1;
        let zero_val = ctx.u32_zero_value;
        let def = ctx.op_s_less_than(u1, result, zero_val);
        arena.inst_mut(sign).set_definition(def.value);
    }
}

pub fn emit_iadd32(
    ctx: &mut EmitContext<'_>,
    arena: &mut IrArena,
    inst: InstRef,
    a: Id,
    b: Id,
) -> Id {
    let u32_1 = ctx.u32[1];
    let u1 = ctx.u1;
    let zero_val = ctx.u32_zero_value;
    let result =
        if let Some(carry) = arena.get_associated_pseudo_operation(inst, Opcode::GetCarryFromOp) {
            let carry_type = ctx.type_struct(&[u32_1, u32_1]);
            let carry_result = ctx.op_i_add_carry(carry_type, a, b);
            let res = ctx.op_composite_extract(u32_1, carry_result, &[0]);
            let carry_value = ctx.op_composite_extract(u32_1, carry_result, &[1]);
            let def = ctx.op_i_not_equal(u1, carry_value, zero_val);
            arena.inst_mut(carry).set_definition(def.value);
            res
        } else {
            ctx.op_i_add(u32_1, a, b)
        };
    set_zero_flag(ctx, arena, inst, result);
    set_sign_flag(ctx, arena, inst, result);
    if let Some(overflow) = arena.get_associated_pseudo_operation(inst, Opcode::GetOverflowFromOp) {
        let s32_max = ctx.const_u32(i32::MAX as u32);
        let is_positive = ctx.op_s_greater_than_equal(u1, a, zero_val);
        let sub_a = ctx.op_i_sub(u32_1, s32_max, a);
        let positive_test = ctx.op_s_greater_than(u1, b, sub_a);
        let negative_test = ctx.op_s_less_than_equal(u1, b, sub_a);
        let overflow_flag = ctx.op_select(u1, is_positive, positive_test, negative_test);
        arena.inst_mut(overflow).set_definition(overflow_flag.value);
    }
    result
}

pub fn emit_iadd64(ctx: &mut EmitContext<'_>, a: Id, b: Id) -> Id {
    let ty = ctx.u64_id;
    ctx.op_i_add(ty, a, b)
}

pub fn emit_isub32(ctx: &mut EmitContext<'_>, a: Id, b: Id) -> Id {
    let ty = ctx.u32[1];
    ctx.op_i_sub(ty, a, b)
}

pub fn emit_isub64(ctx: &mut EmitContext<'_>, a: Id, b: Id) -> Id {
    let ty = ctx.u64_id;
    ctx.op_i_sub(ty, a, b)
}

pub fn emit_imul32(ctx: &mut EmitContext<'_>, a: Id, b: Id) -> Id {
    let ty = ctx.u32[1];
    ctx.op_i_mul(ty, a, b)
}

pub fn emit_sdiv32(ctx: &mut EmitContext<'_>, a: Id, b: Id) -> Id {
    let ty = ctx.u32[1];
    ctx.op_s_div(ty, a, b)
}

pub fn emit_udiv32(ctx: &mut EmitContext<'_>, a: Id, b: Id) -> Id {
    let ty = ctx.u32[1];
    ctx.op_u_div(ty, a, b)
}

pub fn emit_ineg32(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    let ty = ctx.u32[1];
    ctx.op_s_negate(ty, value)
}

pub fn emit_ineg64(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    let ty = ctx.u64_id;
    ctx.op_s_negate(ty, value)
}

pub fn emit_iabs32(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    let ty = ctx.u32[1];
    ctx.op_s_abs(ty, value)
}

pub fn emit_iabs64(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    let ty = ctx.u64_id;
    ctx.op_s_abs(ty, value)
}

pub fn emit_shift_left_logical32(ctx: &mut EmitContext<'_>, base: Id, shift: Id) -> Id {
    let ty = ctx.u32[1];
    ctx.op_shift_left_logical(ty, base, shift)
}

pub fn emit_shift_left_logical64(ctx: &mut EmitContext<'_>, base: Id, shift: Id) -> Id {
    let ty = ctx.u64_id;
    ctx.op_shift_left_logical(ty, base, shift)
}

pub fn emit_shift_right_logical32(ctx: &mut EmitContext<'_>, base: Id, shift: Id) -> Id {
    let ty = ctx.u32[1];
    ctx.op_shift_right_logical(ty, base, shift)
}

pub fn emit_shift_right_logical64(ctx: &mut EmitContext<'_>, base: Id, shift: Id) -> Id {
    let ty = ctx.u64_id;
    ctx.op_shift_right_logical(ty, base, shift)
}

pub fn emit_shift_right_arithmetic32(ctx: &mut EmitContext<'_>, base: Id, shift: Id) -> Id {
    let ty = ctx.u32[1];
    ctx.op_shift_right_arithmetic(ty, base, shift)
}

pub fn emit_shift_right_arithmetic64(ctx: &mut EmitContext<'_>, base: Id, shift: Id) -> Id {
    let ty = ctx.u64_id;
    ctx.op_shift_right_arithmetic(ty, base, shift)
}

pub fn emit_bitwise_and32(
    ctx: &mut EmitContext<'_>,
    arena: &mut IrArena,
    inst: InstRef,
    a: Id,
    b: Id,
) -> Id {
    let ty = ctx.u32[1];
    let result = ctx.op_bitwise_and(ty, a, b);
    set_zero_flag(ctx, arena, inst, result);
    set_sign_flag(ctx, arena, inst, result);
    result
}

pub fn emit_bitwise_or32(
    ctx: &mut EmitContext<'_>,
    arena: &mut IrArena,
    inst: InstRef,
    a: Id,
    b: Id,
) -> Id {
    let ty = ctx.u32[1];
    let result = ctx.op_bitwise_or(ty, a, b);
    set_zero_flag(ctx, arena, inst, result);
    set_sign_flag(ctx, arena, inst, result);
    result
}

pub fn emit_bitwise_xor32(
    ctx: &mut EmitContext<'_>,
    arena: &mut IrArena,
    inst: InstRef,
    a: Id,
    b: Id,
) -> Id {
    let ty = ctx.u32[1];
    let result = ctx.op_bitwise_xor(ty, a, b);
    set_zero_flag(ctx, arena, inst, result);
    set_sign_flag(ctx, arena, inst, result);
    result
}

pub fn emit_bit_field_insert(
    ctx: &mut EmitContext<'_>,
    base: Id,
    insert: Id,
    offset: Id,
    count: Id,
) -> Id {
    let ty = ctx.u32[1];
    ctx.op_bit_field_insert(ty, base, insert, offset, count)
}

pub fn emit_bit_field_s_extract(
    ctx: &mut EmitContext<'_>,
    arena: &mut IrArena,
    inst: InstRef,
    base: Id,
    offset: Id,
    count: Id,
) -> Id {
    let ty = ctx.u32[1];
    let result = ctx.op_bit_field_s_extract(ty, base, offset, count);
    set_zero_flag(ctx, arena, inst, result);
    set_sign_flag(ctx, arena, inst, result);
    result
}

pub fn emit_bit_field_u_extract(
    ctx: &mut EmitContext<'_>,
    arena: &mut IrArena,
    inst: InstRef,
    base: Id,
    offset: Id,
    count: Id,
) -> Id {
    let ty = ctx.u32[1];
    let result = ctx.op_bit_field_u_extract(ty, base, offset, count);
    set_zero_flag(ctx, arena, inst, result);
    set_sign_flag(ctx, arena, inst, result);
    result
}

pub fn emit_bit_reverse32(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    let ty = ctx.u32[1];
    ctx.op_bit_reverse(ty, value)
}

pub fn emit_bit_count32(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    let ty = ctx.u32[1];
    ctx.op_bit_count(ty, value)
}

pub fn emit_bitwise_not32(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    let ty = ctx.u32[1];
    ctx.op_not(ty, value)
}

pub fn emit_find_s_msb32(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    let ty = ctx.u32[1];
    ctx.op_find_s_msb(ty, value)
}

pub fn emit_find_u_msb32(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    let ty = ctx.u32[1];
    ctx.op_find_u_msb(ty, value)
}

pub fn emit_smin32(ctx: &mut EmitContext<'_>, mut a: Id, mut b: Id) -> Id {
    let is_broken = ctx.profile.has_broken_signed_operations;
    let u32_1 = ctx.u32[1];
    if is_broken {
        let s32_1 = ctx.s32[1];
        a = ctx.op_bitcast(s32_1, a);
        b = ctx.op_bitcast(s32_1, b);
    }
    let result = ctx.op_s_min(u32_1, a, b);
    if is_broken { ctx.op_bitcast(u32_1, result) } else { result }
}

pub fn emit_umin32(ctx: &mut EmitContext<'_>, a: Id, b: Id) -> Id {
    let ty = ctx.u32[1];
    ctx.op_u_min(ty, a, b)
}

pub fn emit_smax32(ctx: &mut EmitContext<'_>, mut a: Id, mut b: Id) -> Id {
    let is_broken = ctx.profile.has_broken_signed_operations;
    let u32_1 = ctx.u32[1];
    if is_broken {
        let s32_1 = ctx.s32[1];
        a = ctx.op_bitcast(s32_1, a);
        b = ctx.op_bitcast(s32_1, b);
    }
    let result = ctx.op_s_max(u32_1, a, b);
    if is_broken { ctx.op_bitcast(u32_1, result) } else { result }
}

pub fn emit_umax32(ctx: &mut EmitContext<'_>, a: Id, b: Id) -> Id {
    let ty = ctx.u32[1];
    ctx.op_u_max(ty, a, b)
}

pub fn emit_sclamp32(
    ctx: &mut EmitContext<'_>,
    arena: &mut IrArena,
    inst: InstRef,
    mut value: Id,
    mut min: Id,
    mut max: Id,
) -> Id {
    let u32_1 = ctx.u32[1];
    let result = if ctx.profile.has_broken_signed_operations || ctx.profile.has_broken_spirv_clamp {
        let s32_1 = ctx.s32[1];
        value = ctx.op_bitcast(s32_1, value);
        min = ctx.op_bitcast(s32_1, min);
        max = ctx.op_bitcast(s32_1, max);
        let res = if ctx.profile.has_broken_spirv_clamp {
            let m = ctx.op_s_min(s32_1, value, max);
            ctx.op_s_max(s32_1, m, min)
        } else {
            ctx.op_s_clamp(s32_1, value, min, max)
        };
        ctx.op_bitcast(u32_1, res)
    } else {
        ctx.op_s_clamp(u32_1, value, min, max)
    };
    set_zero_flag(ctx, arena, inst, result);
    set_sign_flag(ctx, arena, inst, result);
    result
}

pub fn emit_uclamp32(
    ctx: &mut EmitContext<'_>,
    arena: &mut IrArena,
    inst: InstRef,
    value: Id,
    min: Id,
    max: Id,
) -> Id {
    let u32_1 = ctx.u32[1];
    let result = if ctx.profile.has_broken_spirv_clamp {
        let m = ctx.op_u_min(u32_1, value, max);
        ctx.op_u_max(u32_1, m, min)
    } else {
        ctx.op_u_clamp(u32_1, value, min, max)
    };
    set_zero_flag(ctx, arena, inst, result);
    set_sign_flag(ctx, arena, inst, result);
    result
}

pub fn emit_s_less_than(ctx: &mut EmitContext<'_>, lhs: Id, rhs: Id) -> Id {
    let u1 = ctx.u1;
    ctx.op_s_less_than(u1, lhs, rhs)
}

pub fn emit_u_less_than(ctx: &mut EmitContext<'_>, lhs: Id, rhs: Id) -> Id {
    let u1 = ctx.u1;
    ctx.op_u_less_than(u1, lhs, rhs)
}

pub fn emit_i_equal(ctx: &mut EmitContext<'_>, lhs: Id, rhs: Id) -> Id {
    let u1 = ctx.u1;
    ctx.op_i_equal(u1, lhs, rhs)
}

pub fn emit_s_less_than_equal(ctx: &mut EmitContext<'_>, lhs: Id, rhs: Id) -> Id {
    let u1 = ctx.u1;
    ctx.op_s_less_than_equal(u1, lhs, rhs)
}

pub fn emit_u_less_than_equal(ctx: &mut EmitContext<'_>, lhs: Id, rhs: Id) -> Id {
    let u1 = ctx.u1;
    ctx.op_u_less_than_equal(u1, lhs, rhs)
}

pub fn emit_s_greater_than(ctx: &mut EmitContext<'_>, lhs: Id, rhs: Id) -> Id {
    let u1 = ctx.u1;
    ctx.op_s_greater_than(u1, lhs, rhs)
}

pub fn emit_u_greater_than(ctx: &mut EmitContext<'_>, lhs: Id, rhs: Id) -> Id {
    let u1 = ctx.u1;
    ctx.op_u_greater_than(u1, lhs, rhs)
}

pub fn emit_i_not_equal(ctx: &mut EmitContext<'_>, lhs: Id, rhs: Id) -> Id {
    let u1 = ctx.u1;
    ctx.op_i_not_equal(u1, lhs, rhs)
}

pub fn emit_s_greater_than_equal(ctx: &mut EmitContext<'_>, lhs: Id, rhs: Id) -> Id {
    let u1 = ctx.u1;
    ctx.op_s_greater_than_equal(u1, lhs, rhs)
}

pub fn emit_u_greater_than_equal(ctx: &mut EmitContext<'_>, lhs: Id, rhs: Id) -> Id {
    let u1 = ctx.u1;
    ctx.op_u_greater_than_equal(u1, lhs, rhs)
}
