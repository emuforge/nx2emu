//! SPIR-V subgroup/warp, quad, swizzle-add, and derivative emitters (ported from upstream `emit_spirv_warp.cpp`).

use crate::backend::sirit::{Id, spv};
use crate::backend::spirv::emit_context::EmitContext;
use crate::frontend::ir::{InstRef, IrArena, Opcode};
use crate::stage::Stage;

fn subgroup_scope(ctx: &mut EmitContext<'_>) -> Id {
    ctx.const_u32(spv::Scope::Subgroup as u32)
}

fn stage_supports_subgroups(ctx: &EmitContext<'_>) -> bool {
    ctx.supports_subgroups()
}

fn get_thread_id(ctx: &mut EmitContext<'_>) -> Id {
    if !stage_supports_subgroups(ctx) {
        return ctx.u32_zero_value;
    }
    let u32_1 = ctx.u32[1];
    let var = ctx.subgroup_local_invocation_id;
    ctx.op_load(u32_1, var, &[])
}

fn warp_extract(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    let thread_id = get_thread_id(ctx);
    let u32_1 = ctx.u32[1];
    let u1 = ctx.u1;
    let five = ctx.const_u32(5);
    let local_index = ctx.op_shift_right_arithmetic(u32_1, thread_id, five);
    if ctx.profile.has_broken_spirv_subgroup_mask_vector_extract_dynamic {
        let zero = ctx.const_u32(0);
        let mut sel = [Id::INVALID; 4];
        for (i, slot) in sel.iter_mut().enumerate() {
            let ci = ctx.const_u32(i as u32);
            let eq = ctx.op_i_equal(u1, local_index, ci);
            let ext = ctx.op_composite_extract(u32_1, value, &[i as u32]);
            *slot = ctx.op_select(u32_1, eq, ext, zero);
        }
        let or01 = ctx.op_bitwise_or(u32_1, sel[0], sel[1]);
        let or23 = ctx.op_bitwise_or(u32_1, sel[2], sel[3]);
        ctx.op_bitwise_or(u32_1, or01, or23)
    } else {
        ctx.op_vector_extract_dynamic(u32_1, value, local_index)
    }
}

fn load_mask(ctx: &mut EmitContext<'_>, mask: Id) -> Id {
    let u32_4 = ctx.u32[4];
    let value = ctx.op_load(u32_4, mask, &[]);
    if !ctx.profile.warp_size_potentially_larger_than_guest {
        let u32_1 = ctx.u32[1];
        return ctx.op_composite_extract(u32_1, value, &[0]);
    }
    warp_extract(ctx, value)
}

fn set_in_bounds_flag(arena: &mut IrArena, inst: InstRef, result: Id) {
    if let Some(in_bounds) = arena.get_associated_pseudo_operation(inst, Opcode::GetInBoundsFromOp)
    {
        arena.inst_mut(in_bounds).set_definition(result.value);
    }
}

fn compute_min_thread_id(ctx: &mut EmitContext<'_>, thread_id: Id, seg_mask: Id) -> Id {
    let u32_1 = ctx.u32[1];
    ctx.op_bitwise_and(u32_1, thread_id, seg_mask)
}

fn compute_max_thread_id(
    ctx: &mut EmitContext<'_>,
    min_thread_id: Id,
    clamp: Id,
    not_seg_mask: Id,
) -> Id {
    let u32_1 = ctx.u32[1];
    let masked = ctx.op_bitwise_and(u32_1, clamp, not_seg_mask);
    ctx.op_bitwise_or(u32_1, min_thread_id, masked)
}

fn get_max_thread_id(
    ctx: &mut EmitContext<'_>,
    thread_id: Id,
    clamp: Id,
    segmentation_mask: Id,
) -> Id {
    let u32_1 = ctx.u32[1];
    let not_seg_mask = ctx.op_not(u32_1, segmentation_mask);
    let min_thread_id = compute_min_thread_id(ctx, thread_id, segmentation_mask);
    compute_max_thread_id(ctx, min_thread_id, clamp, not_seg_mask)
}

fn host_thread_id(ctx: &mut EmitContext<'_>, thread_id: Id) -> Id {
    if !ctx.profile.warp_size_potentially_larger_than_guest {
        return thread_id;
    }
    let u32_1 = ctx.u32[1];
    let tid = get_thread_id(ctx);
    let five = ctx.const_u32(5);
    let partition_idx = ctx.op_shift_right_logical(u32_1, tid, five);
    let partition_base = ctx.op_shift_left_logical(u32_1, partition_idx, five);
    ctx.op_i_add(u32_1, thread_id, partition_base)
}

fn guest_lane(ctx: &mut EmitContext<'_>, index: Id) -> Id {
    let u32_1 = ctx.u32[1];
    let mask = ctx.const_u32(31);
    ctx.op_bitwise_and(u32_1, index, mask)
}

fn use_shuffle_fallback(ctx: &EmitContext<'_>) -> bool {
    ctx.profile.has_broken_spirv_subgroup_shuffle
        || (ctx.profile.has_broken_spirv_fragment_shuffle && ctx.stage == Stage::Fragment)
}

fn shuffle_absolute(ctx: &mut EmitContext<'_>, value: Id, src_thread_id: Id) -> Id {
    let u32_1 = ctx.u32[1];
    let scope = subgroup_scope(ctx);
    if !use_shuffle_fallback(ctx) {
        return ctx.op_group_non_uniform_shuffle(u32_1, scope, value, src_thread_id);
    }
    let u1 = ctx.u1;
    let mut result = ctx.u32_zero_value;
    let max_sg = ctx.profile.max_subgroup_size;
    for lane in 0..max_sg {
        let lane_c = ctx.const_u32(lane);
        let read = ctx.op_group_non_uniform_broadcast(u32_1, scope, value, lane_c);
        let matches = ctx.op_i_equal(u1, src_thread_id, lane_c);
        result = ctx.op_select(u32_1, matches, read, result);
    }
    result
}

fn shuffle_relative(
    ctx: &mut EmitContext<'_>,
    value: Id,
    delta: Id,
    src_thread_id: Id,
    is_up: bool,
) -> Id {
    if !ctx.profile.support_shuffle_relative || use_shuffle_fallback(ctx) {
        let host_tid = host_thread_id(ctx, src_thread_id);
        return shuffle_absolute(ctx, value, host_tid);
    }
    let u32_1 = ctx.u32[1];
    let scope = subgroup_scope(ctx);
    if is_up {
        ctx.op_group_non_uniform_shuffle_up(u32_1, scope, value, delta)
    } else {
        ctx.op_group_non_uniform_shuffle_down(u32_1, scope, value, delta)
    }
}

fn broadcast_lane(ctx: &mut EmitContext<'_>, value: Id, lane: u32) -> Id {
    let u32_1 = ctx.u32[1];
    let scope = subgroup_scope(ctx);
    let lane_c = ctx.const_u32(lane);
    let mut result = ctx.op_group_non_uniform_broadcast(u32_1, scope, value, lane_c);
    if !ctx.profile.warp_size_potentially_larger_than_guest {
        return result;
    }
    let u1 = ctx.u1;
    let tid = get_thread_id(ctx);
    let five = ctx.const_u32(5);
    let partition_idx = ctx.op_shift_right_logical(u32_1, tid, five);
    let max_sg = ctx.profile.max_subgroup_size;
    let mut base = 32u32;
    while base < max_sg {
        let target = ctx.const_u32(base + lane);
        let read = ctx.op_group_non_uniform_broadcast(u32_1, scope, value, target);
        let part_c = ctx.const_u32(base >> 5);
        let matches = ctx.op_i_equal(u1, partition_idx, part_c);
        result = ctx.op_select(u32_1, matches, read, result);
        base += 32;
    }
    result
}

pub fn emit_lane_id(ctx: &mut EmitContext<'_>) -> Id {
    let id = get_thread_id(ctx);
    if !ctx.profile.warp_size_potentially_larger_than_guest {
        return id;
    }
    let u32_1 = ctx.u32[1];
    let mask = ctx.const_u32(31);
    ctx.op_bitwise_and(u32_1, id, mask)
}

pub fn emit_vote_all(ctx: &mut EmitContext<'_>, pred: Id) -> Id {
    if !stage_supports_subgroups(ctx) {
        return pred;
    }
    let u1 = ctx.u1;
    let scope = subgroup_scope(ctx);
    if !ctx.profile.warp_size_potentially_larger_than_guest {
        return ctx.op_group_non_uniform_all(u1, scope, pred);
    }
    let u32_1 = ctx.u32[1];
    let u32_4 = ctx.u32[4];
    let true_val = ctx.true_value;
    let mask_ballot = ctx.op_group_non_uniform_ballot(u32_4, scope, true_val);
    let active_mask = warp_extract(ctx, mask_ballot);
    let pred_ballot = ctx.op_group_non_uniform_ballot(u32_4, scope, pred);
    let ballot = warp_extract(ctx, pred_ballot);
    let lhs = ctx.op_bitwise_and(u32_1, ballot, active_mask);
    ctx.op_i_equal(u1, lhs, active_mask)
}

pub fn emit_vote_any(ctx: &mut EmitContext<'_>, pred: Id) -> Id {
    if !stage_supports_subgroups(ctx) {
        return pred;
    }
    let u1 = ctx.u1;
    let scope = subgroup_scope(ctx);
    if !ctx.profile.warp_size_potentially_larger_than_guest {
        return ctx.op_group_non_uniform_any(u1, scope, pred);
    }
    let u32_1 = ctx.u32[1];
    let u32_4 = ctx.u32[4];
    let true_val = ctx.true_value;
    let zero = ctx.u32_zero_value;
    let mask_ballot = ctx.op_group_non_uniform_ballot(u32_4, scope, true_val);
    let active_mask = warp_extract(ctx, mask_ballot);
    let pred_ballot = ctx.op_group_non_uniform_ballot(u32_4, scope, pred);
    let ballot = warp_extract(ctx, pred_ballot);
    let lhs = ctx.op_bitwise_and(u32_1, ballot, active_mask);
    ctx.op_i_not_equal(u1, lhs, zero)
}

pub fn emit_vote_equal(ctx: &mut EmitContext<'_>, pred: Id) -> Id {
    if !stage_supports_subgroups(ctx) {
        return ctx.true_value;
    }
    let u1 = ctx.u1;
    let scope = subgroup_scope(ctx);
    if !ctx.profile.warp_size_potentially_larger_than_guest {
        return ctx.op_group_non_uniform_all_equal(u1, scope, pred);
    }
    let u32_1 = ctx.u32[1];
    let u32_4 = ctx.u32[4];
    let true_val = ctx.true_value;
    let zero = ctx.u32_zero_value;
    let mask_ballot = ctx.op_group_non_uniform_ballot(u32_4, scope, true_val);
    let active_mask = warp_extract(ctx, mask_ballot);
    let pred_ballot = ctx.op_group_non_uniform_ballot(u32_4, scope, pred);
    let ballot = warp_extract(ctx, pred_ballot);
    let lhs = ctx.op_bitwise_xor(u32_1, ballot, active_mask);
    let eq_zero = ctx.op_i_equal(u1, lhs, zero);
    let eq_mask = ctx.op_i_equal(u1, lhs, active_mask);
    ctx.op_logical_or(u1, eq_zero, eq_mask)
}

pub fn emit_subgroup_ballot(ctx: &mut EmitContext<'_>, pred: Id) -> Id {
    let u32_1 = ctx.u32[1];
    if !stage_supports_subgroups(ctx) {
        let one = ctx.const_u32(1);
        let zero = ctx.u32_zero_value;
        return ctx.op_select(u32_1, pred, one, zero);
    }
    let u32_4 = ctx.u32[4];
    let scope = subgroup_scope(ctx);
    let ballot = ctx.op_group_non_uniform_ballot(u32_4, scope, pred);
    if !ctx.profile.warp_size_potentially_larger_than_guest {
        return ctx.op_composite_extract(u32_1, ballot, &[0]);
    }
    warp_extract(ctx, ballot)
}

pub fn emit_subgroup_eq_mask(ctx: &mut EmitContext<'_>) -> Id {
    if !stage_supports_subgroups(ctx) {
        return ctx.const_u32(1);
    }
    let mask = ctx.subgroup_mask_eq;
    load_mask(ctx, mask)
}

pub fn emit_subgroup_lt_mask(ctx: &mut EmitContext<'_>) -> Id {
    if !stage_supports_subgroups(ctx) {
        return ctx.u32_zero_value;
    }
    let mask = ctx.subgroup_mask_lt;
    load_mask(ctx, mask)
}

pub fn emit_subgroup_le_mask(ctx: &mut EmitContext<'_>) -> Id {
    if !stage_supports_subgroups(ctx) {
        return ctx.const_u32(1);
    }
    let mask = ctx.subgroup_mask_le;
    load_mask(ctx, mask)
}

pub fn emit_subgroup_gt_mask(ctx: &mut EmitContext<'_>) -> Id {
    if !stage_supports_subgroups(ctx) {
        return ctx.u32_zero_value;
    }
    let mask = ctx.subgroup_mask_gt;
    load_mask(ctx, mask)
}

pub fn emit_subgroup_ge_mask(ctx: &mut EmitContext<'_>) -> Id {
    if !stage_supports_subgroups(ctx) {
        return ctx.const_u32(1);
    }
    let mask = ctx.subgroup_mask_ge;
    load_mask(ctx, mask)
}

pub fn emit_shuffle_index(
    ctx: &mut EmitContext<'_>,
    arena: &mut IrArena,
    inst: InstRef,
    value: Id,
    index: Id,
    clamp: Id,
    segmentation_mask: Id,
) -> Id {
    let u32_1 = ctx.u32[1];
    let u1 = ctx.u1;
    let not_seg_mask = ctx.op_not(u32_1, segmentation_mask);
    let thread_id = emit_lane_id(ctx);
    let min_thread_id = compute_min_thread_id(ctx, thread_id, segmentation_mask);
    let max_thread_id = compute_max_thread_id(ctx, min_thread_id, clamp, not_seg_mask);

    let lane_idx = guest_lane(ctx, index);
    let lhs = ctx.op_bitwise_and(u32_1, lane_idx, not_seg_mask);
    let src_thread_id = ctx.op_bitwise_or(u32_1, lhs, min_thread_id);
    let in_range = ctx.op_s_less_than_equal(u1, src_thread_id, max_thread_id);

    set_in_bounds_flag(arena, inst, in_range);
    if !stage_supports_subgroups(ctx) {
        return value;
    }
    let lane = arena.inst(inst).arg(1).resolve(arena);
    let segment = arena.inst(inst).arg(3).resolve(arena);
    if lane.is_immediate(arena) && segment.is_immediate(arena) && segment.u32(arena) == 0 {
        let bcast = broadcast_lane(ctx, value, lane.u32(arena) & 31);
        return ctx.op_select(u32_1, in_range, bcast, value);
    }
    let host_tid = host_thread_id(ctx, src_thread_id);
    let shuffled = shuffle_absolute(ctx, value, host_tid);
    ctx.op_select(u32_1, in_range, shuffled, value)
}

pub fn emit_shuffle_up(
    ctx: &mut EmitContext<'_>,
    arena: &mut IrArena,
    inst: InstRef,
    value: Id,
    index: Id,
    clamp: Id,
    segmentation_mask: Id,
) -> Id {
    if !stage_supports_subgroups(ctx) {
        set_in_bounds_flag(arena, inst, ctx.false_value);
        return value;
    }
    let u32_1 = ctx.u32[1];
    let u1 = ctx.u1;
    let delta = guest_lane(ctx, index);
    let thread_id = emit_lane_id(ctx);
    let max_thread_id = get_max_thread_id(ctx, thread_id, clamp, segmentation_mask);
    let src_thread_id = ctx.op_i_sub(u32_1, thread_id, delta);
    let in_range = ctx.op_s_greater_than_equal(u1, src_thread_id, max_thread_id);

    set_in_bounds_flag(arena, inst, in_range);
    let shuffled = shuffle_relative(ctx, value, delta, src_thread_id, true);
    ctx.op_select(u32_1, in_range, shuffled, value)
}

pub fn emit_shuffle_down(
    ctx: &mut EmitContext<'_>,
    arena: &mut IrArena,
    inst: InstRef,
    value: Id,
    index: Id,
    clamp: Id,
    segmentation_mask: Id,
) -> Id {
    if !stage_supports_subgroups(ctx) {
        set_in_bounds_flag(arena, inst, ctx.false_value);
        return value;
    }
    let u32_1 = ctx.u32[1];
    let u1 = ctx.u1;
    let delta = guest_lane(ctx, index);
    let thread_id = emit_lane_id(ctx);
    let max_thread_id = get_max_thread_id(ctx, thread_id, clamp, segmentation_mask);
    let src_thread_id = ctx.op_i_add(u32_1, thread_id, delta);
    let in_range = ctx.op_s_less_than_equal(u1, src_thread_id, max_thread_id);

    set_in_bounds_flag(arena, inst, in_range);
    let shuffled = shuffle_relative(ctx, value, delta, src_thread_id, false);
    ctx.op_select(u32_1, in_range, shuffled, value)
}

pub fn emit_shuffle_butterfly(
    ctx: &mut EmitContext<'_>,
    arena: &mut IrArena,
    inst: InstRef,
    value: Id,
    index: Id,
    clamp: Id,
    segmentation_mask: Id,
) -> Id {
    if !stage_supports_subgroups(ctx) {
        set_in_bounds_flag(arena, inst, ctx.false_value);
        return value;
    }
    let u32_1 = ctx.u32[1];
    let u1 = ctx.u1;
    let mask = guest_lane(ctx, index);
    let thread_id = emit_lane_id(ctx);
    let max_thread_id = get_max_thread_id(ctx, thread_id, clamp, segmentation_mask);
    let src_thread_id = ctx.op_bitwise_xor(u32_1, thread_id, mask);
    let in_range = ctx.op_s_less_than_equal(u1, src_thread_id, max_thread_id);

    set_in_bounds_flag(arena, inst, in_range);
    let scope = subgroup_scope(ctx);
    let shuffled = ctx.op_group_non_uniform_shuffle_xor(u32_1, scope, value, mask);
    ctx.op_select(u32_1, in_range, shuffled, value)
}

pub fn emit_quad_broadcast(ctx: &mut EmitContext<'_>, value: Id, lane: Id) -> Id {
    let u32_1 = ctx.u32[1];
    if ctx.profile.support_quad_shuffles {
        let scope = subgroup_scope(ctx);
        return ctx.op_group_non_uniform_quad_broadcast(u32_1, scope, value, lane);
    }
    let tid = get_thread_id(ctx);
    let base_mask = ctx.const_u32(!3u32);
    let three = ctx.const_u32(3);
    let base = ctx.op_bitwise_and(u32_1, tid, base_mask);
    let local_lane = ctx.op_bitwise_and(u32_1, lane, three);
    let src_thread_id = ctx.op_bitwise_or(u32_1, base, local_lane);
    shuffle_absolute(ctx, value, src_thread_id)
}

pub fn emit_quad_swap(ctx: &mut EmitContext<'_>, value: Id, direction: Id) -> Id {
    let u32_1 = ctx.u32[1];
    let scope = subgroup_scope(ctx);
    if ctx.profile.support_quad_shuffles {
        return ctx.op_group_non_uniform_quad_swap(u32_1, scope, value, direction);
    }
    let one = ctx.const_u32(1);
    let xor_mask = ctx.op_i_add(u32_1, direction, one);
    ctx.op_group_non_uniform_shuffle_xor(u32_1, scope, value, xor_mask)
}

pub fn emit_f_swizzle_add(ctx: &mut EmitContext<'_>, op_a: Id, op_b: Id, swizzle: Id) -> Id {
    let u32_1 = ctx.u32[1];
    let f32_1 = ctx.f32[1];
    let three = ctx.const_u32(3);
    let one = ctx.const_u32(1);
    let tid = get_thread_id(ctx);
    let mask = ctx.op_bitwise_and(u32_1, tid, three);
    let mask = ctx.op_shift_left_logical(u32_1, mask, one);
    let mask = ctx.op_shift_right_logical(u32_1, swizzle, mask);
    let mask = ctx.op_bitwise_and(u32_1, mask, three);

    let lut_a = ctx.fswzadd_lut_a;
    let lut_b = ctx.fswzadd_lut_b;
    let modifier_a = ctx.op_vector_extract_dynamic(f32_1, lut_a, mask);
    let modifier_b = ctx.op_vector_extract_dynamic(f32_1, lut_b, mask);

    let result_a = ctx.op_f_mul(f32_1, op_a, modifier_a);
    let result_b = ctx.op_f_mul(f32_1, op_b, modifier_b);
    ctx.op_f_add(f32_1, result_a, result_b)
}

pub fn emit_dpdx_fine(ctx: &mut EmitContext<'_>, op_a: Id) -> Id {
    let ty = ctx.f32[1];
    ctx.op_d_pdx_fine(ty, op_a)
}

pub fn emit_dpdy_fine(ctx: &mut EmitContext<'_>, op_a: Id) -> Id {
    let ty = ctx.f32[1];
    ctx.op_d_pdy_fine(ty, op_a)
}

pub fn emit_dpdx_coarse(ctx: &mut EmitContext<'_>, op_a: Id) -> Id {
    let ty = ctx.f32[1];
    ctx.op_d_pdx_coarse(ty, op_a)
}

pub fn emit_dpdy_coarse(ctx: &mut EmitContext<'_>, op_a: Id) -> Id {
    let ty = ctx.f32[1];
    ctx.op_d_pdy_coarse(ty, op_a)
}
