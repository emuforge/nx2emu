//! SPIR-V barrier emitters (ported from upstream `emit_spirv_barriers.cpp`).

use crate::backend::sirit::{Id, spv};
use crate::backend::spirv::emit_context::EmitContext;
use crate::stage::Stage;

fn memory_barrier(ctx: &mut EmitContext<'_>, scope: spv::Scope) {
    let semantics = spv::memory_semantics::ACQUIRE_RELEASE
        | spv::memory_semantics::UNIFORM_MEMORY
        | spv::memory_semantics::WORKGROUP_MEMORY
        | spv::memory_semantics::ATOMIC_COUNTER_MEMORY
        | spv::memory_semantics::IMAGE_MEMORY;
    let scope_id = ctx.const_u32(scope as u32);
    let sem_id = ctx.barrier_semantics(semantics);
    ctx.op_memory_barrier(scope_id, sem_id);
}

fn workgroup_memory_scope(ctx: &EmitContext<'_>) -> spv::Scope {
    match ctx.stage {
        Stage::Compute | Stage::Task | Stage::Mesh => spv::Scope::Workgroup,
        _ => spv::Scope::Device,
    }
}

pub fn emit_barrier(ctx: &mut EmitContext<'_>) {
    let workgroup = ctx.const_u32(spv::Scope::Workgroup as u32);
    if ctx.stage == Stage::TessellationControl
        && !ctx.requires_coherent_global_memory
        && !ctx.requires_coherent_image_memory
    {
        let invocation = ctx.const_u32(spv::Scope::Invocation as u32);
        let zero = ctx.u32_zero_value;
        ctx.op_control_barrier(workgroup, invocation, zero);
        return;
    }
    let memory = ctx.const_u32(workgroup_memory_scope(ctx) as u32);
    let semantics = ctx.guest_barrier_semantics();
    ctx.op_control_barrier(workgroup, memory, semantics);
}

pub fn emit_workgroup_memory_barrier(ctx: &mut EmitContext<'_>) {
    let scope = workgroup_memory_scope(ctx);
    memory_barrier(ctx, scope);
}

pub fn emit_device_memory_barrier(ctx: &mut EmitContext<'_>) {
    memory_barrier(ctx, spv::Scope::Device);
}

pub fn emit_warp_shared_memory_barrier(ctx: &mut EmitContext<'_>) {
    let scope = ctx.const_u32(spv::Scope::Subgroup as u32);
    let semantics = ctx.barrier_semantics(
        spv::memory_semantics::ACQUIRE_RELEASE | spv::memory_semantics::WORKGROUP_MEMORY,
    );
    ctx.op_memory_barrier(scope, semantics);
}

pub fn emit_barrier_vote_init(ctx: &mut EmitContext<'_>, offset: u32) {
    let workgroup = ctx.const_u32(spv::Scope::Workgroup as u32);
    let offset_id = ctx.const_u32(offset);
    let word_ptr = ctx.barrier_vote_word(offset_id);
    let u32_ty = ctx.u32[1];
    let zero = ctx.u32_zero_value;
    let _ = ctx.op_atomic_exchange(u32_ty, word_ptr, workgroup, zero, zero);
    let semantics = ctx.barrier_semantics(
        spv::memory_semantics::ACQUIRE_RELEASE | spv::memory_semantics::WORKGROUP_MEMORY,
    );
    ctx.op_control_barrier(workgroup, workgroup, semantics);
}

pub fn emit_barrier_vote(ctx: &mut EmitContext<'_>, cond: Id, offset: u32, size: u32) {
    let u32_ty = ctx.u32[1];
    let one = ctx.const_u32(1);
    let zero = ctx.u32_zero_value;
    let value = ctx.op_select(u32_ty, cond, one, zero);
    let offset_id = ctx.const_u32(offset);
    let size_id = ctx.const_u32(size);
    let void_id = ctx.void_id;
    let func = ctx.barrier_vote_func;
    let _ = ctx.op_function_call(void_id, func, &[offset_id, size_id, value]);
}

pub fn emit_voted_barrier(ctx: &mut EmitContext<'_>, offset: u32, size: u32) {
    let offset_id = ctx.const_u32(offset);
    let size_id = ctx.const_u32(size);
    let void_id = ctx.void_id;
    let func = ctx.voted_barrier_func;
    let _ = ctx.op_function_call(void_id, func, &[offset_id, size_id]);
}
