//! SPIR-V shared, storage, and global atomic emitters (ported from upstream `emit_spirv_atomic.cpp`).

use crate::backend::sirit::{Id, Module, spv, valid_id};
use crate::backend::spirv::emit_context::{
    EmitContext, GlobalAtomic, StorageDefinitions, StorageTypeDefinition,
};
use crate::exception::throw_not_implemented;
use crate::frontend::ir::{InstRef, IrArena, Value};

fn shared_pointer(ctx: &mut EmitContext<'_>, offset: Id, index_offset: u32) -> Id {
    let u32_1 = ctx.u32[1];
    let shift_id = ctx.const_u32(2);
    let mut index = ctx.op_shift_right_arithmetic(u32_1, offset, shift_id);
    if index_offset > 0 {
        let off = ctx.const_u32(index_offset);
        index = ctx.op_i_add(u32_1, index, off);
    }
    let ptr_ty = ctx.shared_u32;
    let mem = ctx.shared_memory_u32;
    if ctx.uses_explicit_workgroup_layout {
        let zero = ctx.u32_zero_value;
        ctx.op_access_chain(ptr_ty, mem, &[zero, index])
    } else {
        ctx.op_access_chain(ptr_ty, mem, &[index])
    }
}

fn storage_index(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    offset: Value,
    element_size: usize,
) -> Id {
    if offset.is_immediate(arena) {
        return ctx.const_u32(offset.u32(arena) / element_size as u32);
    }
    let shift = element_size.trailing_zeros();
    let index = ctx.def(arena, offset);
    if shift == 0 {
        return index;
    }
    let u32_1 = ctx.u32[1];
    let shift_id = ctx.const_u32(shift);
    ctx.op_shift_right_logical(u32_1, index, shift_id)
}

fn storage_pointer(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    type_def: StorageTypeDefinition,
    member_fn: fn(&StorageDefinitions) -> Id,
    binding: Value,
    offset: Value,
    element_size: usize,
) -> Id {
    if !binding.is_immediate(arena) {
        throw_not_implemented("Dynamic storage buffer indexing");
    }
    let ssbo = member_fn(&ctx.ssbos[binding.u32(arena) as usize]);
    let index = storage_index(ctx, arena, offset, element_size);
    let zero = ctx.u32_zero_value;
    ctx.op_access_chain(type_def.element, ssbo, &[zero, index])
}

fn atomic_args(ctx: &mut EmitContext<'_>) -> (Id, Id) {
    let scope = ctx.const_u32(spv::Scope::Device as u32);
    let semantics = ctx.u32_zero_value;
    (scope, semantics)
}

fn shared_atomic_u32(
    ctx: &mut EmitContext<'_>,
    offset: Id,
    value: Id,
    atomic_fn: fn(&mut Module, Id, Id, Id, Id, Id) -> Id,
) -> Id {
    let ptr = shared_pointer(ctx, offset, 0);
    let (scope, semantics) = atomic_args(ctx);
    let u32_1 = ctx.u32[1];
    atomic_fn(&mut ctx.module, u32_1, ptr, scope, semantics, value)
}

fn storage_atomic_u32(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    binding: Value,
    offset: Value,
    value: Id,
    atomic_fn: fn(&mut Module, Id, Id, Id, Id, Id) -> Id,
) -> Id {
    let td = ctx.storage_types.u32;
    let ptr = storage_pointer(ctx, arena, td, |s| s.u32, binding, offset, 4);
    let (scope, semantics) = atomic_args(ctx);
    let u32_1 = ctx.u32[1];
    atomic_fn(&mut ctx.module, u32_1, ptr, scope, semantics, value)
}

fn storage_atomic_u64(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    binding: Value,
    offset: Value,
    value: Id,
    atomic_fn: fn(&mut Module, Id, Id, Id, Id, Id) -> Id,
    non_atomic_fn: fn(&mut Module, Id, Id, Id) -> Id,
) -> Id {
    let u64_ty = ctx.u64_id;
    if !ctx.profile.support_descriptor_aliasing {
        return ctx.constant_null(u64_ty);
    }
    if ctx.profile.support_int64_atomics {
        let td = ctx.storage_types.u64;
        let ptr = storage_pointer(ctx, arena, td, |s| s.u64, binding, offset, 8);
        let (scope, semantics) = atomic_args(ctx);
        return atomic_fn(&mut ctx.module, u64_ty, ptr, scope, semantics, value);
    }
    let td = ctx.storage_types.u32x2;
    let u32_2 = ctx.u32[2];
    let ptr = storage_pointer(ctx, arena, td, |s| s.u32x2, binding, offset, 8);
    let loaded = ctx.op_load(u32_2, ptr, &[]);
    let original_value = ctx.op_bitcast(u64_ty, loaded);
    let result = non_atomic_fn(&mut ctx.module, u64_ty, value, original_value);
    let cast = ctx.op_bitcast(u32_2, result);
    ctx.op_store(ptr, cast, &[]);
    original_value
}

fn storage_atomic_u32x2(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    binding: Value,
    offset: Value,
    value: Id,
    non_atomic_fn: fn(&mut Module, Id, Id, Id) -> Id,
) -> Id {
    let u32_2 = ctx.u32[2];
    if !ctx.profile.support_descriptor_aliasing {
        return ctx.constant_null(u32_2);
    }
    let td = ctx.storage_types.u32x2;
    let ptr = storage_pointer(ctx, arena, td, |s| s.u32x2, binding, offset, 8);
    let original_value = ctx.op_load(u32_2, ptr, &[]);
    let result = non_atomic_fn(&mut ctx.module, u32_2, value, original_value);
    ctx.op_store(ptr, result, &[]);
    original_value
}

// -----------------------------------------------------------------------------
// Shared atomics
// -----------------------------------------------------------------------------

pub fn emit_shared_atomic_iadd32(ctx: &mut EmitContext<'_>, offset: Id, value: Id) -> Id {
    shared_atomic_u32(ctx, offset, value, Module::op_atomic_i_add)
}

pub fn emit_shared_atomic_smin32(ctx: &mut EmitContext<'_>, offset: Id, value: Id) -> Id {
    shared_atomic_u32(ctx, offset, value, Module::op_atomic_s_min)
}

pub fn emit_shared_atomic_umin32(ctx: &mut EmitContext<'_>, offset: Id, value: Id) -> Id {
    shared_atomic_u32(ctx, offset, value, Module::op_atomic_u_min)
}

pub fn emit_shared_atomic_smax32(ctx: &mut EmitContext<'_>, offset: Id, value: Id) -> Id {
    shared_atomic_u32(ctx, offset, value, Module::op_atomic_s_max)
}

pub fn emit_shared_atomic_umax32(ctx: &mut EmitContext<'_>, offset: Id, value: Id) -> Id {
    shared_atomic_u32(ctx, offset, value, Module::op_atomic_u_max)
}

pub fn emit_shared_atomic_inc32(ctx: &mut EmitContext<'_>, offset: Id, value: Id) -> Id {
    let u32_1 = ctx.u32[1];
    let shift = ctx.const_u32(2);
    let index = ctx.op_shift_right_arithmetic(u32_1, offset, shift);
    let func = ctx.increment_cas_shared;
    ctx.op_function_call(u32_1, func, &[index, value])
}

pub fn emit_shared_atomic_dec32(ctx: &mut EmitContext<'_>, offset: Id, value: Id) -> Id {
    let u32_1 = ctx.u32[1];
    let shift = ctx.const_u32(2);
    let index = ctx.op_shift_right_arithmetic(u32_1, offset, shift);
    let func = ctx.decrement_cas_shared;
    ctx.op_function_call(u32_1, func, &[index, value])
}

pub fn emit_shared_atomic_and32(ctx: &mut EmitContext<'_>, offset: Id, value: Id) -> Id {
    shared_atomic_u32(ctx, offset, value, Module::op_atomic_and)
}

pub fn emit_shared_atomic_or32(ctx: &mut EmitContext<'_>, offset: Id, value: Id) -> Id {
    shared_atomic_u32(ctx, offset, value, Module::op_atomic_or)
}

pub fn emit_shared_atomic_xor32(ctx: &mut EmitContext<'_>, offset: Id, value: Id) -> Id {
    shared_atomic_u32(ctx, offset, value, Module::op_atomic_xor)
}

pub fn emit_shared_atomic_exchange32(ctx: &mut EmitContext<'_>, offset: Id, value: Id) -> Id {
    shared_atomic_u32(ctx, offset, value, Module::op_atomic_exchange)
}

pub fn emit_shared_atomic_compare_exchange32(
    ctx: &mut EmitContext<'_>,
    offset: Id,
    comparator: Id,
    value: Id,
) -> Id {
    let ptr = shared_pointer(ctx, offset, 0);
    let (scope, semantics) = atomic_args(ctx);
    let u32_1 = ctx.u32[1];
    ctx.op_atomic_compare_exchange(u32_1, ptr, scope, semantics, semantics, value, comparator)
}

pub fn emit_shared_atomic_exchange64(ctx: &mut EmitContext<'_>, offset: Id, value: Id) -> Id {
    let u64_ty = ctx.u64_id;
    let u32_1 = ctx.u32[1];
    let u32_2 = ctx.u32[2];
    if ctx.profile.support_shared_int64_atomics && ctx.uses_explicit_workgroup_layout {
        let shift = ctx.const_u32(3);
        let index = ctx.op_shift_right_arithmetic(u32_1, offset, shift);
        let ptr_ty = ctx.shared_u64;
        let mem = ctx.shared_memory_u64;
        let zero = ctx.u32_zero_value;
        let ptr = ctx.op_access_chain(ptr_ty, mem, &[zero, index]);
        let (scope, semantics) = atomic_args(ctx);
        return ctx.op_atomic_exchange(u64_ty, ptr, scope, semantics, value);
    }
    let p1 = shared_pointer(ctx, offset, 0);
    let p2 = shared_pointer(ctx, offset, 1);
    let v1 = ctx.load_shared(u32_1, p1);
    let v2 = ctx.load_shared(u32_1, p2);
    let new_vec = ctx.op_bitcast(u32_2, value);
    let n0 = ctx.op_composite_extract(u32_1, new_vec, &[0]);
    let n1 = ctx.op_composite_extract(u32_1, new_vec, &[1]);
    ctx.store_shared(p1, n0);
    ctx.store_shared(p2, n1);
    let old_vec = ctx.op_composite_construct(u32_2, &[v1, v2]);
    ctx.op_bitcast(u64_ty, old_vec)
}

pub fn emit_shared_atomic_exchange32x2(ctx: &mut EmitContext<'_>, offset: Id, value: Id) -> Id {
    let u32_1 = ctx.u32[1];
    let u32_2 = ctx.u32[2];
    let p1 = shared_pointer(ctx, offset, 0);
    let p2 = shared_pointer(ctx, offset, 1);
    let v1 = ctx.load_shared(u32_1, p1);
    let v2 = ctx.load_shared(u32_1, p2);
    let new_vec = ctx.op_bitcast(u32_2, value);
    let n0 = ctx.op_composite_extract(u32_1, new_vec, &[0]);
    let n1 = ctx.op_composite_extract(u32_1, new_vec, &[1]);
    ctx.store_shared(p1, n0);
    ctx.store_shared(p2, n1);
    ctx.op_composite_construct(u32_2, &[v1, v2])
}

// -----------------------------------------------------------------------------
// Storage atomics
// -----------------------------------------------------------------------------

pub fn emit_storage_atomic_iadd32(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    binding: Value,
    offset: Value,
    value: Id,
) -> Id {
    storage_atomic_u32(ctx, arena, binding, offset, value, Module::op_atomic_i_add)
}

pub fn emit_storage_atomic_smin32(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    binding: Value,
    offset: Value,
    value: Id,
) -> Id {
    storage_atomic_u32(ctx, arena, binding, offset, value, Module::op_atomic_s_min)
}

pub fn emit_storage_atomic_umin32(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    binding: Value,
    offset: Value,
    value: Id,
) -> Id {
    storage_atomic_u32(ctx, arena, binding, offset, value, Module::op_atomic_u_min)
}

pub fn emit_storage_atomic_smax32(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    binding: Value,
    offset: Value,
    value: Id,
) -> Id {
    storage_atomic_u32(ctx, arena, binding, offset, value, Module::op_atomic_s_max)
}

pub fn emit_storage_atomic_umax32(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    binding: Value,
    offset: Value,
    value: Id,
) -> Id {
    storage_atomic_u32(ctx, arena, binding, offset, value, Module::op_atomic_u_max)
}

pub fn emit_storage_atomic_inc32(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    binding: Value,
    offset: Value,
    value: Id,
) -> Id {
    let ssbo = ctx.ssbos[binding.u32(arena) as usize].u32;
    let base_index = storage_index(ctx, arena, offset, 4);
    let u32_1 = ctx.u32[1];
    let func = ctx.increment_cas_ssbo;
    ctx.op_function_call(u32_1, func, &[base_index, value, ssbo])
}

pub fn emit_storage_atomic_dec32(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    binding: Value,
    offset: Value,
    value: Id,
) -> Id {
    let ssbo = ctx.ssbos[binding.u32(arena) as usize].u32;
    let base_index = storage_index(ctx, arena, offset, 4);
    let u32_1 = ctx.u32[1];
    let func = ctx.decrement_cas_ssbo;
    ctx.op_function_call(u32_1, func, &[base_index, value, ssbo])
}

pub fn emit_storage_atomic_and32(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    binding: Value,
    offset: Value,
    value: Id,
) -> Id {
    storage_atomic_u32(ctx, arena, binding, offset, value, Module::op_atomic_and)
}

pub fn emit_storage_atomic_or32(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    binding: Value,
    offset: Value,
    value: Id,
) -> Id {
    storage_atomic_u32(ctx, arena, binding, offset, value, Module::op_atomic_or)
}

pub fn emit_storage_atomic_xor32(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    binding: Value,
    offset: Value,
    value: Id,
) -> Id {
    storage_atomic_u32(ctx, arena, binding, offset, value, Module::op_atomic_xor)
}

pub fn emit_storage_atomic_exchange32(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    binding: Value,
    offset: Value,
    value: Id,
) -> Id {
    storage_atomic_u32(ctx, arena, binding, offset, value, Module::op_atomic_exchange)
}

pub fn emit_storage_atomic_compare_exchange32(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    binding: Value,
    offset: Value,
    comparator: Id,
    value: Id,
) -> Id {
    let td = ctx.storage_types.u32;
    let ptr = storage_pointer(ctx, arena, td, |s| s.u32, binding, offset, 4);
    let (scope, semantics) = atomic_args(ctx);
    let u32_1 = ctx.u32[1];
    ctx.op_atomic_compare_exchange(u32_1, ptr, scope, semantics, semantics, value, comparator)
}

pub fn emit_storage_atomic_iadd64(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    binding: Value,
    offset: Value,
    value: Id,
) -> Id {
    storage_atomic_u64(
        ctx,
        arena,
        binding,
        offset,
        value,
        Module::op_atomic_i_add,
        Module::op_i_add,
    )
}

pub fn emit_storage_atomic_smin64(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    binding: Value,
    offset: Value,
    value: Id,
) -> Id {
    storage_atomic_u64(
        ctx,
        arena,
        binding,
        offset,
        value,
        Module::op_atomic_s_min,
        Module::op_s_min,
    )
}

pub fn emit_storage_atomic_umin64(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    binding: Value,
    offset: Value,
    value: Id,
) -> Id {
    storage_atomic_u64(
        ctx,
        arena,
        binding,
        offset,
        value,
        Module::op_atomic_u_min,
        Module::op_u_min,
    )
}

pub fn emit_storage_atomic_smax64(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    binding: Value,
    offset: Value,
    value: Id,
) -> Id {
    storage_atomic_u64(
        ctx,
        arena,
        binding,
        offset,
        value,
        Module::op_atomic_s_max,
        Module::op_s_max,
    )
}

pub fn emit_storage_atomic_umax64(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    binding: Value,
    offset: Value,
    value: Id,
) -> Id {
    storage_atomic_u64(
        ctx,
        arena,
        binding,
        offset,
        value,
        Module::op_atomic_u_max,
        Module::op_u_max,
    )
}

pub fn emit_storage_atomic_and64(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    binding: Value,
    offset: Value,
    value: Id,
) -> Id {
    storage_atomic_u64(
        ctx,
        arena,
        binding,
        offset,
        value,
        Module::op_atomic_and,
        Module::op_bitwise_and,
    )
}

pub fn emit_storage_atomic_or64(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    binding: Value,
    offset: Value,
    value: Id,
) -> Id {
    storage_atomic_u64(
        ctx,
        arena,
        binding,
        offset,
        value,
        Module::op_atomic_or,
        Module::op_bitwise_or,
    )
}

pub fn emit_storage_atomic_xor64(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    binding: Value,
    offset: Value,
    value: Id,
) -> Id {
    storage_atomic_u64(
        ctx,
        arena,
        binding,
        offset,
        value,
        Module::op_atomic_xor,
        Module::op_bitwise_xor,
    )
}

pub fn emit_storage_atomic_exchange64(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    binding: Value,
    offset: Value,
    value: Id,
) -> Id {
    let u64_ty = ctx.u64_id;
    if !ctx.profile.support_descriptor_aliasing {
        return ctx.constant_null(u64_ty);
    }
    if ctx.profile.support_int64_atomics {
        let td = ctx.storage_types.u64;
        let ptr = storage_pointer(ctx, arena, td, |s| s.u64, binding, offset, 8);
        let (scope, semantics) = atomic_args(ctx);
        return ctx.op_atomic_exchange(u64_ty, ptr, scope, semantics, value);
    }
    let td = ctx.storage_types.u32x2;
    let u32_2 = ctx.u32[2];
    let ptr = storage_pointer(ctx, arena, td, |s| s.u32x2, binding, offset, 8);
    let loaded = ctx.op_load(u32_2, ptr, &[]);
    let original = ctx.op_bitcast(u64_ty, loaded);
    let cast = ctx.op_bitcast(u32_2, value);
    ctx.op_store(ptr, cast, &[]);
    original
}

pub fn emit_storage_atomic_iadd32x2(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    binding: Value,
    offset: Value,
    value: Id,
) -> Id {
    storage_atomic_u32x2(ctx, arena, binding, offset, value, Module::op_i_add)
}

pub fn emit_storage_atomic_smin32x2(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    binding: Value,
    offset: Value,
    value: Id,
) -> Id {
    storage_atomic_u32x2(ctx, arena, binding, offset, value, Module::op_s_min)
}

pub fn emit_storage_atomic_umin32x2(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    binding: Value,
    offset: Value,
    value: Id,
) -> Id {
    storage_atomic_u32x2(ctx, arena, binding, offset, value, Module::op_u_min)
}

pub fn emit_storage_atomic_smax32x2(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    binding: Value,
    offset: Value,
    value: Id,
) -> Id {
    storage_atomic_u32x2(ctx, arena, binding, offset, value, Module::op_s_max)
}

pub fn emit_storage_atomic_umax32x2(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    binding: Value,
    offset: Value,
    value: Id,
) -> Id {
    storage_atomic_u32x2(ctx, arena, binding, offset, value, Module::op_u_max)
}

pub fn emit_storage_atomic_and32x2(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    binding: Value,
    offset: Value,
    value: Id,
) -> Id {
    storage_atomic_u32x2(ctx, arena, binding, offset, value, Module::op_bitwise_and)
}

pub fn emit_storage_atomic_or32x2(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    binding: Value,
    offset: Value,
    value: Id,
) -> Id {
    storage_atomic_u32x2(ctx, arena, binding, offset, value, Module::op_bitwise_or)
}

pub fn emit_storage_atomic_xor32x2(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    binding: Value,
    offset: Value,
    value: Id,
) -> Id {
    storage_atomic_u32x2(ctx, arena, binding, offset, value, Module::op_bitwise_xor)
}

pub fn emit_storage_atomic_exchange32x2(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    binding: Value,
    offset: Value,
    value: Id,
) -> Id {
    let u32_2 = ctx.u32[2];
    if !ctx.profile.support_descriptor_aliasing {
        return ctx.constant_null(u32_2);
    }
    let td = ctx.storage_types.u32x2;
    let ptr = storage_pointer(ctx, arena, td, |s| s.u32x2, binding, offset, 8);
    let original = ctx.op_load(u32_2, ptr, &[]);
    ctx.op_store(ptr, value, &[]);
    original
}

pub fn emit_storage_atomic_add_f32(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    binding: Value,
    offset: Value,
    value: Id,
) -> Id {
    let ssbo = ctx.ssbos[binding.u32(arena) as usize].u32;
    let base_index = storage_index(ctx, arena, offset, 4);
    let f32_1 = ctx.f32[1];
    let func = ctx.f32_add_cas;
    ctx.op_function_call(f32_1, func, &[base_index, value, ssbo])
}

pub fn emit_storage_atomic_add_f16x2(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    binding: Value,
    offset: Value,
    value: Id,
) -> Id {
    let ssbo = ctx.ssbos[binding.u32(arena) as usize].u32;
    let base_index = storage_index(ctx, arena, offset, 4);
    let f16_2 = ctx.f16[2];
    let u32_1 = ctx.u32[1];
    let func = ctx.f16x2_add_cas;
    let res = ctx.op_function_call(f16_2, func, &[base_index, value, ssbo]);
    ctx.op_bitcast(u32_1, res)
}

pub fn emit_storage_atomic_add_f32x2(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    binding: Value,
    offset: Value,
    value: Id,
) -> Id {
    let ssbo = ctx.ssbos[binding.u32(arena) as usize].u32;
    let base_index = storage_index(ctx, arena, offset, 4);
    let f32_2 = ctx.f32[2];
    let u32_1 = ctx.u32[1];
    let func = ctx.f32x2_add_cas;
    let res = ctx.op_function_call(f32_2, func, &[base_index, value, ssbo]);
    ctx.op_pack_half_2x16(u32_1, res)
}

pub fn emit_storage_atomic_min_f16x2(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    binding: Value,
    offset: Value,
    value: Id,
) -> Id {
    let ssbo = ctx.ssbos[binding.u32(arena) as usize].u32;
    let base_index = storage_index(ctx, arena, offset, 4);
    let f16_2 = ctx.f16[2];
    let u32_1 = ctx.u32[1];
    let func = ctx.f16x2_min_cas;
    let res = ctx.op_function_call(f16_2, func, &[base_index, value, ssbo]);
    ctx.op_bitcast(u32_1, res)
}

pub fn emit_storage_atomic_min_f32x2(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    binding: Value,
    offset: Value,
    value: Id,
) -> Id {
    let ssbo = ctx.ssbos[binding.u32(arena) as usize].u32;
    let base_index = storage_index(ctx, arena, offset, 4);
    let f32_2 = ctx.f32[2];
    let u32_1 = ctx.u32[1];
    let func = ctx.f32x2_min_cas;
    let res = ctx.op_function_call(f32_2, func, &[base_index, value, ssbo]);
    ctx.op_pack_half_2x16(u32_1, res)
}

pub fn emit_storage_atomic_max_f16x2(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    binding: Value,
    offset: Value,
    value: Id,
) -> Id {
    let ssbo = ctx.ssbos[binding.u32(arena) as usize].u32;
    let base_index = storage_index(ctx, arena, offset, 4);
    let f16_2 = ctx.f16[2];
    let u32_1 = ctx.u32[1];
    let func = ctx.f16x2_max_cas;
    let res = ctx.op_function_call(f16_2, func, &[base_index, value, ssbo]);
    ctx.op_bitcast(u32_1, res)
}

pub fn emit_storage_atomic_max_f32x2(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    binding: Value,
    offset: Value,
    value: Id,
) -> Id {
    let ssbo = ctx.ssbos[binding.u32(arena) as usize].u32;
    let base_index = storage_index(ctx, arena, offset, 4);
    let f32_2 = ctx.f32[2];
    let u32_1 = ctx.u32[1];
    let func = ctx.f32x2_max_cas;
    let res = ctx.op_function_call(f32_2, func, &[base_index, value, ssbo]);
    ctx.op_pack_half_2x16(u32_1, res)
}

// -----------------------------------------------------------------------------
// Global atomics
// -----------------------------------------------------------------------------

fn global_atomic(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    inst: InstRef,
    kind: GlobalAtomic,
    ty: Id,
    address: Value,
    value: Id,
) -> Id {
    if !ctx.profile.support_int64 {
        throw_not_implemented("Global atomic addressing requires 64-bit integers");
    }
    let func = ctx.global_memory_functions_of(inst).atomics[kind as usize];
    if !valid_id(func) {
        throw_not_implemented("Global atomic with no routable storage buffer");
    }
    let addr = ctx.def(arena, address);
    ctx.op_function_call(ty, func, &[addr, value])
}

pub fn emit_global_atomic_iadd32(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    inst: InstRef,
    address: Value,
    value: Id,
) -> Id {
    let ty = ctx.u32[1];
    global_atomic(ctx, arena, inst, GlobalAtomic::IAdd, ty, address, value)
}

pub fn emit_global_atomic_smin32(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    inst: InstRef,
    address: Value,
    value: Id,
) -> Id {
    let ty = ctx.u32[1];
    global_atomic(ctx, arena, inst, GlobalAtomic::SMin, ty, address, value)
}

pub fn emit_global_atomic_umin32(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    inst: InstRef,
    address: Value,
    value: Id,
) -> Id {
    let ty = ctx.u32[1];
    global_atomic(ctx, arena, inst, GlobalAtomic::UMin, ty, address, value)
}

pub fn emit_global_atomic_smax32(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    inst: InstRef,
    address: Value,
    value: Id,
) -> Id {
    let ty = ctx.u32[1];
    global_atomic(ctx, arena, inst, GlobalAtomic::SMax, ty, address, value)
}

pub fn emit_global_atomic_umax32(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    inst: InstRef,
    address: Value,
    value: Id,
) -> Id {
    let ty = ctx.u32[1];
    global_atomic(ctx, arena, inst, GlobalAtomic::UMax, ty, address, value)
}

pub fn emit_global_atomic_inc32(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    inst: InstRef,
    address: Value,
    value: Id,
) -> Id {
    let ty = ctx.u32[1];
    global_atomic(ctx, arena, inst, GlobalAtomic::Inc, ty, address, value)
}

pub fn emit_global_atomic_dec32(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    inst: InstRef,
    address: Value,
    value: Id,
) -> Id {
    let ty = ctx.u32[1];
    global_atomic(ctx, arena, inst, GlobalAtomic::Dec, ty, address, value)
}

pub fn emit_global_atomic_and32(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    inst: InstRef,
    address: Value,
    value: Id,
) -> Id {
    let ty = ctx.u32[1];
    global_atomic(ctx, arena, inst, GlobalAtomic::And, ty, address, value)
}

pub fn emit_global_atomic_or32(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    inst: InstRef,
    address: Value,
    value: Id,
) -> Id {
    let ty = ctx.u32[1];
    global_atomic(ctx, arena, inst, GlobalAtomic::Or, ty, address, value)
}

pub fn emit_global_atomic_xor32(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    inst: InstRef,
    address: Value,
    value: Id,
) -> Id {
    let ty = ctx.u32[1];
    global_atomic(ctx, arena, inst, GlobalAtomic::Xor, ty, address, value)
}

pub fn emit_global_atomic_exchange32(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    inst: InstRef,
    address: Value,
    value: Id,
) -> Id {
    let ty = ctx.u32[1];
    global_atomic(ctx, arena, inst, GlobalAtomic::Exchange, ty, address, value)
}

pub fn emit_global_atomic_compare_exchange32(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    inst: InstRef,
    address: Value,
    comparator: Id,
    value: Id,
) -> Id {
    if !ctx.profile.support_int64 {
        throw_not_implemented("Global atomic addressing requires 64-bit integers");
    }
    let func = ctx.global_memory_functions_of(inst).compare_exchange_u32;
    if !valid_id(func) {
        throw_not_implemented("Global atomic compare-exchange with no routable storage buffer");
    }
    let addr = ctx.def(arena, address);
    let u32_1 = ctx.u32[1];
    ctx.op_function_call(u32_1, func, &[addr, comparator, value])
}

pub fn emit_global_atomic_add_f32(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    inst: InstRef,
    address: Value,
    value: Id,
) -> Id {
    let ty = ctx.f32[1];
    global_atomic(ctx, arena, inst, GlobalAtomic::AddF32, ty, address, value)
}

pub fn emit_unimplemented_global_atomic(_ctx: &mut EmitContext<'_>) -> Id {
    throw_not_implemented("SPIR-V Instruction");
}
