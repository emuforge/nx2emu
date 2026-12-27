//! SPIR-V global and storage buffer memory emitters (ported from upstream `emit_spirv_memory.cpp`).

use crate::backend::sirit::{Id, valid_id};
use crate::backend::spirv::emit_context::{EmitContext, StorageDefinitions, StorageTypeDefinition};
use crate::exception::throw_not_implemented;
use crate::frontend::ir::{InstRef, IrArena, Value};

fn storage_index(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    offset: Value,
    element_size: usize,
    index_offset: u32,
) -> Id {
    if offset.is_immediate(arena) {
        let imm_offset = (offset.u32(arena) / element_size as u32) + index_offset;
        return ctx.const_u32(imm_offset);
    }
    let shift = element_size.trailing_zeros();
    let u32_1 = ctx.u32[1];
    let mut index = ctx.def(arena, offset);
    if shift != 0 {
        let shift_id = ctx.const_u32(shift);
        index = ctx.op_shift_right_logical(u32_1, index, shift_id);
    }
    if index_offset != 0 {
        let off_id = ctx.const_u32(index_offset);
        index = ctx.op_i_add(u32_1, index, off_id);
    }
    index
}

fn storage_pointer(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    binding: Value,
    offset: Value,
    type_def: StorageTypeDefinition,
    element_size: usize,
    member_fn: fn(&StorageDefinitions) -> Id,
    index_offset: u32,
) -> Id {
    if !binding.is_immediate(arena) {
        throw_not_implemented("Dynamic storage buffer indexing");
    }
    let ssbo = member_fn(&ctx.ssbos[binding.u32(arena) as usize]);
    let index = storage_index(ctx, arena, offset, element_size, index_offset);
    let zero = ctx.u32_zero_value;
    ctx.op_access_chain(type_def.element, ssbo, &[zero, index])
}

#[allow(clippy::too_many_arguments)]
fn load_storage(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    binding: Value,
    offset: Value,
    result_type: Id,
    type_def: StorageTypeDefinition,
    element_size: usize,
    member_fn: fn(&StorageDefinitions) -> Id,
    index_offset: u32,
) -> Id {
    let ptr = storage_pointer(
        ctx,
        arena,
        binding,
        offset,
        type_def,
        element_size,
        member_fn,
        index_offset,
    );
    ctx.op_load(result_type, ptr, &[])
}

fn load_storage32(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    binding: Value,
    offset: Value,
    index_offset: u32,
) -> Id {
    let u32_1 = ctx.u32[1];
    let td = ctx.storage_types.u32;
    load_storage(ctx, arena, binding, offset, u32_1, td, 4, |s| s.u32, index_offset)
}

#[allow(clippy::too_many_arguments)]
fn write_storage(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    binding: Value,
    offset: Value,
    value: Id,
    type_def: StorageTypeDefinition,
    element_size: usize,
    member_fn: fn(&StorageDefinitions) -> Id,
    index_offset: u32,
) {
    let ptr = storage_pointer(
        ctx,
        arena,
        binding,
        offset,
        type_def,
        element_size,
        member_fn,
        index_offset,
    );
    ctx.op_store(ptr, value, &[]);
}

fn write_storage32(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    binding: Value,
    offset: Value,
    value: Id,
    index_offset: u32,
) {
    let td = ctx.storage_types.u32;
    write_storage(ctx, arena, binding, offset, value, td, 4, |s| s.u32, index_offset);
}

fn write_storage_by_cas_loop(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    binding: Value,
    offset: Value,
    value: Id,
    bit_offset: Id,
    bit_count: Id,
) {
    let td = ctx.storage_types.u32;
    let ptr = storage_pointer(ctx, arena, binding, offset, td, 4, |s| s.u32, 0);
    let void_ty = ctx.type_void();
    let func = ctx.write_storage_cas_loop_func;
    let _ = ctx.op_function_call(void_ty, func, &[ptr, value, bit_offset, bit_count]);
}

fn vector_view_is_exact(ctx: &EmitContext<'_>, arena: &IrArena, offset: Value, size: u32) -> bool {
    if !ctx.profile.support_descriptor_aliasing {
        return false;
    }
    if offset.is_immediate(arena) {
        return offset.u32(arena).is_multiple_of(size);
    }
    ctx.profile.min_ssbo_alignment >= u64::from(size)
}

fn load_storage32_at(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    binding: Value,
    word_index: Id,
) -> Id {
    if !binding.is_immediate(arena) {
        throw_not_implemented("Dynamic storage buffer indexing");
    }
    let ssbo = ctx.ssbos[binding.u32(arena) as usize].u32;
    let elem = ctx.storage_types.u32.element;
    let zero = ctx.u32_zero_value;
    let ptr = ctx.op_access_chain(elem, ssbo, &[zero, word_index]);
    let u32_1 = ctx.u32[1];
    ctx.op_load(u32_1, ptr, &[])
}

fn write_storage32_at(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    binding: Value,
    word_index: Id,
    value: Id,
) {
    if !binding.is_immediate(arena) {
        throw_not_implemented("Dynamic storage buffer indexing");
    }
    let ssbo = ctx.ssbos[binding.u32(arena) as usize].u32;
    let elem = ctx.storage_types.u32.element;
    let zero = ctx.u32_zero_value;
    let ptr = ctx.op_access_chain(elem, ssbo, &[zero, word_index]);
    ctx.op_store(ptr, value, &[]);
}

pub fn emit_load_global_u8(_ctx: &mut EmitContext<'_>) {
    throw_not_implemented("SPIR-V Instruction");
}

pub fn emit_load_global_s8(_ctx: &mut EmitContext<'_>) {
    throw_not_implemented("SPIR-V Instruction");
}

pub fn emit_load_global_u16(_ctx: &mut EmitContext<'_>) {
    throw_not_implemented("SPIR-V Instruction");
}

pub fn emit_load_global_s16(_ctx: &mut EmitContext<'_>) {
    throw_not_implemented("SPIR-V Instruction");
}

pub fn emit_load_global32(ctx: &mut EmitContext<'_>, inst: InstRef, address: Id) -> Id {
    if ctx.profile.support_int64 {
        let u32_1 = ctx.u32[1];
        let func = ctx.global_memory_functions_of(inst).load_u32;
        return ctx.op_function_call(u32_1, func, &[address]);
    }
    ctx.const_u32(0)
}

pub fn emit_load_global64(ctx: &mut EmitContext<'_>, inst: InstRef, address: Id) -> Id {
    if ctx.profile.support_int64 {
        let u32_2 = ctx.u32[2];
        let func = ctx.global_memory_functions_of(inst).load_u32x2;
        return ctx.op_function_call(u32_2, func, &[address]);
    }
    ctx.const_u32x2(0, 0)
}

pub fn emit_load_global128(ctx: &mut EmitContext<'_>, inst: InstRef, address: Id) -> Id {
    if ctx.profile.support_int64 {
        let u32_4 = ctx.u32[4];
        let func = ctx.global_memory_functions_of(inst).load_u32x4;
        return ctx.op_function_call(u32_4, func, &[address]);
    }
    ctx.const_u32x4(0, 0, 0, 0)
}

pub fn emit_write_global_u8(_ctx: &mut EmitContext<'_>) {
    throw_not_implemented("SPIR-V Instruction");
}

pub fn emit_write_global_s8(_ctx: &mut EmitContext<'_>) {
    throw_not_implemented("SPIR-V Instruction");
}

pub fn emit_write_global_u16(ctx: &mut EmitContext<'_>, inst: InstRef, address: Id, value: Id) {
    if !ctx.profile.support_int64 {
        throw_not_implemented("16-bit global store requires 64-bit addresses");
    }
    let write = ctx.global_memory_functions_of(inst).write_u16;
    if !valid_id(write) {
        throw_not_implemented("No routable 16-bit storage buffer for global store");
    }
    let u16_ty = ctx.u16_id;
    let conv = ctx.op_u_convert(u16_ty, value);
    let void_id = ctx.void_id;
    let _ = ctx.op_function_call(void_id, write, &[address, conv]);
}

pub fn emit_write_global_s16(_ctx: &mut EmitContext<'_>) {
    throw_not_implemented("SPIR-V Instruction");
}

pub fn emit_write_global32(ctx: &mut EmitContext<'_>, inst: InstRef, address: Id, value: Id) {
    if ctx.profile.support_int64 {
        let void_id = ctx.void_id;
        let func = ctx.global_memory_functions_of(inst).write_u32;
        let _ = ctx.op_function_call(void_id, func, &[address, value]);
    }
}

pub fn emit_write_global64(ctx: &mut EmitContext<'_>, inst: InstRef, address: Id, value: Id) {
    if ctx.profile.support_int64 {
        let void_id = ctx.void_id;
        let func = ctx.global_memory_functions_of(inst).write_u32x2;
        let _ = ctx.op_function_call(void_id, func, &[address, value]);
    }
}

pub fn emit_write_global128(ctx: &mut EmitContext<'_>, inst: InstRef, address: Id, value: Id) {
    if ctx.profile.support_int64 {
        let void_id = ctx.void_id;
        let func = ctx.global_memory_functions_of(inst).write_u32x4;
        let _ = ctx.op_function_call(void_id, func, &[address, value]);
    }
}

pub fn emit_load_storage_u8(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    binding: Value,
    offset: Value,
) -> Id {
    let u32_1 = ctx.u32[1];
    if ctx.profile.support_int8
        && ctx.profile.support_storage_buffer_8bit
        && ctx.profile.support_descriptor_aliasing
    {
        let u8_ty = ctx.u8_id;
        let td = ctx.storage_types.u8;
        let loaded = load_storage(ctx, arena, binding, offset, u8_ty, td, 1, |s| s.u8, 0);
        ctx.op_u_convert(u32_1, loaded)
    } else {
        let loaded = load_storage32(ctx, arena, binding, offset, 0);
        let bit_off = ctx.bit_offset8(arena, offset);
        let eight = ctx.const_u32(8);
        ctx.op_bit_field_u_extract(u32_1, loaded, bit_off, eight)
    }
}

pub fn emit_load_storage_s8(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    binding: Value,
    offset: Value,
) -> Id {
    let u32_1 = ctx.u32[1];
    if ctx.profile.support_int8
        && ctx.profile.support_storage_buffer_8bit
        && ctx.profile.support_descriptor_aliasing
    {
        let s8_ty = ctx.s8_id;
        let td = ctx.storage_types.s8;
        let loaded = load_storage(ctx, arena, binding, offset, s8_ty, td, 1, |s| s.s8, 0);
        ctx.op_s_convert(u32_1, loaded)
    } else {
        let loaded = load_storage32(ctx, arena, binding, offset, 0);
        let bit_off = ctx.bit_offset8(arena, offset);
        let eight = ctx.const_u32(8);
        ctx.op_bit_field_s_extract(u32_1, loaded, bit_off, eight)
    }
}

pub fn emit_load_storage_u16(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    binding: Value,
    offset: Value,
) -> Id {
    let u32_1 = ctx.u32[1];
    if ctx.profile.support_int16
        && ctx.profile.support_storage_buffer_16bit
        && ctx.profile.support_descriptor_aliasing
    {
        let u16_ty = ctx.u16_id;
        let td = ctx.storage_types.u16;
        let loaded = load_storage(ctx, arena, binding, offset, u16_ty, td, 2, |s| s.u16, 0);
        ctx.op_u_convert(u32_1, loaded)
    } else {
        let loaded = load_storage32(ctx, arena, binding, offset, 0);
        let bit_off = ctx.bit_offset16(arena, offset);
        let sixteen = ctx.const_u32(16);
        ctx.op_bit_field_u_extract(u32_1, loaded, bit_off, sixteen)
    }
}

pub fn emit_load_storage_s16(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    binding: Value,
    offset: Value,
) -> Id {
    let u32_1 = ctx.u32[1];
    if ctx.profile.support_int16
        && ctx.profile.support_storage_buffer_16bit
        && ctx.profile.support_descriptor_aliasing
    {
        let s16_ty = ctx.s16_id;
        let td = ctx.storage_types.s16;
        let loaded = load_storage(ctx, arena, binding, offset, s16_ty, td, 2, |s| s.s16, 0);
        ctx.op_s_convert(u32_1, loaded)
    } else {
        let loaded = load_storage32(ctx, arena, binding, offset, 0);
        let bit_off = ctx.bit_offset16(arena, offset);
        let sixteen = ctx.const_u32(16);
        ctx.op_bit_field_s_extract(u32_1, loaded, bit_off, sixteen)
    }
}

pub fn emit_load_storage32(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    binding: Value,
    offset: Value,
) -> Id {
    load_storage32(ctx, arena, binding, offset, 0)
}

pub fn emit_load_storage64(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    binding: Value,
    offset: Value,
) -> Id {
    let u32_2 = ctx.u32[2];
    if vector_view_is_exact(ctx, arena, offset, 8) {
        let td = ctx.storage_types.u32x2;
        load_storage(ctx, arena, binding, offset, u32_2, td, 8, |s| s.u32x2, 0)
    } else if offset.is_immediate(arena) {
        let w0 = load_storage32(ctx, arena, binding, offset, 0);
        let w1 = load_storage32(ctx, arena, binding, offset, 1);
        ctx.op_composite_construct(u32_2, &[w0, w1])
    } else {
        let u32_1 = ctx.u32[1];
        let base = storage_index(ctx, arena, offset, 4, 0);
        let w0 = load_storage32_at(ctx, arena, binding, base);
        let one = ctx.const_u32(1);
        let idx1 = ctx.op_i_add(u32_1, base, one);
        let w1 = load_storage32_at(ctx, arena, binding, idx1);
        ctx.op_composite_construct(u32_2, &[w0, w1])
    }
}

pub fn emit_load_storage128(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    binding: Value,
    offset: Value,
) -> Id {
    let u32_4 = ctx.u32[4];
    if vector_view_is_exact(ctx, arena, offset, 16) {
        let td = ctx.storage_types.u32x4;
        load_storage(ctx, arena, binding, offset, u32_4, td, 16, |s| s.u32x4, 0)
    } else if offset.is_immediate(arena) {
        let w0 = load_storage32(ctx, arena, binding, offset, 0);
        let w1 = load_storage32(ctx, arena, binding, offset, 1);
        let w2 = load_storage32(ctx, arena, binding, offset, 2);
        let w3 = load_storage32(ctx, arena, binding, offset, 3);
        ctx.op_composite_construct(u32_4, &[w0, w1, w2, w3])
    } else {
        let u32_1 = ctx.u32[1];
        let base = storage_index(ctx, arena, offset, 4, 0);
        let w0 = load_storage32_at(ctx, arena, binding, base);
        let c1 = ctx.const_u32(1);
        let c2 = ctx.const_u32(2);
        let c3 = ctx.const_u32(3);
        let idx1 = ctx.op_i_add(u32_1, base, c1);
        let idx2 = ctx.op_i_add(u32_1, base, c2);
        let idx3 = ctx.op_i_add(u32_1, base, c3);
        let w1 = load_storage32_at(ctx, arena, binding, idx1);
        let w2 = load_storage32_at(ctx, arena, binding, idx2);
        let w3 = load_storage32_at(ctx, arena, binding, idx3);
        ctx.op_composite_construct(u32_4, &[w0, w1, w2, w3])
    }
}

pub fn emit_write_storage_u8(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    binding: Value,
    offset: Value,
    value: Id,
) {
    if ctx.profile.support_int8
        && ctx.profile.support_storage_buffer_8bit
        && ctx.profile.support_descriptor_aliasing
    {
        let u8_ty = ctx.u8_id;
        let conv = ctx.op_s_convert(u8_ty, value);
        let td = ctx.storage_types.u8;
        write_storage(ctx, arena, binding, offset, conv, td, 1, |s| s.u8, 0);
    } else {
        let bit_off = ctx.bit_offset8(arena, offset);
        let eight = ctx.const_u32(8);
        write_storage_by_cas_loop(ctx, arena, binding, offset, value, bit_off, eight);
    }
}

pub fn emit_write_storage_s8(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    binding: Value,
    offset: Value,
    value: Id,
) {
    if ctx.profile.support_int8
        && ctx.profile.support_storage_buffer_8bit
        && ctx.profile.support_descriptor_aliasing
    {
        let s8_ty = ctx.s8_id;
        let conv = ctx.op_s_convert(s8_ty, value);
        let td = ctx.storage_types.s8;
        write_storage(ctx, arena, binding, offset, conv, td, 1, |s| s.s8, 0);
    } else {
        let bit_off = ctx.bit_offset8(arena, offset);
        let eight = ctx.const_u32(8);
        write_storage_by_cas_loop(ctx, arena, binding, offset, value, bit_off, eight);
    }
}

pub fn emit_write_storage_u16(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    binding: Value,
    offset: Value,
    value: Id,
) {
    if ctx.profile.support_int16
        && ctx.profile.support_storage_buffer_16bit
        && ctx.profile.support_descriptor_aliasing
    {
        let u16_ty = ctx.u16_id;
        let conv = ctx.op_s_convert(u16_ty, value);
        let td = ctx.storage_types.u16;
        write_storage(ctx, arena, binding, offset, conv, td, 2, |s| s.u16, 0);
    } else {
        let bit_off = ctx.bit_offset16(arena, offset);
        let sixteen = ctx.const_u32(16);
        write_storage_by_cas_loop(ctx, arena, binding, offset, value, bit_off, sixteen);
    }
}

pub fn emit_write_storage_s16(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    binding: Value,
    offset: Value,
    value: Id,
) {
    if ctx.profile.support_int16
        && ctx.profile.support_storage_buffer_16bit
        && ctx.profile.support_descriptor_aliasing
    {
        let s16_ty = ctx.s16_id;
        let conv = ctx.op_s_convert(s16_ty, value);
        let td = ctx.storage_types.s16;
        write_storage(ctx, arena, binding, offset, conv, td, 2, |s| s.s16, 0);
    } else {
        let bit_off = ctx.bit_offset16(arena, offset);
        let sixteen = ctx.const_u32(16);
        write_storage_by_cas_loop(ctx, arena, binding, offset, value, bit_off, sixteen);
    }
}

pub fn emit_write_storage32(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    binding: Value,
    offset: Value,
    value: Id,
) {
    write_storage32(ctx, arena, binding, offset, value, 0);
}

pub fn emit_write_storage64(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    binding: Value,
    offset: Value,
    value: Id,
) {
    let u32_1 = ctx.u32[1];
    if vector_view_is_exact(ctx, arena, offset, 8) {
        let td = ctx.storage_types.u32x2;
        write_storage(ctx, arena, binding, offset, value, td, 8, |s| s.u32x2, 0);
    } else if offset.is_immediate(arena) {
        for index in 0..2u32 {
            let elem = ctx.op_composite_extract(u32_1, value, &[index]);
            write_storage32(ctx, arena, binding, offset, elem, index);
        }
    } else {
        let base = storage_index(ctx, arena, offset, 4, 0);
        for index in 0..2u32 {
            let elem = ctx.op_composite_extract(u32_1, value, &[index]);
            let word_idx = if index == 0 {
                base
            } else {
                let c = ctx.const_u32(index);
                ctx.op_i_add(u32_1, base, c)
            };
            write_storage32_at(ctx, arena, binding, word_idx, elem);
        }
    }
}

pub fn emit_write_storage128(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    binding: Value,
    offset: Value,
    value: Id,
) {
    let u32_1 = ctx.u32[1];
    if vector_view_is_exact(ctx, arena, offset, 16) {
        let td = ctx.storage_types.u32x4;
        write_storage(ctx, arena, binding, offset, value, td, 16, |s| s.u32x4, 0);
    } else if offset.is_immediate(arena) {
        for index in 0..4u32 {
            let elem = ctx.op_composite_extract(u32_1, value, &[index]);
            write_storage32(ctx, arena, binding, offset, elem, index);
        }
    } else {
        let base = storage_index(ctx, arena, offset, 4, 0);
        for index in 0..4u32 {
            let elem = ctx.op_composite_extract(u32_1, value, &[index]);
            let word_idx = if index == 0 {
                base
            } else {
                let c = ctx.const_u32(index);
                ctx.op_i_add(u32_1, base, c)
            };
            write_storage32_at(ctx, arena, binding, word_idx, elem);
        }
    }
}
