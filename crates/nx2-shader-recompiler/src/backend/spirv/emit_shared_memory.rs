//! SPIR-V shared memory load/store emitters (ported from upstream `emit_spirv_shared_memory.cpp`).

use crate::backend::sirit::Id;
use crate::backend::spirv::emit_context::EmitContext;

fn pointer(ctx: &mut EmitContext<'_>, pointer_type: Id, array: Id, offset: Id, shift: u32) -> Id {
    let shift_id = ctx.const_u32(shift);
    let u32_ty = ctx.u32[1];
    let index = ctx.op_shift_right_arithmetic(u32_ty, offset, shift_id);
    let zero = ctx.u32_zero_value;
    ctx.op_access_chain(pointer_type, array, &[zero, index])
}

fn word(ctx: &mut EmitContext<'_>, offset: Id) -> Id {
    let shift_id = ctx.const_u32(2);
    let u32_ty = ctx.u32[1];
    let index = ctx.op_shift_right_arithmetic(u32_ty, offset, shift_id);
    let ptr_ty = ctx.shared_u32;
    let mem = ctx.shared_memory_u32;
    let ptr = ctx.op_access_chain(ptr_ty, mem, &[index]);
    ctx.load_shared(u32_ty, ptr)
}

fn extract_args(ctx: &mut EmitContext<'_>, offset: Id, mask: u32, count: u32) -> (Id, Id) {
    let u32_ty = ctx.u32[1];
    let three = ctx.const_u32(3);
    let mask_id = ctx.const_u32(mask);
    let shift = ctx.op_shift_left_logical(u32_ty, offset, three);
    let bit = ctx.op_bitwise_and(u32_ty, shift, mask_id);
    let count_id = ctx.const_u32(count);
    (bit, count_id)
}

pub fn emit_load_shared_u8(ctx: &mut EmitContext<'_>, offset: Id) -> Id {
    let u32_ty = ctx.u32[1];
    if ctx.uses_explicit_workgroup_layout {
        let ptr_ty = ctx.shared_u8;
        let mem = ctx.shared_memory_u8;
        let zero = ctx.u32_zero_value;
        let ptr = ctx.op_access_chain(ptr_ty, mem, &[zero, offset]);
        let u8_ty = ctx.u8_id;
        let loaded = ctx.load_shared(u8_ty, ptr);
        ctx.op_u_convert(u32_ty, loaded)
    } else {
        let (bit, count) = extract_args(ctx, offset, 24, 8);
        let w = word(ctx, offset);
        ctx.op_bit_field_u_extract(u32_ty, w, bit, count)
    }
}

pub fn emit_load_shared_s8(ctx: &mut EmitContext<'_>, offset: Id) -> Id {
    let u32_ty = ctx.u32[1];
    if ctx.uses_explicit_workgroup_layout {
        let ptr_ty = ctx.shared_u8;
        let mem = ctx.shared_memory_u8;
        let zero = ctx.u32_zero_value;
        let ptr = ctx.op_access_chain(ptr_ty, mem, &[zero, offset]);
        let u8_ty = ctx.u8_id;
        let loaded = ctx.load_shared(u8_ty, ptr);
        ctx.op_s_convert(u32_ty, loaded)
    } else {
        let (bit, count) = extract_args(ctx, offset, 24, 8);
        let w = word(ctx, offset);
        ctx.op_bit_field_s_extract(u32_ty, w, bit, count)
    }
}

pub fn emit_load_shared_u16(ctx: &mut EmitContext<'_>, offset: Id) -> Id {
    let u32_ty = ctx.u32[1];
    if ctx.uses_explicit_workgroup_layout {
        let ptr_ty = ctx.shared_u16;
        let mem = ctx.shared_memory_u16;
        let ptr = pointer(ctx, ptr_ty, mem, offset, 1);
        let u16_ty = ctx.u16_id;
        let loaded = ctx.load_shared(u16_ty, ptr);
        ctx.op_u_convert(u32_ty, loaded)
    } else {
        let (bit, count) = extract_args(ctx, offset, 16, 16);
        let w = word(ctx, offset);
        ctx.op_bit_field_u_extract(u32_ty, w, bit, count)
    }
}

pub fn emit_load_shared_s16(ctx: &mut EmitContext<'_>, offset: Id) -> Id {
    let u32_ty = ctx.u32[1];
    if ctx.uses_explicit_workgroup_layout {
        let ptr_ty = ctx.shared_u16;
        let mem = ctx.shared_memory_u16;
        let ptr = pointer(ctx, ptr_ty, mem, offset, 1);
        let u16_ty = ctx.u16_id;
        let loaded = ctx.load_shared(u16_ty, ptr);
        ctx.op_s_convert(u32_ty, loaded)
    } else {
        let (bit, count) = extract_args(ctx, offset, 16, 16);
        let w = word(ctx, offset);
        ctx.op_bit_field_s_extract(u32_ty, w, bit, count)
    }
}

pub fn emit_load_shared_u32(ctx: &mut EmitContext<'_>, offset: Id) -> Id {
    if ctx.uses_explicit_workgroup_layout {
        let ptr_ty = ctx.shared_u32;
        let mem = ctx.shared_memory_u32;
        let ptr = pointer(ctx, ptr_ty, mem, offset, 2);
        let u32_ty = ctx.u32[1];
        ctx.load_shared(u32_ty, ptr)
    } else {
        word(ctx, offset)
    }
}

pub fn emit_load_shared_u64(ctx: &mut EmitContext<'_>, offset: Id) -> Id {
    let u32x2 = ctx.u32[2];
    if ctx.uses_explicit_workgroup_layout {
        let ptr_ty = ctx.shared_u32x2;
        let mem = ctx.shared_memory_u32x2;
        let ptr = pointer(ctx, ptr_ty, mem, offset, 3);
        ctx.load_shared(u32x2, ptr)
    } else {
        let u32_ty = ctx.u32[1];
        let shift_id = ctx.const_u32(2);
        let one = ctx.const_u32(1);
        let base_index = ctx.op_shift_right_arithmetic(u32_ty, offset, shift_id);
        let next_index = ctx.op_i_add(u32_ty, base_index, one);
        let ptr_ty = ctx.shared_u32;
        let mem = ctx.shared_memory_u32;
        let lhs_ptr = ctx.op_access_chain(ptr_ty, mem, &[base_index]);
        let rhs_ptr = ctx.op_access_chain(ptr_ty, mem, &[next_index]);
        let lhs = ctx.load_shared(u32_ty, lhs_ptr);
        let rhs = ctx.load_shared(u32_ty, rhs_ptr);
        ctx.op_composite_construct(u32x2, &[lhs, rhs])
    }
}

pub fn emit_load_shared_u128(ctx: &mut EmitContext<'_>, offset: Id) -> Id {
    let u32x4 = ctx.u32[4];
    if ctx.uses_explicit_workgroup_layout {
        let ptr_ty = ctx.shared_u32x4;
        let mem = ctx.shared_memory_u32x4;
        let ptr = pointer(ctx, ptr_ty, mem, offset, 4);
        return ctx.load_shared(u32x4, ptr);
    }
    let u32_ty = ctx.u32[1];
    let shift_id = ctx.const_u32(2);
    let base_index = ctx.op_shift_right_arithmetic(u32_ty, offset, shift_id);
    let ptr_ty = ctx.shared_u32;
    let mem = ctx.shared_memory_u32;
    let mut values = [Id::INVALID; 4];
    for (i, slot) in values.iter_mut().enumerate() {
        let idx = if i == 0 {
            base_index
        } else {
            let c = ctx.const_u32(i as u32);
            ctx.op_i_add(u32_ty, base_index, c)
        };
        let ptr = ctx.op_access_chain(ptr_ty, mem, &[idx]);
        *slot = ctx.load_shared(u32_ty, ptr);
    }
    ctx.op_composite_construct(u32x4, &values)
}

pub fn emit_write_shared_u8(ctx: &mut EmitContext<'_>, offset: Id, value: Id) {
    if ctx.uses_explicit_workgroup_layout {
        let ptr_ty = ctx.shared_u8;
        let mem = ctx.shared_memory_u8;
        let zero = ctx.u32_zero_value;
        let ptr = ctx.op_access_chain(ptr_ty, mem, &[zero, offset]);
        let u8_ty = ctx.u8_id;
        let conv = ctx.op_u_convert(u8_ty, value);
        ctx.store_shared(ptr, conv);
    } else {
        let void_id = ctx.void_id;
        let func = ctx.shared_store_u8_func;
        let _ = ctx.op_function_call(void_id, func, &[offset, value]);
    }
}

pub fn emit_write_shared_u16(ctx: &mut EmitContext<'_>, offset: Id, value: Id) {
    if ctx.uses_explicit_workgroup_layout {
        let ptr_ty = ctx.shared_u16;
        let mem = ctx.shared_memory_u16;
        let ptr = pointer(ctx, ptr_ty, mem, offset, 1);
        let u16_ty = ctx.u16_id;
        let conv = ctx.op_u_convert(u16_ty, value);
        ctx.store_shared(ptr, conv);
    } else {
        let void_id = ctx.void_id;
        let func = ctx.shared_store_u16_func;
        let _ = ctx.op_function_call(void_id, func, &[offset, value]);
    }
}

pub fn emit_write_shared_u32(ctx: &mut EmitContext<'_>, offset: Id, value: Id) {
    let ptr = if ctx.uses_explicit_workgroup_layout {
        let ptr_ty = ctx.shared_u32;
        let mem = ctx.shared_memory_u32;
        pointer(ctx, ptr_ty, mem, offset, 2)
    } else {
        let u32_ty = ctx.u32[1];
        let shift = ctx.const_u32(2);
        let word_offset = ctx.op_shift_right_arithmetic(u32_ty, offset, shift);
        let ptr_ty = ctx.shared_u32;
        let mem = ctx.shared_memory_u32;
        ctx.op_access_chain(ptr_ty, mem, &[word_offset])
    };
    ctx.store_shared(ptr, value);
}

pub fn emit_write_shared_u64(ctx: &mut EmitContext<'_>, offset: Id, value: Id) {
    if ctx.uses_explicit_workgroup_layout {
        let ptr_ty = ctx.shared_u32x2;
        let mem = ctx.shared_memory_u32x2;
        let ptr = pointer(ctx, ptr_ty, mem, offset, 3);
        ctx.store_shared(ptr, value);
        return;
    }
    let u32_ty = ctx.u32[1];
    let shift = ctx.const_u32(2);
    let one = ctx.const_u32(1);
    let word_offset = ctx.op_shift_right_arithmetic(u32_ty, offset, shift);
    let next_offset = ctx.op_i_add(u32_ty, word_offset, one);
    let ptr_ty = ctx.shared_u32;
    let mem = ctx.shared_memory_u32;
    let lhs_ptr = ctx.op_access_chain(ptr_ty, mem, &[word_offset]);
    let rhs_ptr = ctx.op_access_chain(ptr_ty, mem, &[next_offset]);
    let v0 = ctx.op_composite_extract(u32_ty, value, &[0]);
    let v1 = ctx.op_composite_extract(u32_ty, value, &[1]);
    ctx.store_shared(lhs_ptr, v0);
    ctx.store_shared(rhs_ptr, v1);
}

pub fn emit_write_shared_u128(ctx: &mut EmitContext<'_>, offset: Id, value: Id) {
    if ctx.uses_explicit_workgroup_layout {
        let ptr_ty = ctx.shared_u32x4;
        let mem = ctx.shared_memory_u32x4;
        let ptr = pointer(ctx, ptr_ty, mem, offset, 4);
        ctx.store_shared(ptr, value);
        return;
    }
    let u32_ty = ctx.u32[1];
    let shift = ctx.const_u32(2);
    let base_index = ctx.op_shift_right_arithmetic(u32_ty, offset, shift);
    let ptr_ty = ctx.shared_u32;
    let mem = ctx.shared_memory_u32;
    for i in 0..4u32 {
        let idx = if i == 0 {
            base_index
        } else {
            let c = ctx.const_u32(i);
            ctx.op_i_add(u32_ty, base_index, c)
        };
        let ptr = ctx.op_access_chain(ptr_ty, mem, &[idx]);
        let elem = ctx.op_composite_extract(u32_ty, value, &[i]);
        ctx.store_shared(ptr, elem);
    }
}
