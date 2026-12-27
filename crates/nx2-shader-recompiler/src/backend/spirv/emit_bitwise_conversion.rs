//! SPIR-V bitwise conversion and pack/unpack emitters (ported from upstream `emit_spirv_bitwise_conversion.cpp`).

use crate::backend::sirit::Id;
use crate::backend::spirv::emit_context::EmitContext;
use crate::exception::throw_not_implemented;

pub fn emit_bit_cast_u16_f16(_ctx: &mut EmitContext<'_>) {
    throw_not_implemented("SPIR-V Instruction");
}

pub fn emit_bit_cast_u32_f32(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    let ty = ctx.u32[1];
    ctx.op_bitcast(ty, value)
}

pub fn emit_bit_cast_u64_f64(_ctx: &mut EmitContext<'_>) {
    throw_not_implemented("SPIR-V Instruction");
}

pub fn emit_bit_cast_f16_u16(_ctx: &mut EmitContext<'_>) {
    throw_not_implemented("SPIR-V Instruction");
}

pub fn emit_bit_cast_f32_u32(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    let ty = ctx.f32[1];
    ctx.op_bitcast(ty, value)
}

pub fn emit_bit_cast_f64_u64(_ctx: &mut EmitContext<'_>) {
    throw_not_implemented("SPIR-V Instruction");
}

pub fn emit_pack_uint_2x32(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    let ty = ctx.u64_id;
    ctx.op_bitcast(ty, value)
}

pub fn emit_unpack_uint_2x32(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    let ty = ctx.u32[2];
    ctx.op_bitcast(ty, value)
}

pub fn emit_pack_float_2x16(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    let ty = ctx.u32[1];
    ctx.op_bitcast(ty, value)
}

pub fn emit_unpack_float_2x16(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    let ty = ctx.f16[2];
    ctx.op_bitcast(ty, value)
}

pub fn emit_pack_half_2x16(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    let ty = ctx.u32[1];
    ctx.op_pack_half_2x16(ty, value)
}

pub fn emit_unpack_half_2x16(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    let ty = ctx.f32[2];
    ctx.op_unpack_half_2x16(ty, value)
}

pub fn emit_pack_double_2x32(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    let ty = ctx.f64[1];
    ctx.op_bitcast(ty, value)
}

pub fn emit_unpack_double_2x32(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    let ty = ctx.u32[2];
    ctx.op_bitcast(ty, value)
}
