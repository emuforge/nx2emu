//! SPIR-V select emitters (ported from upstream `emit_spirv_select.cpp`).

use crate::backend::sirit::Id;
use crate::backend::spirv::emit_context::EmitContext;
use crate::exception::throw_not_implemented;

pub fn emit_select_u1(ctx: &mut EmitContext<'_>, cond: Id, true_val: Id, false_val: Id) -> Id {
    let ty = ctx.u1;
    ctx.op_select(ty, cond, true_val, false_val)
}

pub fn emit_select_u8(_ctx: &mut EmitContext<'_>, _cond: Id, _t: Id, _f: Id) -> Id {
    throw_not_implemented("SPIR-V Instruction");
}

pub fn emit_select_u16(ctx: &mut EmitContext<'_>, cond: Id, true_val: Id, false_val: Id) -> Id {
    let ty = ctx.u16_id;
    ctx.op_select(ty, cond, true_val, false_val)
}

pub fn emit_select_u32(ctx: &mut EmitContext<'_>, cond: Id, true_val: Id, false_val: Id) -> Id {
    let ty = ctx.u32[1];
    ctx.op_select(ty, cond, true_val, false_val)
}

pub fn emit_select_u64(ctx: &mut EmitContext<'_>, cond: Id, true_val: Id, false_val: Id) -> Id {
    let ty = ctx.u64_id;
    ctx.op_select(ty, cond, true_val, false_val)
}

pub fn emit_select_f16(ctx: &mut EmitContext<'_>, cond: Id, true_val: Id, false_val: Id) -> Id {
    let ty = ctx.f16[1];
    ctx.op_select(ty, cond, true_val, false_val)
}

pub fn emit_select_f32(ctx: &mut EmitContext<'_>, cond: Id, true_val: Id, false_val: Id) -> Id {
    let ty = ctx.f32[1];
    ctx.op_select(ty, cond, true_val, false_val)
}

pub fn emit_select_f64(ctx: &mut EmitContext<'_>, cond: Id, true_val: Id, false_val: Id) -> Id {
    let ty = ctx.f64[1];
    ctx.op_select(ty, cond, true_val, false_val)
}
