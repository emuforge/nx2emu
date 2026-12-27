//! SPIR-V logical emitters (ported from upstream `emit_spirv_logical.cpp`).

use crate::backend::sirit::Id;
use crate::backend::spirv::emit_context::EmitContext;

pub fn emit_logical_or(ctx: &mut EmitContext<'_>, a: Id, b: Id) -> Id {
    let u1 = ctx.u1;
    ctx.op_logical_or(u1, a, b)
}

pub fn emit_logical_and(ctx: &mut EmitContext<'_>, a: Id, b: Id) -> Id {
    let u1 = ctx.u1;
    ctx.op_logical_and(u1, a, b)
}

pub fn emit_logical_xor(ctx: &mut EmitContext<'_>, a: Id, b: Id) -> Id {
    let u1 = ctx.u1;
    ctx.op_logical_not_equal(u1, a, b)
}

pub fn emit_logical_not(ctx: &mut EmitContext<'_>, value: Id) -> Id {
    let u1 = ctx.u1;
    ctx.op_logical_not(u1, value)
}
