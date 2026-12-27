//! SPIR-V composite construct/extract/insert emitters (ported from upstream `emit_spirv_composite.cpp`).

use crate::backend::sirit::Id;
use crate::backend::spirv::emit_context::EmitContext;
use crate::exception::throw_not_implemented;

pub fn emit_composite_construct_u32x2(ctx: &mut EmitContext<'_>, e1: Id, e2: Id) -> Id {
    let ty = ctx.u32[2];
    ctx.op_composite_construct(ty, &[e1, e2])
}

pub fn emit_composite_construct_u32x3(ctx: &mut EmitContext<'_>, e1: Id, e2: Id, e3: Id) -> Id {
    let ty = ctx.u32[3];
    ctx.op_composite_construct(ty, &[e1, e2, e3])
}

pub fn emit_composite_construct_u32x4(
    ctx: &mut EmitContext<'_>,
    e1: Id,
    e2: Id,
    e3: Id,
    e4: Id,
) -> Id {
    let ty = ctx.u32[4];
    ctx.op_composite_construct(ty, &[e1, e2, e3, e4])
}

pub fn emit_composite_extract_u32x2(ctx: &mut EmitContext<'_>, composite: Id, index: u32) -> Id {
    let ty = ctx.u32[1];
    ctx.op_composite_extract(ty, composite, &[index])
}

pub fn emit_composite_extract_u32x3(ctx: &mut EmitContext<'_>, composite: Id, index: u32) -> Id {
    let ty = ctx.u32[1];
    ctx.op_composite_extract(ty, composite, &[index])
}

pub fn emit_composite_extract_u32x4(ctx: &mut EmitContext<'_>, composite: Id, index: u32) -> Id {
    let ty = ctx.u32[1];
    ctx.op_composite_extract(ty, composite, &[index])
}

pub fn emit_composite_insert_u32x2(
    ctx: &mut EmitContext<'_>,
    composite: Id,
    object: Id,
    index: u32,
) -> Id {
    let ty = ctx.u32[2];
    ctx.op_composite_insert(ty, object, composite, &[index])
}

pub fn emit_composite_insert_u32x3(
    ctx: &mut EmitContext<'_>,
    composite: Id,
    object: Id,
    index: u32,
) -> Id {
    let ty = ctx.u32[3];
    ctx.op_composite_insert(ty, object, composite, &[index])
}

pub fn emit_composite_insert_u32x4(
    ctx: &mut EmitContext<'_>,
    composite: Id,
    object: Id,
    index: u32,
) -> Id {
    let ty = ctx.u32[4];
    ctx.op_composite_insert(ty, object, composite, &[index])
}

pub fn emit_composite_construct_f16x2(ctx: &mut EmitContext<'_>, e1: Id, e2: Id) -> Id {
    let ty = ctx.f16[2];
    ctx.op_composite_construct(ty, &[e1, e2])
}

pub fn emit_composite_construct_f16x3(ctx: &mut EmitContext<'_>, e1: Id, e2: Id, e3: Id) -> Id {
    let ty = ctx.f16[3];
    ctx.op_composite_construct(ty, &[e1, e2, e3])
}

pub fn emit_composite_construct_f16x4(
    ctx: &mut EmitContext<'_>,
    e1: Id,
    e2: Id,
    e3: Id,
    e4: Id,
) -> Id {
    let ty = ctx.f16[4];
    ctx.op_composite_construct(ty, &[e1, e2, e3, e4])
}

pub fn emit_composite_extract_f16x2(ctx: &mut EmitContext<'_>, composite: Id, index: u32) -> Id {
    let ty = ctx.f16[1];
    ctx.op_composite_extract(ty, composite, &[index])
}

pub fn emit_composite_extract_f16x3(ctx: &mut EmitContext<'_>, composite: Id, index: u32) -> Id {
    let ty = ctx.f16[1];
    ctx.op_composite_extract(ty, composite, &[index])
}

pub fn emit_composite_extract_f16x4(ctx: &mut EmitContext<'_>, composite: Id, index: u32) -> Id {
    let ty = ctx.f16[1];
    ctx.op_composite_extract(ty, composite, &[index])
}

pub fn emit_composite_insert_f16x2(
    ctx: &mut EmitContext<'_>,
    composite: Id,
    object: Id,
    index: u32,
) -> Id {
    let ty = ctx.f16[2];
    ctx.op_composite_insert(ty, object, composite, &[index])
}

pub fn emit_composite_insert_f16x3(
    ctx: &mut EmitContext<'_>,
    composite: Id,
    object: Id,
    index: u32,
) -> Id {
    let ty = ctx.f16[3];
    ctx.op_composite_insert(ty, object, composite, &[index])
}

pub fn emit_composite_insert_f16x4(
    ctx: &mut EmitContext<'_>,
    composite: Id,
    object: Id,
    index: u32,
) -> Id {
    let ty = ctx.f16[4];
    ctx.op_composite_insert(ty, object, composite, &[index])
}

pub fn emit_composite_construct_f32x2(ctx: &mut EmitContext<'_>, e1: Id, e2: Id) -> Id {
    let ty = ctx.f32[2];
    ctx.op_composite_construct(ty, &[e1, e2])
}

pub fn emit_composite_construct_f32x3(ctx: &mut EmitContext<'_>, e1: Id, e2: Id, e3: Id) -> Id {
    let ty = ctx.f32[3];
    ctx.op_composite_construct(ty, &[e1, e2, e3])
}

pub fn emit_composite_construct_f32x4(
    ctx: &mut EmitContext<'_>,
    e1: Id,
    e2: Id,
    e3: Id,
    e4: Id,
) -> Id {
    let ty = ctx.f32[4];
    ctx.op_composite_construct(ty, &[e1, e2, e3, e4])
}

pub fn emit_composite_extract_f32x2(ctx: &mut EmitContext<'_>, composite: Id, index: u32) -> Id {
    let ty = ctx.f32[1];
    ctx.op_composite_extract(ty, composite, &[index])
}

pub fn emit_composite_extract_f32x3(ctx: &mut EmitContext<'_>, composite: Id, index: u32) -> Id {
    let ty = ctx.f32[1];
    ctx.op_composite_extract(ty, composite, &[index])
}

pub fn emit_composite_extract_f32x4(ctx: &mut EmitContext<'_>, composite: Id, index: u32) -> Id {
    let ty = ctx.f32[1];
    ctx.op_composite_extract(ty, composite, &[index])
}

pub fn emit_composite_insert_f32x2(
    ctx: &mut EmitContext<'_>,
    composite: Id,
    object: Id,
    index: u32,
) -> Id {
    let ty = ctx.f32[2];
    ctx.op_composite_insert(ty, object, composite, &[index])
}

pub fn emit_composite_insert_f32x3(
    ctx: &mut EmitContext<'_>,
    composite: Id,
    object: Id,
    index: u32,
) -> Id {
    let ty = ctx.f32[3];
    ctx.op_composite_insert(ty, object, composite, &[index])
}

pub fn emit_composite_insert_f32x4(
    ctx: &mut EmitContext<'_>,
    composite: Id,
    object: Id,
    index: u32,
) -> Id {
    let ty = ctx.f32[4];
    ctx.op_composite_insert(ty, object, composite, &[index])
}

pub fn emit_composite_construct_f64x2(_ctx: &mut EmitContext<'_>) {
    throw_not_implemented("SPIR-V Instruction");
}

pub fn emit_composite_construct_f64x3(_ctx: &mut EmitContext<'_>) {
    throw_not_implemented("SPIR-V Instruction");
}

pub fn emit_composite_construct_f64x4(_ctx: &mut EmitContext<'_>) {
    throw_not_implemented("SPIR-V Instruction");
}

pub fn emit_composite_extract_f64x2(_ctx: &mut EmitContext<'_>) {
    throw_not_implemented("SPIR-V Instruction");
}

pub fn emit_composite_extract_f64x3(_ctx: &mut EmitContext<'_>) {
    throw_not_implemented("SPIR-V Instruction");
}

pub fn emit_composite_extract_f64x4(_ctx: &mut EmitContext<'_>) {
    throw_not_implemented("SPIR-V Instruction");
}

pub fn emit_composite_insert_f64x2(
    ctx: &mut EmitContext<'_>,
    composite: Id,
    object: Id,
    index: u32,
) -> Id {
    let ty = ctx.f64[2];
    ctx.op_composite_insert(ty, object, composite, &[index])
}

pub fn emit_composite_insert_f64x3(
    ctx: &mut EmitContext<'_>,
    composite: Id,
    object: Id,
    index: u32,
) -> Id {
    let ty = ctx.f64[3];
    ctx.op_composite_insert(ty, object, composite, &[index])
}

pub fn emit_composite_insert_f64x4(
    ctx: &mut EmitContext<'_>,
    composite: Id,
    object: Id,
    index: u32,
) -> Id {
    let ty = ctx.f64[4];
    ctx.op_composite_insert(ty, object, composite, &[index])
}
