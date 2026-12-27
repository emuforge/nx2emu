//! SPIR-V image atomic emitters (ported from upstream `emit_spirv_image_atomic.cpp`).

use crate::backend::sirit::{Id, Module, spv};
use crate::backend::spirv::emit_context::EmitContext;
use crate::exception::throw_not_implemented;
use crate::frontend::ir::{InstRef, IrArena, TextureInstInfo, Value};
use crate::shader_info::TextureType;

fn image_id(ctx: &EmitContext<'_>, info: TextureInstInfo) -> Id {
    let idx = info.descriptor_index() as usize;
    if info.ty() == TextureType::Buffer { ctx.image_buffers[idx].id } else { ctx.images[idx].id }
}

fn atomic_args(ctx: &mut EmitContext<'_>) -> (Id, Id) {
    let scope = ctx.const_u32(spv::Scope::Device as u32);
    let semantics = ctx.u32_zero_value;
    (scope, semantics)
}

fn image_atomic_u32(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    inst: InstRef,
    index: Value,
    coords: Id,
    value: Id,
    atomic_fn: fn(&mut Module, Id, Id, Id, Id, Id) -> Id,
) -> Id {
    let index = index.resolve(arena);
    if !index.is_empty() && (!index.is_immediate(arena) || index.u32(arena) != 0) {
        throw_not_implemented("Image indexing");
    }
    let info = arena.inst(inst).texture_inst_info();
    let image = image_id(ctx, info);
    let sample_zero = ctx.const_u32(0);
    let img_u32 = ctx.image_u32;
    let pointer = ctx.op_image_texel_pointer(img_u32, image, coords, sample_zero);
    let (scope, semantics) = atomic_args(ctx);
    let u32_ty = ctx.u32[1];
    atomic_fn(&mut ctx.module, u32_ty, pointer, scope, semantics, value)
}

pub fn emit_image_atomic_iadd32(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    inst: InstRef,
    index: Value,
    coords: Id,
    value: Id,
) -> Id {
    image_atomic_u32(ctx, arena, inst, index, coords, value, Module::op_atomic_i_add)
}

pub fn emit_image_atomic_smin32(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    inst: InstRef,
    index: Value,
    coords: Id,
    value: Id,
) -> Id {
    image_atomic_u32(ctx, arena, inst, index, coords, value, Module::op_atomic_s_min)
}

pub fn emit_image_atomic_umin32(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    inst: InstRef,
    index: Value,
    coords: Id,
    value: Id,
) -> Id {
    image_atomic_u32(ctx, arena, inst, index, coords, value, Module::op_atomic_u_min)
}

pub fn emit_image_atomic_smax32(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    inst: InstRef,
    index: Value,
    coords: Id,
    value: Id,
) -> Id {
    image_atomic_u32(ctx, arena, inst, index, coords, value, Module::op_atomic_s_max)
}

pub fn emit_image_atomic_umax32(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    inst: InstRef,
    index: Value,
    coords: Id,
    value: Id,
) -> Id {
    image_atomic_u32(ctx, arena, inst, index, coords, value, Module::op_atomic_u_max)
}

pub fn emit_image_atomic_inc32(
    _ctx: &mut EmitContext<'_>,
    _arena: &IrArena,
    _inst: InstRef,
    _index: Value,
    _coords: Id,
    _value: Id,
) -> Id {
    throw_not_implemented("SPIR-V Instruction");
}

pub fn emit_image_atomic_dec32(
    _ctx: &mut EmitContext<'_>,
    _arena: &IrArena,
    _inst: InstRef,
    _index: Value,
    _coords: Id,
    _value: Id,
) -> Id {
    throw_not_implemented("SPIR-V Instruction");
}

pub fn emit_image_atomic_and32(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    inst: InstRef,
    index: Value,
    coords: Id,
    value: Id,
) -> Id {
    image_atomic_u32(ctx, arena, inst, index, coords, value, Module::op_atomic_and)
}

pub fn emit_image_atomic_or32(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    inst: InstRef,
    index: Value,
    coords: Id,
    value: Id,
) -> Id {
    image_atomic_u32(ctx, arena, inst, index, coords, value, Module::op_atomic_or)
}

pub fn emit_image_atomic_xor32(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    inst: InstRef,
    index: Value,
    coords: Id,
    value: Id,
) -> Id {
    image_atomic_u32(ctx, arena, inst, index, coords, value, Module::op_atomic_xor)
}

pub fn emit_image_atomic_exchange32(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    inst: InstRef,
    index: Value,
    coords: Id,
    value: Id,
) -> Id {
    image_atomic_u32(ctx, arena, inst, index, coords, value, Module::op_atomic_exchange)
}

pub fn emit_unimplemented_image_atomic(_ctx: &mut EmitContext<'_>) -> Id {
    throw_not_implemented("SPIR-V Instruction");
}
