//! SPIR-V constant buffer, attribute, patch, fragment output, and system-value emitters
//! (ported from upstream `emit_spirv_context_get_set.cpp`).

use crate::backend::sirit::{Id, spv, valid_id};
use crate::backend::spirv::emit_context::{EmitContext, InputGenericLoadOp, UniformDefinitions};
use crate::exception::{throw_logic_error, throw_not_implemented};
use crate::frontend::ir::{Attribute, IrArena, Patch, Value};
use crate::runtime_info::AttributeType;
use crate::stage::Stage;

fn load_mesh_emulation_base(ctx: &mut EmitContext<'_>) -> Id {
    let u32_1 = ctx.u32[1];
    let ptr_ty = ctx.type_pointer(spv::StorageClass::PushConstant, u32_1);
    let pc = ctx.rescaling_push_constants;
    let member = ctx.const_u32(ctx.mesh_base_member_index);
    let ptr = ctx.op_access_chain(ptr_ty, pc, &[member]);
    ctx.op_load(u32_1, ptr, &[])
}

fn load_primitive_id(ctx: &mut EmitContext<'_>) -> Id {
    let u32_1 = ctx.u32[1];
    let prim = ctx.primitive_id;
    let id = ctx.op_load(u32_1, prim, &[]);
    if ctx.runtime_info.mesh_primitive_id_base {
        let base = load_mesh_emulation_base(ctx);
        ctx.op_i_add(u32_1, id, base)
    } else {
        id
    }
}

fn attr_pointer(
    ctx: &mut EmitContext<'_>,
    pointer_type: Id,
    vertex: Id,
    base: Id,
    extra: &[Id],
) -> Id {
    let mut indices = Vec::with_capacity(extra.len() + 1);
    if matches!(ctx.stage, Stage::TessellationControl | Stage::TessellationEval | Stage::Geometry) {
        indices.push(vertex);
    }
    indices.extend_from_slice(extra);
    ctx.op_access_chain(pointer_type, base, &indices)
}

fn output_access_chain(ctx: &mut EmitContext<'_>, result_type: Id, base: Id, extra: &[Id]) -> Id {
    let mut indices = Vec::with_capacity(extra.len() + 1);
    if ctx.stage == Stage::TessellationControl {
        let u32_1 = ctx.u32[1];
        let inv_var = ctx.invocation_id;
        let inv_id = ctx.op_load(u32_1, inv_var, &[]);
        indices.push(inv_id);
    }
    indices.extend_from_slice(extra);
    ctx.op_access_chain(result_type, base, &indices)
}

struct OutAttr {
    pointer: Id,
    ty: Id,
}

fn output_attr_pointer(ctx: &mut EmitContext<'_>, attr: Attribute) -> Option<OutAttr> {
    if attr.is_generic() {
        let index = attr.generic_index() as usize;
        let element = attr.generic_element();
        let info = ctx.output_generics[index][element as usize];
        if !valid_id(info.id) {
            return None;
        }
        if info.num_components == 1 {
            return Some(OutAttr { pointer: info.id, ty: Id::INVALID });
        }
        let index_element = element - info.first_element;
        let index_id = ctx.const_u32(index_element);
        let out_f32 = ctx.output_f32;
        return Some(OutAttr {
            pointer: output_access_chain(ctx, out_f32, info.id, &[index_id]),
            ty: Id::INVALID,
        });
    }

    match attr {
        Attribute::PointSize => Some(OutAttr { pointer: ctx.output_point_size, ty: Id::INVALID }),
        Attribute::PositionX
        | Attribute::PositionY
        | Attribute::PositionZ
        | Attribute::PositionW => {
            let element = attr.as_u32() % 4;
            let element_id = ctx.const_u32(element);
            let out_f32 = ctx.output_f32;
            let out_pos = ctx.output_position;
            Some(OutAttr {
                pointer: output_access_chain(ctx, out_f32, out_pos, &[element_id]),
                ty: Id::INVALID,
            })
        }
        Attribute::ClipDistance0
        | Attribute::ClipDistance1
        | Attribute::ClipDistance2
        | Attribute::ClipDistance3
        | Attribute::ClipDistance4
        | Attribute::ClipDistance5
        | Attribute::ClipDistance6
        | Attribute::ClipDistance7 => {
            let index = attr.as_u32() - Attribute::ClipDistance0.as_u32();
            if index >= ctx.profile.max_user_clip_distances {
                return None;
            }
            let clip_num = ctx.const_u32(index);
            let out_f32 = ctx.output_f32;
            let clip_dist = ctx.clip_distances;
            Some(OutAttr {
                pointer: output_access_chain(ctx, out_f32, clip_dist, &[clip_num]),
                ty: Id::INVALID,
            })
        }
        Attribute::Layer => {
            if ctx.profile.support_viewport_index_layer_non_geometry || ctx.stage == Stage::Geometry
            {
                Some(OutAttr { pointer: ctx.layer, ty: ctx.u32[1] })
            } else {
                None
            }
        }
        Attribute::ViewportIndex => {
            if !ctx.profile.support_multi_viewport {
                return None;
            }
            if ctx.profile.support_viewport_index_layer_non_geometry || ctx.stage == Stage::Geometry
            {
                Some(OutAttr { pointer: ctx.viewport_index, ty: ctx.u32[1] })
            } else {
                None
            }
        }
        Attribute::ViewportMask => {
            if !ctx.profile.support_viewport_mask {
                return None;
            }
            let out_u32 = ctx.output_u32;
            let vm = ctx.viewport_mask;
            let zero = ctx.u32_zero_value;
            let ptr = ctx.op_access_chain(out_u32, vm, &[zero]);
            Some(OutAttr { pointer: ptr, ty: ctx.u32[1] })
        }
        _ => throw_not_implemented(format!("Read attribute {attr}")),
    }
}

#[allow(clippy::too_many_arguments)]
fn get_cbuf(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    result_type: Id,
    member_fn: fn(&UniformDefinitions) -> Id,
    element_size: u32,
    binding: Value,
    offset: Value,
    indirect_func: Id,
) -> Id {
    let uniform_type = member_fn(&ctx.uniform_types);
    let buffer_offset = if offset.is_immediate(arena) {
        ctx.const_u32(offset.u32(arena) / element_size)
    } else if element_size > 1 {
        let shift = ctx.const_u32(element_size.trailing_zeros());
        let u32_1 = ctx.u32[1];
        let off = ctx.def(arena, offset);
        ctx.op_shift_right_logical(u32_1, off, shift)
    } else {
        ctx.def(arena, offset)
    };
    if !binding.is_immediate(arena) {
        let bind_id = ctx.def(arena, binding);
        return ctx.op_function_call(result_type, indirect_func, &[bind_id, buffer_offset]);
    }
    let cbuf = member_fn(&ctx.cbufs[binding.u32(arena) as usize]);
    let zero = ctx.u32_zero_value;
    let access_chain = ctx.op_access_chain(uniform_type, cbuf, &[zero, buffer_offset]);
    let val = ctx.op_load(result_type, access_chain, &[]);

    if offset.is_immediate(arena) || !ctx.profile.has_broken_robust {
        return val;
    }
    let bool_ty = ctx.type_bool();
    let limit = ctx.const_u32(0xffff);
    let cond = ctx.op_u_less_than_equal(bool_ty, buffer_offset, limit);
    let zero_val = ctx.constant_null(result_type);
    ctx.op_select(result_type, cond, val, zero_val)
}

fn get_cbuf_u32(ctx: &mut EmitContext<'_>, arena: &IrArena, binding: Value, offset: Value) -> Id {
    let ty = ctx.u32[1];
    let func = ctx.load_const_func_u32;
    get_cbuf(ctx, arena, ty, |u| u.u32, 4, binding, offset, func)
}

fn get_cbuf_u32x4(ctx: &mut EmitContext<'_>, arena: &IrArena, binding: Value, offset: Value) -> Id {
    let ty = ctx.u32[4];
    let func = ctx.load_const_func_u32x4;
    get_cbuf(ctx, arena, ty, |u| u.u32x4, 16, binding, offset, func)
}

fn get_cbuf_element(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    vector: Id,
    offset: Value,
    index_offset: u32,
) -> Id {
    let u32_1 = ctx.u32[1];
    if offset.is_immediate(arena) {
        let element = (offset.u32(arena) / 4) % 4 + index_offset;
        return ctx.op_composite_extract(u32_1, vector, &[element]);
    }
    let off = ctx.def(arena, offset);
    let two = ctx.const_u32(2);
    let three = ctx.const_u32(3);
    let shift = ctx.op_shift_right_logical(u32_1, off, two);
    let mut element = ctx.op_bitwise_and(u32_1, shift, three);
    if index_offset > 0 {
        let idx = ctx.const_u32(index_offset);
        element = ctx.op_i_add(u32_1, element, idx);
    }
    ctx.op_vector_extract_dynamic(u32_1, vector, element)
}

pub fn emit_unreachable_context_op(_ctx: &mut EmitContext<'_>) {
    throw_logic_error("Unreachable instruction");
}

pub fn emit_get_cbuf_u8(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    binding: Value,
    offset: Value,
) -> Id {
    let u32_1 = ctx.u32[1];
    if ctx.profile.support_descriptor_aliasing
        && ctx.profile.support_int8
        && ctx.profile.support_uniform_and_storage_buffer_8bit
    {
        let u8_ty = ctx.u8_id;
        let func = ctx.load_const_func_u8;
        let load = get_cbuf(ctx, arena, u8_ty, |u| u.u8, 1, binding, offset, func);
        return ctx.op_u_convert(u32_1, load);
    }
    let element = if ctx.profile.support_descriptor_aliasing {
        get_cbuf_u32(ctx, arena, binding, offset)
    } else {
        let vec = get_cbuf_u32x4(ctx, arena, binding, offset);
        get_cbuf_element(ctx, arena, vec, offset, 0)
    };
    let bit_offset = ctx.bit_offset8(arena, offset);
    let eight = ctx.const_u32(8);
    ctx.op_bit_field_u_extract(u32_1, element, bit_offset, eight)
}

pub fn emit_get_cbuf_s8(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    binding: Value,
    offset: Value,
) -> Id {
    let u32_1 = ctx.u32[1];
    if ctx.profile.support_descriptor_aliasing
        && ctx.profile.support_int8
        && ctx.profile.support_uniform_and_storage_buffer_8bit
    {
        let s8_ty = ctx.s8_id;
        let func = ctx.load_const_func_u8;
        let load = get_cbuf(ctx, arena, s8_ty, |u| u.s8, 1, binding, offset, func);
        return ctx.op_s_convert(u32_1, load);
    }
    let element = if ctx.profile.support_descriptor_aliasing {
        get_cbuf_u32(ctx, arena, binding, offset)
    } else {
        let vec = get_cbuf_u32x4(ctx, arena, binding, offset);
        get_cbuf_element(ctx, arena, vec, offset, 0)
    };
    let bit_offset = ctx.bit_offset8(arena, offset);
    let eight = ctx.const_u32(8);
    ctx.op_bit_field_s_extract(u32_1, element, bit_offset, eight)
}

pub fn emit_get_cbuf_u16(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    binding: Value,
    offset: Value,
) -> Id {
    let u32_1 = ctx.u32[1];
    if ctx.profile.support_descriptor_aliasing
        && ctx.profile.support_int16
        && ctx.profile.support_uniform_and_storage_buffer_16bit
    {
        let u16_ty = ctx.u16_id;
        let func = ctx.load_const_func_u16;
        let load = get_cbuf(ctx, arena, u16_ty, |u| u.u16, 2, binding, offset, func);
        return ctx.op_u_convert(u32_1, load);
    }
    let element = if ctx.profile.support_descriptor_aliasing {
        get_cbuf_u32(ctx, arena, binding, offset)
    } else {
        let vec = get_cbuf_u32x4(ctx, arena, binding, offset);
        get_cbuf_element(ctx, arena, vec, offset, 0)
    };
    let bit_offset = ctx.bit_offset16(arena, offset);
    let sixteen = ctx.const_u32(16);
    ctx.op_bit_field_u_extract(u32_1, element, bit_offset, sixteen)
}

pub fn emit_get_cbuf_s16(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    binding: Value,
    offset: Value,
) -> Id {
    let u32_1 = ctx.u32[1];
    if ctx.profile.support_descriptor_aliasing
        && ctx.profile.support_int16
        && ctx.profile.support_uniform_and_storage_buffer_16bit
    {
        let s16_ty = ctx.s16_id;
        let func = ctx.load_const_func_u16;
        let load = get_cbuf(ctx, arena, s16_ty, |u| u.s16, 2, binding, offset, func);
        return ctx.op_s_convert(u32_1, load);
    }
    let element = if ctx.profile.support_descriptor_aliasing {
        get_cbuf_u32(ctx, arena, binding, offset)
    } else {
        let vec = get_cbuf_u32x4(ctx, arena, binding, offset);
        get_cbuf_element(ctx, arena, vec, offset, 0)
    };
    let bit_offset = ctx.bit_offset16(arena, offset);
    let sixteen = ctx.const_u32(16);
    ctx.op_bit_field_s_extract(u32_1, element, bit_offset, sixteen)
}

pub fn emit_get_cbuf_u32(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    binding: Value,
    offset: Value,
) -> Id {
    if ctx.profile.support_descriptor_aliasing {
        get_cbuf_u32(ctx, arena, binding, offset)
    } else {
        let vec = get_cbuf_u32x4(ctx, arena, binding, offset);
        get_cbuf_element(ctx, arena, vec, offset, 0)
    }
}

pub fn emit_get_cbuf_f32(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    binding: Value,
    offset: Value,
) -> Id {
    let f32_1 = ctx.f32[1];
    if ctx.profile.support_descriptor_aliasing {
        let func = ctx.load_const_func_f32;
        get_cbuf(ctx, arena, f32_1, |u| u.f32, 4, binding, offset, func)
    } else {
        let vec = get_cbuf_u32x4(ctx, arena, binding, offset);
        let elem = get_cbuf_element(ctx, arena, vec, offset, 0);
        ctx.op_bitcast(f32_1, elem)
    }
}

pub fn emit_get_cbuf_u32x2(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    binding: Value,
    offset: Value,
) -> Id {
    let u32_2 = ctx.u32[2];
    if ctx.profile.support_descriptor_aliasing {
        let func = ctx.load_const_func_u32x2;
        get_cbuf(ctx, arena, u32_2, |u| u.u32x2, 8, binding, offset, func)
    } else {
        let vec = get_cbuf_u32x4(ctx, arena, binding, offset);
        let e0 = get_cbuf_element(ctx, arena, vec, offset, 0);
        let e1 = get_cbuf_element(ctx, arena, vec, offset, 1);
        ctx.op_composite_construct(u32_2, &[e0, e1])
    }
}

pub fn emit_get_attribute(ctx: &mut EmitContext<'_>, attr: Attribute, vertex: Id) -> Id {
    let element = attr.as_u32() % 4;
    let f32_1 = ctx.f32[1];
    let u32_1 = ctx.u32[1];
    if attr.is_generic() {
        let index = attr.generic_index() as usize;
        let generic = ctx.input_generics[index];
        if !valid_id(generic.id) {
            return ctx.const_f32(if element == 3 { 1.0 } else { 0.0 });
        }
        let elem_id = ctx.const_u32(element);
        let ptr = attr_pointer(ctx, generic.pointer_type, vertex, generic.id, &[elem_id]);
        let mut value = ctx.op_load(generic.component_type, ptr, &[]);
        if ctx.stage == Stage::Fragment && ctx.noperspective_as_smooth_inputs[index] {
            debug_assert!(
                generic.load_op == InputGenericLoadOp::None && valid_id(ctx.input_position)
            );
            let in_f32 = ctx.input_f32;
            let in_pos = ctx.input_position;
            let three = ctx.const_u32(3);
            let w_ptr = ctx.op_access_chain(in_f32, in_pos, &[three]);
            let frag_w = ctx.op_load(f32_1, w_ptr, &[]);
            value = ctx.op_f_mul(f32_1, value, frag_w);
        }
        return match generic.load_op {
            InputGenericLoadOp::Bitcast => ctx.op_bitcast(f32_1, value),
            InputGenericLoadOp::SToF => ctx.op_convert_s_to_f(f32_1, value),
            InputGenericLoadOp::UToF => ctx.op_convert_u_to_f(f32_1, value),
            InputGenericLoadOp::None => value,
        };
    }

    match attr {
        Attribute::PrimitiveId => {
            let pid = load_primitive_id(ctx);
            ctx.op_bitcast(f32_1, pid)
        }
        Attribute::Layer => {
            let var = ctx.layer;
            let val = ctx.op_load(u32_1, var, &[]);
            ctx.op_bitcast(f32_1, val)
        }
        Attribute::PositionX
        | Attribute::PositionY
        | Attribute::PositionZ
        | Attribute::PositionW => {
            let in_f32 = ctx.input_f32;
            let in_pos = ctx.input_position;
            let elem_id = ctx.const_u32(element);
            let ptr = if ctx.need_input_position_indirect {
                let zero = ctx.u32_zero_value;
                attr_pointer(ctx, in_f32, vertex, in_pos, &[zero, elem_id])
            } else {
                attr_pointer(ctx, in_f32, vertex, in_pos, &[elem_id])
            };
            ctx.op_load(f32_1, ptr, &[])
        }
        Attribute::InstanceId => {
            if ctx.profile.support_vertex_instance_id {
                let var = ctx.instance_id;
                let val = ctx.op_load(u32_1, var, &[]);
                ctx.op_bitcast(f32_1, val)
            } else {
                let idx_var = ctx.instance_index;
                let base_var = ctx.base_instance;
                let index = ctx.op_load(u32_1, idx_var, &[]);
                let base = ctx.op_load(u32_1, base_var, &[]);
                let sub = ctx.op_i_sub(u32_1, index, base);
                ctx.op_bitcast(f32_1, sub)
            }
        }
        Attribute::VertexId => {
            let var = if ctx.profile.support_vertex_instance_id {
                ctx.vertex_id
            } else {
                ctx.vertex_index
            };
            let val = ctx.op_load(u32_1, var, &[]);
            ctx.op_bitcast(f32_1, val)
        }
        Attribute::BaseInstance => {
            let var = ctx.base_instance;
            let val = ctx.op_load(u32_1, var, &[]);
            ctx.op_bitcast(f32_1, val)
        }
        Attribute::BaseVertex => {
            let var = ctx.base_vertex;
            let val = ctx.op_load(u32_1, var, &[]);
            ctx.op_bitcast(f32_1, val)
        }
        Attribute::DrawID => {
            let var = ctx.draw_index;
            let val = ctx.op_load(u32_1, var, &[]);
            ctx.op_bitcast(f32_1, val)
        }
        Attribute::FrontFace => {
            let u1 = ctx.u1;
            let ff_var = ctx.front_face;
            let ff = ctx.op_load(u1, ff_var, &[]);
            let all_ones = ctx.const_u32(u32::MAX);
            let true_f = ctx.op_bitcast(f32_1, all_ones);
            let zero_f = ctx.f32_zero_value;
            ctx.op_select(f32_1, ff, true_f, zero_f)
        }
        Attribute::PointSpriteS => {
            let in_f32 = ctx.input_f32;
            let pc = ctx.point_coord;
            let zero = ctx.u32_zero_value;
            let ptr = ctx.op_access_chain(in_f32, pc, &[zero]);
            ctx.op_load(f32_1, ptr, &[])
        }
        Attribute::PointSpriteT => {
            let in_f32 = ctx.input_f32;
            let pc = ctx.point_coord;
            let one = ctx.const_u32(1);
            let ptr = ctx.op_access_chain(in_f32, pc, &[one]);
            ctx.op_load(f32_1, ptr, &[])
        }
        Attribute::TessellationEvaluationPointU => {
            let in_f32 = ctx.input_f32;
            let tc = ctx.tess_coord;
            let zero = ctx.u32_zero_value;
            let ptr = ctx.op_access_chain(in_f32, tc, &[zero]);
            ctx.op_load(f32_1, ptr, &[])
        }
        Attribute::TessellationEvaluationPointV => {
            let in_f32 = ctx.input_f32;
            let tc = ctx.tess_coord;
            let one = ctx.const_u32(1);
            let ptr = ctx.op_access_chain(in_f32, tc, &[one]);
            ctx.op_load(f32_1, ptr, &[])
        }
        _ => throw_not_implemented(format!("Read attribute {attr}")),
    }
}

pub fn emit_get_attribute_u32(ctx: &mut EmitContext<'_>, attr: Attribute, _vertex: Id) -> Id {
    let u32_1 = ctx.u32[1];
    match attr {
        Attribute::PrimitiveId => load_primitive_id(ctx),
        Attribute::InstanceId => {
            if ctx.profile.support_vertex_instance_id {
                let var = ctx.instance_id;
                ctx.op_load(u32_1, var, &[])
            } else {
                let idx_var = ctx.instance_index;
                let base_var = ctx.base_instance;
                let index = ctx.op_load(u32_1, idx_var, &[]);
                let base = ctx.op_load(u32_1, base_var, &[]);
                ctx.op_i_sub(u32_1, index, base)
            }
        }
        Attribute::VertexId => {
            let var = if ctx.profile.support_vertex_instance_id {
                ctx.vertex_id
            } else {
                ctx.vertex_index
            };
            ctx.op_load(u32_1, var, &[])
        }
        Attribute::BaseInstance => {
            let var = ctx.base_instance;
            ctx.op_load(u32_1, var, &[])
        }
        Attribute::BaseVertex => {
            let var = ctx.base_vertex;
            ctx.op_load(u32_1, var, &[])
        }
        Attribute::DrawID => {
            let var = ctx.draw_index;
            ctx.op_load(u32_1, var, &[])
        }
        _ => throw_not_implemented(format!("Read U32 attribute {attr}")),
    }
}

pub fn emit_set_attribute(ctx: &mut EmitContext<'_>, attr: Attribute, mut value: Id, _vertex: Id) {
    let Some(output) = output_attr_pointer(ctx, attr) else {
        return;
    };
    if valid_id(output.ty) {
        value = ctx.op_bitcast(output.ty, value);
    }
    ctx.op_store(output.pointer, value, &[]);
}

pub fn emit_get_attribute_indexed(ctx: &mut EmitContext<'_>, offset: Id, vertex: Id) -> Id {
    let f32_1 = ctx.f32[1];
    let func = ctx.indexed_load_func;
    match ctx.stage {
        Stage::TessellationControl | Stage::TessellationEval | Stage::Geometry => {
            ctx.op_function_call(f32_1, func, &[offset, vertex])
        }
        _ => ctx.op_function_call(f32_1, func, &[offset]),
    }
}

pub fn emit_set_attribute_indexed(ctx: &mut EmitContext<'_>, offset: Id, value: Id, _vertex: Id) {
    let void_id = ctx.void_id;
    let func = ctx.indexed_store_func;
    let _ = ctx.op_function_call(void_id, func, &[offset, value]);
}

pub fn emit_get_patch(ctx: &mut EmitContext<'_>, patch: Patch) -> Id {
    if !patch.is_generic() {
        throw_not_implemented("Non-generic patch load");
    }
    let index = patch.generic_patch_index() as usize;
    let element = ctx.const_u32(patch.generic_patch_element());
    let ty = if ctx.stage == Stage::TessellationControl { ctx.output_f32 } else { ctx.input_f32 };
    let patch_var = ctx.patches[index];
    let ptr = ctx.op_access_chain(ty, patch_var, &[element]);
    let f32_1 = ctx.f32[1];
    ctx.op_load(f32_1, ptr, &[])
}

pub fn emit_set_patch(ctx: &mut EmitContext<'_>, patch: Patch, value: Id) {
    let out_f32 = ctx.output_f32;
    let pointer = if patch.is_generic() {
        let index = patch.generic_patch_index() as usize;
        let element = ctx.const_u32(patch.generic_patch_element());
        let patch_var = ctx.patches[index];
        ctx.op_access_chain(out_f32, patch_var, &[element])
    } else {
        match patch {
            Patch::TESSELLATION_LOD_LEFT
            | Patch::TESSELLATION_LOD_RIGHT
            | Patch::TESSELLATION_LOD_TOP
            | Patch::TESSELLATION_LOD_BOTTOM => {
                let index = u32::from(patch.0 - Patch::TESSELLATION_LOD_LEFT.0);
                let idx_id = ctx.const_u32(index);
                let outer = ctx.output_tess_level_outer;
                ctx.op_access_chain(out_f32, outer, &[idx_id])
            }
            Patch::TESSELLATION_LOD_INTERIOR_U => {
                let inner = ctx.output_tess_level_inner;
                let zero = ctx.u32_zero_value;
                ctx.op_access_chain(out_f32, inner, &[zero])
            }
            Patch::TESSELLATION_LOD_INTERIOR_V => {
                let inner = ctx.output_tess_level_inner;
                let one = ctx.const_u32(1);
                ctx.op_access_chain(out_f32, inner, &[one])
            }
            _ => throw_not_implemented(format!("Patch {patch}")),
        }
    };
    ctx.op_store(pointer, value, &[]);
}

pub fn emit_set_frag_color(ctx: &mut EmitContext<'_>, index: u32, component: u32, value: Id) {
    let component_id = ctx.const_u32(component);
    let idx = index as usize;
    let ty = ctx.runtime_info.color_output_types[idx];
    let fc = ctx.frag_color[idx];
    match ty {
        AttributeType::UnsignedInt => {
            let out_u32 = ctx.output_u32;
            let u32_1 = ctx.u32[1];
            let ptr = ctx.op_access_chain(out_u32, fc, &[component_id]);
            let cast = ctx.op_bitcast(u32_1, value);
            ctx.op_store(ptr, cast, &[]);
        }
        AttributeType::SignedInt => {
            let s32_1 = ctx.s32[1];
            let out_s32 = ctx.type_pointer(spv::StorageClass::Output, s32_1);
            let ptr = ctx.op_access_chain(out_s32, fc, &[component_id]);
            let cast = ctx.op_bitcast(s32_1, value);
            ctx.op_store(ptr, cast, &[]);
        }
        _ => {
            let out_f32 = ctx.output_f32;
            let ptr = ctx.op_access_chain(out_f32, fc, &[component_id]);
            ctx.op_store(ptr, value, &[]);
        }
    }
}

pub fn emit_set_sample_mask(ctx: &mut EmitContext<'_>, value: Id) {
    let out_u32 = ctx.output_u32;
    let sm = ctx.sample_mask;
    let zero = ctx.u32_zero_value;
    let ptr = ctx.op_access_chain(out_u32, sm, &[zero]);
    ctx.op_store(ptr, value, &[]);
}

pub fn emit_set_frag_depth(ctx: &mut EmitContext<'_>, value: Id) {
    let f32_1 = ctx.f32[1];
    let mut depth = value;
    if ctx.runtime_info.convert_depth_mode && !ctx.profile.support_native_ndc {
        let unit = ctx.const_f32(0.5);
        depth = ctx.op_fma(f32_1, depth, unit, unit);
    }
    if ctx.runtime_info.quantize_frag_depth_d24 {
        let u1 = ctx.u1;
        let max_unorm = ctx.const_f32(16_777_215.0);
        let half = ctx.const_f32(0.5);
        let one = ctx.const_f32(1.0);
        let zero_f = ctx.f32_zero_value;
        let clamped_lo = ctx.op_n_max(f32_1, depth, zero_f);
        let clamped = ctx.op_n_min(f32_1, clamped_lo, one);
        let prod = ctx.op_f_mul(f32_1, clamped, max_unorm);
        let guess = ctx.op_round_even(f32_1, prod);
        let scale24 = ctx.const_f32(16_777_216.0);
        let scaled = ctx.op_f_mul(f32_1, clamped, scale24);
        let residual = ctx.op_f_sub(f32_1, scaled, guess);
        let residual_up = ctx.op_f_sub(f32_1, residual, half);
        let residual_down = ctx.op_f_add(f32_1, residual, half);
        for exact in [residual, residual_up, residual_down] {
            ctx.decorate(exact, spv::Decoration::NoContraction, &[]);
        }
        let up = ctx.op_f_ord_greater_than(u1, residual_up, clamped);
        let down = ctx.op_f_ord_less_than(u1, residual_down, clamped);
        let neg_one = ctx.op_f_negate(f32_1, one);
        let down_step = ctx.op_select(f32_1, down, neg_one, zero_f);
        let step = ctx.op_select(f32_1, up, one, down_step);
        let adj = ctx.op_f_add(f32_1, guess, step);
        let rounded = ctx.op_f_div(f32_1, adj, max_unorm);
        let in_f32 = ctx.input_f32;
        let in_pos = ctx.input_position;
        let two = ctx.const_u32(2);
        let fz_ptr = ctx.op_access_chain(in_f32, in_pos, &[two]);
        let frag_z = ctx.op_load(f32_1, fz_ptr, &[]);
        let eq = ctx.op_f_ord_equal(u1, depth, frag_z);
        depth = ctx.op_select(f32_1, eq, depth, rounded);
    }
    let fd = ctx.frag_depth;
    ctx.op_store(fd, depth, &[]);
}

pub fn emit_unimplemented_flag_op(_ctx: &mut EmitContext<'_>) {
    throw_not_implemented("SPIR-V Instruction");
}

pub fn emit_workgroup_id(ctx: &mut EmitContext<'_>) -> Id {
    let u32_1 = ctx.u32[1];
    let u32_3 = ctx.u32[3];
    if valid_id(ctx.mesh_group_index) {
        let zero = ctx.u32_zero_value;
        let mgi = ctx.mesh_group_index;
        let idx = ctx.op_load(u32_1, mgi, &[]);
        return ctx.op_composite_construct(u32_3, &[idx, zero, zero]);
    }
    let wg_var = ctx.workgroup_id;
    let workgroup = ctx.op_load(u32_3, wg_var, &[]);
    if ctx.runtime_info.mesh_as_compute {
        let x = ctx.op_composite_extract(u32_1, workgroup, &[0]);
        let base = load_mesh_emulation_base(ctx);
        let x_plus = ctx.op_i_add(u32_1, x, base);
        return ctx.op_composite_insert(u32_3, x_plus, workgroup, &[0]);
    }
    workgroup
}

pub fn emit_local_invocation_id(ctx: &mut EmitContext<'_>) -> Id {
    let ty = ctx.u32[3];
    let var = ctx.local_invocation_id;
    ctx.op_load(ty, var, &[])
}

pub fn emit_invocation_id(ctx: &mut EmitContext<'_>) -> Id {
    let ty = ctx.u32[1];
    let var = ctx.invocation_id;
    ctx.op_load(ty, var, &[])
}

pub fn emit_invocation_info(ctx: &mut EmitContext<'_>) -> Id {
    let u32_1 = ctx.u32[1];
    match ctx.stage {
        Stage::TessellationControl | Stage::TessellationEval => {
            let pv = ctx.patch_vertices_in;
            let loaded = ctx.op_load(u32_1, pv, &[]);
            let sixteen = ctx.const_u32(16);
            ctx.op_shift_left_logical(u32_1, loaded, sixteen)
        }
        Stage::Geometry => {
            let verts = ctx.const_u32(ctx.runtime_info.input_topology.vertices());
            let sixteen = ctx.const_u32(16);
            ctx.op_shift_left_logical(u32_1, verts, sixteen)
        }
        _ => ctx.const_u32(0x00ff_0000),
    }
}

pub fn emit_sample_id(ctx: &mut EmitContext<'_>) -> Id {
    let ty = ctx.u32[1];
    let var = ctx.sample_id;
    ctx.op_load(ty, var, &[])
}

pub fn emit_is_helper_invocation(ctx: &mut EmitContext<'_>) -> Id {
    let ty = ctx.u1;
    let var = ctx.is_helper_invocation;
    ctx.op_load(ty, var, &[])
}

pub fn emit_sr_wscale_factor_xy(ctx: &mut EmitContext<'_>) -> Id {
    ctx.const_u32(0x00ff_0000)
}

pub fn emit_sr_wscale_factor_z(ctx: &mut EmitContext<'_>) -> Id {
    ctx.const_u32(0x00ff_0000)
}

pub fn emit_y_direction(ctx: &mut EmitContext<'_>) -> Id {
    ctx.const_f32(if ctx.runtime_info.y_negate { -1.0 } else { 1.0 })
}

pub fn emit_resolution_down_factor(ctx: &mut EmitContext<'_>) -> Id {
    let f32_1 = ctx.f32[1];
    if ctx.profile.unified_descriptor_binding {
        let ptr_ty = ctx.type_pointer(spv::StorageClass::PushConstant, f32_1);
        let index = ctx.const_u32(ctx.rescaling_downfactor_member_index);
        let pc = ctx.rescaling_push_constants;
        let ptr = ctx.op_access_chain(ptr_ty, pc, &[index]);
        ctx.op_load(f32_1, ptr, &[])
    } else {
        let f32_4 = ctx.f32[4];
        let uc = ctx.rescaling_uniform_constant;
        let composite = ctx.op_load(f32_4, uc, &[]);
        ctx.op_composite_extract(f32_1, composite, &[2])
    }
}

pub fn emit_render_area(ctx: &mut EmitContext<'_>) -> Id {
    if ctx.profile.unified_descriptor_binding {
        let f32_4 = ctx.f32[4];
        let ptr_ty = ctx.type_pointer(spv::StorageClass::PushConstant, f32_4);
        let index = ctx.const_u32(ctx.render_area_member_index);
        let pc = ctx.render_area_push_constant;
        let ptr = ctx.op_access_chain(ptr_ty, pc, &[index]);
        ctx.op_load(f32_4, ptr, &[])
    } else {
        throw_not_implemented("SPIR-V Instruction");
    }
}

pub fn emit_load_local(ctx: &mut EmitContext<'_>, word_offset: Id) -> Id {
    let priv_u32 = ctx.private_u32;
    let lm = ctx.local_memory;
    let zero = ctx.const_u32(0);
    let ptr = ctx.op_access_chain(priv_u32, lm, &[word_offset, zero]);
    let u32_1 = ctx.u32[1];
    ctx.op_load(u32_1, ptr, &[])
}

pub fn emit_write_local(ctx: &mut EmitContext<'_>, word_offset: Id, value: Id) {
    let priv_u32 = ctx.private_u32;
    let lm = ctx.local_memory;
    let zero = ctx.const_u32(0);
    let ptr = ctx.op_access_chain(priv_u32, lm, &[word_offset, zero]);
    ctx.op_store(ptr, value, &[]);
}
