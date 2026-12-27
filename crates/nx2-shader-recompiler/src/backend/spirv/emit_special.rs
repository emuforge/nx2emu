//! SPIR-V prologue, epilogue, and geometry vertex/primitive emitters (ported from upstream `emit_spirv_special.cpp`).

use crate::backend::sirit::{Id, spv, valid_id};
use crate::backend::spirv::emit_context::EmitContext;
use crate::backend::spirv::emit_mesh::{emit_mesh_epilogue, emit_mesh_prologue};
use crate::exception::{throw_invalid_argument, throw_not_implemented};
use crate::frontend::ir::{IrArena, Value};
use crate::runtime_info::CompareFunction;
use crate::stage::Stage;

type ScaledOutputs = Vec<(Id, Id)>;

fn convert_depth_mode(ctx: &mut EmitContext<'_>) {
    let f32_ty = ctx.f32[1];
    let f32x4 = ctx.f32[4];
    let out_pos = ctx.output_position;
    let position = ctx.op_load(f32x4, out_pos, &[]);
    let z = ctx.op_composite_extract(f32_ty, position, &[2]);
    let w = ctx.op_composite_extract(f32_ty, position, &[3]);
    let sum = ctx.op_f_add(f32_ty, z, w);
    let half = ctx.const_f32(0.5);
    let screen_depth = ctx.op_f_mul(f32_ty, sum, half);
    let vector = ctx.op_composite_insert(f32x4, screen_depth, position, &[2]);
    ctx.op_store(out_pos, vector, &[]);
}

fn scale_noperspective_outputs(ctx: &mut EmitContext<'_>) -> ScaledOutputs {
    let mut saved = Vec::new();
    if ctx.runtime_info.noperspective_outputs == 0 || !valid_id(ctx.output_position) {
        return saved;
    }
    let f32x4 = ctx.f32[4];
    let f32_ty = ctx.f32[1];
    let out_pos = ctx.output_position;
    let position = ctx.op_load(f32x4, out_pos, &[]);
    let w = ctx.op_composite_extract(f32_ty, position, &[3]);
    for index in 0..ctx.output_generics.len() {
        if ((ctx.runtime_info.noperspective_outputs >> index) & 1) == 0 {
            continue;
        }
        let elements = ctx.output_generics[index];
        let mut last = Id::INVALID;
        for element in elements {
            if !valid_id(element.id)
                || element.id.value == last.value
                || element.num_components == 0
            {
                continue;
            }
            last = element.id;
            let ty = ctx.f32[element.num_components as usize];
            let value = ctx.op_load(ty, element.id, &[]);
            let scaled = if element.num_components == 1 {
                ctx.op_f_mul(ty, value, w)
            } else {
                ctx.op_vector_times_scalar(ty, value, w)
            };
            ctx.op_store(element.id, scaled, &[]);
            saved.push((element.id, value));
        }
    }
    saved
}

fn restore_noperspective_outputs(ctx: &mut EmitContext<'_>, saved: &[(Id, Id)]) {
    for &(id, value) in saved {
        ctx.op_store(id, value, &[]);
    }
}

fn set_fixed_pipeline_point_size(ctx: &mut EmitContext<'_>) {
    if let Some(point_size) = ctx.runtime_info.fixed_state_point_size {
        let out_ps = ctx.output_point_size;
        let ps = ctx.const_f32(point_size);
        ctx.op_store(out_ps, ps, &[]);
    }
}

fn default_varying(
    ctx: &mut EmitContext<'_>,
    num_components: u32,
    element: u32,
    zero: Id,
    one: Id,
    default_vector: Id,
) -> Id {
    match num_components {
        1 => {
            if element == 3 {
                one
            } else {
                zero
            }
        }
        2 => {
            let ty = ctx.f32[2];
            ctx.constant_composite(ty, &[zero, if element + 1 == 3 { one } else { zero }])
        }
        3 => {
            let ty = ctx.f32[3];
            ctx.constant_composite(ty, &[zero, zero, if element + 2 == 3 { one } else { zero }])
        }
        4 => default_vector,
        _ => throw_invalid_argument("Bad element"),
    }
}

fn comparison_function(
    ctx: &mut EmitContext<'_>,
    comparison: CompareFunction,
    op1: Id,
    op2: Id,
) -> Id {
    let u1 = ctx.u1;
    match comparison {
        CompareFunction::Never => ctx.false_value,
        CompareFunction::Less => ctx.op_f_ord_less_than(u1, op1, op2),
        CompareFunction::Equal => ctx.op_f_ord_equal(u1, op1, op2),
        CompareFunction::LessThanEqual => ctx.op_f_ord_less_than_equal(u1, op1, op2),
        CompareFunction::Greater => ctx.op_f_ord_greater_than(u1, op1, op2),
        CompareFunction::NotEqual => ctx.op_f_ord_not_equal(u1, op1, op2),
        CompareFunction::GreaterThanEqual => ctx.op_f_ord_greater_than_equal(u1, op1, op2),
        CompareFunction::Always => ctx.true_value,
    }
}

fn alpha_test(ctx: &mut EmitContext<'_>) {
    let Some(comparison) = ctx.runtime_info.alpha_test_func else {
        return;
    };
    if comparison == CompareFunction::Always || !valid_id(ctx.frag_color[0]) {
        return;
    }
    let f32_ty = ctx.f32[1];
    let f32x4 = ctx.f32[4];
    let fc0 = ctx.frag_color[0];
    let rt0_color = ctx.op_load(f32x4, fc0, &[]);
    let alpha = ctx.op_composite_extract(f32_ty, rt0_color, &[3]);

    let true_label = ctx.op_label();
    let discard_label = ctx.op_label();
    let alpha_reference = ctx.const_f32(ctx.runtime_info.alpha_test_reference);
    let condition = comparison_function(ctx, comparison, alpha, alpha_reference);

    ctx.op_selection_merge(true_label, spv::selection_control::MASK_NONE);
    ctx.op_branch_conditional(condition, true_label, discard_label);
    ctx.add_label(discard_label);
    ctx.op_kill();
    ctx.add_label(true_label);
}

pub fn emit_prologue(ctx: &mut EmitContext<'_>) {
    if ctx.stage == Stage::Fragment && ctx.runtime_info.dual_source_blend {
        let zero = ctx.const_f32(0.0);
        let one = ctx.const_f32(1.0);
        let f32x4 = ctx.f32[4];
        let default_color = ctx.constant_composite(f32x4, &[zero, zero, zero, one]);
        for i in 0..2 {
            let fc = ctx.frag_color[i];
            if valid_id(fc) {
                ctx.op_store(fc, default_color, &[]);
            }
        }
    }
    if ctx.stage == Stage::VertexB {
        let zero = ctx.const_f32(0.0);
        let one = ctx.const_f32(1.0);
        let f32x4 = ctx.f32[4];
        let default_vector = ctx.constant_composite(f32x4, &[zero, zero, zero, one]);
        let out_pos = ctx.output_position;
        ctx.op_store(out_pos, default_vector, &[]);
        let output_generics = ctx.output_generics;
        for info in output_generics {
            if info[0].num_components == 0 {
                continue;
            }
            let mut element = 0u32;
            while element < 4 {
                let element_info = info[element as usize];
                let num = element_info.num_components;
                let value = default_varying(ctx, num, element, zero, one, default_vector);
                ctx.op_store(element_info.id, value, &[]);
                element += num;
            }
        }

        if valid_id(ctx.clip_distances) {
            let clip_dist = ctx.clip_distances;
            let out_f32 = ctx.output_f32;
            let max_clip = ctx.profile.max_user_clip_distances;
            for i in 0..max_clip {
                let idx = ctx.const_u32(i);
                let element = ctx.op_access_chain(out_f32, clip_dist, &[idx]);
                let z = ctx.const_f32(0.0);
                ctx.op_store(element, z, &[]);
            }
        }
    }
    if ctx.stage == Stage::VertexB || ctx.stage == Stage::Geometry {
        set_fixed_pipeline_point_size(ctx);
    }
    if ctx.stage == Stage::Task || ctx.stage == Stage::Mesh {
        emit_mesh_prologue(ctx);
    }
}

pub fn emit_epilogue(ctx: &mut EmitContext<'_>) {
    if ctx.stage == Stage::Task || ctx.stage == Stage::Mesh {
        emit_mesh_epilogue(ctx);
        return;
    }
    if ctx.stage == Stage::VertexB
        && ctx.runtime_info.convert_depth_mode
        && !ctx.profile.support_native_ndc
    {
        convert_depth_mode(ctx);
    }
    if ctx.stage == Stage::VertexB || ctx.stage == Stage::TessellationEval {
        let _ = scale_noperspective_outputs(ctx);
    }
    if ctx.stage == Stage::Fragment {
        alpha_test(ctx);
    }
}

pub fn emit_emit_vertex(ctx: &mut EmitContext<'_>, arena: &IrArena, stream: Value) {
    if ctx.runtime_info.convert_depth_mode && !ctx.profile.support_native_ndc {
        convert_depth_mode(ctx);
    }
    let scaled = scale_noperspective_outputs(ctx);
    if stream.is_immediate(arena) && stream.u32(arena) == 0 {
        ctx.op_emit_vertex();
    } else if !ctx.profile.support_geometry_streams {
        throw_not_implemented("Geometry streams");
    } else if stream.is_immediate(arena) {
        let s = ctx.def(arena, stream);
        ctx.op_emit_stream_vertex(s);
    } else {
        let z = ctx.u32_zero_value;
        ctx.op_emit_stream_vertex(z);
    }
    set_fixed_pipeline_point_size(ctx);
    restore_noperspective_outputs(ctx, &scaled);
}

pub fn emit_end_primitive(ctx: &mut EmitContext<'_>, arena: &IrArena, stream: Value) {
    if stream.is_immediate(arena) && stream.u32(arena) == 0 {
        ctx.op_end_primitive();
    } else if !ctx.profile.support_geometry_streams {
        throw_not_implemented("Geometry streams");
    } else if stream.is_immediate(arena) {
        let s = ctx.def(arena, stream);
        ctx.op_end_stream_primitive(s);
    } else {
        let z = ctx.u32_zero_value;
        ctx.op_end_stream_primitive(z);
    }
}
