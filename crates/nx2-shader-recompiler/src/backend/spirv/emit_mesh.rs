//! SPIR-V task and mesh shader emitters and compute-emulation helpers
//! (ported from upstream `emit_spirv_mesh.cpp`).

use crate::backend::sirit::{Id, Module, spv, valid_id};
use crate::backend::spirv::emit_context::{EmitContext, MeshLineTarget};
use crate::backend::spirv::emit_context_get_set::emit_workgroup_id;
use crate::backend::spirv::emit_spirv::{
    MESH_EMULATION_ARGS_BASE, MESH_EMULATION_ARGS_REQUESTED, MESH_EMULATION_ARGS_TASKS,
    MESH_EMULATION_DRAW_ARGS_OFFSET, MESH_EMULATION_UNUSED_VERTEX,
    MeshEmulationDistributionConstants, mesh_emulation_block_words,
};
use crate::exception::throw_not_implemented;
use crate::frontend::ir::{Attribute, IrArena, NUM_GENERICS, Value};
use crate::profile::Profile;
use crate::shader_info::MeshInfo;
use crate::stage::Stage;

fn barrier(ctx: &mut EmitContext<'_>) {
    let wg = ctx.const_u32(spv::Scope::Workgroup as u32);
    let sem = ctx.const_u32(
        spv::memory_semantics::ACQUIRE_RELEASE | spv::memory_semantics::WORKGROUP_MEMORY,
    );
    ctx.op_control_barrier(wg, wg, sem);
}

fn local_invocation(ctx: &mut EmitContext<'_>) -> Id {
    let u32_1 = ctx.u32[1];
    let u32_3 = ctx.u32[3];
    let var = ctx.local_invocation_id;
    let loaded = ctx.op_load(u32_3, var, &[]);
    ctx.op_composite_extract(u32_1, loaded, &[0])
}

fn clamped(ctx: &mut EmitContext<'_>, index: Id, count: u32) -> Id {
    let u32_1 = ctx.u32[1];
    let max_idx = ctx.const_u32(count - 1);
    ctx.op_u_min(u32_1, index, max_idx)
}

fn payload_word(ctx: &mut EmitContext<'_>, index: Id) -> Id {
    let ptr_ty = ctx.mesh_payload_u32;
    let payload = ctx.mesh_payload;
    let count = ctx.mesh_info.payload_words;
    let idx = clamped(ctx, index, count);
    ctx.op_access_chain(ptr_ty, payload, &[idx])
}

fn shared_word(ctx: &mut EmitContext<'_>, array: Id, index: Id) -> Id {
    let ptr_ty = ctx.mesh_shared_u32;
    ctx.op_access_chain(ptr_ty, array, &[index])
}

fn emit_if(ctx: &mut EmitContext<'_>, condition: Id, body: impl FnOnce(&mut EmitContext<'_>)) {
    let then_label = ctx.op_label();
    let merge_label = ctx.op_label();
    ctx.op_selection_merge(merge_label, spv::selection_control::MASK_NONE);
    ctx.op_branch_conditional(condition, then_label, merge_label);
    ctx.add_label(then_label);
    body(ctx);
    ctx.op_branch(merge_label);
    ctx.add_label(merge_label);
}

fn copy_lines(
    ctx: &mut EmitContext<'_>,
    index: Id,
    base: u32,
    num_lines: u32,
    targets: &[MeshLineTarget],
) {
    let u32_1 = ctx.u32[1];
    let f32_1 = ctx.f32[1];
    let five = ctx.const_u32(5);
    let mask31 = ctx.const_u32(31);
    let stride = ctx.const_u32(num_lines * 32);
    let base_c = ctx.const_u32(base);
    let group = ctx.op_shift_right_logical(u32_1, index, five);
    let slot = ctx.op_bitwise_and(u32_1, index, mask31);
    let g_off = ctx.op_i_mul(u32_1, group, stride);
    let s_off = ctx.op_i_add(u32_1, slot, base_c);
    let first = ctx.op_i_add(u32_1, g_off, s_off);
    let attrs = ctx.mesh_attributes;
    for (line, target) in targets.iter().enumerate().take(num_lines as usize) {
        if !valid_id(target.variable) {
            continue;
        }
        let line_off = ctx.const_u32((line as u32) * 32);
        let word_idx = ctx.op_i_add(u32_1, first, line_off);
        let ptr = shared_word(ctx, attrs, word_idx);
        let word = ctx.op_load(u32_1, ptr, &[]);
        let value = if target.is_float { ctx.op_bitcast(f32_1, word) } else { word };
        let pointer_type = if target.is_float { ctx.output_f32 } else { ctx.output_u32 };
        let out_ptr = if target.element == u32::MAX {
            ctx.op_access_chain(pointer_type, target.variable, &[index])
        } else {
            let elem_c = ctx.const_u32(target.element);
            ctx.op_access_chain(pointer_type, target.variable, &[index, elem_c])
        };
        ctx.op_store(out_ptr, value, &[]);
    }
}

fn convert_depth(ctx: &mut EmitContext<'_>, vertex: Id) {
    let z_pos = ctx.mesh_info.vertex_lines.iter().position(|&l| l == Attribute::PositionZ.as_u32());
    let w_pos = ctx.mesh_info.vertex_lines.iter().position(|&l| l == Attribute::PositionW.as_u32());
    let (Some(z_idx), Some(w_idx)) = (z_pos, w_pos) else {
        return;
    };
    let num_lines = ctx.mesh_info.vertex_lines.len() as u32;
    let u32_1 = ctx.u32[1];
    let f32_1 = ctx.f32[1];
    let five = ctx.const_u32(5);
    let mask31 = ctx.const_u32(31);
    let stride = ctx.const_u32(num_lines * 32);
    let group = ctx.op_shift_right_logical(u32_1, vertex, five);
    let slot = ctx.op_bitwise_and(u32_1, vertex, mask31);
    let g_off = ctx.op_i_mul(u32_1, group, stride);
    let first = ctx.op_i_add(u32_1, g_off, slot);
    let attrs = ctx.mesh_attributes;
    let read_line = |ctx: &mut EmitContext<'_>, line_idx: usize| {
        let off = ctx.const_u32((line_idx as u32) * 32);
        let addr = ctx.op_i_add(u32_1, first, off);
        let ptr = shared_word(ctx, attrs, addr);
        let w = ctx.op_load(u32_1, ptr, &[]);
        ctx.op_bitcast(f32_1, w)
    };
    let z_val = read_line(ctx, z_idx);
    let w_val = read_line(ctx, w_idx);
    let sum = ctx.op_f_add(f32_1, z_val, w_val);
    let half = ctx.const_f32(0.5);
    let z = ctx.op_f_mul(f32_1, sum, half);
    let out_f32 = ctx.output_f32;
    let out_pos = ctx.output_position;
    let two = ctx.const_u32(2);
    let dst = ctx.op_access_chain(out_f32, out_pos, &[vertex, two]);
    ctx.op_store(dst, z, &[]);
}

fn buffer_word(ctx: &mut EmitContext<'_>, buffer: Id, index: Id) -> Id {
    let ptr_ty = ctx.mesh_output_u32;
    let zero = ctx.u32_zero_value;
    ctx.op_access_chain(ptr_ty, buffer, &[zero, index])
}

fn workgroup_x(ctx: &mut EmitContext<'_>) -> Id {
    let u32_1 = ctx.u32[1];
    let u32_3 = ctx.u32[3];
    let wg_var = ctx.workgroup_id;
    let loaded = ctx.op_load(u32_3, wg_var, &[]);
    ctx.op_composite_extract(u32_1, loaded, &[0])
}

fn compute_task_epilogue(ctx: &mut EmitContext<'_>) {
    barrier(ctx);
    let u32_1 = ctx.u32[1];
    let u1 = ctx.u1;
    let stride = ctx.runtime_info.mesh_task_payload_stride;
    let words = ctx.mesh_info.payload_words.min(stride);
    let wg_x = workgroup_x(ctx);
    let stride_c = ctx.const_u32(stride);
    let block = ctx.op_i_mul(u32_1, wg_x, stride_c);
    let invocation = local_invocation(ctx);
    let threads = ctx.mesh_threads.max(1);
    let payload_buf = ctx.mesh_task_payload_buffer;
    let mut first = 0u32;
    while first < words {
        let first_c = ctx.const_u32(first);
        let word = ctx.op_i_add(u32_1, invocation, first_c);
        let copy = |ctx: &mut EmitContext<'_>| {
            let dst_idx = ctx.op_i_add(u32_1, block, word);
            let dst = buffer_word(ctx, payload_buf, dst_idx);
            let src = payload_word(ctx, word);
            let loaded = ctx.op_load(u32_1, src, &[]);
            ctx.op_store(dst, loaded, &[]);
        };
        if first + threads > words {
            let words_c = ctx.const_u32(words);
            let cond = ctx.op_u_less_than(u1, word, words_c);
            emit_if(ctx, cond, copy);
        } else {
            copy(ctx);
        }
        first += threads;
    }
}

fn task_epilogue(ctx: &mut EmitContext<'_>) {
    if ctx.runtime_info.mesh_as_compute {
        compute_task_epilogue(ctx);
        return;
    }
    barrier(ctx);
    let u32_1 = ctx.u32[1];
    let one = ctx.const_u32(1);
    let count_ptr = payload_word(ctx, one);
    let raw_count = ctx.op_load(u32_1, count_ptr, &[]);
    let max_count = ctx.const_u32(65535);
    let count = ctx.op_u_min(u32_1, raw_count, max_count);
    let payload = ctx.mesh_payload;
    ctx.op_emit_mesh_tasks_ext(count, one, one, payload);
    ctx.emitted_mesh_tasks_terminator = true;
}

fn output_word(ctx: &mut EmitContext<'_>, index: Id) -> Id {
    let ptr_ty = ctx.mesh_output_u32;
    let buf = ctx.mesh_output_buffer;
    let zero = ctx.u32_zero_value;
    ctx.op_access_chain(ptr_ty, buf, &[zero, index])
}

fn compute_mesh_epilogue(ctx: &mut EmitContext<'_>) {
    barrier(ctx);
    let u32_1 = ctx.u32[1];
    let u1 = ctx.u1;
    let vertex_lines = ctx.mesh_info.vertex_lines.len() as u32;
    let max_vertices_u32 = ctx.mesh_info.max_vertices;
    let max_primitives_u32 = ctx.mesh_info.max_primitives;
    let corners = ctx.mesh_info.primitive_vertices();
    let primitive_lines = ctx.mesh_info.primitive_lines.len() as u32;
    let block_words = mesh_emulation_block_words(&ctx.mesh_info);
    let vertex_words = max_vertices_u32 * vertex_lines;
    let workgroup = workgroup_x(ctx);
    let bw_c = ctx.const_u32(block_words);
    let mut block = ctx.op_i_mul(u32_1, workgroup, bw_c);
    if valid_id(ctx.mesh_task_args_buffer) {
        let args_buf = ctx.mesh_task_args_buffer;
        let base_idx = ctx.const_u32(MESH_EMULATION_ARGS_BASE);
        let base_ptr = buffer_word(ctx, args_buf, base_idx);
        let args_base = ctx.op_load(u32_1, base_ptr, &[]);
        block = ctx.op_i_add(u32_1, block, args_base);
    }
    let prim_cnt_var = ctx.mesh_primitive_count;
    let raw_count = ctx.op_load(u32_1, prim_cnt_var, &[]);
    let max_prim_c = ctx.const_u32(max_primitives_u32);
    let count = ctx.op_u_min(u32_1, raw_count, max_prim_c);
    let invocation = local_invocation(ctx);
    let threads = ctx.mesh_threads;
    let attrs = ctx.mesh_attributes;

    let mut first = 0u32;
    while first < max_vertices_u32 {
        let first_c = ctx.const_u32(first);
        let vertex = ctx.op_i_add(u32_1, invocation, first_c);
        let copy = |ctx: &mut EmitContext<'_>| {
            let five = ctx.const_u32(5);
            let mask31 = ctx.const_u32(31);
            let vline_stride = ctx.const_u32(vertex_lines * 32);
            let vline_c = ctx.const_u32(vertex_lines);
            let group = ctx.op_shift_right_logical(u32_1, vertex, five);
            let slot = ctx.op_bitwise_and(u32_1, vertex, mask31);
            let g_off = ctx.op_i_mul(u32_1, group, vline_stride);
            let source = ctx.op_i_add(u32_1, g_off, slot);
            let v_off = ctx.op_i_mul(u32_1, vertex, vline_c);
            let destination = ctx.op_i_add(u32_1, block, v_off);
            for line in 0..vertex_lines {
                let l_src_off = ctx.const_u32(line * 32);
                let l_src_idx = ctx.op_i_add(u32_1, source, l_src_off);
                let src_ptr = shared_word(ctx, attrs, l_src_idx);
                let word = ctx.op_load(u32_1, src_ptr, &[]);
                let l_dst_off = ctx.const_u32(line);
                let l_dst_idx = ctx.op_i_add(u32_1, destination, l_dst_off);
                let dst_ptr = output_word(ctx, l_dst_idx);
                ctx.op_store(dst_ptr, word, &[]);
            }
        };
        if first + threads > max_vertices_u32 {
            let mv_c = ctx.const_u32(max_vertices_u32);
            let cond = ctx.op_u_less_than(u1, vertex, mv_c);
            emit_if(ctx, cond, copy);
        } else {
            copy(ctx);
        }
        first += threads;
    }

    let unused_vertex = ctx.const_u32(MESH_EMULATION_UNUSED_VERTEX);
    let max_vertices = ctx.const_u32(max_vertices_u32);
    let vwords_c = ctx.const_u32(vertex_words);
    let index_base = ctx.op_i_add(u32_1, block, vwords_c);
    let idx_total_c = ctx.const_u32(max_primitives_u32 * corners);
    let primitive_line_base = ctx.op_i_add(u32_1, index_base, idx_total_c);
    let map_arr = ctx.mesh_map;
    let map_bytes = ctx.mesh_map_bytes;
    let prim_base_u32 = ctx.mesh_primitive_base;

    let mut first = 0u32;
    while first < max_primitives_u32 {
        let first_c = ctx.const_u32(first);
        let primitive = ctx.op_i_add(u32_1, invocation, first_c);
        let write = |ctx: &mut EmitContext<'_>| {
            let mut used = ctx.op_u_less_than(u1, primitive, count);
            let corners_c = ctx.const_u32(corners);
            let four = ctx.const_u32(4);
            let offset = ctx.op_i_mul(u32_1, primitive, corners_c);
            let byte = ctx.op_i_add(u32_1, offset, four);
            let destination = ctx.op_i_add(u32_1, index_base, offset);
            let mut indices = [Id::INVALID; 3];
            for element in 0..corners {
                let elem_c = ctx.const_u32(element);
                let byte_e = ctx.op_i_add(u32_1, byte, elem_c);
                let map_index = clamped(ctx, byte_e, map_bytes);
                let map_ptr = shared_word(ctx, map_arr, map_index);
                let idx_val = ctx.op_load(u32_1, map_ptr, &[]);
                indices[element as usize] = idx_val;
                let in_range = ctx.op_u_less_than(u1, idx_val, max_vertices);
                used = ctx.op_logical_and(u1, used, in_range);
            }
            for element in 0..corners {
                let elem_c = ctx.const_u32(element);
                let dst_idx = ctx.op_i_add(u32_1, destination, elem_c);
                let dst_ptr = output_word(ctx, dst_idx);
                let chosen = ctx.op_select(u32_1, used, indices[element as usize], unused_vertex);
                ctx.op_store(dst_ptr, chosen, &[]);
            }
            if primitive_lines == 0 {
                return;
            }
            let five = ctx.const_u32(5);
            let mask31 = ctx.const_u32(31);
            let pline_stride = ctx.const_u32(primitive_lines * 32);
            let pline_c = ctx.const_u32(primitive_lines);
            let pbase_c = ctx.const_u32(prim_base_u32);
            let group = ctx.op_shift_right_logical(u32_1, primitive, five);
            let slot = ctx.op_bitwise_and(u32_1, primitive, mask31);
            let g_off = ctx.op_i_mul(u32_1, group, pline_stride);
            let s_off = ctx.op_i_add(u32_1, slot, pbase_c);
            let source = ctx.op_i_add(u32_1, g_off, s_off);
            let p_off = ctx.op_i_mul(u32_1, primitive, pline_c);
            let line_destination = ctx.op_i_add(u32_1, primitive_line_base, p_off);
            for line in 0..primitive_lines {
                let l_src_off = ctx.const_u32(line * 32);
                let l_src_idx = ctx.op_i_add(u32_1, source, l_src_off);
                let src_ptr = shared_word(ctx, attrs, l_src_idx);
                let word = ctx.op_load(u32_1, src_ptr, &[]);
                let l_dst_off = ctx.const_u32(line);
                let l_dst_idx = ctx.op_i_add(u32_1, line_destination, l_dst_off);
                let dst_ptr = output_word(ctx, l_dst_idx);
                ctx.op_store(dst_ptr, word, &[]);
            }
        };
        if first + threads > max_primitives_u32 {
            let cond = ctx.op_u_less_than(u1, primitive, max_prim_c);
            emit_if(ctx, cond, write);
        } else {
            write(ctx);
        }
        first += threads;
    }
}

fn mesh_epilogue(ctx: &mut EmitContext<'_>) {
    if ctx.runtime_info.mesh_as_compute {
        compute_mesh_epilogue(ctx);
        return;
    }
    barrier(ctx);
    let u32_1 = ctx.u32[1];
    let u32_3 = ctx.u32[3];
    let u1 = ctx.u1;
    let max_vertices_u32 = ctx.mesh_info.max_vertices;
    let max_primitives_u32 = ctx.mesh_info.max_primitives;
    let vertex_lines = ctx.mesh_info.vertex_lines.len() as u32;
    let primitive_lines = ctx.mesh_info.primitive_lines.len() as u32;
    let primitive_vertices = ctx.mesh_info.primitive_vertices();

    let prim_cnt_var = ctx.mesh_primitive_count;
    let raw_count = ctx.op_load(u32_1, prim_cnt_var, &[]);
    let max_prim_c = ctx.const_u32(max_primitives_u32);
    let mut count = ctx.op_u_min(u32_1, raw_count, max_prim_c);
    if valid_id(ctx.mesh_num_workgroups) {
        let nwg = ctx.mesh_num_workgroups;
        let loaded = ctx.op_load(u32_3, nwg, &[]);
        let groups = ctx.op_composite_extract(u32_1, loaded, &[0]);
        let zero = ctx.u32_zero_value;
        let eq = ctx.op_i_equal(u1, groups, zero);
        count = ctx.op_select(u32_1, eq, zero, count);
    }
    let max_vertices = ctx.const_u32(max_vertices_u32);
    ctx.op_set_mesh_outputs_ext(max_vertices, count);

    let invocation = local_invocation(ctx);
    let threads = ctx.mesh_threads;
    let convert_depth_flag = ctx.runtime_info.convert_depth_mode
        && !ctx.profile.support_native_ndc
        && valid_id(ctx.output_position);
    let points = primitive_vertices == 1;
    let point_size = ctx.const_f32(ctx.runtime_info.fixed_state_point_size.unwrap_or(1.0));
    let vertex_targets = ctx.mesh_vertex_targets.clone();
    let primitive_targets = ctx.mesh_primitive_targets.clone();

    let mut first = 0u32;
    while first < max_vertices_u32 {
        let first_c = ctx.const_u32(first);
        let vertex = ctx.op_i_add(u32_1, invocation, first_c);
        let copy = |ctx: &mut EmitContext<'_>| {
            if points {
                let out_f32 = ctx.output_f32;
                let ps_var = ctx.mesh_point_size;
                let ptr = ctx.op_access_chain(out_f32, ps_var, &[vertex]);
                ctx.op_store(ptr, point_size, &[]);
            }
            copy_lines(ctx, vertex, 0, vertex_lines, &vertex_targets);
            if convert_depth_flag {
                convert_depth(ctx, vertex);
            }
        };
        if first + threads > max_vertices_u32 {
            let cond = ctx.op_u_less_than(u1, vertex, max_vertices);
            emit_if(ctx, cond, copy);
        } else {
            copy(ctx);
        }
        first += threads;
    }

    let map_arr = ctx.mesh_map;
    let prim_indices_var = ctx.mesh_primitive_indices;
    let cull_var = ctx.mesh_cull_primitive;
    let prim_base = ctx.mesh_primitive_base;
    let mut first = 0u32;
    while first < max_primitives_u32 {
        let first_c = ctx.const_u32(first);
        let primitive = ctx.op_i_add(u32_1, invocation, first_c);
        let cond = ctx.op_u_less_than(u1, primitive, count);
        emit_if(ctx, cond, |ctx| {
            let pv_c = ctx.const_u32(primitive_vertices);
            let four = ctx.const_u32(4);
            let mul = ctx.op_i_mul(u32_1, primitive, pv_c);
            let byte = ctx.op_i_add(u32_1, mul, four);
            let mut indices = [Id::INVALID; 3];
            let mut out_of_bounds = ctx.false_value;
            for element in 0..primitive_vertices {
                let elem_c = ctx.const_u32(element);
                let address = ctx.op_i_add(u32_1, byte, elem_c);
                let ptr = shared_word(ctx, map_arr, address);
                let idx_val = ctx.op_load(u32_1, ptr, &[]);
                indices[element as usize] = idx_val;
                let invalid = ctx.op_u_greater_than_equal(u1, idx_val, max_vertices);
                out_of_bounds = ctx.op_logical_or(u1, out_of_bounds, invalid);
            }
            let zero = ctx.u32_zero_value;
            for element in 0..primitive_vertices {
                indices[element as usize] =
                    ctx.op_select(u32_1, out_of_bounds, zero, indices[element as usize]);
            }
            let index_type = ctx.u32[primitive_vertices as usize];
            let output_indices = ctx.type_pointer(spv::StorageClass::Output, index_type);
            let dst_idx = ctx.op_access_chain(output_indices, prim_indices_var, &[primitive]);
            let val = if primitive_vertices == 1 {
                indices[0]
            } else {
                ctx.op_composite_construct(index_type, &indices[..primitive_vertices as usize])
            };
            ctx.op_store(dst_idx, val, &[]);
            let output_bool = ctx.type_pointer(spv::StorageClass::Output, u1);
            let dst_cull = ctx.op_access_chain(output_bool, cull_var, &[primitive, zero]);
            ctx.op_store(dst_cull, out_of_bounds, &[]);
            copy_lines(ctx, primitive, prim_base, primitive_lines, &primitive_targets);
        });
        first += threads;
    }
}

pub fn emit_isbe_read(ctx: &mut EmitContext<'_>, address: Id) -> Id {
    let u32_1 = ctx.u32[1];
    let wg = emit_workgroup_id(ctx);
    let workgroup = ctx.op_composite_extract(u32_1, wg, &[0]);
    if ctx.stage == Stage::Task {
        return workgroup;
    }
    let two = ctx.const_u32(2);
    let index = ctx.op_shift_right_logical(u32_1, address, two);
    let ptr = payload_word(ctx, index);
    let word = ctx.op_load(u32_1, ptr, &[]);
    let u1 = ctx.u1;
    let zero = ctx.u32_zero_value;
    let is_zero = ctx.op_i_equal(u1, address, zero);
    ctx.op_select(u32_1, is_zero, workgroup, word)
}

pub fn emit_isbe_read_output(ctx: &mut EmitContext<'_>, address: Id) -> Id {
    let u32_1 = ctx.u32[1];
    let two = ctx.const_u32(2);
    let index = ctx.op_shift_right_logical(u32_1, address, two);
    if ctx.stage == Stage::Task {
        let ptr = payload_word(ctx, index);
        return ctx.op_load(u32_1, ptr, &[]);
    }
    let attrs = ctx.mesh_attributes;
    let attr_words = ctx.mesh_attribute_words;
    let clamped_idx = clamped(ctx, index, attr_words);
    let ptr = shared_word(ctx, attrs, clamped_idx);
    ctx.op_load(u32_1, ptr, &[])
}

pub fn emit_isbe_write_attribute(ctx: &mut EmitContext<'_>, address: Id, value: Id) {
    let u32_1 = ctx.u32[1];
    let two = ctx.const_u32(2);
    let index = ctx.op_shift_right_logical(u32_1, address, two);
    if ctx.stage == Stage::Task {
        let ptr = payload_word(ctx, index);
        ctx.op_store(ptr, value, &[]);
        return;
    }
    let attrs = ctx.mesh_attributes;
    let attr_words = ctx.mesh_attribute_words;
    let clamped_idx = clamped(ctx, index, attr_words);
    let ptr = shared_word(ctx, attrs, clamped_idx);
    ctx.op_store(ptr, value, &[]);
}

pub fn emit_isbe_write_map_u8(ctx: &mut EmitContext<'_>, address: Id, value: Id) {
    if ctx.stage != Stage::Mesh {
        throw_not_implemented("Stage buffer map write outside mesh programs");
    }
    let u32_1 = ctx.u32[1];
    let map_arr = ctx.mesh_map;
    let map_bytes = ctx.mesh_map_bytes;
    let clamped_idx = clamped(ctx, address, map_bytes);
    let ptr = shared_word(ctx, map_arr, clamped_idx);
    let mask = ctx.const_u32(0xff);
    let byte = ctx.op_bitwise_and(u32_1, value, mask);
    ctx.op_store(ptr, byte, &[]);
}

pub fn emit_isbe_write_map_u32(
    ctx: &mut EmitContext<'_>,
    arena: &IrArena,
    address: Value,
    value: Id,
) {
    if ctx.stage != Stage::Mesh || !address.is_immediate(arena) || address.u32(arena) != 3 {
        throw_not_implemented("32-bit stage buffer map write");
    }
    let prim_cnt = ctx.mesh_primitive_count;
    ctx.op_store(prim_cnt, value, &[]);
}

impl EmitContext<'_> {
    pub(crate) fn define_mesh_task_lookup(&mut self) {
        let u32_type = self.u32[1];
        let u1 = self.u1;
        let one = self.const_u32(1);
        let function_u32 = self.type_pointer(spv::StorageClass::Function, u32_type);
        let fn_ty = self.type_function(u32_type, &[u32_type]);
        self.mesh_task_lookup = self.op_function(u32_type, spv::function_control::INLINE, fn_ty);
        let global = self.op_function_parameter(u32_type);
        self.add_new_label();
        let task_var = self.add_local_variable(function_u32, spv::StorageClass::Function, None);
        let remaining_var =
            self.add_local_variable(function_u32, spv::StorageClass::Function, None);
        let args_buf = self.mesh_task_args_buffer;
        let tasks_idx = self.const_u32(MESH_EMULATION_ARGS_TASKS);
        let tasks_ptr = buffer_word(self, args_buf, tasks_idx);
        let tasks = self.op_load(u32_type, tasks_ptr, &[]);
        let max_tasks = self.op_u_max(u32_type, tasks, one);
        let last_task = self.op_i_sub(u32_type, max_tasks, one);
        let zero = self.u32_zero_value;
        self.op_store(task_var, zero, &[]);
        self.op_store(remaining_var, tasks, &[]);

        let header = self.op_label();
        let body = self.op_label();
        let merge = self.op_label();
        self.op_branch(header);
        self.add_label(header);
        let remaining = self.op_load(u32_type, remaining_var, &[]);
        let more = self.op_u_greater_than(u1, remaining, one);
        self.op_loop_merge(merge, body, spv::loop_control::MASK_NONE, &[]);
        self.op_branch_conditional(more, body, merge);

        self.add_label(body);
        let task = self.op_load(u32_type, task_var, &[]);
        let half = self.op_shift_right_logical(u32_type, remaining, one);
        let room = self.op_i_sub(u32_type, last_task, task);
        let step = self.op_u_min(u32_type, half, room);
        let middle = self.op_i_add(u32_type, task, step);
        let offsets_buf = self.mesh_task_offsets_buffer;
        let first_ptr = buffer_word(self, offsets_buf, middle);
        let first = self.op_load(u32_type, first_ptr, &[]);
        let le = self.op_u_less_than_equal(u1, first, global);
        let next_task = self.op_select(u32_type, le, middle, task);
        self.op_store(task_var, next_task, &[]);
        let next_rem = self.op_i_sub(u32_type, remaining, half);
        self.op_store(remaining_var, next_rem, &[]);
        self.op_branch(header);

        self.add_label(merge);
        let res = self.op_load(u32_type, task_var, &[]);
        self.op_return_value(res);
        self.op_function_end();
    }

    pub(crate) fn define_compute_mesh_prologue(&mut self) {
        if !self.runtime_info.mesh_as_compute
            || (self.stage != Stage::Task && self.stage != Stage::Mesh)
        {
            return;
        }
        let void_id = self.void_id;
        let u32_1 = self.u32[1];
        let u1 = self.u1;
        let fn_ty = self.type_function(void_id, &[]);
        self.compute_mesh_prologue =
            self.op_function(void_id, spv::function_control::MASK_NONE, fn_ty);
        self.add_new_label();
        let zero = self.u32_zero_value;
        if self.stage == Stage::Mesh {
            let prim_cnt = self.mesh_primitive_count;
            self.op_store(prim_cnt, zero, &[]);
        }
        let invocation = local_invocation(self);
        let step = self.mesh_threads.max(1);
        let has_task = valid_id(self.mesh_group_index);
        let stride = self.runtime_info.mesh_task_payload_stride.max(1);
        let mut block = Id::INVALID;
        if has_task {
            let global = workgroup_x(self);
            let lookup = self.mesh_task_lookup;
            let task = self.op_function_call(u32_1, lookup, &[global]);
            let offsets_buf = self.mesh_task_offsets_buffer;
            let fg_ptr = buffer_word(self, offsets_buf, task);
            let first_group = self.op_load(u32_1, fg_ptr, &[]);
            let mgi = self.mesh_group_index;
            let diff = self.op_i_sub(u32_1, global, first_group);
            self.op_store(mgi, diff, &[]);
            let stride_c = self.const_u32(stride);
            block = self.op_i_mul(u32_1, task, stride_c);
        }

        let payload_words = self.mesh_info.payload_words;
        let payload_buf = self.mesh_task_payload_buffer;
        let payload_u32 = self.mesh_payload_u32;
        let payload_var = self.mesh_payload;
        let mut first = 0u32;
        while first < payload_words {
            let first_c = self.const_u32(first);
            let word = self.op_i_add(u32_1, invocation, first_c);
            let write = |ctx: &mut EmitContext<'_>| {
                let value = if has_task {
                    let max_s = ctx.const_u32(stride - 1);
                    let source = ctx.op_u_min(u32_1, word, max_s);
                    let src_idx = ctx.op_i_add(u32_1, block, source);
                    let src_ptr = buffer_word(ctx, payload_buf, src_idx);
                    let loaded = ctx.op_load(u32_1, src_ptr, &[]);
                    let stride_c = ctx.const_u32(stride);
                    let in_stride = ctx.op_u_less_than(u1, word, stride_c);
                    ctx.op_select(u32_1, in_stride, loaded, zero)
                } else {
                    zero
                };
                let dst = ctx.op_access_chain(payload_u32, payload_var, &[word]);
                ctx.op_store(dst, value, &[]);
            };
            if first + step > payload_words {
                let count_c = self.const_u32(payload_words);
                let cond = self.op_u_less_than(u1, word, count_c);
                emit_if(self, cond, write);
            } else {
                write(self);
            }
            first += step;
        }

        if self.stage == Stage::Mesh {
            let lines = self.mesh_info.vertex_lines.clone();
            let num_lines = lines.len() as u32;
            let max_vertices = self.mesh_info.max_vertices;
            let attrs = self.mesh_attributes;
            let nan = self.const_u32(0x7fc0_0000);
            for (line, &raw_attr) in lines.iter().enumerate() {
                if raw_attr < Attribute::PositionX.as_u32()
                    || raw_attr > Attribute::PositionW.as_u32()
                {
                    continue;
                }
                let mut vfirst = 0u32;
                while vfirst < max_vertices {
                    let first_c = self.const_u32(vfirst);
                    let vertex = self.op_i_add(u32_1, invocation, first_c);
                    let write = |ctx: &mut EmitContext<'_>| {
                        let five = ctx.const_u32(5);
                        let mask31 = ctx.const_u32(31);
                        let stride_c = ctx.const_u32(num_lines * 32);
                        let line_c = ctx.const_u32((line as u32) * 32);
                        let group = ctx.op_shift_right_logical(u32_1, vertex, five);
                        let slot = ctx.op_bitwise_and(u32_1, vertex, mask31);
                        let g_off = ctx.op_i_mul(u32_1, group, stride_c);
                        let s_off = ctx.op_i_add(u32_1, slot, line_c);
                        let index = ctx.op_i_add(u32_1, g_off, s_off);
                        let dst = shared_word(ctx, attrs, index);
                        ctx.op_store(dst, nan, &[]);
                    };
                    if vfirst + step > max_vertices {
                        let count_c = self.const_u32(max_vertices);
                        let cond = self.op_u_less_than(u1, vertex, count_c);
                        emit_if(self, cond, write);
                    } else {
                        write(self);
                    }
                    vfirst += step;
                }
            }
        }
        barrier(self);
        self.op_return();
        self.op_function_end();
    }
}

pub fn emit_mesh_prologue(ctx: &mut EmitContext<'_>) {
    if valid_id(ctx.compute_mesh_prologue) {
        let void_id = ctx.void_id;
        let func = ctx.compute_mesh_prologue;
        let _ = ctx.op_function_call(void_id, func, &[]);
        return;
    }
    let zero = ctx.u32_zero_value;
    if ctx.stage == Stage::Task {
        let one = ctx.const_u32(1);
        let ptr = payload_word(ctx, one);
        ctx.op_store(ptr, zero, &[]);
    } else if ctx.stage == Stage::Mesh {
        let prim_cnt = ctx.mesh_primitive_count;
        ctx.op_store(prim_cnt, zero, &[]);
    } else {
        return;
    }
    barrier(ctx);
}

pub fn emit_mesh_epilogue(ctx: &mut EmitContext<'_>) {
    if ctx.stage == Stage::Task {
        task_epilogue(ctx);
    } else if ctx.stage == Stage::Mesh {
        mesh_epilogue(ctx);
    }
}

/// Builds the vertex shader that draws the mesh compute-emulation output buffer.
#[must_use]
pub fn emit_mesh_emulation_vertex(
    profile: &Profile,
    mesh: &MeshInfo,
    binding: u32,
    args_binding: u32,
    convert_depth: bool,
    point_size: f32,
    primitive_id_location: u32,
) -> Vec<u32> {
    let mut module = Module::new(profile.supported_spirv);
    module.add_capability(spv::Capability::Shader);
    module.set_memory_model(spv::AddressingModel::Logical, spv::MemoryModel::GLSL450);
    module.add_extension("SPV_KHR_storage_buffer_storage_class");

    let void_type = module.type_void();
    let bool_type = module.type_bool();
    let u32_type = module.type_int(32, false);
    let s32_type = module.type_int(32, true);
    let f32_type = module.type_float(32);
    let vec4_type = module.type_vector(f32_type, 4);
    let zero_f = module.constant(f32_type, 0.0f32);
    let one_f = module.constant(f32_type, 1.0f32);
    let default_vec4 = module.constant_composite(vec4_type, &[zero_f, zero_f, zero_f, one_f]);

    let array_type = module.type_runtime_array(u32_type);
    module.decorate(array_type, spv::Decoration::ArrayStride, &[4]);
    let struct_type = module.type_struct(&[array_type]);
    module.decorate(struct_type, spv::Decoration::Block, &[]);
    module.member_decorate(struct_type, 0, spv::Decoration::Offset, &[0]);
    module.member_decorate(struct_type, 0, spv::Decoration::NonWritable, &[]);
    let ssbo_struct_ptr = module.type_pointer(spv::StorageClass::StorageBuffer, struct_type);
    let buffer =
        module.add_global_variable(ssbo_struct_ptr, spv::StorageClass::StorageBuffer, None);
    module.decorate(buffer, spv::Decoration::Binding, &[binding]);
    module.decorate(buffer, spv::Decoration::DescriptorSet, &[0]);
    module.name(buffer, "mesh_emulation_output");
    let buffer_u32 = module.type_pointer(spv::StorageClass::StorageBuffer, u32_type);
    let args = if args_binding != u32::MAX {
        let a = module.add_global_variable(ssbo_struct_ptr, spv::StorageClass::StorageBuffer, None);
        module.decorate(a, spv::Decoration::Binding, &[args_binding]);
        module.decorate(a, spv::Decoration::DescriptorSet, &[0]);
        module.name(a, "mesh_emulation_task_args");
        a
    } else {
        Id::INVALID
    };

    let mut interfaces = Vec::new();
    let in_s32_ptr = module.type_pointer(spv::StorageClass::Input, s32_type);
    let vertex_index = module.add_global_variable(in_s32_ptr, spv::StorageClass::Input, None);
    module.decorate(vertex_index, spv::Decoration::BuiltIn, &[spv::BuiltIn::VertexIndex as u32]);
    interfaces.push(vertex_index);

    let output_vec4 = module.type_pointer(spv::StorageClass::Output, vec4_type);
    let output_f32 = module.type_pointer(spv::StorageClass::Output, f32_type);
    let position = module.add_global_variable(output_vec4, spv::StorageClass::Output, None);
    module.decorate(position, spv::Decoration::BuiltIn, &[spv::BuiltIn::Position as u32]);
    interfaces.push(position);

    let corners = mesh.primitive_vertices();
    let point_size_output = if corners == 1 {
        let ps = module.add_global_variable(output_f32, spv::StorageClass::Output, None);
        module.decorate(ps, spv::Decoration::BuiltIn, &[spv::BuiltIn::PointSize as u32]);
        interfaces.push(ps);
        ps
    } else {
        Id::INVALID
    };

    module.add_capability(spv::Capability::ClipDistance);
    let one_u = module.constant(u32_type, 1u32);
    let clip_array = module.type_array(f32_type, one_u);
    let clip_ptr = module.type_pointer(spv::StorageClass::Output, clip_array);
    let clip_distance = module.add_global_variable(clip_ptr, spv::StorageClass::Output, None);
    module.decorate(clip_distance, spv::Decoration::BuiltIn, &[spv::BuiltIn::ClipDistance as u32]);
    interfaces.push(clip_distance);

    let mut generics = [Id::INVALID; NUM_GENERICS];
    let define_generic = |module: &mut Module,
                          generics: &mut [Id; NUM_GENERICS],
                          interfaces: &mut Vec<Id>,
                          attribute: Attribute| {
        let index = attribute.generic_index() as usize;
        if !valid_id(generics[index]) {
            let var = module.add_global_variable(output_vec4, spv::StorageClass::Output, None);
            module.decorate(var, spv::Decoration::Location, &[index as u32]);
            interfaces.push(var);
            generics[index] = var;
        }
    };
    for &line in &mesh.vertex_lines {
        if let Some(attr) = Attribute::try_from_u32(line)
            && attr.is_generic()
        {
            define_generic(&mut module, &mut generics, &mut interfaces, attr);
        }
    }

    let output_u32 = module.type_pointer(spv::StorageClass::Output, u32_type);
    let mut primitive_targets = Vec::with_capacity(mesh.primitive_lines.len());
    for &line in &mesh.primitive_lines {
        let mut target = Id::INVALID;
        if let Some(attr) = Attribute::try_from_u32(line) {
            if attr.is_generic() {
                define_generic(&mut module, &mut generics, &mut interfaces, attr);
            } else if attr == Attribute::Layer || attr == Attribute::ViewportIndex {
                module.add_extension("SPV_EXT_shader_viewport_index_layer");
                module.add_capability(spv::Capability::ShaderViewportIndexLayerEXT);
                if attr == Attribute::ViewportIndex && profile.support_multi_viewport {
                    module.add_capability(spv::Capability::MultiViewport);
                }
                let var = module.add_global_variable(output_u32, spv::StorageClass::Output, None);
                let bi = if attr == Attribute::Layer {
                    spv::BuiltIn::Layer
                } else {
                    spv::BuiltIn::ViewportIndex
                };
                module.decorate(var, spv::Decoration::BuiltIn, &[bi as u32]);
                interfaces.push(var);
                target = var;
            } else if attr == Attribute::PrimitiveId && primitive_id_location != u32::MAX {
                let var = module.add_global_variable(output_u32, spv::StorageClass::Output, None);
                module.decorate(var, spv::Decoration::Location, &[primitive_id_location]);
                interfaces.push(var);
                target = var;
            }
        }
        primitive_targets.push(target);
    }

    if profile.supported_spirv >= 0x0001_0400 {
        interfaces.push(buffer);
        if valid_id(args) {
            interfaces.push(args);
        }
    }

    let main_fn_ty = module.type_function(void_type, &[]);
    let main = module.op_function(void_type, spv::function_control::MASK_NONE, main_fn_ty);
    module.add_new_label();

    let zero_u = module.constant(u32_type, 0u32);
    let load_word = |module: &mut Module, word_index: Id| {
        let ptr = module.op_access_chain(buffer_u32, buffer, &[zero_u, word_index]);
        module.op_load(u32_type, ptr, &[])
    };

    let vertex_lines = mesh.vertex_lines.len() as u32;
    let max_primitives = mesh.max_primitives.max(1);
    let raw_vi = module.op_load(s32_type, vertex_index, &[]);
    let draw_vertex = module.op_bitcast(u32_type, raw_vi);
    let corners_c = module.constant(u32_type, corners);
    let max_prim_c = module.constant(u32_type, max_primitives);
    let slot = module.op_u_div(u32_type, draw_vertex, corners_c);
    let corner = module.op_u_mod(u32_type, draw_vertex, corners_c);
    let workgroup = module.op_u_div(u32_type, slot, max_prim_c);
    let primitive = module.op_u_mod(u32_type, slot, max_prim_c);
    let bw_c = module.constant(u32_type, mesh_emulation_block_words(mesh));
    let mut block = module.op_i_mul(u32_type, workgroup, bw_c);
    if valid_id(args) {
        let args_base_c = module.constant(u32_type, MESH_EMULATION_ARGS_BASE);
        let ptr = module.op_access_chain(buffer_u32, args, &[zero_u, args_base_c]);
        let base_off = module.op_load(u32_type, ptr, &[]);
        block = module.op_i_add(u32_type, block, base_off);
    }
    let vwords_c = module.constant(u32_type, mesh.max_vertices * vertex_lines);
    let block_idx_base = module.op_i_add(u32_type, block, vwords_c);
    let prim_corners = module.op_i_mul(u32_type, primitive, corners_c);
    let prim_corner = module.op_i_add(u32_type, prim_corners, corner);
    let index_word = module.op_i_add(u32_type, block_idx_base, prim_corner);
    let index = load_word(&mut module, index_word);
    let unused_c = module.constant(u32_type, MESH_EMULATION_UNUSED_VERTEX);
    let unused = module.op_i_equal(bool_type, index, unused_c);
    let max_v_idx = module.constant(u32_type, mesh.max_vertices.max(1) - 1);
    let vertex = module.op_u_min(u32_type, index, max_v_idx);
    let vlines_c = module.constant(u32_type, vertex_lines);
    let v_off = module.op_i_mul(u32_type, vertex, vlines_c);
    let vertex_base = module.op_i_add(u32_type, block, v_off);

    module.op_store(position, default_vec4, &[]);
    if valid_id(point_size_output) {
        let ps_c = module.constant(f32_type, point_size);
        let ps_val = module.op_select(f32_type, unused, one_f, ps_c);
        module.op_store(point_size_output, ps_val, &[]);
    }
    for &generic in &generics {
        if valid_id(generic) {
            module.op_store(generic, default_vec4, &[]);
        }
    }

    let mut position_z = Id::INVALID;
    let mut position_w = Id::INVALID;
    for (line, &raw_attr) in mesh.vertex_lines.iter().enumerate() {
        let Some(attribute) = Attribute::try_from_u32(raw_attr) else {
            continue;
        };
        let line_c = module.constant(u32_type, line as u32);
        let word_idx = module.op_i_add(u32_type, vertex_base, line_c);
        let word = load_word(&mut module, word_idx);
        let value = module.op_bitcast(f32_type, word);
        if attribute >= Attribute::PositionX && attribute <= Attribute::PositionW {
            let element = attribute.as_u32() - Attribute::PositionX.as_u32();
            let elem_c = module.constant(u32_type, element);
            let dst = module.op_access_chain(output_f32, position, &[elem_c]);
            module.op_store(dst, value, &[]);
            if element == 2 {
                position_z = value;
            } else if element == 3 {
                position_w = value;
            }
        } else if attribute.is_generic() {
            let elem_c = module.constant(u32_type, attribute.generic_element());
            let dst = module.op_access_chain(
                output_f32,
                generics[attribute.generic_index() as usize],
                &[elem_c],
            );
            module.op_store(dst, value, &[]);
        } else if attribute == Attribute::PointSize && valid_id(point_size_output) {
            let ps_val = module.op_select(f32_type, unused, one_f, value);
            module.op_store(point_size_output, ps_val, &[]);
        }
    }

    let primitive_lines = mesh.primitive_lines.len() as u32;
    let pline_start_c =
        module.constant(u32_type, mesh.max_vertices * vertex_lines + mesh.max_primitives * corners);
    let pline_block = module.op_i_add(u32_type, block, pline_start_c);
    let plines_c = module.constant(u32_type, primitive_lines);
    let pline_off = module.op_i_mul(u32_type, primitive, plines_c);
    let primitive_line_base = module.op_i_add(u32_type, pline_block, pline_off);
    for (line, &raw_attr) in mesh.primitive_lines.iter().enumerate() {
        let Some(attribute) = Attribute::try_from_u32(raw_attr) else {
            continue;
        };
        let is_generic = attribute.is_generic();
        if !is_generic && !valid_id(primitive_targets[line]) {
            continue;
        }
        let line_c = module.constant(u32_type, line as u32);
        let word_idx = module.op_i_add(u32_type, primitive_line_base, line_c);
        let word = load_word(&mut module, word_idx);
        if is_generic {
            let elem_c = module.constant(u32_type, attribute.generic_element());
            let dst = module.op_access_chain(
                output_f32,
                generics[attribute.generic_index() as usize],
                &[elem_c],
            );
            let fval = module.op_bitcast(f32_type, word);
            module.op_store(dst, fval, &[]);
        } else {
            let val = module.op_select(u32_type, unused, zero_u, word);
            module.op_store(primitive_targets[line], val, &[]);
        }
    }

    if convert_depth && valid_id(position_z) && valid_id(position_w) {
        let sum = module.op_f_add(f32_type, position_z, position_w);
        let half = module.constant(f32_type, 0.5f32);
        let z = module.op_f_mul(f32_type, sum, half);
        let two_c = module.constant(u32_type, 2u32);
        let dst = module.op_access_chain(output_f32, position, &[two_c]);
        module.op_store(dst, z, &[]);
    }

    let two_f = module.constant(f32_type, 2.0f32);
    let outside = module.constant_composite(vec4_type, &[two_f, two_f, zero_f, one_f]);
    let bvec4 = module.type_vector(bool_type, 4);
    let unused4 = module.op_composite_construct(bvec4, &[unused, unused, unused, unused]);
    let cur_pos = module.op_load(vec4_type, position, &[]);
    let final_pos = module.op_select(vec4_type, unused4, outside, cur_pos);
    module.op_store(position, final_pos, &[]);
    let neg_one_f = module.constant(f32_type, -1.0f32);
    let clip_val = module.op_select(f32_type, unused, neg_one_f, one_f);
    let clip_dst = module.op_access_chain(output_f32, clip_distance, &[zero_u]);
    module.op_store(clip_dst, clip_val, &[]);

    module.op_return();
    module.op_function_end();
    module.add_entry_point(spv::ExecutionModel::Vertex, main, "main", &interfaces);
    module.assemble()
}

/// Builds the 1-invocation distribution compute pass between emulated task and mesh dispatches.
#[must_use]
pub fn emit_mesh_emulation_distribution(profile: &Profile) -> Vec<u32> {
    let mut module = Module::new(profile.supported_spirv);
    module.add_capability(spv::Capability::Shader);
    module.set_memory_model(spv::AddressingModel::Logical, spv::MemoryModel::GLSL450);
    module.add_extension("SPV_KHR_storage_buffer_storage_class");

    let void_type = module.type_void();
    let bool_type = module.type_bool();
    let u32_type = module.type_int(32, false);

    let array_type = module.type_runtime_array(u32_type);
    module.decorate(array_type, spv::Decoration::ArrayStride, &[4]);
    let struct_type = module.type_struct(&[array_type]);
    module.decorate(struct_type, spv::Decoration::Block, &[]);
    module.member_decorate(struct_type, 0, spv::Decoration::Offset, &[0]);
    let buffer_pointer = module.type_pointer(spv::StorageClass::StorageBuffer, struct_type);
    let buffer_u32 = module.type_pointer(spv::StorageClass::StorageBuffer, u32_type);

    let mut interfaces = Vec::new();
    let mut define_buffer = |module: &mut Module, binding: u32, name: &str| {
        let buf =
            module.add_global_variable(buffer_pointer, spv::StorageClass::StorageBuffer, None);
        module.decorate(buf, spv::Decoration::Binding, &[binding]);
        module.decorate(buf, spv::Decoration::DescriptorSet, &[0]);
        module.name(buf, name);
        interfaces.push(buf);
        buf
    };
    let payload = define_buffer(&mut module, 0, "payload");
    let offsets = define_buffer(&mut module, 1, "offsets");
    let args = define_buffer(&mut module, 2, "args");
    let counter = define_buffer(&mut module, 3, "arena_counter");

    const NUM_CONSTANTS: usize = size_of::<MeshEmulationDistributionConstants>() / size_of::<u32>();
    let members = [u32_type; NUM_CONSTANTS];
    let constants_type = module.type_struct(&members);
    module.decorate(constants_type, spv::Decoration::Block, &[]);
    for member in 0..NUM_CONSTANTS as u32 {
        module.member_decorate(constants_type, member, spv::Decoration::Offset, &[member * 4]);
    }
    let pc_struct_ptr = module.type_pointer(spv::StorageClass::PushConstant, constants_type);
    let constants =
        module.add_global_variable(pc_struct_ptr, spv::StorageClass::PushConstant, None);
    interfaces.push(constants);
    let constant_u32 = module.type_pointer(spv::StorageClass::PushConstant, u32_type);
    if profile.supported_spirv < 0x0001_0400 {
        interfaces.clear();
    }

    let c0 = module.constant(u32_type, 0u32);
    let c1 = module.constant(u32_type, 1u32);
    let c2 = module.constant(u32_type, 2u32);
    let c_max = module.constant(u32_type, u32::MAX);
    let word = |module: &mut Module, buffer: Id, index: Id| {
        module.op_access_chain(buffer_u32, buffer, &[c0, index])
    };

    let main_fn_ty = module.type_function(void_type, &[]);
    let main = module.op_function(void_type, spv::function_control::MASK_NONE, main_fn_ty);
    module.add_new_label();

    let function_u32 = module.type_pointer(spv::StorageClass::Function, u32_type);
    let total_var = module.add_local_variable(function_u32, spv::StorageClass::Function, None);
    let task_var = module.add_local_variable(function_u32, spv::StorageClass::Function, None);
    let push = |module: &mut Module, member: u32| {
        let m_c = module.constant(u32_type, member);
        let ptr = module.op_access_chain(constant_u32, constants, &[m_c]);
        module.op_load(u32_type, ptr, &[])
    };
    let tasks = push(&mut module, 0);
    let payload_words = push(&mut module, 1);
    let capacity_words = push(&mut module, 2);
    let block_words = push(&mut module, 3);
    let vertices_per_group = push(&mut module, 4);
    let max_groups = push(&mut module, 5);
    let args_base = push(&mut module, 6);

    module.op_store(total_var, c0, &[]);
    module.op_store(task_var, c0, &[]);

    let header = module.op_label();
    let condition_label = module.op_label();
    let body_label = module.op_label();
    let continue_label = module.op_label();
    let merge = module.op_label();
    module.op_branch(header);
    module.add_label(header);
    module.op_loop_merge(merge, continue_label, spv::loop_control::MASK_NONE, &[]);
    module.op_branch(condition_label);
    module.add_label(condition_label);
    let task = module.op_load(u32_type, task_var, &[]);
    let cond = module.op_u_less_than(bool_type, task, tasks);
    module.op_branch_conditional(cond, body_label, merge);
    module.add_label(body_label);
    {
        let total = module.op_load(u32_type, total_var, &[]);
        let p_off = module.op_i_mul(u32_type, task, payload_words);
        let req_idx = module.op_i_add(u32_type, p_off, c1);
        let req_ptr = word(&mut module, payload, req_idx);
        let requested = module.op_load(u32_type, req_ptr, &[]);
        let off_ptr = word(&mut module, offsets, task);
        module.op_store(off_ptr, total, &[]);
        let sum = module.op_i_add(u32_type, total, requested);
        let overflow = module.op_u_less_than(bool_type, sum, total);
        let next_total = module.op_select(u32_type, overflow, c_max, sum);
        module.op_store(total_var, next_total, &[]);
    }
    module.op_branch(continue_label);
    module.add_label(continue_label);
    let cur_task = module.op_load(u32_type, task_var, &[]);
    let next_task = module.op_i_add(u32_type, cur_task, c1);
    module.op_store(task_var, next_task, &[]);
    module.op_branch(header);
    module.add_label(merge);

    let total = module.op_load(u32_type, total_var, &[]);
    let ctr_ptr = word(&mut module, counter, c0);
    let base = module.op_load(u32_type, ctr_ptr, &[]);
    let headroom = module.op_i_sub(u32_type, c_max, base);
    let max_total = module.op_u_div(u32_type, headroom, block_words);
    let sat = module.op_u_greater_than(bool_type, total, max_total);
    let alloc = module.op_i_mul(u32_type, total, block_words);
    let new_base = module.op_i_add(u32_type, base, alloc);
    let next_ctr = module.op_select(u32_type, sat, c_max, new_base);
    let ctr_ptr2 = word(&mut module, counter, c0);
    module.op_store(ctr_ptr2, next_ctr, &[]);

    let has_room = module.op_u_less_than(bool_type, base, capacity_words);
    let diff = module.op_i_sub(u32_type, capacity_words, base);
    let room = module.op_select(u32_type, has_room, diff, c0);

    const DRAW: u32 = MESH_EMULATION_DRAW_ARGS_OFFSET / 4;
    let draw_c0 = module.constant(u32_type, DRAW);
    let draw_c1 = module.constant(u32_type, DRAW + 1);
    let draw_c2 = module.constant(u32_type, DRAW + 2);
    let draw_c3 = module.constant(u32_type, DRAW + 3);
    let vertex_count = word(&mut module, args, draw_c0);

    let begin_draw = module.op_label();
    let continue_draw = module.op_label();
    let draw_merge = module.op_label();
    let first_chunk = module.op_i_equal(bool_type, args_base, c0);
    module.op_selection_merge(draw_merge, spv::selection_control::MASK_NONE);
    module.op_branch_conditional(first_chunk, begin_draw, continue_draw);
    module.add_label(begin_draw);
    let d1 = word(&mut module, args, draw_c1);
    let d2 = word(&mut module, args, draw_c2);
    let d3 = word(&mut module, args, draw_c3);
    module.op_store(d1, c1, &[]);
    module.op_store(d2, c0, &[]);
    module.op_store(d3, c0, &[]);
    module.op_branch(draw_merge);
    module.add_label(continue_draw);
    let previous = module.op_load(u32_type, vertex_count, &[]);
    module.op_branch(draw_merge);
    module.add_label(draw_merge);
    let previous_vertices = module.op_phi(u32_type, &[c0, begin_draw, previous, continue_draw]);
    let prev_groups = module.op_u_div(u32_type, previous_vertices, vertices_per_group);
    let remaining = module.op_i_sub(u32_type, max_groups, prev_groups);
    let room_groups = module.op_u_div(u32_type, room, block_words);
    let fit = module.op_u_min(u32_type, total, room_groups);
    let dispatched = module.op_u_min(u32_type, fit, remaining);

    let chunk_arg = |module: &mut Module, index: u32| {
        let idx_c = module.constant(u32_type, index);
        let a = module.op_i_add(u32_type, args_base, idx_c);
        word(module, args, a)
    };
    let a0 = chunk_arg(&mut module, 0);
    let a1 = chunk_arg(&mut module, 1);
    let a2 = chunk_arg(&mut module, 2);
    let a_req = chunk_arg(&mut module, MESH_EMULATION_ARGS_REQUESTED);
    let a_base = chunk_arg(&mut module, MESH_EMULATION_ARGS_BASE);
    let a_tasks = chunk_arg(&mut module, MESH_EMULATION_ARGS_TASKS);
    module.op_store(a0, dispatched, &[]);
    module.op_store(a1, c1, &[]);
    module.op_store(a2, c1, &[]);
    module.op_store(a_req, total, &[]);
    let added_verts = module.op_i_mul(u32_type, dispatched, vertices_per_group);
    let next_verts = module.op_i_add(u32_type, previous_vertices, added_verts);
    module.op_store(vertex_count, next_verts, &[]);
    module.op_store(a_base, base, &[]);
    module.op_store(a_tasks, tasks, &[]);
    let _ = c2;

    module.op_return();
    module.op_function_end();
    module.add_entry_point(spv::ExecutionModel::GLCompute, main, "main", &interfaces);
    module.add_execution_mode(main, spv::ExecutionMode::LocalSize, &[1, 1, 1]);
    module.assemble()
}
