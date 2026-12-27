//! Maxwell program translation pipeline, dual-vertex merging, and geometry passthrough lowering.
//!
//! Ported 1:1 from the upstream reference `shader_recompiler/frontend/maxwell/translate_program.{h,cpp}`.

use std::collections::{BTreeMap, VecDeque};

use crate::environment::Environment;
use crate::exception::{throw_invalid_argument, throw_not_implemented};
use crate::frontend::ir::{
    AbstractSyntaxList, AbstractSyntaxNode, AssociatedInsts, Attribute, BlockList, BlockRef,
    IREmitter, InstRef, IrArena, NUM_FIXED_FNC_TEXTURE, NUM_GENERICS, NUM_REGS, NUM_USER_REGS,
    Opcode, Program, Reg, U1, U32, Value, post_order,
};
use crate::frontend::maxwell::control_flow::Cfg;
use crate::frontend::maxwell::structured_control_flow::build_asl;
use crate::host_translate_info::HostTranslateInfo;
use crate::ir_opt;
use crate::program_header::{OutputTopology, PixelImap, ProgramHeader};
use crate::runtime_info::{AttributeType, RuntimeInfo};
use crate::shader_info::{Interpolation, StorageBufferDescriptor};
use crate::stage::Stage;
use crate::storage_write_extent::StorageWriteExtent;
use crate::varying_state::VaryingState;

fn generate_blocks(arena: &mut IrArena, syntax_list: &AbstractSyntaxList) -> BlockList {
    let mut blocks = Vec::new();
    let mut order_index = 0u32;
    for &node in syntax_list {
        if let AbstractSyntaxNode::Block(b) = node {
            blocks.push(b);
            arena.block_mut(b).set_order(order_index);
            order_index += 1;
        }
    }
    blocks
}

fn remove_unreachable_blocks(program: &mut Program) {
    if program.blocks.len() == program.post_order_blocks.len() {
        return;
    }
    if program.blocks.len() <= 1 {
        return;
    }
    let first = program.blocks[0];
    let mut kept = Vec::with_capacity(program.blocks.len());
    kept.push(first);
    for &block in &program.blocks[1..] {
        if !program.arena.block(block).imm_predecessors().is_empty() {
            kept.push(block);
        }
    }
    program.blocks = kept;
}

fn collect_interpolation_info(env: &dyn Environment, program: &mut Program) {
    if program.stage != Stage::Fragment {
        return;
    }
    let sph = env.sph();
    for (index, slot) in program.info.interpolation.iter_mut().enumerate().take(NUM_GENERICS) {
        let mut imap: Option<PixelImap> = None;
        for value in sph.ps_generic_input_map(index as u32) {
            if value == PixelImap::Unused {
                continue;
            }
            if let Some(prev) = imap
                && prev != value
            {
                throw_not_implemented("Per component interpolation");
            }
            imap = Some(value);
        }
        let Some(mode) = imap else {
            continue;
        };
        *slot = match mode {
            PixelImap::Unused | PixelImap::Perspective => Interpolation::Smooth,
            PixelImap::Constant => Interpolation::Flat,
            PixelImap::ScreenLinear => Interpolation::NoPerspective,
        };
    }
}

fn add_nvn_storage_buffers(program: &mut Program, host_info: &HostTranslateInfo) {
    if !program.info.uses_global_memory {
        return;
    }
    let driver_cbuf = 0u32;
    let descriptor_size = 0x10u32;
    let num_buffers = 16u32;
    let base = match program.stage {
        Stage::VertexA | Stage::VertexB | Stage::Task => 0x110u32,
        Stage::TessellationControl => 0x210u32,
        Stage::TessellationEval | Stage::Mesh => 0x310u32,
        Stage::Geometry => 0x410u32,
        Stage::Fragment => 0x510u32,
        Stage::Compute => 0x310u32,
    };
    let stores_global = program.info.stores_global_memory;
    let nvn_used = program.info.nvn_buffer_used;
    let limit = ir_opt::storage_buffer_limit(host_info);
    let descs = &mut program.info.storage_buffers_descriptors;
    for index in 0..num_buffers {
        if ((nvn_used >> index) & 1) == 0 {
            continue;
        }
        let offset = base + index * descriptor_size;
        if let Some(existing) =
            descs.iter_mut().find(|d| d.cbuf_index == driver_cbuf && d.cbuf_offset == offset)
        {
            existing.is_written |= stores_global;
            if stores_global {
                existing.write_extent = StorageWriteExtent::default();
            }
            continue;
        }
        if descs.len() >= limit {
            throw_not_implemented(format!(
                "Binding {} storage buffers to a stage that binds {limit}",
                descs.len() + 1
            ));
        }
        descs.push(StorageBufferDescriptor {
            cbuf_index: driver_cbuf,
            cbuf_offset: offset,
            count: 1,
            is_written: stores_global,
            ..StorageBufferDescriptor::default()
        });
    }
}

fn generate_legacy_to_generic_mappings(
    state: &VaryingState,
    mut unused_generics: VecDeque<Attribute>,
    previous_stage_mapping: &BTreeMap<Attribute, Attribute>,
) -> BTreeMap<Attribute, Attribute> {
    let mut mapping = BTreeMap::new();
    let mut update_mapping = |attr: Attribute, count: usize| {
        if previous_stage_mapping.contains_key(&attr) {
            for i in 0..count {
                let k = attr.add(i);
                mapping.insert(k, previous_stage_mapping[&k]);
            }
        } else {
            let base = unused_generics.pop_front().unwrap();
            for i in 0..count {
                mapping.insert(attr.add(i), base.add(i));
            }
        }
    };
    for index in 0..4 {
        let attr = Attribute::ColorFrontDiffuseR.add(index * 4);
        if state.any_component(attr) {
            update_mapping(attr, 4);
        }
    }
    if state.get(Attribute::FogCoordinate) {
        update_mapping(Attribute::FogCoordinate, 1);
    }
    for index in 0..NUM_FIXED_FNC_TEXTURE {
        let attr = Attribute::FixedFncTexture0S.add(index * 4);
        if state.any_component(attr) {
            update_mapping(attr, 4);
        }
    }
    mapping
}

fn emit_geometry_passthrough(
    ir: &mut IREmitter<'_>,
    output_vertices: u32,
    passthrough_mask: &VaryingState,
    passthrough_position: bool,
    passthrough_layer_attr: Option<Attribute>,
    viewport_mask_reg: Option<Reg>,
) {
    const CULLED_POSITION: [f32; 4] = [2.0, 2.0, 2.0, 1.0];
    let mut culled: U1 = ir.imm1(false);
    let mut viewport: U32 = ir.imm32(0);
    if let Some(mask_reg) = viewport_mask_reg {
        let mask = ir.get_reg(mask_reg);
        let neg_mask = ir.ineg(mask);
        let lowest_bit = ir.bitwise_and(mask, neg_mask);
        let zero = ir.imm32(0);
        culled = ir.iequal(mask, zero);
        let msb = ir.find_u_msb(lowest_bit);
        viewport = ir.select(culled, zero, msb);
    }
    let zero = ir.imm32(0);
    for i in 0..output_vertices {
        let vtx = ir.imm32(i);
        for j in 0..32 {
            if !passthrough_mask.any_generic(j) {
                continue;
            }
            let attr = Attribute::Generic0X.add(j * 4);
            for comp in 0..4 {
                let a = attr.add(comp);
                let val = ir.get_attribute_vertex(a, vtx);
                ir.set_attribute(a, val, zero);
            }
        }
        if passthrough_position {
            let attr = Attribute::PositionX;
            for (component, &culled_coord) in CULLED_POSITION.iter().enumerate() {
                let a = attr.add(component);
                let mut value = ir.get_attribute_vertex(a, vtx);
                if viewport_mask_reg.is_some() {
                    let culled_val = ir.imm32_f32(culled_coord);
                    value = ir.select(culled, culled_val, value);
                }
                ir.set_attribute(a, value, zero);
            }
        }
        if viewport_mask_reg.is_some() {
            let vp_f32 = ir.bit_cast_f32_u32(viewport);
            ir.set_attribute(Attribute::ViewportIndex, vp_f32, zero);
        }
        if let Some(layer_attr) = passthrough_layer_attr {
            let layer_val = ir.get_attribute(layer_attr);
            ir.set_attribute(Attribute::Layer, layer_val, zero);
        }
        ir.emit_vertex(zero);
    }
    ir.end_primitive(zero);
}

const fn get_output_topology_vertices(output_topology: OutputTopology) -> u32 {
    match output_topology {
        OutputTopology::PointList => 1,
        OutputTopology::LineStrip => 2,
        OutputTopology::TriangleStrip => 3,
    }
}

fn find_free_register(program: &Program) -> Option<Reg> {
    let mut used = [false; NUM_REGS];
    for &block in &program.blocks {
        for inst_ref in program.arena.block_iter(block) {
            let inst = program.arena.inst(inst_ref);
            let op = inst.opcode();
            if op == Opcode::GetRegister || op == Opcode::SetRegister {
                used[inst.arg(0).reg().index()] = true;
            }
        }
    }
    for index in (0..NUM_USER_REGS).rev() {
        if !used[index] {
            return Some(Reg::from_u32(index as u32));
        }
    }
    None
}

fn lower_viewport_mask(program: &mut Program) -> Option<Reg> {
    let reg = find_free_register(program)?;
    if program.blocks.is_empty() {
        return None;
    }
    let mut stores_mask = false;
    let blocks = program.blocks.clone();
    for block in blocks {
        let insts = program.arena.block_insts(block);
        for inst_ref in insts {
            let (is_vmask, val_arg) = {
                let inst = program.arena.inst(inst_ref);
                if inst.opcode() == Opcode::SetAttribute
                    && inst.arg(0).attribute() == Attribute::ViewportMask
                {
                    (true, inst.arg(1))
                } else {
                    (false, Value::Void)
                }
            };
            if !is_vmask {
                continue;
            }
            {
                let mut ir = IREmitter::at(&mut program.arena, block, Some(inst_ref));
                let u32_val = ir.bit_cast_u32_f32(val_arg);
                ir.set_reg(reg, u32_val);
            }
            program.arena.invalidate(inst_ref);
            stores_mask = true;
        }
    }
    if !stores_mask {
        return None;
    }
    let entry = program.blocks[0];
    let mut ir = IREmitter::at_begin(&mut program.arena, entry);
    let one = ir.imm32(1);
    ir.set_reg(reg, one);
    Some(reg)
}

fn lower_geometry_passthrough(program: &mut Program, host_info: &HostTranslateInfo) {
    let viewport_mask_reg =
        if !host_info.support_viewport_mask { lower_viewport_mask(program) } else { None };
    let output_vertices = program.output_vertices;
    let passthrough = program.info.passthrough;
    let passthrough_position = passthrough.any_component(Attribute::PositionX);
    let blocks = program.blocks.clone();
    for block in blocks {
        let insts = program.arena.block_insts(block);
        for inst_ref in insts {
            if program.arena.inst(inst_ref).opcode() == Opcode::Epilogue {
                let mut ir = IREmitter::at(&mut program.arena, block, Some(inst_ref));
                emit_geometry_passthrough(
                    &mut ir,
                    output_vertices,
                    &passthrough,
                    passthrough_position,
                    None,
                    viewport_mask_reg,
                );
            }
        }
    }
}

fn add_mesh_lines(sph: &ProgramHeader, lines: &mut Vec<u32>) {
    if sph.vtg_omap_systemc_clip_distances() != 0
        || sph.vtg_omap_systemc_point_sprite_s()
        || sph.vtg_omap_systemc_point_sprite_t()
        || sph.vtg_omap_systemc_fog_coordinate()
        || sph.vtg_omap_systemc_tess_u()
        || sph.vtg_omap_systemc_tess_v()
        || sph.vtg_omap_systemc_instance_id()
        || sph.vtg_omap_systemc_vertex_id()
    {
        throw_not_implemented("Mesh outputs past the generic attributes");
    }
    let sysb = sph.vtg_omap_systemb_raw();
    for bit in 0..8u32 {
        if ((sysb >> bit) & 1) != 0 {
            lines.push(Attribute::PrimitiveId.as_u32() + bit);
        }
    }
    for generic in 0..32usize {
        let mask = sph.vtg_output_generic(generic);
        for (element, &enabled) in mask.iter().enumerate() {
            if enabled {
                lines.push(Attribute::Generic0X.as_u32() + (generic as u32) * 4 + element as u32);
            }
        }
    }
}

fn tighten_output_vertices(program: &mut Program) {
    if program.stage != Stage::Geometry || program.is_geometry_passthrough {
        return;
    }
    let has_loops =
        program.syntax_list.iter().any(|node| matches!(*node, AbstractSyntaxNode::Loop { .. }));
    if has_loops {
        return;
    }
    let mut num_emits = 0u32;
    for &block in &program.blocks {
        for inst_ref in program.arena.block_iter(block) {
            if program.arena.inst(inst_ref).opcode() == Opcode::EmitVertex {
                num_emits += 1;
            }
        }
    }
    if num_emits != 0 {
        program.output_vertices = program.output_vertices.min(num_emits);
    }
}

const fn is_shared_memory_access(opcode: Opcode) -> bool {
    matches!(
        opcode,
        Opcode::LoadSharedU8
            | Opcode::LoadSharedS8
            | Opcode::LoadSharedU16
            | Opcode::LoadSharedS16
            | Opcode::LoadSharedU32
            | Opcode::LoadSharedU64
            | Opcode::LoadSharedU128
            | Opcode::WriteSharedU8
            | Opcode::WriteSharedU16
            | Opcode::WriteSharedU32
            | Opcode::WriteSharedU64
            | Opcode::WriteSharedU128
            | Opcode::SharedAtomicIAdd32
            | Opcode::SharedAtomicSMin32
            | Opcode::SharedAtomicUMin32
            | Opcode::SharedAtomicSMax32
            | Opcode::SharedAtomicUMax32
            | Opcode::SharedAtomicInc32
            | Opcode::SharedAtomicDec32
            | Opcode::SharedAtomicAnd32
            | Opcode::SharedAtomicOr32
            | Opcode::SharedAtomicXor32
            | Opcode::SharedAtomicExchange32
            | Opcode::SharedAtomicCompareExchange32
            | Opcode::SharedAtomicExchange64
            | Opcode::SharedAtomicExchange32x2
    )
}

const fn stage_name(stage: Stage) -> &'static str {
    match stage {
        Stage::VertexA | Stage::VertexB => "vertex",
        Stage::TessellationControl => "tessellation control",
        Stage::TessellationEval => "tessellation evaluation",
        Stage::Geometry => "geometry",
        Stage::Fragment => "fragment",
        Stage::Compute => "compute",
        Stage::Task => "task",
        Stage::Mesh => "mesh",
    }
}

fn reject_shared_memory_access_without_shared_memory(
    program: &Program,
    launch_shared_memory_size: u32,
) {
    if launch_shared_memory_size != 0 {
        return;
    }
    for &block in &program.blocks {
        for inst_ref in program.arena.block_iter(block) {
            let op = program.arena.inst(inst_ref).opcode();
            if is_shared_memory_access(op) {
                throw_not_implemented(format!(
                    "Shared memory access ({op}) in a {} program without shared memory",
                    stage_name(program.stage)
                ));
            }
        }
    }
}

/// Drops passthrough generics from an emulated passthrough geometry shader that the previous
/// stage never writes.
pub fn trim_geometry_passthrough(program: &mut Program, previous_stores: &VaryingState) {
    if !program.is_geometry_passthrough {
        return;
    }
    let mut dropped = 0u32;
    for j in 0..32usize {
        if program.info.passthrough.any_generic(j) && !previous_stores.any_generic(j) {
            dropped |= 1u32 << j;
        }
    }
    if dropped == 0 {
        return;
    }
    let blocks = program.blocks.clone();
    for block in blocks {
        let insts = program.arena.block_insts(block);
        for inst_ref in insts {
            let should_invalidate = {
                let inst = program.arena.inst(inst_ref);
                if inst.opcode() == Opcode::SetAttribute {
                    let attr = inst.arg(0).attribute();
                    attr.is_generic() && ((dropped >> attr.generic_index()) & 1) != 0
                } else {
                    false
                }
            };
            if should_invalidate {
                program.arena.invalidate(inst_ref);
            }
        }
    }
    for j in 0..32usize {
        if ((dropped >> j) & 1) == 0 {
            continue;
        }
        let base = Attribute::Generic0X.as_usize() + j * 4;
        for component in 0..4 {
            program.info.passthrough.set_raw(base + component, false);
            program.info.stores.set_raw(base + component, false);
        }
    }
}

/// Translates a Maxwell [`Cfg`] into a fully optimized SSA IR [`Program`].
pub fn translate_program(
    env: &mut dyn Environment,
    cfg: &Cfg,
    host_info: &HostTranslateInfo,
) -> Program {
    let mut normalized_host_info = *host_info;
    normalized_host_info.apply_descriptor_limit_policy();

    let mut program = Program::new();
    program.syntax_list = build_asl(&mut program.arena, env, cfg, &normalized_host_info);
    program.blocks = generate_blocks(&mut program.arena, &program.syntax_list);
    program.post_order_blocks = post_order(&program.arena, &program.syntax_list[0]);
    program.stage = env.shader_stage();
    program.local_memory_size = env.local_memory_size();

    match program.stage {
        Stage::TessellationControl => {
            program.invocations = env.sph().threads_per_input_primitive();
        }
        Stage::Geometry => {
            let sph = *env.sph();
            program.output_topology = sph.output_topology();
            program.output_vertices = sph.max_output_vertices();
            program.invocations = sph.threads_per_input_primitive();
            program.is_geometry_passthrough = sph.geometry_passthrough();
            if program.is_geometry_passthrough {
                let mask = *env.gp_passthrough_mask();
                for i in 0..(mask.len() * 32) {
                    let allowed = (i >= Attribute::PositionX.as_usize()
                        && i <= Attribute::PositionW.as_usize())
                        || (i >= Attribute::Generic0X.as_usize()
                            && i <= Attribute::Generic31W.as_usize());
                    let enabled = allowed && ((mask[i / 32] >> (i % 32)) & 1) == 0;
                    program.info.passthrough.set_raw(i, enabled);
                }
                if !normalized_host_info.support_geometry_shader_passthrough {
                    for i in 0..512 {
                        if i < Attribute::PositionX.as_usize()
                            || i > Attribute::Generic31W.as_usize()
                        {
                            program.info.passthrough.set_raw(i, false);
                        }
                    }
                    program.output_vertices = get_output_topology_vertices(program.output_topology);
                    lower_geometry_passthrough(&mut program, &normalized_host_info);
                }
            }
        }
        Stage::Compute => {
            program.workgroup_size = env.workgroup_size();
            program.shared_memory_size = env.shared_memory_size();
        }
        Stage::Task | Stage::Mesh => {
            let registers = *env.mesh_registers();
            let shader_a = registers[0];
            let shader_b = registers[1];
            let init = registers[2];
            let lines = ((init >> 12) & 0x1ff).max((init >> 22) & 0x1ff);
            program.mesh.payload_words = lines.max(1) * 32;
            program.mesh.topology = shader_a & 0xf;
            program.mesh.max_vertices = (shader_a >> 4) & 0x1ff;
            program.mesh.max_primitives = (shader_a >> 13) & 0x3ff;
            let threads =
                if program.stage == Stage::Task { init & 0x3f } else { (shader_b >> 20) & 0x3f };
            program.workgroup_size = [threads.max(1), 1, 1];
            if program.stage == Stage::Mesh {
                if program.mesh.topology != 0
                    && program.mesh.topology != 1
                    && program.mesh.topology != 4
                {
                    throw_not_implemented(format!(
                        "Mesh output topology {} (SET_MESH_SHADER_A {shader_a:#010x})",
                        program.mesh.topology
                    ));
                }
                let sph = *env.sph();
                let prim_sph = *env.mesh_primitive_header();
                add_mesh_lines(&sph, &mut program.mesh.vertex_lines);
                add_mesh_lines(&prim_sph, &mut program.mesh.primitive_lines);
            }
        }
        _ => {}
    }

    let launch_shared_memory_size = program.shared_memory_size;
    remove_unreachable_blocks(&mut program);

    if !normalized_host_info.support_float64 {
        ir_opt::lower_fp64_to_fp32(&mut program);
    }
    if !normalized_host_info.support_float16 {
        ir_opt::lower_fp16_to_fp32(&mut program);
    }
    if !normalized_host_info.support_int64 {
        ir_opt::lower_int64_to_int32(&mut program);
    }
    ir_opt::ssa_rewrite_pass(&mut program);

    ir_opt::constant_propagation_pass(env, &mut program);
    if !normalized_host_info.support_conditional_barrier {
        ir_opt::conditional_barrier_pass(
            &mut program,
            normalized_host_info.max_compute_shared_memory_size,
        );
    }

    ir_opt::position_pass(env, &mut program);
    ir_opt::blit_constants_pass(env, &mut program);

    ir_opt::global_memory_to_storage_buffer_pass(env, &mut program, &normalized_host_info);
    ir_opt::geometry_compaction_pass(&mut program, &normalized_host_info);
    ir_opt::texture_pass(env, &mut program, &normalized_host_info);

    if normalized_host_info.resolution_info.active {
        ir_opt::rescaling_pass(&mut program, &normalized_host_info.resolution_info);
    }
    ir_opt::dead_code_elimination_pass(&mut program);
    ir_opt::warp_shared_order_pass(&mut program);
    tighten_output_vertices(&mut program);
    if normalized_host_info.renderer_debug {
        ir_opt::verification_pass(&program);
    }
    ir_opt::collect_shader_info_pass(env, &mut program);

    if host_info.needs_lrz_disable
        && program.stage == Stage::Fragment
        && !program.info.stores_frag_depth
        && !program.blocks.is_empty()
    {
        let entry = program.blocks[0];
        let mut ir = IREmitter::at_begin(&mut program.arena, entry);
        let z = ir.get_attribute(Attribute::PositionZ);
        ir.set_frag_depth(z);
        program.info.stores_frag_depth = true;
        program.info.loads.set(Attribute::PositionZ, true);
    }

    program.info.is_task = program.stage == Stage::Task;
    program.info.is_mesh = program.stage == Stage::Mesh;
    if program.stage == Stage::Mesh {
        for &line in &program.mesh.vertex_lines {
            program.info.stores.set(Attribute::from_u32(line), true);
        }
        for &line in &program.mesh.primitive_lines {
            program.info.stores.set(Attribute::from_u32(line), true);
        }
    }

    ir_opt::layer_pass(&mut program, &normalized_host_info);
    ir_opt::vendor_workaround_pass(&mut program);

    collect_interpolation_info(env, &mut program);
    add_nvn_storage_buffers(&mut program, &normalized_host_info);
    ir_opt::limit_sampled_texture_arrays(&mut program, &normalized_host_info);
    reject_shared_memory_access_without_shared_memory(&program, launch_shared_memory_size);
    program
}

/// Merges a dual-vertex shader pair (`VertexA` + `VertexB`) into a single `VertexB` [`Program`].
pub fn merge_dual_vertex_programs(
    vertex_a: &mut Program,
    vertex_b: &mut Program,
    env_vertex_b: &mut dyn Environment,
    host_info: &HostTranslateInfo,
) -> Program {
    ir_opt::vertex_a_transform_pass(vertex_a);
    ir_opt::vertex_b_transform_pass(vertex_b);

    let mut result = Program::new();
    result.stage = Stage::VertexB;
    result.info = vertex_a.info.clone();
    result.local_memory_size = vertex_a.local_memory_size.max(vertex_b.local_memory_size);
    result.info.loads.bitor_assign(&vertex_b.info.loads);
    result.info.stores.bitor_assign(&vertex_b.info.stores);

    let storage_bindings = ir_opt::join_storage_info(
        &mut result.info,
        &mut vertex_b.info,
        ir_opt::storage_buffer_limit(host_info),
    );
    let descriptors =
        ir_opt::join_texture_info(&mut result.info, &mut vertex_b.info, &storage_bindings);
    ir_opt::remap_texture_descriptors(vertex_b, &descriptors);
    ir_opt::remap_storage_bindings(vertex_b, &storage_bindings);

    // Move vertex_a's arena and append vertex_b's arena with remapped block/inst handles.
    result.arena = std::mem::take(&mut vertex_a.arena);
    let block_offset = result.arena.blocks.len() as u32;
    let inst_offset = result.arena.insts.len() as u32;
    let remap_block = |b: BlockRef| BlockRef(b.0 + block_offset);
    let remap_inst = |i: InstRef| InstRef(i.0 + inst_offset);
    let remap_val = |v: Value| match v {
        Value::Inst(i) => Value::Inst(remap_inst(i)),
        other => other,
    };

    for mut blk in std::mem::take(&mut vertex_b.arena.blocks) {
        blk.head = blk.head.map(remap_inst);
        blk.tail = blk.tail.map(remap_inst);
        for p in &mut blk.imm_predecessors {
            *p = remap_block(*p);
        }
        for s in &mut blk.imm_successors {
            *s = remap_block(*s);
        }
        for v in blk.ssa_reg_values.iter_mut() {
            *v = remap_val(*v);
        }
        for v in &mut blk.ssa_pred_values {
            *v = remap_val(*v);
        }
        for v in &mut blk.ssa_values {
            *v = remap_val(*v);
        }
        result.arena.blocks.push(blk);
    }

    for mut inst in std::mem::take(&mut vertex_b.arena.insts) {
        inst.prev = inst.prev.map(remap_inst);
        inst.next = inst.next.map(remap_inst);
        inst.parent_block = inst.parent_block.map(remap_block);
        for a in &mut inst.args {
            *a = remap_val(*a);
        }
        for (b, v) in &mut inst.phi_args {
            *b = remap_block(*b);
            *v = remap_val(*v);
        }
        if let Some(assoc) = inst.associated_insts.as_mut() {
            **assoc = AssociatedInsts {
                zero_or_sparse_or_in_bounds: assoc.zero_or_sparse_or_in_bounds.map(remap_inst),
                sign_inst: assoc.sign_inst.map(remap_inst),
                carry_inst: assoc.carry_inst.map(remap_inst),
                overflow_inst: assoc.overflow_inst.map(remap_inst),
            };
        }
        result.arena.insts.push(inst);
    }

    result.global_memory_routes = std::mem::take(&mut vertex_a.global_memory_routes);
    result.global_memory_route = std::mem::take(&mut vertex_a.global_memory_route);
    let route_offset = result.global_memory_routes.len() as u32;
    result.global_memory_routes.extend(std::mem::take(&mut vertex_b.global_memory_routes));
    for (inst_ref, route_idx) in std::mem::take(&mut vertex_b.global_memory_route) {
        result.global_memory_route.insert(remap_inst(inst_ref), route_idx + route_offset);
    }

    for &term in &vertex_a.syntax_list {
        if !matches!(term, AbstractSyntaxNode::Return) {
            result.syntax_list.push(term);
        }
    }
    for &term in &vertex_b.syntax_list {
        let remapped = match term {
            AbstractSyntaxNode::Block(b) => AbstractSyntaxNode::Block(remap_block(b)),
            AbstractSyntaxNode::If { cond, body, merge } => AbstractSyntaxNode::If {
                cond: remap_val(cond),
                body: remap_block(body),
                merge: remap_block(merge),
            },
            AbstractSyntaxNode::EndIf { merge } => {
                AbstractSyntaxNode::EndIf { merge: remap_block(merge) }
            }
            AbstractSyntaxNode::Loop { body, continue_block, merge } => AbstractSyntaxNode::Loop {
                body: remap_block(body),
                continue_block: remap_block(continue_block),
                merge: remap_block(merge),
            },
            AbstractSyntaxNode::Repeat { cond, loop_header, merge } => AbstractSyntaxNode::Repeat {
                cond: remap_val(cond),
                loop_header: remap_block(loop_header),
                merge: remap_block(merge),
            },
            AbstractSyntaxNode::Break { cond, merge, skip } => AbstractSyntaxNode::Break {
                cond: remap_val(cond),
                merge: remap_block(merge),
                skip: remap_block(skip),
            },
            AbstractSyntaxNode::Return => AbstractSyntaxNode::Return,
            AbstractSyntaxNode::Unreachable => AbstractSyntaxNode::Unreachable,
        };
        result.syntax_list.push(remapped);
    }

    result.blocks = generate_blocks(&mut result.arena, &result.syntax_list);
    result.post_order_blocks = vertex_b
        .post_order_blocks
        .iter()
        .map(|&b| remap_block(b))
        .chain(vertex_a.post_order_blocks.iter().copied())
        .collect();

    ir_opt::dead_code_elimination_pass(&mut result);
    if host_info.renderer_debug {
        ir_opt::verification_pass(&result);
    }
    ir_opt::collect_shader_info_pass(env_vertex_b, &mut result);
    result
}

/// Rewrites fixed-function legacy attributes (colors, fog, texcoords) into unused generic slots.
pub fn convert_legacy_to_generic(program: &mut Program, runtime_info: &RuntimeInfo) {
    if program.info.stores.legacy() {
        let mut unused_output_generics = VecDeque::new();
        for index in 0..NUM_GENERICS {
            if !program.info.stores.any_generic(index) {
                unused_output_generics.push_back(Attribute::Generic0X.add(index * 4));
            }
        }
        let empty = BTreeMap::new();
        program.info.legacy_stores_mapping = generate_legacy_to_generic_mappings(
            &program.info.stores,
            unused_output_generics,
            &empty,
        );
        let post_order_blocks = program.post_order_blocks.clone();
        for block in post_order_blocks {
            let insts = program.arena.block_insts(block);
            for inst_ref in insts {
                let maybe_mapped = {
                    let inst = program.arena.inst(inst_ref);
                    if inst.opcode() == Opcode::SetAttribute {
                        let attr = inst.arg(0).attribute();
                        if attr.is_legacy() {
                            Some(program.info.legacy_stores_mapping[&attr])
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                };
                if let Some(mapped) = maybe_mapped {
                    program.info.stores.set(mapped, true);
                    program.arena.set_arg(inst_ref, 0, Value::Attribute(mapped));
                }
            }
        }
    }

    if program.info.loads.legacy() {
        let mut unused_input_generics = VecDeque::new();
        for index in 0..NUM_GENERICS {
            let input_type = runtime_info.generic_input_types[index];
            if !runtime_info.previous_stage_stores.any_generic(index)
                || !program.info.loads.any_generic(index)
                || input_type == AttributeType::Disabled
            {
                unused_input_generics.push_back(Attribute::Generic0X.add(index * 4));
            }
        }
        let mappings = generate_legacy_to_generic_mappings(
            &program.info.loads,
            unused_input_generics,
            &runtime_info.previous_stage_legacy_stores_mapping,
        );
        let post_order_blocks = program.post_order_blocks.clone();
        for block in post_order_blocks {
            let insts = program.arena.block_insts(block);
            for inst_ref in insts {
                let maybe_mapped = {
                    let inst = program.arena.inst(inst_ref);
                    if inst.opcode() == Opcode::GetAttribute {
                        let attr = inst.arg(0).attribute();
                        if attr.is_legacy() { Some(mappings[&attr]) } else { None }
                    } else {
                        None
                    }
                };
                if let Some(mapped) = maybe_mapped {
                    program.info.loads.set(mapped, true);
                    program.arena.set_arg(inst_ref, 0, Value::Attribute(mapped));
                }
            }
        }
    }
}

/// Generates a synthetic passthrough geometry shader that forwards `source_program`'s emulated
/// layer attribute to `Attribute::Layer`.
pub fn generate_geometry_passthrough(
    _host_info: &HostTranslateInfo,
    source_program: &Program,
    output_topology: OutputTopology,
) -> Program {
    let mut program = Program::new();
    program.stage = Stage::Geometry;
    program.output_topology = output_topology;
    program.output_vertices = get_output_topology_vertices(output_topology);
    program.is_geometry_passthrough = false;
    program.info.loads.mask = source_program.info.stores.mask;
    program.info.stores.mask = source_program.info.stores.mask;
    program.info.stores.set(Attribute::Layer, true);
    program.info.stores.set(source_program.info.emulated_layer, false);

    let current_block = program.arena.new_block();
    program.syntax_list.push(AbstractSyntaxNode::Block(current_block));

    let stores = program.info.stores;
    let output_vertices = program.output_vertices;
    {
        let mut ir = IREmitter::new(&mut program.arena, current_block);
        emit_geometry_passthrough(
            &mut ir,
            output_vertices,
            &stores,
            true,
            Some(source_program.info.emulated_layer),
            None,
        );
    }

    let return_block = program.arena.new_block();
    IREmitter::new(&mut program.arena, return_block).epilogue();
    program.arena.add_branch(current_block, return_block);

    program.syntax_list.push(AbstractSyntaxNode::Block(return_block));
    program.syntax_list.push(AbstractSyntaxNode::Return);

    program.blocks = generate_blocks(&mut program.arena, &program.syntax_list);
    program.post_order_blocks = post_order(&program.arena, &program.syntax_list[0]);
    ir_opt::ssa_rewrite_pass(&mut program);
    program
}

/// Helper alias matching upstream `InvalidArgument` usage if callers pass invalid stage data.
#[allow(dead_code)]
fn _check_valid_stage(stage: Stage) {
    let _ = stage;
    let _ = throw_invalid_argument as fn(String) -> !;
}
