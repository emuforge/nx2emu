//! Top-level SPIR-V module emission, opcode dispatch, entry points, and capabilities
//! (ported from upstream `emit_spirv.{h,cpp}`).

use std::mem::{offset_of, size_of};

use crate::backend::bindings::Bindings;
use crate::backend::sirit::{Id, spv, valid_id};
use crate::backend::spirv::{
    emit_atomic, emit_barriers, emit_bitwise_conversion, emit_composite, emit_context::EmitContext,
    emit_context_get_set, emit_control_flow, emit_convert, emit_floating_point, emit_image,
    emit_image_atomic, emit_integer, emit_logical, emit_memory, emit_mesh, emit_select,
    emit_shared_memory, emit_special, emit_tensor, emit_undefined, emit_warp,
};
use crate::exception::{throw_logic_error, throw_not_implemented};
use crate::frontend::ir::{
    AbstractSyntaxNode, Attribute, InstRef, IrArena, Opcode, Program, Type, Value,
};
use crate::profile::Profile;
use crate::program_header::OutputTopology;
use crate::runtime_info::{InputTopology, RuntimeInfo, TessPrimitive, TessSpacing};
use crate::shader_info::{Info, MeshInfo};
use crate::stage::Stage;

pub const NUM_TEXTURE_SCALING_WORDS: u32 = 4;
pub const NUM_IMAGE_SCALING_WORDS: u32 = 2;
pub const NUM_TEXTURE_AND_IMAGE_SCALING_WORDS: u32 =
    NUM_TEXTURE_SCALING_WORDS + NUM_IMAGE_SCALING_WORDS;

/// Push-constant / uniform layout for texture/image resolution scaling bitmasks and down-factor.
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RescalingLayout {
    pub rescaling_textures: [u32; NUM_TEXTURE_SCALING_WORDS as usize],
    pub rescaling_images: [u32; NUM_IMAGE_SCALING_WORDS as usize],
    pub down_factor: u32,
}

/// Push-constant layout for the fragment render-area vector.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct RenderAreaLayout {
    pub render_area: [f32; 4],
}

pub const RESCALING_LAYOUT_WORDS_OFFSET: u32 =
    offset_of!(RescalingLayout, rescaling_textures) as u32;
pub const RESCALING_LAYOUT_IMAGES_OFFSET: u32 =
    offset_of!(RescalingLayout, rescaling_images) as u32;
pub const RESCALING_LAYOUT_DOWN_FACTOR_OFFSET: u32 =
    offset_of!(RescalingLayout, down_factor) as u32;
pub const RENDERAREA_LAYOUT_OFFSET: u32 = offset_of!(RenderAreaLayout, render_area) as u32;
pub const MESH_EMULATION_RENDER_AREA_OFFSET: u32 = size_of::<RescalingLayout>() as u32;
pub const MESH_EMULATION_BASE_OFFSET: u32 =
    MESH_EMULATION_RENDER_AREA_OFFSET + size_of::<RenderAreaLayout>() as u32;

const _: () = {
    assert!(RESCALING_LAYOUT_WORDS_OFFSET == 0);
    assert!(RESCALING_LAYOUT_IMAGES_OFFSET == 16);
    assert!(RESCALING_LAYOUT_DOWN_FACTOR_OFFSET == 24);
    assert!(MESH_EMULATION_RENDER_AREA_OFFSET == 32);
    assert!(MESH_EMULATION_BASE_OFFSET == 48);
    assert!(RENDERAREA_LAYOUT_OFFSET == 0);
};

/// Words per lane in the buffer of `emit_cooperative_hmma_test`: guest registers
/// `a0 a1 a2 a3 b0 b1 c0 c1` as input, then `d0 d1` as output.
pub const COOPERATIVE_HMMA_TEST_LANE_WORDS: u32 = 10;

/// Index written for every corner of an unused or invalid primitive in mesh emulation.
pub const MESH_EMULATION_UNUSED_VERTEX: u32 = u32::MAX;

/// Output buffer words per workgroup for compute-emulated mesh shaders.
#[must_use]
pub fn mesh_emulation_block_words(mesh: &MeshInfo) -> u32 {
    mesh.max_vertices * mesh.vertex_lines.len() as u32
        + mesh.max_primitives * (mesh.primitive_vertices() + mesh.primitive_lines.len() as u32)
}

/// Push constants for the mesh-emulation task distribution compute pass.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MeshEmulationDistributionConstants {
    /// Task workgroups of the draw.
    pub tasks: u32,
    /// Words per task in the payload buffer (count at word 1).
    pub payload_words: u32,
    /// Words of the output arena.
    pub capacity_words: u32,
    /// Output words per mesh workgroup.
    pub block_words: u32,
    /// Draw vertices per mesh workgroup.
    pub vertices_per_group: u32,
    /// The device `maxComputeWorkGroupCount[0]`.
    pub max_groups: u32,
    /// This chunk argument offset in words; the first chunk also holds draw args.
    pub args_base_words: u32,
}

pub const MESH_EMULATION_ARGS_REQUESTED: u32 = 3;
pub const MESH_EMULATION_DRAW_ARGS_OFFSET: u32 = 16;
pub const MESH_EMULATION_ARGS_BASE: u32 = 8;
pub const MESH_EMULATION_ARGS_TASKS: u32 = 9;
pub const MESH_EMULATION_ARGS_WORDS: u32 = 10;

#[inline]
fn set_def(arena: &mut IrArena, inst_ref: InstRef, id: Id) {
    arena.inst_mut(inst_ref).set_definition(id.value);
}

fn type_id(ctx: &EmitContext<'_>, ty: Type) -> Id {
    match ty {
        Type::U1 => ctx.u1,
        Type::U8 => ctx.u8_id,
        Type::U16 => ctx.u16_id,
        Type::U32 => ctx.u32[1],
        Type::U64 => ctx.u64_id,
        Type::F16 => ctx.f16[1],
        Type::F32 => ctx.f32[1],
        Type::F64 => ctx.f64[1],
        Type::U32X2 => ctx.u32[2],
        Type::U32X3 => ctx.u32[3],
        Type::U32X4 => ctx.u32[4],
        Type::F16X2 => ctx.f16[2],
        Type::F16X3 => ctx.f16[3],
        Type::F16X4 => ctx.f16[4],
        Type::F32X2 => ctx.f32[2],
        Type::F32X3 => ctx.f32[3],
        Type::F32X4 => ctx.f32[4],
        Type::F64X2 => ctx.f64[2],
        Type::F64X3 => ctx.f64[3],
        Type::F64X4 => ctx.f64[4],
        _ => throw_not_implemented(format!("Phi node type {ty}")),
    }
}

fn emit_phi(ctx: &mut EmitContext<'_>, arena: &IrArena, inst_ref: InstRef) -> Id {
    let inst = arena.inst(inst_ref);
    let num_args = inst.num_args();
    let mut blocks = Vec::with_capacity(num_args);
    for index in 0..num_args {
        let blk = inst.phi_block(index);
        blocks.push(Id::new(arena.block(blk).definition()));
    }
    let result_type = type_id(ctx, Type(inst.flags));
    ctx.deferred_op_phi(result_type, &blocks)
}

fn emit_identity(ctx: &mut EmitContext<'_>, arena: &IrArena, value: Value) -> Id {
    let id = ctx.def(arena, value);
    if !valid_id(id) {
        throw_not_implemented("Forward identity declaration");
    }
    id
}

fn emit_condition_ref(ctx: &mut EmitContext<'_>, arena: &IrArena, value: Value) -> Id {
    let id = ctx.def(arena, value);
    if !valid_id(id) {
        throw_not_implemented("Forward identity declaration");
    }
    id
}

fn check_pseudo_operation(arena: &IrArena, inst_ref: InstRef) {
    let inst = arena.inst(inst_ref);
    if !valid_id(Id::new(inst.definition())) {
        let parent_name =
            inst.arg(0).try_inst_recursive(arena).map_or("(not an instruction)", |p| {
                crate::frontend::ir::opcodes::name_of(arena.inst(p).op)
            });
        throw_logic_error(format!("{} was not defined by its parent {parent_name}", inst.op));
    }
}

fn emit_inst(ctx: &mut EmitContext<'_>, arena: &mut IrArena, inst_ref: InstRef) {
    let op = arena.inst(inst_ref).op;
    match op {
        Opcode::Phi => {
            let id = emit_phi(ctx, arena, inst_ref);
            set_def(arena, inst_ref, id);
        }
        Opcode::Identity => {
            let a0 = arena.inst(inst_ref).arg(0);
            let id = emit_identity(ctx, arena, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::Void | Opcode::Reference => {}
        Opcode::ConditionRef => {
            let a0 = arena.inst(inst_ref).arg(0);
            let id = emit_condition_ref(ctx, arena, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::PhiMove => throw_logic_error("Unreachable instruction"),
        Opcode::GetZeroFromOp
        | Opcode::GetSignFromOp
        | Opcode::GetCarryFromOp
        | Opcode::GetOverflowFromOp
        | Opcode::GetSparseFromOp
        | Opcode::GetInBoundsFromOp => check_pseudo_operation(arena, inst_ref),
        Opcode::Prologue => {
            emit_special::emit_prologue(ctx);
        }
        Opcode::Epilogue => {
            emit_special::emit_epilogue(ctx);
        }
        Opcode::Join => {
            emit_control_flow::emit_join(ctx);
        }
        Opcode::DemoteToHelperInvocation => {
            emit_control_flow::emit_demote_to_helper_invocation(ctx);
        }
        Opcode::EmitVertex => {
            let a0 = arena.inst(inst_ref).arg(0);
            emit_special::emit_emit_vertex(ctx, arena, a0);
        }
        Opcode::EndPrimitive => {
            let a0 = arena.inst(inst_ref).arg(0);
            emit_special::emit_end_primitive(ctx, arena, a0);
        }
        Opcode::Barrier => {
            emit_barriers::emit_barrier(ctx);
        }
        Opcode::WorkgroupMemoryBarrier => {
            emit_barriers::emit_workgroup_memory_barrier(ctx);
        }
        Opcode::DeviceMemoryBarrier => {
            emit_barriers::emit_device_memory_barrier(ctx);
        }
        Opcode::WarpSharedMemoryBarrier => {
            emit_barriers::emit_warp_shared_memory_barrier(ctx);
        }
        Opcode::BarrierVoteInit => {
            let a0 = arena.inst(inst_ref).arg(0).u32(arena);
            emit_barriers::emit_barrier_vote_init(ctx, a0);
        }
        Opcode::BarrierVote => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = arena.inst(inst_ref).arg(1).u32(arena);
            let a2 = arena.inst(inst_ref).arg(2).u32(arena);
            emit_barriers::emit_barrier_vote(ctx, a0, a1, a2);
        }
        Opcode::VotedBarrier => {
            let a0 = arena.inst(inst_ref).arg(0).u32(arena);
            let a1 = arena.inst(inst_ref).arg(1).u32(arena);
            emit_barriers::emit_voted_barrier(ctx, a0, a1);
        }
        Opcode::GetCbufU8 => {
            let a0 = arena.inst(inst_ref).arg(0);
            let a1 = arena.inst(inst_ref).arg(1);
            let id = emit_context_get_set::emit_get_cbuf_u8(ctx, arena, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::GetCbufS8 => {
            let a0 = arena.inst(inst_ref).arg(0);
            let a1 = arena.inst(inst_ref).arg(1);
            let id = emit_context_get_set::emit_get_cbuf_s8(ctx, arena, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::GetCbufU16 => {
            let a0 = arena.inst(inst_ref).arg(0);
            let a1 = arena.inst(inst_ref).arg(1);
            let id = emit_context_get_set::emit_get_cbuf_u16(ctx, arena, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::GetCbufS16 => {
            let a0 = arena.inst(inst_ref).arg(0);
            let a1 = arena.inst(inst_ref).arg(1);
            let id = emit_context_get_set::emit_get_cbuf_s16(ctx, arena, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::GetCbufU32 => {
            let a0 = arena.inst(inst_ref).arg(0);
            let a1 = arena.inst(inst_ref).arg(1);
            let id = emit_context_get_set::emit_get_cbuf_u32(ctx, arena, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::GetCbufF32 => {
            let a0 = arena.inst(inst_ref).arg(0);
            let a1 = arena.inst(inst_ref).arg(1);
            let id = emit_context_get_set::emit_get_cbuf_f32(ctx, arena, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::GetCbufU32x2 => {
            let a0 = arena.inst(inst_ref).arg(0);
            let a1 = arena.inst(inst_ref).arg(1);
            let id = emit_context_get_set::emit_get_cbuf_u32x2(ctx, arena, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::GetAttribute => {
            let a0 = arena.inst(inst_ref).arg(0).attribute();
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_context_get_set::emit_get_attribute(ctx, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::GetAttributeU32 => {
            let a0 = arena.inst(inst_ref).arg(0).attribute();
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_context_get_set::emit_get_attribute_u32(ctx, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::SetAttribute => {
            let a0 = arena.inst(inst_ref).arg(0).attribute();
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let a2 = ctx.def(arena, arena.inst(inst_ref).arg(2));
            emit_context_get_set::emit_set_attribute(ctx, a0, a1, a2);
        }
        Opcode::GetAttributeIndexed => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_context_get_set::emit_get_attribute_indexed(ctx, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::SetAttributeIndexed => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let a2 = ctx.def(arena, arena.inst(inst_ref).arg(2));
            emit_context_get_set::emit_set_attribute_indexed(ctx, a0, a1, a2);
        }
        Opcode::GetPatch => {
            let a0 = arena.inst(inst_ref).arg(0).patch();
            let id = emit_context_get_set::emit_get_patch(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::SetPatch => {
            let a0 = arena.inst(inst_ref).arg(0).patch();
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            emit_context_get_set::emit_set_patch(ctx, a0, a1);
        }
        Opcode::IsbeRead => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_mesh::emit_isbe_read(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::IsbeReadOutput => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_mesh::emit_isbe_read_output(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::IsbeWriteAttribute => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            emit_mesh::emit_isbe_write_attribute(ctx, a0, a1);
        }
        Opcode::IsbeWriteMapU8 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            emit_mesh::emit_isbe_write_map_u8(ctx, a0, a1);
        }
        Opcode::IsbeWriteMapU32 => {
            let a0 = arena.inst(inst_ref).arg(0);
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            emit_mesh::emit_isbe_write_map_u32(ctx, arena, a0, a1);
        }
        Opcode::SetFragColor => {
            let a0 = arena.inst(inst_ref).arg(0).u32(arena);
            let a1 = arena.inst(inst_ref).arg(1).u32(arena);
            let a2 = ctx.def(arena, arena.inst(inst_ref).arg(2));
            emit_context_get_set::emit_set_frag_color(ctx, a0, a1, a2);
        }
        Opcode::SetSampleMask => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            emit_context_get_set::emit_set_sample_mask(ctx, a0);
        }
        Opcode::SetFragDepth => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            emit_context_get_set::emit_set_frag_depth(ctx, a0);
        }
        Opcode::WorkgroupId => {
            let id = emit_context_get_set::emit_workgroup_id(ctx);
            set_def(arena, inst_ref, id);
        }
        Opcode::LocalInvocationId => {
            let id = emit_context_get_set::emit_local_invocation_id(ctx);
            set_def(arena, inst_ref, id);
        }
        Opcode::InvocationId => {
            let id = emit_context_get_set::emit_invocation_id(ctx);
            set_def(arena, inst_ref, id);
        }
        Opcode::InvocationInfo => {
            let id = emit_context_get_set::emit_invocation_info(ctx);
            set_def(arena, inst_ref, id);
        }
        Opcode::SampleId => {
            let id = emit_context_get_set::emit_sample_id(ctx);
            set_def(arena, inst_ref, id);
        }
        Opcode::IsHelperInvocation => {
            let id = emit_context_get_set::emit_is_helper_invocation(ctx);
            set_def(arena, inst_ref, id);
        }
        Opcode::SR_WScaleFactorXY => {
            let id = emit_context_get_set::emit_sr_wscale_factor_xy(ctx);
            set_def(arena, inst_ref, id);
        }
        Opcode::SR_WScaleFactorZ => {
            let id = emit_context_get_set::emit_sr_wscale_factor_z(ctx);
            set_def(arena, inst_ref, id);
        }
        Opcode::YDirection => {
            let id = emit_context_get_set::emit_y_direction(ctx);
            set_def(arena, inst_ref, id);
        }
        Opcode::ResolutionDownFactor => {
            let id = emit_context_get_set::emit_resolution_down_factor(ctx);
            set_def(arena, inst_ref, id);
        }
        Opcode::RenderArea => {
            let id = emit_context_get_set::emit_render_area(ctx);
            set_def(arena, inst_ref, id);
        }
        Opcode::UndefU1 => {
            let id = emit_undefined::emit_undef_u1(ctx);
            set_def(arena, inst_ref, id);
        }
        Opcode::UndefU8 => {
            let id = emit_undefined::emit_undef_u8(ctx);
            set_def(arena, inst_ref, id);
        }
        Opcode::UndefU16 => {
            let id = emit_undefined::emit_undef_u16(ctx);
            set_def(arena, inst_ref, id);
        }
        Opcode::UndefU32 => {
            let id = emit_undefined::emit_undef_u32(ctx);
            set_def(arena, inst_ref, id);
        }
        Opcode::UndefU64 => {
            let id = emit_undefined::emit_undef_u64(ctx);
            set_def(arena, inst_ref, id);
        }
        Opcode::LoadGlobalU8 => {
            emit_memory::emit_load_global_u8(ctx);
        }
        Opcode::LoadGlobalS8 => {
            emit_memory::emit_load_global_s8(ctx);
        }
        Opcode::LoadGlobalU16 => {
            emit_memory::emit_load_global_u16(ctx);
        }
        Opcode::LoadGlobalS16 => {
            emit_memory::emit_load_global_s16(ctx);
        }
        Opcode::LoadGlobal32 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_memory::emit_load_global32(ctx, inst_ref, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::LoadGlobal64 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_memory::emit_load_global64(ctx, inst_ref, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::LoadGlobal128 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_memory::emit_load_global128(ctx, inst_ref, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::WriteGlobalU8 => {
            emit_memory::emit_write_global_u8(ctx);
        }
        Opcode::WriteGlobalS8 => {
            emit_memory::emit_write_global_s8(ctx);
        }
        Opcode::WriteGlobalU16 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            emit_memory::emit_write_global_u16(ctx, inst_ref, a0, a1);
        }
        Opcode::WriteGlobalS16 => {
            emit_memory::emit_write_global_s16(ctx);
        }
        Opcode::WriteGlobal32 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            emit_memory::emit_write_global32(ctx, inst_ref, a0, a1);
        }
        Opcode::WriteGlobal64 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            emit_memory::emit_write_global64(ctx, inst_ref, a0, a1);
        }
        Opcode::WriteGlobal128 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            emit_memory::emit_write_global128(ctx, inst_ref, a0, a1);
        }
        Opcode::LoadStorageU8 => {
            let a0 = arena.inst(inst_ref).arg(0);
            let a1 = arena.inst(inst_ref).arg(1);
            let id = emit_memory::emit_load_storage_u8(ctx, arena, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::LoadStorageS8 => {
            let a0 = arena.inst(inst_ref).arg(0);
            let a1 = arena.inst(inst_ref).arg(1);
            let id = emit_memory::emit_load_storage_s8(ctx, arena, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::LoadStorageU16 => {
            let a0 = arena.inst(inst_ref).arg(0);
            let a1 = arena.inst(inst_ref).arg(1);
            let id = emit_memory::emit_load_storage_u16(ctx, arena, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::LoadStorageS16 => {
            let a0 = arena.inst(inst_ref).arg(0);
            let a1 = arena.inst(inst_ref).arg(1);
            let id = emit_memory::emit_load_storage_s16(ctx, arena, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::LoadStorage32 => {
            let a0 = arena.inst(inst_ref).arg(0);
            let a1 = arena.inst(inst_ref).arg(1);
            let id = emit_memory::emit_load_storage32(ctx, arena, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::LoadStorage64 => {
            let a0 = arena.inst(inst_ref).arg(0);
            let a1 = arena.inst(inst_ref).arg(1);
            let id = emit_memory::emit_load_storage64(ctx, arena, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::LoadStorage128 => {
            let a0 = arena.inst(inst_ref).arg(0);
            let a1 = arena.inst(inst_ref).arg(1);
            let id = emit_memory::emit_load_storage128(ctx, arena, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::WriteStorageU8 => {
            let a0 = arena.inst(inst_ref).arg(0);
            let a1 = arena.inst(inst_ref).arg(1);
            let a2 = ctx.def(arena, arena.inst(inst_ref).arg(2));
            emit_memory::emit_write_storage_u8(ctx, arena, a0, a1, a2);
        }
        Opcode::WriteStorageS8 => {
            let a0 = arena.inst(inst_ref).arg(0);
            let a1 = arena.inst(inst_ref).arg(1);
            let a2 = ctx.def(arena, arena.inst(inst_ref).arg(2));
            emit_memory::emit_write_storage_s8(ctx, arena, a0, a1, a2);
        }
        Opcode::WriteStorageU16 => {
            let a0 = arena.inst(inst_ref).arg(0);
            let a1 = arena.inst(inst_ref).arg(1);
            let a2 = ctx.def(arena, arena.inst(inst_ref).arg(2));
            emit_memory::emit_write_storage_u16(ctx, arena, a0, a1, a2);
        }
        Opcode::WriteStorageS16 => {
            let a0 = arena.inst(inst_ref).arg(0);
            let a1 = arena.inst(inst_ref).arg(1);
            let a2 = ctx.def(arena, arena.inst(inst_ref).arg(2));
            emit_memory::emit_write_storage_s16(ctx, arena, a0, a1, a2);
        }
        Opcode::WriteStorage32 => {
            let a0 = arena.inst(inst_ref).arg(0);
            let a1 = arena.inst(inst_ref).arg(1);
            let a2 = ctx.def(arena, arena.inst(inst_ref).arg(2));
            emit_memory::emit_write_storage32(ctx, arena, a0, a1, a2);
        }
        Opcode::WriteStorage64 => {
            let a0 = arena.inst(inst_ref).arg(0);
            let a1 = arena.inst(inst_ref).arg(1);
            let a2 = ctx.def(arena, arena.inst(inst_ref).arg(2));
            emit_memory::emit_write_storage64(ctx, arena, a0, a1, a2);
        }
        Opcode::WriteStorage128 => {
            let a0 = arena.inst(inst_ref).arg(0);
            let a1 = arena.inst(inst_ref).arg(1);
            let a2 = ctx.def(arena, arena.inst(inst_ref).arg(2));
            emit_memory::emit_write_storage128(ctx, arena, a0, a1, a2);
        }
        Opcode::LoadLocal => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_context_get_set::emit_load_local(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::WriteLocal => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            emit_context_get_set::emit_write_local(ctx, a0, a1);
        }
        Opcode::LoadSharedU8 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_shared_memory::emit_load_shared_u8(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::LoadSharedS8 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_shared_memory::emit_load_shared_s8(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::LoadSharedU16 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_shared_memory::emit_load_shared_u16(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::LoadSharedS16 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_shared_memory::emit_load_shared_s16(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::LoadSharedU32 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_shared_memory::emit_load_shared_u32(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::LoadSharedU64 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_shared_memory::emit_load_shared_u64(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::LoadSharedU128 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_shared_memory::emit_load_shared_u128(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::WriteSharedU8 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            emit_shared_memory::emit_write_shared_u8(ctx, a0, a1);
        }
        Opcode::WriteSharedU16 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            emit_shared_memory::emit_write_shared_u16(ctx, a0, a1);
        }
        Opcode::WriteSharedU32 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            emit_shared_memory::emit_write_shared_u32(ctx, a0, a1);
        }
        Opcode::WriteSharedU64 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            emit_shared_memory::emit_write_shared_u64(ctx, a0, a1);
        }
        Opcode::WriteSharedU128 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            emit_shared_memory::emit_write_shared_u128(ctx, a0, a1);
        }
        Opcode::CompositeConstructU32x2 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_composite::emit_composite_construct_u32x2(ctx, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::CompositeConstructU32x3 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let a2 = ctx.def(arena, arena.inst(inst_ref).arg(2));
            let id = emit_composite::emit_composite_construct_u32x3(ctx, a0, a1, a2);
            set_def(arena, inst_ref, id);
        }
        Opcode::CompositeConstructU32x4 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let a2 = ctx.def(arena, arena.inst(inst_ref).arg(2));
            let a3 = ctx.def(arena, arena.inst(inst_ref).arg(3));
            let id = emit_composite::emit_composite_construct_u32x4(ctx, a0, a1, a2, a3);
            set_def(arena, inst_ref, id);
        }
        Opcode::CompositeExtractU32x2 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = arena.inst(inst_ref).arg(1).u32(arena);
            let id = emit_composite::emit_composite_extract_u32x2(ctx, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::CompositeExtractU32x3 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = arena.inst(inst_ref).arg(1).u32(arena);
            let id = emit_composite::emit_composite_extract_u32x3(ctx, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::CompositeExtractU32x4 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = arena.inst(inst_ref).arg(1).u32(arena);
            let id = emit_composite::emit_composite_extract_u32x4(ctx, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::CompositeInsertU32x2 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let a2 = arena.inst(inst_ref).arg(2).u32(arena);
            let id = emit_composite::emit_composite_insert_u32x2(ctx, a0, a1, a2);
            set_def(arena, inst_ref, id);
        }
        Opcode::CompositeInsertU32x3 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let a2 = arena.inst(inst_ref).arg(2).u32(arena);
            let id = emit_composite::emit_composite_insert_u32x3(ctx, a0, a1, a2);
            set_def(arena, inst_ref, id);
        }
        Opcode::CompositeInsertU32x4 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let a2 = arena.inst(inst_ref).arg(2).u32(arena);
            let id = emit_composite::emit_composite_insert_u32x4(ctx, a0, a1, a2);
            set_def(arena, inst_ref, id);
        }
        Opcode::CompositeConstructF16x2 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_composite::emit_composite_construct_f16x2(ctx, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::CompositeConstructF16x3 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let a2 = ctx.def(arena, arena.inst(inst_ref).arg(2));
            let id = emit_composite::emit_composite_construct_f16x3(ctx, a0, a1, a2);
            set_def(arena, inst_ref, id);
        }
        Opcode::CompositeConstructF16x4 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let a2 = ctx.def(arena, arena.inst(inst_ref).arg(2));
            let a3 = ctx.def(arena, arena.inst(inst_ref).arg(3));
            let id = emit_composite::emit_composite_construct_f16x4(ctx, a0, a1, a2, a3);
            set_def(arena, inst_ref, id);
        }
        Opcode::CompositeExtractF16x2 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = arena.inst(inst_ref).arg(1).u32(arena);
            let id = emit_composite::emit_composite_extract_f16x2(ctx, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::CompositeExtractF16x3 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = arena.inst(inst_ref).arg(1).u32(arena);
            let id = emit_composite::emit_composite_extract_f16x3(ctx, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::CompositeExtractF16x4 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = arena.inst(inst_ref).arg(1).u32(arena);
            let id = emit_composite::emit_composite_extract_f16x4(ctx, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::CompositeInsertF16x2 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let a2 = arena.inst(inst_ref).arg(2).u32(arena);
            let id = emit_composite::emit_composite_insert_f16x2(ctx, a0, a1, a2);
            set_def(arena, inst_ref, id);
        }
        Opcode::CompositeInsertF16x3 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let a2 = arena.inst(inst_ref).arg(2).u32(arena);
            let id = emit_composite::emit_composite_insert_f16x3(ctx, a0, a1, a2);
            set_def(arena, inst_ref, id);
        }
        Opcode::CompositeInsertF16x4 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let a2 = arena.inst(inst_ref).arg(2).u32(arena);
            let id = emit_composite::emit_composite_insert_f16x4(ctx, a0, a1, a2);
            set_def(arena, inst_ref, id);
        }
        Opcode::CompositeConstructF32x2 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_composite::emit_composite_construct_f32x2(ctx, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::CompositeConstructF32x3 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let a2 = ctx.def(arena, arena.inst(inst_ref).arg(2));
            let id = emit_composite::emit_composite_construct_f32x3(ctx, a0, a1, a2);
            set_def(arena, inst_ref, id);
        }
        Opcode::CompositeConstructF32x4 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let a2 = ctx.def(arena, arena.inst(inst_ref).arg(2));
            let a3 = ctx.def(arena, arena.inst(inst_ref).arg(3));
            let id = emit_composite::emit_composite_construct_f32x4(ctx, a0, a1, a2, a3);
            set_def(arena, inst_ref, id);
        }
        Opcode::CompositeExtractF32x2 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = arena.inst(inst_ref).arg(1).u32(arena);
            let id = emit_composite::emit_composite_extract_f32x2(ctx, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::CompositeExtractF32x3 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = arena.inst(inst_ref).arg(1).u32(arena);
            let id = emit_composite::emit_composite_extract_f32x3(ctx, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::CompositeExtractF32x4 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = arena.inst(inst_ref).arg(1).u32(arena);
            let id = emit_composite::emit_composite_extract_f32x4(ctx, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::CompositeInsertF32x2 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let a2 = arena.inst(inst_ref).arg(2).u32(arena);
            let id = emit_composite::emit_composite_insert_f32x2(ctx, a0, a1, a2);
            set_def(arena, inst_ref, id);
        }
        Opcode::CompositeInsertF32x3 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let a2 = arena.inst(inst_ref).arg(2).u32(arena);
            let id = emit_composite::emit_composite_insert_f32x3(ctx, a0, a1, a2);
            set_def(arena, inst_ref, id);
        }
        Opcode::CompositeInsertF32x4 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let a2 = arena.inst(inst_ref).arg(2).u32(arena);
            let id = emit_composite::emit_composite_insert_f32x4(ctx, a0, a1, a2);
            set_def(arena, inst_ref, id);
        }
        Opcode::CompositeConstructF64x2 => {
            emit_composite::emit_composite_construct_f64x2(ctx);
        }
        Opcode::CompositeConstructF64x3 => {
            emit_composite::emit_composite_construct_f64x3(ctx);
        }
        Opcode::CompositeConstructF64x4 => {
            emit_composite::emit_composite_construct_f64x4(ctx);
        }
        Opcode::CompositeExtractF64x2 => {
            emit_composite::emit_composite_extract_f64x2(ctx);
        }
        Opcode::CompositeExtractF64x3 => {
            emit_composite::emit_composite_extract_f64x3(ctx);
        }
        Opcode::CompositeExtractF64x4 => {
            emit_composite::emit_composite_extract_f64x4(ctx);
        }
        Opcode::CompositeInsertF64x2 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let a2 = arena.inst(inst_ref).arg(2).u32(arena);
            let id = emit_composite::emit_composite_insert_f64x2(ctx, a0, a1, a2);
            set_def(arena, inst_ref, id);
        }
        Opcode::CompositeInsertF64x3 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let a2 = arena.inst(inst_ref).arg(2).u32(arena);
            let id = emit_composite::emit_composite_insert_f64x3(ctx, a0, a1, a2);
            set_def(arena, inst_ref, id);
        }
        Opcode::CompositeInsertF64x4 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let a2 = arena.inst(inst_ref).arg(2).u32(arena);
            let id = emit_composite::emit_composite_insert_f64x4(ctx, a0, a1, a2);
            set_def(arena, inst_ref, id);
        }
        Opcode::SelectU1 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let a2 = ctx.def(arena, arena.inst(inst_ref).arg(2));
            let id = emit_select::emit_select_u1(ctx, a0, a1, a2);
            set_def(arena, inst_ref, id);
        }
        Opcode::SelectU8 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let a2 = ctx.def(arena, arena.inst(inst_ref).arg(2));
            let id = emit_select::emit_select_u8(ctx, a0, a1, a2);
            set_def(arena, inst_ref, id);
        }
        Opcode::SelectU16 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let a2 = ctx.def(arena, arena.inst(inst_ref).arg(2));
            let id = emit_select::emit_select_u16(ctx, a0, a1, a2);
            set_def(arena, inst_ref, id);
        }
        Opcode::SelectU32 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let a2 = ctx.def(arena, arena.inst(inst_ref).arg(2));
            let id = emit_select::emit_select_u32(ctx, a0, a1, a2);
            set_def(arena, inst_ref, id);
        }
        Opcode::SelectU64 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let a2 = ctx.def(arena, arena.inst(inst_ref).arg(2));
            let id = emit_select::emit_select_u64(ctx, a0, a1, a2);
            set_def(arena, inst_ref, id);
        }
        Opcode::SelectF16 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let a2 = ctx.def(arena, arena.inst(inst_ref).arg(2));
            let id = emit_select::emit_select_f16(ctx, a0, a1, a2);
            set_def(arena, inst_ref, id);
        }
        Opcode::SelectF32 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let a2 = ctx.def(arena, arena.inst(inst_ref).arg(2));
            let id = emit_select::emit_select_f32(ctx, a0, a1, a2);
            set_def(arena, inst_ref, id);
        }
        Opcode::SelectF64 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let a2 = ctx.def(arena, arena.inst(inst_ref).arg(2));
            let id = emit_select::emit_select_f64(ctx, a0, a1, a2);
            set_def(arena, inst_ref, id);
        }
        Opcode::BitCastU16F16 => {
            emit_bitwise_conversion::emit_bit_cast_u16_f16(ctx);
        }
        Opcode::BitCastU32F32 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_bitwise_conversion::emit_bit_cast_u32_f32(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::BitCastU64F64 => {
            emit_bitwise_conversion::emit_bit_cast_u64_f64(ctx);
        }
        Opcode::BitCastF16U16 => {
            emit_bitwise_conversion::emit_bit_cast_f16_u16(ctx);
        }
        Opcode::BitCastF32U32 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_bitwise_conversion::emit_bit_cast_f32_u32(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::BitCastF64U64 => {
            emit_bitwise_conversion::emit_bit_cast_f64_u64(ctx);
        }
        Opcode::PackUint2x32 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_bitwise_conversion::emit_pack_uint_2x32(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::UnpackUint2x32 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_bitwise_conversion::emit_unpack_uint_2x32(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::PackFloat2x16 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_bitwise_conversion::emit_pack_float_2x16(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::UnpackFloat2x16 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_bitwise_conversion::emit_unpack_float_2x16(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::PackHalf2x16 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_bitwise_conversion::emit_pack_half_2x16(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::UnpackHalf2x16 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_bitwise_conversion::emit_unpack_half_2x16(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::PackDouble2x32 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_bitwise_conversion::emit_pack_double_2x32(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::UnpackDouble2x32 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_bitwise_conversion::emit_unpack_double_2x32(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::FPAbs16 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_floating_point::emit_fp_abs16(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::FPAbs32 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_floating_point::emit_fp_abs32(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::FPAbs64 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_floating_point::emit_fp_abs64(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::FPAdd16 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_floating_point::emit_fp_add16(ctx, arena, inst_ref, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::FPAdd32 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_floating_point::emit_fp_add32(ctx, arena, inst_ref, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::FPAdd64 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_floating_point::emit_fp_add64(ctx, arena, inst_ref, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::FPFma16 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let a2 = ctx.def(arena, arena.inst(inst_ref).arg(2));
            let id = emit_floating_point::emit_fp_fma16(ctx, arena, inst_ref, a0, a1, a2);
            set_def(arena, inst_ref, id);
        }
        Opcode::FPFma32 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let a2 = ctx.def(arena, arena.inst(inst_ref).arg(2));
            let id = emit_floating_point::emit_fp_fma32(ctx, arena, inst_ref, a0, a1, a2);
            set_def(arena, inst_ref, id);
        }
        Opcode::FPFma64 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let a2 = ctx.def(arena, arena.inst(inst_ref).arg(2));
            let id = emit_floating_point::emit_fp_fma64(ctx, arena, inst_ref, a0, a1, a2);
            set_def(arena, inst_ref, id);
        }
        Opcode::FPMax32 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_floating_point::emit_fp_max32(ctx, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::FPMax64 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_floating_point::emit_fp_max64(ctx, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::FPMin32 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_floating_point::emit_fp_min32(ctx, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::FPMin64 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_floating_point::emit_fp_min64(ctx, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::FPMul16 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_floating_point::emit_fp_mul16(ctx, arena, inst_ref, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::FPMul32 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_floating_point::emit_fp_mul32(ctx, arena, inst_ref, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::FPMul64 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_floating_point::emit_fp_mul64(ctx, arena, inst_ref, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::FPNeg16 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_floating_point::emit_fp_neg16(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::FPNeg32 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_floating_point::emit_fp_neg32(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::FPNeg64 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_floating_point::emit_fp_neg64(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::FPRecip32 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_floating_point::emit_fp_recip32(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::FPRecip64 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_floating_point::emit_fp_recip64(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::FPRecipSqrt32 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_floating_point::emit_fp_recip_sqrt32(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::FPRecipSqrt64 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_floating_point::emit_fp_recip_sqrt64(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::FPSqrt => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_floating_point::emit_fp_sqrt(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::FPSin => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_floating_point::emit_fp_sin(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::FPExp2 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_floating_point::emit_fp_exp2(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::FPTanh => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_floating_point::emit_fp_tanh(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::FPCos => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_floating_point::emit_fp_cos(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::FPLog2 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_floating_point::emit_fp_log2(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::FPSaturate16 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_floating_point::emit_fp_saturate16(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::FPSaturate32 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_floating_point::emit_fp_saturate32(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::FPSaturate64 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_floating_point::emit_fp_saturate64(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::FPClamp16 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let a2 = ctx.def(arena, arena.inst(inst_ref).arg(2));
            let id = emit_floating_point::emit_fp_clamp16(ctx, a0, a1, a2);
            set_def(arena, inst_ref, id);
        }
        Opcode::FPClamp32 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let a2 = ctx.def(arena, arena.inst(inst_ref).arg(2));
            let id = emit_floating_point::emit_fp_clamp32(ctx, a0, a1, a2);
            set_def(arena, inst_ref, id);
        }
        Opcode::FPClamp64 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let a2 = ctx.def(arena, arena.inst(inst_ref).arg(2));
            let id = emit_floating_point::emit_fp_clamp64(ctx, a0, a1, a2);
            set_def(arena, inst_ref, id);
        }
        Opcode::FPRoundEven16 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_floating_point::emit_fp_round_even16(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::FPRoundEven32 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_floating_point::emit_fp_round_even32(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::FPRoundEven64 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_floating_point::emit_fp_round_even64(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::FPFloor16 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_floating_point::emit_fp_floor16(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::FPFloor32 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_floating_point::emit_fp_floor32(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::FPFloor64 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_floating_point::emit_fp_floor64(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::FPCeil16 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_floating_point::emit_fp_ceil16(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::FPCeil32 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_floating_point::emit_fp_ceil32(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::FPCeil64 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_floating_point::emit_fp_ceil64(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::FPTrunc16 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_floating_point::emit_fp_trunc16(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::FPTrunc32 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_floating_point::emit_fp_trunc32(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::FPTrunc64 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_floating_point::emit_fp_trunc64(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::FPOrdEqual16 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_floating_point::emit_fp_ord_equal(ctx, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::FPOrdEqual32 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_floating_point::emit_fp_ord_equal(ctx, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::FPOrdEqual64 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_floating_point::emit_fp_ord_equal(ctx, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::FPUnordEqual16 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_floating_point::emit_fp_unord_equal(ctx, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::FPUnordEqual32 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_floating_point::emit_fp_unord_equal(ctx, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::FPUnordEqual64 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_floating_point::emit_fp_unord_equal(ctx, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::FPOrdNotEqual16 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_floating_point::emit_fp_ord_not_equal(ctx, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::FPOrdNotEqual32 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_floating_point::emit_fp_ord_not_equal(ctx, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::FPOrdNotEqual64 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_floating_point::emit_fp_ord_not_equal(ctx, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::FPUnordNotEqual16 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_floating_point::emit_fp_unord_not_equal(ctx, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::FPUnordNotEqual32 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_floating_point::emit_fp_unord_not_equal(ctx, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::FPUnordNotEqual64 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_floating_point::emit_fp_unord_not_equal(ctx, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::FPOrdLessThan16 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_floating_point::emit_fp_ord_less_than(ctx, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::FPOrdLessThan32 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_floating_point::emit_fp_ord_less_than(ctx, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::FPOrdLessThan64 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_floating_point::emit_fp_ord_less_than(ctx, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::FPUnordLessThan16 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_floating_point::emit_fp_unord_less_than(ctx, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::FPUnordLessThan32 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_floating_point::emit_fp_unord_less_than(ctx, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::FPUnordLessThan64 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_floating_point::emit_fp_unord_less_than(ctx, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::FPOrdGreaterThan16 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_floating_point::emit_fp_ord_greater_than(ctx, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::FPOrdGreaterThan32 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_floating_point::emit_fp_ord_greater_than(ctx, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::FPOrdGreaterThan64 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_floating_point::emit_fp_ord_greater_than(ctx, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::FPUnordGreaterThan16 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_floating_point::emit_fp_unord_greater_than(ctx, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::FPUnordGreaterThan32 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_floating_point::emit_fp_unord_greater_than(ctx, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::FPUnordGreaterThan64 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_floating_point::emit_fp_unord_greater_than(ctx, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::FPOrdLessThanEqual16 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_floating_point::emit_fp_ord_less_than_equal(ctx, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::FPOrdLessThanEqual32 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_floating_point::emit_fp_ord_less_than_equal(ctx, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::FPOrdLessThanEqual64 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_floating_point::emit_fp_ord_less_than_equal(ctx, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::FPUnordLessThanEqual16 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_floating_point::emit_fp_unord_less_than_equal(ctx, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::FPUnordLessThanEqual32 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_floating_point::emit_fp_unord_less_than_equal(ctx, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::FPUnordLessThanEqual64 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_floating_point::emit_fp_unord_less_than_equal(ctx, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::FPOrdGreaterThanEqual16 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_floating_point::emit_fp_ord_greater_than_equal(ctx, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::FPOrdGreaterThanEqual32 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_floating_point::emit_fp_ord_greater_than_equal(ctx, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::FPOrdGreaterThanEqual64 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_floating_point::emit_fp_ord_greater_than_equal(ctx, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::FPUnordGreaterThanEqual16 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_floating_point::emit_fp_unord_greater_than_equal(ctx, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::FPUnordGreaterThanEqual32 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_floating_point::emit_fp_unord_greater_than_equal(ctx, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::FPUnordGreaterThanEqual64 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_floating_point::emit_fp_unord_greater_than_equal(ctx, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::FPIsNan16 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_floating_point::emit_fp_is_nan(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::FPIsNan32 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_floating_point::emit_fp_is_nan(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::FPIsNan64 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_floating_point::emit_fp_is_nan(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::IAdd32 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_integer::emit_iadd32(ctx, arena, inst_ref, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::IAdd64 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_integer::emit_iadd64(ctx, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::ISub32 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_integer::emit_isub32(ctx, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::ISub64 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_integer::emit_isub64(ctx, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::IMul32 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_integer::emit_imul32(ctx, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::SDiv32 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_integer::emit_sdiv32(ctx, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::UDiv32 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_integer::emit_udiv32(ctx, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::INeg32 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_integer::emit_ineg32(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::INeg64 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_integer::emit_ineg64(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::IAbs32 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_integer::emit_iabs32(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::IAbs64 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_integer::emit_iabs64(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::ShiftLeftLogical32 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_integer::emit_shift_left_logical32(ctx, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::ShiftLeftLogical64 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_integer::emit_shift_left_logical64(ctx, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::ShiftRightLogical32 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_integer::emit_shift_right_logical32(ctx, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::ShiftRightLogical64 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_integer::emit_shift_right_logical64(ctx, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::ShiftRightArithmetic32 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_integer::emit_shift_right_arithmetic32(ctx, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::ShiftRightArithmetic64 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_integer::emit_shift_right_arithmetic64(ctx, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::BitwiseAnd32 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_integer::emit_bitwise_and32(ctx, arena, inst_ref, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::BitwiseOr32 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_integer::emit_bitwise_or32(ctx, arena, inst_ref, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::BitwiseXor32 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_integer::emit_bitwise_xor32(ctx, arena, inst_ref, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::BitFieldInsert => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let a2 = ctx.def(arena, arena.inst(inst_ref).arg(2));
            let a3 = ctx.def(arena, arena.inst(inst_ref).arg(3));
            let id = emit_integer::emit_bit_field_insert(ctx, a0, a1, a2, a3);
            set_def(arena, inst_ref, id);
        }
        Opcode::BitFieldSExtract => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let a2 = ctx.def(arena, arena.inst(inst_ref).arg(2));
            let id = emit_integer::emit_bit_field_s_extract(ctx, arena, inst_ref, a0, a1, a2);
            set_def(arena, inst_ref, id);
        }
        Opcode::BitFieldUExtract => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let a2 = ctx.def(arena, arena.inst(inst_ref).arg(2));
            let id = emit_integer::emit_bit_field_u_extract(ctx, arena, inst_ref, a0, a1, a2);
            set_def(arena, inst_ref, id);
        }
        Opcode::BitReverse32 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_integer::emit_bit_reverse32(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::BitCount32 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_integer::emit_bit_count32(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::BitwiseNot32 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_integer::emit_bitwise_not32(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::FindSMsb32 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_integer::emit_find_s_msb32(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::FindUMsb32 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_integer::emit_find_u_msb32(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::SMin32 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_integer::emit_smin32(ctx, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::UMin32 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_integer::emit_umin32(ctx, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::SMax32 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_integer::emit_smax32(ctx, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::UMax32 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_integer::emit_umax32(ctx, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::SClamp32 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let a2 = ctx.def(arena, arena.inst(inst_ref).arg(2));
            let id = emit_integer::emit_sclamp32(ctx, arena, inst_ref, a0, a1, a2);
            set_def(arena, inst_ref, id);
        }
        Opcode::UClamp32 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let a2 = ctx.def(arena, arena.inst(inst_ref).arg(2));
            let id = emit_integer::emit_uclamp32(ctx, arena, inst_ref, a0, a1, a2);
            set_def(arena, inst_ref, id);
        }
        Opcode::SLessThan => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_integer::emit_s_less_than(ctx, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::ULessThan => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_integer::emit_u_less_than(ctx, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::IEqual => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_integer::emit_i_equal(ctx, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::SLessThanEqual => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_integer::emit_s_less_than_equal(ctx, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::ULessThanEqual => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_integer::emit_u_less_than_equal(ctx, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::SGreaterThan => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_integer::emit_s_greater_than(ctx, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::UGreaterThan => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_integer::emit_u_greater_than(ctx, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::INotEqual => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_integer::emit_i_not_equal(ctx, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::SGreaterThanEqual => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_integer::emit_s_greater_than_equal(ctx, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::UGreaterThanEqual => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_integer::emit_u_greater_than_equal(ctx, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::SharedAtomicIAdd32 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_atomic::emit_shared_atomic_iadd32(ctx, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::SharedAtomicSMin32 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_atomic::emit_shared_atomic_smin32(ctx, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::SharedAtomicUMin32 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_atomic::emit_shared_atomic_umin32(ctx, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::SharedAtomicSMax32 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_atomic::emit_shared_atomic_smax32(ctx, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::SharedAtomicUMax32 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_atomic::emit_shared_atomic_umax32(ctx, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::SharedAtomicInc32 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_atomic::emit_shared_atomic_inc32(ctx, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::SharedAtomicDec32 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_atomic::emit_shared_atomic_dec32(ctx, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::SharedAtomicAnd32 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_atomic::emit_shared_atomic_and32(ctx, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::SharedAtomicOr32 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_atomic::emit_shared_atomic_or32(ctx, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::SharedAtomicXor32 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_atomic::emit_shared_atomic_xor32(ctx, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::SharedAtomicExchange32 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_atomic::emit_shared_atomic_exchange32(ctx, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::SharedAtomicCompareExchange32 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let a2 = ctx.def(arena, arena.inst(inst_ref).arg(2));
            let id = emit_atomic::emit_shared_atomic_compare_exchange32(ctx, a0, a1, a2);
            set_def(arena, inst_ref, id);
        }
        Opcode::SharedAtomicExchange64 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_atomic::emit_shared_atomic_exchange64(ctx, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::SharedAtomicExchange32x2 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_atomic::emit_shared_atomic_exchange32x2(ctx, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::GlobalAtomicIAdd32 => {
            let a0 = arena.inst(inst_ref).arg(0);
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_atomic::emit_global_atomic_iadd32(ctx, arena, inst_ref, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::GlobalAtomicSMin32 => {
            let a0 = arena.inst(inst_ref).arg(0);
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_atomic::emit_global_atomic_smin32(ctx, arena, inst_ref, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::GlobalAtomicUMin32 => {
            let a0 = arena.inst(inst_ref).arg(0);
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_atomic::emit_global_atomic_umin32(ctx, arena, inst_ref, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::GlobalAtomicSMax32 => {
            let a0 = arena.inst(inst_ref).arg(0);
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_atomic::emit_global_atomic_smax32(ctx, arena, inst_ref, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::GlobalAtomicUMax32 => {
            let a0 = arena.inst(inst_ref).arg(0);
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_atomic::emit_global_atomic_umax32(ctx, arena, inst_ref, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::GlobalAtomicInc32 => {
            let a0 = arena.inst(inst_ref).arg(0);
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_atomic::emit_global_atomic_inc32(ctx, arena, inst_ref, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::GlobalAtomicDec32 => {
            let a0 = arena.inst(inst_ref).arg(0);
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_atomic::emit_global_atomic_dec32(ctx, arena, inst_ref, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::GlobalAtomicAnd32 => {
            let a0 = arena.inst(inst_ref).arg(0);
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_atomic::emit_global_atomic_and32(ctx, arena, inst_ref, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::GlobalAtomicOr32 => {
            let a0 = arena.inst(inst_ref).arg(0);
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_atomic::emit_global_atomic_or32(ctx, arena, inst_ref, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::GlobalAtomicXor32 => {
            let a0 = arena.inst(inst_ref).arg(0);
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_atomic::emit_global_atomic_xor32(ctx, arena, inst_ref, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::GlobalAtomicExchange32 => {
            let a0 = arena.inst(inst_ref).arg(0);
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_atomic::emit_global_atomic_exchange32(ctx, arena, inst_ref, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::GlobalAtomicCompareExchange32 => {
            let a0 = arena.inst(inst_ref).arg(0);
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let a2 = ctx.def(arena, arena.inst(inst_ref).arg(2));
            let id = emit_atomic::emit_global_atomic_compare_exchange32(
                ctx, arena, inst_ref, a0, a1, a2,
            );
            set_def(arena, inst_ref, id);
        }
        Opcode::GlobalAtomicAddF32 => {
            let a0 = arena.inst(inst_ref).arg(0);
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_atomic::emit_global_atomic_add_f32(ctx, arena, inst_ref, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::StorageAtomicIAdd32 => {
            let a0 = arena.inst(inst_ref).arg(0);
            let a1 = arena.inst(inst_ref).arg(1);
            let a2 = ctx.def(arena, arena.inst(inst_ref).arg(2));
            let id = emit_atomic::emit_storage_atomic_iadd32(ctx, arena, a0, a1, a2);
            set_def(arena, inst_ref, id);
        }
        Opcode::StorageAtomicSMin32 => {
            let a0 = arena.inst(inst_ref).arg(0);
            let a1 = arena.inst(inst_ref).arg(1);
            let a2 = ctx.def(arena, arena.inst(inst_ref).arg(2));
            let id = emit_atomic::emit_storage_atomic_smin32(ctx, arena, a0, a1, a2);
            set_def(arena, inst_ref, id);
        }
        Opcode::StorageAtomicUMin32 => {
            let a0 = arena.inst(inst_ref).arg(0);
            let a1 = arena.inst(inst_ref).arg(1);
            let a2 = ctx.def(arena, arena.inst(inst_ref).arg(2));
            let id = emit_atomic::emit_storage_atomic_umin32(ctx, arena, a0, a1, a2);
            set_def(arena, inst_ref, id);
        }
        Opcode::StorageAtomicSMax32 => {
            let a0 = arena.inst(inst_ref).arg(0);
            let a1 = arena.inst(inst_ref).arg(1);
            let a2 = ctx.def(arena, arena.inst(inst_ref).arg(2));
            let id = emit_atomic::emit_storage_atomic_smax32(ctx, arena, a0, a1, a2);
            set_def(arena, inst_ref, id);
        }
        Opcode::StorageAtomicUMax32 => {
            let a0 = arena.inst(inst_ref).arg(0);
            let a1 = arena.inst(inst_ref).arg(1);
            let a2 = ctx.def(arena, arena.inst(inst_ref).arg(2));
            let id = emit_atomic::emit_storage_atomic_umax32(ctx, arena, a0, a1, a2);
            set_def(arena, inst_ref, id);
        }
        Opcode::StorageAtomicInc32 => {
            let a0 = arena.inst(inst_ref).arg(0);
            let a1 = arena.inst(inst_ref).arg(1);
            let a2 = ctx.def(arena, arena.inst(inst_ref).arg(2));
            let id = emit_atomic::emit_storage_atomic_inc32(ctx, arena, a0, a1, a2);
            set_def(arena, inst_ref, id);
        }
        Opcode::StorageAtomicDec32 => {
            let a0 = arena.inst(inst_ref).arg(0);
            let a1 = arena.inst(inst_ref).arg(1);
            let a2 = ctx.def(arena, arena.inst(inst_ref).arg(2));
            let id = emit_atomic::emit_storage_atomic_dec32(ctx, arena, a0, a1, a2);
            set_def(arena, inst_ref, id);
        }
        Opcode::StorageAtomicAnd32 => {
            let a0 = arena.inst(inst_ref).arg(0);
            let a1 = arena.inst(inst_ref).arg(1);
            let a2 = ctx.def(arena, arena.inst(inst_ref).arg(2));
            let id = emit_atomic::emit_storage_atomic_and32(ctx, arena, a0, a1, a2);
            set_def(arena, inst_ref, id);
        }
        Opcode::StorageAtomicOr32 => {
            let a0 = arena.inst(inst_ref).arg(0);
            let a1 = arena.inst(inst_ref).arg(1);
            let a2 = ctx.def(arena, arena.inst(inst_ref).arg(2));
            let id = emit_atomic::emit_storage_atomic_or32(ctx, arena, a0, a1, a2);
            set_def(arena, inst_ref, id);
        }
        Opcode::StorageAtomicXor32 => {
            let a0 = arena.inst(inst_ref).arg(0);
            let a1 = arena.inst(inst_ref).arg(1);
            let a2 = ctx.def(arena, arena.inst(inst_ref).arg(2));
            let id = emit_atomic::emit_storage_atomic_xor32(ctx, arena, a0, a1, a2);
            set_def(arena, inst_ref, id);
        }
        Opcode::StorageAtomicExchange32 => {
            let a0 = arena.inst(inst_ref).arg(0);
            let a1 = arena.inst(inst_ref).arg(1);
            let a2 = ctx.def(arena, arena.inst(inst_ref).arg(2));
            let id = emit_atomic::emit_storage_atomic_exchange32(ctx, arena, a0, a1, a2);
            set_def(arena, inst_ref, id);
        }
        Opcode::StorageAtomicCompareExchange32 => {
            let a0 = arena.inst(inst_ref).arg(0);
            let a1 = arena.inst(inst_ref).arg(1);
            let a2 = ctx.def(arena, arena.inst(inst_ref).arg(2));
            let a3 = ctx.def(arena, arena.inst(inst_ref).arg(3));
            let id =
                emit_atomic::emit_storage_atomic_compare_exchange32(ctx, arena, a0, a1, a2, a3);
            set_def(arena, inst_ref, id);
        }
        Opcode::StorageAtomicIAdd64 => {
            let a0 = arena.inst(inst_ref).arg(0);
            let a1 = arena.inst(inst_ref).arg(1);
            let a2 = ctx.def(arena, arena.inst(inst_ref).arg(2));
            let id = emit_atomic::emit_storage_atomic_iadd64(ctx, arena, a0, a1, a2);
            set_def(arena, inst_ref, id);
        }
        Opcode::StorageAtomicSMin64 => {
            let a0 = arena.inst(inst_ref).arg(0);
            let a1 = arena.inst(inst_ref).arg(1);
            let a2 = ctx.def(arena, arena.inst(inst_ref).arg(2));
            let id = emit_atomic::emit_storage_atomic_smin64(ctx, arena, a0, a1, a2);
            set_def(arena, inst_ref, id);
        }
        Opcode::StorageAtomicUMin64 => {
            let a0 = arena.inst(inst_ref).arg(0);
            let a1 = arena.inst(inst_ref).arg(1);
            let a2 = ctx.def(arena, arena.inst(inst_ref).arg(2));
            let id = emit_atomic::emit_storage_atomic_umin64(ctx, arena, a0, a1, a2);
            set_def(arena, inst_ref, id);
        }
        Opcode::StorageAtomicSMax64 => {
            let a0 = arena.inst(inst_ref).arg(0);
            let a1 = arena.inst(inst_ref).arg(1);
            let a2 = ctx.def(arena, arena.inst(inst_ref).arg(2));
            let id = emit_atomic::emit_storage_atomic_smax64(ctx, arena, a0, a1, a2);
            set_def(arena, inst_ref, id);
        }
        Opcode::StorageAtomicUMax64 => {
            let a0 = arena.inst(inst_ref).arg(0);
            let a1 = arena.inst(inst_ref).arg(1);
            let a2 = ctx.def(arena, arena.inst(inst_ref).arg(2));
            let id = emit_atomic::emit_storage_atomic_umax64(ctx, arena, a0, a1, a2);
            set_def(arena, inst_ref, id);
        }
        Opcode::StorageAtomicAnd64 => {
            let a0 = arena.inst(inst_ref).arg(0);
            let a1 = arena.inst(inst_ref).arg(1);
            let a2 = ctx.def(arena, arena.inst(inst_ref).arg(2));
            let id = emit_atomic::emit_storage_atomic_and64(ctx, arena, a0, a1, a2);
            set_def(arena, inst_ref, id);
        }
        Opcode::StorageAtomicOr64 => {
            let a0 = arena.inst(inst_ref).arg(0);
            let a1 = arena.inst(inst_ref).arg(1);
            let a2 = ctx.def(arena, arena.inst(inst_ref).arg(2));
            let id = emit_atomic::emit_storage_atomic_or64(ctx, arena, a0, a1, a2);
            set_def(arena, inst_ref, id);
        }
        Opcode::StorageAtomicXor64 => {
            let a0 = arena.inst(inst_ref).arg(0);
            let a1 = arena.inst(inst_ref).arg(1);
            let a2 = ctx.def(arena, arena.inst(inst_ref).arg(2));
            let id = emit_atomic::emit_storage_atomic_xor64(ctx, arena, a0, a1, a2);
            set_def(arena, inst_ref, id);
        }
        Opcode::StorageAtomicExchange64 => {
            let a0 = arena.inst(inst_ref).arg(0);
            let a1 = arena.inst(inst_ref).arg(1);
            let a2 = ctx.def(arena, arena.inst(inst_ref).arg(2));
            let id = emit_atomic::emit_storage_atomic_exchange64(ctx, arena, a0, a1, a2);
            set_def(arena, inst_ref, id);
        }
        Opcode::StorageAtomicIAdd32x2 => {
            let a0 = arena.inst(inst_ref).arg(0);
            let a1 = arena.inst(inst_ref).arg(1);
            let a2 = ctx.def(arena, arena.inst(inst_ref).arg(2));
            let id = emit_atomic::emit_storage_atomic_iadd32x2(ctx, arena, a0, a1, a2);
            set_def(arena, inst_ref, id);
        }
        Opcode::StorageAtomicSMin32x2 => {
            let a0 = arena.inst(inst_ref).arg(0);
            let a1 = arena.inst(inst_ref).arg(1);
            let a2 = ctx.def(arena, arena.inst(inst_ref).arg(2));
            let id = emit_atomic::emit_storage_atomic_smin32x2(ctx, arena, a0, a1, a2);
            set_def(arena, inst_ref, id);
        }
        Opcode::StorageAtomicUMin32x2 => {
            let a0 = arena.inst(inst_ref).arg(0);
            let a1 = arena.inst(inst_ref).arg(1);
            let a2 = ctx.def(arena, arena.inst(inst_ref).arg(2));
            let id = emit_atomic::emit_storage_atomic_umin32x2(ctx, arena, a0, a1, a2);
            set_def(arena, inst_ref, id);
        }
        Opcode::StorageAtomicSMax32x2 => {
            let a0 = arena.inst(inst_ref).arg(0);
            let a1 = arena.inst(inst_ref).arg(1);
            let a2 = ctx.def(arena, arena.inst(inst_ref).arg(2));
            let id = emit_atomic::emit_storage_atomic_smax32x2(ctx, arena, a0, a1, a2);
            set_def(arena, inst_ref, id);
        }
        Opcode::StorageAtomicUMax32x2 => {
            let a0 = arena.inst(inst_ref).arg(0);
            let a1 = arena.inst(inst_ref).arg(1);
            let a2 = ctx.def(arena, arena.inst(inst_ref).arg(2));
            let id = emit_atomic::emit_storage_atomic_umax32x2(ctx, arena, a0, a1, a2);
            set_def(arena, inst_ref, id);
        }
        Opcode::StorageAtomicAnd32x2 => {
            let a0 = arena.inst(inst_ref).arg(0);
            let a1 = arena.inst(inst_ref).arg(1);
            let a2 = ctx.def(arena, arena.inst(inst_ref).arg(2));
            let id = emit_atomic::emit_storage_atomic_and32x2(ctx, arena, a0, a1, a2);
            set_def(arena, inst_ref, id);
        }
        Opcode::StorageAtomicOr32x2 => {
            let a0 = arena.inst(inst_ref).arg(0);
            let a1 = arena.inst(inst_ref).arg(1);
            let a2 = ctx.def(arena, arena.inst(inst_ref).arg(2));
            let id = emit_atomic::emit_storage_atomic_or32x2(ctx, arena, a0, a1, a2);
            set_def(arena, inst_ref, id);
        }
        Opcode::StorageAtomicXor32x2 => {
            let a0 = arena.inst(inst_ref).arg(0);
            let a1 = arena.inst(inst_ref).arg(1);
            let a2 = ctx.def(arena, arena.inst(inst_ref).arg(2));
            let id = emit_atomic::emit_storage_atomic_xor32x2(ctx, arena, a0, a1, a2);
            set_def(arena, inst_ref, id);
        }
        Opcode::StorageAtomicExchange32x2 => {
            let a0 = arena.inst(inst_ref).arg(0);
            let a1 = arena.inst(inst_ref).arg(1);
            let a2 = ctx.def(arena, arena.inst(inst_ref).arg(2));
            let id = emit_atomic::emit_storage_atomic_exchange32x2(ctx, arena, a0, a1, a2);
            set_def(arena, inst_ref, id);
        }
        Opcode::StorageAtomicAddF32 => {
            let a0 = arena.inst(inst_ref).arg(0);
            let a1 = arena.inst(inst_ref).arg(1);
            let a2 = ctx.def(arena, arena.inst(inst_ref).arg(2));
            let id = emit_atomic::emit_storage_atomic_add_f32(ctx, arena, a0, a1, a2);
            set_def(arena, inst_ref, id);
        }
        Opcode::StorageAtomicAddF16x2 => {
            let a0 = arena.inst(inst_ref).arg(0);
            let a1 = arena.inst(inst_ref).arg(1);
            let a2 = ctx.def(arena, arena.inst(inst_ref).arg(2));
            let id = emit_atomic::emit_storage_atomic_add_f16x2(ctx, arena, a0, a1, a2);
            set_def(arena, inst_ref, id);
        }
        Opcode::StorageAtomicAddF32x2 => {
            let a0 = arena.inst(inst_ref).arg(0);
            let a1 = arena.inst(inst_ref).arg(1);
            let a2 = ctx.def(arena, arena.inst(inst_ref).arg(2));
            let id = emit_atomic::emit_storage_atomic_add_f32x2(ctx, arena, a0, a1, a2);
            set_def(arena, inst_ref, id);
        }
        Opcode::StorageAtomicMinF16x2 => {
            let a0 = arena.inst(inst_ref).arg(0);
            let a1 = arena.inst(inst_ref).arg(1);
            let a2 = ctx.def(arena, arena.inst(inst_ref).arg(2));
            let id = emit_atomic::emit_storage_atomic_min_f16x2(ctx, arena, a0, a1, a2);
            set_def(arena, inst_ref, id);
        }
        Opcode::StorageAtomicMinF32x2 => {
            let a0 = arena.inst(inst_ref).arg(0);
            let a1 = arena.inst(inst_ref).arg(1);
            let a2 = ctx.def(arena, arena.inst(inst_ref).arg(2));
            let id = emit_atomic::emit_storage_atomic_min_f32x2(ctx, arena, a0, a1, a2);
            set_def(arena, inst_ref, id);
        }
        Opcode::StorageAtomicMaxF16x2 => {
            let a0 = arena.inst(inst_ref).arg(0);
            let a1 = arena.inst(inst_ref).arg(1);
            let a2 = ctx.def(arena, arena.inst(inst_ref).arg(2));
            let id = emit_atomic::emit_storage_atomic_max_f16x2(ctx, arena, a0, a1, a2);
            set_def(arena, inst_ref, id);
        }
        Opcode::StorageAtomicMaxF32x2 => {
            let a0 = arena.inst(inst_ref).arg(0);
            let a1 = arena.inst(inst_ref).arg(1);
            let a2 = ctx.def(arena, arena.inst(inst_ref).arg(2));
            let id = emit_atomic::emit_storage_atomic_max_f32x2(ctx, arena, a0, a1, a2);
            set_def(arena, inst_ref, id);
        }
        Opcode::LogicalOr => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_logical::emit_logical_or(ctx, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::LogicalAnd => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_logical::emit_logical_and(ctx, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::LogicalXor => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_logical::emit_logical_xor(ctx, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::LogicalNot => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_logical::emit_logical_not(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::ConvertS16F16 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_convert::emit_convert_s16_f16(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::ConvertS16F32 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_convert::emit_convert_s16_f32(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::ConvertS16F64 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_convert::emit_convert_s16_f64(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::ConvertS32F16 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_convert::emit_convert_s32_f16(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::ConvertS32F32 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_convert::emit_convert_s32_f32(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::ConvertS32F64 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_convert::emit_convert_s32_f64(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::ConvertS64F16 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_convert::emit_convert_s64_f16(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::ConvertS64F32 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_convert::emit_convert_s64_f32(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::ConvertS64F64 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_convert::emit_convert_s64_f64(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::ConvertU16F16 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_convert::emit_convert_u16_f16(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::ConvertU16F32 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_convert::emit_convert_u16_f32(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::ConvertU16F64 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_convert::emit_convert_u16_f64(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::ConvertU32F16 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_convert::emit_convert_u32_f16(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::ConvertU32F32 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_convert::emit_convert_u32_f32(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::ConvertU32F64 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_convert::emit_convert_u32_f64(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::ConvertU64F16 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_convert::emit_convert_u64_f16(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::ConvertU64F32 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_convert::emit_convert_u64_f32(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::ConvertU64F64 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_convert::emit_convert_u64_f64(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::ConvertU64U32 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_convert::emit_convert_u64_u32(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::ConvertU32U64 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_convert::emit_convert_u32_u64(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::ConvertF16F32 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_convert::emit_convert_f16_f32(ctx, arena, inst_ref, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::ConvertF32F16 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_convert::emit_convert_f32_f16(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::ConvertF32F64 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_convert::emit_convert_f32_f64(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::ConvertF64F32 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_convert::emit_convert_f64_f32(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::ConvertF16S8 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_convert::emit_convert_f16_s8(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::ConvertF16S16 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_convert::emit_convert_f16_s16(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::ConvertF16S32 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_convert::emit_convert_f16_s32(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::ConvertF16S64 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_convert::emit_convert_f16_s64(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::ConvertF16U8 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_convert::emit_convert_f16_u8(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::ConvertF16U16 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_convert::emit_convert_f16_u16(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::ConvertF16U32 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_convert::emit_convert_f16_u32(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::ConvertF16U64 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_convert::emit_convert_f16_u64(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::ConvertF32S8 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_convert::emit_convert_f32_s8(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::ConvertF32S16 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_convert::emit_convert_f32_s16(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::ConvertF32S32 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_convert::emit_convert_f32_s32(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::ConvertF32S64 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_convert::emit_convert_f32_s64(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::ConvertF32U8 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_convert::emit_convert_f32_u8(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::ConvertF32U16 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_convert::emit_convert_f32_u16(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::ConvertF32U32 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_convert::emit_convert_f32_u32(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::ConvertF32U64 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_convert::emit_convert_f32_u64(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::ConvertF64S8 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_convert::emit_convert_f64_s8(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::ConvertF64S16 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_convert::emit_convert_f64_s16(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::ConvertF64S32 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_convert::emit_convert_f64_s32(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::ConvertF64S64 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_convert::emit_convert_f64_s64(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::ConvertF64U8 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_convert::emit_convert_f64_u8(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::ConvertF64U16 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_convert::emit_convert_f64_u16(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::ConvertF64U32 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_convert::emit_convert_f64_u32(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::ConvertF64U64 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_convert::emit_convert_f64_u64(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::ConvertU16U32 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_convert::emit_convert_u16_u32(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::ConvertU32U16 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_convert::emit_convert_u32_u16(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::ConvertU8U32 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_convert::emit_convert_u8_u32(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::ConvertU32U8 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_convert::emit_convert_u32_u8(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::ConvertS32S8 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_convert::emit_convert_s32_s8(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::ConvertS32S16 => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_convert::emit_convert_s32_s16(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::ImageSampleImplicitLod => {
            let a0 = arena.inst(inst_ref).arg(0);
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let a2 = ctx.def(arena, arena.inst(inst_ref).arg(2));
            let a3 = arena.inst(inst_ref).arg(3);
            let id =
                emit_image::emit_image_sample_implicit_lod(ctx, arena, inst_ref, a0, a1, a2, a3);
            set_def(arena, inst_ref, id);
        }
        Opcode::ImageSampleExplicitLod => {
            let a0 = arena.inst(inst_ref).arg(0);
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let a2 = ctx.def(arena, arena.inst(inst_ref).arg(2));
            let a3 = arena.inst(inst_ref).arg(3);
            let id =
                emit_image::emit_image_sample_explicit_lod(ctx, arena, inst_ref, a0, a1, a2, a3);
            set_def(arena, inst_ref, id);
        }
        Opcode::ImageSampleDrefImplicitLod => {
            let a0 = arena.inst(inst_ref).arg(0);
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let a2 = ctx.def(arena, arena.inst(inst_ref).arg(2));
            let a3 = ctx.def(arena, arena.inst(inst_ref).arg(3));
            let a4 = arena.inst(inst_ref).arg(4);
            let id = emit_image::emit_image_sample_dref_implicit_lod(
                ctx, arena, inst_ref, a0, a1, a2, a3, a4,
            );
            set_def(arena, inst_ref, id);
        }
        Opcode::ImageSampleDrefExplicitLod => {
            let a0 = arena.inst(inst_ref).arg(0);
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let a2 = ctx.def(arena, arena.inst(inst_ref).arg(2));
            let a3 = ctx.def(arena, arena.inst(inst_ref).arg(3));
            let a4 = arena.inst(inst_ref).arg(4);
            let id = emit_image::emit_image_sample_dref_explicit_lod(
                ctx, arena, inst_ref, a0, a1, a2, a3, a4,
            );
            set_def(arena, inst_ref, id);
        }
        Opcode::ImageGather => {
            let a0 = arena.inst(inst_ref).arg(0);
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let a2 = arena.inst(inst_ref).arg(2);
            let a3 = arena.inst(inst_ref).arg(3);
            let id = emit_image::emit_image_gather(ctx, arena, inst_ref, a0, a1, a2, a3);
            set_def(arena, inst_ref, id);
        }
        Opcode::ImageGatherDref => {
            let a0 = arena.inst(inst_ref).arg(0);
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let a2 = arena.inst(inst_ref).arg(2);
            let a3 = arena.inst(inst_ref).arg(3);
            let a4 = ctx.def(arena, arena.inst(inst_ref).arg(4));
            let id = emit_image::emit_image_gather_dref(ctx, arena, inst_ref, a0, a1, a2, a3, a4);
            set_def(arena, inst_ref, id);
        }
        Opcode::ImageFetch => {
            let a0 = arena.inst(inst_ref).arg(0);
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let a2 = ctx.def(arena, arena.inst(inst_ref).arg(2));
            let a3 = ctx.def(arena, arena.inst(inst_ref).arg(3));
            let a4 = ctx.def(arena, arena.inst(inst_ref).arg(4));
            let id = emit_image::emit_image_fetch(ctx, arena, inst_ref, a0, a1, a2, a3, a4);
            set_def(arena, inst_ref, id);
        }
        Opcode::ImageQueryDimensions => {
            let a0 = arena.inst(inst_ref).arg(0);
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let a2 = arena.inst(inst_ref).arg(2);
            let id = emit_image::emit_image_query_dimensions(ctx, arena, inst_ref, a0, a1, a2);
            set_def(arena, inst_ref, id);
        }
        Opcode::ImageQueryLod => {
            let a0 = arena.inst(inst_ref).arg(0);
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_image::emit_image_query_lod(ctx, arena, inst_ref, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::ImageGradient => {
            let a0 = arena.inst(inst_ref).arg(0);
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let a2 = ctx.def(arena, arena.inst(inst_ref).arg(2));
            let a3 = arena.inst(inst_ref).arg(3);
            let a4 = ctx.def(arena, arena.inst(inst_ref).arg(4));
            let id = emit_image::emit_image_gradient(ctx, arena, inst_ref, a0, a1, a2, a3, a4);
            set_def(arena, inst_ref, id);
        }
        Opcode::ImageRead => {
            let a0 = arena.inst(inst_ref).arg(0);
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_image::emit_image_read(ctx, arena, inst_ref, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::ImageWrite => {
            let a0 = arena.inst(inst_ref).arg(0);
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let a2 = ctx.def(arena, arena.inst(inst_ref).arg(2));
            emit_image::emit_image_write(ctx, arena, inst_ref, a0, a1, a2);
        }
        Opcode::IsTextureScaled => {
            let a0 = arena.inst(inst_ref).arg(0);
            let id = emit_image::emit_is_texture_scaled(ctx, arena, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::IsImageScaled => {
            let a0 = arena.inst(inst_ref).arg(0);
            let id = emit_image::emit_is_image_scaled(ctx, arena, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::ImageAtomicIAdd32 => {
            let a0 = arena.inst(inst_ref).arg(0);
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let a2 = ctx.def(arena, arena.inst(inst_ref).arg(2));
            let id = emit_image_atomic::emit_image_atomic_iadd32(ctx, arena, inst_ref, a0, a1, a2);
            set_def(arena, inst_ref, id);
        }
        Opcode::ImageAtomicSMin32 => {
            let a0 = arena.inst(inst_ref).arg(0);
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let a2 = ctx.def(arena, arena.inst(inst_ref).arg(2));
            let id = emit_image_atomic::emit_image_atomic_smin32(ctx, arena, inst_ref, a0, a1, a2);
            set_def(arena, inst_ref, id);
        }
        Opcode::ImageAtomicUMin32 => {
            let a0 = arena.inst(inst_ref).arg(0);
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let a2 = ctx.def(arena, arena.inst(inst_ref).arg(2));
            let id = emit_image_atomic::emit_image_atomic_umin32(ctx, arena, inst_ref, a0, a1, a2);
            set_def(arena, inst_ref, id);
        }
        Opcode::ImageAtomicSMax32 => {
            let a0 = arena.inst(inst_ref).arg(0);
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let a2 = ctx.def(arena, arena.inst(inst_ref).arg(2));
            let id = emit_image_atomic::emit_image_atomic_smax32(ctx, arena, inst_ref, a0, a1, a2);
            set_def(arena, inst_ref, id);
        }
        Opcode::ImageAtomicUMax32 => {
            let a0 = arena.inst(inst_ref).arg(0);
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let a2 = ctx.def(arena, arena.inst(inst_ref).arg(2));
            let id = emit_image_atomic::emit_image_atomic_umax32(ctx, arena, inst_ref, a0, a1, a2);
            set_def(arena, inst_ref, id);
        }
        Opcode::ImageAtomicInc32 => {
            let a0 = arena.inst(inst_ref).arg(0);
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let a2 = ctx.def(arena, arena.inst(inst_ref).arg(2));
            let id = emit_image_atomic::emit_image_atomic_inc32(ctx, arena, inst_ref, a0, a1, a2);
            set_def(arena, inst_ref, id);
        }
        Opcode::ImageAtomicDec32 => {
            let a0 = arena.inst(inst_ref).arg(0);
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let a2 = ctx.def(arena, arena.inst(inst_ref).arg(2));
            let id = emit_image_atomic::emit_image_atomic_dec32(ctx, arena, inst_ref, a0, a1, a2);
            set_def(arena, inst_ref, id);
        }
        Opcode::ImageAtomicAnd32 => {
            let a0 = arena.inst(inst_ref).arg(0);
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let a2 = ctx.def(arena, arena.inst(inst_ref).arg(2));
            let id = emit_image_atomic::emit_image_atomic_and32(ctx, arena, inst_ref, a0, a1, a2);
            set_def(arena, inst_ref, id);
        }
        Opcode::ImageAtomicOr32 => {
            let a0 = arena.inst(inst_ref).arg(0);
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let a2 = ctx.def(arena, arena.inst(inst_ref).arg(2));
            let id = emit_image_atomic::emit_image_atomic_or32(ctx, arena, inst_ref, a0, a1, a2);
            set_def(arena, inst_ref, id);
        }
        Opcode::ImageAtomicXor32 => {
            let a0 = arena.inst(inst_ref).arg(0);
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let a2 = ctx.def(arena, arena.inst(inst_ref).arg(2));
            let id = emit_image_atomic::emit_image_atomic_xor32(ctx, arena, inst_ref, a0, a1, a2);
            set_def(arena, inst_ref, id);
        }
        Opcode::ImageAtomicExchange32 => {
            let a0 = arena.inst(inst_ref).arg(0);
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let a2 = ctx.def(arena, arena.inst(inst_ref).arg(2));
            let id =
                emit_image_atomic::emit_image_atomic_exchange32(ctx, arena, inst_ref, a0, a1, a2);
            set_def(arena, inst_ref, id);
        }
        Opcode::TensorMulAdd => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let a2 = ctx.def(arena, arena.inst(inst_ref).arg(2));
            let id = emit_tensor::emit_tensor_mul_add(ctx, arena, inst_ref, a0, a1, a2);
            set_def(arena, inst_ref, id);
        }
        Opcode::LaneId => {
            let id = emit_warp::emit_lane_id(ctx);
            set_def(arena, inst_ref, id);
        }
        Opcode::VoteAll => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_warp::emit_vote_all(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::VoteAny => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_warp::emit_vote_any(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::VoteEqual => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_warp::emit_vote_equal(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::SubgroupBallot => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_warp::emit_subgroup_ballot(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::SubgroupEqMask => {
            let id = emit_warp::emit_subgroup_eq_mask(ctx);
            set_def(arena, inst_ref, id);
        }
        Opcode::SubgroupLtMask => {
            let id = emit_warp::emit_subgroup_lt_mask(ctx);
            set_def(arena, inst_ref, id);
        }
        Opcode::SubgroupLeMask => {
            let id = emit_warp::emit_subgroup_le_mask(ctx);
            set_def(arena, inst_ref, id);
        }
        Opcode::SubgroupGtMask => {
            let id = emit_warp::emit_subgroup_gt_mask(ctx);
            set_def(arena, inst_ref, id);
        }
        Opcode::SubgroupGeMask => {
            let id = emit_warp::emit_subgroup_ge_mask(ctx);
            set_def(arena, inst_ref, id);
        }
        Opcode::ShuffleIndex => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let a2 = ctx.def(arena, arena.inst(inst_ref).arg(2));
            let a3 = ctx.def(arena, arena.inst(inst_ref).arg(3));
            let id = emit_warp::emit_shuffle_index(ctx, arena, inst_ref, a0, a1, a2, a3);
            set_def(arena, inst_ref, id);
        }
        Opcode::ShuffleUp => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let a2 = ctx.def(arena, arena.inst(inst_ref).arg(2));
            let a3 = ctx.def(arena, arena.inst(inst_ref).arg(3));
            let id = emit_warp::emit_shuffle_up(ctx, arena, inst_ref, a0, a1, a2, a3);
            set_def(arena, inst_ref, id);
        }
        Opcode::ShuffleDown => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let a2 = ctx.def(arena, arena.inst(inst_ref).arg(2));
            let a3 = ctx.def(arena, arena.inst(inst_ref).arg(3));
            let id = emit_warp::emit_shuffle_down(ctx, arena, inst_ref, a0, a1, a2, a3);
            set_def(arena, inst_ref, id);
        }
        Opcode::ShuffleButterfly => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let a2 = ctx.def(arena, arena.inst(inst_ref).arg(2));
            let a3 = ctx.def(arena, arena.inst(inst_ref).arg(3));
            let id = emit_warp::emit_shuffle_butterfly(ctx, arena, inst_ref, a0, a1, a2, a3);
            set_def(arena, inst_ref, id);
        }
        Opcode::QuadBroadcast => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_warp::emit_quad_broadcast(ctx, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::QuadSwap => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let id = emit_warp::emit_quad_swap(ctx, a0, a1);
            set_def(arena, inst_ref, id);
        }
        Opcode::FSwizzleAdd => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let a1 = ctx.def(arena, arena.inst(inst_ref).arg(1));
            let a2 = ctx.def(arena, arena.inst(inst_ref).arg(2));
            let id = emit_warp::emit_f_swizzle_add(ctx, a0, a1, a2);
            set_def(arena, inst_ref, id);
        }
        Opcode::DPdxFine => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_warp::emit_dpdx_fine(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::DPdyFine => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_warp::emit_dpdy_fine(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::DPdxCoarse => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_warp::emit_dpdx_coarse(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        Opcode::DPdyCoarse => {
            let a0 = ctx.def(arena, arena.inst(inst_ref).arg(0));
            let id = emit_warp::emit_dpdy_coarse(ctx, a0);
            set_def(arena, inst_ref, id);
        }
        // Opcodes lowered away before SPIR-V emission or intentionally unimplemented in SPIR-V.
        Opcode::GetRegister
        | Opcode::SetRegister
        | Opcode::GetPred
        | Opcode::SetPred
        | Opcode::GetGotoVariable
        | Opcode::SetGotoVariable
        | Opcode::GetIndirectBranchVariable
        | Opcode::SetIndirectBranchVariable
        | Opcode::GetZFlag
        | Opcode::GetSFlag
        | Opcode::GetCFlag
        | Opcode::GetOFlag
        | Opcode::SetZFlag
        | Opcode::SetSFlag
        | Opcode::SetCFlag
        | Opcode::SetOFlag
        | Opcode::GlobalAtomicIAdd64
        | Opcode::GlobalAtomicSMin64
        | Opcode::GlobalAtomicUMin64
        | Opcode::GlobalAtomicSMax64
        | Opcode::GlobalAtomicUMax64
        | Opcode::GlobalAtomicAnd64
        | Opcode::GlobalAtomicOr64
        | Opcode::GlobalAtomicXor64
        | Opcode::GlobalAtomicExchange64
        | Opcode::GlobalAtomicIAdd32x2
        | Opcode::GlobalAtomicSMin32x2
        | Opcode::GlobalAtomicUMin32x2
        | Opcode::GlobalAtomicSMax32x2
        | Opcode::GlobalAtomicUMax32x2
        | Opcode::GlobalAtomicAnd32x2
        | Opcode::GlobalAtomicOr32x2
        | Opcode::GlobalAtomicXor32x2
        | Opcode::GlobalAtomicExchange32x2
        | Opcode::GlobalAtomicAddF16x2
        | Opcode::GlobalAtomicAddF32x2
        | Opcode::GlobalAtomicMinF16x2
        | Opcode::GlobalAtomicMinF32x2
        | Opcode::GlobalAtomicMaxF16x2
        | Opcode::GlobalAtomicMaxF32x2
        | Opcode::BindlessImageSampleImplicitLod
        | Opcode::BindlessImageSampleExplicitLod
        | Opcode::BindlessImageSampleDrefImplicitLod
        | Opcode::BindlessImageSampleDrefExplicitLod
        | Opcode::BindlessImageGather
        | Opcode::BindlessImageGatherDref
        | Opcode::BindlessImageFetch
        | Opcode::BindlessImageQueryDimensions
        | Opcode::BindlessImageQueryLod
        | Opcode::BindlessImageGradient
        | Opcode::BindlessImageRead
        | Opcode::BindlessImageWrite
        | Opcode::BoundImageSampleImplicitLod
        | Opcode::BoundImageSampleExplicitLod
        | Opcode::BoundImageSampleDrefImplicitLod
        | Opcode::BoundImageSampleDrefExplicitLod
        | Opcode::BoundImageGather
        | Opcode::BoundImageGatherDref
        | Opcode::BoundImageFetch
        | Opcode::BoundImageQueryDimensions
        | Opcode::BoundImageQueryLod
        | Opcode::BoundImageGradient
        | Opcode::BoundImageRead
        | Opcode::BoundImageWrite
        | Opcode::BindlessImageAtomicIAdd32
        | Opcode::BindlessImageAtomicSMin32
        | Opcode::BindlessImageAtomicUMin32
        | Opcode::BindlessImageAtomicSMax32
        | Opcode::BindlessImageAtomicUMax32
        | Opcode::BindlessImageAtomicInc32
        | Opcode::BindlessImageAtomicDec32
        | Opcode::BindlessImageAtomicAnd32
        | Opcode::BindlessImageAtomicOr32
        | Opcode::BindlessImageAtomicXor32
        | Opcode::BindlessImageAtomicExchange32
        | Opcode::BoundImageAtomicIAdd32
        | Opcode::BoundImageAtomicSMin32
        | Opcode::BoundImageAtomicUMin32
        | Opcode::BoundImageAtomicSMax32
        | Opcode::BoundImageAtomicUMax32
        | Opcode::BoundImageAtomicInc32
        | Opcode::BoundImageAtomicDec32
        | Opcode::BoundImageAtomicAnd32
        | Opcode::BoundImageAtomicOr32
        | Opcode::BoundImageAtomicXor32
        | Opcode::BoundImageAtomicExchange32 => {
            throw_not_implemented(format!("SPIR-V Instruction {op}"))
        }
    }
}

fn traverse(ctx: &mut EmitContext<'_>, program: &mut Program) {
    let mut current_block = None;
    let syntax_len = program.syntax_list.len();
    for node_idx in 0..syntax_len {
        let node = program.syntax_list[node_idx];
        match node {
            AbstractSyntaxNode::Block(block_ref) => {
                let label = Id::new(program.arena.block(block_ref).definition());
                if !valid_id(label) {
                    throw_not_implemented("Block removed from the program");
                }
                if current_block.is_some() {
                    ctx.op_branch(label);
                }
                current_block = Some(block_ref);
                ctx.add_label(label);
                let mut cur = program.arena.block(block_ref).head;
                while let Some(inst_ref) = cur {
                    let next = program.arena.inst(inst_ref).next;
                    emit_inst(ctx, &mut program.arena, inst_ref);
                    cur = next;
                }
            }
            AbstractSyntaxNode::If { cond, body, merge } => {
                let if_label = Id::new(program.arena.block(body).definition());
                let endif_label = Id::new(program.arena.block(merge).definition());
                let cond_id = ctx.def(&program.arena, cond);
                ctx.op_selection_merge(endif_label, spv::selection_control::MASK_NONE);
                ctx.op_branch_conditional(cond_id, if_label, endif_label);
            }
            AbstractSyntaxNode::Loop { body, continue_block, merge } => {
                let body_label = Id::new(program.arena.block(body).definition());
                let continue_label = Id::new(program.arena.block(continue_block).definition());
                let endloop_label = Id::new(program.arena.block(merge).definition());
                ctx.op_loop_merge(endloop_label, continue_label, spv::loop_control::MASK_NONE, &[]);
                ctx.op_branch(body_label);
            }
            AbstractSyntaxNode::Break { cond, merge, skip } => {
                let break_label = Id::new(program.arena.block(merge).definition());
                let skip_label = Id::new(program.arena.block(skip).definition());
                let cond_id = ctx.def(&program.arena, cond);
                ctx.op_branch_conditional(cond_id, break_label, skip_label);
            }
            AbstractSyntaxNode::EndIf { merge } => {
                if current_block.is_some() {
                    let merge_label = Id::new(program.arena.block(merge).definition());
                    ctx.op_branch(merge_label);
                }
            }
            AbstractSyntaxNode::Repeat { cond, loop_header, merge } => {
                let mut cond_id = ctx.def(&program.arena, cond);
                if !ctx.profile.disable_shader_loop_safety_checks {
                    let u32_1 = ctx.u32[1];
                    let u1 = ctx.u1;
                    let pointer_type = ctx.type_pointer(spv::StorageClass::Private, u32_1);
                    let init_val = ctx.const_u32(0x2000);
                    let safety_counter = ctx.add_global_variable(
                        pointer_type,
                        spv::StorageClass::Private,
                        Some(init_val),
                    );
                    if ctx.profile.supported_spirv >= 0x0001_0400 {
                        ctx.interfaces.push(safety_counter);
                    }
                    let old_counter = ctx.op_load(u32_1, safety_counter, &[]);
                    let one = ctx.const_u32(1);
                    let new_counter = ctx.op_i_sub(u32_1, old_counter, one);
                    ctx.op_store(safety_counter, new_counter, &[]);
                    let zero = ctx.u32_zero_value;
                    let safety_cond = ctx.op_s_greater_than_equal(u1, new_counter, zero);
                    cond_id = ctx.op_logical_and(u1, cond_id, safety_cond);
                }
                let loop_header_label = Id::new(program.arena.block(loop_header).definition());
                let merge_label = Id::new(program.arena.block(merge).definition());
                ctx.op_branch_conditional(cond_id, loop_header_label, merge_label);
            }
            AbstractSyntaxNode::Return => {
                if ctx.emitted_mesh_tasks_terminator {
                    ctx.emitted_mesh_tasks_terminator = false;
                } else {
                    ctx.op_return();
                }
            }
            AbstractSyntaxNode::Unreachable => {
                ctx.op_unreachable();
            }
        }
        if !matches!(node, AbstractSyntaxNode::Block(_)) {
            current_block = None;
        }
    }
}

fn clear_definitions(program: &mut Program) {
    for &block in &program.blocks {
        let mut cur = program.arena.block(block).head;
        while let Some(inst_ref) = cur {
            let next = program.arena.inst(inst_ref).next;
            program.arena.inst_mut(inst_ref).set_definition(0);
            cur = next;
        }
    }
}

fn define_main(ctx: &mut EmitContext<'_>, program: &mut Program) -> Id {
    clear_definitions(program);
    let void_id = ctx.void_id;
    let void_function = ctx.type_function(void_id, &[]);
    let main = ctx.op_function(void_id, spv::function_control::MASK_NONE, void_function);
    for &block in &program.blocks {
        let label = ctx.op_label();
        program.arena.block_mut(block).set_definition(label.value);
    }
    traverse(ctx, program);
    ctx.op_function_end();
    main
}

const fn tess_primitive_mode(primitive: TessPrimitive) -> spv::ExecutionMode {
    match primitive {
        TessPrimitive::Isolines => spv::ExecutionMode::Isolines,
        TessPrimitive::Triangles => spv::ExecutionMode::Triangles,
        TessPrimitive::Quads => spv::ExecutionMode::Quads,
    }
}

const fn tess_spacing_mode(spacing: TessSpacing) -> spv::ExecutionMode {
    match spacing {
        TessSpacing::Equal => spv::ExecutionMode::SpacingEqual,
        TessSpacing::FractionalOdd => spv::ExecutionMode::SpacingFractionalOdd,
        TessSpacing::FractionalEven => spv::ExecutionMode::SpacingFractionalEven,
    }
}

fn define_entry_point(program: &Program, ctx: &mut EmitContext<'_>, main: Id) {
    let execution_model = match program.stage {
        Stage::Compute => {
            let wg = program.workgroup_size;
            ctx.add_execution_mode(main, spv::ExecutionMode::LocalSize, &[wg[0], wg[1], wg[2]]);
            let tile_hmma =
                ctx.tensor_scratch_word.is_some() && ctx.profile.support_cooperative_hmma_8x8x8;
            if (valid_id(ctx.software_hmma_stage) || tile_hmma)
                && ctx.profile.support_maximal_reconvergence
            {
                ctx.add_extension("SPV_KHR_maximal_reconvergence");
                ctx.add_execution_mode(main, spv::ExecutionMode::MaximallyReconvergesKHR, &[]);
            }
            spv::ExecutionModel::GLCompute
        }
        Stage::VertexB => spv::ExecutionModel::Vertex,
        Stage::Task => {
            ctx.add_execution_mode(
                main,
                spv::ExecutionMode::LocalSize,
                &[program.workgroup_size[0], 1, 1],
            );
            if ctx.runtime_info.mesh_as_compute {
                spv::ExecutionModel::GLCompute
            } else {
                spv::ExecutionModel::TaskEXT
            }
        }
        Stage::Mesh => {
            if ctx.runtime_info.mesh_as_compute {
                ctx.add_execution_mode(
                    main,
                    spv::ExecutionMode::LocalSize,
                    &[program.workgroup_size[0], 1, 1],
                );
                spv::ExecutionModel::GLCompute
            } else {
                ctx.add_execution_mode(
                    main,
                    spv::ExecutionMode::LocalSize,
                    &[program.workgroup_size[0], 1, 1],
                );
                ctx.add_execution_mode(
                    main,
                    spv::ExecutionMode::OutputVertices,
                    &[program.mesh.max_vertices],
                );
                ctx.add_execution_mode(
                    main,
                    spv::ExecutionMode::OutputPrimitivesEXT,
                    &[program.mesh.max_primitives],
                );
                let out_mode = match program.mesh.topology {
                    0 => spv::ExecutionMode::OutputPoints,
                    1 => spv::ExecutionMode::OutputLinesEXT,
                    _ => spv::ExecutionMode::OutputTrianglesEXT,
                };
                ctx.add_execution_mode(main, out_mode, &[]);
                spv::ExecutionModel::MeshEXT
            }
        }
        Stage::TessellationControl => {
            ctx.add_capability(spv::Capability::Tessellation);
            ctx.add_execution_mode(
                main,
                spv::ExecutionMode::OutputVertices,
                &[program.invocations],
            );
            spv::ExecutionModel::TessellationControl
        }
        Stage::TessellationEval => {
            ctx.add_capability(spv::Capability::Tessellation);
            let prim_mode = tess_primitive_mode(ctx.runtime_info.tess_primitive);
            let spacing_mode = tess_spacing_mode(ctx.runtime_info.tess_spacing);
            ctx.add_execution_mode(main, prim_mode, &[]);
            ctx.add_execution_mode(main, spacing_mode, &[]);
            let order = if ctx.runtime_info.tess_clockwise {
                spv::ExecutionMode::VertexOrderCw
            } else {
                spv::ExecutionMode::VertexOrderCcw
            };
            ctx.add_execution_mode(main, order, &[]);
            spv::ExecutionModel::TessellationEvaluation
        }
        Stage::Geometry => {
            ctx.add_capability(spv::Capability::Geometry);
            if ctx.profile.support_geometry_streams {
                ctx.add_capability(spv::Capability::GeometryStreams);
            }
            let in_mode = match ctx.runtime_info.input_topology {
                InputTopology::Points => spv::ExecutionMode::InputPoints,
                InputTopology::Lines => spv::ExecutionMode::InputLines,
                InputTopology::LinesAdjacency => spv::ExecutionMode::InputLinesAdjacency,
                InputTopology::Triangles => spv::ExecutionMode::Triangles,
                InputTopology::TrianglesAdjacency => spv::ExecutionMode::InputTrianglesAdjacency,
            };
            ctx.add_execution_mode(main, in_mode, &[]);
            let out_mode = match program.output_topology {
                OutputTopology::PointList => spv::ExecutionMode::OutputPoints,
                OutputTopology::LineStrip => spv::ExecutionMode::OutputLineStrip,
                OutputTopology::TriangleStrip => spv::ExecutionMode::OutputTriangleStrip,
            };
            ctx.add_execution_mode(main, out_mode, &[]);
            if program.info.stores.get(Attribute::PointSize) {
                ctx.add_capability(spv::Capability::GeometryPointSize);
            }
            ctx.add_execution_mode(
                main,
                spv::ExecutionMode::OutputVertices,
                &[program.output_vertices],
            );
            ctx.add_execution_mode(main, spv::ExecutionMode::Invocations, &[program.invocations]);
            if program.is_geometry_passthrough && ctx.profile.support_geometry_shader_passthrough {
                ctx.add_extension("SPV_NV_geometry_shader_passthrough");
                ctx.add_capability(spv::Capability::GeometryShaderPassthroughNV);
            }
            spv::ExecutionModel::Geometry
        }
        Stage::Fragment => {
            let origin = if ctx.profile.lower_left_origin_mode {
                spv::ExecutionMode::OriginLowerLeft
            } else {
                spv::ExecutionMode::OriginUpperLeft
            };
            ctx.add_execution_mode(main, origin, &[]);
            if program.info.stores_frag_depth {
                ctx.add_execution_mode(main, spv::ExecutionMode::DepthReplacing, &[]);
            }
            if ctx.runtime_info.force_early_z {
                ctx.add_execution_mode(main, spv::ExecutionMode::EarlyFragmentTests, &[]);
            }
            if ctx.profile.support_shader_quad_control && program.info.uses_quad_shuffles {
                ctx.add_extension("SPV_KHR_quad_control");
                ctx.add_capability(spv::Capability::QuadControlKHR);
                ctx.add_execution_mode(main, spv::ExecutionMode::RequireFullQuadsKHR, &[]);
            }
            spv::ExecutionModel::Fragment
        }
        Stage::VertexA => throw_not_implemented(format!("Stage {:?}", program.stage)),
    };
    let interfaces = ctx.interfaces.clone();
    ctx.add_entry_point(execution_model, main, "main", &interfaces);
}

fn setup_denorm_control(
    profile: &Profile,
    program: &Program,
    ctx: &mut EmitContext<'_>,
    main_func: Id,
) {
    let info = &program.info;
    if info.uses_fp32_denorms_flush && info.uses_fp32_denorms_preserve {
        // Both requested in the same shader; leave default.
    } else if info.uses_fp32_denorms_flush {
        if profile.support_fp32_denorm_flush && !profile.has_broken_fp32_denorm_flush {
            ctx.add_capability(spv::Capability::DenormFlushToZero);
            ctx.add_execution_mode(main_func, spv::ExecutionMode::DenormFlushToZero, &[32]);
        }
    } else if info.uses_fp32_denorms_preserve && profile.support_fp32_denorm_preserve {
        ctx.add_capability(spv::Capability::DenormPreserve);
        ctx.add_execution_mode(main_func, spv::ExecutionMode::DenormPreserve, &[32]);
    }
    if ctx.native_half_rounding {
        ctx.add_capability(spv::Capability::DenormPreserve);
        ctx.add_capability(spv::Capability::RoundingModeRTE);
        ctx.add_execution_mode(main_func, spv::ExecutionMode::DenormPreserve, &[16]);
        ctx.add_execution_mode(main_func, spv::ExecutionMode::RoundingModeRTE, &[16]);
        if !profile.support_separate_denorm_behavior || !profile.support_separate_rounding_mode {
            ctx.add_execution_mode(main_func, spv::ExecutionMode::DenormPreserve, &[64]);
            ctx.add_execution_mode(main_func, spv::ExecutionMode::RoundingModeRTE, &[64]);
        }
        return;
    }
    if !profile.support_separate_denorm_behavior || profile.has_broken_fp16_float_controls {
        return;
    }
    if info.uses_fp16_denorms_flush && info.uses_fp16_denorms_preserve {
        // Both requested in the same shader; leave default.
    } else if info.uses_fp16_denorms_flush {
        if profile.support_fp16_denorm_flush {
            ctx.add_capability(spv::Capability::DenormFlushToZero);
            ctx.add_execution_mode(main_func, spv::ExecutionMode::DenormFlushToZero, &[16]);
        }
    } else if info.uses_fp16_denorms_preserve && profile.support_fp16_denorm_preserve {
        ctx.add_capability(spv::Capability::DenormPreserve);
        ctx.add_execution_mode(main_func, spv::ExecutionMode::DenormPreserve, &[16]);
    }
}

fn setup_signed_nan_capabilities(
    profile: &Profile,
    program: &Program,
    ctx: &mut EmitContext<'_>,
    main_func: Id,
) {
    if profile.has_broken_fp16_float_controls && program.info.uses_fp16 {
        return;
    }
    if program.info.uses_fp16 && profile.support_fp16_signed_zero_nan_preserve {
        ctx.add_capability(spv::Capability::SignedZeroInfNanPreserve);
        ctx.add_execution_mode(main_func, spv::ExecutionMode::SignedZeroInfNanPreserve, &[16]);
    }
    if profile.support_fp32_signed_zero_nan_preserve {
        ctx.add_capability(spv::Capability::SignedZeroInfNanPreserve);
        ctx.add_execution_mode(main_func, spv::ExecutionMode::SignedZeroInfNanPreserve, &[32]);
    }
    if program.info.uses_fp64 && profile.support_fp64_signed_zero_nan_preserve {
        ctx.add_capability(spv::Capability::SignedZeroInfNanPreserve);
        ctx.add_execution_mode(main_func, spv::ExecutionMode::SignedZeroInfNanPreserve, &[64]);
    }
}

fn setup_transform_feedback_capabilities(ctx: &mut EmitContext<'_>, main_func: Id) {
    if ctx.runtime_info.xfb_count == 0 {
        return;
    }
    ctx.add_capability(spv::Capability::TransformFeedback);
    ctx.add_execution_mode(main_func, spv::ExecutionMode::Xfb, &[]);
}

fn setup_capabilities(profile: &Profile, info: &Info, ctx: &mut EmitContext<'_>) {
    if info.uses_sampled_1d {
        ctx.add_capability(spv::Capability::Sampled1D);
    }
    if info.uses_image_1d {
        ctx.add_capability(spv::Capability::Image1D);
    }
    if info.uses_sparse_residency {
        ctx.add_capability(spv::Capability::SparseResidency);
    }
    if info.uses_demote_to_helper_invocation && profile.support_demote_to_helper_invocation {
        if profile.supported_spirv < 0x0001_0600 {
            ctx.add_extension("SPV_EXT_demote_to_helper_invocation");
        }
        ctx.add_capability(spv::Capability::DemoteToHelperInvocation);
    }
    let stores_viewport_layer = !ctx.runtime_info.mesh_as_compute;
    if info.stores.get(Attribute::ViewportIndex)
        && profile.support_multi_viewport
        && stores_viewport_layer
    {
        ctx.add_capability(spv::Capability::MultiViewport);
    }
    if info.stores.get(Attribute::ViewportMask) && profile.support_viewport_mask {
        ctx.add_extension("SPV_NV_viewport_array2");
        ctx.add_capability(spv::Capability::ShaderViewportMaskNV);
    }
    if (info.stores.get(Attribute::Layer) || info.stores.get(Attribute::ViewportIndex))
        && stores_viewport_layer
        && profile.support_viewport_index_layer_non_geometry
        && ctx.stage != Stage::Geometry
    {
        ctx.add_extension("SPV_EXT_shader_viewport_index_layer");
        ctx.add_capability(spv::Capability::ShaderViewportIndexLayerEXT);
    }
    if (info.uses_subgroup_vote
        || info.uses_subgroup_invocation_id
        || info.uses_subgroup_shuffles
        || info.uses_subgroup_mask)
        && profile.support_vote
        && ctx.supports_subgroups()
    {
        ctx.add_capability(spv::Capability::GroupNonUniformBallot);
        ctx.add_capability(spv::Capability::GroupNonUniformShuffle);
        if info.uses_subgroup_shuffles && profile.support_shuffle_relative {
            ctx.add_capability(spv::Capability::GroupNonUniformShuffleRelative);
        }
        if !profile.warp_size_potentially_larger_than_guest {
            ctx.add_capability(spv::Capability::GroupNonUniformVote);
        }
    }
    if info.uses_quad_shuffles {
        if profile.support_quad_shuffles {
            ctx.add_capability(spv::Capability::GroupNonUniformQuad);
        }
        ctx.add_capability(spv::Capability::GroupNonUniformShuffle);
    }
    if info.uses_int64_bit_atomics && profile.support_int64_atomics {
        ctx.add_capability(spv::Capability::Int64Atomics);
    }
    if info.uses_typeless_image_reads && profile.support_typeless_image_loads {
        ctx.add_capability(spv::Capability::StorageImageReadWithoutFormat);
    }
    if info.uses_typeless_image_writes {
        ctx.add_capability(spv::Capability::StorageImageWriteWithoutFormat);
    }
    if info.uses_image_buffers {
        ctx.add_capability(spv::Capability::ImageBuffer);
    }
    if info.uses_sample_id {
        ctx.add_capability(spv::Capability::SampleRateShading);
    }
    if info.uses_derivatives {
        ctx.add_capability(spv::Capability::DerivativeControl);
    }
    ctx.add_capability(spv::Capability::ImageGatherExtended);
    ctx.add_capability(spv::Capability::ImageQuery);
    ctx.add_capability(spv::Capability::SampledBuffer);
    if !ctx.non_uniform_ids.is_empty() {
        if ctx.profile.supported_spirv < 0x0001_0500 {
            ctx.add_extension("SPV_EXT_descriptor_indexing");
        }
        ctx.add_capability(spv::Capability::ShaderNonUniform);
        if ctx.uses_nonuniform_sampled_image {
            ctx.add_capability(spv::Capability::SampledImageArrayNonUniformIndexing);
        }
        if ctx.uses_nonuniform_storage_image {
            ctx.add_capability(spv::Capability::StorageImageArrayNonUniformIndexing);
        }
        if ctx.uses_nonuniform_uniform_texel_buffer {
            ctx.add_capability(spv::Capability::UniformTexelBufferArrayNonUniformIndexing);
        }
        if ctx.uses_nonuniform_storage_texel_buffer {
            ctx.add_capability(spv::Capability::StorageTexelBufferArrayNonUniformIndexing);
        }
    }
}

fn patch_phi_nodes(program: &Program, ctx: &mut EmitContext<'_>) {
    let mut phi_instructions = Vec::new();
    for &block in &program.blocks {
        for inst_ref in program.arena.block_iter(block) {
            if program.arena.inst(inst_ref).op != Opcode::Phi {
                break;
            }
            phi_instructions.push(inst_ref);
        }
    }
    if phi_instructions.is_empty() {
        return;
    }

    // Resolve all phi operand value IDs before patching the code stream so `ctx.def`
    // (which may add scalar constants to `ctx.module`) never borrows `ctx.module` twice.
    let mut resolved = Vec::new();
    for &phi in &phi_instructions {
        let num_args = program.arena.inst(phi).num_args();
        let mut vals = Vec::with_capacity(num_args);
        for arg_idx in 0..num_args {
            let arg = program.arena.inst(phi).arg(arg_idx);
            let value = ctx.def(&program.arena, arg);
            if !valid_id(value) {
                throw_logic_error(format!("Phi operand {arg_idx} has no definition"));
            }
            vals.push(value);
        }
        resolved.push(vals);
    }

    let mut phi_index: usize = usize::MAX;
    ctx.patch_deferred_phi(|phi_arg, parent| {
        if phi_arg == 0 {
            phi_index = phi_index.wrapping_add(1);
        }
        (resolved[phi_index][phi_arg], parent)
    });
}

/// Emits a complete SPIR-V binary word stream for `program` under `profile` and `runtime_info`,
/// advancing descriptor indices in `bindings`.
#[must_use]
pub fn emit_spirv(
    profile: &Profile,
    runtime_info: &RuntimeInfo,
    program: &mut Program,
    bindings: &mut Bindings,
) -> Vec<u32> {
    let tensor_scratch_word = emit_tensor::reserve_cooperative_hmma_scratch(profile, program);
    let cooperative_hmma =
        tensor_scratch_word.is_some() || emit_tensor::uses_cooperative_hmma(profile, program);
    let mut ctx = EmitContext::new(profile, runtime_info, program, bindings, cooperative_hmma);
    ctx.tensor_scratch_word = tensor_scratch_word;
    if tensor_scratch_word.is_some() && !profile.support_cooperative_hmma_8x8x8 {
        ctx.hmma_chained_results = emit_tensor::find_chained_hmma_results(program);
        if profile.support_cooperative_hmma_16x16x16 {
            ctx.hmma_pairs = emit_tensor::find_hmma_pairs(program, &ctx.hmma_chained_results);
            for &second in ctx.hmma_pairs.values() {
                ctx.hmma_pair_seconds.insert(second);
            }
        }
        ctx.hmma_operand_sources = emit_tensor::find_hmma_operand_sources(program, &ctx.hmma_pairs);
        if !emit_tensor::hmma_emission_order_holds(
            program,
            &ctx.hmma_chained_results,
            &ctx.hmma_pairs,
            &ctx.hmma_operand_sources,
        ) {
            ctx.hmma_chained_results.clear();
            ctx.hmma_pairs.clear();
            ctx.hmma_pair_seconds.clear();
            ctx.hmma_operand_sources.clear();
        }
    }
    emit_tensor::define_software_matrix_functions(&mut ctx, program);
    let main = define_main(&mut ctx, program);
    define_entry_point(program, &mut ctx, main);
    if profile.support_float_controls {
        ctx.add_extension("SPV_KHR_float_controls");
        setup_denorm_control(profile, program, &mut ctx, main);
        setup_signed_nan_capabilities(profile, program, &mut ctx, main);
    }
    setup_capabilities(profile, &program.info, &mut ctx);
    setup_transform_feedback_capabilities(&mut ctx, main);
    patch_phi_nodes(program, &mut ctx);
    let code = ctx.assemble();
    program.info.uses_cooperative_matrix = ctx.cooperative_hmma.is_some();
    code
}

/// Convenience wrapper emitting SPIR-V with default [`RuntimeInfo`] and [`Bindings`].
#[must_use]
pub fn emit_spirv_default(profile: &Profile, program: &mut Program) -> Vec<u32> {
    let runtime_info = RuntimeInfo::default();
    let mut bindings = Bindings::default();
    emit_spirv(profile, &runtime_info, program, &mut bindings)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::spirv::{
        emit_cooperative_hmma_test, emit_cooperative_hmma_tile_test,
        emit_mesh_emulation_distribution, emit_mesh_emulation_vertex,
    };

    fn assert_valid_spirv_stream(words: &[u32], expected_version: u32) {
        assert!(words.len() >= 5, "SPIR-V binary too short");
        assert_eq!(words[0], 0x0723_0203, "Invalid SPIR-V magic");
        assert_eq!(words[1], expected_version, "Unexpected SPIR-V version");
        assert!(words[3] > 1, "SPIR-V ID bound must be > 1");
        assert_eq!(words[4], 0, "SPIR-V schema word must be 0");
        let mut offset = 5usize;
        while offset < words.len() {
            let word_count = (words[offset] >> 16) as usize;
            assert!(
                word_count > 0 && offset + word_count <= words.len(),
                "Malformed SPIR-V instruction at word {offset}: count={word_count}, len={}",
                words.len()
            );
            offset += word_count;
        }
        assert_eq!(offset, words.len());
        if let Ok(mut child) = std::process::Command::new("spirv-val")
            .args(["--target-env", "vulkan1.3", "-"])
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
        {
            use std::io::Write as _;
            let mut bytes = Vec::with_capacity(words.len() * 4);
            for &w in words {
                bytes.extend_from_slice(&w.to_le_bytes());
            }
            if let Some(mut stdin) = child.stdin.take() {
                stdin.write_all(&bytes).expect("write spirv to spirv-val");
            }
            let output = child.wait_with_output().expect("wait spirv-val");
            assert!(
                output.status.success(),
                "spirv-val failed:\nstdout: {}\nstderr: {}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
        }
    }

    #[test]
    fn emits_valid_vertex_shader_spirv() {
        let profile = Profile { supported_spirv: 0x0001_0500, ..Profile::default() };
        let mut program = Program::new();
        program.stage = Stage::VertexB;
        program.info.stores.set(Attribute::PositionX, true);
        program.info.stores.set(Attribute::PositionY, true);
        program.info.stores.set(Attribute::PositionZ, true);
        program.info.stores.set(Attribute::PositionW, true);
        let blk = program.arena.new_block();
        program.arena.append_new_inst(blk, Opcode::Prologue, &[], 0);
        program.arena.append_new_inst(
            blk,
            Opcode::SetAttribute,
            &[Value::Attribute(Attribute::PositionX), Value::F32(1.0), Value::U32(0)],
            0,
        );
        program.arena.append_new_inst(blk, Opcode::Epilogue, &[], 0);
        program.blocks.push(blk);
        program.post_order_blocks.push(blk);
        program.syntax_list.push(AbstractSyntaxNode::Block(blk));
        program.syntax_list.push(AbstractSyntaxNode::Return);

        let spv = emit_spirv_default(&profile, &mut program);
        assert_valid_spirv_stream(&spv, 0x0001_0500);
    }

    #[test]
    fn emits_valid_compute_shader_with_phi_and_shared_memory() {
        let profile = Profile { supported_spirv: 0x0001_0500, ..Profile::default() };
        let mut program = Program::new();
        program.stage = Stage::Compute;
        program.workgroup_size = [32, 1, 1];
        program.shared_memory_size = 256;
        program.info.uses_local_invocation_id = true;

        let entry = program.arena.new_block();
        let then_blk = program.arena.new_block();
        let merge_blk = program.arena.new_block();

        let lid = program.arena.append_new_inst(entry, Opcode::LocalInvocationId, &[], 0);
        let lane = program.arena.append_new_inst(
            entry,
            Opcode::CompositeExtractU32x3,
            &[Value::Inst(lid), Value::U32(0)],
            0,
        );
        let cond = program.arena.append_new_inst(
            entry,
            Opcode::IEqual,
            &[Value::Inst(lane), Value::U32(0)],
            0,
        );
        let val_a = program.arena.append_new_inst(
            then_blk,
            Opcode::IAdd32,
            &[Value::Inst(lane), Value::U32(7)],
            0,
        );
        let phi = program.arena.append_new_inst(merge_blk, Opcode::Phi, &[], Type::U32.bits());
        program.arena.add_phi_operand(phi, entry, Value::U32(1));
        program.arena.add_phi_operand(phi, then_blk, Value::Inst(val_a));
        program.arena.append_new_inst(
            merge_blk,
            Opcode::WriteSharedU32,
            &[Value::U32(0), Value::Inst(phi)],
            0,
        );
        program.arena.append_new_inst(merge_blk, Opcode::Barrier, &[], 0);

        program.blocks = vec![entry, then_blk, merge_blk];
        program.post_order_blocks = vec![merge_blk, then_blk, entry];
        program.syntax_list = vec![
            AbstractSyntaxNode::Block(entry),
            AbstractSyntaxNode::If { cond: Value::Inst(cond), body: then_blk, merge: merge_blk },
            AbstractSyntaxNode::Block(then_blk),
            AbstractSyntaxNode::EndIf { merge: merge_blk },
            AbstractSyntaxNode::Block(merge_blk),
            AbstractSyntaxNode::Return,
        ];

        let spv = emit_spirv_default(&profile, &mut program);
        assert_valid_spirv_stream(&spv, 0x0001_0500);
    }

    #[test]
    fn emits_valid_auxiliary_mesh_and_hmma_shaders() {
        let profile = Profile { supported_spirv: 0x0001_0500, ..Profile::default() };
        let mesh = MeshInfo {
            payload_words: 16,
            max_vertices: 64,
            max_primitives: 32,
            topology: 4,
            vertex_lines: vec![
                Attribute::PositionX.as_u32(),
                Attribute::PositionY.as_u32(),
                Attribute::PositionZ.as_u32(),
                Attribute::PositionW.as_u32(),
                Attribute::Generic0X.as_u32(),
            ],
            primitive_lines: vec![Attribute::Layer.as_u32()],
        };
        assert_valid_spirv_stream(
            &emit_mesh_emulation_vertex(&profile, &mesh, 0, 1, true, 1.0, 15),
            0x0001_0500,
        );
        assert_valid_spirv_stream(&emit_mesh_emulation_distribution(&profile), 0x0001_0500);
        assert_valid_spirv_stream(&emit_cooperative_hmma_test(0x0001_0500), 0x0001_0500);
        assert_valid_spirv_stream(&emit_cooperative_hmma_tile_test(0x0001_0500), 0x0001_0500);
    }

    #[test]
    fn emits_valid_native_task_and_mesh_shaders() {
        let profile = Profile {
            supported_spirv: 0x0001_0500,
            support_multi_viewport: true,
            support_viewport_index_layer_non_geometry: true,
            ..Profile::default()
        };
        let mesh_info = MeshInfo {
            payload_words: 16,
            max_vertices: 64,
            max_primitives: 32,
            topology: 4,
            vertex_lines: vec![
                Attribute::PositionX.as_u32(),
                Attribute::PositionY.as_u32(),
                Attribute::PositionZ.as_u32(),
                Attribute::PositionW.as_u32(),
                Attribute::Generic0X.as_u32(),
            ],
            primitive_lines: vec![
                Attribute::Generic1X.as_u32(),
                Attribute::PrimitiveId.as_u32(),
                Attribute::Layer.as_u32(),
                Attribute::ViewportIndex.as_u32(),
            ],
        };

        // Native TaskEXT shader
        let mut task = Program::new();
        task.stage = Stage::Task;
        task.workgroup_size = [32, 1, 1];
        task.mesh = mesh_info.clone();
        task.info.is_task = true;
        task.info.uses_local_invocation_id = true;
        let tb = task.arena.new_block();
        task.arena.append_new_inst(tb, Opcode::Prologue, &[], 0);
        task.arena.append_new_inst(
            tb,
            Opcode::IsbeWriteAttribute,
            &[Value::U32(4), Value::U32(1)],
            0,
        );
        task.arena.append_new_inst(tb, Opcode::Epilogue, &[], 0);
        task.blocks.push(tb);
        task.post_order_blocks.push(tb);
        task.syntax_list.push(AbstractSyntaxNode::Block(tb));
        task.syntax_list.push(AbstractSyntaxNode::Return);
        assert_valid_spirv_stream(&emit_spirv_default(&profile, &mut task), 0x0001_0500);

        // Native MeshEXT shader (verifies CullPrimitiveEXT Block/PerPrimitiveEXT VUID-07036/07038)
        let mut mesh = Program::new();
        mesh.stage = Stage::Mesh;
        mesh.workgroup_size = [32, 1, 1];
        mesh.mesh = mesh_info;
        mesh.info.is_mesh = true;
        mesh.info.uses_local_invocation_id = true;
        mesh.info.stores.set(Attribute::Layer, true);
        mesh.info.stores.set(Attribute::ViewportIndex, true);
        let mb = mesh.arena.new_block();
        mesh.arena.append_new_inst(mb, Opcode::Prologue, &[], 0);
        mesh.arena.append_new_inst(
            mb,
            Opcode::IsbeWriteAttribute,
            &[Value::U32(0), Value::U32(0x3f80_0000)],
            0,
        );
        mesh.arena.append_new_inst(mb, Opcode::IsbeWriteMapU32, &[Value::U32(3), Value::U32(1)], 0);
        mesh.arena.append_new_inst(mb, Opcode::Epilogue, &[], 0);
        mesh.blocks.push(mb);
        mesh.post_order_blocks.push(mb);
        mesh.syntax_list.push(AbstractSyntaxNode::Block(mb));
        mesh.syntax_list.push(AbstractSyntaxNode::Return);
        assert_valid_spirv_stream(&emit_spirv_default(&profile, &mut mesh), 0x0001_0500);
    }
}
