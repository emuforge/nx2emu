//! Shader metadata and resource collection pass
//! (ported 1:1 from the upstream reference `ir_opt/collect_shader_info_pass.cpp`).

use crate::environment::Environment;
use crate::exception::{throw_invalid_argument, throw_not_implemented};
use crate::frontend::ir::attribute::{Attribute, NUM_GENERICS};
use crate::frontend::ir::basic_block::IrArena;
use crate::frontend::ir::modifiers::FmzMode;
use crate::frontend::ir::opcodes::Opcode;
use crate::frontend::ir::patch::Patch;
use crate::frontend::ir::program::Program;
use crate::frontend::ir::ty::Type;
use crate::frontend::ir::value::{BlockRef, InstRef};
use crate::program_header::PixelImap;
use crate::shader_info::{
    ConstantBufferDescriptor, ImageFormat, Info, StorageBufferDescriptor, TextureType,
};
use crate::stage::Stage;
use crate::storage_write_extent::StorageWriteExtent;
use crate::varying_state::VaryingState;

const fn align_up(value: u32, align: u32) -> u32 {
    (value + (align - 1)) & !(align - 1)
}

fn add_constant_buffer_descriptor(info: &mut Info, index: u32, count: u32) {
    if count != 1 {
        throw_not_implemented("Constant buffer descriptor indexing");
    }
    if (info.constant_buffer_mask & (1u32 << index)) != 0 {
        return;
    }
    info.constant_buffer_mask |= 1u32 << index;

    let pos = info.constant_buffer_descriptors.partition_point(|d| d.index < index);
    info.constant_buffer_descriptors.insert(pos, ConstantBufferDescriptor { index, count: 1 });
}

fn add_register_indexed_ldc(info: &mut Info) {
    info.uses_cbuf_indirect = true;
    for i in 0..Info::MAX_INDIRECT_CBUFS as u32 {
        add_constant_buffer_descriptor(info, i, 1);
        info.constant_buffer_used_sizes[i as usize] = 0x10_000;
    }
}

fn get_element_size(used_type: &mut Type, opcode: Opcode) -> u32 {
    match opcode {
        Opcode::GetCbufU8 | Opcode::GetCbufS8 => {
            *used_type |= Type::U8;
            1
        }
        Opcode::GetCbufU16 | Opcode::GetCbufS16 => {
            *used_type |= Type::U16;
            2
        }
        Opcode::GetCbufU32 => {
            *used_type |= Type::U32;
            4
        }
        Opcode::GetCbufF32 => {
            *used_type |= Type::F32;
            4
        }
        Opcode::GetCbufU32x2 => {
            *used_type |= Type::U32X2;
            8
        }
        _ => throw_invalid_argument(format!("Invalid opcode {opcode}")),
    }
}

fn get_patch(info: &mut Info, patch: Patch) {
    if !patch.is_generic() {
        throw_not_implemented(format!("Reading non-generic patch {patch}"));
    }
    info.uses_patches[patch.generic_patch_index() as usize] = true;
}

fn set_patch(info: &mut Info, patch: Patch) {
    if patch.is_generic() {
        info.uses_patches[patch.generic_patch_index() as usize] = true;
        return;
    }
    match patch {
        Patch::TESSELLATION_LOD_LEFT
        | Patch::TESSELLATION_LOD_TOP
        | Patch::TESSELLATION_LOD_RIGHT
        | Patch::TESSELLATION_LOD_BOTTOM => {
            info.stores_tess_level_outer = true;
        }
        Patch::TESSELLATION_LOD_INTERIOR_U | Patch::TESSELLATION_LOD_INTERIOR_V => {
            info.stores_tess_level_inner = true;
        }
        _ => throw_not_implemented(format!("Set patch {patch}")),
    }
}

fn check_cbuf_nvn(arena: &IrArena, info: &mut Info, inst_ref: InstRef) {
    let inst = arena.inst(inst_ref);
    let cbuf_index = inst.arg(0);
    if !cbuf_index.is_immediate(arena) {
        info.nvn_buffer_used = u16::MAX;
        return;
    }
    let index = cbuf_index.u32(arena);
    if index != 0 {
        return;
    }
    let cbuf_offset = inst.arg(1);
    if !cbuf_offset.is_immediate(arena) {
        info.nvn_buffer_used = u16::MAX;
        return;
    }
    let offset = cbuf_offset.u32(arena);
    const DESCRIPTOR_SIZE: u32 = 0x10;
    let upper_limit = info.nvn_buffer_base + DESCRIPTOR_SIZE * 16;
    if offset >= info.nvn_buffer_base && offset < upper_limit {
        let nvn_index = (offset - info.nvn_buffer_base) / DESCRIPTOR_SIZE;
        info.set_nvn_buffer_used(nvn_index);
    }
}

fn visit_usages(arena: &IrArena, info: &mut Info, inst_ref: InstRef) {
    let inst = arena.inst(inst_ref);
    let op = inst.opcode();

    match op {
        Opcode::ImageRead | Opcode::ImageWrite => {
            info.requires_coherent_image_memory |= inst.texture_inst_info().image_coherent();
        }
        Opcode::LoadGlobalU8
        | Opcode::LoadGlobalS8
        | Opcode::LoadGlobalU16
        | Opcode::LoadGlobalS16
        | Opcode::LoadGlobal32
        | Opcode::LoadGlobal64
        | Opcode::LoadGlobal128
        | Opcode::LoadStorageU8
        | Opcode::LoadStorageS8
        | Opcode::LoadStorageU16
        | Opcode::LoadStorageS16
        | Opcode::LoadStorage32
        | Opcode::LoadStorage64
        | Opcode::LoadStorage128 => {
            info.requires_coherent_global_memory |= inst.coherent();
        }
        _ => {}
    }

    match op {
        Opcode::CompositeConstructF16x2
        | Opcode::CompositeConstructF16x3
        | Opcode::CompositeConstructF16x4
        | Opcode::CompositeExtractF16x2
        | Opcode::CompositeExtractF16x3
        | Opcode::CompositeExtractF16x4
        | Opcode::CompositeInsertF16x2
        | Opcode::CompositeInsertF16x3
        | Opcode::CompositeInsertF16x4
        | Opcode::SelectF16
        | Opcode::BitCastU16F16
        | Opcode::BitCastF16U16
        | Opcode::PackFloat2x16
        | Opcode::UnpackFloat2x16
        | Opcode::ConvertS16F16
        | Opcode::ConvertS32F16
        | Opcode::ConvertS64F16
        | Opcode::ConvertU16F16
        | Opcode::ConvertU32F16
        | Opcode::ConvertU64F16
        | Opcode::ConvertF16S8
        | Opcode::ConvertF16S16
        | Opcode::ConvertF16S32
        | Opcode::ConvertF16S64
        | Opcode::ConvertF16U8
        | Opcode::ConvertF16U16
        | Opcode::ConvertF16U32
        | Opcode::ConvertF16U64
        | Opcode::ConvertF16F32
        | Opcode::ConvertF32F16
        | Opcode::FPAbs16
        | Opcode::FPAdd16
        | Opcode::FPCeil16
        | Opcode::FPFloor16
        | Opcode::FPFma16
        | Opcode::FPMul16
        | Opcode::FPNeg16
        | Opcode::FPRoundEven16
        | Opcode::FPSaturate16
        | Opcode::FPClamp16
        | Opcode::FPTrunc16
        | Opcode::FPOrdEqual16
        | Opcode::FPUnordEqual16
        | Opcode::FPOrdNotEqual16
        | Opcode::FPUnordNotEqual16
        | Opcode::FPOrdLessThan16
        | Opcode::FPUnordLessThan16
        | Opcode::FPOrdGreaterThan16
        | Opcode::FPUnordGreaterThan16
        | Opcode::FPOrdLessThanEqual16
        | Opcode::FPUnordLessThanEqual16
        | Opcode::FPOrdGreaterThanEqual16
        | Opcode::FPUnordGreaterThanEqual16
        | Opcode::FPIsNan16
        | Opcode::GlobalAtomicAddF16x2
        | Opcode::GlobalAtomicMinF16x2
        | Opcode::GlobalAtomicMaxF16x2
        | Opcode::StorageAtomicAddF16x2
        | Opcode::StorageAtomicMinF16x2
        | Opcode::StorageAtomicMaxF16x2 => {
            info.uses_fp16 = true;
        }
        Opcode::CompositeConstructF64x2
        | Opcode::CompositeConstructF64x3
        | Opcode::CompositeConstructF64x4
        | Opcode::CompositeExtractF64x2
        | Opcode::CompositeExtractF64x3
        | Opcode::CompositeExtractF64x4
        | Opcode::CompositeInsertF64x2
        | Opcode::CompositeInsertF64x3
        | Opcode::CompositeInsertF64x4
        | Opcode::SelectF64
        | Opcode::BitCastU64F64
        | Opcode::BitCastF64U64
        | Opcode::PackDouble2x32
        | Opcode::UnpackDouble2x32
        | Opcode::FPAbs64
        | Opcode::FPAdd64
        | Opcode::FPCeil64
        | Opcode::FPFloor64
        | Opcode::FPFma64
        | Opcode::FPMax64
        | Opcode::FPMin64
        | Opcode::FPMul64
        | Opcode::FPNeg64
        | Opcode::FPRecip64
        | Opcode::FPRecipSqrt64
        | Opcode::FPRoundEven64
        | Opcode::FPSaturate64
        | Opcode::FPClamp64
        | Opcode::FPTrunc64
        | Opcode::FPOrdEqual64
        | Opcode::FPUnordEqual64
        | Opcode::FPOrdNotEqual64
        | Opcode::FPUnordNotEqual64
        | Opcode::FPOrdLessThan64
        | Opcode::FPUnordLessThan64
        | Opcode::FPOrdGreaterThan64
        | Opcode::FPUnordGreaterThan64
        | Opcode::FPOrdLessThanEqual64
        | Opcode::FPUnordLessThanEqual64
        | Opcode::FPOrdGreaterThanEqual64
        | Opcode::FPUnordGreaterThanEqual64
        | Opcode::FPIsNan64
        | Opcode::ConvertS16F64
        | Opcode::ConvertS32F64
        | Opcode::ConvertS64F64
        | Opcode::ConvertU16F64
        | Opcode::ConvertU32F64
        | Opcode::ConvertU64F64
        | Opcode::ConvertF32F64
        | Opcode::ConvertF64F32
        | Opcode::ConvertF64S8
        | Opcode::ConvertF64S16
        | Opcode::ConvertF64S32
        | Opcode::ConvertF64S64
        | Opcode::ConvertF64U8
        | Opcode::ConvertF64U16
        | Opcode::ConvertF64U32
        | Opcode::ConvertF64U64 => {
            info.uses_fp64 = true;
        }
        _ => {}
    }

    match op {
        Opcode::GetCbufU8
        | Opcode::GetCbufS8
        | Opcode::UndefU8
        | Opcode::LoadGlobalU8
        | Opcode::LoadGlobalS8
        | Opcode::WriteGlobalU8
        | Opcode::WriteGlobalS8
        | Opcode::LoadStorageU8
        | Opcode::LoadStorageS8
        | Opcode::WriteStorageU8
        | Opcode::WriteStorageS8
        | Opcode::LoadSharedU8
        | Opcode::LoadSharedS8
        | Opcode::WriteSharedU8
        | Opcode::SelectU8
        | Opcode::ConvertF16S8
        | Opcode::ConvertF16U8
        | Opcode::ConvertF32S8
        | Opcode::ConvertF32U8
        | Opcode::ConvertF64S8
        | Opcode::ConvertF64U8 => {
            info.uses_int8 = true;
        }
        _ => {}
    }

    match op {
        Opcode::GetCbufU16
        | Opcode::GetCbufS16
        | Opcode::UndefU16
        | Opcode::LoadGlobalU16
        | Opcode::LoadGlobalS16
        | Opcode::WriteGlobalU16
        | Opcode::WriteGlobalS16
        | Opcode::LoadStorageU16
        | Opcode::LoadStorageS16
        | Opcode::WriteStorageU16
        | Opcode::WriteStorageS16
        | Opcode::LoadSharedU16
        | Opcode::LoadSharedS16
        | Opcode::WriteSharedU16
        | Opcode::SelectU16
        | Opcode::BitCastU16F16
        | Opcode::BitCastF16U16
        | Opcode::ConvertS16F16
        | Opcode::ConvertS16F32
        | Opcode::ConvertS16F64
        | Opcode::ConvertU16F16
        | Opcode::ConvertU16F32
        | Opcode::ConvertU16F64
        | Opcode::ConvertF16S16
        | Opcode::ConvertF16U16
        | Opcode::ConvertF32S16
        | Opcode::ConvertF32U16
        | Opcode::ConvertF64S16
        | Opcode::ConvertF64U16 => {
            info.uses_int16 = true;
        }
        _ => {}
    }

    match op {
        Opcode::UndefU64
        | Opcode::LoadGlobalU8
        | Opcode::LoadGlobalS8
        | Opcode::LoadGlobalU16
        | Opcode::LoadGlobalS16
        | Opcode::LoadGlobal32
        | Opcode::LoadGlobal64
        | Opcode::LoadGlobal128
        | Opcode::WriteGlobalU8
        | Opcode::WriteGlobalS8
        | Opcode::WriteGlobalU16
        | Opcode::WriteGlobalS16
        | Opcode::WriteGlobal32
        | Opcode::WriteGlobal64
        | Opcode::WriteGlobal128
        | Opcode::SelectU64
        | Opcode::BitCastU64F64
        | Opcode::BitCastF64U64
        | Opcode::PackUint2x32
        | Opcode::UnpackUint2x32
        | Opcode::IAdd64
        | Opcode::ISub64
        | Opcode::INeg64
        | Opcode::ShiftLeftLogical64
        | Opcode::ShiftRightLogical64
        | Opcode::ShiftRightArithmetic64
        | Opcode::ConvertS64F16
        | Opcode::ConvertS64F32
        | Opcode::ConvertS64F64
        | Opcode::ConvertU64F16
        | Opcode::ConvertU64F32
        | Opcode::ConvertU64F64
        | Opcode::ConvertU64U32
        | Opcode::ConvertU32U64
        | Opcode::ConvertF16U64
        | Opcode::ConvertF32U64
        | Opcode::ConvertF64U64
        | Opcode::SharedAtomicExchange64
        | Opcode::GlobalAtomicIAdd64
        | Opcode::GlobalAtomicSMin64
        | Opcode::GlobalAtomicUMin64
        | Opcode::GlobalAtomicSMax64
        | Opcode::GlobalAtomicUMax64
        | Opcode::GlobalAtomicAnd64
        | Opcode::GlobalAtomicOr64
        | Opcode::GlobalAtomicXor64
        | Opcode::GlobalAtomicExchange64
        | Opcode::StorageAtomicIAdd64
        | Opcode::StorageAtomicSMin64
        | Opcode::StorageAtomicUMin64
        | Opcode::StorageAtomicSMax64
        | Opcode::StorageAtomicUMax64
        | Opcode::StorageAtomicAnd64
        | Opcode::StorageAtomicOr64
        | Opcode::StorageAtomicXor64
        | Opcode::StorageAtomicExchange64 => {
            info.uses_int64 = true;
        }
        _ => {}
    }

    match op {
        Opcode::WriteGlobalU8
        | Opcode::WriteGlobalS8
        | Opcode::WriteGlobalU16
        | Opcode::WriteGlobalS16
        | Opcode::WriteGlobal32
        | Opcode::WriteGlobal64
        | Opcode::WriteGlobal128
        | Opcode::GlobalAtomicIAdd32
        | Opcode::GlobalAtomicSMin32
        | Opcode::GlobalAtomicUMin32
        | Opcode::GlobalAtomicSMax32
        | Opcode::GlobalAtomicUMax32
        | Opcode::GlobalAtomicInc32
        | Opcode::GlobalAtomicDec32
        | Opcode::GlobalAtomicAnd32
        | Opcode::GlobalAtomicOr32
        | Opcode::GlobalAtomicXor32
        | Opcode::GlobalAtomicExchange32
        | Opcode::GlobalAtomicCompareExchange32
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
        | Opcode::GlobalAtomicAddF32
        | Opcode::GlobalAtomicAddF16x2
        | Opcode::GlobalAtomicAddF32x2
        | Opcode::GlobalAtomicMinF16x2
        | Opcode::GlobalAtomicMinF32x2
        | Opcode::GlobalAtomicMaxF16x2
        | Opcode::GlobalAtomicMaxF32x2 => {
            info.stores_global_memory = true;
            info.uses_int64 = true;
            info.uses_global_memory = true;
            info.used_constant_buffer_types |= Type::U32 | Type::U32X2;
            info.used_storage_buffer_types |= Type::U32 | Type::U32X2 | Type::U32X4;
        }
        Opcode::LoadGlobalU8
        | Opcode::LoadGlobalS8
        | Opcode::LoadGlobalU16
        | Opcode::LoadGlobalS16
        | Opcode::LoadGlobal32
        | Opcode::LoadGlobal64
        | Opcode::LoadGlobal128 => {
            info.uses_int64 = true;
            info.uses_global_memory = true;
            info.used_constant_buffer_types |= Type::U32 | Type::U32X2;
            info.used_storage_buffer_types |= Type::U32 | Type::U32X2 | Type::U32X4;
        }
        Opcode::LoadLocal | Opcode::WriteLocal => {
            info.uses_local_memory = true;
        }
        _ => {}
    }

    match op {
        Opcode::DemoteToHelperInvocation => {
            info.uses_demote_to_helper_invocation = true;
        }
        Opcode::GetAttribute | Opcode::GetAttributeU32 => {
            info.loads.set(inst.arg(0).attribute(), true);
        }
        Opcode::SetAttribute => {
            info.stores.set(inst.arg(0).attribute(), true);
        }
        Opcode::GetPatch => get_patch(info, inst.arg(0).patch()),
        Opcode::SetPatch => set_patch(info, inst.arg(0).patch()),
        Opcode::GetAttributeIndexed => info.loads_indexed_attributes = true,
        Opcode::SetAttributeIndexed => info.stores_indexed_attributes = true,
        Opcode::SetFragColor => {
            let rt = inst.arg(0).u32(arena) as usize;
            let comp = inst.arg(1).u32(arena);
            info.stores_frag_color[rt] = true;
            info.frag_color_components[rt] |= (1u8) << comp;
        }
        Opcode::SetSampleMask => info.stores_sample_mask = true,
        Opcode::SetFragDepth => info.stores_frag_depth = true,
        Opcode::WorkgroupId => info.uses_workgroup_id = true,
        Opcode::LocalInvocationId => info.uses_local_invocation_id = true,
        Opcode::InvocationId => info.uses_invocation_id = true,
        Opcode::InvocationInfo => info.uses_invocation_info = true,
        Opcode::SampleId => info.uses_sample_id = true,
        Opcode::IsHelperInvocation => info.uses_is_helper_invocation = true,
        Opcode::ResolutionDownFactor | Opcode::IsTextureScaled | Opcode::IsImageScaled => {
            info.uses_rescaling_uniform = true;
        }
        Opcode::TensorMulAdd => {
            info.uses_subgroup_shuffles = true;
            info.uses_fp32_denorms_preserve = true;
            info.uses_subgroup_invocation_id = true;
        }
        Opcode::LaneId => info.uses_subgroup_invocation_id = true,
        Opcode::ShuffleIndex
        | Opcode::ShuffleUp
        | Opcode::ShuffleDown
        | Opcode::ShuffleButterfly => {
            info.uses_subgroup_shuffles = true;
        }
        Opcode::QuadBroadcast | Opcode::QuadSwap => {
            info.uses_quad_shuffles = true;
        }
        Opcode::GetCbufU8
        | Opcode::GetCbufS8
        | Opcode::GetCbufU16
        | Opcode::GetCbufS16
        | Opcode::GetCbufU32
        | Opcode::GetCbufF32
        | Opcode::GetCbufU32x2 => {
            let index = inst.arg(0);
            let offset = inst.arg(1);
            if index.is_immediate(arena) {
                let idx = index.u32(arena);
                add_constant_buffer_descriptor(info, idx, 1);
                let element_size = get_element_size(&mut info.used_constant_buffer_types, op);
                let size = &mut info.constant_buffer_used_sizes[idx as usize];
                if offset.is_immediate(arena) {
                    *size = align_up((*size).max(offset.u32(arena) + element_size), 16);
                } else {
                    *size = 0x10_000;
                }
            } else {
                add_register_indexed_ldc(info);
                get_element_size(&mut info.used_indirect_cbuf_types, op);
            }
        }
        Opcode::BindlessImageSampleImplicitLod
        | Opcode::BindlessImageSampleExplicitLod
        | Opcode::BindlessImageSampleDrefImplicitLod
        | Opcode::BindlessImageSampleDrefExplicitLod
        | Opcode::BindlessImageGather
        | Opcode::BindlessImageGatherDref
        | Opcode::BindlessImageFetch
        | Opcode::BindlessImageQueryDimensions
        | Opcode::BindlessImageQueryLod
        | Opcode::BindlessImageGradient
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
        | Opcode::ImageGather
        | Opcode::ImageGatherDref
        | Opcode::ImageFetch
        | Opcode::ImageQueryDimensions
        | Opcode::ImageGradient => {
            let ty = inst.texture_inst_info().ty();
            info.uses_sampled_1d |= ty == TextureType::Color1D || ty == TextureType::ColorArray1D;
            info.uses_sparse_residency |=
                arena.get_associated_pseudo_operation(inst_ref, Opcode::GetSparseFromOp).is_some();
        }
        Opcode::ImageSampleImplicitLod
        | Opcode::ImageSampleExplicitLod
        | Opcode::ImageSampleDrefImplicitLod
        | Opcode::ImageSampleDrefExplicitLod
        | Opcode::ImageQueryLod => {
            let flags = inst.texture_inst_info();
            let ty = flags.ty();
            info.uses_sampled_1d |= ty == TextureType::Color1D || ty == TextureType::ColorArray1D;
            info.uses_shadow_lod |= flags.is_depth();
            info.uses_sparse_residency |=
                arena.get_associated_pseudo_operation(inst_ref, Opcode::GetSparseFromOp).is_some();
        }
        Opcode::ImageRead => {
            let flags = inst.texture_inst_info();
            info.uses_typeless_image_reads |= flags.image_format() == ImageFormat::Typeless;
            info.uses_image_1d |=
                flags.ty() == TextureType::Color1D || flags.ty() == TextureType::ColorArray1D;
            info.uses_sparse_residency |=
                arena.get_associated_pseudo_operation(inst_ref, Opcode::GetSparseFromOp).is_some();
        }
        Opcode::ImageWrite => {
            let flags = inst.texture_inst_info();
            info.uses_typeless_image_writes |= flags.image_format() == ImageFormat::Typeless;
            info.uses_image_buffers |= flags.ty() == TextureType::Buffer;
            info.uses_image_1d |=
                flags.ty() == TextureType::Color1D || flags.ty() == TextureType::ColorArray1D;
        }
        Opcode::SubgroupEqMask
        | Opcode::SubgroupLtMask
        | Opcode::SubgroupLeMask
        | Opcode::SubgroupGtMask
        | Opcode::SubgroupGeMask => {
            info.uses_subgroup_mask = true;
        }
        Opcode::VoteAll | Opcode::VoteAny | Opcode::VoteEqual | Opcode::SubgroupBallot => {
            info.uses_subgroup_vote = true;
        }
        Opcode::FSwizzleAdd => info.uses_fswzadd = true,
        Opcode::DPdxFine | Opcode::DPdyFine | Opcode::DPdxCoarse | Opcode::DPdyCoarse => {
            info.uses_derivatives = true;
        }
        Opcode::LoadStorageU8
        | Opcode::LoadStorageS8
        | Opcode::WriteStorageU8
        | Opcode::WriteStorageS8 => {
            info.used_storage_buffer_types |= Type::U8;
        }
        Opcode::LoadStorageU16
        | Opcode::LoadStorageS16
        | Opcode::WriteStorageU16
        | Opcode::WriteStorageS16
        | Opcode::WriteGlobalU16 => {
            info.used_storage_buffer_types |= Type::U16;
        }
        Opcode::LoadStorage32
        | Opcode::WriteStorage32
        | Opcode::StorageAtomicIAdd32
        | Opcode::StorageAtomicUMin32
        | Opcode::StorageAtomicUMax32
        | Opcode::StorageAtomicAnd32
        | Opcode::StorageAtomicOr32
        | Opcode::StorageAtomicXor32
        | Opcode::StorageAtomicExchange32
        | Opcode::StorageAtomicCompareExchange32 => {
            info.used_storage_buffer_types |= Type::U32;
        }
        Opcode::LoadStorage64
        | Opcode::WriteStorage64
        | Opcode::StorageAtomicIAdd32x2
        | Opcode::StorageAtomicSMin32x2
        | Opcode::StorageAtomicUMin32x2
        | Opcode::StorageAtomicSMax32x2
        | Opcode::StorageAtomicUMax32x2
        | Opcode::StorageAtomicAnd32x2
        | Opcode::StorageAtomicOr32x2
        | Opcode::StorageAtomicXor32x2
        | Opcode::StorageAtomicExchange32x2 => {
            info.used_storage_buffer_types |= Type::U32X2;
        }
        Opcode::LoadStorage128 | Opcode::WriteStorage128 => {
            info.used_storage_buffer_types |= Type::U32X4;
        }
        Opcode::SharedAtomicSMin32 => info.uses_atomic_s32_min = true,
        Opcode::SharedAtomicSMax32 => info.uses_atomic_s32_max = true,
        Opcode::SharedAtomicInc32 => info.uses_shared_increment = true,
        Opcode::SharedAtomicDec32 => info.uses_shared_decrement = true,
        Opcode::SharedAtomicExchange64 => info.uses_int64_bit_atomics = true,
        Opcode::GlobalAtomicInc32 | Opcode::StorageAtomicInc32 => {
            info.used_storage_buffer_types |= Type::U32;
            info.uses_global_increment = true;
        }
        Opcode::GlobalAtomicDec32 | Opcode::StorageAtomicDec32 => {
            info.used_storage_buffer_types |= Type::U32;
            info.uses_global_decrement = true;
        }
        Opcode::GlobalAtomicAddF32 | Opcode::StorageAtomicAddF32 => {
            info.used_storage_buffer_types |= Type::U32;
            info.uses_atomic_f32_add = true;
        }
        Opcode::GlobalAtomicAddF16x2 | Opcode::StorageAtomicAddF16x2 => {
            info.used_storage_buffer_types |= Type::U32;
            info.uses_atomic_f16x2_add = true;
        }
        Opcode::GlobalAtomicAddF32x2 | Opcode::StorageAtomicAddF32x2 => {
            info.used_storage_buffer_types |= Type::U32;
            info.uses_atomic_f32x2_add = true;
        }
        Opcode::GlobalAtomicMinF16x2 | Opcode::StorageAtomicMinF16x2 => {
            info.used_storage_buffer_types |= Type::U32;
            info.uses_atomic_f16x2_min = true;
        }
        Opcode::GlobalAtomicMinF32x2 | Opcode::StorageAtomicMinF32x2 => {
            info.used_storage_buffer_types |= Type::U32;
            info.uses_atomic_f32x2_min = true;
        }
        Opcode::GlobalAtomicMaxF16x2 | Opcode::StorageAtomicMaxF16x2 => {
            info.used_storage_buffer_types |= Type::U32;
            info.uses_atomic_f16x2_max = true;
        }
        Opcode::GlobalAtomicMaxF32x2 | Opcode::StorageAtomicMaxF32x2 => {
            info.used_storage_buffer_types |= Type::U32;
            info.uses_atomic_f32x2_max = true;
        }
        Opcode::StorageAtomicSMin32 => {
            info.used_storage_buffer_types |= Type::U32;
            info.uses_atomic_s32_min = true;
        }
        Opcode::StorageAtomicSMax32 => {
            info.used_storage_buffer_types |= Type::U32;
            info.uses_atomic_s32_max = true;
        }
        Opcode::GlobalAtomicIAdd64
        | Opcode::GlobalAtomicSMin64
        | Opcode::GlobalAtomicUMin64
        | Opcode::GlobalAtomicSMax64
        | Opcode::GlobalAtomicUMax64
        | Opcode::GlobalAtomicAnd64
        | Opcode::GlobalAtomicOr64
        | Opcode::GlobalAtomicXor64
        | Opcode::GlobalAtomicExchange64
        | Opcode::StorageAtomicIAdd64
        | Opcode::StorageAtomicSMin64
        | Opcode::StorageAtomicUMin64
        | Opcode::StorageAtomicSMax64
        | Opcode::StorageAtomicUMax64
        | Opcode::StorageAtomicAnd64
        | Opcode::StorageAtomicOr64
        | Opcode::StorageAtomicXor64
        | Opcode::StorageAtomicExchange64 => {
            info.used_storage_buffer_types |= Type::U64 | Type::U32X2;
            info.uses_int64_bit_atomics = true;
        }
        Opcode::BindlessImageAtomicIAdd32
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
        | Opcode::BoundImageAtomicExchange32
        | Opcode::ImageAtomicIAdd32
        | Opcode::ImageAtomicSMin32
        | Opcode::ImageAtomicUMin32
        | Opcode::ImageAtomicSMax32
        | Opcode::ImageAtomicUMax32
        | Opcode::ImageAtomicInc32
        | Opcode::ImageAtomicDec32
        | Opcode::ImageAtomicAnd32
        | Opcode::ImageAtomicOr32
        | Opcode::ImageAtomicXor32
        | Opcode::ImageAtomicExchange32 => {
            let flags = inst.texture_inst_info();
            info.uses_atomic_image_u32 = true;
            info.uses_image_1d |=
                flags.ty() == TextureType::Color1D || flags.ty() == TextureType::ColorArray1D;
        }
        _ => {}
    }
}

fn visit_fp_modifiers(arena: &IrArena, info: &mut Info, inst_ref: InstRef) {
    let inst = arena.inst(inst_ref);
    match inst.opcode() {
        Opcode::FPAdd16
        | Opcode::FPFma16
        | Opcode::FPMul16
        | Opcode::FPRoundEven16
        | Opcode::FPFloor16
        | Opcode::FPCeil16
        | Opcode::FPTrunc16 => match inst.fp_control().fmz_mode {
            FmzMode::DontCare => {}
            FmzMode::FTZ | FmzMode::FMZ => info.uses_fp16_denorms_flush = true,
            FmzMode::None => info.uses_fp16_denorms_preserve = true,
        },
        Opcode::FPAdd32
        | Opcode::FPFma32
        | Opcode::FPMul32
        | Opcode::FPMin32
        | Opcode::FPMax32
        | Opcode::FPRoundEven32
        | Opcode::FPFloor32
        | Opcode::FPCeil32
        | Opcode::FPTrunc32
        | Opcode::FPOrdEqual32
        | Opcode::FPUnordEqual32
        | Opcode::FPOrdNotEqual32
        | Opcode::FPUnordNotEqual32
        | Opcode::FPOrdLessThan32
        | Opcode::FPUnordLessThan32
        | Opcode::FPOrdGreaterThan32
        | Opcode::FPUnordGreaterThan32
        | Opcode::FPOrdLessThanEqual32
        | Opcode::FPUnordLessThanEqual32
        | Opcode::FPOrdGreaterThanEqual32
        | Opcode::FPUnordGreaterThanEqual32
        | Opcode::ConvertF16F32
        | Opcode::ConvertF64F32 => match inst.fp_control().fmz_mode {
            FmzMode::DontCare => {}
            FmzMode::FTZ | FmzMode::FMZ => info.uses_fp32_denorms_flush = true,
            FmzMode::None => info.uses_fp32_denorms_preserve = true,
        },
        _ => {}
    }
}

fn visit_cbufs(arena: &IrArena, info: &mut Info, inst_ref: InstRef) {
    match arena.inst(inst_ref).opcode() {
        Opcode::GetCbufU8
        | Opcode::GetCbufS8
        | Opcode::GetCbufU16
        | Opcode::GetCbufS16
        | Opcode::GetCbufU32
        | Opcode::GetCbufF32
        | Opcode::GetCbufU32x2 => check_cbuf_nvn(arena, info, inst_ref),
        _ => {}
    }
}

fn gather_info_from_header(env: &dyn Environment, info: &mut Info, direct_stores: &VaryingState) {
    let stage = env.shader_stage();
    if stage == Stage::Compute {
        return;
    }
    let header = env.sph();
    if stage == Stage::Fragment {
        if !info.loads_indexed_attributes {
            return;
        }
        for index in 0..NUM_GENERICS {
            let offset = Attribute::Generic0X.as_usize() + index * 4;
            let map = header.ps_generic_input_map(index as u32);
            info.loads.set_raw(offset, map[0] != PixelImap::Unused);
            info.loads.set_raw(offset + 1, map[1] != PixelImap::Unused);
            info.loads.set_raw(offset + 2, map[2] != PixelImap::Unused);
            info.loads.set_raw(offset + 3, map[3] != PixelImap::Unused);
        }
        return;
    }

    if info.loads_indexed_attributes {
        fn set_system_input(loads: &mut VaryingState, attr: Attribute, listed: bool) {
            let cur = loads.get(attr);
            loads.set(attr, listed || cur);
        }
        for index in 0..NUM_GENERICS {
            let base = Attribute::Generic0X.add(index * 4);
            let mask = header.vtg_input_generic(index);
            for (i, &enabled) in mask.iter().enumerate() {
                info.loads.set(base.add(i), enabled);
            }
        }
        let imap_c = header.vtg_imap_systemc_raw();
        let clip_mask = imap_c & 0xff;
        for index in 0..8 {
            info.loads.set(Attribute::ClipDistance0.add(index), ((clip_mask >> index) & 1) != 0);
        }
        let imap_b = header.vtg_imap_systemb_raw();
        set_system_input(&mut info.loads, Attribute::PrimitiveId, (imap_b & (1 << 0)) != 0);
        set_system_input(&mut info.loads, Attribute::Layer, (imap_b & (1 << 1)) != 0);
        info.loads.set(Attribute::ViewportIndex, (imap_b & (1 << 2)) != 0);
        info.loads.set(Attribute::PointSize, (imap_b & (1 << 3)) != 0);
        set_system_input(&mut info.loads, Attribute::PositionX, (imap_b & (1 << 4)) != 0);
        set_system_input(&mut info.loads, Attribute::PositionY, (imap_b & (1 << 5)) != 0);
        set_system_input(&mut info.loads, Attribute::PositionZ, (imap_b & (1 << 6)) != 0);
        set_system_input(&mut info.loads, Attribute::PositionW, (imap_b & (1 << 7)) != 0);
        set_system_input(&mut info.loads, Attribute::PointSpriteS, ((imap_c >> 8) & 1) != 0);
        set_system_input(&mut info.loads, Attribute::PointSpriteT, ((imap_c >> 9) & 1) != 0);
        info.loads.set(Attribute::FogCoordinate, ((imap_c >> 10) & 1) != 0);
        set_system_input(
            &mut info.loads,
            Attribute::TessellationEvaluationPointU,
            ((imap_c >> 12) & 1) != 0,
        );
        set_system_input(
            &mut info.loads,
            Attribute::TessellationEvaluationPointV,
            ((imap_c >> 13) & 1) != 0,
        );
        set_system_input(&mut info.loads, Attribute::InstanceId, ((imap_c >> 14) & 1) != 0);
        set_system_input(&mut info.loads, Attribute::VertexId, ((imap_c >> 15) & 1) != 0);
    }

    if info.stores_indexed_attributes {
        for index in 0..NUM_GENERICS {
            let base = Attribute::Generic0X.add(index * 4);
            let mask = header.vtg_output_generic(index);
            for (i, &enabled) in mask.iter().enumerate() {
                info.stores.set(base.add(i), enabled);
            }
        }
        let omap_c = header.vtg_omap_systemc_raw();
        let clip_mask = omap_c & 0xff;
        for index in 0..8 {
            let used = ((clip_mask >> index) & 1) != 0;
            info.stores.set(Attribute::ClipDistance0.add(index), used);
            if used {
                info.used_clip_distances = (index as u32) + 1;
            }
        }
        let omap_b = header.vtg_omap_systemb_raw();
        info.stores.set(Attribute::PrimitiveId, (omap_b & (1 << 0)) != 0);
        info.stores.set(Attribute::Layer, (omap_b & (1 << 1)) != 0);
        info.stores.set(Attribute::ViewportIndex, (omap_b & (1 << 2)) != 0);
        info.stores.set(Attribute::PointSize, (omap_b & (1 << 3)) != 0);
        info.stores.set(Attribute::PositionX, (omap_b & (1 << 4)) != 0);
        info.stores.set(Attribute::PositionY, (omap_b & (1 << 5)) != 0);
        info.stores.set(Attribute::PositionZ, (omap_b & (1 << 6)) != 0);
        info.stores.set(Attribute::PositionW, (omap_b & (1 << 7)) != 0);
        info.stores.set(Attribute::PointSpriteS, ((omap_c >> 8) & 1) != 0);
        info.stores.set(Attribute::PointSpriteT, ((omap_c >> 9) & 1) != 0);
        info.stores.set(Attribute::FogCoordinate, ((omap_c >> 10) & 1) != 0);
        info.stores.set(Attribute::TessellationEvaluationPointU, ((omap_c >> 12) & 1) != 0);
        info.stores.set(Attribute::TessellationEvaluationPointV, ((omap_c >> 13) & 1) != 0);
        info.stores.set(Attribute::InstanceId, ((omap_c >> 14) & 1) != 0);
        info.stores.set(Attribute::VertexId, ((omap_c >> 15) & 1) != 0);
        info.indexed_stores = info.stores;
        info.stores.bitor_assign(direct_stores);
    }
}

fn position_on_far_plane(program: &Program) -> bool {
    let mut z_store: Option<InstRef> = None;
    let mut w_store: Option<InstRef> = None;
    let mut z_block: Option<BlockRef> = None;
    let mut w_block: Option<BlockRef> = None;
    for &block in &program.post_order_blocks {
        for inst_ref in program.arena.block_iter(block) {
            let inst = program.arena.inst(inst_ref);
            if inst.opcode() == Opcode::SetAttributeIndexed {
                return false;
            }
            if inst.opcode() != Opcode::SetAttribute {
                continue;
            }
            let attr = inst.arg(0).attribute();
            if attr == Attribute::ViewportIndex || attr == Attribute::ViewportMask {
                return false;
            }
            if attr == Attribute::PositionZ {
                if z_store.is_some() {
                    return false;
                }
                z_store = Some(inst_ref);
                z_block = Some(block);
            } else if attr == Attribute::PositionW {
                if w_store.is_some() {
                    return false;
                }
                w_store = Some(inst_ref);
                w_block = Some(block);
            }
        }
    }
    match (z_store, w_store) {
        (Some(zs), Some(ws)) if z_block == w_block => {
            program.arena.inst(zs).arg(1).resolve(&program.arena)
                == program.arena.inst(ws).arg(1).resolve(&program.arena)
        }
        _ => false,
    }
}

fn reject_patch_access_outside_tessellation(stage: Stage, op: Opcode) {
    match op {
        Opcode::GetPatch
            if stage != Stage::TessellationControl && stage != Stage::TessellationEval =>
        {
            throw_not_implemented("Patch load outside tessellation programs");
        }
        Opcode::SetPatch if stage != Stage::TessellationControl => {
            throw_not_implemented("Patch store outside tessellation control programs");
        }
        _ => {}
    }
}

const fn is_global_memory_write(opcode: Opcode) -> bool {
    matches!(
        opcode,
        Opcode::WriteGlobalS8
            | Opcode::WriteGlobalU8
            | Opcode::WriteGlobalS16
            | Opcode::WriteGlobalU16
            | Opcode::WriteGlobal32
            | Opcode::WriteGlobal64
            | Opcode::WriteGlobal128
            | Opcode::GlobalAtomicIAdd32
            | Opcode::GlobalAtomicSMin32
            | Opcode::GlobalAtomicUMin32
            | Opcode::GlobalAtomicSMax32
            | Opcode::GlobalAtomicUMax32
            | Opcode::GlobalAtomicInc32
            | Opcode::GlobalAtomicDec32
            | Opcode::GlobalAtomicAnd32
            | Opcode::GlobalAtomicOr32
            | Opcode::GlobalAtomicXor32
            | Opcode::GlobalAtomicExchange32
            | Opcode::GlobalAtomicCompareExchange32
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
            | Opcode::GlobalAtomicAddF32
            | Opcode::GlobalAtomicAddF16x2
            | Opcode::GlobalAtomicAddF32x2
            | Opcode::GlobalAtomicMinF16x2
            | Opcode::GlobalAtomicMinF32x2
            | Opcode::GlobalAtomicMaxF16x2
            | Opcode::GlobalAtomicMaxF32x2
    )
}

fn is_routable_storage_descriptor(info: &Info, descriptor: &StorageBufferDescriptor) -> bool {
    if info.native_global_bounds {
        return true;
    }
    const DESCRIPTOR_SIZE: u32 = 0x10;
    if descriptor.cbuf_index != 0 || descriptor.cbuf_offset < info.nvn_buffer_base {
        return false;
    }
    let offset = descriptor.cbuf_offset - info.nvn_buffer_base;
    if !offset.is_multiple_of(DESCRIPTOR_SIZE) {
        return false;
    }
    let slot = offset / DESCRIPTOR_SIZE;
    info.nvn_buffer_used_at(slot)
}

fn mark_routed_global_write_descriptors(program: &mut Program) {
    if !program.info.stores_global_memory || program.info.storage_buffers_descriptors.is_empty() {
        return;
    }
    let mut writes_all_routable = false;
    let mut routed_indices: Vec<usize> = Vec::new();
    for &block in &program.post_order_blocks {
        for inst_ref in program.arena.block_iter(block) {
            if !is_global_memory_write(program.arena.inst(inst_ref).opcode()) {
                continue;
            }
            match program.global_memory_route.get(&inst_ref) {
                Some(&route_id) if (route_id as usize) < program.global_memory_routes.len() => {
                    for &idx in &program.global_memory_routes[route_id as usize] {
                        routed_indices.push(idx as usize);
                    }
                }
                _ => {
                    writes_all_routable = true;
                    break;
                }
            }
        }
        if writes_all_routable {
            break;
        }
    }
    if writes_all_routable {
        let native = program.info.native_global_bounds;
        let base = program.info.nvn_buffer_base;
        let mask = program.info.nvn_buffer_used;
        for desc in &mut program.info.storage_buffers_descriptors {
            let routable = if native {
                true
            } else {
                desc.cbuf_index == 0
                    && desc.cbuf_offset >= base
                    && (desc.cbuf_offset - base).is_multiple_of(0x10)
                    && {
                        let slot = (desc.cbuf_offset - base) / 0x10;
                        slot < 16 && ((mask >> slot) & 1) != 0
                    }
            };
            if routable {
                desc.is_written = true;
                desc.write_extent = StorageWriteExtent::default();
            }
        }
    } else {
        for idx in routed_indices {
            if idx < program.info.storage_buffers_descriptors.len() {
                let desc_copy = program.info.storage_buffers_descriptors[idx];
                if is_routable_storage_descriptor(&program.info, &desc_copy) {
                    program.info.storage_buffers_descriptors[idx].is_written = true;
                    program.info.storage_buffers_descriptors[idx].write_extent =
                        StorageWriteExtent::default();
                }
            }
        }
    }
}

/// Scans the IR program and populates `program.info` with all used features, types,
/// attributes, constant buffers, and storage-buffer write flags.
pub fn collect_shader_info_pass(env: &mut dyn Environment, program: &mut Program) {
    let base = match program.stage {
        Stage::VertexA | Stage::VertexB | Stage::Task => 0x110u32,
        Stage::TessellationControl => 0x210u32,
        Stage::TessellationEval | Stage::Mesh | Stage::Compute => 0x310u32,
        Stage::Geometry => 0x410u32,
        Stage::Fragment => 0x510u32,
    };
    program.info.nvn_buffer_base = base;
    if program.stage == Stage::Task || program.stage == Stage::Mesh {
        program.info.uses_workgroup_id = true;
        program.info.uses_local_invocation_id = true;
    }

    let mut direct_stores = VaryingState::default();
    let stage = program.stage;
    for &block in &program.post_order_blocks {
        for inst_ref in program.arena.block_iter(block) {
            let op = program.arena.inst(inst_ref).opcode();
            reject_patch_access_outside_tessellation(stage, op);
            visit_usages(&program.arena, &mut program.info, inst_ref);
            visit_fp_modifiers(&program.arena, &mut program.info, inst_ref);
            visit_cbufs(&program.arena, &mut program.info, inst_ref);
            if op == Opcode::SetAttribute {
                let attr = program.arena.inst(inst_ref).arg(0).attribute();
                direct_stores.set(attr, true);
            }
        }
    }
    gather_info_from_header(env, &mut program.info, &direct_stores);
    mark_routed_global_write_descriptors(program);
    program.info.position_on_far_plane =
        program.stage == Stage::VertexB && position_on_far_plane(program);
}
