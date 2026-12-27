//! FP16 to FP32 lowering pass (ported from upstream `ir_opt/lower_fp16_to_fp32.cpp`).

use crate::frontend::ir::opcodes::Opcode;
use crate::frontend::ir::program::Program;

const fn replace(op: Opcode) -> Opcode {
    match op {
        Opcode::FPAbs16 => Opcode::FPAbs32,
        Opcode::FPAdd16 => Opcode::FPAdd32,
        Opcode::FPCeil16 => Opcode::FPCeil32,
        Opcode::FPFloor16 => Opcode::FPFloor32,
        Opcode::FPFma16 => Opcode::FPFma32,
        Opcode::FPMul16 => Opcode::FPMul32,
        Opcode::FPNeg16 => Opcode::FPNeg32,
        Opcode::FPRoundEven16 => Opcode::FPRoundEven32,
        Opcode::FPSaturate16 => Opcode::FPSaturate32,
        Opcode::FPClamp16 => Opcode::FPClamp32,
        Opcode::FPTrunc16 => Opcode::FPTrunc32,
        Opcode::SelectF16 => Opcode::SelectF32,
        Opcode::CompositeConstructF16x2 => Opcode::CompositeConstructF32x2,
        Opcode::CompositeConstructF16x3 => Opcode::CompositeConstructF32x3,
        Opcode::CompositeConstructF16x4 => Opcode::CompositeConstructF32x4,
        Opcode::CompositeExtractF16x2 => Opcode::CompositeExtractF32x2,
        Opcode::CompositeExtractF16x3 => Opcode::CompositeExtractF32x3,
        Opcode::CompositeExtractF16x4 => Opcode::CompositeExtractF32x4,
        Opcode::CompositeInsertF16x2 => Opcode::CompositeInsertF32x2,
        Opcode::CompositeInsertF16x3 => Opcode::CompositeInsertF32x3,
        Opcode::CompositeInsertF16x4 => Opcode::CompositeInsertF32x4,
        Opcode::FPOrdEqual16 => Opcode::FPOrdEqual32,
        Opcode::FPUnordEqual16 => Opcode::FPUnordEqual32,
        Opcode::FPOrdNotEqual16 => Opcode::FPOrdNotEqual32,
        Opcode::FPUnordNotEqual16 => Opcode::FPUnordNotEqual32,
        Opcode::FPOrdLessThan16 => Opcode::FPOrdLessThan32,
        Opcode::FPUnordLessThan16 => Opcode::FPUnordLessThan32,
        Opcode::FPOrdGreaterThan16 => Opcode::FPOrdGreaterThan32,
        Opcode::FPUnordGreaterThan16 => Opcode::FPUnordGreaterThan32,
        Opcode::FPOrdLessThanEqual16 => Opcode::FPOrdLessThanEqual32,
        Opcode::FPUnordLessThanEqual16 => Opcode::FPUnordLessThanEqual32,
        Opcode::FPOrdGreaterThanEqual16 => Opcode::FPOrdGreaterThanEqual32,
        Opcode::FPUnordGreaterThanEqual16 => Opcode::FPUnordGreaterThanEqual32,
        Opcode::FPIsNan16 => Opcode::FPIsNan32,
        Opcode::ConvertS16F16 => Opcode::ConvertS16F32,
        Opcode::ConvertS32F16 => Opcode::ConvertS32F32,
        Opcode::ConvertS64F16 => Opcode::ConvertS64F32,
        Opcode::ConvertU16F16 => Opcode::ConvertU16F32,
        Opcode::ConvertU32F16 => Opcode::ConvertU32F32,
        Opcode::ConvertU64F16 => Opcode::ConvertU64F32,
        Opcode::PackFloat2x16 => Opcode::PackHalf2x16,
        Opcode::UnpackFloat2x16 => Opcode::UnpackHalf2x16,
        Opcode::ConvertF32F16 | Opcode::ConvertF16F32 => Opcode::Identity,
        Opcode::ConvertF16S8 => Opcode::ConvertF32S8,
        Opcode::ConvertF16S16 => Opcode::ConvertF32S16,
        Opcode::ConvertF16S32 => Opcode::ConvertF32S32,
        Opcode::ConvertF16S64 => Opcode::ConvertF32S64,
        Opcode::ConvertF16U8 => Opcode::ConvertF32U8,
        Opcode::ConvertF16U16 => Opcode::ConvertF32U16,
        Opcode::ConvertF16U32 => Opcode::ConvertF32U32,
        Opcode::ConvertF16U64 => Opcode::ConvertF32U64,
        Opcode::GlobalAtomicAddF16x2 => Opcode::GlobalAtomicAddF32x2,
        Opcode::StorageAtomicAddF16x2 => Opcode::StorageAtomicAddF32x2,
        Opcode::GlobalAtomicMinF16x2 => Opcode::GlobalAtomicMinF32x2,
        Opcode::StorageAtomicMinF16x2 => Opcode::StorageAtomicMinF32x2,
        Opcode::GlobalAtomicMaxF16x2 => Opcode::GlobalAtomicMaxF32x2,
        Opcode::StorageAtomicMaxF16x2 => Opcode::StorageAtomicMaxF32x2,
        _ => op,
    }
}

/// Lowers 16-bit floating-point IR opcodes to 32-bit equivalents for hosts without FP16.
pub fn lower_fp16_to_fp32(program: &mut Program) {
    let blocks = program.blocks.clone();
    for block in blocks {
        let mut cur = program.arena.block(block).head;
        while let Some(inst_ref) = cur {
            let next = program.arena.inst(inst_ref).next;
            let op = program.arena.inst(inst_ref).opcode();
            let replaced = replace(op);
            if replaced != op {
                program.arena.replace_opcode(inst_ref, replaced);
            }
            cur = next;
        }
    }
}
