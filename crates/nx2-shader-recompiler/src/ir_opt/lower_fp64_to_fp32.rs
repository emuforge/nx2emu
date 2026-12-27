//! FP64 to FP32 lowering pass (ported from upstream `ir_opt/lower_fp64_to_fp32.cpp`).

use crate::frontend::ir::basic_block::IrArena;
use crate::frontend::ir::ir_emitter::IREmitter;
use crate::frontend::ir::opcodes::Opcode;
use crate::frontend::ir::program::Program;
use crate::frontend::ir::ty::Type;
use crate::frontend::ir::value::{BlockRef, F32, InstRef, Value};

const EXPONENT_BIAS_DIFFERENCE: u32 = 1023 - 127;

fn packed_f64_to_f32(ir: &mut IREmitter<'_>, packed: Value) -> F32 {
    let lo = ir.composite_extract(packed, 0);
    let hi = ir.composite_extract(packed, 1);
    let sign = ir.bit_field_extract(hi, ir.imm32(31), ir.imm32(1), false);
    let exp = ir.bit_field_extract(hi, ir.imm32(20), ir.imm32(11), false);
    let mantissa_hi = ir.bit_field_extract(hi, ir.imm32(0), ir.imm32(20), false);
    let mantissa_lo = ir.bit_field_extract(lo, ir.imm32(29), ir.imm32(3), false);
    let m_hi_shl = ir.shift_left_logical(mantissa_hi, ir.imm32(3));
    let mantissa = ir.bitwise_or(m_hi_shl, mantissa_lo);
    let is_infnan = ir.iequal(exp, ir.imm32(0x7ff));
    let underflows = ir.iless_than_equal(exp, ir.imm32(EXPONENT_BIAS_DIFFERENCE), false);
    let overflows = ir.igreater_than_equal(exp, ir.imm32(EXPONENT_BIAS_DIFFERENCE + 0xff), false);
    let payload_or = ir.bitwise_or(mantissa_hi, lo);
    let has_payload = ir.inot_equal(payload_or, ir.imm32(0));
    let quiet_nan = ir.bitwise_or(mantissa, ir.imm32(0x40_0000));
    let nan_mantissa = ir.select(has_payload, quiet_nan, ir.imm32(0));
    let exp_sub = ir.isub(exp, ir.imm32(EXPONENT_BIAS_DIFFERENCE));
    let non_underflow_exp = ir.select(overflows, ir.imm32(0xff), exp_sub);
    let out_exp = ir.select(underflows, ir.imm32(0), non_underflow_exp);
    let out_of_range = ir.logical_or(underflows, overflows);
    let normal_mantissa = ir.select(out_of_range, ir.imm32(0), mantissa);
    let out_mantissa = ir.select(is_infnan, nan_mantissa, normal_mantissa);
    let sign_shl = ir.shift_left_logical(sign, ir.imm32(31));
    let exp_shl = ir.shift_left_logical(out_exp, ir.imm32(23));
    let exp_mant = ir.bitwise_or(exp_shl, out_mantissa);
    let result = ir.bitwise_or(sign_shl, exp_mant);
    ir.bit_cast_f32_u32(result)
}

fn f32_to_packed_f64(ir: &mut IREmitter<'_>, raw: Value) -> Value {
    let value = ir.bit_cast_u32_f32(raw);
    let sign = ir.bit_field_extract(value, ir.imm32(31), ir.imm32(1), false);
    let exp = ir.bit_field_extract(value, ir.imm32(23), ir.imm32(8), false);
    let mantissa = ir.bit_field_extract(value, ir.imm32(0), ir.imm32(23), false);
    let is_zero_or_denormal = ir.iequal(exp, ir.imm32(0));
    let kept_mantissa = ir.select(is_zero_or_denormal, ir.imm32(0), mantissa);
    let mantissa_hi = ir.bit_field_extract(kept_mantissa, ir.imm32(3), ir.imm32(20), false);
    let mantissa_lo = ir.bit_field_extract(kept_mantissa, ir.imm32(0), ir.imm32(3), false);
    let is_inf_nan = ir.iequal(exp, ir.imm32(0xff));
    let exp_biased = ir.iadd(exp, ir.imm32(EXPONENT_BIAS_DIFFERENCE));
    let non_zero_exp = ir.select(is_inf_nan, ir.imm32(0x7ff), exp_biased);
    let out_exp = ir.select(is_zero_or_denormal, ir.imm32(0), non_zero_exp);
    let lo = ir.shift_left_logical(mantissa_lo, ir.imm32(29));
    let sign_shl = ir.shift_left_logical(sign, ir.imm32(31));
    let exp_shl = ir.shift_left_logical(out_exp, ir.imm32(20));
    let exp_mant = ir.bitwise_or(exp_shl, mantissa_hi);
    let hi = ir.bitwise_or(sign_shl, exp_mant);
    ir.composite_construct_2(lo, hi)
}

const fn replace(op: Opcode) -> Opcode {
    match op {
        Opcode::FPAbs64 => Opcode::FPAbs32,
        Opcode::FPAdd64 => Opcode::FPAdd32,
        Opcode::FPCeil64 => Opcode::FPCeil32,
        Opcode::FPFloor64 => Opcode::FPFloor32,
        Opcode::FPFma64 => Opcode::FPFma32,
        Opcode::FPMax64 => Opcode::FPMax32,
        Opcode::FPMin64 => Opcode::FPMin32,
        Opcode::FPMul64 => Opcode::FPMul32,
        Opcode::FPNeg64 => Opcode::FPNeg32,
        Opcode::FPRoundEven64 => Opcode::FPRoundEven32,
        Opcode::FPSaturate64 => Opcode::FPSaturate32,
        Opcode::FPClamp64 => Opcode::FPClamp32,
        Opcode::FPTrunc64 => Opcode::FPTrunc32,
        Opcode::SelectF64 => Opcode::SelectF32,
        Opcode::CompositeConstructF64x2 => Opcode::CompositeConstructF32x2,
        Opcode::CompositeConstructF64x3 => Opcode::CompositeConstructF32x3,
        Opcode::CompositeConstructF64x4 => Opcode::CompositeConstructF32x4,
        Opcode::CompositeExtractF64x2 => Opcode::CompositeExtractF32x2,
        Opcode::CompositeExtractF64x3 => Opcode::CompositeExtractF32x3,
        Opcode::CompositeExtractF64x4 => Opcode::CompositeExtractF32x4,
        Opcode::CompositeInsertF64x2 => Opcode::CompositeInsertF32x2,
        Opcode::CompositeInsertF64x3 => Opcode::CompositeInsertF32x3,
        Opcode::CompositeInsertF64x4 => Opcode::CompositeInsertF32x4,
        Opcode::FPOrdEqual64 => Opcode::FPOrdEqual32,
        Opcode::FPUnordEqual64 => Opcode::FPUnordEqual32,
        Opcode::FPOrdNotEqual64 => Opcode::FPOrdNotEqual32,
        Opcode::FPUnordNotEqual64 => Opcode::FPUnordNotEqual32,
        Opcode::FPOrdLessThan64 => Opcode::FPOrdLessThan32,
        Opcode::FPUnordLessThan64 => Opcode::FPUnordLessThan32,
        Opcode::FPOrdGreaterThan64 => Opcode::FPOrdGreaterThan32,
        Opcode::FPUnordGreaterThan64 => Opcode::FPUnordGreaterThan32,
        Opcode::FPOrdLessThanEqual64 => Opcode::FPOrdLessThanEqual32,
        Opcode::FPUnordLessThanEqual64 => Opcode::FPUnordLessThanEqual32,
        Opcode::FPOrdGreaterThanEqual64 => Opcode::FPOrdGreaterThanEqual32,
        Opcode::FPUnordGreaterThanEqual64 => Opcode::FPUnordGreaterThanEqual32,
        Opcode::FPIsNan64 => Opcode::FPIsNan32,
        Opcode::ConvertS16F64 => Opcode::ConvertS16F32,
        Opcode::ConvertS32F64 => Opcode::ConvertS32F32,
        Opcode::ConvertS64F64 => Opcode::ConvertS64F32,
        Opcode::ConvertU16F64 => Opcode::ConvertU16F32,
        Opcode::ConvertU32F64 => Opcode::ConvertU32F32,
        Opcode::ConvertU64F64 => Opcode::ConvertU64F32,
        Opcode::ConvertF32F64 | Opcode::ConvertF64F32 => Opcode::Identity,
        Opcode::ConvertF64S8 => Opcode::ConvertF32S8,
        Opcode::ConvertF64S16 => Opcode::ConvertF32S16,
        Opcode::ConvertF64S32 => Opcode::ConvertF32S32,
        Opcode::ConvertF64S64 => Opcode::ConvertF32S64,
        Opcode::ConvertF64U8 => Opcode::ConvertF32U8,
        Opcode::ConvertF64U16 => Opcode::ConvertF32U16,
        Opcode::ConvertF64U32 => Opcode::ConvertF32U32,
        Opcode::ConvertF64U64 => Opcode::ConvertF32U64,
        _ => op,
    }
}

fn lower(arena: &mut IrArena, block: BlockRef, inst_ref: InstRef) {
    let op = arena.inst(inst_ref).opcode();
    match op {
        Opcode::PackDouble2x32 => {
            let arg0 = arena.inst(inst_ref).arg(0);
            let rep = {
                let mut ir = IREmitter::at(arena, block, Some(inst_ref));
                packed_f64_to_f32(&mut ir, arg0)
            };
            arena.replace_uses_with(inst_ref, rep);
        }
        Opcode::UnpackDouble2x32 => {
            let arg0 = arena.inst(inst_ref).arg(0);
            let rep = {
                let mut ir = IREmitter::at(arena, block, Some(inst_ref));
                f32_to_packed_f64(&mut ir, arg0)
            };
            arena.replace_uses_with(inst_ref, rep);
        }
        _ => {
            let lowered = replace(op);
            if lowered == op {
                return;
            }
            arena.replace_opcode(inst_ref, lowered);
            let num_args = arena.inst(inst_ref).num_args();
            for arg in 0..num_args {
                let value = arena.inst(inst_ref).arg(arg);
                if value.is_immediate(arena) && value.ty(arena) == Type::F64 {
                    let f = value.f64(arena) as f32;
                    arena.set_arg(inst_ref, arg, Value::F32(f));
                }
            }
        }
    }
}

/// Lowers 64-bit floating-point IR opcodes to 32-bit equivalents for hosts without FP64.
pub fn lower_fp64_to_fp32(program: &mut Program) {
    let blocks = program.blocks.clone();
    for block in blocks {
        let mut cur = program.arena.block(block).head;
        while let Some(inst_ref) = cur {
            let next = program.arena.inst(inst_ref).next;
            lower(&mut program.arena, block, inst_ref);
            cur = next;
        }
    }
}
