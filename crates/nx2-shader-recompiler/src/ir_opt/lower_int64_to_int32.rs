//! INT64 to 2x32-bit integer lowering pass (ported from upstream `ir_opt/lower_int64_to_int32.cpp`).

use crate::exception::throw_not_implemented;
use crate::frontend::ir::basic_block::IrArena;
use crate::frontend::ir::ir_emitter::IREmitter;
use crate::frontend::ir::modifiers::FpControl;
use crate::frontend::ir::opcodes::Opcode;
use crate::frontend::ir::program::Program;
use crate::frontend::ir::value::{BlockRef, InstRef, U32, Value};

fn unpack(ir: &mut IREmitter<'_>, packed: Value) -> (U32, U32) {
    if packed.is_immediate(ir.arena) {
        let value = packed.u64(ir.arena);
        (ir.imm32(value as u32), ir.imm32((value >> 32) as u32))
    } else {
        let lo = ir.composite_extract(packed, 0);
        let hi = ir.composite_extract(packed, 1);
        (lo, hi)
    }
}

fn iadd64_to_32(arena: &mut IrArena, block: BlockRef, inst_ref: InstRef) {
    if arena.inst(inst_ref).has_associated_pseudo_operation() {
        throw_not_implemented("IAdd64 emulation with pseudo instructions");
    }
    let arg0 = arena.inst(inst_ref).arg(0);
    let arg1 = arena.inst(inst_ref).arg(1);
    let rep = {
        let mut ir = IREmitter::at(arena, block, Some(inst_ref));
        let (a_lo, a_hi) = unpack(&mut ir, arg0);
        let (b_lo, b_hi) = unpack(&mut ir, arg1);
        let ret_lo = ir.iadd(a_lo, b_lo);
        let carry_flag = ir.get_carry_from_op(ret_lo);
        let carry = ir.select(carry_flag, ir.imm32(1), ir.imm32(0));
        let hi_sum = ir.iadd(a_hi, b_hi);
        let ret_hi = ir.iadd(hi_sum, carry);
        ir.composite_construct_2(ret_lo, ret_hi)
    };
    arena.replace_uses_with(inst_ref, rep);
}

fn isub64_to_32(arena: &mut IrArena, block: BlockRef, inst_ref: InstRef) {
    if arena.inst(inst_ref).has_associated_pseudo_operation() {
        throw_not_implemented("ISub64 emulation with pseudo instructions");
    }
    let arg0 = arena.inst(inst_ref).arg(0);
    let arg1 = arena.inst(inst_ref).arg(1);
    let rep = {
        let mut ir = IREmitter::at(arena, block, Some(inst_ref));
        let (a_lo, a_hi) = unpack(&mut ir, arg0);
        let (b_lo, b_hi) = unpack(&mut ir, arg1);
        let ret_lo = ir.isub(a_lo, b_lo);
        let underflow = ir.igreater_than(ret_lo, a_lo, false);
        let underflow_bit = ir.select(underflow, ir.imm32(1), ir.imm32(0));
        let hi_diff = ir.isub(a_hi, b_hi);
        let ret_hi = ir.isub(hi_diff, underflow_bit);
        ir.composite_construct_2(ret_lo, ret_hi)
    };
    arena.replace_uses_with(inst_ref, rep);
}

fn ineg64_to_32(arena: &mut IrArena, block: BlockRef, inst_ref: InstRef) {
    if arena.inst(inst_ref).has_associated_pseudo_operation() {
        throw_not_implemented("INeg64 emulation with pseudo instructions");
    }
    let arg0 = arena.inst(inst_ref).arg(0);
    let rep = {
        let mut ir = IREmitter::at(arena, block, Some(inst_ref));
        let (mut lo, mut hi) = unpack(&mut ir, arg0);
        lo = ir.bitwise_not(lo);
        hi = ir.bitwise_not(hi);
        lo = ir.iadd(lo, ir.imm32(1));
        let carry_flag = ir.get_carry_from_op(lo);
        let carry = ir.select(carry_flag, ir.imm32(1), ir.imm32(0));
        hi = ir.iadd(hi, carry);
        ir.composite_construct_2(lo, hi)
    };
    arena.replace_uses_with(inst_ref, rep);
}

fn shift_left_logical64_to_32(arena: &mut IrArena, block: BlockRef, inst_ref: InstRef) {
    if arena.inst(inst_ref).has_associated_pseudo_operation() {
        throw_not_implemented("ShiftLeftLogical64 emulation with pseudo instructions");
    }
    let arg0 = arena.inst(inst_ref).arg(0);
    let shift = arena.inst(inst_ref).arg(1);
    let rep = {
        let mut ir = IREmitter::at(arena, block, Some(inst_ref));
        let (lo, hi) = unpack(&mut ir, arg0);
        let shifted_lo = ir.shift_left_logical(lo, shift);
        let shifted_hi = ir.shift_left_logical(hi, shift);
        let inv_shift = ir.isub(shift, ir.imm32(32));
        let is_long = ir.igreater_than_equal(inv_shift, ir.imm32(0), true);
        let is_zero = ir.iequal(shift, ir.imm32(0));
        let long_ret_lo = ir.imm32(0);
        let long_ret_hi = ir.shift_left_logical(lo, inv_shift);
        let shift_complement = ir.isub(ir.imm32(32), shift);
        let lo_extract = ir.bit_field_extract(lo, shift_complement, shift, false);
        let short_ret_lo = shifted_lo;
        let short_ret_hi = ir.bitwise_or(shifted_hi, lo_extract);
        let non_zero_lo = ir.select(is_long, long_ret_lo, short_ret_lo);
        let non_zero_hi = ir.select(is_long, long_ret_hi, short_ret_hi);
        let ret_lo = ir.select(is_zero, lo, non_zero_lo);
        let ret_hi = ir.select(is_zero, hi, non_zero_hi);
        ir.composite_construct_2(ret_lo, ret_hi)
    };
    arena.replace_uses_with(inst_ref, rep);
}

fn shift_right_logical64_to_32(arena: &mut IrArena, block: BlockRef, inst_ref: InstRef) {
    if arena.inst(inst_ref).has_associated_pseudo_operation() {
        throw_not_implemented("ShiftRightLogical64 emulation with pseudo instructions");
    }
    let arg0 = arena.inst(inst_ref).arg(0);
    let shift = arena.inst(inst_ref).arg(1);
    let rep = {
        let mut ir = IREmitter::at(arena, block, Some(inst_ref));
        let (lo, hi) = unpack(&mut ir, arg0);
        let shifted_lo = ir.shift_right_logical(lo, shift);
        let shifted_hi = ir.shift_right_logical(hi, shift);
        let inv_shift = ir.isub(shift, ir.imm32(32));
        let is_long = ir.igreater_than_equal(inv_shift, ir.imm32(0), true);
        let is_zero = ir.iequal(shift, ir.imm32(0));
        let long_ret_hi = ir.imm32(0);
        let long_ret_lo = ir.shift_right_logical(hi, inv_shift);
        let shift_complement = ir.isub(ir.imm32(32), shift);
        let short_hi_extract = ir.bit_field_extract(hi, ir.imm32(0), shift, false);
        let short_ret_hi = shifted_hi;
        let short_ret_lo =
            ir.bit_field_insert(shifted_lo, short_hi_extract, shift_complement, shift);
        let non_zero_lo = ir.select(is_long, long_ret_lo, short_ret_lo);
        let non_zero_hi = ir.select(is_long, long_ret_hi, short_ret_hi);
        let ret_lo = ir.select(is_zero, lo, non_zero_lo);
        let ret_hi = ir.select(is_zero, hi, non_zero_hi);
        ir.composite_construct_2(ret_lo, ret_hi)
    };
    arena.replace_uses_with(inst_ref, rep);
}

fn shift_right_arithmetic64_to_32(arena: &mut IrArena, block: BlockRef, inst_ref: InstRef) {
    if arena.inst(inst_ref).has_associated_pseudo_operation() {
        throw_not_implemented("ShiftRightArithmetic64 emulation with pseudo instructions");
    }
    let arg0 = arena.inst(inst_ref).arg(0);
    let shift = arena.inst(inst_ref).arg(1);
    let rep = {
        let mut ir = IREmitter::at(arena, block, Some(inst_ref));
        let (lo, hi) = unpack(&mut ir, arg0);
        let shifted_lo = ir.shift_right_logical(lo, shift);
        let shifted_hi = ir.shift_right_arithmetic(hi, shift);
        let sign_extension = ir.shift_right_arithmetic(hi, ir.imm32(31));
        let inv_shift = ir.isub(shift, ir.imm32(32));
        let is_long = ir.igreater_than_equal(inv_shift, ir.imm32(0), true);
        let is_zero = ir.iequal(shift, ir.imm32(0));
        let long_ret_hi = sign_extension;
        let long_ret_lo = ir.shift_right_arithmetic(hi, inv_shift);
        let shift_complement = ir.isub(ir.imm32(32), shift);
        let short_hi_extract = ir.bit_field_extract(hi, ir.imm32(0), shift, false);
        let short_ret_hi = shifted_hi;
        let short_ret_lo =
            ir.bit_field_insert(shifted_lo, short_hi_extract, shift_complement, shift);
        let non_zero_lo = ir.select(is_long, long_ret_lo, short_ret_lo);
        let non_zero_hi = ir.select(is_long, long_ret_hi, short_ret_hi);
        let ret_lo = ir.select(is_zero, lo, non_zero_lo);
        let ret_hi = ir.select(is_zero, hi, non_zero_hi);
        ir.composite_construct_2(ret_lo, ret_hi)
    };
    arena.replace_uses_with(inst_ref, rep);
}

fn iabs64_to_32(arena: &mut IrArena, block: BlockRef, inst_ref: InstRef) {
    let arg0 = arena.inst(inst_ref).arg(0);
    let rep = {
        let mut ir = IREmitter::at(arena, block, Some(inst_ref));
        let (lo, hi) = unpack(&mut ir, arg0);
        let not_lo = ir.bitwise_not(lo);
        let neg_lo = ir.iadd(not_lo, ir.imm32(1));
        let carry_flag = ir.get_carry_from_op(neg_lo);
        let carry = ir.select(carry_flag, ir.imm32(1), ir.imm32(0));
        let not_hi = ir.bitwise_not(hi);
        let neg_hi = ir.iadd(not_hi, carry);
        let sign_bit = ir.bitwise_and(hi, ir.imm32(0x8000_0000));
        let is_negative = ir.inot_equal(sign_bit, ir.imm32(0));
        let ret_lo = ir.select(is_negative, neg_lo, lo);
        let ret_hi = ir.select(is_negative, neg_hi, hi);
        ir.composite_construct_2(ret_lo, ret_hi)
    };
    arena.replace_uses_with(inst_ref, rep);
}

fn select_u64_to_32(arena: &mut IrArena, block: BlockRef, inst_ref: InstRef) {
    let cond = arena.inst(inst_ref).arg(0);
    let arg1 = arena.inst(inst_ref).arg(1);
    let arg2 = arena.inst(inst_ref).arg(2);
    let rep = {
        let mut ir = IREmitter::at(arena, block, Some(inst_ref));
        let (t_lo, t_hi) = unpack(&mut ir, arg1);
        let (f_lo, f_hi) = unpack(&mut ir, arg2);
        let ret_lo = ir.select(cond, t_lo, f_lo);
        let ret_hi = ir.select(cond, t_hi, f_hi);
        ir.composite_construct_2(ret_lo, ret_hi)
    };
    arena.replace_uses_with(inst_ref, rep);
}

fn undef_u64_to_32(arena: &mut IrArena, block: BlockRef, inst_ref: InstRef) {
    let rep = {
        let mut ir = IREmitter::at(arena, block, Some(inst_ref));
        ir.composite_construct_2(ir.imm32(0), ir.imm32(0))
    };
    arena.replace_uses_with(inst_ref, rep);
}

fn convert_u64_u32_to_32(arena: &mut IrArena, block: BlockRef, inst_ref: InstRef) {
    let arg0 = arena.inst(inst_ref).arg(0);
    let rep = {
        let mut ir = IREmitter::at(arena, block, Some(inst_ref));
        ir.composite_construct_2(arg0, ir.imm32(0))
    };
    arena.replace_uses_with(inst_ref, rep);
}

fn convert_u32_u64_to_32(arena: &mut IrArena, block: BlockRef, inst_ref: InstRef) {
    let arg0 = arena.inst(inst_ref).arg(0);
    let rep = {
        let mut ir = IREmitter::at(arena, block, Some(inst_ref));
        unpack(&mut ir, arg0).0
    };
    arena.replace_uses_with(inst_ref, rep);
}

fn int_to_float64_to_32(
    arena: &mut IrArena,
    block: BlockRef,
    inst_ref: InstRef,
    is_signed: bool,
    dest_bitsize: usize,
) {
    let arg0 = arena.inst(inst_ref).arg(0);
    let rep = {
        let mut ir = IREmitter::at(arena, block, Some(inst_ref));
        let (lo, hi) = unpack(&mut ir, arg0);
        let low = ir.convert_u_to_f(32, 32, lo, FpControl::default());
        let high = if is_signed {
            ir.convert_s_to_f(32, 32, hi, FpControl::default())
        } else {
            ir.convert_u_to_f(32, 32, hi, FpControl::default())
        };
        let combined = ir.fp_fma(high, ir.imm32_f32(4_294_967_296.0), low, FpControl::default());
        if dest_bitsize == 32 {
            combined
        } else {
            ir.fp_convert(dest_bitsize, combined, FpControl::default())
        }
    };
    arena.replace_uses_with(inst_ref, rep);
}

fn float_to_int64_to_32(
    arena: &mut IrArena,
    block: BlockRef,
    inst_ref: InstRef,
    is_signed: bool,
    src_bitsize: usize,
) {
    let arg0 = arena.inst(inst_ref).arg(0);
    let rep = {
        let mut ir = IREmitter::at(arena, block, Some(inst_ref));
        let value =
            if src_bitsize == 32 { arg0 } else { ir.fp_convert(32, arg0, FpControl::default()) };
        let scaled = ir.fp_mul(value, ir.imm32_f32(1.0 / 4_294_967_296.0), FpControl::default());
        let high_f = ir.fp_floor(scaled, FpControl::default());
        let hi =
            if is_signed { ir.convert_f_to_s(32, high_f) } else { ir.convert_f_to_u(32, high_f) };
        let neg_scale = ir.fp_neg(ir.imm32_f32(4_294_967_296.0));
        let low_f = ir.fp_fma(high_f, neg_scale, value, FpControl::default());
        let lo = ir.convert_f_to_u(32, low_f);
        ir.composite_construct_2(lo, hi)
    };
    arena.replace_uses_with(inst_ref, rep);
}

fn lower(arena: &mut IrArena, block: BlockRef, inst_ref: InstRef) {
    match arena.inst(inst_ref).opcode() {
        Opcode::PackUint2x32 | Opcode::UnpackUint2x32 => {
            arena.replace_opcode(inst_ref, Opcode::Identity)
        }
        Opcode::IAdd64 => iadd64_to_32(arena, block, inst_ref),
        Opcode::ISub64 => isub64_to_32(arena, block, inst_ref),
        Opcode::INeg64 => ineg64_to_32(arena, block, inst_ref),
        Opcode::ShiftLeftLogical64 => shift_left_logical64_to_32(arena, block, inst_ref),
        Opcode::ShiftRightLogical64 => shift_right_logical64_to_32(arena, block, inst_ref),
        Opcode::ShiftRightArithmetic64 => shift_right_arithmetic64_to_32(arena, block, inst_ref),
        Opcode::SharedAtomicExchange64 => {
            arena.replace_opcode(inst_ref, Opcode::SharedAtomicExchange32x2)
        }
        Opcode::GlobalAtomicIAdd64 => arena.replace_opcode(inst_ref, Opcode::GlobalAtomicIAdd32x2),
        Opcode::GlobalAtomicSMin64 => arena.replace_opcode(inst_ref, Opcode::GlobalAtomicSMin32x2),
        Opcode::GlobalAtomicUMin64 => arena.replace_opcode(inst_ref, Opcode::GlobalAtomicUMin32x2),
        Opcode::GlobalAtomicSMax64 => arena.replace_opcode(inst_ref, Opcode::GlobalAtomicSMax32x2),
        Opcode::GlobalAtomicUMax64 => arena.replace_opcode(inst_ref, Opcode::GlobalAtomicUMax32x2),
        Opcode::GlobalAtomicAnd64 => arena.replace_opcode(inst_ref, Opcode::GlobalAtomicAnd32x2),
        Opcode::GlobalAtomicOr64 => arena.replace_opcode(inst_ref, Opcode::GlobalAtomicOr32x2),
        Opcode::GlobalAtomicXor64 => arena.replace_opcode(inst_ref, Opcode::GlobalAtomicXor32x2),
        Opcode::GlobalAtomicExchange64 => {
            arena.replace_opcode(inst_ref, Opcode::GlobalAtomicExchange32x2)
        }
        Opcode::StorageAtomicIAdd64 => {
            arena.replace_opcode(inst_ref, Opcode::StorageAtomicIAdd32x2)
        }
        Opcode::StorageAtomicSMin64 => {
            arena.replace_opcode(inst_ref, Opcode::StorageAtomicSMin32x2)
        }
        Opcode::StorageAtomicUMin64 => {
            arena.replace_opcode(inst_ref, Opcode::StorageAtomicUMin32x2)
        }
        Opcode::StorageAtomicSMax64 => {
            arena.replace_opcode(inst_ref, Opcode::StorageAtomicSMax32x2)
        }
        Opcode::StorageAtomicUMax64 => {
            arena.replace_opcode(inst_ref, Opcode::StorageAtomicUMax32x2)
        }
        Opcode::StorageAtomicAnd64 => arena.replace_opcode(inst_ref, Opcode::StorageAtomicAnd32x2),
        Opcode::StorageAtomicOr64 => arena.replace_opcode(inst_ref, Opcode::StorageAtomicOr32x2),
        Opcode::StorageAtomicXor64 => arena.replace_opcode(inst_ref, Opcode::StorageAtomicXor32x2),
        Opcode::StorageAtomicExchange64 => {
            arena.replace_opcode(inst_ref, Opcode::StorageAtomicExchange32x2)
        }
        Opcode::BitCastU64F64 => arena.replace_opcode(inst_ref, Opcode::UnpackDouble2x32),
        Opcode::BitCastF64U64 => arena.replace_opcode(inst_ref, Opcode::PackDouble2x32),
        Opcode::UndefU64 => undef_u64_to_32(arena, block, inst_ref),
        Opcode::SelectU64 => select_u64_to_32(arena, block, inst_ref),
        Opcode::IAbs64 => iabs64_to_32(arena, block, inst_ref),
        Opcode::ConvertU64U32 => convert_u64_u32_to_32(arena, block, inst_ref),
        Opcode::ConvertU32U64 => convert_u32_u64_to_32(arena, block, inst_ref),
        Opcode::ConvertS64F16 => float_to_int64_to_32(arena, block, inst_ref, true, 16),
        Opcode::ConvertS64F32 => float_to_int64_to_32(arena, block, inst_ref, true, 32),
        Opcode::ConvertS64F64 => float_to_int64_to_32(arena, block, inst_ref, true, 64),
        Opcode::ConvertU64F16 => float_to_int64_to_32(arena, block, inst_ref, false, 16),
        Opcode::ConvertU64F32 => float_to_int64_to_32(arena, block, inst_ref, false, 32),
        Opcode::ConvertU64F64 => float_to_int64_to_32(arena, block, inst_ref, false, 64),
        Opcode::ConvertF16S64 => int_to_float64_to_32(arena, block, inst_ref, true, 16),
        Opcode::ConvertF32S64 => int_to_float64_to_32(arena, block, inst_ref, true, 32),
        Opcode::ConvertF64S64 => int_to_float64_to_32(arena, block, inst_ref, true, 64),
        Opcode::ConvertF16U64 => int_to_float64_to_32(arena, block, inst_ref, false, 16),
        Opcode::ConvertF32U64 => int_to_float64_to_32(arena, block, inst_ref, false, 32),
        Opcode::ConvertF64U64 => int_to_float64_to_32(arena, block, inst_ref, false, 64),
        _ => {}
    }
}

/// Lowers 64-bit integer operations to 2x32-bit equivalents for hosts without Int64 support.
pub fn lower_int64_to_int32(program: &mut Program) {
    let blocks: Vec<BlockRef> = program.post_order_blocks.iter().rev().copied().collect();
    for block in blocks {
        let mut cur = program.arena.block(block).head;
        while let Some(inst_ref) = cur {
            let next = program.arena.inst(inst_ref).next;
            lower(&mut program.arena, block, inst_ref);
            cur = next;
        }
    }
}
