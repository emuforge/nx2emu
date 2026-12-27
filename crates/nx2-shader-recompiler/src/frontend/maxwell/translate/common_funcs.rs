//! Shared integer, predicate, and floating-point comparison helpers for Maxwell translators.
//!
//! Ported 1:1 from the upstream reference `shader_recompiler/frontend/maxwell/translate/impl/common_funcs.{h,cpp}`.

use super::{BooleanOp, CompareOp, FPCompareOp, PredicateOp};
use crate::frontend::ir::{F16F32F64, FpControl, IREmitter, U1, U32};

/// Emits an integer comparison according to `compare_op` and signedness.
pub fn integer_compare(
    ir: &mut IREmitter<'_>,
    operand_1: U32,
    operand_2: U32,
    compare_op: CompareOp,
    is_signed: bool,
) -> U1 {
    match compare_op {
        CompareOp::False => ir.imm1(false),
        CompareOp::LessThan => ir.iless_than(operand_1, operand_2, is_signed),
        CompareOp::Equal => ir.iequal(operand_1, operand_2),
        CompareOp::LessThanEqual => ir.iless_than_equal(operand_1, operand_2, is_signed),
        CompareOp::GreaterThan => ir.igreater_than(operand_1, operand_2, is_signed),
        CompareOp::NotEqual => ir.inot_equal(operand_1, operand_2),
        CompareOp::GreaterThanEqual => ir.igreater_than_equal(operand_1, operand_2, is_signed),
        CompareOp::True => ir.imm1(true),
    }
}

/// Emits an extended-precision integer comparison using the carry and zero condition flags.
pub fn extended_integer_compare(
    ir: &mut IREmitter<'_>,
    operand_1: U32,
    operand_2: U32,
    compare_op: CompareOp,
    is_signed: bool,
) -> U1 {
    let zero = ir.imm32(0);
    let c_flag = ir.get_c_flag();
    let one = ir.imm32(1);
    let carry = ir.select(c_flag, one, zero);
    let z_flag = ir.get_z_flag();
    let not_op2 = ir.bitwise_not(operand_2);
    let sum1 = ir.iadd(operand_1, not_op2);
    let intermediate = ir.iadd(sum1, carry);
    let flip_logic = if is_signed {
        ir.imm1(false)
    } else {
        let lt1 = ir.iless_than(operand_1, zero, true);
        let lt2 = ir.iless_than(operand_2, zero, true);
        ir.logical_xor(lt1, lt2)
    };
    match compare_op {
        CompareOp::False => ir.imm1(false),
        CompareOp::LessThan => {
            let ge = ir.igreater_than_equal(intermediate, zero, true);
            let lt = ir.iless_than(intermediate, zero, true);
            ir.select(flip_logic, ge, lt)
        }
        CompareOp::Equal => {
            let eq = ir.iequal(intermediate, zero);
            ir.logical_and(eq, z_flag)
        }
        CompareOp::LessThanEqual => {
            let ge = ir.igreater_than_equal(intermediate, zero, true);
            let lt = ir.iless_than(intermediate, zero, true);
            let base_cmp = ir.select(flip_logic, ge, lt);
            let eq = ir.iequal(intermediate, zero);
            let eq_and_z = ir.logical_and(eq, z_flag);
            ir.logical_or(base_cmp, eq_and_z)
        }
        CompareOp::GreaterThan => {
            let le = ir.iless_than_equal(intermediate, zero, true);
            let gt = ir.igreater_than(intermediate, zero, true);
            let base_cmp = ir.select(flip_logic, le, gt);
            let not_z = ir.logical_not(z_flag);
            let eq = ir.iequal(intermediate, zero);
            let eq_and_nz = ir.logical_and(eq, not_z);
            ir.logical_or(base_cmp, eq_and_nz)
        }
        CompareOp::NotEqual => {
            let ne = ir.inot_equal(intermediate, zero);
            let eq = ir.iequal(intermediate, zero);
            let not_z = ir.logical_not(z_flag);
            let eq_and_nz = ir.logical_and(eq, not_z);
            ir.logical_or(ne, eq_and_nz)
        }
        CompareOp::GreaterThanEqual => {
            let lt = ir.iless_than(intermediate, zero, true);
            let ge = ir.igreater_than_equal(intermediate, zero, true);
            let base_cmp = ir.select(flip_logic, lt, ge);
            let eq = ir.iequal(intermediate, zero);
            let eq_and_z = ir.logical_and(eq, z_flag);
            ir.logical_or(base_cmp, eq_and_z)
        }
        CompareOp::True => ir.imm1(true),
    }
}

/// Combines two predicate values with a boolean operator (`AND`, `OR`, `XOR`).
pub fn predicate_combine(
    ir: &mut IREmitter<'_>,
    predicate_1: U1,
    predicate_2: U1,
    bop: BooleanOp,
) -> U1 {
    match bop {
        BooleanOp::AND => ir.logical_and(predicate_1, predicate_2),
        BooleanOp::OR => ir.logical_or(predicate_1, predicate_2),
        BooleanOp::XOR => ir.logical_xor(predicate_1, predicate_2),
    }
}

/// Evaluates a predicate output operation on a 32-bit integer result.
pub fn predicate_operation(ir: &mut IREmitter<'_>, result: U32, op: PredicateOp) -> U1 {
    match op {
        PredicateOp::False => ir.imm1(false),
        PredicateOp::True => ir.imm1(true),
        PredicateOp::Zero => {
            let zero = ir.imm32(0);
            ir.iequal(result, zero)
        }
        PredicateOp::NonZero => {
            let zero = ir.imm32(0);
            ir.inot_equal(result, zero)
        }
    }
}

/// Returns `true` if `op` is an ordered floating-point comparison.
#[inline]
pub const fn is_compare_op_ordered(op: FPCompareOp) -> bool {
    !matches!(
        op,
        FPCompareOp::LTU
            | FPCompareOp::EQU
            | FPCompareOp::LEU
            | FPCompareOp::GTU
            | FPCompareOp::NEU
            | FPCompareOp::GEU
    )
}

/// Emits a floating-point comparison according to `compare_op` and `control`.
pub fn floating_point_compare(
    ir: &mut IREmitter<'_>,
    operand_1: F16F32F64,
    operand_2: F16F32F64,
    compare_op: FPCompareOp,
    control: FpControl,
) -> U1 {
    let ordered = is_compare_op_ordered(compare_op);
    match compare_op {
        FPCompareOp::F => ir.imm1(false),
        FPCompareOp::LT | FPCompareOp::LTU => {
            ir.fp_less_than(operand_1, operand_2, control, ordered)
        }
        FPCompareOp::EQ | FPCompareOp::EQU => ir.fp_equal(operand_1, operand_2, control, ordered),
        FPCompareOp::LE | FPCompareOp::LEU => {
            ir.fp_less_than_equal(operand_1, operand_2, control, ordered)
        }
        FPCompareOp::GT | FPCompareOp::GTU => {
            ir.fp_greater_than(operand_1, operand_2, control, ordered)
        }
        FPCompareOp::NE | FPCompareOp::NEU => {
            ir.fp_not_equal(operand_1, operand_2, control, ordered)
        }
        FPCompareOp::GE | FPCompareOp::GEU => {
            ir.fp_greater_than_equal(operand_1, operand_2, control, ordered)
        }
        FPCompareOp::NUM => ir.fp_ordered(operand_1, operand_2),
        FPCompareOp::Nan => ir.fp_unordered(operand_1, operand_2),
        FPCompareOp::T => ir.imm1(true),
    }
}
