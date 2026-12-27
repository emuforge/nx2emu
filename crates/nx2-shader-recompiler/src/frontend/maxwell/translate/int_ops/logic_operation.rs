//! Maxwell `LOP` and `LOP32I` (bitwise logic operation) instruction translators.
//!
//! Ported 1:1 from the upstream reference `shader_recompiler/frontend/maxwell/translate/impl/logic_operation.cpp`.

use crate::environment::Environment;
use crate::exception::throw_not_implemented;
use crate::frontend::ir::{IREmitter, Pred, Reg, U32};
use crate::frontend::maxwell::translate::common_funcs::predicate_operation;
use crate::frontend::maxwell::translate::{PredicateOp, TranslatorVisitor, bit, bits};

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum LogicalOp {
    And,
    Or,
    Xor,
    PassB,
}

impl LogicalOp {
    const fn from_u64(raw: u64) -> Self {
        match raw & 3 {
            0 => Self::And,
            1 => Self::Or,
            2 => Self::Xor,
            _ => Self::PassB,
        }
    }
}

fn logical_operation(ir: &mut IREmitter<'_>, operand_1: U32, operand_2: U32, op: LogicalOp) -> U32 {
    match op {
        LogicalOp::And => ir.bitwise_and(operand_1, operand_2),
        LogicalOp::Or => ir.bitwise_or(operand_1, operand_2),
        LogicalOp::Xor => ir.bitwise_xor(operand_1, operand_2),
        LogicalOp::PassB => operand_2,
    }
}

fn lop_impl<E: Environment + ?Sized>(
    v: &mut TranslatorVisitor<'_, '_, E>,
    insn: u64,
    mut op_b: U32,
    x: bool,
    cc: bool,
    inv_a: bool,
    inv_b: bool,
    bit_op: LogicalOp,
    pred_op: Option<PredicateOp>,
    dest_pred: Pred,
) {
    let dest_reg = Reg::from_u32(bits(insn, 0, 8) as u32);
    let src_reg = Reg::from_u32(bits(insn, 8, 8) as u32);

    if x {
        throw_not_implemented("X");
    }
    let mut op_a = v.x(src_reg);
    if inv_a {
        op_a = v.ir.bitwise_not(op_a);
    }
    if inv_b {
        op_b = v.ir.bitwise_not(op_b);
    }

    let result = logical_operation(&mut v.ir, op_a, op_b, bit_op);
    if let Some(op) = pred_op {
        let pred_result = predicate_operation(&mut v.ir, result, op);
        v.ir.set_pred(dest_pred, pred_result);
    }
    if cc {
        if bit_op == LogicalOp::PassB {
            let zero = v.ir.imm32(0);
            let z = v.ir.iequal(result, zero);
            v.set_z_flag(z);
            let s = v.ir.iless_than(result, zero, true);
            v.set_s_flag(s);
        } else {
            let z = v.ir.get_zero_from_op(result);
            v.set_z_flag(z);
            let s = v.ir.get_sign_from_op(result);
            v.set_s_flag(s);
        }
        v.reset_c_flag();
        v.reset_o_flag();
    }
    v.set_x(dest_reg, result);
}

fn lop<E: Environment + ?Sized>(v: &mut TranslatorVisitor<'_, '_, E>, insn: u64, op_b: U32) {
    let inv_a = bit(insn, 39);
    let inv_b = bit(insn, 40);
    let bit_op = LogicalOp::from_u64(bits(insn, 41, 2));
    let x = bit(insn, 43);
    let pred_op = PredicateOp::from_u64(bits(insn, 44, 2));
    let cc = bit(insn, 47);
    let dest_pred = Pred::from_u32(bits(insn, 48, 3) as u32);

    lop_impl(v, insn, op_b, x, cc, inv_a, inv_b, bit_op, Some(pred_op), dest_pred);
}

#[allow(non_snake_case)]
impl<'a, 'b, E: Environment + ?Sized> TranslatorVisitor<'a, 'b, E> {
    pub fn LOP_reg(&mut self, insn: u64) {
        let op_b = self.get_reg20(insn);
        lop(self, insn, op_b);
    }

    pub fn LOP_cbuf(&mut self, insn: u64) {
        let op_b = self.get_cbuf(insn);
        lop(self, insn, op_b);
    }

    pub fn LOP_imm(&mut self, insn: u64) {
        let op_b = self.get_imm20(insn);
        lop(self, insn, op_b);
    }

    pub fn LOP32I(&mut self, insn: u64) {
        let cc = bit(insn, 52);
        let bit_op = LogicalOp::from_u64(bits(insn, 53, 2));
        let inv_a = bit(insn, 55);
        let inv_b = bit(insn, 56);
        let x = bit(insn, 57);
        let op_b = self.get_imm32(insn);

        lop_impl(self, insn, op_b, x, cc, inv_a, inv_b, bit_op, None, Pred::PT);
    }
}
