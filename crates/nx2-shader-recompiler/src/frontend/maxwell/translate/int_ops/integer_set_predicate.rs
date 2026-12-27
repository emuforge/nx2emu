//! Maxwell `ISETP` (integer compare and set predicate) instruction translator.
//!
//! Ported 1:1 from the upstream reference `shader_recompiler/frontend/maxwell/translate/impl/integer_set_predicate.cpp`.

use crate::environment::Environment;
use crate::frontend::ir::{IREmitter, Pred, Reg, U1, U32};
use crate::frontend::maxwell::translate::common_funcs::{
    extended_integer_compare, integer_compare, predicate_combine,
};
use crate::frontend::maxwell::translate::{BooleanOp, CompareOp, TranslatorVisitor, bit, bits};

fn isetp_compare(
    ir: &mut IREmitter<'_>,
    operand_1: U32,
    operand_2: U32,
    compare_op: CompareOp,
    is_signed: bool,
    x: bool,
) -> U1 {
    if x {
        extended_integer_compare(ir, operand_1, operand_2, compare_op, is_signed)
    } else {
        integer_compare(ir, operand_1, operand_2, compare_op, is_signed)
    }
}

fn isetp<E: Environment + ?Sized>(v: &mut TranslatorVisitor<'_, '_, E>, insn: u64, op_b: U32) {
    let dest_pred_b = Pred::from_u32(bits(insn, 0, 3) as u32);
    let dest_pred_a = Pred::from_u32(bits(insn, 3, 3) as u32);
    let src_reg_a = Reg::from_u32(bits(insn, 8, 8) as u32);
    let bop_pred_idx = Pred::from_u32(bits(insn, 39, 3) as u32);
    let neg_bop_pred = bit(insn, 42);
    let x = bit(insn, 43);
    let bop = BooleanOp::from_u64(bits(insn, 45, 2));
    let is_signed = bit(insn, 48);
    let compare_op = CompareOp::from_u64(bits(insn, 49, 3));

    let op_a = v.x(src_reg_a);
    let comparison = isetp_compare(&mut v.ir, op_a, op_b, compare_op, is_signed, x);
    let bop_pred = v.ir.get_pred(bop_pred_idx, neg_bop_pred);
    let result_a = predicate_combine(&mut v.ir, comparison, bop_pred, bop);
    let not_comparison = v.ir.logical_not(comparison);
    let result_b = predicate_combine(&mut v.ir, not_comparison, bop_pred, bop);
    v.ir.set_pred(dest_pred_a, result_a);
    v.ir.set_pred(dest_pred_b, result_b);
}

#[allow(non_snake_case)]
impl<'a, 'b, E: Environment + ?Sized> TranslatorVisitor<'a, 'b, E> {
    pub fn ISETP_reg(&mut self, insn: u64) {
        let op_b = self.get_reg20(insn);
        isetp(self, insn, op_b);
    }

    pub fn ISETP_cbuf(&mut self, insn: u64) {
        let op_b = self.get_cbuf(insn);
        isetp(self, insn, op_b);
    }

    pub fn ISETP_imm(&mut self, insn: u64) {
        let op_b = self.get_imm20(insn);
        isetp(self, insn, op_b);
    }
}
