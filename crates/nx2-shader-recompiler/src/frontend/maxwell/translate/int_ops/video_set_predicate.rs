//! Maxwell `VSETP` (video compare and set predicate) instruction translator.
//!
//! Ported 1:1 from the upstream reference `shader_recompiler/frontend/maxwell/translate/impl/video_set_predicate.cpp`.

use crate::environment::Environment;
use crate::exception::throw_not_implemented;
use crate::frontend::ir::Pred;
use crate::frontend::maxwell::translate::common_funcs::{integer_compare, predicate_combine};
use crate::frontend::maxwell::translate::video_helper::{
    VideoWidth, extract_video_operand_value, get_video_source_width,
};
use crate::frontend::maxwell::translate::{BooleanOp, CompareOp, TranslatorVisitor, bit, bits};

fn vsetp_to_shader_compare_op(op: u64) -> CompareOp {
    match op {
        0 => CompareOp::False,
        1 => CompareOp::LessThan,
        2 => CompareOp::Equal,
        3 => CompareOp::LessThanEqual,
        16 => CompareOp::GreaterThan,
        17 => CompareOp::NotEqual,
        18 => CompareOp::GreaterThanEqual,
        19 => CompareOp::True,
        other => throw_not_implemented(format!("Invalid compare op {other}")),
    }
}

#[allow(non_snake_case)]
impl<'a, 'b, E: Environment + ?Sized> TranslatorVisitor<'a, 'b, E> {
    pub fn VSETP(&mut self, insn: u64) {
        let dest_pred_b = Pred::from_u32(bits(insn, 0, 3) as u32);
        let dest_pred_a = Pred::from_u32(bits(insn, 3, 3) as u32);
        let src_b_imm = bits(insn, 20, 16) as u32;
        let src_b_selector = bits(insn, 28, 2) as u32;
        let src_b_width = VideoWidth::from_u64(bits(insn, 29, 2));
        let src_a_selector = bits(insn, 36, 2) as u32;
        let src_a_width = VideoWidth::from_u64(bits(insn, 37, 2));
        let bop_pred_idx = Pred::from_u32(bits(insn, 39, 3) as u32);
        let neg_bop_pred = bit(insn, 42);
        let compare_op_raw = bits(insn, 43, 5);
        let bop = BooleanOp::from_u64(bits(insn, 45, 2));
        let src_a_signed = bit(insn, 48);
        let src_b_signed = bit(insn, 49);
        let is_src_b_reg = bit(insn, 50);

        let is_b_imm = !is_src_b_reg;
        let src_a = self.get_reg8(insn);
        let src_b = if is_b_imm { self.ir.imm32(src_b_imm) } else { self.get_reg20(insn) };

        let a_selector = src_a_selector;
        let b_selector = src_b_selector;
        let a_width = src_a_width;
        let b_width = get_video_source_width(src_b_width, is_b_imm);

        let op_a =
            extract_video_operand_value(&mut self.ir, src_a, a_width, a_selector, src_a_signed);
        let op_b =
            extract_video_operand_value(&mut self.ir, src_b, b_width, b_selector, src_b_signed);

        // Compare operation's sign is only dependent on operand b's sign
        let compare_signed = src_b_signed;
        let compare_op = vsetp_to_shader_compare_op(compare_op_raw);
        let comparison = integer_compare(&mut self.ir, op_a, op_b, compare_op, compare_signed);
        let bop_pred = self.ir.get_pred(bop_pred_idx, neg_bop_pred);
        let result_a = predicate_combine(&mut self.ir, comparison, bop_pred, bop);
        let not_comparison = self.ir.logical_not(comparison);
        let result_b = predicate_combine(&mut self.ir, not_comparison, bop_pred, bop);
        self.ir.set_pred(dest_pred_a, result_a);
        self.ir.set_pred(dest_pred_b, result_b);
    }
}
