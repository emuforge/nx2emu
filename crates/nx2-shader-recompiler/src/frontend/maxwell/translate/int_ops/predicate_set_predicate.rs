//! Maxwell `PSETP` (predicate set predicate) instruction translator.
//!
//! Ported 1:1 from the upstream reference `shader_recompiler/frontend/maxwell/translate/impl/predicate_set_predicate.cpp`.

use crate::environment::Environment;
use crate::frontend::ir::Pred;
use crate::frontend::maxwell::translate::common_funcs::predicate_combine;
use crate::frontend::maxwell::translate::{BooleanOp, TranslatorVisitor, bit, bits};

#[allow(non_snake_case)]
impl<'a, 'b, E: Environment + ?Sized> TranslatorVisitor<'a, 'b, E> {
    pub fn PSETP(&mut self, insn: u64) {
        let dest_pred_b = Pred::from_u32(bits(insn, 0, 3) as u32);
        let dest_pred_a = Pred::from_u32(bits(insn, 3, 3) as u32);
        let pred_a_idx = Pred::from_u32(bits(insn, 12, 3) as u32);
        let neg_pred_a = bit(insn, 15);
        let bop_1 = BooleanOp::from_u64(bits(insn, 24, 2));
        let pred_b_idx = Pred::from_u32(bits(insn, 29, 3) as u32);
        let neg_pred_b = bit(insn, 32);
        let pred_c_idx = Pred::from_u32(bits(insn, 39, 3) as u32);
        let neg_pred_c = bit(insn, 42);
        let bop_2 = BooleanOp::from_u64(bits(insn, 45, 2));

        let pred_a = self.ir.get_pred(pred_a_idx, neg_pred_a);
        let pred_b = self.ir.get_pred(pred_b_idx, neg_pred_b);
        let pred_c = self.ir.get_pred(pred_c_idx, neg_pred_c);

        let lhs_a = predicate_combine(&mut self.ir, pred_a, pred_b, bop_1);
        let not_pred_a = self.ir.logical_not(pred_a);
        let lhs_b = predicate_combine(&mut self.ir, not_pred_a, pred_b, bop_1);
        let result_a = predicate_combine(&mut self.ir, lhs_a, pred_c, bop_2);
        let result_b = predicate_combine(&mut self.ir, lhs_b, pred_c, bop_2);

        self.ir.set_pred(dest_pred_a, result_a);
        self.ir.set_pred(dest_pred_b, result_b);
    }
}
