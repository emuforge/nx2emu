//! Maxwell `CSET` and `CSETP` (condition code set) instruction translators.
//!
//! Ported 1:1 from the upstream reference `shader_recompiler/frontend/maxwell/translate/impl/condition_code_set.cpp`.

use crate::environment::Environment;
use crate::frontend::ir::{FlowTest, Pred, Reg};
use crate::frontend::maxwell::translate::common_funcs::predicate_combine;
use crate::frontend::maxwell::translate::{BooleanOp, TranslatorVisitor, bit, bits};

#[allow(non_snake_case)]
impl<'a, 'b, E: Environment + ?Sized> TranslatorVisitor<'a, 'b, E> {
    pub fn CSET(&mut self, insn: u64) {
        let dest_reg = Reg::from_u32(bits(insn, 0, 8) as u32);
        let cc_test = FlowTest::from_u32(bits(insn, 8, 5) as u32);
        let bop_pred_idx = Pred::from_u32(bits(insn, 39, 3) as u32);
        let neg_bop_pred = bit(insn, 42);
        let bf = bit(insn, 44);
        let bop = BooleanOp::from_u64(bits(insn, 45, 2));
        let cc = bit(insn, 47);

        let one_mask = self.ir.imm32_i32(-1);
        let fp_one = self.ir.imm32(0x3f80_0000);
        let zero = self.ir.imm32(0);
        let pass_result = if !bf { one_mask } else { fp_one };
        let cc_test_result = self.ir.get_flow_test_result(cc_test);
        let bop_pred = self.ir.get_pred(bop_pred_idx, neg_bop_pred);
        let pred_result = predicate_combine(&mut self.ir, cc_test_result, bop_pred, bop);
        let result = self.ir.select(pred_result, pass_result, zero);
        self.set_x(dest_reg, result);
        if cc {
            let is_zero = self.ir.iequal(result, zero);
            self.set_z_flag(is_zero);
            if bf {
                self.reset_s_flag();
            } else {
                let not_zero = self.ir.logical_not(is_zero);
                self.set_s_flag(not_zero);
            }
            self.reset_o_flag();
            self.reset_c_flag();
        }
    }

    pub fn CSETP(&mut self, insn: u64) {
        let dest_pred_b = Pred::from_u32(bits(insn, 0, 3) as u32);
        let dest_pred_a = Pred::from_u32(bits(insn, 3, 3) as u32);
        let cc_test = FlowTest::from_u32(bits(insn, 8, 5) as u32);
        let bop_pred_idx = Pred::from_u32(bits(insn, 39, 3) as u32);
        let neg_bop_pred = bit(insn, 42);
        let bop = BooleanOp::from_u64(bits(insn, 45, 2));

        let bop_pred = self.ir.get_pred(bop_pred_idx, neg_bop_pred);
        let cc_test_result = self.ir.get_flow_test_result(cc_test);
        let result_a = predicate_combine(&mut self.ir, cc_test_result, bop_pred, bop);
        let not_cc_test = self.ir.logical_not(cc_test_result);
        let result_b = predicate_combine(&mut self.ir, not_cc_test, bop_pred, bop);
        self.ir.set_pred(dest_pred_a, result_a);
        self.ir.set_pred(dest_pred_b, result_b);
    }
}
