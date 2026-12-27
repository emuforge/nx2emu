//! Maxwell `PSET` (predicate set register) instruction translator.
//!
//! Ported 1:1 from the upstream reference `shader_recompiler/frontend/maxwell/translate/impl/predicate_set_register.cpp`.

use crate::environment::Environment;
use crate::frontend::ir::{Pred, Reg};
use crate::frontend::maxwell::translate::common_funcs::predicate_combine;
use crate::frontend::maxwell::translate::{BooleanOp, TranslatorVisitor, bit, bits};

#[allow(non_snake_case)]
impl<'a, 'b, E: Environment + ?Sized> TranslatorVisitor<'a, 'b, E> {
    pub fn PSET(&mut self, insn: u64) {
        let dest_reg = Reg::from_u32(bits(insn, 0, 8) as u32);
        let pred_a_idx = Pred::from_u32(bits(insn, 12, 3) as u32);
        let neg_pred_a = bit(insn, 15);
        let bop_1 = BooleanOp::from_u64(bits(insn, 24, 2));
        let pred_b_idx = Pred::from_u32(bits(insn, 29, 3) as u32);
        let neg_pred_b = bit(insn, 32);
        let pred_c_idx = Pred::from_u32(bits(insn, 39, 3) as u32);
        let neg_pred_c = bit(insn, 42);
        let bf = bit(insn, 44);
        let bop_2 = BooleanOp::from_u64(bits(insn, 45, 2));
        let cc = bit(insn, 47);

        let pred_a = self.ir.get_pred(pred_a_idx, neg_pred_a);
        let pred_b = self.ir.get_pred(pred_b_idx, neg_pred_b);
        let pred_c = self.ir.get_pred(pred_c_idx, neg_pred_c);

        let res_1 = predicate_combine(&mut self.ir, pred_a, pred_b, bop_1);
        let res_2 = predicate_combine(&mut self.ir, res_1, pred_c, bop_2);

        let true_result = if bf { self.ir.imm32(0x3f80_0000) } else { self.ir.imm32_i32(-1) };
        let zero = self.ir.imm32(0);

        let result = self.ir.select(res_2, true_result, zero);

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
}
