//! Maxwell `P2R` (move predicate or condition code to register) instruction translator.
//!
//! Ported 1:1 from the upstream reference `shader_recompiler/frontend/maxwell/translate/impl/move_predicate_to_register.cpp`.

use crate::environment::Environment;
use crate::exception::{throw_logic_error, throw_not_implemented};
use crate::frontend::ir::{Pred, Reg};
use crate::frontend::maxwell::translate::{TranslatorVisitor, bit, bits};

#[allow(non_snake_case)]
impl<'a, 'b, E: Environment + ?Sized> TranslatorVisitor<'a, 'b, E> {
    pub fn P2R_reg(&mut self, _insn: u64) {
        throw_not_implemented("P2R (reg)");
    }

    pub fn P2R_cbuf(&mut self, _insn: u64) {
        throw_not_implemented("P2R (cbuf)");
    }

    pub fn P2R_imm(&mut self, insn: u64) {
        let dest_reg = Reg::from_u32(bits(insn, 0, 8) as u32);
        let src_reg = Reg::from_u32(bits(insn, 8, 8) as u32);
        let cc_mode = bit(insn, 40);
        let byte_selector = bits(insn, 41, 2) as u32;

        let mask = self.get_imm20(insn).u32(self.ir.arena);
        let pr_mode = !cc_mode;
        let num_items = if pr_mode { 7u32 } else { 4u32 };
        let offset = byte_selector * 8;
        let mut insert = self.ir.imm32(0);
        for index in 0..num_items {
            if ((mask >> index) & 1) == 0 {
                continue;
            }
            let cond = if pr_mode {
                self.ir.get_pred(Pred::from_u32(index), false)
            } else {
                match index {
                    0 => self.ir.get_z_flag(),
                    1 => self.ir.get_s_flag(),
                    2 => self.ir.get_c_flag(),
                    3 => self.ir.get_o_flag(),
                    _ => throw_logic_error("Unreachable P2R index"),
                }
            };
            let bit_mask = self.ir.imm32(1u32 << (index + offset));
            let zero = self.ir.imm32(0);
            let bit_val = self.ir.select(cond, bit_mask, zero);
            insert = self.ir.bitwise_or(insert, bit_val);
        }
        let src_val = self.x(src_reg);
        let clear_mask = self.ir.imm32(!(mask << offset));
        let masked_out = self.ir.bitwise_and(src_val, clear_mask);
        let result = self.ir.bitwise_or(masked_out, insert);
        self.set_x(dest_reg, result);
    }
}
