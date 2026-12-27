//! Maxwell `ICMP` (integer compare and select) instruction translator.
//!
//! Ported 1:1 from the upstream reference `shader_recompiler/frontend/maxwell/translate/impl/integer_compare.cpp`.

use crate::environment::Environment;
use crate::frontend::ir::{Reg, U32};
use crate::frontend::maxwell::translate::common_funcs::integer_compare;
use crate::frontend::maxwell::translate::{CompareOp, TranslatorVisitor, bit, bits};

fn icmp<E: Environment + ?Sized>(
    v: &mut TranslatorVisitor<'_, '_, E>,
    insn: u64,
    src_a: U32,
    operand: U32,
) {
    let dest_reg = Reg::from_u32(bits(insn, 0, 8) as u32);
    let src_reg_idx = Reg::from_u32(bits(insn, 8, 8) as u32);
    let is_signed = bit(insn, 48);
    let compare_op = CompareOp::from_u64(bits(insn, 49, 3));

    let zero = v.ir.imm32(0);
    let cmp_result = integer_compare(&mut v.ir, operand, zero, compare_op, is_signed);

    let src_reg = v.x(src_reg_idx);
    let result = v.ir.select(cmp_result, src_reg, src_a);

    v.set_x(dest_reg, result);
}

#[allow(non_snake_case)]
impl<'a, 'b, E: Environment + ?Sized> TranslatorVisitor<'a, 'b, E> {
    pub fn ICMP_reg(&mut self, insn: u64) {
        let src_a = self.get_reg20(insn);
        let operand = self.get_reg39(insn);
        icmp(self, insn, src_a, operand);
    }

    pub fn ICMP_rc(&mut self, insn: u64) {
        let src_a = self.get_reg39(insn);
        let operand = self.get_cbuf(insn);
        icmp(self, insn, src_a, operand);
    }

    pub fn ICMP_cr(&mut self, insn: u64) {
        let src_a = self.get_cbuf(insn);
        let operand = self.get_reg39(insn);
        icmp(self, insn, src_a, operand);
    }

    pub fn ICMP_imm(&mut self, insn: u64) {
        let src_a = self.get_imm20(insn);
        let operand = self.get_reg39(insn);
        icmp(self, insn, src_a, operand);
    }
}
