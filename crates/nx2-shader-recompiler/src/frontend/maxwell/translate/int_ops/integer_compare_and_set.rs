//! Maxwell `ISET` (integer compare and set register) instruction translator.
//!
//! Ported 1:1 from the upstream reference `shader_recompiler/frontend/maxwell/translate/impl/integer_compare_and_set.cpp`.

use crate::environment::Environment;
use crate::exception::throw_not_implemented;
use crate::frontend::ir::{IREmitter, Pred, Reg, U1, U32};
use crate::frontend::maxwell::translate::common_funcs::{
    extended_integer_compare, integer_compare, predicate_combine,
};
use crate::frontend::maxwell::translate::{BooleanOp, CompareOp, TranslatorVisitor, bit, bits};

fn iset_compare(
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

fn iset<E: Environment + ?Sized>(v: &mut TranslatorVisitor<'_, '_, E>, insn: u64, src_b: U32) {
    let dest_reg = Reg::from_u32(bits(insn, 0, 8) as u32);
    let src_reg = Reg::from_u32(bits(insn, 8, 8) as u32);
    let pred_idx = Pred::from_u32(bits(insn, 39, 3) as u32);
    let neg_pred = bit(insn, 42);
    let x = bit(insn, 43);
    let bf = bit(insn, 44);
    let bop = BooleanOp::from_u64(bits(insn, 45, 2));
    let cc = bit(insn, 47);
    let is_signed = bit(insn, 48);
    let compare_op = CompareOp::from_u64(bits(insn, 49, 3));

    let src_a = v.x(src_reg);
    let zero = v.ir.imm32(0);
    let cmp_result = iset_compare(&mut v.ir, src_a, src_b, compare_op, is_signed, x);

    let mut pred = v.ir.get_pred(pred_idx, false);
    if neg_pred {
        pred = v.ir.logical_not(pred);
    }
    let bop_result = predicate_combine(&mut v.ir, cmp_result, pred, bop);

    let one_mask = v.ir.imm32_i32(-1);
    let fp_one = v.ir.imm32(0x3f80_0000);
    let pass_result = if !bf { one_mask } else { fp_one };
    let result = v.ir.select(bop_result, pass_result, zero);

    v.set_x(dest_reg, result);
    if cc {
        if x {
            throw_not_implemented("ISET.CC + X");
        }
        let is_zero = v.ir.iequal(result, zero);
        v.set_z_flag(is_zero);
        if bf {
            v.reset_s_flag();
        } else {
            let not_zero = v.ir.logical_not(is_zero);
            v.set_s_flag(not_zero);
        }
        v.reset_c_flag();
        v.reset_o_flag();
    }
}

#[allow(non_snake_case)]
impl<'a, 'b, E: Environment + ?Sized> TranslatorVisitor<'a, 'b, E> {
    pub fn ISET_reg(&mut self, insn: u64) {
        let src_b = self.get_reg20(insn);
        iset(self, insn, src_b);
    }

    pub fn ISET_cbuf(&mut self, insn: u64) {
        let src_b = self.get_cbuf(insn);
        iset(self, insn, src_b);
    }

    pub fn ISET_imm(&mut self, insn: u64) {
        let src_b = self.get_imm20(insn);
        iset(self, insn, src_b);
    }
}
