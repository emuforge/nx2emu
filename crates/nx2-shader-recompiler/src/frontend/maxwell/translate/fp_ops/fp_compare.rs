//! Maxwell single-precision (`F32`) comparison and predicate translators:
//! `FCMP`, `FSET`, and `FSETP`.
//!
//! Ported 1:1 from the upstream reference `floating_point_compare.cpp`,
//! `floating_point_compare_and_set.cpp`, and `floating_point_set_predicate.cpp`.

use crate::environment::Environment;
use crate::frontend::ir::{
    F32, FmzMode as IrFmzMode, FpControl, FpRounding as IrFpRounding, Pred, Reg, U32,
};
use crate::frontend::maxwell::translate::common_funcs::{
    floating_point_compare, predicate_combine,
};
use crate::frontend::maxwell::translate::{BooleanOp, FPCompareOp, TranslatorVisitor, bit, bits};

fn fcmp<E: Environment + ?Sized>(
    v: &mut TranslatorVisitor<'_, '_, E>,
    insn: u64,
    src_a: U32,
    operand: F32,
) {
    let dest_reg = Reg::from_u32(bits(insn, 0, 8) as u32);
    let src_reg = Reg::from_u32(bits(insn, 8, 8) as u32);
    let ftz = bit(insn, 47);
    let compare_op = FPCompareOp::from_u64(bits(insn, 48, 4));

    let zero = v.ir.imm32_f32(0.0);
    let control = FpControl {
        no_contraction: false,
        rounding: IrFpRounding::DontCare,
        fmz_mode: if ftz { IrFmzMode::FTZ } else { IrFmzMode::None },
    };
    let cmp_result = floating_point_compare(&mut v.ir, operand, zero, compare_op, control);
    let src_val = v.x(src_reg);
    let result = v.ir.select(cmp_result, src_val, src_a);

    v.set_x(dest_reg, result);
}

fn fset<E: Environment + ?Sized>(v: &mut TranslatorVisitor<'_, '_, E>, insn: u64, src_b: F32) {
    let dest_reg = Reg::from_u32(bits(insn, 0, 8) as u32);
    let src_a_reg = Reg::from_u32(bits(insn, 8, 8) as u32);
    let pred_reg = Pred::from_u32(bits(insn, 39, 3) as u32);
    let neg_pred = bit(insn, 42);
    let negate_a = bit(insn, 43);
    let abs_b = bit(insn, 44);
    let bop = BooleanOp::from_u64(bits(insn, 45, 2));
    let cc = bit(insn, 47);
    let compare_op = FPCompareOp::from_u64(bits(insn, 48, 4));
    let bf = bit(insn, 52);
    let negate_b = bit(insn, 53);
    let abs_a = bit(insn, 54);
    let ftz = bit(insn, 55);

    let src_a = v.f(src_a_reg);
    let op_a = v.ir.fp_abs_neg(src_a, abs_a, negate_a);
    let op_b = v.ir.fp_abs_neg(src_b, abs_b, negate_b);
    let control = FpControl {
        no_contraction: false,
        rounding: IrFpRounding::DontCare,
        fmz_mode: if ftz { IrFmzMode::FTZ } else { IrFmzMode::None },
    };

    let mut pred = v.ir.get_pred(pred_reg, false);
    if neg_pred {
        pred = v.ir.logical_not(pred);
    }
    let cmp_result = floating_point_compare(&mut v.ir, op_a, op_b, compare_op, control);
    let bop_result = predicate_combine(&mut v.ir, cmp_result, pred, bop);

    let one_mask = v.ir.imm32_i32(-1);
    let fp_one = v.ir.imm32(0x3f80_0000);
    let zero = v.ir.imm32(0);
    let pass_result = if bf { fp_one } else { one_mask };
    let result = v.ir.select(bop_result, pass_result, zero);

    v.set_x(dest_reg, result);
    if cc {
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

fn fsetp<E: Environment + ?Sized>(v: &mut TranslatorVisitor<'_, '_, E>, insn: u64, src_b: F32) {
    let dest_pred_b = Pred::from_u32(bits(insn, 0, 3) as u32);
    let dest_pred_a = Pred::from_u32(bits(insn, 3, 3) as u32);
    let negate_b = bit(insn, 6);
    let abs_a = bit(insn, 7);
    let src_a_reg = Reg::from_u32(bits(insn, 8, 8) as u32);
    let bop_pred_reg = Pred::from_u32(bits(insn, 39, 3) as u32);
    let neg_bop_pred = bit(insn, 42);
    let negate_a = bit(insn, 43);
    let abs_b = bit(insn, 44);
    let bop = BooleanOp::from_u64(bits(insn, 45, 2));
    let ftz = bit(insn, 47);
    let compare_op = FPCompareOp::from_u64(bits(insn, 48, 4));

    let src_a = v.f(src_a_reg);
    let op_a = v.ir.fp_abs_neg(src_a, abs_a, negate_a);
    let op_b = v.ir.fp_abs_neg(src_b, abs_b, negate_b);
    let control = FpControl {
        no_contraction: false,
        rounding: IrFpRounding::DontCare,
        fmz_mode: if ftz { IrFmzMode::FTZ } else { IrFmzMode::None },
    };

    let comparison = floating_point_compare(&mut v.ir, op_a, op_b, compare_op, control);
    let bop_pred = v.ir.get_pred(bop_pred_reg, neg_bop_pred);
    let result_a = predicate_combine(&mut v.ir, comparison, bop_pred, bop);
    let not_comparison = v.ir.logical_not(comparison);
    let result_b = predicate_combine(&mut v.ir, not_comparison, bop_pred, bop);
    v.ir.set_pred(dest_pred_a, result_a);
    v.ir.set_pred(dest_pred_b, result_b);
}

#[allow(non_snake_case)]
impl<'a, 'b, E: Environment + ?Sized> TranslatorVisitor<'a, 'b, E> {
    pub fn FCMP_reg(&mut self, insn: u64) {
        let src_a = self.get_reg20(insn);
        let operand = self.get_float_reg39(insn);
        fcmp(self, insn, src_a, operand);
    }

    pub fn FCMP_rc(&mut self, insn: u64) {
        let src_a = self.get_reg39(insn);
        let operand = self.get_float_cbuf(insn);
        fcmp(self, insn, src_a, operand);
    }

    pub fn FCMP_cr(&mut self, insn: u64) {
        let src_a = self.get_cbuf(insn);
        let operand = self.get_float_reg39(insn);
        fcmp(self, insn, src_a, operand);
    }

    pub fn FCMP_imm(&mut self, insn: u64) {
        let raw_val = bits(insn, 20, 19);
        let is_negative = bit(insn, 56);
        let sign_bit = if is_negative { 1u32 << 31 } else { 0 };
        let value = (raw_val as u32) << 12;
        let src_a = self.ir.imm32(value | sign_bit);
        let operand = self.get_float_reg39(insn);
        fcmp(self, insn, src_a, operand);
    }

    pub fn FSET_reg(&mut self, insn: u64) {
        let src_b = self.get_float_reg20(insn);
        fset(self, insn, src_b);
    }

    pub fn FSET_cbuf(&mut self, insn: u64) {
        let src_b = self.get_float_cbuf(insn);
        fset(self, insn, src_b);
    }

    pub fn FSET_imm(&mut self, insn: u64) {
        let src_b = self.get_float_imm20(insn);
        fset(self, insn, src_b);
    }

    pub fn FSETP_reg(&mut self, insn: u64) {
        let src_b = self.get_float_reg20(insn);
        fsetp(self, insn, src_b);
    }

    pub fn FSETP_cbuf(&mut self, insn: u64) {
        let src_b = self.get_float_cbuf(insn);
        fsetp(self, insn, src_b);
    }

    pub fn FSETP_imm(&mut self, insn: u64) {
        let src_b = self.get_float_imm20(insn);
        fsetp(self, insn, src_b);
    }
}
