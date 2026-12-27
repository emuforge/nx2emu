//! Maxwell double-precision (`F64`) instruction translators:
//! `DADD`, `DSET`, `DFMA`, `DMNMX`, `DMUL`, and `DSETP`.
//!
//! Ported 1:1 from the upstream reference `double_add.cpp`, `double_compare_and_set.cpp`,
//! `double_fused_multiply_add.cpp`, `double_min_max.cpp`, `double_multiply.cpp`,
//! and `double_set_predicate.cpp`.

use crate::environment::Environment;
use crate::exception::throw_not_implemented;
use crate::frontend::ir::{F64, FmzMode as IrFmzMode, FpControl, Pred, Reg};
use crate::frontend::maxwell::translate::common_encoding::{FpRounding, cast_fp_rounding};
use crate::frontend::maxwell::translate::common_funcs::{
    floating_point_compare, predicate_combine,
};
use crate::frontend::maxwell::translate::{BooleanOp, FPCompareOp, TranslatorVisitor, bit, bits};

fn dadd<E: Environment + ?Sized>(v: &mut TranslatorVisitor<'_, '_, E>, insn: u64, src_b: F64) {
    let dest_reg = Reg::from_u32(bits(insn, 0, 8) as u32);
    let src_a_reg = Reg::from_u32(bits(insn, 8, 8) as u32);
    let fp_rounding = FpRounding::from_u64(bits(insn, 39, 2));
    let neg_b = bit(insn, 45);
    let abs_a = bit(insn, 46);
    let cc = bit(insn, 47);
    let neg_a = bit(insn, 48);
    let abs_b = bit(insn, 49);

    if cc {
        throw_not_implemented("DADD CC");
    }

    let src_a = v.d(src_a_reg);
    let op_a = v.ir.fp_abs_neg(src_a, abs_a, neg_a);
    let op_b = v.ir.fp_abs_neg(src_b, abs_b, neg_b);

    let control = FpControl {
        no_contraction: true,
        rounding: cast_fp_rounding(fp_rounding),
        fmz_mode: IrFmzMode::None,
    };

    let result = v.ir.fp_add(op_a, op_b, control);
    v.set_d(dest_reg, result);
}

fn dset<E: Environment + ?Sized>(v: &mut TranslatorVisitor<'_, '_, E>, insn: u64, src_b: F64) {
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

    let src_a = v.d(src_a_reg);
    let op_a = v.ir.fp_abs_neg(src_a, abs_a, negate_a);
    let op_b = v.ir.fp_abs_neg(src_b, abs_b, negate_b);

    let mut pred = v.ir.get_pred(pred_reg, false);
    if neg_pred {
        pred = v.ir.logical_not(pred);
    }
    let cmp_result =
        floating_point_compare(&mut v.ir, op_a, op_b, compare_op, FpControl::default());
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

fn dfma<E: Environment + ?Sized>(
    v: &mut TranslatorVisitor<'_, '_, E>,
    insn: u64,
    src_b: F64,
    src_c: F64,
) {
    let dest_reg = Reg::from_u32(bits(insn, 0, 8) as u32);
    let src_a_reg = Reg::from_u32(bits(insn, 8, 8) as u32);
    let cc = bit(insn, 47);
    let neg_b = bit(insn, 48);
    let neg_c = bit(insn, 49);
    let fp_rounding = FpRounding::from_u64(bits(insn, 50, 2));

    if cc {
        throw_not_implemented("DFMA CC");
    }

    let src_a = v.d(src_a_reg);
    let op_b = v.ir.fp_abs_neg(src_b, false, neg_b);
    let op_c = v.ir.fp_abs_neg(src_c, false, neg_c);

    let control = FpControl {
        no_contraction: true,
        rounding: cast_fp_rounding(fp_rounding),
        fmz_mode: IrFmzMode::None,
    };

    let result = v.ir.fp_fma(src_a, op_b, op_c, control);
    v.set_d(dest_reg, result);
}

fn dmnmx<E: Environment + ?Sized>(v: &mut TranslatorVisitor<'_, '_, E>, insn: u64, src_b: F64) {
    let dest_reg = Reg::from_u32(bits(insn, 0, 8) as u32);
    let src_a_reg = Reg::from_u32(bits(insn, 8, 8) as u32);
    let pred_reg = Pred::from_u32(bits(insn, 39, 3) as u32);
    let neg_pred = bit(insn, 42);
    let negate_b = bit(insn, 45);
    let abs_a = bit(insn, 46);
    let cc = bit(insn, 47);
    let negate_a = bit(insn, 48);
    let abs_b = bit(insn, 49);

    if cc {
        throw_not_implemented("DMNMX CC");
    }

    let pred = v.ir.get_pred(pred_reg, false);
    let src_a = v.d(src_a_reg);
    let op_a = v.ir.fp_abs_neg(src_a, abs_a, negate_a);
    let op_b = v.ir.fp_abs_neg(src_b, abs_b, negate_b);

    let mut max = v.ir.fp_max(op_a, op_b, FpControl::default());
    let mut min = v.ir.fp_min(op_a, op_b, FpControl::default());

    if neg_pred {
        std::mem::swap(&mut min, &mut max);
    }
    let result = v.ir.select(pred, min, max);
    v.set_d(dest_reg, result);
}

fn dmul<E: Environment + ?Sized>(v: &mut TranslatorVisitor<'_, '_, E>, insn: u64, src_b: F64) {
    let dest_reg = Reg::from_u32(bits(insn, 0, 8) as u32);
    let src_a_reg = Reg::from_u32(bits(insn, 8, 8) as u32);
    let fp_rounding = FpRounding::from_u64(bits(insn, 39, 2));
    let cc = bit(insn, 47);
    let neg = bit(insn, 48);

    if cc {
        throw_not_implemented("DMUL CC");
    }

    let raw_a = v.d(src_a_reg);
    let src_a = v.ir.fp_abs_neg(raw_a, false, neg);
    let control = FpControl {
        no_contraction: true,
        rounding: cast_fp_rounding(fp_rounding),
        fmz_mode: IrFmzMode::None,
    };

    let result = v.ir.fp_mul(src_a, src_b, control);
    v.set_d(dest_reg, result);
}

fn dsetp<E: Environment + ?Sized>(v: &mut TranslatorVisitor<'_, '_, E>, insn: u64, src_b: F64) {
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
    let compare_op = FPCompareOp::from_u64(bits(insn, 48, 4));

    let src_a = v.d(src_a_reg);
    let op_a = v.ir.fp_abs_neg(src_a, abs_a, negate_a);
    let op_b = v.ir.fp_abs_neg(src_b, abs_b, negate_b);

    let comparison =
        floating_point_compare(&mut v.ir, op_a, op_b, compare_op, FpControl::default());
    let bop_pred = v.ir.get_pred(bop_pred_reg, neg_bop_pred);
    let result_a = predicate_combine(&mut v.ir, comparison, bop_pred, bop);
    let not_comparison = v.ir.logical_not(comparison);
    let result_b = predicate_combine(&mut v.ir, not_comparison, bop_pred, bop);
    v.ir.set_pred(dest_pred_a, result_a);
    v.ir.set_pred(dest_pred_b, result_b);
}

#[allow(non_snake_case)]
impl<'a, 'b, E: Environment + ?Sized> TranslatorVisitor<'a, 'b, E> {
    pub fn DADD_reg(&mut self, insn: u64) {
        let src_b = self.get_double_reg20(insn);
        dadd(self, insn, src_b);
    }

    pub fn DADD_cbuf(&mut self, insn: u64) {
        let src_b = self.get_double_cbuf(insn);
        dadd(self, insn, src_b);
    }

    pub fn DADD_imm(&mut self, insn: u64) {
        let src_b = self.get_double_imm20(insn);
        dadd(self, insn, src_b);
    }

    pub fn DSET_reg(&mut self, insn: u64) {
        let src_b = self.get_double_reg20(insn);
        dset(self, insn, src_b);
    }

    pub fn DSET_cbuf(&mut self, insn: u64) {
        let src_b = self.get_double_cbuf(insn);
        dset(self, insn, src_b);
    }

    pub fn DSET_imm(&mut self, insn: u64) {
        let src_b = self.get_double_imm20(insn);
        dset(self, insn, src_b);
    }

    pub fn DFMA_reg(&mut self, insn: u64) {
        let src_b = self.get_double_reg20(insn);
        let src_c = self.get_double_reg39(insn);
        dfma(self, insn, src_b, src_c);
    }

    pub fn DFMA_cr(&mut self, insn: u64) {
        let src_b = self.get_double_cbuf(insn);
        let src_c = self.get_double_reg39(insn);
        dfma(self, insn, src_b, src_c);
    }

    pub fn DFMA_rc(&mut self, insn: u64) {
        let src_b = self.get_double_reg39(insn);
        let src_c = self.get_double_cbuf(insn);
        dfma(self, insn, src_b, src_c);
    }

    pub fn DFMA_imm(&mut self, insn: u64) {
        let src_b = self.get_double_imm20(insn);
        let src_c = self.get_double_reg39(insn);
        dfma(self, insn, src_b, src_c);
    }

    pub fn DMNMX_reg(&mut self, insn: u64) {
        let src_b = self.get_double_reg20(insn);
        dmnmx(self, insn, src_b);
    }

    pub fn DMNMX_cbuf(&mut self, insn: u64) {
        let src_b = self.get_double_cbuf(insn);
        dmnmx(self, insn, src_b);
    }

    pub fn DMNMX_imm(&mut self, insn: u64) {
        let src_b = self.get_double_imm20(insn);
        dmnmx(self, insn, src_b);
    }

    pub fn DMUL_reg(&mut self, insn: u64) {
        let src_b = self.get_double_reg20(insn);
        dmul(self, insn, src_b);
    }

    pub fn DMUL_cbuf(&mut self, insn: u64) {
        let src_b = self.get_double_cbuf(insn);
        dmul(self, insn, src_b);
    }

    pub fn DMUL_imm(&mut self, insn: u64) {
        let src_b = self.get_double_imm20(insn);
        dmul(self, insn, src_b);
    }

    pub fn DSETP_reg(&mut self, insn: u64) {
        let src_b = self.get_double_reg20(insn);
        dsetp(self, insn, src_b);
    }

    pub fn DSETP_cbuf(&mut self, insn: u64) {
        let src_b = self.get_double_cbuf(insn);
        dsetp(self, insn, src_b);
    }

    pub fn DSETP_imm(&mut self, insn: u64) {
        let src_b = self.get_double_imm20(insn);
        dsetp(self, insn, src_b);
    }
}
