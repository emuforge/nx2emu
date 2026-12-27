//! Maxwell half-precision (`F16x2`) instruction translators:
//! `HADD2`, `HFMA2`, `HMUL2`, `HSET2`, and `HSETP2`.
//!
//! Ported 1:1 from the upstream reference `half_floating_point_add.cpp`,
//! `half_floating_point_fused_multiply_add.cpp`, `half_floating_point_multiply.cpp`,
//! `half_floating_point_set.cpp`, and `half_floating_point_set_predicate.cpp`.

use crate::environment::Environment;
use crate::frontend::ir::{
    FmzMode as IrFmzMode, FpControl, FpRounding as IrFpRounding, Pred, Reg, Type, U32,
};
use crate::frontend::maxwell::translate::common_funcs::{
    floating_point_compare, predicate_combine,
};
use crate::frontend::maxwell::translate::half_floating_point_helper::{
    HalfPrecision, Merge, Swizzle, extract, half_precision_to_fmz_mode, half_result_control,
    merge_result,
};
use crate::frontend::maxwell::translate::{BooleanOp, FPCompareOp, TranslatorVisitor, bit, bits};

#[inline]
const fn decode_half_imm(insn: u64) -> u32 {
    let low = bits(insn, 20, 9);
    let neg_low = bit(insn, 29);
    let high = bits(insn, 30, 9);
    let neg_high = bit(insn, 56);
    ((low << 6)
        | (if neg_low { 1u64 << 15 } else { 0 })
        | (high << 22)
        | (if neg_high { 1u64 << 31 } else { 0 })) as u32
}

// ---- HADD2 ----

fn hadd2_impl<E: Environment + ?Sized>(
    v: &mut TranslatorVisitor<'_, '_, E>,
    insn: u64,
    merge: Merge,
    ftz: bool,
    sat: bool,
    abs_a: bool,
    neg_a: bool,
    swizzle_a: Swizzle,
    abs_b: bool,
    neg_b: bool,
    swizzle_b: Swizzle,
    src_b: U32,
) {
    let dest_reg = Reg::from_u32(bits(insn, 0, 8) as u32);
    let src_a_reg = Reg::from_u32(bits(insn, 8, 8) as u32);

    let src_a_val = v.x(src_a_reg);
    let (mut lhs_a, mut rhs_a) = extract(&mut v.ir, src_a_val, swizzle_a);
    let (mut lhs_b, mut rhs_b) = extract(&mut v.ir, src_b, swizzle_b);
    let ty_a = lhs_a.ty(v.ir.arena);
    let ty_b = lhs_b.ty(v.ir.arena);
    let promotion = ty_a != ty_b;
    if promotion {
        if ty_a == Type::F16 {
            lhs_a = v.ir.fp_convert(32, lhs_a, FpControl::default());
            rhs_a = v.ir.fp_convert(32, rhs_a, FpControl::default());
        }
        if ty_b == Type::F16 {
            lhs_b = v.ir.fp_convert(32, lhs_b, FpControl::default());
            rhs_b = v.ir.fp_convert(32, rhs_b, FpControl::default());
        }
    }

    lhs_a = v.ir.fp_abs_neg(lhs_a, abs_a, neg_a);
    rhs_a = v.ir.fp_abs_neg(rhs_a, abs_a, neg_a);

    lhs_b = v.ir.fp_abs_neg(lhs_b, abs_b, neg_b);
    rhs_b = v.ir.fp_abs_neg(rhs_b, abs_b, neg_b);

    let fp_control = FpControl {
        no_contraction: true,
        rounding: IrFpRounding::DontCare,
        fmz_mode: if ftz { IrFmzMode::FTZ } else { IrFmzMode::None },
    };
    let mut lhs = v.ir.fp_add(lhs_a, lhs_b, fp_control);
    let mut rhs = v.ir.fp_add(rhs_a, rhs_b, fp_control);
    if sat {
        lhs = v.ir.fp_saturate(lhs);
        rhs = v.ir.fp_saturate(rhs);
    }
    if promotion {
        let control = half_result_control(v.env);
        lhs = v.ir.fp_convert(16, lhs, control);
        rhs = v.ir.fp_convert(16, rhs, control);
    }
    let merged = merge_result(&mut v.ir, dest_reg, lhs, rhs, merge);
    v.set_x(dest_reg, merged);
}

fn hadd2<E: Environment + ?Sized>(
    v: &mut TranslatorVisitor<'_, '_, E>,
    insn: u64,
    sat: bool,
    abs_b: bool,
    neg_b: bool,
    swizzle_b: Swizzle,
    src_b: U32,
) {
    let ftz = bit(insn, 39);
    let neg_a = bit(insn, 43);
    let abs_a = bit(insn, 44);
    let swizzle_a = Swizzle::from_u64(bits(insn, 47, 2));
    let merge = Merge::from_u64(bits(insn, 49, 2));

    hadd2_impl(v, insn, merge, ftz, sat, abs_a, neg_a, swizzle_a, abs_b, neg_b, swizzle_b, src_b);
}

// ---- HFMA2 ----

fn hfma2_impl<E: Environment + ?Sized>(
    v: &mut TranslatorVisitor<'_, '_, E>,
    insn: u64,
    merge: Merge,
    swizzle_a: Swizzle,
    neg_b: bool,
    neg_c: bool,
    swizzle_b: Swizzle,
    swizzle_c: Swizzle,
    src_b: U32,
    src_c: U32,
    sat: bool,
    precision: HalfPrecision,
) {
    let dest_reg = Reg::from_u32(bits(insn, 0, 8) as u32);
    let src_a_reg = Reg::from_u32(bits(insn, 8, 8) as u32);

    let src_a_val = v.x(src_a_reg);
    let (mut lhs_a, mut rhs_a) = extract(&mut v.ir, src_a_val, swizzle_a);
    let (mut lhs_b, mut rhs_b) = extract(&mut v.ir, src_b, swizzle_b);
    let (mut lhs_c, mut rhs_c) = extract(&mut v.ir, src_c, swizzle_c);

    let ty_a = lhs_a.ty(v.ir.arena);
    let ty_b = lhs_b.ty(v.ir.arena);
    let ty_c = lhs_c.ty(v.ir.arena);
    let promotion = ty_a != ty_b || ty_a != ty_c;
    if promotion {
        if ty_a == Type::F16 {
            lhs_a = v.ir.fp_convert(32, lhs_a, FpControl::default());
            rhs_a = v.ir.fp_convert(32, rhs_a, FpControl::default());
        }
        if ty_b == Type::F16 {
            lhs_b = v.ir.fp_convert(32, lhs_b, FpControl::default());
            rhs_b = v.ir.fp_convert(32, rhs_b, FpControl::default());
        }
        if ty_c == Type::F16 {
            lhs_c = v.ir.fp_convert(32, lhs_c, FpControl::default());
            rhs_c = v.ir.fp_convert(32, rhs_c, FpControl::default());
        }
    }

    lhs_b = v.ir.fp_abs_neg(lhs_b, false, neg_b);
    rhs_b = v.ir.fp_abs_neg(rhs_b, false, neg_b);

    lhs_c = v.ir.fp_abs_neg(lhs_c, false, neg_c);
    rhs_c = v.ir.fp_abs_neg(rhs_c, false, neg_c);

    let fp_control = FpControl {
        no_contraction: true,
        rounding: IrFpRounding::DontCare,
        fmz_mode: half_precision_to_fmz_mode(precision),
    };
    let mut lhs = v.ir.fp_fma(lhs_a, lhs_b, lhs_c, fp_control);
    let mut rhs = v.ir.fp_fma(rhs_a, rhs_b, rhs_c, fp_control);
    if precision == HalfPrecision::FMZ && !sat {
        // Do not implement FMZ if SAT is enabled, as it does the logic for us.
        // On D3D9 mode, anything * 0 is zero, even NaN and infinity.
        let is_f16 = lhs_a.ty(v.ir.arena) == Type::F16;
        let zero = if is_f16 {
            let z = v.ir.imm32_f32(0.0);
            v.ir.fp_convert(16, z, FpControl::default())
        } else {
            v.ir.imm32_f32(0.0)
        };
        let lhs_zero_a = v.ir.fp_equal(lhs_a, zero, FpControl::default(), true);
        let lhs_zero_b = v.ir.fp_equal(lhs_b, zero, FpControl::default(), true);
        let lhs_any_zero = v.ir.logical_or(lhs_zero_a, lhs_zero_b);
        lhs = v.ir.select(lhs_any_zero, lhs_c, lhs);

        let rhs_zero_a = v.ir.fp_equal(rhs_a, zero, FpControl::default(), true);
        let rhs_zero_b = v.ir.fp_equal(rhs_b, zero, FpControl::default(), true);
        let rhs_any_zero = v.ir.logical_or(rhs_zero_a, rhs_zero_b);
        rhs = v.ir.select(rhs_any_zero, rhs_c, rhs);
    }
    if sat {
        lhs = v.ir.fp_saturate(lhs);
        rhs = v.ir.fp_saturate(rhs);
    }
    if promotion {
        let control = half_result_control(v.env);
        lhs = v.ir.fp_convert(16, lhs, control);
        rhs = v.ir.fp_convert(16, rhs, control);
    }
    let merged = merge_result(&mut v.ir, dest_reg, lhs, rhs, merge);
    v.set_x(dest_reg, merged);
}

fn hfma2<E: Environment + ?Sized>(
    v: &mut TranslatorVisitor<'_, '_, E>,
    insn: u64,
    neg_b: bool,
    neg_c: bool,
    swizzle_b: Swizzle,
    swizzle_c: Swizzle,
    src_b: U32,
    src_c: U32,
    sat: bool,
    precision: HalfPrecision,
) {
    let swizzle_a = Swizzle::from_u64(bits(insn, 47, 2));
    let merge = Merge::from_u64(bits(insn, 49, 2));

    hfma2_impl(
        v, insn, merge, swizzle_a, neg_b, neg_c, swizzle_b, swizzle_c, src_b, src_c, sat, precision,
    );
}

// ---- HMUL2 ----

fn hmul2_impl<E: Environment + ?Sized>(
    v: &mut TranslatorVisitor<'_, '_, E>,
    insn: u64,
    merge: Merge,
    sat: bool,
    abs_a: bool,
    neg_a: bool,
    swizzle_a: Swizzle,
    abs_b: bool,
    neg_b: bool,
    swizzle_b: Swizzle,
    src_b: U32,
    precision: HalfPrecision,
) {
    let dest_reg = Reg::from_u32(bits(insn, 0, 8) as u32);
    let src_a_reg = Reg::from_u32(bits(insn, 8, 8) as u32);

    let src_a_val = v.x(src_a_reg);
    let (mut lhs_a, mut rhs_a) = extract(&mut v.ir, src_a_val, swizzle_a);
    let (mut lhs_b, mut rhs_b) = extract(&mut v.ir, src_b, swizzle_b);
    let ty_a = lhs_a.ty(v.ir.arena);
    let ty_b = lhs_b.ty(v.ir.arena);
    let promotion = ty_a != ty_b;
    if promotion {
        if ty_a == Type::F16 {
            lhs_a = v.ir.fp_convert(32, lhs_a, FpControl::default());
            rhs_a = v.ir.fp_convert(32, rhs_a, FpControl::default());
        }
        if ty_b == Type::F16 {
            lhs_b = v.ir.fp_convert(32, lhs_b, FpControl::default());
            rhs_b = v.ir.fp_convert(32, rhs_b, FpControl::default());
        }
    }

    lhs_a = v.ir.fp_abs_neg(lhs_a, abs_a, neg_a);
    rhs_a = v.ir.fp_abs_neg(rhs_a, abs_a, neg_a);

    lhs_b = v.ir.fp_abs_neg(lhs_b, abs_b, neg_b);
    rhs_b = v.ir.fp_abs_neg(rhs_b, abs_b, neg_b);

    let fp_control = FpControl {
        no_contraction: true,
        rounding: IrFpRounding::DontCare,
        fmz_mode: half_precision_to_fmz_mode(precision),
    };
    let mut lhs = v.ir.fp_mul(lhs_a, lhs_b, fp_control);
    let mut rhs = v.ir.fp_mul(rhs_a, rhs_b, fp_control);
    if precision == HalfPrecision::FMZ && !sat {
        // Do not implement FMZ if SAT is enabled, as it does the logic for us.
        // On D3D9 mode, anything * 0 is zero, even NaN and infinity.
        let is_f16 = lhs_a.ty(v.ir.arena) == Type::F16;
        let zero = if is_f16 {
            let z = v.ir.imm32_f32(0.0);
            v.ir.fp_convert(16, z, FpControl::default())
        } else {
            v.ir.imm32_f32(0.0)
        };
        let lhs_zero_a = v.ir.fp_equal(lhs_a, zero, FpControl::default(), true);
        let lhs_zero_b = v.ir.fp_equal(lhs_b, zero, FpControl::default(), true);
        let lhs_any_zero = v.ir.logical_or(lhs_zero_a, lhs_zero_b);
        lhs = v.ir.select(lhs_any_zero, zero, lhs);

        let rhs_zero_a = v.ir.fp_equal(rhs_a, zero, FpControl::default(), true);
        let rhs_zero_b = v.ir.fp_equal(rhs_b, zero, FpControl::default(), true);
        let rhs_any_zero = v.ir.logical_or(rhs_zero_a, rhs_zero_b);
        rhs = v.ir.select(rhs_any_zero, zero, rhs);
    }
    if sat {
        lhs = v.ir.fp_saturate(lhs);
        rhs = v.ir.fp_saturate(rhs);
    }
    if promotion {
        let control = half_result_control(v.env);
        lhs = v.ir.fp_convert(16, lhs, control);
        rhs = v.ir.fp_convert(16, rhs, control);
    }
    let merged = merge_result(&mut v.ir, dest_reg, lhs, rhs, merge);
    v.set_x(dest_reg, merged);
}

fn hmul2<E: Environment + ?Sized>(
    v: &mut TranslatorVisitor<'_, '_, E>,
    insn: u64,
    sat: bool,
    abs_a: bool,
    neg_a: bool,
    abs_b: bool,
    neg_b: bool,
    swizzle_b: Swizzle,
    src_b: U32,
) {
    let precision = HalfPrecision::from_u64(bits(insn, 39, 2));
    let swizzle_a = Swizzle::from_u64(bits(insn, 47, 2));
    let merge = Merge::from_u64(bits(insn, 49, 2));

    hmul2_impl(
        v, insn, merge, sat, abs_a, neg_a, swizzle_a, abs_b, neg_b, swizzle_b, src_b, precision,
    );
}

// ---- HSET2 ----

fn hset2<E: Environment + ?Sized>(
    v: &mut TranslatorVisitor<'_, '_, E>,
    insn: u64,
    src_b: U32,
    bf: bool,
    ftz: bool,
    neg_b: bool,
    abs_b: bool,
    compare_op: FPCompareOp,
    swizzle_b: Swizzle,
) {
    let dest_reg = Reg::from_u32(bits(insn, 0, 8) as u32);
    let src_a_reg = Reg::from_u32(bits(insn, 8, 8) as u32);
    let pred_reg = Pred::from_u32(bits(insn, 39, 3) as u32);
    let neg_pred = bit(insn, 42);
    let neg_a = bit(insn, 43);
    let abs_a = bit(insn, 44);
    let bop = BooleanOp::from_u64(bits(insn, 45, 2));
    let swizzle_a = Swizzle::from_u64(bits(insn, 47, 2));

    let src_a_val = v.x(src_a_reg);
    let (mut lhs_a, mut rhs_a) = extract(&mut v.ir, src_a_val, swizzle_a);
    let (mut lhs_b, mut rhs_b) = extract(&mut v.ir, src_b, swizzle_b);

    let ty_a = lhs_a.ty(v.ir.arena);
    let ty_b = lhs_b.ty(v.ir.arena);
    if ty_a != ty_b {
        if ty_a == Type::F16 {
            lhs_a = v.ir.fp_convert(32, lhs_a, FpControl::default());
            rhs_a = v.ir.fp_convert(32, rhs_a, FpControl::default());
        }
        if ty_b == Type::F16 {
            lhs_b = v.ir.fp_convert(32, lhs_b, FpControl::default());
            rhs_b = v.ir.fp_convert(32, rhs_b, FpControl::default());
        }
    }

    lhs_a = v.ir.fp_abs_neg(lhs_a, abs_a, neg_a);
    rhs_a = v.ir.fp_abs_neg(rhs_a, abs_a, neg_a);

    lhs_b = v.ir.fp_abs_neg(lhs_b, abs_b, neg_b);
    rhs_b = v.ir.fp_abs_neg(rhs_b, abs_b, neg_b);

    let control = FpControl {
        no_contraction: false,
        rounding: IrFpRounding::DontCare,
        fmz_mode: if ftz { IrFmzMode::FTZ } else { IrFmzMode::None },
    };

    let mut pred = v.ir.get_pred(pred_reg, false);
    if neg_pred {
        pred = v.ir.logical_not(pred);
    }
    let cmp_result_lhs = floating_point_compare(&mut v.ir, lhs_a, lhs_b, compare_op, control);
    let cmp_result_rhs = floating_point_compare(&mut v.ir, rhs_a, rhs_b, compare_op, control);
    let bop_result_lhs = predicate_combine(&mut v.ir, cmp_result_lhs, pred, bop);
    let bop_result_rhs = predicate_combine(&mut v.ir, cmp_result_rhs, pred, bop);

    let true_value: u32 = if bf { 0x3c00 } else { 0xffff };
    let true_val_lhs = v.ir.imm32(true_value);
    let true_val_rhs = v.ir.imm32(true_value << 16);
    let fail_result = v.ir.imm32(0);
    let result_lhs = v.ir.select(bop_result_lhs, true_val_lhs, fail_result);
    let result_rhs = v.ir.select(bop_result_rhs, true_val_rhs, fail_result);

    let combined = v.ir.bitwise_or(result_lhs, result_rhs);
    v.set_x(dest_reg, combined);
}

// ---- HSETP2 ----

fn hsetp2<E: Environment + ?Sized>(
    v: &mut TranslatorVisitor<'_, '_, E>,
    insn: u64,
    src_b: U32,
    neg_b: bool,
    abs_b: bool,
    swizzle_b: Swizzle,
    compare_op: FPCompareOp,
    h_and: bool,
) {
    let dest_pred_b = Pred::from_u32(bits(insn, 0, 3) as u32);
    let dest_pred_a = Pred::from_u32(bits(insn, 3, 3) as u32);
    let ftz = bit(insn, 6);
    let src_a_reg = Reg::from_u32(bits(insn, 8, 8) as u32);
    let pred_reg = Pred::from_u32(bits(insn, 39, 3) as u32);
    let neg_pred = bit(insn, 42);
    let neg_a = bit(insn, 43);
    let abs_a = bit(insn, 44);
    let bop = BooleanOp::from_u64(bits(insn, 45, 2));
    let swizzle_a = Swizzle::from_u64(bits(insn, 47, 2));

    let src_a_val = v.x(src_a_reg);
    let (mut lhs_a, mut rhs_a) = extract(&mut v.ir, src_a_val, swizzle_a);
    let (mut lhs_b, mut rhs_b) = extract(&mut v.ir, src_b, swizzle_b);

    let ty_a = lhs_a.ty(v.ir.arena);
    let ty_b = lhs_b.ty(v.ir.arena);
    if ty_a != ty_b {
        if ty_a == Type::F16 {
            lhs_a = v.ir.fp_convert(32, lhs_a, FpControl::default());
            rhs_a = v.ir.fp_convert(32, rhs_a, FpControl::default());
        }
        if ty_b == Type::F16 {
            lhs_b = v.ir.fp_convert(32, lhs_b, FpControl::default());
            rhs_b = v.ir.fp_convert(32, rhs_b, FpControl::default());
        }
    }

    lhs_a = v.ir.fp_abs_neg(lhs_a, abs_a, neg_a);
    rhs_a = v.ir.fp_abs_neg(rhs_a, abs_a, neg_a);

    lhs_b = v.ir.fp_abs_neg(lhs_b, abs_b, neg_b);
    rhs_b = v.ir.fp_abs_neg(rhs_b, abs_b, neg_b);

    let control = FpControl {
        no_contraction: false,
        rounding: IrFpRounding::DontCare,
        fmz_mode: if ftz { IrFmzMode::FTZ } else { IrFmzMode::None },
    };

    let mut pred = v.ir.get_pred(pred_reg, false);
    if neg_pred {
        pred = v.ir.logical_not(pred);
    }
    let cmp_result_lhs = floating_point_compare(&mut v.ir, lhs_a, lhs_b, compare_op, control);
    let cmp_result_rhs = floating_point_compare(&mut v.ir, rhs_a, rhs_b, compare_op, control);
    let bop_result_lhs = predicate_combine(&mut v.ir, cmp_result_lhs, pred, bop);
    let bop_result_rhs = predicate_combine(&mut v.ir, cmp_result_rhs, pred, bop);

    if h_and {
        let result = v.ir.logical_and(bop_result_lhs, bop_result_rhs);
        let not_result = v.ir.logical_not(result);
        v.ir.set_pred(dest_pred_a, result);
        v.ir.set_pred(dest_pred_b, not_result);
    } else {
        v.ir.set_pred(dest_pred_a, bop_result_lhs);
        v.ir.set_pred(dest_pred_b, bop_result_rhs);
    }
}

#[allow(non_snake_case)]
impl<'a, 'b, E: Environment + ?Sized> TranslatorVisitor<'a, 'b, E> {
    pub fn HADD2_reg(&mut self, insn: u64) {
        let swizzle_b = Swizzle::from_u64(bits(insn, 28, 2));
        let abs_b = bit(insn, 30);
        let neg_b = bit(insn, 31);
        let sat = bit(insn, 32);
        let src_b = self.get_reg20(insn);

        hadd2(self, insn, sat, abs_b, neg_b, swizzle_b, src_b);
    }

    pub fn HADD2_cbuf(&mut self, insn: u64) {
        let sat = bit(insn, 52);
        let abs_b = bit(insn, 54);
        let neg_b = bit(insn, 56);
        let src_b = self.get_cbuf(insn);

        hadd2(self, insn, sat, abs_b, neg_b, Swizzle::F32, src_b);
    }

    pub fn HADD2_imm(&mut self, insn: u64) {
        let sat = bit(insn, 52);
        let imm = self.ir.imm32(decode_half_imm(insn));

        hadd2(self, insn, sat, false, false, Swizzle::H1_H0, imm);
    }

    pub fn HADD2_32I(&mut self, insn: u64) {
        let imm = self.ir.imm32(bits(insn, 20, 32) as u32);
        let sat = bit(insn, 52);
        let swizzle_a = Swizzle::from_u64(bits(insn, 53, 2));
        let ftz = bit(insn, 55);
        let neg_a = bit(insn, 56);

        hadd2_impl(
            self,
            insn,
            Merge::H1_H0,
            ftz,
            sat,
            false,
            neg_a,
            swizzle_a,
            false,
            false,
            Swizzle::H1_H0,
            imm,
        );
    }

    pub fn HFMA2_reg(&mut self, insn: u64) {
        let swizzle_b = Swizzle::from_u64(bits(insn, 28, 2));
        let neg_c = bit(insn, 30);
        let neg_b = bit(insn, 31);
        let saturate = bit(insn, 32);
        let swizzle_c = Swizzle::from_u64(bits(insn, 35, 2));
        let precision = HalfPrecision::from_u64(bits(insn, 37, 2));

        let src_b = self.get_reg20(insn);
        let src_c = self.get_reg39(insn);
        hfma2(self, insn, neg_b, neg_c, swizzle_b, swizzle_c, src_b, src_c, saturate, precision);
    }

    pub fn HFMA2_rc(&mut self, insn: u64) {
        let neg_c = bit(insn, 51);
        let saturate = bit(insn, 52);
        let swizzle_b = Swizzle::from_u64(bits(insn, 53, 2));
        let neg_b = bit(insn, 56);
        let precision = HalfPrecision::from_u64(bits(insn, 57, 2));

        let src_b = self.get_reg39(insn);
        let src_c = self.get_cbuf(insn);
        hfma2(self, insn, neg_b, neg_c, swizzle_b, Swizzle::F32, src_b, src_c, saturate, precision);
    }

    pub fn HFMA2_cr(&mut self, insn: u64) {
        let neg_c = bit(insn, 51);
        let saturate = bit(insn, 52);
        let swizzle_c = Swizzle::from_u64(bits(insn, 53, 2));
        let neg_b = bit(insn, 56);
        let precision = HalfPrecision::from_u64(bits(insn, 57, 2));

        let src_b = self.get_cbuf(insn);
        let src_c = self.get_reg39(insn);
        hfma2(self, insn, neg_b, neg_c, Swizzle::F32, swizzle_c, src_b, src_c, saturate, precision);
    }

    pub fn HFMA2_imm(&mut self, insn: u64) {
        let neg_c = bit(insn, 51);
        let saturate = bit(insn, 52);
        let swizzle_c = Swizzle::from_u64(bits(insn, 53, 2));
        let precision = HalfPrecision::from_u64(bits(insn, 57, 2));

        let src_b = self.ir.imm32(decode_half_imm(insn));
        let src_c = self.get_reg39(insn);
        hfma2(
            self,
            insn,
            false,
            neg_c,
            Swizzle::H1_H0,
            swizzle_c,
            src_b,
            src_c,
            saturate,
            precision,
        );
    }

    pub fn HFMA2_32I(&mut self, insn: u64) {
        let src_c_reg = Reg::from_u32(bits(insn, 0, 8) as u32);
        let imm = self.ir.imm32(bits(insn, 20, 32) as u32);
        let neg_c = bit(insn, 52);
        let swizzle_a = Swizzle::from_u64(bits(insn, 53, 2));
        let precision = HalfPrecision::from_u64(bits(insn, 55, 2));

        let src_c = self.x(src_c_reg);
        hfma2_impl(
            self,
            insn,
            Merge::H1_H0,
            swizzle_a,
            false,
            neg_c,
            Swizzle::H1_H0,
            Swizzle::H1_H0,
            imm,
            src_c,
            false,
            precision,
        );
    }

    pub fn HMUL2_reg(&mut self, insn: u64) {
        let swizzle_b = Swizzle::from_u64(bits(insn, 28, 2));
        let abs_b = bit(insn, 30);
        let neg_b = bit(insn, 31);
        let sat = bit(insn, 32);
        let abs_a = bit(insn, 44);
        let src_b = self.get_reg20(insn);

        hmul2(self, insn, sat, abs_a, false, abs_b, neg_b, swizzle_b, src_b);
    }

    pub fn HMUL2_cbuf(&mut self, insn: u64) {
        let neg_a = bit(insn, 43);
        let abs_a = bit(insn, 44);
        let sat = bit(insn, 52);
        let abs_b = bit(insn, 54);
        let src_b = self.get_cbuf(insn);

        hmul2(self, insn, sat, abs_a, neg_a, abs_b, false, Swizzle::F32, src_b);
    }

    pub fn HMUL2_imm(&mut self, insn: u64) {
        let neg_a = bit(insn, 43);
        let abs_a = bit(insn, 44);
        let sat = bit(insn, 52);
        let imm = self.ir.imm32(decode_half_imm(insn));

        hmul2(self, insn, sat, abs_a, neg_a, false, false, Swizzle::H1_H0, imm);
    }

    pub fn HMUL2_32I(&mut self, insn: u64) {
        let imm = self.ir.imm32(bits(insn, 20, 32) as u32);
        let sat = bit(insn, 52);
        let swizzle_a = Swizzle::from_u64(bits(insn, 53, 2));
        let precision = HalfPrecision::from_u64(bits(insn, 55, 2));

        hmul2_impl(
            self,
            insn,
            Merge::H1_H0,
            sat,
            false,
            false,
            swizzle_a,
            false,
            false,
            Swizzle::H1_H0,
            imm,
            precision,
        );
    }

    pub fn HSET2_reg(&mut self, insn: u64) {
        let swizzle_b = Swizzle::from_u64(bits(insn, 28, 2));
        let abs_b = bit(insn, 30);
        let neg_b = bit(insn, 31);
        let compare_op = FPCompareOp::from_u64(bits(insn, 35, 4));
        let bf = bit(insn, 49);
        let ftz = bit(insn, 50);
        let src_b = self.get_reg20(insn);

        hset2(self, insn, src_b, bf, ftz, neg_b, abs_b, compare_op, swizzle_b);
    }

    pub fn HSET2_cbuf(&mut self, insn: u64) {
        let compare_op = FPCompareOp::from_u64(bits(insn, 49, 4));
        let bf = bit(insn, 53);
        let ftz = bit(insn, 54);
        let neg_b = bit(insn, 56);
        let src_b = self.get_cbuf(insn);

        hset2(self, insn, src_b, bf, ftz, neg_b, false, compare_op, Swizzle::F32);
    }

    pub fn HSET2_imm(&mut self, insn: u64) {
        let compare_op = FPCompareOp::from_u64(bits(insn, 49, 4));
        let bf = bit(insn, 53);
        let ftz = bit(insn, 54);
        let imm = self.ir.imm32(decode_half_imm(insn));

        hset2(self, insn, imm, bf, ftz, false, false, compare_op, Swizzle::H1_H0);
    }

    pub fn HSETP2_reg(&mut self, insn: u64) {
        let swizzle_b = Swizzle::from_u64(bits(insn, 28, 2));
        let abs_b = bit(insn, 30);
        let neg_b = bit(insn, 31);
        let compare_op = FPCompareOp::from_u64(bits(insn, 35, 4));
        let h_and = bit(insn, 49);
        let src_b = self.get_reg20(insn);

        hsetp2(self, insn, src_b, neg_b, abs_b, swizzle_b, compare_op, h_and);
    }

    pub fn HSETP2_cbuf(&mut self, insn: u64) {
        let compare_op = FPCompareOp::from_u64(bits(insn, 49, 4));
        let h_and = bit(insn, 53);
        let abs_b = bit(insn, 54);
        let neg_b = bit(insn, 56);
        let src_b = self.get_cbuf(insn);

        hsetp2(self, insn, src_b, neg_b, abs_b, Swizzle::F32, compare_op, h_and);
    }

    pub fn HSETP2_imm(&mut self, insn: u64) {
        let compare_op = FPCompareOp::from_u64(bits(insn, 49, 4));
        let h_and = bit(insn, 53);
        // Bit 54 is decoded as ftz in the upstream reference's HSETP2_imm union, while hsetp2 reads bit 6.
        let _ftz = bit(insn, 54);
        let imm = self.ir.imm32(decode_half_imm(insn));

        hsetp2(self, insn, imm, false, false, Swizzle::H1_H0, compare_op, h_and);
    }
}
