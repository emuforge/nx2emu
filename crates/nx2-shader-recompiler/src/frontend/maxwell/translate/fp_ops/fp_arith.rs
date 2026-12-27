//! Maxwell single-precision (`F32`) arithmetic and special-function instruction translators:
//! `FADD`, `FFMA`, `FMUL`, `FMNMX`, `MUFU`, `RRO`, and `FSWZADD`.
//!
//! Ported 1:1 from the upstream reference `floating_point_add.cpp`, `floating_point_fused_multiply_add.cpp`,
//! `floating_point_min_max.cpp`, `floating_point_multi_function.cpp`,
//! `floating_point_multiply.cpp`, `floating_point_range_reduction.cpp`,
//! and `floating_point_swizzled_add.cpp`.

use crate::environment::Environment;
use crate::exception::throw_not_implemented;
use crate::frontend::ir::{
    F32, FmzMode as IrFmzMode, FpControl, FpRounding as IrFpRounding, Pred, Reg,
};
use crate::frontend::maxwell::translate::common_encoding::{
    FmzMode, FpRounding, cast_fmz_mode, cast_fp_rounding,
};
use crate::frontend::maxwell::translate::{TranslatorVisitor, bit, bits};

fn fadd_impl<E: Environment + ?Sized>(
    v: &mut TranslatorVisitor<'_, '_, E>,
    insn: u64,
    sat: bool,
    cc: bool,
    ftz: bool,
    fp_rounding: FpRounding,
    src_b: F32,
    abs_a: bool,
    neg_a: bool,
    abs_b: bool,
    neg_b: bool,
) {
    let dest_reg = Reg::from_u32(bits(insn, 0, 8) as u32);
    let src_a_reg = Reg::from_u32(bits(insn, 8, 8) as u32);

    if cc {
        throw_not_implemented("FADD CC");
    }

    let raw_a = v.f(src_a_reg);
    let op_a = v.ir.fp_abs_neg(raw_a, abs_a, neg_a);
    let op_b = v.ir.fp_abs_neg(src_b, abs_b, neg_b);
    let control = FpControl {
        no_contraction: true,
        rounding: cast_fp_rounding(fp_rounding),
        fmz_mode: if ftz { IrFmzMode::FTZ } else { IrFmzMode::None },
    };
    let mut value = v.ir.fp_add(op_a, op_b, control);
    if sat {
        value = v.ir.fp_saturate(value);
    }
    v.set_f(dest_reg, value);
}

fn fadd<E: Environment + ?Sized>(v: &mut TranslatorVisitor<'_, '_, E>, insn: u64, src_b: F32) {
    let fp_rounding = FpRounding::from_u64(bits(insn, 39, 2));
    let ftz = bit(insn, 44);
    let neg_b = bit(insn, 45);
    let abs_a = bit(insn, 46);
    let cc = bit(insn, 47);
    let neg_a = bit(insn, 48);
    let abs_b = bit(insn, 49);
    let sat = bit(insn, 50);

    fadd_impl(v, insn, sat, cc, ftz, fp_rounding, src_b, abs_a, neg_a, abs_b, neg_b);
}

fn ffma_impl<E: Environment + ?Sized>(
    v: &mut TranslatorVisitor<'_, '_, E>,
    insn: u64,
    src_b: F32,
    src_c: F32,
    neg_a: bool,
    neg_b: bool,
    neg_c: bool,
    sat: bool,
    cc: bool,
    fmz_mode: FmzMode,
    fp_rounding: FpRounding,
) {
    let dest_reg = Reg::from_u32(bits(insn, 0, 8) as u32);
    let src_a_reg = Reg::from_u32(bits(insn, 8, 8) as u32);

    if cc {
        throw_not_implemented("FFMA CC");
    }

    let raw_a = v.f(src_a_reg);
    let op_a = v.ir.fp_abs_neg(raw_a, false, neg_a);
    let op_b = v.ir.fp_abs_neg(src_b, false, neg_b);
    let op_c = v.ir.fp_abs_neg(src_c, false, neg_c);
    let fp_control = FpControl {
        no_contraction: true,
        rounding: cast_fp_rounding(fp_rounding),
        fmz_mode: cast_fmz_mode(fmz_mode),
    };
    let mut value = v.ir.fp_fma(op_a, op_b, op_c, fp_control);
    if fmz_mode == FmzMode::FMZ && !sat {
        // Do not implement FMZ if SAT is enabled, as it does the logic for us.
        // On D3D9 mode, anything * 0 is zero, even NaN and infinity.
        let zero = v.ir.imm32_f32(0.0);
        let zero_a = v.ir.fp_equal(op_a, zero, FpControl::default(), true);
        let zero_b = v.ir.fp_equal(op_b, zero, FpControl::default(), true);
        let any_zero = v.ir.logical_or(zero_a, zero_b);
        value = v.ir.select(any_zero, op_c, value);
    }
    if sat {
        value = v.ir.fp_saturate(value);
    }
    v.set_f(dest_reg, value);
}

fn ffma<E: Environment + ?Sized>(
    v: &mut TranslatorVisitor<'_, '_, E>,
    insn: u64,
    src_b: F32,
    src_c: F32,
) {
    let cc = bit(insn, 47);
    let neg_b = bit(insn, 48);
    let neg_c = bit(insn, 49);
    let sat = bit(insn, 50);
    let fp_rounding = FpRounding::from_u64(bits(insn, 51, 2));
    let fmz_mode = FmzMode::from_u64(bits(insn, 53, 2));

    ffma_impl(v, insn, src_b, src_c, false, neg_b, neg_c, sat, cc, fmz_mode, fp_rounding);
}

fn fmnmx<E: Environment + ?Sized>(v: &mut TranslatorVisitor<'_, '_, E>, insn: u64, src_b: F32) {
    let dest_reg = Reg::from_u32(bits(insn, 0, 8) as u32);
    let src_a_reg = Reg::from_u32(bits(insn, 8, 8) as u32);
    let pred_reg = Pred::from_u32(bits(insn, 39, 3) as u32);
    let neg_pred = bit(insn, 42);
    let ftz = bit(insn, 44);
    let negate_b = bit(insn, 45);
    let abs_a = bit(insn, 46);
    let cc = bit(insn, 47);
    let negate_a = bit(insn, 48);
    let abs_b = bit(insn, 49);

    if cc {
        throw_not_implemented("FMNMX CC");
    }

    let pred = v.ir.get_pred(pred_reg, false);
    let src_a = v.f(src_a_reg);
    let op_a = v.ir.fp_abs_neg(src_a, abs_a, negate_a);
    let op_b = v.ir.fp_abs_neg(src_b, abs_b, negate_b);

    let control = FpControl {
        no_contraction: false,
        rounding: IrFpRounding::DontCare,
        fmz_mode: if ftz { IrFmzMode::FTZ } else { IrFmzMode::None },
    };
    let mut max = v.ir.fp_max(op_a, op_b, control);
    let mut min = v.ir.fp_min(op_a, op_b, control);

    if neg_pred {
        std::mem::swap(&mut min, &mut max);
    }

    let result = v.ir.select(pred, min, max);
    v.set_f(dest_reg, result);
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u64)]
enum Scale {
    None = 0,
    D2 = 1,
    D4 = 2,
    D8 = 3,
    M8 = 4,
    M4 = 5,
    M2 = 6,
    InvalidScale37 = 7,
}

impl Scale {
    const fn from_u64(raw: u64) -> Self {
        match raw & 7 {
            0 => Self::None,
            1 => Self::D2,
            2 => Self::D4,
            3 => Self::D8,
            4 => Self::M8,
            5 => Self::M4,
            6 => Self::M2,
            _ => Self::InvalidScale37,
        }
    }
}

fn scale_factor(scale: Scale) -> f32 {
    match scale {
        Scale::None => 1.0,
        Scale::D2 => 1.0 / 2.0,
        Scale::D4 => 1.0 / 4.0,
        Scale::D8 => 1.0 / 8.0,
        Scale::M8 => 8.0,
        Scale::M4 => 4.0,
        Scale::M2 => 2.0,
        Scale::InvalidScale37 => throw_not_implemented(format!("Invalid FMUL scale {:?}", scale)),
    }
}

fn fmul_impl<E: Environment + ?Sized>(
    v: &mut TranslatorVisitor<'_, '_, E>,
    insn: u64,
    src_b: F32,
    fmz_mode: FmzMode,
    fp_rounding: FpRounding,
    scale: Scale,
    sat: bool,
    cc: bool,
    neg_b: bool,
) {
    let dest_reg = Reg::from_u32(bits(insn, 0, 8) as u32);
    let src_a_reg = Reg::from_u32(bits(insn, 8, 8) as u32);

    if cc {
        throw_not_implemented("FMUL CC");
    }

    let mut op_a = v.f(src_a_reg);
    if scale != Scale::None {
        if fmz_mode != FmzMode::FTZ || fp_rounding != FpRounding::RN {
            throw_not_implemented("FMUL scale with non-FMZ or non-RN modifiers");
        }
        let factor = v.ir.imm32_f32(scale_factor(scale));
        op_a = v.ir.fp_mul(op_a, factor, FpControl::default());
    }
    let op_b = v.ir.fp_abs_neg(src_b, false, neg_b);
    let fp_control = FpControl {
        no_contraction: true,
        rounding: cast_fp_rounding(fp_rounding),
        fmz_mode: cast_fmz_mode(fmz_mode),
    };
    let mut value = v.ir.fp_mul(op_a, op_b, fp_control);
    if fmz_mode == FmzMode::FMZ && !sat {
        // Do not implement FMZ if SAT is enabled, as it does the logic for us.
        // On D3D9 mode, anything * 0 is zero, even NaN and infinity.
        let zero = v.ir.imm32_f32(0.0);
        let zero_a = v.ir.fp_equal(op_a, zero, FpControl::default(), true);
        let zero_b = v.ir.fp_equal(op_b, zero, FpControl::default(), true);
        let any_zero = v.ir.logical_or(zero_a, zero_b);
        value = v.ir.select(any_zero, zero, value);
    }
    if sat {
        value = v.ir.fp_saturate(value);
    }
    v.set_f(dest_reg, value);
}

fn fmul<E: Environment + ?Sized>(v: &mut TranslatorVisitor<'_, '_, E>, insn: u64, src_b: F32) {
    let fp_rounding = FpRounding::from_u64(bits(insn, 39, 2));
    let scale = Scale::from_u64(bits(insn, 41, 3));
    let fmz = FmzMode::from_u64(bits(insn, 44, 2));
    let cc = bit(insn, 47);
    let neg_b = bit(insn, 48);
    let sat = bit(insn, 50);

    fmul_impl(v, insn, src_b, fmz, fp_rounding, scale, sat, cc, neg_b);
}

fn rro<E: Environment + ?Sized>(v: &mut TranslatorVisitor<'_, '_, E>, insn: u64, src: F32) {
    let dest_reg = Reg::from_u32(bits(insn, 0, 8) as u32);
    // Bit 39 encodes RRO mode (0 = SINCOS, 1 = EX2), ignored in translation.
    let neg = bit(insn, 45);
    let abs = bit(insn, 49);

    let result = v.ir.fp_abs_neg(src, abs, neg);
    v.set_f(dest_reg, result);
}

#[allow(non_snake_case)]
impl<'a, 'b, E: Environment + ?Sized> TranslatorVisitor<'a, 'b, E> {
    pub fn FADD_reg(&mut self, insn: u64) {
        let src_b = self.get_float_reg20(insn);
        fadd(self, insn, src_b);
    }

    pub fn FADD_cbuf(&mut self, insn: u64) {
        let src_b = self.get_float_cbuf(insn);
        fadd(self, insn, src_b);
    }

    pub fn FADD_imm(&mut self, insn: u64) {
        let src_b = self.get_float_imm20(insn);
        fadd(self, insn, src_b);
    }

    pub fn FADD32I(&mut self, insn: u64) {
        let cc = bit(insn, 52);
        let neg_b = bit(insn, 53);
        let abs_a = bit(insn, 54);
        let ftz = bit(insn, 55);
        let neg_a = bit(insn, 56);
        let abs_b = bit(insn, 57);
        let src_b = self.get_float_imm32(insn);

        fadd_impl(self, insn, false, cc, ftz, FpRounding::RN, src_b, abs_a, neg_a, abs_b, neg_b);
    }

    pub fn FFMA_reg(&mut self, insn: u64) {
        let src_b = self.get_float_reg20(insn);
        let src_c = self.get_float_reg39(insn);
        ffma(self, insn, src_b, src_c);
    }

    pub fn FFMA_rc(&mut self, insn: u64) {
        let src_b = self.get_float_reg39(insn);
        let src_c = self.get_float_cbuf(insn);
        ffma(self, insn, src_b, src_c);
    }

    pub fn FFMA_cr(&mut self, insn: u64) {
        let src_b = self.get_float_cbuf(insn);
        let src_c = self.get_float_reg39(insn);
        ffma(self, insn, src_b, src_c);
    }

    pub fn FFMA_imm(&mut self, insn: u64) {
        let src_b = self.get_float_imm20(insn);
        let src_c = self.get_float_reg39(insn);
        ffma(self, insn, src_b, src_c);
    }

    pub fn FFMA32I(&mut self, insn: u64) {
        // FFMA32I mirrors the destination and addition register.
        let src_c_reg = Reg::from_u32(bits(insn, 0, 8) as u32);
        let cc = bit(insn, 52);
        let fmz_mode = FmzMode::from_u64(bits(insn, 53, 2));
        let sat = bit(insn, 55);
        let neg_a = bit(insn, 56);
        let neg_c = bit(insn, 57);

        let src_b = self.get_float_imm32(insn);
        let src_c = self.f(src_c_reg);
        ffma_impl(self, insn, src_b, src_c, neg_a, false, neg_c, sat, cc, fmz_mode, FpRounding::RN);
    }

    pub fn FMNMX_reg(&mut self, insn: u64) {
        let src_b = self.get_float_reg20(insn);
        fmnmx(self, insn, src_b);
    }

    pub fn FMNMX_cbuf(&mut self, insn: u64) {
        let src_b = self.get_float_cbuf(insn);
        fmnmx(self, insn, src_b);
    }

    pub fn FMNMX_imm(&mut self, insn: u64) {
        let src_b = self.get_float_imm20(insn);
        fmnmx(self, insn, src_b);
    }

    pub fn MUFU(&mut self, insn: u64) {
        // MUFU implements transcendental and special single-precision functions.
        let dest_reg = Reg::from_u32(bits(insn, 0, 8) as u32);
        let src_reg = Reg::from_u32(bits(insn, 8, 8) as u32);
        let operation = bits(insn, 20, 4);
        let abs = bit(insn, 46);
        let neg = bit(insn, 48);
        let sat = bit(insn, 50);

        let raw_a = self.f(src_reg);
        let op_a = self.ir.fp_abs_neg(raw_a, abs, neg);
        let mut value = match operation {
            0 => self.ir.fp_cos(op_a),
            1 => self.ir.fp_sin(op_a),
            2 => self.ir.fp_exp2(op_a),
            3 => self.ir.fp_log2(op_a),
            4 => self.ir.fp_recip(op_a),
            5 => self.ir.fp_recip_sqrt(op_a),
            6 => throw_not_implemented("MUFU.RCP64H"),
            7 => throw_not_implemented("MUFU.RSQ64H"),
            8 => self.ir.fp_sqrt(op_a),
            // Not a Maxwell operation: only lowered native (SM86) programs emit it.
            9 => {
                if !self.env.has_native_instructions() {
                    throw_not_implemented("Maxwell MUFU.TANH");
                }
                self.ir.fp_tanh(op_a)
            }
            other => throw_not_implemented(format!("Invalid MUFU operation {other}")),
        };

        if sat {
            value = self.ir.fp_saturate(value);
        }

        self.set_f(dest_reg, value);
    }

    pub fn FMUL_reg(&mut self, insn: u64) {
        let src_b = self.get_float_reg20(insn);
        fmul(self, insn, src_b);
    }

    pub fn FMUL_cbuf(&mut self, insn: u64) {
        let src_b = self.get_float_cbuf(insn);
        fmul(self, insn, src_b);
    }

    pub fn FMUL_imm(&mut self, insn: u64) {
        let src_b = self.get_float_imm20(insn);
        fmul(self, insn, src_b);
    }

    pub fn FMUL32I(&mut self, insn: u64) {
        let cc = bit(insn, 52);
        let fmz = FmzMode::from_u64(bits(insn, 53, 2));
        let sat = bit(insn, 55);
        let src_b = self.get_float_imm32(insn);

        fmul_impl(self, insn, src_b, fmz, FpRounding::RN, Scale::None, sat, cc, false);
    }

    pub fn RRO_reg(&mut self, insn: u64) {
        let src = self.get_float_reg20(insn);
        rro(self, insn, src);
    }

    pub fn RRO_cbuf(&mut self, insn: u64) {
        let src = self.get_float_cbuf(insn);
        rro(self, insn, src);
    }

    pub fn RRO_imm(&mut self, _insn: u64) {
        throw_not_implemented("RRO (imm)");
    }

    pub fn FSWZADD(&mut self, insn: u64) {
        let dest_reg = Reg::from_u32(bits(insn, 0, 8) as u32);
        let swizzle_bits = bits(insn, 28, 8) as u32;
        // Bit 38 (ndv) is stubbed in the upstream reference with a warning log only.
        let _ndv = bit(insn, 38);
        let round = FpRounding::from_u64(bits(insn, 39, 2));
        let ftz = bit(insn, 44);
        let cc = bit(insn, 47);

        let src_a = self.get_float_reg8(insn);
        let src_b = self.get_float_reg20(insn);
        let swizzle = self.ir.imm32(swizzle_bits);

        let fp_control = FpControl {
            no_contraction: false,
            rounding: cast_fp_rounding(round),
            fmz_mode: if ftz { IrFmzMode::FTZ } else { IrFmzMode::None },
        };

        let result = self.ir.fswizzle_add(src_a, src_b, swizzle, fp_control);
        self.set_f(dest_reg, result);

        if cc {
            throw_not_implemented("FSWZADD CC");
        }
    }
}
