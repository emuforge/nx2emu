//! Maxwell floating-point and integer conversion instruction translators:
//! `F2F`, `F2I`, and `I2F`.
//!
//! Ported 1:1 from the upstream reference `floating_point_conversion_floating_point.cpp`,
//! `floating_point_conversion_integer.cpp`, and `integer_floating_point_conversion.cpp`.

use crate::environment::Environment;
use crate::exception::throw_not_implemented;
use crate::frontend::ir::{
    F16F32F64, F32, FmzMode as IrFmzMode, FpControl, FpRounding as IrFpRounding, Reg, U1, U32,
    U32U64, U64,
};
use crate::frontend::maxwell::opcodes::Opcode;
use crate::frontend::maxwell::translate::common_encoding::{FpRounding, cast_fp_rounding};
use crate::frontend::maxwell::translate::half_floating_point_helper::{Swizzle, extract};
use crate::frontend::maxwell::translate::{TranslatorVisitor, bit, bits};

// ---- F2F ----

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u64)]
enum FloatFormat {
    F16 = 1,
    F32 = 2,
    F64 = 3,
}

impl FloatFormat {
    fn from_u64(raw: u64, err_prefix: &str) -> Self {
        match raw & 3 {
            1 => Self::F16,
            2 => Self::F32,
            3 => Self::F64,
            other => throw_not_implemented(format!("{err_prefix} {other}")),
        }
    }

    const fn bit_size(self) -> usize {
        match self {
            Self::F16 => 16,
            Self::F32 => 32,
            Self::F64 => 64,
        }
    }
}

fn f2f<E: Environment + ?Sized>(
    v: &mut TranslatorVisitor<'_, '_, E>,
    insn: u64,
    src_a: F16F32F64,
    abs: bool,
) {
    let dest_reg = Reg::from_u32(bits(insn, 0, 8) as u32);
    let dst_size_raw = bits(insn, 8, 2);
    let src_size_raw = bits(insn, 10, 2);
    let rounding_raw = bits(insn, 39, 2);
    let rounding_op_raw = bits(insn, 39, 4);
    let ftz = bit(insn, 44);
    let neg = bit(insn, 45);
    let cc = bit(insn, 47);
    let sat = bit(insn, 50);

    if cc {
        throw_not_implemented("F2F CC");
    }

    let mut input = v.ir.fp_abs_neg(src_a, abs, neg);

    let any_fp64 =
        src_size_raw == FloatFormat::F64 as u64 || dst_size_raw == FloatFormat::F64 as u64;
    let mut fp_control = FpControl {
        no_contraction: false,
        rounding: IrFpRounding::DontCare,
        fmz_mode: if ftz && !any_fp64 { IrFmzMode::FTZ } else { IrFmzMode::None },
    };

    if src_size_raw != dst_size_raw {
        let dst_size = FloatFormat::from_u64(dst_size_raw, "Invalid width");
        fp_control.rounding = cast_fp_rounding(FpRounding::from_u64(rounding_raw));
        input = v.ir.fp_convert(dst_size.bit_size(), input, fp_control);
    } else {
        const ROUNDING_MASK: u64 = 0x0B;
        match rounding_op_raw & ROUNDING_MASK {
            // None (0) or Pass (3): make sure NaNs are handled properly.
            0 | 3 => {
                let src_size = FloatFormat::from_u64(src_size_raw, "Invalid width");
                match src_size {
                    FloatFormat::F16 => {
                        let zero_f32 = v.ir.imm32_f32(0.0);
                        let zero_f16 = v.ir.fp_convert(16, zero_f32, FpControl::default());
                        input = v.ir.fp_add(input, zero_f16, fp_control);
                    }
                    FloatFormat::F32 => {
                        let zero = v.ir.imm32_f32(0.0);
                        input = v.ir.fp_add(input, zero, fp_control);
                    }
                    FloatFormat::F64 => {
                        let zero = v.ir.imm64_f64(0.0);
                        input = v.ir.fp_add(input, zero, fp_control);
                    }
                }
            }
            8 => input = v.ir.fp_round_even(input, fp_control),
            9 => input = v.ir.fp_floor(input, fp_control),
            10 => input = v.ir.fp_ceil(input, fp_control),
            11 => input = v.ir.fp_trunc(input, fp_control),
            _ => throw_not_implemented(format!("Unimplemented rounding mode {rounding_raw}")),
        }
    }

    if sat && !any_fp64 {
        input = v.ir.fp_saturate(input);
    }

    let dst_size = FloatFormat::from_u64(dst_size_raw, "Invalid dest format");
    match dst_size {
        FloatFormat::F16 => {
            let zero_f32 = v.ir.imm32_f32(0.0);
            let imm = v.ir.fp_convert(16, zero_f32, FpControl::default());
            let vec = v.ir.composite_construct_2(input, imm);
            let packed = v.ir.pack_float_2x16(vec);
            v.set_x(dest_reg, packed);
        }
        FloatFormat::F32 => v.set_f(dest_reg, input),
        FloatFormat::F64 => v.set_d(dest_reg, input),
    }
}

// ---- F2I ----

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u64)]
enum DestFormat {
    I8 = 0,
    I16 = 1,
    I32 = 2,
    I64 = 3,
}

impl DestFormat {
    const fn from_u64(raw: u64) -> Self {
        match raw & 3 {
            0 => Self::I8,
            1 => Self::I16,
            2 => Self::I32,
            _ => Self::I64,
        }
    }

    const fn bit_size(self) -> usize {
        match self {
            Self::I8 => 8,
            Self::I16 => 16,
            Self::I32 => 32,
            Self::I64 => 64,
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u64)]
enum F2ISrcFormat {
    Invalid = 0,
    F16 = 1,
    F32 = 2,
    F64 = 3,
}

impl F2ISrcFormat {
    const fn from_u64(raw: u64) -> Self {
        match raw & 3 {
            1 => Self::F16,
            2 => Self::F32,
            3 => Self::F64,
            _ => Self::Invalid,
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u64)]
enum F2IRounding {
    Round = 0,
    Floor = 1,
    Ceil = 2,
    Trunc = 3,
}

impl F2IRounding {
    const fn from_u64(raw: u64) -> Self {
        match raw & 3 {
            0 => Self::Round,
            1 => Self::Floor,
            2 => Self::Ceil,
            _ => Self::Trunc,
        }
    }
}

/// Returns `(max_bound, min_bound)` as `f64` for the integer destination format.
const fn f2i_clamp_bounds(format: DestFormat, is_signed: bool) -> (f64, f64) {
    if is_signed {
        match format {
            DestFormat::I8 => (i8::MAX as f64, i8::MIN as f64),
            DestFormat::I16 => (i16::MAX as f64, i16::MIN as f64),
            DestFormat::I32 => (i32::MAX as f64, i32::MIN as f64),
            DestFormat::I64 => (i64::MAX as f64, i64::MIN as f64),
        }
    } else {
        match format {
            DestFormat::I8 => (u8::MAX as f64, u8::MIN as f64),
            DestFormat::I16 => (u16::MAX as f64, u16::MIN as f64),
            DestFormat::I32 => (u32::MAX as f64, u32::MIN as f64),
            DestFormat::I64 => (u64::MAX as f64, u64::MIN as f64),
        }
    }
}

// Exact IEEE 754 bit patterns matching C++ hex float constants in floating_point_conversion_integer.cpp.
const F32_0X1P31: f32 = f32::from_bits(0x4F00_0000); // 0x1p31f
const F32_0X1P32: f32 = f32::from_bits(0x4F80_0000); // 0x1p32f
const F32_0X1P63: f32 = f32::from_bits(0x5F00_0000); // 0x1p63f
const F32_0X1P64: f32 = f32::from_bits(0x5F80_0000); // 0x1p64f
const F32_BELOW_0X1P31: f32 = f32::from_bits(0x4EFF_FFFF); // 0x1.fffffep30f
const F32_BELOW_0X1P32: f32 = f32::from_bits(0x4F7F_FFFF); // 0x1.fffffep31f
const F32_BELOW_0X1P63: f32 = f32::from_bits(0x5EFF_FFFF); // 0x1.fffffep62f
const F32_BELOW_0X1P64: f32 = f32::from_bits(0x5F7F_FFFF); // 0x1.fffffep63f
const F64_0X1P63: f64 = f64::from_bits(0x43E0_0000_0000_0000); // 0x1p63
const F64_0X1P64: f64 = f64::from_bits(0x43F0_0000_0000_0000); // 0x1p64
const F64_BELOW_0X1P63: f64 = f64::from_bits(0x43DF_FFFF_FFFF_FFFF); // 0x1.fffffffffffffp62
const F64_BELOW_0X1P64: f64 = f64::from_bits(0x43EF_FFFF_FFFF_FFFF); // 0x1.fffffffffffffp63

/// Clamps a float32 operand for a 16-bit, 32-bit, or 64-bit integer destination.
fn f2i_clamp_f32<E: Environment + ?Sized>(
    v: &mut TranslatorVisitor<'_, '_, E>,
    dest_format: DestFormat,
    is_signed: bool,
    max_bound: f64,
    min_bound: f64,
    at_limit: &mut Option<U1>,
    value: F32,
) -> F32 {
    let min_val = v.ir.imm32_f32(min_bound as f32);
    if dest_format == DestFormat::I16 {
        let is_nan = v.ir.fp_is_nan(value);
        let safe_value = v.ir.select(is_nan, min_val, value);
        let max_val = v.ir.imm32_f32(max_bound as f32);
        return v.ir.fp_clamp(safe_value, min_val, max_val);
    }
    let is_64 = dest_format == DestFormat::I64;
    let limit = if is_64 {
        if is_signed { F32_0X1P63 } else { F32_0X1P64 }
    } else if is_signed {
        F32_0X1P31
    } else {
        F32_0X1P32
    };
    let below_limit = if is_64 {
        if is_signed { F32_BELOW_0X1P63 } else { F32_BELOW_0X1P64 }
    } else if is_signed {
        F32_BELOW_0X1P31
    } else {
        F32_BELOW_0X1P32
    };
    let limit_imm = v.ir.imm32_f32(limit);
    let cmp_limit = v.ir.fp_greater_than_equal(value, limit_imm, FpControl::default(), true);
    *at_limit = Some(cmp_limit);
    let is_nan = v.ir.fp_is_nan(value);
    let replaced = v.ir.logical_or(is_nan, cmp_limit);
    let zero = v.ir.imm32_f32(0.0);
    let safe_value = v.ir.select(replaced, zero, value);
    let below_imm = v.ir.imm32_f32(below_limit);
    v.ir.fp_clamp(safe_value, min_val, below_imm)
}

fn translate_f2i<E: Environment + ?Sized>(
    v: &mut TranslatorVisitor<'_, '_, E>,
    insn: u64,
    src_a: F16F32F64,
) {
    let dest_reg = Reg::from_u32(bits(insn, 0, 8) as u32);
    let dest_format = DestFormat::from_u64(bits(insn, 8, 2));
    let src_format = F2ISrcFormat::from_u64(bits(insn, 10, 2));
    let is_signed = bit(insn, 12);
    let rounding = F2IRounding::from_u64(bits(insn, 39, 2));
    let ftz = bit(insn, 44);
    let abs = bit(insn, 45);
    let cc = bit(insn, 47);
    let neg = bit(insn, 49);

    let denorm_cares = src_format != F2ISrcFormat::F16
        && src_format != F2ISrcFormat::F64
        && dest_format != DestFormat::I64;
    let fmz_mode = if denorm_cares {
        if ftz { IrFmzMode::FTZ } else { IrFmzMode::None }
    } else {
        IrFmzMode::DontCare
    };
    let fp_control = FpControl { no_contraction: true, rounding: IrFpRounding::DontCare, fmz_mode };
    let op_a = v.ir.fp_abs_neg(src_a, abs, neg);
    let rounded_value = match rounding {
        F2IRounding::Round => v.ir.fp_round_even(op_a, fp_control),
        F2IRounding::Floor => v.ir.fp_floor(op_a, fp_control),
        F2IRounding::Ceil => v.ir.fp_ceil(op_a, fp_control),
        F2IRounding::Trunc => v.ir.fp_trunc(op_a, fp_control),
    };

    let (max_bound, min_bound) = f2i_clamp_bounds(dest_format, is_signed);
    let unsigned_f32_i64 =
        dest_format == DestFormat::I64 && src_format == F2ISrcFormat::F32 && !is_signed;
    let f64_i64 = dest_format == DestFormat::I64 && src_format == F2ISrcFormat::F64;
    // The 64-bit bounds as doubles are 2^63 and 2^64, which the conversion cannot take directly.
    let f64_i64_limit = if is_signed { F64_0X1P63 } else { F64_0X1P64 };
    // Set when the operand is compared with a 32-bit or 64-bit limit before the clamp.
    let mut at_limit: Option<U1> = None;

    let intermediate = match src_format {
        F2ISrcFormat::F16 => {
            if dest_format != DestFormat::I8 {
                let widened = v.ir.fp_convert(32, rounded_value, FpControl::default());
                f2i_clamp_f32(
                    v,
                    dest_format,
                    is_signed,
                    max_bound,
                    min_bound,
                    &mut at_limit,
                    widened,
                )
            } else {
                let max_f32 = v.ir.imm32_f32(max_bound as f32);
                let max_val = v.ir.fp_convert(16, max_f32, FpControl::default());
                let min_f32 = v.ir.imm32_f32(min_bound as f32);
                let min_val = v.ir.fp_convert(16, min_f32, FpControl::default());
                let widened = v.ir.fp_convert(32, rounded_value, FpControl::default());
                let is_nan = v.ir.fp_is_nan(op_a);
                let min_f32_sel = v.ir.imm32_f32(min_bound as f32);
                let selected = v.ir.select(is_nan, min_f32_sel, widened);
                let safe_value = v.ir.fp_convert(16, selected, FpControl::default());
                v.ir.fp_clamp(safe_value, min_val, max_val)
            }
        }
        F2ISrcFormat::F32 => {
            if !unsigned_f32_i64 && dest_format != DestFormat::I8 {
                f2i_clamp_f32(
                    v,
                    dest_format,
                    is_signed,
                    max_bound,
                    min_bound,
                    &mut at_limit,
                    rounded_value,
                )
            } else {
                let max_val = v.ir.imm32_f32(if unsigned_f32_i64 {
                    F32_BELOW_0X1P64
                } else {
                    max_bound as f32
                });
                let min_val = v.ir.imm32_f32(min_bound as f32);
                let mut safe_value = rounded_value;
                if unsigned_f32_i64 || dest_format == DestFormat::I8 {
                    let is_nan = v.ir.fp_is_nan(op_a);
                    safe_value = v.ir.select(is_nan, min_val, safe_value);
                }
                v.ir.fp_clamp(safe_value, min_val, max_val)
            }
        }
        F2ISrcFormat::F64 => {
            if dest_format == DestFormat::I8 {
                let max_val = v.ir.imm32_f32(max_bound as f32);
                let min_val = v.ir.imm32_f32(min_bound as f32);
                let narrowed = v.ir.fp_convert(32, rounded_value, FpControl::default());
                let is_nan = v.ir.fp_is_nan(op_a);
                let safe_value = v.ir.select(is_nan, min_val, narrowed);
                v.ir.fp_clamp(safe_value, min_val, max_val)
            } else if f64_i64 {
                let limit_imm = v.ir.imm64_f64(f64_i64_limit);
                let cmp_limit = v.ir.fp_greater_than_equal(
                    rounded_value,
                    limit_imm,
                    FpControl::default(),
                    true,
                );
                at_limit = Some(cmp_limit);
                let is_nan = v.ir.fp_is_nan(rounded_value);
                let replaced = v.ir.logical_or(is_nan, cmp_limit);
                let zero = v.ir.imm64_f64(0.0);
                let in_range = v.ir.select(replaced, zero, rounded_value);
                let below_limit = if is_signed { F64_BELOW_0X1P63 } else { F64_BELOW_0X1P64 };
                let min_imm = v.ir.imm64_f64(min_bound);
                let below_imm = v.ir.imm64_f64(below_limit);
                v.ir.fp_clamp(in_range, min_imm, below_imm)
            } else {
                let min_imm = v.ir.imm64_f64(min_bound);
                let max_imm = v.ir.imm64_f64(max_bound);
                v.ir.fp_clamp(rounded_value, min_imm, max_imm)
            }
        }
        F2ISrcFormat::Invalid => {
            throw_not_implemented(format!("Invalid destination format {:?}", dest_format))
        }
    };

    let bitsize = dest_format.bit_size().max(32);
    let mut result = v.ir.convert_f_to_i(bitsize, is_signed, intermediate);
    if let Some(at_lim) = at_limit {
        if bitsize == 64 {
            let saturated = if is_signed { i64::MAX as u64 } else { u64::MAX };
            let sat_imm = v.ir.imm64(saturated);
            result = v.ir.select(at_lim, sat_imm, result);
        } else {
            let saturated = if is_signed { i32::MAX as u32 } else { u32::MAX };
            let sat_imm = v.ir.imm32(saturated);
            result = v.ir.select(at_lim, sat_imm, result);
        }
    }
    if unsigned_f32_i64 {
        let limit_imm = v.ir.imm32_f32(F32_0X1P64);
        let ge = v.ir.fp_greater_than_equal(op_a, limit_imm, FpControl::default(), true);
        let max_u64 = v.ir.imm64(u64::MAX);
        result = v.ir.select(ge, max_u64, result);
    }

    let mut handled_special_case = false;
    let special_nan_cases = (src_format == F2ISrcFormat::F64) != (dest_format == DestFormat::I64);
    if special_nan_cases {
        if dest_format == DestFormat::I32 {
            handled_special_case = true;
            let is_nan = v.ir.fp_is_nan(op_a);
            let nan_value = v.ir.imm32(0x8000_0000);
            result = v.ir.select(is_nan, nan_value, result);
        } else if dest_format == DestFormat::I64 {
            handled_special_case = true;
            let is_nan = v.ir.fp_is_nan(op_a);
            let nan_value = v.ir.imm64(0x8000_0000_0000_0000);
            result = v.ir.select(is_nan, nan_value, result);
        }
    }
    if !handled_special_case && is_signed {
        let is_nan = v.ir.fp_is_nan(op_a);
        if bitsize != 64 {
            let zero = v.ir.imm32(0);
            result = v.ir.select(is_nan, zero, result);
        } else {
            let zero = v.ir.imm64(0);
            result = v.ir.select(is_nan, zero, result);
        }
    }

    if bitsize == 64 {
        v.set_l(dest_reg, result);
    } else {
        v.set_x(dest_reg, result);
    }

    if cc {
        throw_not_implemented("F2I CC");
    }
}

// ---- I2F ----

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u64)]
enum IntFormat {
    U8 = 0,
    U16 = 1,
    U32 = 2,
    U64 = 3,
}

impl IntFormat {
    const fn from_u64(raw: u64) -> Self {
        match raw & 3 {
            0 => Self::U8,
            1 => Self::U16,
            2 => Self::U32,
            _ => Self::U64,
        }
    }
}

const fn i2f_is_64(insn: u64) -> bool {
    bits(insn, 10, 2) == IntFormat::U64 as u64
}

fn small_abs<E: Environment + ?Sized>(
    v: &mut TranslatorVisitor<'_, '_, E>,
    value: U32,
    bitsize: u32,
) -> U32 {
    let least_value = v.ir.imm32_i32(-(1i32 << (bitsize - 1)));
    let shift = v.ir.imm32(bitsize - 1);
    let mask = v.ir.shift_right_arithmetic(value, shift);
    let added = v.ir.iadd(value, mask);
    let absolute = v.ir.bitwise_xor(added, mask);
    let is_least = v.ir.iequal(value, least_value);
    v.ir.select(is_least, value, absolute)
}

fn convert_unsigned_64_to_float<E: Environment + ?Sized>(
    v: &mut TranslatorVisitor<'_, '_, E>,
    source: U64,
    rounding: FpRounding,
) -> F32 {
    let ir = &mut v.ir;
    let unpacked_src = ir.unpack_uint_2x32(source);
    let low = ir.composite_extract(unpacked_src, 0);
    let unpacked_src2 = ir.unpack_uint_2x32(source);
    let high = ir.composite_extract(unpacked_src2, 1);

    let zero = ir.imm32(0);
    let high_nz = ir.inot_equal(high, zero);
    let high_msb = ir.find_u_msb(high);
    let imm32 = ir.imm32(32);
    let high_msb_plus_32 = ir.iadd(high_msb, imm32);
    let low_nz = ir.inot_equal(low, zero);
    let low_msb = ir.find_u_msb(low);
    let low_sel = ir.select(low_nz, low_msb, zero);
    let msb = ir.select(high_nz, high_msb_plus_32, low_sel);

    let imm23 = ir.imm32(23);
    let msb_clamped = ir.umax(msb, imm23);
    let shift = ir.isub(msb_clamped, imm23);
    let retained = ir.shift_right_logical(source, shift);
    let unpacked_ret = ir.unpack_uint_2x32(retained);
    let top = ir.composite_extract(unpacked_ret, 0);

    let imm127 = ir.imm32(127);
    let exp = ir.iadd(msb, imm127);
    let exp_shifted = ir.shift_left_logical(exp, imm23);
    let mant_mask = ir.imm32(0x7f_ffff);
    let mant = ir.bitwise_and(top, mant_mask);
    let mut fp_bits = ir.bitwise_or(exp_shifted, mant);

    let mut increment = ir.imm1(false);
    if rounding == FpRounding::RP {
        let shifted_back = ir.shift_left_logical(retained, shift);
        let is_exact = ir.iequal(source, shifted_back);
        increment = ir.logical_not(is_exact);
    } else if rounding == FpRounding::RN {
        let one = ir.imm32(1);
        let max_shift = ir.umax(shift, one);
        let guard_shift = ir.isub(max_shift, one);
        let guarded = ir.shift_right_logical(source, guard_shift);
        let unpacked_guarded = ir.unpack_uint_2x32(guarded);
        let guarded_lo = ir.composite_extract(unpacked_guarded, 0);
        let guard_bit = ir.bitwise_and(guarded_lo, one);
        let guard = ir.inot_equal(guard_bit, zero);
        let guarded_back = ir.shift_left_logical(guarded, guard_shift);
        let is_exact = ir.iequal(source, guarded_back);
        let sticky = ir.logical_not(is_exact);
        let top_lsb = ir.bitwise_and(top, one);
        let odd = ir.inot_equal(top_lsb, zero);
        let sticky_or_odd = ir.logical_or(sticky, odd);
        increment = ir.logical_and(guard, sticky_or_odd);
    }

    let one = ir.imm32(1);
    let inc_u32 = ir.select(increment, one, zero);
    fp_bits = ir.iadd(fp_bits, inc_u32);

    let mask_24 = ir.imm32(0xff_ffff);
    let low_masked = ir.bitwise_and(low, mask_24);
    let exact = ir.convert_i_to_f(32, 32, false, low_masked, FpControl::default());
    let gt_23 = ir.igreater_than(msb, imm23, false);
    let fp_val = ir.bit_cast_f32_u32(fp_bits);
    ir.select(gt_23, fp_val, exact)
}

fn convert_unsigned_32_to_float_rz<E: Environment + ?Sized>(
    v: &mut TranslatorVisitor<'_, '_, E>,
    source: U32,
) -> F32 {
    let ir = &mut v.ir;
    let zero = ir.imm32(0);
    let src_nz = ir.inot_equal(source, zero);
    let found_msb = ir.find_u_msb(source);
    let msb = ir.select(src_nz, found_msb, zero);

    let imm23 = ir.imm32(23);
    let msb_clamped = ir.umax(msb, imm23);
    let shift = ir.isub(msb_clamped, imm23);
    let retained = ir.shift_right_logical(source, shift);

    let imm127 = ir.imm32(127);
    let exp = ir.iadd(msb, imm127);
    let exp_shifted = ir.shift_left_logical(exp, imm23);
    let mant_mask = ir.imm32(0x7f_ffff);
    let mant = ir.bitwise_and(retained, mant_mask);
    let fp_bits = ir.bitwise_or(exp_shifted, mant);

    let mask_24 = ir.imm32(0xff_ffff);
    let src_masked = ir.bitwise_and(source, mask_24);
    let exact = ir.convert_i_to_f(32, 32, false, src_masked, FpControl::default());
    let gt_23 = ir.igreater_than(msb, imm23, false);
    let fp_val = ir.bit_cast_f32_u32(fp_bits);
    ir.select(gt_23, fp_val, exact)
}

fn i2f<E: Environment + ?Sized>(v: &mut TranslatorVisitor<'_, '_, E>, insn: u64, mut src: U32U64) {
    let dest_reg = Reg::from_u32(bits(insn, 0, 8) as u32);
    let float_format_raw = bits(insn, 8, 2);
    let int_format = IntFormat::from_u64(bits(insn, 10, 2));
    let is_signed = bit(insn, 13);
    let fp_rounding = FpRounding::from_u64(bits(insn, 39, 2));
    let selector = bits(insn, 41, 2);
    let neg = bit(insn, 45);
    let cc = bit(insn, 47);
    let abs = bit(insn, 49);

    if cc {
        throw_not_implemented("I2F CC");
    }

    let src_bitsize: u32 = match int_format {
        IntFormat::U8 => {
            let offset = v.ir.imm32((selector as u32) * 8);
            let count = v.ir.imm32(8);
            src = v.ir.bit_field_extract(src, offset, count, is_signed);
            if abs {
                src = small_abs(v, src, 8);
            }
            8
        }
        IntFormat::U16 => {
            if selector == 1 || selector == 3 {
                throw_not_implemented(format!("Invalid U16 selector {selector}"));
            }
            let offset = v.ir.imm32((selector as u32) * 8);
            let count = v.ir.imm32(16);
            src = v.ir.bit_field_extract(src, offset, count, is_signed);
            if abs {
                src = small_abs(v, src, 16);
            }
            16
        }
        IntFormat::U32 | IntFormat::U64 => {
            if selector != 0 {
                throw_not_implemented(format!("Unexpected selector {selector}"));
            }
            if abs && is_signed {
                src = v.ir.iabs(src);
            }
            if int_format == IntFormat::U64 { 64 } else { 32 }
        }
    };

    let conversion_src_bitsize: usize = if int_format == IntFormat::U64 { 64 } else { 32 };
    let float_format = FloatFormat::from_u64(float_format_raw, "Invalid float format");
    let dst_bitsize = float_format.bit_size();
    let fp_control = FpControl {
        no_contraction: false,
        rounding: cast_fp_rounding(fp_rounding),
        fmz_mode: IrFmzMode::DontCare,
    };

    let mut value = if !is_signed && conversion_src_bitsize == 64 && dst_bitsize == 32 {
        convert_unsigned_64_to_float(v, src, fp_rounding)
    } else if !is_signed
        && conversion_src_bitsize == 32
        && dst_bitsize == 32
        && fp_rounding == FpRounding::RZ
    {
        convert_unsigned_32_to_float_rz(v, src)
    } else if v.env.has_native_instructions()
        && is_signed
        && int_format == IntFormat::U32
        && dst_bitsize == 32
        && fp_rounding == FpRounding::RP
        && !abs
        && !neg
    {
        let ir = &mut v.ir;
        let converted = ir.convert_i_to_f(32, 32, true, src, FpControl::default());
        let abs_converted = ir.fp_abs(converted);
        let rounded_magnitude = ir.convert_f_to_i(32, false, abs_converted);
        let zero = ir.imm32(0);
        let negative = ir.iless_than(src, zero, true);
        let neg_src = ir.ineg(src);
        let magnitude = ir.select(negative, neg_src, src);
        let fp_bits = ir.bit_cast_u32_f32(converted);
        let one = ir.imm32(1);
        let lt_mag = ir.iless_than(rounded_magnitude, magnitude, false);
        let bits_plus_1 = ir.iadd(fp_bits, one);
        let positive = ir.select(lt_mag, bits_plus_1, fp_bits);
        let gt_mag = ir.igreater_than(rounded_magnitude, magnitude, false);
        let bits_minus_1 = ir.isub(fp_bits, one);
        let negated = ir.select(gt_mag, bits_minus_1, fp_bits);
        let selected_bits = ir.select(negative, negated, positive);
        ir.bit_cast_f32_u32(selected_bits)
    } else {
        v.ir.convert_i_to_f(dst_bitsize, conversion_src_bitsize, is_signed, src, fp_control)
    };

    if neg {
        if abs || !is_signed {
            // We know the value is positive.
            value = v.ir.fp_neg(value);
        } else {
            // Only negate if the input is not the lowest signed value.
            let is_least = if src_bitsize == 64 {
                let min_i64 = v.ir.imm64_i64(i64::MIN);
                v.ir.iequal(src, min_i64)
            } else if src_bitsize == 32 {
                let min_i32 = v.ir.imm32_i32(i32::MIN);
                v.ir.iequal(src, min_i32)
            } else {
                let least_value = v.ir.imm32_i32(-(1i32 << (src_bitsize - 1)));
                v.ir.iequal(src, least_value)
            };
            let negated = v.ir.fp_neg(value);
            value = v.ir.select(is_least, value, negated);
        }
    }

    match float_format {
        FloatFormat::F16 => {
            let zero_f32 = v.ir.imm32_f32(0.0);
            let zero = v.ir.fp_convert(16, zero_f32, FpControl::default());
            let vec = v.ir.composite_construct_2(value, zero);
            let packed = v.ir.pack_float_2x16(vec);
            v.set_x(dest_reg, packed);
        }
        FloatFormat::F32 => v.set_f(dest_reg, value),
        FloatFormat::F64 => {
            if !dest_reg.is_aligned(2) {
                throw_not_implemented(format!("Unaligned destination {dest_reg}"));
            }
            let vector = v.ir.unpack_double_2x32(value);
            for i in 0..2 {
                let elem = v.ir.composite_extract(vector, i);
                v.set_x(dest_reg.offset(i as i32), elem);
            }
        }
    }
}

#[allow(non_snake_case)]
impl<'a, 'b, E: Environment + ?Sized> TranslatorVisitor<'a, 'b, E> {
    pub fn F2F_reg(&mut self, insn: u64) {
        let src_size = FloatFormat::from_u64(bits(insn, 10, 2), "Invalid dest format");
        let selector = bit(insn, 41);
        let abs = bit(insn, 49);

        let src_a = match src_size {
            FloatFormat::F16 => {
                let raw = self.get_reg20(insn);
                let (lhs_a, rhs_a) = extract(&mut self.ir, raw, Swizzle::H1_H0);
                if selector { rhs_a } else { lhs_a }
            }
            FloatFormat::F32 => self.get_float_reg20(insn),
            FloatFormat::F64 => self.get_double_reg20(insn),
        };
        f2f(self, insn, src_a, abs);
    }

    pub fn F2F_cbuf(&mut self, insn: u64) {
        let src_size = FloatFormat::from_u64(bits(insn, 10, 2), "Invalid dest format");
        let selector = bit(insn, 41);
        let abs = bit(insn, 49);

        let src_a = match src_size {
            FloatFormat::F16 => {
                let raw = self.get_cbuf(insn);
                let (lhs_a, rhs_a) = extract(&mut self.ir, raw, Swizzle::H1_H0);
                if selector { rhs_a } else { lhs_a }
            }
            FloatFormat::F32 => self.get_float_cbuf(insn),
            FloatFormat::F64 => self.get_double_cbuf(insn),
        };
        f2f(self, insn, src_a, abs);
    }

    pub fn F2F_imm(&mut self, insn: u64) {
        let src_size = FloatFormat::from_u64(bits(insn, 10, 2), "Invalid dest format");
        let imm_bits = bits(insn, 20, 19);
        let selector = bit(insn, 41);
        let abs = bit(insn, 49);
        let imm_neg = bit(insn, 56);

        let src_a = match src_size {
            FloatFormat::F16 => {
                let imm = (imm_bits & 0x0000_ffff) as u32;
                let packed = self.ir.imm32(imm | (imm << 16));
                let vector = self.ir.unpack_float_2x16(packed);
                let val = self.ir.composite_extract(vector, usize::from(!selector));
                if imm_neg {
                    throw_not_implemented("Neg bit on F16");
                }
                val
            }
            FloatFormat::F32 => self.get_float_imm20(insn),
            FloatFormat::F64 => self.get_double_imm20(insn),
        };
        f2f(self, insn, src_a, abs);
    }

    pub fn F2I_reg(&mut self, insn: u64) {
        let src_format_raw = bits(insn, 10, 2);
        let src_format = F2ISrcFormat::from_u64(src_format_raw);
        let src_reg = Reg::from_u32(bits(insn, 20, 8) as u32);
        let half = bits(insn, 41, 1) as usize;

        let op_a = match src_format {
            F2ISrcFormat::F16 => {
                let reg_val = self.x(src_reg);
                let unpacked = self.ir.unpack_float_2x16(reg_val);
                self.ir.composite_extract(unpacked, half)
            }
            F2ISrcFormat::F32 => self.f(src_reg),
            F2ISrcFormat::F64 => {
                let lo = self.x(src_reg);
                let hi = self.x(src_reg.offset(1));
                let vec = self.ir.composite_construct_2(lo, hi);
                self.ir.pack_double_2x32(vec)
            }
            F2ISrcFormat::Invalid => {
                throw_not_implemented(format!("Invalid F2I source format {src_format_raw}"))
            }
        };
        translate_f2i(self, insn, op_a);
    }

    pub fn F2I_cbuf(&mut self, insn: u64) {
        let src_format_raw = bits(insn, 10, 2);
        let src_format = F2ISrcFormat::from_u64(src_format_raw);
        let half = bits(insn, 41, 1) as usize;

        let op_a = match src_format {
            F2ISrcFormat::F16 => {
                let cbuf_val = self.get_cbuf(insn);
                let unpacked = self.ir.unpack_float_2x16(cbuf_val);
                self.ir.composite_extract(unpacked, half)
            }
            F2ISrcFormat::F32 => self.get_float_cbuf(insn),
            F2ISrcFormat::F64 => self.get_double_cbuf(insn),
            F2ISrcFormat::Invalid => {
                throw_not_implemented(format!("Invalid F2I source format {src_format_raw}"))
            }
        };
        translate_f2i(self, insn, op_a);
    }

    pub fn F2I_imm(&mut self, _insn: u64) {
        throw_not_implemented(format!("{}", Opcode::F2I_imm));
    }

    pub fn I2F_reg(&mut self, insn: u64) {
        if i2f_is_64(insn) {
            let reg = Reg::from_u32(bits(insn, 20, 8) as u32);
            let lo = self.ir.get_reg(reg);
            let hi = self.ir.get_reg(reg.offset(1));
            let regs = self.ir.composite_construct_2(lo, hi);
            let packed = self.ir.pack_uint_2x32(regs);
            i2f(self, insn, packed);
        } else {
            let src = self.get_reg20(insn);
            i2f(self, insn, src);
        }
    }

    pub fn I2F_cbuf(&mut self, insn: u64) {
        if i2f_is_64(insn) {
            let src = self.get_packed_cbuf(insn);
            i2f(self, insn, src);
        } else {
            let src = self.get_cbuf(insn);
            i2f(self, insn, src);
        }
    }

    pub fn I2F_imm(&mut self, insn: u64) {
        if i2f_is_64(insn) {
            let src = self.get_packed_imm20(insn);
            i2f(self, insn, src);
        } else {
            let src = self.get_imm20(insn);
            i2f(self, insn, src);
        }
    }
}
