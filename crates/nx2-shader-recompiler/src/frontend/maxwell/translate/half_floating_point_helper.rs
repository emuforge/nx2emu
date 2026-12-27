//! Half-precision (`F16x2`) swizzle, merge, and control helpers for Maxwell translators.
//!
//! Ported 1:1 from the upstream reference `shader_recompiler/frontend/maxwell/translate/impl/half_floating_point_helper.{h,cpp}`.

use crate::environment::Environment;
use crate::frontend::ir::{F16, F16F32F64, FmzMode, FpControl, FpRounding, IREmitter, Reg, U32};

/// Output merge mode for half-precision operations.
#[allow(non_camel_case_types)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[repr(u64)]
pub enum Merge {
    H1_H0 = 0,
    F32 = 1,
    MRG_H0 = 2,
    MRG_H1 = 3,
}

impl Merge {
    /// Decodes a 2-bit raw merge mode field.
    #[inline]
    pub const fn from_u64(raw: u64) -> Self {
        match raw & 3 {
            0 => Self::H1_H0,
            1 => Self::F32,
            2 => Self::MRG_H0,
            _ => Self::MRG_H1,
        }
    }
}

/// Operand swizzle mode for half-precision operations.
#[allow(non_camel_case_types)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[repr(u64)]
pub enum Swizzle {
    H1_H0 = 0,
    F32 = 1,
    H0_H0 = 2,
    H1_H1 = 3,
}

impl Swizzle {
    /// Decodes a 2-bit raw swizzle mode field.
    #[inline]
    pub const fn from_u64(raw: u64) -> Self {
        match raw & 3 {
            0 => Self::H1_H0,
            1 => Self::F32,
            2 => Self::H0_H0,
            _ => Self::H1_H1,
        }
    }
}

/// Precision / flush mode for half-precision operations.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[repr(u64)]
pub enum HalfPrecision {
    None = 0,
    FTZ = 1,
    FMZ = 2,
    Unknown = 3,
}

impl HalfPrecision {
    /// Decodes a 2-bit raw half-precision mode field.
    #[inline]
    pub const fn from_u64(raw: u64) -> Self {
        match raw & 3 {
            0 => Self::None,
            1 => Self::FTZ,
            2 => Self::FMZ,
            _ => Self::Unknown,
        }
    }
}

/// Returns the default `FpControl` for half-precision result conversion.
#[inline]
pub fn half_result_control<E: Environment + ?Sized>(env: &E) -> FpControl {
    FpControl {
        no_contraction: false,
        rounding: if env.is_native_program() { FpRounding::DontCare } else { FpRounding::RZ },
        fmz_mode: FmzMode::DontCare,
    }
}

/// Converts a [`HalfPrecision`] encoding into an IR [`FmzMode`].
#[inline]
pub const fn half_precision_to_fmz_mode(precision: HalfPrecision) -> FmzMode {
    match precision {
        HalfPrecision::None => FmzMode::None,
        HalfPrecision::FTZ => FmzMode::FTZ,
        HalfPrecision::FMZ => FmzMode::FMZ,
        HalfPrecision::Unknown => FmzMode::DontCare,
    }
}

/// Extracts a pair of half or single-precision operands from a packed 32-bit register value.
pub fn extract(ir: &mut IREmitter<'_>, value: U32, swizzle: Swizzle) -> (F16F32F64, F16F32F64) {
    match swizzle {
        Swizzle::H1_H0 => {
            let vector = ir.unpack_float_2x16(value);
            let lo = ir.composite_extract(vector, 0);
            let hi = ir.composite_extract(vector, 1);
            (lo, hi)
        }
        Swizzle::H0_H0 => {
            let vector = ir.unpack_float_2x16(value);
            let scalar = ir.composite_extract(vector, 0);
            (scalar, scalar)
        }
        Swizzle::H1_H1 => {
            let vector = ir.unpack_float_2x16(value);
            let scalar = ir.composite_extract(vector, 1);
            (scalar, scalar)
        }
        Swizzle::F32 => {
            let scalar = ir.bit_cast_f32_u32(value);
            (scalar, scalar)
        }
    }
}

/// Merges two half-precision results into a packed 32-bit destination value according to `merge`.
pub fn merge_result(ir: &mut IREmitter<'_>, dest: Reg, lhs: F16, rhs: F16, merge: Merge) -> U32 {
    match merge {
        Merge::H1_H0 => {
            let vec = ir.composite_construct_2(lhs, rhs);
            ir.pack_float_2x16(vec)
        }
        Merge::F32 => {
            let f32_val = ir.fp_convert(32, lhs, FpControl::default());
            ir.bit_cast_u32_f32(f32_val)
        }
        Merge::MRG_H0 | Merge::MRG_H1 => {
            let dest_val = ir.get_reg(dest);
            let vector = ir.unpack_float_2x16(dest_val);
            let is_h0 = merge == Merge::MRG_H0;
            let insert = ir.fp_convert(16, if is_h0 { lhs } else { rhs }, FpControl::default());
            let inserted = ir.composite_insert(vector, insert, if is_h0 { 0 } else { 1 });
            ir.pack_float_2x16(inserted)
        }
    }
}
