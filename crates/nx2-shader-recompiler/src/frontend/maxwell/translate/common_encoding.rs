//! Common floating-point encoding enums shared across Maxwell instruction translators.
//!
//! Ported 1:1 from the upstream reference `shader_recompiler/frontend/maxwell/translate/impl/common_encoding.h`.

use crate::exception::throw_not_implemented;
use crate::frontend::ir::{FmzMode as IrFmzMode, FpRounding as IrFpRounding};

/// Maxwell 2-bit floating-point rounding mode encoding.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[repr(u64)]
pub enum FpRounding {
    RN = 0,
    RM = 1,
    RP = 2,
    RZ = 3,
}

impl FpRounding {
    /// Decodes a 2-bit raw rounding mode field.
    #[inline]
    pub const fn from_u64(raw: u64) -> Self {
        match raw & 3 {
            0 => Self::RN,
            1 => Self::RM,
            2 => Self::RP,
            _ => Self::RZ,
        }
    }
}

/// Maxwell 2-bit flush-to-zero / flush-multiply-zero encoding.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[repr(u64)]
pub enum FmzMode {
    None = 0,
    FTZ = 1,
    FMZ = 2,
    InvalidFmz3 = 3,
}

impl FmzMode {
    /// Decodes a 2-bit raw FMZ mode field.
    #[inline]
    pub const fn from_u64(raw: u64) -> Self {
        match raw & 3 {
            0 => Self::None,
            1 => Self::FTZ,
            2 => Self::FMZ,
            _ => Self::InvalidFmz3,
        }
    }
}

/// Converts a Maxwell [`FpRounding`] into the corresponding IR [`IrFpRounding`].
#[inline]
pub fn cast_fp_rounding(fp_rounding: FpRounding) -> IrFpRounding {
    match fp_rounding {
        FpRounding::RN => IrFpRounding::RN,
        FpRounding::RM => IrFpRounding::RM,
        FpRounding::RP => IrFpRounding::RP,
        FpRounding::RZ => IrFpRounding::RZ,
    }
}

/// Converts a Maxwell [`FmzMode`] into the corresponding IR [`IrFmzMode`].
#[inline]
pub fn cast_fmz_mode(fmz_mode: FmzMode) -> IrFmzMode {
    match fmz_mode {
        FmzMode::None => IrFmzMode::None,
        FmzMode::FTZ => IrFmzMode::FTZ,
        // FMZ is manually handled in the instruction.
        FmzMode::FMZ => IrFmzMode::FTZ,
        FmzMode::InvalidFmz3 => throw_not_implemented(format!("Invalid FMZ mode {:?}", fmz_mode)),
    }
}
