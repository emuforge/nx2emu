//! `LDC` (Load Constant) instruction encoding shared by CFG tracking and translation.
//!
//! Ported 1:1 from the upstream reference `shader_recompiler/frontend/maxwell/translate/impl/load_constant.h`.

use super::{bits, sbits};
use crate::frontend::ir::Reg;

/// `LDC` addressing mode.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[repr(u64)]
pub enum LdcMode {
    Default = 0,
    IL = 1,
    IS = 2,
    ISL = 3,
}

impl LdcMode {
    #[inline]
    pub const fn from_u64(raw: u64) -> Self {
        match raw & 3 {
            0 => Self::Default,
            1 => Self::IL,
            2 => Self::IS,
            _ => Self::ISL,
        }
    }
}

/// `LDC` element size and sign.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
#[repr(u64)]
pub enum LdcSize {
    U8 = 0,
    S8 = 1,
    U16 = 2,
    S16 = 3,
    B32 = 4,
    B64 = 5,
    Invalid6 = 6,
    Invalid7 = 7,
}

impl LdcSize {
    #[inline]
    pub const fn from_u64(raw: u64) -> Self {
        match raw & 7 {
            0 => Self::U8,
            1 => Self::S8,
            2 => Self::U16,
            3 => Self::S16,
            4 => Self::B32,
            5 => Self::B64,
            6 => Self::Invalid6,
            _ => Self::Invalid7,
        }
    }
}

/// Decoded fields of a Maxwell `LDC` instruction word.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct LdcEncoding {
    pub raw: u64,
}

impl LdcEncoding {
    #[inline]
    pub const fn new(raw: u64) -> Self {
        Self { raw }
    }

    #[inline]
    pub const fn dest_reg(self) -> Reg {
        Reg::from_u32(bits(self.raw, 0, 8) as u32)
    }

    #[inline]
    pub const fn src_reg(self) -> Reg {
        Reg::from_u32(bits(self.raw, 8, 8) as u32)
    }

    #[inline]
    pub const fn offset(self) -> i64 {
        sbits(self.raw, 20, 16)
    }

    #[inline]
    pub const fn index(self) -> u64 {
        bits(self.raw, 36, 5)
    }

    #[inline]
    pub const fn mode(self) -> LdcMode {
        LdcMode::from_u64(bits(self.raw, 44, 2))
    }

    #[inline]
    pub const fn size(self) -> LdcSize {
        LdcSize::from_u64(bits(self.raw, 48, 3))
    }
}
