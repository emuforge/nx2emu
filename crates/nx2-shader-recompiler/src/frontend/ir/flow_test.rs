//! Condition-code flow test enum (ported from upstream `frontend/ir/flow_test.h`).

use std::fmt;

/// Condition code (CC) test modes for Maxwell control flow and conditional instructions.
#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
#[repr(u16)]
pub enum FlowTest {
    F = 0,
    LT = 1,
    EQ = 2,
    LE = 3,
    GT = 4,
    NE = 5,
    GE = 6,
    NUM = 7,
    NaN = 8,
    LTU = 9,
    EQU = 10,
    LEU = 11,
    GTU = 12,
    NEU = 13,
    GEU = 14,
    #[default]
    T = 15,
    OFF = 16,
    LO = 17,
    SFF = 18,
    LS = 19,
    HI = 20,
    SFT = 21,
    HS = 22,
    OFT = 23,
    CSM_TA = 24,
    CSM_TR = 25,
    CSM_MX = 26,
    FCSM_TA = 27,
    FCSM_TR = 28,
    FCSM_MX = 29,
    RLE = 30,
    RGT = 31,
}

impl FlowTest {
    /// Decodes a 5-bit flow test code (`0..=31`).
    #[must_use]
    pub const fn from_u32(raw: u32) -> Self {
        match raw & 31 {
            0 => Self::F,
            1 => Self::LT,
            2 => Self::EQ,
            3 => Self::LE,
            4 => Self::GT,
            5 => Self::NE,
            6 => Self::GE,
            7 => Self::NUM,
            8 => Self::NaN,
            9 => Self::LTU,
            10 => Self::EQU,
            11 => Self::LEU,
            12 => Self::GTU,
            13 => Self::NEU,
            14 => Self::GEU,
            15 => Self::T,
            16 => Self::OFF,
            17 => Self::LO,
            18 => Self::SFF,
            19 => Self::LS,
            20 => Self::HI,
            21 => Self::SFT,
            22 => Self::HS,
            23 => Self::OFT,
            24 => Self::CSM_TA,
            25 => Self::CSM_TR,
            26 => Self::CSM_MX,
            27 => Self::FCSM_TA,
            28 => Self::FCSM_TR,
            29 => Self::FCSM_MX,
            30 => Self::RLE,
            _ => Self::RGT,
        }
    }
}

impl fmt::Display for FlowTest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}
