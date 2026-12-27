//! IR predicate registers (ported from upstream `frontend/ir/pred.h`).

use std::fmt;

/// Architectural predicate registers `P0..=P6` and constant-true `PT`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
#[repr(u8)]
pub enum Pred {
    #[default]
    P0 = 0,
    P1 = 1,
    P2 = 2,
    P3 = 3,
    P4 = 4,
    P5 = 5,
    P6 = 6,
    PT = 7,
}

pub const NUM_USER_PREDS: usize = 7;
pub const NUM_PREDS: usize = 8;

impl Pred {
    /// Decodes a 3-bit predicate index (`0..=7`).
    #[must_use]
    pub const fn from_u32(raw: u32) -> Self {
        match raw & 7 {
            0 => Self::P0,
            1 => Self::P1,
            2 => Self::P2,
            3 => Self::P3,
            4 => Self::P4,
            5 => Self::P5,
            6 => Self::P6,
            _ => Self::PT,
        }
    }

    /// Returns the numeric predicate index (`0..=7`).
    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }
}

impl fmt::Display for Pred {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if *self == Self::PT { f.write_str("PT") } else { write!(f, "P{}", *self as u8) }
    }
}
