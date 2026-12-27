//! Maxwell and Switch 2 native IR register identifiers (ported from upstream `frontend/ir/reg.h`).

use std::fmt;

use crate::exception::throw_logic_error;

/// Number of architectural Maxwell user registers (`R0..=R254`).
pub const NUM_USER_REGS: usize = 255;

/// Total register slots including native lowering shadow/scratch banks (`R0..R767`).
pub const NUM_REGS: usize = 768;

/// IR register identifier.
///
/// `0..=254` are architectural `R0..=R254`, `255` is `RZ`, and `256..768` are
/// shadow/scratch banks used by Switch 2 native Ampere lowering.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct Reg(pub u16);

impl Reg {
    pub const R0: Self = Self(0);
    pub const R1: Self = Self(1);
    pub const R2: Self = Self(2);
    pub const R3: Self = Self(3);
    pub const R4: Self = Self(4);
    pub const R5: Self = Self(5);
    pub const R6: Self = Self(6);
    pub const R7: Self = Self(7);
    pub const R254: Self = Self(254);
    pub const RZ: Self = Self(255);

    /// Constructs a register from its raw numeric index (`0..768`).
    #[must_use]
    pub const fn from_u32(raw: u32) -> Self {
        Self(raw as u16)
    }

    /// Returns the raw numeric index.
    #[must_use]
    pub const fn index(self) -> usize {
        self.0 as usize
    }

    /// Returns true if this register is `RZ`.
    #[must_use]
    pub const fn is_rz(self) -> bool {
        self.0 == 255
    }

    /// Adds a signed register offset; adding/subtracting from `RZ` yields `RZ`.
    #[must_use]
    pub fn offset(self, num: i32) -> Self {
        if self == Self::RZ {
            return Self::RZ;
        }
        let result = (self.0 as i32) + num;
        if result >= Self::RZ.0 as i32 {
            throw_logic_error("Overflow on register arithmetic");
        }
        if result < 0 {
            throw_logic_error("Underflow on register arithmetic");
        }
        Self(result as u16)
    }

    /// Returns true if `self` is aligned to `align` or is `RZ`.
    #[must_use]
    pub const fn is_aligned(self, align: usize) -> bool {
        (self.0 as usize).is_multiple_of(align) || self.0 == 255
    }
}

impl fmt::Display for Reg {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if *self == Self::RZ {
            f.write_str("RZ")
        } else if (self.0 as usize) < NUM_REGS {
            write!(f, "R{}", self.0)
        } else {
            throw_logic_error(format!("Invalid register with raw value {}", self.0))
        }
    }
}
