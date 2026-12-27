//! Maxwell instruction wrapper and predicate descriptor.
//!
//! Ported 1:1 from the upstream reference `shader_recompiler/frontend/maxwell/instruction.h`.

use crate::frontend::ir::FlowTest;

/// Predicate reference decoded from bits `[19:16]` of a Maxwell instruction.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Default)]
pub struct Predicate {
    /// Predicate index (`0..=6` for `P0..=P6`, `7` for `PT`).
    pub index: u32,
    /// True if the predicate is negated (`!Pn`).
    pub negated: bool,
}

impl Predicate {
    /// Constructs a predicate from an index and negation flag.
    #[inline]
    pub const fn new(index: u32, negated: bool) -> Self {
        Self { index, negated }
    }

    /// Constructs a constant-true (`PT`) or constant-false (`!PT`) predicate.
    #[inline]
    pub const fn from_bool(value: bool) -> Self {
        Self { index: 7, negated: !value }
    }

    /// Decodes a 4-bit raw predicate field (`bits[2:0] = index`, `bit[3] = negated`).
    #[inline]
    pub const fn from_raw(raw: u64) -> Self {
        Self { index: (raw & 7) as u32, negated: (raw & 8) != 0 }
    }
}

/// 64-bit Maxwell SASS instruction word with branch and predicate field accessors.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Default)]
pub struct Instruction {
    /// Raw 64-bit encoded instruction word.
    pub raw: u64,
}

impl Instruction {
    /// Creates an [`Instruction`] from its raw 64-bit word.
    #[inline]
    pub const fn new(raw: u64) -> Self {
        Self { raw }
    }

    /// Returns the guarding [`Predicate`] in bits `[19:16]`.
    #[inline]
    pub const fn pred(self) -> Predicate {
        Predicate::from_raw((self.raw >> 16) & 0xf)
    }

    /// Returns `true` if bit 5 (branch constant buffer offset) is set.
    #[inline]
    pub const fn branch_is_cbuf(self) -> bool {
        ((self.raw >> 5) & 1) != 0
    }

    /// Returns the 5-bit condition-code [`FlowTest`] in bits `[4:0]`.
    #[inline]
    pub const fn branch_flow_test(self) -> FlowTest {
        FlowTest::from_u32((self.raw & 0x1f) as u32)
    }

    /// Returns the 32-bit absolute branch target in bits `[51:20]`.
    #[inline]
    pub const fn branch_absolute(self) -> u32 {
        ((self.raw >> 20) & 0xffff_ffff) as u32
    }

    /// Returns the sign-extended 24-bit relative branch offset in bits `[43:20]`.
    #[inline]
    pub const fn branch_offset(self) -> i32 {
        let shifted = ((self.raw >> 20) << 40) as i64 >> 40;
        shifted as i32
    }
}
