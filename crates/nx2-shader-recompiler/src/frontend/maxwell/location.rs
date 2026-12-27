//! Maxwell program counter location type.
//!
//! Ported 1:1 from the upstream reference `shader_recompiler/frontend/maxwell/location.h`.

use std::fmt;
use std::ops::{Add, Sub};

/// Bias subtracted from a real instruction offset to represent a virtual CFG block location.
const VIRTUAL_BIAS: u32 = 4;

/// A Maxwell SASS instruction location (byte offset skipping 8-byte control words every 32 bytes).
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Location {
    offset: u32,
}

impl Default for Location {
    fn default() -> Self {
        Self { offset: 0xcccc_cccc }
    }
}

impl Location {
    /// Creates a new instruction location from an 8-byte aligned offset, aligning past any
    /// scheduling control word at 32-byte boundaries.
    pub const fn new(initial_offset: u32) -> Self {
        assert!(initial_offset.is_multiple_of(8), "initial_offset is not a multiple of 8");
        let mut loc = Self { offset: initial_offset };
        loc.align();
        loc
    }

    /// Creates a new location, returning an error string if `initial_offset` is not 8-byte aligned.
    pub fn try_new(initial_offset: u32) -> Result<Self, String> {
        if !initial_offset.is_multiple_of(8) {
            return Err(format!("initial_offset={} is not a multiple of 8", initial_offset));
        }
        let mut loc = Self { offset: initial_offset };
        loc.align();
        Ok(loc)
    }

    /// Returns the virtual location immediately preceding this real location.
    #[inline]
    pub const fn virtual_loc(self) -> Self {
        Self { offset: self.offset.wrapping_sub(VIRTUAL_BIAS) }
    }

    /// Returns the raw byte offset of this location.
    #[inline]
    pub const fn offset(self) -> u32 {
        self.offset
    }

    /// Returns `true` if this location is a virtual block location.
    #[inline]
    pub const fn is_virtual(self) -> bool {
        self.offset % 8 == VIRTUAL_BIAS
    }

    /// Advances to the next instruction location in place and returns the previous location.
    #[inline]
    pub fn step(&mut self) -> Self {
        let prev = *self;
        self.step_in_place();
        prev
    }

    /// Advances to the next instruction location in place.
    #[inline]
    pub const fn step_in_place(&mut self) {
        let extra = if self.offset % 32 == 24 { 8 } else { 0 };
        self.offset = self.offset.wrapping_add(8 + extra);
    }

    /// Steps backward to the previous instruction location in place and returns the previous
    /// location. Uses wrapping subtraction to match C++ unsigned wrap behavior.
    #[inline]
    pub fn back(&mut self) -> Self {
        let prev = *self;
        self.back_in_place();
        prev
    }

    /// Steps backward to the previous instruction location in place.
    #[inline]
    pub const fn back_in_place(&mut self) {
        let extra = if self.offset % 32 == 8 { 8 } else { 0 };
        self.offset = self.offset.wrapping_sub(8 + extra);
    }

    /// Returns a new location advanced by `number` instructions (may be negative).
    #[inline]
    pub const fn offset_by(self, mut number: i32) -> Self {
        let mut pc = self;
        while number > 0 {
            number -= 1;
            pc.step_in_place();
        }
        while number < 0 {
            number += 1;
            pc.back_in_place();
        }
        pc
    }

    #[inline]
    const fn align(&mut self) {
        if self.offset.is_multiple_of(32) {
            self.offset = self.offset.wrapping_add(8);
        }
    }
}

impl From<u32> for Location {
    #[inline]
    fn from(initial_offset: u32) -> Self {
        Self::new(initial_offset)
    }
}

impl Add<i32> for Location {
    type Output = Self;

    #[inline]
    fn add(self, rhs: i32) -> Self::Output {
        self.offset_by(rhs)
    }
}

impl Sub<i32> for Location {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: i32) -> Self::Output {
        self.offset_by(-rhs)
    }
}

impl fmt::Display for Location {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:04x}", self.offset)
    }
}
