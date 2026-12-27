//! IR value type bitmask (ported from upstream `frontend/ir/type.{h,cpp}`).

use std::fmt;
use std::ops::{BitAnd, BitOr, BitOrAssign};

/// IR scalar and vector type bitflag.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct Type(pub u32);

impl Type {
    pub const VOID: Self = Self(0);
    pub const OPAQUE: Self = Self(1 << 0);
    pub const REG: Self = Self(1 << 1);
    pub const PRED: Self = Self(1 << 2);
    pub const ATTRIBUTE: Self = Self(1 << 3);
    pub const PATCH: Self = Self(1 << 4);
    pub const U1: Self = Self(1 << 5);
    pub const U8: Self = Self(1 << 6);
    pub const U16: Self = Self(1 << 7);
    pub const U32: Self = Self(1 << 8);
    pub const U64: Self = Self(1 << 9);
    pub const F16: Self = Self(1 << 10);
    pub const F32: Self = Self(1 << 11);
    pub const F64: Self = Self(1 << 12);
    pub const U32X2: Self = Self(1 << 13);
    pub const U32X3: Self = Self(1 << 14);
    pub const U32X4: Self = Self(1 << 15);
    pub const F16X2: Self = Self(1 << 16);
    pub const F16X3: Self = Self(1 << 17);
    pub const F16X4: Self = Self(1 << 18);
    pub const F32X2: Self = Self(1 << 19);
    pub const F32X3: Self = Self(1 << 20);
    pub const F32X4: Self = Self(1 << 21);
    pub const F64X2: Self = Self(1 << 22);
    pub const F64X3: Self = Self(1 << 23);
    pub const F64X4: Self = Self(1 << 24);

    /// Returns raw bits.
    #[must_use]
    pub const fn bits(self) -> u32 {
        self.0
    }

    /// Returns true if `self` shares any bit with `other`.
    #[must_use]
    pub const fn intersects(self, other: Self) -> bool {
        (self.0 & other.0) != 0
    }

    /// Returns true if `self == Type::VOID`.
    #[must_use]
    pub const fn is_void(self) -> bool {
        self.0 == 0
    }

    /// Returns true if `lhs` and `rhs` are type-compatible in IR verification.
    #[must_use]
    pub const fn are_types_compatible(lhs: Self, rhs: Self) -> bool {
        lhs.0 == rhs.0 || lhs.0 == Self::OPAQUE.0 || rhs.0 == Self::OPAQUE.0
    }

    /// Formats the type flag combination into a string.
    #[must_use]
    pub fn name(self) -> String {
        const NAMES: [&str; 25] = [
            "Opaque",
            "Reg",
            "Pred",
            "Attribute",
            "Patch",
            "U1",
            "U8",
            "U16",
            "U32",
            "U64",
            "F16",
            "F32",
            "F64",
            "U32x2",
            "U32x3",
            "U32x4",
            "F16x2",
            "F16x3",
            "F16x4",
            "F32x2",
            "F32x3",
            "F32x4",
            "F64x2",
            "F64x3",
            "F64x4",
        ];
        if self.0 == 0 {
            return "Void".to_owned();
        }
        let mut result = String::new();
        for (i, name) in NAMES.iter().enumerate() {
            if (self.0 & (1u32 << i)) != 0 {
                if !result.is_empty() {
                    result.push('|');
                }
                result.push_str(name);
            }
        }
        result
    }
}

impl BitOr for Type {
    type Output = Self;
    fn bitor(self, rhs: Self) -> Self::Output {
        Self(self.0 | rhs.0)
    }
}

impl BitOrAssign for Type {
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

impl BitAnd for Type {
    type Output = Self;
    fn bitand(self, rhs: Self) -> Self::Output {
        Self(self.0 & rhs.0)
    }
}

impl fmt::Display for Type {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.name())
    }
}

/// Free function matching upstream `IR::AreTypesCompatible`.
#[must_use]
pub const fn are_types_compatible(lhs: Type, rhs: Type) -> bool {
    Type::are_types_compatible(lhs, rhs)
}
