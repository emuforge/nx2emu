//! Tessellation patch attributes (ported from upstream `frontend/ir/patch.{h,cpp}`).

use std::fmt;

use crate::exception::throw_invalid_argument;

/// Per-patch tessellation attributes (`0..=125`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct Patch(pub u8);

impl Patch {
    pub const TESSELLATION_LOD_LEFT: Self = Self(0);
    pub const TESSELLATION_LOD_TOP: Self = Self(1);
    pub const TESSELLATION_LOD_RIGHT: Self = Self(2);
    pub const TESSELLATION_LOD_BOTTOM: Self = Self(3);
    pub const TESSELLATION_LOD_INTERIOR_U: Self = Self(4);
    pub const TESSELLATION_LOD_INTERIOR_V: Self = Self(5);
    pub const COMPONENT_0: Self = Self(6);
    pub const COMPONENT_119: Self = Self(125);

    /// Constructs a patch attribute from raw index (`0..=125`).
    #[must_use]
    pub const fn from_u32(raw: u32) -> Self {
        Self(raw as u8)
    }

    /// Constructs generic patch component `n` (`0..=119`).
    #[must_use]
    pub const fn component(n: u32) -> Self {
        Self((6 + n) as u8)
    }

    /// Returns true if this patch attribute is one of `Component0..=Component119`.
    #[must_use]
    pub const fn is_generic(self) -> bool {
        self.0 >= Self::COMPONENT_0.0 && self.0 <= Self::COMPONENT_119.0
    }

    /// Returns the generic patch vector index (`0..30`).
    #[must_use]
    pub fn generic_patch_index(self) -> u32 {
        if !self.is_generic() {
            throw_invalid_argument(format!("Patch {} is not generic", self.0));
        }
        ((self.0 - Self::COMPONENT_0.0) / 4) as u32
    }

    /// Returns the generic patch vector component (`0..4`).
    #[must_use]
    pub fn generic_patch_element(self) -> u32 {
        if !self.is_generic() {
            throw_invalid_argument(format!("Patch {} is not generic", self.0));
        }
        ((self.0 - Self::COMPONENT_0.0) % 4) as u32
    }
}

impl fmt::Display for Patch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::TESSELLATION_LOD_LEFT => f.write_str("TessellationLodLeft"),
            Self::TESSELLATION_LOD_TOP => f.write_str("TessellationLodTop"),
            Self::TESSELLATION_LOD_RIGHT => f.write_str("TessellationLodRight"),
            Self::TESSELLATION_LOD_BOTTOM => f.write_str("TessellationLodBottom"),
            Self::TESSELLATION_LOD_INTERIOR_U => f.write_str("TessellationLodInteriorU"),
            Self::TESSELLATION_LOD_INTERIOR_V => f.write_str("TessellationLodInteriorV"),
            p if p.is_generic() => write!(f, "Component{}", p.0 - Self::COMPONENT_0.0),
            p => write!(f, "Patch({})", p.0),
        }
    }
}
