//! `video_core/cache_types` (.h) (upstream reference).
//
// SPDX-License-Identifier: GPL-2.0-or-later
#![allow(missing_docs)]

use std::ops::{BitAnd, BitOr};

/// Which of the caches a call is for.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct CacheType(pub u32);

impl CacheType {
    pub const NONE: Self = Self(0);
    pub const TEXTURE_CACHE: Self = Self(1 << 0);
    pub const QUERY_CACHE: Self = Self(1 << 1);
    pub const BUFFER_CACHE: Self = Self(1 << 2);
    pub const SHADER_CACHE: Self = Self(1 << 3);
    pub const NO_TEXTURE_CACHE: Self = Self(0b1110);
    pub const NO_BUFFER_CACHE: Self = Self(0b1011);
    pub const NO_QUERY_CACHE: Self = Self(0b1101);
    pub const ALL: Self = Self(0b1111);

    /// `True(flags & other)`.
    #[must_use]
    pub const fn has(self, other: Self) -> bool {
        self.0 & other.0 != 0
    }
}

impl BitOr for CacheType {
    type Output = Self;
    fn bitor(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

impl BitAnd for CacheType {
    type Output = Self;
    fn bitand(self, other: Self) -> Self {
        Self(self.0 & other.0)
    }
}
