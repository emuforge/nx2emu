//! `video_core/cache_types` (.h) of Lichii, with the address types of `common/common_types.h`.
//
// SPDX-License-Identifier: GPL-2.0-or-later

/// An address of the console's memory. In C++ it is an address of the device's memory (SMMU); here it is a physical one,
/// as the front end has translated it.
pub type DAddr = u64;
/// See [`DAddr`].
pub type VAddr = u64;
/// An address of the graphics processor's address space.
pub type GPUVAddr = u64;

/// Pages of the device's memory (`core/device_memory_manager.h`).
pub const DEVICE_PAGEBITS: u64 = 12;
pub const DEVICE_PAGESIZE: u64 = 1 << DEVICE_PAGEBITS;
pub const DEVICE_PAGEMASK: u64 = DEVICE_PAGESIZE - 1;

/// Defines a C++ enum with flag operators (`DECLARE_ENUM_FLAG_OPERATORS`).
#[macro_export]
macro_rules! enum_flags {
    ($(#[$meta:meta])* $vis:vis struct $name:ident: $int:ty { $($(#[$doc:meta])* const $flag:ident = $value:expr;)* }) => {
        $(#[$meta])*
        #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
        $vis struct $name(pub $int);

        impl $name {
            $($(#[$doc])* pub const $flag: Self = Self($value);)*

            /// `True(flags)`.
            #[must_use]
            pub const fn any(self) -> bool {
                self.0 != 0
            }
            /// `True(flags & other)`.
            #[must_use]
            pub const fn has(self, other: Self) -> bool {
                self.0 & other.0 != 0
            }
        }

        impl std::ops::BitOr for $name {
            type Output = Self;
            fn bitor(self, other: Self) -> Self {
                Self(self.0 | other.0)
            }
        }
        impl std::ops::BitAnd for $name {
            type Output = Self;
            fn bitand(self, other: Self) -> Self {
                Self(self.0 & other.0)
            }
        }
        impl std::ops::Not for $name {
            type Output = Self;
            fn not(self) -> Self {
                Self(!self.0)
            }
        }
        impl std::ops::BitOrAssign for $name {
            fn bitor_assign(&mut self, other: Self) {
                self.0 |= other.0;
            }
        }
        impl std::ops::BitAndAssign for $name {
            fn bitand_assign(&mut self, other: Self) {
                self.0 &= other.0;
            }
        }
    };
}

const TEXTURE_CACHE: u32 = 1 << 0;
const QUERY_CACHE: u32 = 1 << 1;
const BUFFER_CACHE: u32 = 1 << 2;
const SHADER_CACHE: u32 = 1 << 3;

enum_flags! {
    pub struct CacheType: u32 {
        const NONE = 0;
        const TEXTURE_CACHE = TEXTURE_CACHE;
        const QUERY_CACHE = QUERY_CACHE;
        const BUFFER_CACHE = BUFFER_CACHE;
        const SHADER_CACHE = SHADER_CACHE;
        const NO_TEXTURE_CACHE = QUERY_CACHE | BUFFER_CACHE | SHADER_CACHE;
        const NO_BUFFER_CACHE = TEXTURE_CACHE | QUERY_CACHE | SHADER_CACHE;
        const NO_QUERY_CACHE = TEXTURE_CACHE | BUFFER_CACHE | SHADER_CACHE;
        const ALL = TEXTURE_CACHE | QUERY_CACHE | BUFFER_CACHE | SHADER_CACHE;
    }
}
