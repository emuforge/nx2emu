//! `DECLARE_ENUM_FLAG_OPERATORS` of `common/common_funcs.h` (upstream reference).
//!
//! SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
//! SPDX-FileCopyrightText: 2013 Dolphin Emulator Project
//! SPDX-FileCopyrightText: 2014 Citra Emulator Project
//! SPDX-License-Identifier: GPL-2.0-or-later

/// An enum class whose values are bits. `True(flags & Bit)` is `(flags & Bit).any()`, and `False(..)` is `.none()`.
#[macro_export]
macro_rules! flag_enum {
    ($(#[$doc:meta])* pub struct $name:ident: $repr:ty { $($(#[$vdoc:meta])* $value:ident = $bits:expr,)* }) => {
        $(#[$doc])*
        #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
        pub struct $name(pub $repr);

        #[allow(non_upper_case_globals)]
        impl $name {
            $($(#[$vdoc])* pub const $value: Self = Self($bits);)*

            /// `True`
            #[must_use]
            pub const fn any(self) -> bool {
                self.0 != 0
            }
            /// `False`
            #[must_use]
            pub const fn none(self) -> bool {
                self.0 == 0
            }
            /// `|` in a constant.
            #[must_use]
            pub const fn union(self, other: Self) -> Self {
                Self(self.0 | other.0)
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
        impl std::ops::BitXor for $name {
            type Output = Self;
            fn bitxor(self, other: Self) -> Self {
                Self(self.0 ^ other.0)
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
