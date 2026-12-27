//! The register enums of `video_core/gpu.h` (upstream reference) that the texture cache and the surfaces use.
//!
//! SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
//! SPDX-License-Identifier: GPL-3.0-or-later

/// An enum class that a register is read as: it can hold any word, so it is the word with names for the known ones.
#[macro_export]
macro_rules! register_enum {
    ($(#[$doc:meta])* pub struct $name:ident { $($value:ident = $bits:expr,)* }) => {
        $(#[$doc])*
        #[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
        #[repr(transparent)]
        pub struct $name(pub u32);

        #[allow(non_upper_case_globals)]
        impl $name {
            $(pub const $value: Self = Self($bits);)*
        }
    };
}

pub use nx2_gpu::formats::{DepthFormat, RenderTargetFormat};
