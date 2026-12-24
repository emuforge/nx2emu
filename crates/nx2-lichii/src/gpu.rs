//! The register enums of `video_core/gpu.h` of Lichii that the texture cache and the surfaces use.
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

register_enum! {
    pub struct RenderTargetFormat {
        NONE = 0x0,
        R32G32B32A32_FLOAT = 0xC0,
        R32G32B32A32_SINT = 0xC1,
        R32G32B32A32_UINT = 0xC2,
        R32G32B32X32_FLOAT = 0xC3,
        R32G32B32X32_SINT = 0xC4,
        R32G32B32X32_UINT = 0xC5,
        R16G16B16A16_UNORM = 0xC6,
        R16G16B16A16_SNORM = 0xC7,
        R16G16B16A16_SINT = 0xC8,
        R16G16B16A16_UINT = 0xC9,
        R16G16B16A16_FLOAT = 0xCA,
        R32G32_FLOAT = 0xCB,
        R32G32_SINT = 0xCC,
        R32G32_UINT = 0xCD,
        R16G16B16X16_FLOAT = 0xCE,
        A8R8G8B8_UNORM = 0xCF,
        A8R8G8B8_SRGB = 0xD0,
        A2B10G10R10_UNORM = 0xD1,
        A2B10G10R10_UINT = 0xD2,
        A8B8G8R8_UNORM = 0xD5,
        A8B8G8R8_SRGB = 0xD6,
        A8B8G8R8_SNORM = 0xD7,
        A8B8G8R8_SINT = 0xD8,
        A8B8G8R8_UINT = 0xD9,
        R16G16_UNORM = 0xDA,
        R16G16_SNORM = 0xDB,
        R16G16_SINT = 0xDC,
        R16G16_UINT = 0xDD,
        R16G16_FLOAT = 0xDE,
        A2R10G10B10_UNORM = 0xDF,
        B10G11R11_FLOAT = 0xE0,
        R32_SINT = 0xE3,
        R32_UINT = 0xE4,
        R32_FLOAT = 0xE5,
        X8R8G8B8_UNORM = 0xE6,
        X8R8G8B8_SRGB = 0xE7,
        R5G6B5_UNORM = 0xE8,
        A1R5G5B5_UNORM = 0xE9,
        R8G8_UNORM = 0xEA,
        R8G8_SNORM = 0xEB,
        R8G8_SINT = 0xEC,
        R8G8_UINT = 0xED,
        R16_UNORM = 0xEE,
        R16_SNORM = 0xEF,
        R16_SINT = 0xF0,
        R16_UINT = 0xF1,
        R16_FLOAT = 0xF2,
        R8_UNORM = 0xF3,
        R8_SNORM = 0xF4,
        R8_SINT = 0xF5,
        R8_UINT = 0xF6,
        X1R5G5B5_UNORM = 0xF8,
        X8B8G8R8_UNORM = 0xF9,
        X8B8G8R8_SRGB = 0xFA,
    }
}

register_enum! {
    pub struct DepthFormat {
        Z32_FLOAT = 0xA,
        Z16_UNORM = 0x13,
        Z24_UNORM_S8_UINT = 0x14,
        X8Z24_UNORM = 0x15,
        S8Z24_UNORM = 0x16,
        S8_UINT = 0x17,
        V8Z24_UNORM = 0x18,
        Z32_FLOAT_X24S8_UINT = 0x19,
    }
}
