//! The formats that registers name, from `video_core/gpu.h` and `video_core/textures/texture.h` (upstream reference).
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-License-Identifier: GPL-2.0-or-later
#![allow(missing_docs, non_upper_case_globals, non_camel_case_types)]

use bytemuck::{Pod, Zeroable};

/// `RenderTargetFormat` (gpu.h).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
#[repr(transparent)]
pub struct RenderTargetFormat(pub u32);

impl RenderTargetFormat {
    pub const NONE: Self = Self(0x0);
    pub const R32G32B32A32_FLOAT: Self = Self(0xC0);
    pub const R32G32B32A32_SINT: Self = Self(0xC1);
    pub const R32G32B32A32_UINT: Self = Self(0xC2);
    pub const R32G32B32X32_FLOAT: Self = Self(0xC3);
    pub const R32G32B32X32_SINT: Self = Self(0xC4);
    pub const R32G32B32X32_UINT: Self = Self(0xC5);
    pub const R16G16B16A16_UNORM: Self = Self(0xC6);
    pub const R16G16B16A16_SNORM: Self = Self(0xC7);
    pub const R16G16B16A16_SINT: Self = Self(0xC8);
    pub const R16G16B16A16_UINT: Self = Self(0xC9);
    pub const R16G16B16A16_FLOAT: Self = Self(0xCA);
    pub const R32G32_FLOAT: Self = Self(0xCB);
    pub const R32G32_SINT: Self = Self(0xCC);
    pub const R32G32_UINT: Self = Self(0xCD);
    pub const R16G16B16X16_FLOAT: Self = Self(0xCE);
    pub const A8R8G8B8_UNORM: Self = Self(0xCF);
    pub const A8R8G8B8_SRGB: Self = Self(0xD0);
    pub const A2B10G10R10_UNORM: Self = Self(0xD1);
    pub const A2B10G10R10_UINT: Self = Self(0xD2);
    pub const A8B8G8R8_UNORM: Self = Self(0xD5);
    pub const A8B8G8R8_SRGB: Self = Self(0xD6);
    pub const A8B8G8R8_SNORM: Self = Self(0xD7);
    pub const A8B8G8R8_SINT: Self = Self(0xD8);
    pub const A8B8G8R8_UINT: Self = Self(0xD9);
    pub const R16G16_UNORM: Self = Self(0xDA);
    pub const R16G16_SNORM: Self = Self(0xDB);
    pub const R16G16_SINT: Self = Self(0xDC);
    pub const R16G16_UINT: Self = Self(0xDD);
    pub const R16G16_FLOAT: Self = Self(0xDE);
    pub const A2R10G10B10_UNORM: Self = Self(0xDF);
    pub const B10G11R11_FLOAT: Self = Self(0xE0);
    pub const R32_SINT: Self = Self(0xE3);
    pub const R32_UINT: Self = Self(0xE4);
    pub const R32_FLOAT: Self = Self(0xE5);
    pub const X8R8G8B8_UNORM: Self = Self(0xE6);
    pub const X8R8G8B8_SRGB: Self = Self(0xE7);
    pub const R5G6B5_UNORM: Self = Self(0xE8);
    pub const A1R5G5B5_UNORM: Self = Self(0xE9);
    pub const R8G8_UNORM: Self = Self(0xEA);
    pub const R8G8_SNORM: Self = Self(0xEB);
    pub const R8G8_SINT: Self = Self(0xEC);
    pub const R8G8_UINT: Self = Self(0xED);
    pub const R16_UNORM: Self = Self(0xEE);
    pub const R16_SNORM: Self = Self(0xEF);
    pub const R16_SINT: Self = Self(0xF0);
    pub const R16_UINT: Self = Self(0xF1);
    pub const R16_FLOAT: Self = Self(0xF2);
    pub const R8_UNORM: Self = Self(0xF3);
    pub const R8_SNORM: Self = Self(0xF4);
    pub const R8_SINT: Self = Self(0xF5);
    pub const R8_UINT: Self = Self(0xF6);
    pub const X1R5G5B5_UNORM: Self = Self(0xF8);
    pub const X8B8G8R8_UNORM: Self = Self(0xF9);
    pub const X8B8G8R8_SRGB: Self = Self(0xFA);
}

/// `DepthFormat` (gpu.h).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
#[repr(transparent)]
pub struct DepthFormat(pub u32);

impl DepthFormat {
    pub const Z32_FLOAT: Self = Self(0xA);
    pub const Z16_UNORM: Self = Self(0x13);
    pub const Z24_UNORM_S8_UINT: Self = Self(0x14);
    pub const X8Z24_UNORM: Self = Self(0x15);
    pub const S8Z24_UNORM: Self = Self(0x16);
    pub const S8_UINT: Self = Self(0x17);
    pub const V8Z24_UNORM: Self = Self(0x18);
    pub const Z32_FLOAT_X24S8_UINT: Self = Self(0x19);
}

/// `MsaaMode` (textures/texture.h).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Pod, Zeroable)]
#[repr(transparent)]
pub struct MsaaMode(pub u32);

impl MsaaMode {
    pub const Msaa1x1: Self = Self(0);
    pub const Msaa2x1: Self = Self(1);
    pub const Msaa2x2: Self = Self(2);
    pub const Msaa4x2: Self = Self(3);
    pub const Msaa4x2_D3D: Self = Self(4);
    pub const Msaa2x1_D3D: Self = Self(5);
    pub const Msaa4x4: Self = Self(6);
    pub const Msaa2x2_VC4: Self = Self(8);
    pub const Msaa2x2_VC12: Self = Self(9);
    pub const Msaa4x2_VC8: Self = Self(10);
    pub const Msaa4x2_VC24: Self = Self(11);
}
