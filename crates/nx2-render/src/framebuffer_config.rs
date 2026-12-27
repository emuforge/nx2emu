//! `video_core/framebuffer_config` (.h,.cpp) (upstream reference), with the `BufferTransformFlags` and `Common::Rectangle<int>` that it
//! uses.
//!
//! Left out: `FilterLayerStack` and `layer_stack_mask` (framebuffer_config.cpp:14-33), which only the screenshots and the
//! captures of applets read, and `linear_unit_luminance`, which only an HDR display uses.
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-License-Identifier: GPL-2.0-or-later

use crate::cache_types::DAddr;
pub use crate::surface::android::PixelFormat;
use crate::vulkan_common::vulkan_wrapper::log_warning;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BlendMode {
    #[default]
    Opaque,
    Premultiplied,
    Coverage,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ColorSpace {
    /// Presented as sRGB.
    #[default]
    RGB709,
    RGB2020_PQ,
    RGB709_Linear,
}

/// `Service::android::BufferTransformFlags`
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(transparent)]
pub struct BufferTransformFlags(pub u32);

#[allow(non_upper_case_globals)]
impl BufferTransformFlags {
    /// No transform flags are set
    pub const Unset: Self = Self(0x00);
    /// Flip source image horizontally (around the vertical axis)
    pub const FlipH: Self = Self(0x01);
    /// Flip source image vertically (around the horizontal axis)
    pub const FlipV: Self = Self(0x02);
    /// Rotate source image 90 degrees clockwise
    pub const Rotate90: Self = Self(0x04);
    /// Rotate source image 180 degrees
    pub const Rotate180: Self = Self(0x03);
    /// Rotate source image 270 degrees clockwise
    pub const Rotate270: Self = Self(0x07);

    #[must_use]
    pub const fn has(self, flags: Self) -> bool {
        self.0 & flags.0 != 0
    }
}

/// `Common::Rectangle<T>`
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Rectangle<T> {
    pub left: T,
    pub top: T,
    pub right: T,
    pub bottom: T,
}

impl Rectangle<i32> {
    #[must_use]
    pub const fn get_width(&self) -> i32 {
        (self.right - self.left).abs()
    }

    #[must_use]
    pub const fn get_height(&self) -> i32 {
        (self.bottom - self.top).abs()
    }

    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.get_width() <= 0 || self.get_height() <= 0
    }
}

/// Struct describing framebuffer configuration
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FramebufferConfig {
    pub address: DAddr,
    pub offset: u32,
    pub width: u32,
    pub height: u32,
    pub stride: u32,
    pub pixel_format: PixelFormat,
    pub transform_flags: BufferTransformFlags,
    pub crop_rect: Rectangle<i32>,
    pub blending: BlendMode,
    pub native_tiling: bool,
    pub color_space: ColorSpace,
}

#[must_use]
pub fn normalize_crop(
    framebuffer: &FramebufferConfig,
    texture_width: u32,
    texture_height: u32,
) -> Rectangle<f32> {
    let (mut left, mut top, mut right, mut bottom);

    if !framebuffer.crop_rect.is_empty() {
        // If crop rectangle is not empty, apply properties from rectangle.
        left = framebuffer.crop_rect.left as f32;
        top = framebuffer.crop_rect.top as f32;
        right = framebuffer.crop_rect.right as f32;
        bottom = framebuffer.crop_rect.bottom as f32;
    } else {
        // Otherwise, fall back to framebuffer dimensions.
        left = 0.0;
        top = 0.0;
        right = framebuffer.width as f32;
        bottom = framebuffer.height as f32;
    }

    // Apply transformation flags.
    let framebuffer_transform_flags = framebuffer.transform_flags;

    if framebuffer_transform_flags.has(BufferTransformFlags::FlipH) {
        // Switch left and right.
        std::mem::swap(&mut left, &mut right);
    }
    if framebuffer_transform_flags.has(BufferTransformFlags::FlipV) {
        // Switch top and bottom.
        std::mem::swap(&mut top, &mut bottom);
    }

    let others = framebuffer_transform_flags.0
        & !(BufferTransformFlags::FlipH.0 | BufferTransformFlags::FlipV.0);
    if others != 0 {
        log_warning!("Unsupported framebuffer_transform_flags={others}");
    }

    // Normalize coordinate space.
    left /= texture_width as f32;
    top /= texture_height as f32;
    right /= texture_width as f32;
    bottom /= texture_height as f32;

    Rectangle { left, top, right, bottom }
}
