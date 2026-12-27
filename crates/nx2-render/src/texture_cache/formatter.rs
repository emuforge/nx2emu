//! `video_core/texture_cache/formatter` (.h and.cpp) (upstream reference).
//!
//! SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
//! SPDX-License-Identifier: GPL-3.0-or-later
//! SPDX-License-Identifier: GPL-2.0-or-later

use std::fmt;

use crate::cache_types::GPUVAddr;
use crate::surface::PixelFormat;
use crate::texture_cache::image_base::ImageBase;
use crate::texture_cache::image_view_base::ImageViewBase;
use crate::texture_cache::render_targets::RenderTargets;
use crate::texture_cache::samples_helper::samples_log2;
use crate::texture_cache::types::{Extent3D, ImageType, ImageViewType};

impl fmt::Display for PixelFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.pad(&format!("{self:?}"))
    }
}

impl fmt::Display for ImageType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.pad(match self {
            Self::E1D => "1D",
            Self::E2D => "2D",
            Self::E3D => "3D",
            Self::Linear => "Linear",
            Self::Buffer => "Buffer",
        })
    }
}

impl fmt::Display for Extent3D {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{{{}, {}, {}}}", self.width, self.height, self.depth)
    }
}

/// `Name(const ImageBase&)`
pub fn name_image(image: &ImageBase) -> String {
    let gpu_addr = image.gpu_addr;
    let info = &image.info;
    let mut width = info.size.width;
    let mut height = info.size.height;
    let depth = info.size.depth;
    let num_layers = info.resources.layers;
    let num_levels = info.resources.levels;
    let mut resource = String::new();
    if info.num_samples > 1 {
        let (samples_x, samples_y) = samples_log2(info.num_samples as i32);
        width >>= samples_x;
        height >>= samples_y;
        resource += &format!(":{}xMSAA", info.num_samples);
    }
    if num_layers > 1 {
        resource += &format!(":L{num_layers}");
    }
    if num_levels > 1 {
        resource += &format!(":M{num_levels}");
    }
    match info.r#type {
        ImageType::E1D => format!("Image 1D {gpu_addr:#x} {width}{resource}"),
        ImageType::E2D => format!("Image 2D {gpu_addr:#x} {width}x{height}{resource}"),
        ImageType::E3D => format!("Image 2D {gpu_addr:#x} {width}x{height}x{depth}{resource}"),
        ImageType::Linear => format!("Image Linear {gpu_addr:#x} {width}x{height}"),
        ImageType::Buffer => format!("Buffer {:#x} {}", image.gpu_addr, info.size.width),
    }
}

/// `Name(const ImageViewBase&, GPUVAddr)`
pub fn name_image_view(image_view: &ImageViewBase, addr: GPUVAddr) -> String {
    let width = image_view.size.width;
    let height = image_view.size.height;
    let depth = image_view.size.depth;
    let num_levels = image_view.range.extent.levels;
    let num_layers = image_view.range.extent.layers;

    let level = if num_levels > 1 { format!(":{num_levels}") } else { String::new() };
    match image_view.r#type {
        ImageViewType::E1D => format!("ImageView 1D {addr:#x} {width}{level}"),
        ImageViewType::E2D => format!("ImageView 2D {addr:#x} {width}x{height}{level}"),
        ImageViewType::Cube => format!("ImageView Cube {addr:#x} {width}x{height}{level}"),
        ImageViewType::E3D => format!("ImageView 3D {addr:#x} {width}x{height}x{depth}{level}"),
        ImageViewType::E1DArray => {
            format!("ImageView 1DArray {addr:#x} {width}{level}|{num_layers}")
        }
        ImageViewType::E2DArray => {
            format!("ImageView 2DArray {addr:#x} {width}x{height}{level}|{num_layers}")
        }
        ImageViewType::CubeArray => {
            format!("ImageView CubeArray {addr:#x} {width}x{height}{level}|{num_layers}")
        }
        ImageViewType::Rect => format!("ImageView Rect {addr:#x} {width}x{height}{level}"),
        ImageViewType::Buffer => format!("BufferView {addr:#x} {width}"),
    }
}

/// `Name(const RenderTargets&)`
pub fn name_render_targets(render_targets: &RenderTargets) -> String {
    let num_color = render_targets.color_buffer_ids.iter().filter(|id| id.is_valid()).count();
    let debug_prefix = if render_targets.depth_buffer_id.is_valid() {
        if num_color > 0 { "R" } else { "Z" }
    } else if num_color > 0 {
        "C"
    } else {
        "X"
    };
    let size = render_targets.size;
    if num_color > 0 {
        format!("Framebuffer {debug_prefix}{num_color} {}x{}", size.width, size.height)
    } else {
        format!("Framebuffer {debug_prefix} {}x{}", size.width, size.height)
    }
}
