//! `video_core/texture_cache/image_view_info` (.h and.cpp) (upstream reference).
//!
//! SPDX-FileCopyrightText: Copyright 2025 Eden Emulator Project
//! SPDX-License-Identifier: GPL-3.0-or-later
//! SPDX-License-Identifier: GPL-2.0-or-later

use crate::surface::PixelFormat;
use crate::texture_cache::types::{ImageViewType, SubresourceBase, SubresourceRange};
use crate::texture_cache::util::pixel_format_from_tic;
use crate::textures::texture::{SwizzleSource, TICEntry, TextureType};

/// Properties used to determine a image view
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ImageViewInfo {
    pub r#type: ImageViewType,
    pub format: PixelFormat,
    pub range: SubresourceRange,
    pub x_source: u8,
    pub y_source: u8,
    pub z_source: u8,
    pub w_source: u8,
}

const RENDER_TARGET_SWIZZLE: u8 = u8::MAX;

fn cast_swizzle(source: SwizzleSource) -> u8 {
    let casted = source.0 as u8;
    debug_assert!(u32::from(casted) == source.0);
    casted
}

impl Default for ImageViewInfo {
    fn default() -> Self {
        Self {
            r#type: ImageViewType::E1D,
            // The format of number 0.
            format: PixelFormat::A8B8G8R8_UNORM,
            range: SubresourceRange::default(),
            x_source: SwizzleSource::R.0 as u8,
            y_source: SwizzleSource::G.0 as u8,
            z_source: SwizzleSource::B.0 as u8,
            w_source: SwizzleSource::A.0 as u8,
        }
    }
}

impl ImageViewInfo {
    /// `ImageViewInfo(const TICEntry&, s32 base_layer)`
    pub fn from_tic(config: &TICEntry, base_layer: i32) -> Self {
        let mut info = Self {
            format: pixel_format_from_tic(config),
            x_source: cast_swizzle(config.x_source()),
            y_source: cast_swizzle(config.y_source()),
            z_source: cast_swizzle(config.z_source()),
            w_source: cast_swizzle(config.w_source()),
            ..Self::default()
        };
        info.range.base =
            SubresourceBase { level: config.res_min_mip_level() as i32, layer: base_layer };
        info.range.extent.levels =
            config.res_max_mip_level() as i32 - config.res_min_mip_level() as i32 + 1;
        let mut tex_type = config.texture_type();
        if config.depth() > 1 || base_layer != 0 {
            tex_type = match tex_type {
                TextureType::Texture1D => TextureType::Texture1DArray,
                TextureType::Texture2D => TextureType::Texture2DArray,
                TextureType::TextureCubemap => TextureType::TextureCubeArray,
                other => other,
            };
        }
        let depth = config.depth() as i32;
        match tex_type {
            TextureType::Texture1D => {
                debug_assert!(config.height() == 1);
                debug_assert!(config.depth() == 1);
                info.r#type = ImageViewType::E1D;
            }
            TextureType::Texture1DArray => {
                debug_assert!(config.height() == 1);
                info.r#type = ImageViewType::E1DArray;
                info.range.extent.layers = depth;
            }
            TextureType::Texture2D | TextureType::Texture2DNoMipmap => {
                debug_assert!(config.depth() == 1);
                info.r#type = if config.normalized_coords() != 0 {
                    ImageViewType::E2D
                } else {
                    ImageViewType::Rect
                };
            }
            TextureType::Texture2DArray => {
                info.r#type = ImageViewType::E2DArray;
                info.range.extent.layers = depth;
            }
            TextureType::TextureCubemap => {
                debug_assert!(config.depth() == 1);
                info.r#type = ImageViewType::Cube;
                info.range.extent.layers = 6;
            }
            TextureType::TextureCubeArray => {
                info.r#type = ImageViewType::CubeArray;
                info.range.extent.layers = depth * 6;
            }
            TextureType::Texture3D => info.r#type = ImageViewType::E3D,
            TextureType::Texture1DBuffer => info.r#type = ImageViewType::Buffer,
            _ => debug_assert!(false, "Invalid texture_type={}", tex_type.0),
        }
        info
    }

    /// `ImageViewInfo(ImageViewType, PixelFormat, SubresourceRange)`
    pub const fn new(r#type: ImageViewType, format: PixelFormat, range: SubresourceRange) -> Self {
        Self {
            r#type,
            format,
            range,
            x_source: RENDER_TARGET_SWIZZLE,
            y_source: RENDER_TARGET_SWIZZLE,
            z_source: RENDER_TARGET_SWIZZLE,
            w_source: RENDER_TARGET_SWIZZLE,
        }
    }

    pub const fn is_render_target(&self) -> bool {
        self.x_source == RENDER_TARGET_SWIZZLE
            && self.y_source == RENDER_TARGET_SWIZZLE
            && self.z_source == RENDER_TARGET_SWIZZLE
            && self.w_source == RENDER_TARGET_SWIZZLE
    }

    pub const fn swizzle(&self) -> [SwizzleSource; 4] {
        [
            SwizzleSource(self.x_source as u32),
            SwizzleSource(self.y_source as u32),
            SwizzleSource(self.z_source as u32),
            SwizzleSource(self.w_source as u32),
        ]
    }
}
