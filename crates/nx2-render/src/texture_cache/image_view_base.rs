//! `video_core/texture_cache/image_view_base` (.h and.cpp) (upstream reference).
//!
//! SPDX-FileCopyrightText: Copyright 2025 Eden Emulator Project
//! SPDX-License-Identifier: GPL-3.0-or-later
//! SPDX-License-Identifier: GPL-2.0-or-later

use crate::cache_types::GPUVAddr;
use crate::compatible_formats::is_view_compatible;
use crate::flag_enum;
use crate::surface::PixelFormat;
use crate::texture_cache::image_info::ImageInfo;
use crate::texture_cache::image_view_info::ImageViewInfo;
use crate::texture_cache::types::{
    Extent3D, ImageId, ImageType, ImageViewType, NULL_IMAGE_ID, SubresourceRange,
};

#[derive(Clone, Copy, Debug, Default)]
pub struct NullImageViewParams;

flag_enum! {
    pub struct ImageViewFlagBits: u16 {
        PreemtiveDownload = 1 << 0,
        Strong = 1 << 1,
        Slice = 1 << 2,
        /// The host failed to create some of its handles; it is created again on its next lookup.
        CreationFailed = 1 << 3,
    }
}

#[derive(Clone, Debug)]
pub struct ImageViewBase {
    pub image_id: ImageId,
    pub gpu_addr: GPUVAddr,
    pub format: PixelFormat,
    pub r#type: ImageViewType,
    pub range: SubresourceRange,
    pub size: Extent3D,
    pub flags: ImageViewFlagBits,

    pub invalidation_tick: u64,
    pub modification_tick: u64,
}

impl ImageViewBase {
    /// `ImageViewBase(const ImageViewInfo&, const ImageInfo&, ImageId, GPUVAddr)`
    pub fn new(
        info: &ImageViewInfo,
        image_info: &ImageInfo,
        image_id: ImageId,
        addr: GPUVAddr,
    ) -> Self {
        debug_assert!(
            is_view_compatible(image_info.format, info.format, false, true),
            "Image view format {} is incompatible with image format {}",
            info.format,
            image_info.format
        );
        let level = info.range.base.level;
        let mut flags = ImageViewFlagBits::default();
        if image_info.forced_flushed {
            flags |= ImageViewFlagBits::PreemtiveDownload;
        }
        if image_info.r#type == ImageType::E3D && info.r#type != ImageViewType::E3D {
            flags |= ImageViewFlagBits::Slice;
        }
        Self {
            image_id,
            gpu_addr: addr,
            format: info.format,
            r#type: info.r#type,
            range: info.range,
            size: Extent3D {
                width: (image_info.size.width >> level).max(1),
                height: (image_info.size.height >> level).max(1),
                depth: (image_info.size.depth >> level).max(1),
            },
            flags,
            invalidation_tick: 0,
            modification_tick: 0,
        }
    }

    /// `ImageViewBase(const ImageInfo&, const ImageViewInfo&, GPUVAddr)`: a buffer view.
    pub fn new_buffer(info: &ImageInfo, view_info: &ImageViewInfo, addr: GPUVAddr) -> Self {
        debug_assert!(view_info.r#type == ImageViewType::Buffer, "Expected texture buffer");
        Self {
            gpu_addr: addr,
            format: info.format,
            r#type: ImageViewType::Buffer,
            size: Extent3D { width: info.size.width, height: 1, depth: 1 },
            ..Self::null()
        }
    }

    /// `ImageViewBase(const NullImageViewParams&)`
    pub fn null() -> Self {
        Self {
            image_id: NULL_IMAGE_ID,
            gpu_addr: 0,
            // The format of number 0.
            format: PixelFormat::A8B8G8R8_UNORM,
            r#type: ImageViewType::E1D,
            range: SubresourceRange::default(),
            size: Extent3D { width: 0, height: 0, depth: 0 },
            flags: ImageViewFlagBits::default(),
            invalidation_tick: 0,
            modification_tick: 0,
        }
    }

    pub fn is_buffer(&self) -> bool {
        self.r#type == ImageViewType::Buffer
    }

    pub fn supports_anisotropy(&self) -> bool {
        let has_mips = self.range.extent.levels > 1;
        let is_2d = self.r#type == ImageViewType::E2D || self.r#type == ImageViewType::E2DArray;
        if !has_mips || !is_2d {
            return false;
        }

        !matches!(
            self.format,
            PixelFormat::R8_UNORM
                | PixelFormat::R8_SNORM
                | PixelFormat::R8_SINT
                | PixelFormat::R8_UINT
                | PixelFormat::BC4_UNORM
                | PixelFormat::BC4_SNORM
                | PixelFormat::BC5_UNORM
                | PixelFormat::BC5_SNORM
                | PixelFormat::R32G32_FLOAT
                | PixelFormat::R32G32_SINT
                | PixelFormat::R32_FLOAT
                | PixelFormat::R16_FLOAT
                | PixelFormat::R16_UNORM
                | PixelFormat::R16_SNORM
                | PixelFormat::R16_UINT
                | PixelFormat::R16_SINT
                | PixelFormat::R16G16_UNORM
                | PixelFormat::R16G16_FLOAT
                | PixelFormat::R16G16_UINT
                | PixelFormat::R16G16_SINT
                | PixelFormat::R16G16_SNORM
                | PixelFormat::R8G8_UNORM
                | PixelFormat::R8G8_SNORM
                | PixelFormat::R8G8_SINT
                | PixelFormat::R8G8_UINT
                | PixelFormat::R32G32_UINT
                | PixelFormat::R32_UINT
                | PixelFormat::R32_SINT
                | PixelFormat::G4R4_UNORM
                // Depth formats
                | PixelFormat::D32_FLOAT
                | PixelFormat::D16_UNORM
                | PixelFormat::X8_D24_UNORM
                // Stencil formats
                | PixelFormat::S8_UINT
                // DepthStencil formats
                | PixelFormat::D24_UNORM_S8_UINT
                | PixelFormat::S8_UINT_D24_UNORM
                | PixelFormat::D32_FLOAT_S8_UINT
        )
    }
}
