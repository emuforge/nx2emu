// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-FileCopyrightText: 2014 Citra Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

//! `video_core/surface` (.h and.cpp) (upstream reference).
#![allow(non_camel_case_types)]

use std::collections::BTreeSet;
use std::sync::Mutex;

use crate::common::settings::{self, AstcRecompression};
use crate::gpu::{DepthFormat, RenderTargetFormat};
use crate::textures::texture::TextureType;

/// `Service::android::PixelFormat` (core/hle/service/nvnflinger/pixel_format.h): any word a game hands in.
pub mod android {
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    #[repr(transparent)]
    pub struct PixelFormat(pub u32);

    #[allow(non_upper_case_globals)]
    impl PixelFormat {
        pub const NoFormat: Self = Self(0);
        pub const Rgba8888: Self = Self(1);
        pub const Rgbx8888: Self = Self(2);
        pub const Rgb888: Self = Self(3);
        pub const Rgb565: Self = Self(4);
        pub const Bgra8888: Self = Self(5);
        pub const Rgba5551: Self = Self(6);
        pub const Rgba4444: Self = Self(7);
        pub const RgbaFp16: Self = Self(22);
        pub const Rgba1010102: Self = Self(43);
    }
}

/// `PIXEL_FORMAT_LIST`: name, block width, block height, bits per block.
macro_rules! pixel_format_list {
    ($apply:ident) => {
        $apply! {
            (A8B8G8R8_UNORM, 1, 1, 32),
            (A8B8G8R8_SNORM, 1, 1, 32),
            (A8B8G8R8_SINT, 1, 1, 32),
            (A8B8G8R8_UINT, 1, 1, 32),
            (R5G6B5_UNORM, 1, 1, 16),
            (B5G6R5_UNORM, 1, 1, 16),
            (A1R5G5B5_UNORM, 1, 1, 16),
            (A2B10G10R10_UNORM, 1, 1, 32),
            (A2B10G10R10_UINT, 1, 1, 32),
            (A2R10G10B10_UNORM, 1, 1, 32),
            (A1B5G5R5_UNORM, 1, 1, 16),
            (A5B5G5R1_UNORM, 1, 1, 16),
            (R8_UNORM, 1, 1, 8),
            (R8_SNORM, 1, 1, 8),
            (R8_SINT, 1, 1, 8),
            (R8_UINT, 1, 1, 8),
            (R16G16B16A16_FLOAT, 1, 1, 64),
            (R16G16B16A16_UNORM, 1, 1, 64),
            (R16G16B16A16_SNORM, 1, 1, 64),
            (R16G16B16A16_SINT, 1, 1, 64),
            (R16G16B16A16_UINT, 1, 1, 64),
            (B10G11R11_FLOAT, 1, 1, 32),
            (R32G32B32A32_UINT, 1, 1, 128),
            (BC1_RGBA_UNORM, 4, 4, 64),
            (BC2_UNORM, 4, 4, 128),
            (BC3_UNORM, 4, 4, 128),
            (BC4_UNORM, 4, 4, 64),
            (BC4_SNORM, 4, 4, 64),
            (BC5_UNORM, 4, 4, 128),
            (BC5_SNORM, 4, 4, 128),
            (BC7_UNORM, 4, 4, 128),
            (BC6H_UFLOAT, 4, 4, 128),
            (BC6H_SFLOAT, 4, 4, 128),
            (ASTC_2D_4X4_UNORM, 4, 4, 128),
            (B8G8R8A8_UNORM, 1, 1, 32),
            (R32G32B32A32_FLOAT, 1, 1, 128),
            (R32G32B32A32_SINT, 1, 1, 128),
            (R32G32_FLOAT, 1, 1, 64),
            (R32G32_SINT, 1, 1, 64),
            (R32_FLOAT, 1, 1, 32),
            (R16_FLOAT, 1, 1, 16),
            (R16_UNORM, 1, 1, 16),
            (R16_SNORM, 1, 1, 16),
            (R16_UINT, 1, 1, 16),
            (R16_SINT, 1, 1, 16),
            (R16G16_UNORM, 1, 1, 32),
            (R16G16_FLOAT, 1, 1, 32),
            (R16G16_UINT, 1, 1, 32),
            (R16G16_SINT, 1, 1, 32),
            (R16G16_SNORM, 1, 1, 32),
            (R32G32B32_FLOAT, 1, 1, 96),
            (A8B8G8R8_SRGB, 1, 1, 32),
            (R8G8_UNORM, 1, 1, 16),
            (R8G8_SNORM, 1, 1, 16),
            (R8G8_SINT, 1, 1, 16),
            (R8G8_UINT, 1, 1, 16),
            (R32G32_UINT, 1, 1, 64),
            (R16G16B16X16_FLOAT, 1, 1, 64),
            (R32_UINT, 1, 1, 32),
            (R32_SINT, 1, 1, 32),
            (ASTC_2D_8X8_UNORM, 8, 8, 128),
            (ASTC_2D_8X5_UNORM, 8, 5, 128),
            (ASTC_2D_5X4_UNORM, 5, 4, 128),
            (B8G8R8A8_SRGB, 1, 1, 32),
            (BC1_RGBA_SRGB, 4, 4, 64),
            (BC2_SRGB, 4, 4, 128),
            (BC3_SRGB, 4, 4, 128),
            (BC7_SRGB, 4, 4, 128),
            (A4B4G4R4_UNORM, 1, 1, 16),
            (G4R4_UNORM, 1, 1, 8),
            (ASTC_2D_4X4_SRGB, 4, 4, 128),
            (ASTC_2D_8X8_SRGB, 8, 8, 128),
            (ASTC_2D_8X5_SRGB, 8, 5, 128),
            (ASTC_2D_5X4_SRGB, 5, 4, 128),
            (ASTC_2D_5X5_UNORM, 5, 5, 128),
            (ASTC_2D_5X5_SRGB, 5, 5, 128),
            (ASTC_2D_10X8_UNORM, 10, 8, 128),
            (ASTC_2D_10X8_SRGB, 10, 8, 128),
            (ASTC_2D_6X6_UNORM, 6, 6, 128),
            (ASTC_2D_6X6_SRGB, 6, 6, 128),
            (ASTC_2D_10X6_UNORM, 10, 6, 128),
            (ASTC_2D_10X6_SRGB, 10, 6, 128),
            (ASTC_2D_10X5_UNORM, 10, 5, 128),
            (ASTC_2D_10X5_SRGB, 10, 5, 128),
            (ASTC_2D_10X10_UNORM, 10, 10, 128),
            (ASTC_2D_10X10_SRGB, 10, 10, 128),
            (ASTC_2D_12X10_UNORM, 12, 10, 128),
            (ASTC_2D_12X10_SRGB, 12, 10, 128),
            (ASTC_2D_12X12_UNORM, 12, 12, 128),
            (ASTC_2D_12X12_SRGB, 12, 12, 128),
            (ASTC_2D_8X6_UNORM, 8, 6, 128),
            (ASTC_2D_8X6_SRGB, 8, 6, 128),
            (ASTC_2D_6X5_UNORM, 6, 5, 128),
            (ASTC_2D_6X5_SRGB, 6, 5, 128),
            (E5B9G9R9_FLOAT, 1, 1, 32),
            (ETC2_RGB_UNORM, 4, 4, 64),
            (ETC2_RGBA_UNORM, 4, 4, 128),
            (ETC2_RGB_PTA_UNORM, 4, 4, 64),
            (ETC2_RGB_SRGB, 4, 4, 64),
            (ETC2_RGBA_SRGB, 4, 4, 128),
            (ETC2_RGB_PTA_SRGB, 4, 4, 64),
            (EAC_R11_UNORM, 4, 4, 64),
            (EAC_R11_SNORM, 4, 4, 64),
            (EAC_R11G11_UNORM, 4, 4, 128),
            (EAC_R11G11_SNORM, 4, 4, 128),
            // Depth formats
            (D32_FLOAT, 1, 1, 32),
            (D16_UNORM, 1, 1, 16),
            (X8_D24_UNORM, 1, 1, 32),
            // Stencil formats
            (S8_UINT, 1, 1, 8),
            // DepthStencil formats
            (D24_UNORM_S8_UINT, 1, 1, 32),
            (S8_UINT_D24_UNORM, 1, 1, 32),
            (D32_FLOAT_S8_UINT, 1, 1, 64),
        }
    };
}

macro_rules! define_pixel_format {
    ($(($name:ident, $width:expr, $height:expr, $bits:expr),)*) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
        #[repr(u32)]
        pub enum PixelFormat {
            $($name,)*
            Invalid = 255,
        }

        /// Every format in the order of its number, for lookups by index.
        pub const PIXEL_FORMATS: &[PixelFormat] = &[$(PixelFormat::$name,)*];

        pub const fn default_block_width(format: PixelFormat) -> u32 {
            match format {
                $(PixelFormat::$name => $width,)*
                PixelFormat::Invalid => unreachable!(),
            }
        }

        pub const fn default_block_height(format: PixelFormat) -> u32 {
            match format {
                $(PixelFormat::$name => $height,)*
                PixelFormat::Invalid => unreachable!(),
            }
        }

        pub const fn bits_per_block(format: PixelFormat) -> u32 {
            match format {
                $(PixelFormat::$name => $bits,)*
                PixelFormat::Invalid => unreachable!(),
            }
        }
    };
}

pixel_format_list!(define_pixel_format);

impl PixelFormat {
    /// `static_cast<PixelFormat>`
    #[must_use]
    pub fn from_number(number: u32) -> Self {
        PIXEL_FORMATS.get(number as usize).copied().unwrap_or(Self::Invalid)
    }
}

/// `PixelFormat{}` is the format with the number 0.
impl Default for PixelFormat {
    fn default() -> Self {
        PixelFormat::A8B8G8R8_UNORM
    }
}

// The C++ enum gives these names to numbers that other formats have, which a Rust enum cannot.
impl PixelFormat {
    pub const MAX_COLOR_FORMAT: u32 = PixelFormat::D32_FLOAT as u32;
    pub const MAX_DEPTH_FORMAT: u32 = PixelFormat::S8_UINT as u32;
    pub const MAX_STENCIL_FORMAT: u32 = PixelFormat::D24_UNORM_S8_UINT as u32;
    pub const MAX_DEPTH_STENCIL_FORMAT: u32 = PixelFormat::D32_FLOAT_S8_UINT as u32 + 1;
    pub const MAX: u32 = Self::MAX_DEPTH_STENCIL_FORMAT;
}
pub const MAX_PIXEL_FORMAT: usize = PixelFormat::MAX as usize;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SurfaceType {
    ColorTexture = 0,
    Depth = 1,
    Stencil = 2,
    DepthStencil = 3,
    Invalid = 4,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SurfaceTarget {
    Texture1D,
    TextureBuffer,
    Texture2D,
    Texture3D,
    Texture1DArray,
    Texture2DArray,
    TextureCubemap,
    TextureCubeArray,
}

/// Returns the sizer in bytes of the specified pixel format
pub const fn bytes_per_block(pixel_format: PixelFormat) -> u32 {
    bits_per_block(pixel_format) / u8::BITS
}

pub fn surface_target_from_texture_type(texture_type: TextureType) -> SurfaceTarget {
    match texture_type {
        TextureType::Texture1D => SurfaceTarget::Texture1D,
        TextureType::Texture1DBuffer => SurfaceTarget::TextureBuffer,
        TextureType::Texture2D | TextureType::Texture2DNoMipmap => SurfaceTarget::Texture2D,
        TextureType::Texture3D => SurfaceTarget::Texture3D,
        TextureType::TextureCubemap => SurfaceTarget::TextureCubemap,
        TextureType::TextureCubeArray => SurfaceTarget::TextureCubeArray,
        TextureType::Texture1DArray => SurfaceTarget::Texture1DArray,
        TextureType::Texture2DArray => SurfaceTarget::Texture2DArray,
        #[allow(unreachable_patterns)]
        _ => {
            eprintln!("Unimplemented texture_type={texture_type:?}");
            SurfaceTarget::Texture2D
        }
    }
}

pub fn surface_target_is_layered(target: SurfaceTarget) -> bool {
    match target {
        SurfaceTarget::Texture1D
        | SurfaceTarget::TextureBuffer
        | SurfaceTarget::Texture2D
        | SurfaceTarget::Texture3D => false,
        SurfaceTarget::Texture1DArray
        | SurfaceTarget::Texture2DArray
        | SurfaceTarget::TextureCubemap
        | SurfaceTarget::TextureCubeArray => true,
    }
}

pub fn surface_target_is_array(target: SurfaceTarget) -> bool {
    match target {
        SurfaceTarget::Texture1D
        | SurfaceTarget::TextureBuffer
        | SurfaceTarget::Texture2D
        | SurfaceTarget::Texture3D
        | SurfaceTarget::TextureCubemap => false,
        SurfaceTarget::Texture1DArray
        | SurfaceTarget::Texture2DArray
        | SurfaceTarget::TextureCubeArray => true,
    }
}

pub fn pixel_format_from_depth_format(format: DepthFormat) -> PixelFormat {
    match format {
        DepthFormat::Z24_UNORM_S8_UINT => PixelFormat::S8_UINT_D24_UNORM,
        DepthFormat::S8Z24_UNORM => PixelFormat::D24_UNORM_S8_UINT,
        DepthFormat::Z32_FLOAT => PixelFormat::D32_FLOAT,
        DepthFormat::Z16_UNORM => PixelFormat::D16_UNORM,
        DepthFormat::S8_UINT => PixelFormat::S8_UINT,
        DepthFormat::Z32_FLOAT_X24S8_UINT => PixelFormat::D32_FLOAT_S8_UINT,
        DepthFormat::X8Z24_UNORM => PixelFormat::X8_D24_UNORM,
        _ => {
            eprintln!("Unimplemented format={format:?}");
            PixelFormat::S8_UINT_D24_UNORM
        }
    }
}

/// Returns `None` when the format is not decoded. Callers that compute a byte size from the result must use this and
/// skip the work, because the fallback below guesses 4 bytes per pixel and a wrong guess makes a pitch linear copy
/// read past the end of the source.
#[must_use]
pub fn try_pixel_format_from_render_target_format(
    format: RenderTargetFormat,
) -> Option<PixelFormat> {
    match format {
        RenderTargetFormat::R32G32B32A32_FLOAT | RenderTargetFormat::R32G32B32X32_FLOAT => {
            Some(PixelFormat::R32G32B32A32_FLOAT)
        }
        RenderTargetFormat::R32G32B32A32_SINT | RenderTargetFormat::R32G32B32X32_SINT => {
            Some(PixelFormat::R32G32B32A32_SINT)
        }
        RenderTargetFormat::R32G32B32A32_UINT | RenderTargetFormat::R32G32B32X32_UINT => {
            Some(PixelFormat::R32G32B32A32_UINT)
        }
        RenderTargetFormat::R16G16B16A16_UNORM => Some(PixelFormat::R16G16B16A16_UNORM),
        RenderTargetFormat::R16G16B16A16_SNORM => Some(PixelFormat::R16G16B16A16_SNORM),
        RenderTargetFormat::R16G16B16A16_SINT => Some(PixelFormat::R16G16B16A16_SINT),
        RenderTargetFormat::R16G16B16A16_UINT => Some(PixelFormat::R16G16B16A16_UINT),
        RenderTargetFormat::R16G16B16A16_FLOAT => Some(PixelFormat::R16G16B16A16_FLOAT),
        RenderTargetFormat::R32G32_FLOAT => Some(PixelFormat::R32G32_FLOAT),
        RenderTargetFormat::R32G32_SINT => Some(PixelFormat::R32G32_SINT),
        RenderTargetFormat::R32G32_UINT => Some(PixelFormat::R32G32_UINT),
        RenderTargetFormat::R16G16B16X16_FLOAT => Some(PixelFormat::R16G16B16X16_FLOAT),
        RenderTargetFormat::A8R8G8B8_UNORM | RenderTargetFormat::X8R8G8B8_UNORM => {
            Some(PixelFormat::B8G8R8A8_UNORM)
        }
        RenderTargetFormat::A8R8G8B8_SRGB | RenderTargetFormat::X8R8G8B8_SRGB => {
            Some(PixelFormat::B8G8R8A8_SRGB)
        }
        RenderTargetFormat::A2B10G10R10_UNORM => Some(PixelFormat::A2B10G10R10_UNORM),
        RenderTargetFormat::A2B10G10R10_UINT => Some(PixelFormat::A2B10G10R10_UINT),
        RenderTargetFormat::A2R10G10B10_UNORM => Some(PixelFormat::A2R10G10B10_UNORM),
        RenderTargetFormat::A8B8G8R8_UNORM | RenderTargetFormat::X8B8G8R8_UNORM => {
            Some(PixelFormat::A8B8G8R8_UNORM)
        }
        RenderTargetFormat::A8B8G8R8_SRGB | RenderTargetFormat::X8B8G8R8_SRGB => {
            Some(PixelFormat::A8B8G8R8_SRGB)
        }
        RenderTargetFormat::A8B8G8R8_SNORM => Some(PixelFormat::A8B8G8R8_SNORM),
        RenderTargetFormat::A8B8G8R8_SINT => Some(PixelFormat::A8B8G8R8_SINT),
        RenderTargetFormat::A8B8G8R8_UINT => Some(PixelFormat::A8B8G8R8_UINT),
        RenderTargetFormat::R16G16_UNORM => Some(PixelFormat::R16G16_UNORM),
        RenderTargetFormat::R16G16_SNORM => Some(PixelFormat::R16G16_SNORM),
        RenderTargetFormat::R16G16_SINT => Some(PixelFormat::R16G16_SINT),
        RenderTargetFormat::R16G16_UINT => Some(PixelFormat::R16G16_UINT),
        RenderTargetFormat::R16G16_FLOAT => Some(PixelFormat::R16G16_FLOAT),
        RenderTargetFormat::B10G11R11_FLOAT => Some(PixelFormat::B10G11R11_FLOAT),
        RenderTargetFormat::R32_SINT => Some(PixelFormat::R32_SINT),
        RenderTargetFormat::R32_UINT => Some(PixelFormat::R32_UINT),
        RenderTargetFormat::R32_FLOAT => Some(PixelFormat::R32_FLOAT),
        RenderTargetFormat::R5G6B5_UNORM => Some(PixelFormat::R5G6B5_UNORM),
        RenderTargetFormat::A1R5G5B5_UNORM | RenderTargetFormat::X1R5G5B5_UNORM => {
            Some(PixelFormat::A1R5G5B5_UNORM)
        }
        RenderTargetFormat::R8G8_UNORM => Some(PixelFormat::R8G8_UNORM),
        RenderTargetFormat::R8G8_SNORM => Some(PixelFormat::R8G8_SNORM),
        RenderTargetFormat::R8G8_SINT => Some(PixelFormat::R8G8_SINT),
        RenderTargetFormat::R8G8_UINT => Some(PixelFormat::R8G8_UINT),
        RenderTargetFormat::R16_UNORM => Some(PixelFormat::R16_UNORM),
        RenderTargetFormat::R16_SNORM => Some(PixelFormat::R16_SNORM),
        RenderTargetFormat::R16_SINT => Some(PixelFormat::R16_SINT),
        RenderTargetFormat::R16_UINT => Some(PixelFormat::R16_UINT),
        RenderTargetFormat::R16_FLOAT => Some(PixelFormat::R16_FLOAT),
        RenderTargetFormat::R8_UNORM => Some(PixelFormat::R8_UNORM),
        RenderTargetFormat::R8_SNORM => Some(PixelFormat::R8_SNORM),
        RenderTargetFormat::R8_SINT => Some(PixelFormat::R8_SINT),
        RenderTargetFormat::R8_UINT => Some(PixelFormat::R8_UINT),
        // The caller decides what to do with a format we cannot decode. Fermi2D has to skip the copy.
        _ => None,
    }
}

pub fn pixel_format_from_render_target_format(format: RenderTargetFormat) -> PixelFormat {
    if let Some(decoded) = try_pixel_format_from_render_target_format(format) {
        return decoded;
    }
    // An unrecognised format here usually means a caller passed a surface descriptor whose format field was not
    // decoded, not that the format itself is impossible. Log a bounded number of distinct values and fall back,
    // exactly as the decoded cases do.
    static LOGGED: Mutex<BTreeSet<u32>> = Mutex::new(BTreeSet::new());
    {
        let mut logged = LOGGED.lock().expect("surface log mutex");
        let raw = format.0;
        if logged.len() < 8 && logged.insert(raw) {
            eprintln!("Unimplemented format={raw} ({raw:#x}), using A8B8G8R8_UNORM");
        }
    }
    PixelFormat::A8B8G8R8_UNORM
}

pub fn pixel_format_from_gpu_pixel_format(format: android::PixelFormat) -> PixelFormat {
    match format {
        android::PixelFormat::Rgba8888 | android::PixelFormat::Rgbx8888 => {
            PixelFormat::A8B8G8R8_UNORM
        }
        android::PixelFormat::Rgb565 => PixelFormat::R5G6B5_UNORM,
        android::PixelFormat::Bgra8888 => PixelFormat::B8G8R8A8_UNORM,
        android::PixelFormat::Rgba1010102 => PixelFormat::A2B10G10R10_UNORM,
        android::PixelFormat::RgbaFp16 => PixelFormat::R16G16B16A16_FLOAT,
        _ => {
            eprintln!("Unimplemented format={format:?}");
            PixelFormat::A8B8G8R8_UNORM
        }
    }
}

pub fn get_format_type(pixel_format: PixelFormat) -> SurfaceType {
    let number = pixel_format as u32;
    if number < PixelFormat::MAX_COLOR_FORMAT {
        return SurfaceType::ColorTexture;
    }
    if number < PixelFormat::MAX_DEPTH_FORMAT {
        return SurfaceType::Depth;
    }
    if number < PixelFormat::MAX_STENCIL_FORMAT {
        return SurfaceType::Stencil;
    }
    if number < PixelFormat::MAX_DEPTH_STENCIL_FORMAT {
        return SurfaceType::DepthStencil;
    }

    // TODO(Subv): Implement the other formats
    debug_assert!(false);

    SurfaceType::Invalid
}

pub fn has_alpha(pixel_format: PixelFormat) -> bool {
    match pixel_format {
        PixelFormat::A8B8G8R8_UNORM
        | PixelFormat::A8B8G8R8_SNORM
        | PixelFormat::A8B8G8R8_SINT
        | PixelFormat::A8B8G8R8_UINT
        | PixelFormat::A1R5G5B5_UNORM
        | PixelFormat::A2B10G10R10_UNORM
        | PixelFormat::A2B10G10R10_UINT
        | PixelFormat::A2R10G10B10_UNORM
        | PixelFormat::A1B5G5R5_UNORM
        | PixelFormat::A5B5G5R1_UNORM
        | PixelFormat::R16G16B16A16_FLOAT
        | PixelFormat::R16G16B16A16_UNORM
        | PixelFormat::R16G16B16A16_SNORM
        | PixelFormat::R16G16B16A16_SINT
        | PixelFormat::R16G16B16A16_UINT
        | PixelFormat::R32G32B32A32_UINT
        | PixelFormat::BC1_RGBA_UNORM
        | PixelFormat::B8G8R8A8_UNORM
        | PixelFormat::R32G32B32A32_FLOAT
        | PixelFormat::R32G32B32A32_SINT
        | PixelFormat::A8B8G8R8_SRGB
        | PixelFormat::B8G8R8A8_SRGB
        | PixelFormat::BC1_RGBA_SRGB
        | PixelFormat::A4B4G4R4_UNORM
        | PixelFormat::BC2_SRGB
        | PixelFormat::BC2_UNORM
        | PixelFormat::BC3_SRGB
        | PixelFormat::BC3_UNORM
        | PixelFormat::BC7_SRGB
        | PixelFormat::BC7_UNORM => true,
        _ => false,
    }
}

pub fn is_pixel_format_astc(format: PixelFormat) -> bool {
    match format {
        PixelFormat::ASTC_2D_4X4_UNORM
        | PixelFormat::ASTC_2D_5X4_UNORM
        | PixelFormat::ASTC_2D_5X5_UNORM
        | PixelFormat::ASTC_2D_8X8_UNORM
        | PixelFormat::ASTC_2D_8X5_UNORM
        | PixelFormat::ASTC_2D_4X4_SRGB
        | PixelFormat::ASTC_2D_5X4_SRGB
        | PixelFormat::ASTC_2D_5X5_SRGB
        | PixelFormat::ASTC_2D_8X8_SRGB
        | PixelFormat::ASTC_2D_8X5_SRGB
        | PixelFormat::ASTC_2D_10X8_UNORM
        | PixelFormat::ASTC_2D_10X8_SRGB
        | PixelFormat::ASTC_2D_6X6_UNORM
        | PixelFormat::ASTC_2D_6X6_SRGB
        | PixelFormat::ASTC_2D_10X6_UNORM
        | PixelFormat::ASTC_2D_10X6_SRGB
        | PixelFormat::ASTC_2D_10X5_UNORM
        | PixelFormat::ASTC_2D_10X5_SRGB
        | PixelFormat::ASTC_2D_10X10_UNORM
        | PixelFormat::ASTC_2D_10X10_SRGB
        | PixelFormat::ASTC_2D_12X10_UNORM
        | PixelFormat::ASTC_2D_12X10_SRGB
        | PixelFormat::ASTC_2D_12X12_UNORM
        | PixelFormat::ASTC_2D_12X12_SRGB
        | PixelFormat::ASTC_2D_8X6_UNORM
        | PixelFormat::ASTC_2D_8X6_SRGB
        | PixelFormat::ASTC_2D_6X5_UNORM
        | PixelFormat::ASTC_2D_6X5_SRGB => true,
        _ => false,
    }
}

pub fn is_pixel_format_bcn(format: PixelFormat) -> bool {
    match format {
        PixelFormat::BC1_RGBA_UNORM
        | PixelFormat::BC2_UNORM
        | PixelFormat::BC3_UNORM
        | PixelFormat::BC4_UNORM
        | PixelFormat::BC4_SNORM
        | PixelFormat::BC5_UNORM
        | PixelFormat::BC5_SNORM
        | PixelFormat::BC1_RGBA_SRGB
        | PixelFormat::BC2_SRGB
        | PixelFormat::BC3_SRGB
        | PixelFormat::BC7_UNORM
        | PixelFormat::BC6H_UFLOAT
        | PixelFormat::BC6H_SFLOAT
        | PixelFormat::BC7_SRGB => true,
        _ => false,
    }
}

pub fn is_pixel_format_etc2(format: PixelFormat) -> bool {
    match format {
        PixelFormat::ETC2_RGB_UNORM
        | PixelFormat::ETC2_RGBA_UNORM
        | PixelFormat::ETC2_RGB_PTA_UNORM
        | PixelFormat::ETC2_RGB_SRGB
        | PixelFormat::ETC2_RGBA_SRGB
        | PixelFormat::ETC2_RGB_PTA_SRGB
        | PixelFormat::EAC_R11_UNORM
        | PixelFormat::EAC_R11_SNORM
        | PixelFormat::EAC_R11G11_UNORM
        | PixelFormat::EAC_R11G11_SNORM => true,
        _ => false,
    }
}

pub fn is_pixel_format_srgb(format: PixelFormat) -> bool {
    match format {
        PixelFormat::A8B8G8R8_SRGB
        | PixelFormat::B8G8R8A8_SRGB
        | PixelFormat::BC1_RGBA_SRGB
        | PixelFormat::BC2_SRGB
        | PixelFormat::BC3_SRGB
        | PixelFormat::BC7_SRGB
        | PixelFormat::ETC2_RGB_SRGB
        | PixelFormat::ETC2_RGBA_SRGB
        | PixelFormat::ETC2_RGB_PTA_SRGB
        | PixelFormat::ASTC_2D_4X4_SRGB
        | PixelFormat::ASTC_2D_8X8_SRGB
        | PixelFormat::ASTC_2D_8X5_SRGB
        | PixelFormat::ASTC_2D_5X4_SRGB
        | PixelFormat::ASTC_2D_5X5_SRGB
        | PixelFormat::ASTC_2D_10X6_SRGB
        | PixelFormat::ASTC_2D_10X8_SRGB
        | PixelFormat::ASTC_2D_6X6_SRGB
        | PixelFormat::ASTC_2D_10X5_SRGB
        | PixelFormat::ASTC_2D_10X10_SRGB
        | PixelFormat::ASTC_2D_12X12_SRGB
        | PixelFormat::ASTC_2D_12X10_SRGB
        | PixelFormat::ASTC_2D_8X6_SRGB
        | PixelFormat::ASTC_2D_6X5_SRGB => true,
        _ => false,
    }
}

pub fn is_pixel_format_integer(format: PixelFormat) -> bool {
    match format {
        PixelFormat::A8B8G8R8_SINT
        | PixelFormat::A8B8G8R8_UINT
        | PixelFormat::A2B10G10R10_UINT
        | PixelFormat::R8_SINT
        | PixelFormat::R8_UINT
        | PixelFormat::R16G16B16A16_SINT
        | PixelFormat::R16G16B16A16_UINT
        | PixelFormat::R32G32B32A32_UINT
        | PixelFormat::R32G32B32A32_SINT
        | PixelFormat::R32G32_SINT
        | PixelFormat::R16_UINT
        | PixelFormat::R16_SINT
        | PixelFormat::R16G16_UINT
        | PixelFormat::R16G16_SINT
        | PixelFormat::R8G8_SINT
        | PixelFormat::R8G8_UINT
        | PixelFormat::R32G32_UINT
        | PixelFormat::R32_UINT
        | PixelFormat::R32_SINT => true,
        _ => false,
    }
}

pub fn is_pixel_format_signed_integer(format: PixelFormat) -> bool {
    match format {
        PixelFormat::A8B8G8R8_SINT
        | PixelFormat::R8_SINT
        | PixelFormat::R16G16B16A16_SINT
        | PixelFormat::R32G32B32A32_SINT
        | PixelFormat::R32G32_SINT
        | PixelFormat::R16_SINT
        | PixelFormat::R16G16_SINT
        | PixelFormat::R8G8_SINT
        | PixelFormat::R32_SINT => true,
        _ => false,
    }
}

pub fn pixel_component_size_bits_integer(format: PixelFormat) -> usize {
    match format {
        PixelFormat::A8B8G8R8_SINT
        | PixelFormat::A8B8G8R8_UINT
        | PixelFormat::R8_SINT
        | PixelFormat::R8_UINT
        | PixelFormat::R8G8_SINT
        | PixelFormat::R8G8_UINT => 8,
        PixelFormat::A2B10G10R10_UINT => 10,
        PixelFormat::R16G16B16A16_SINT
        | PixelFormat::R16G16B16A16_UINT
        | PixelFormat::R16_UINT
        | PixelFormat::R16_SINT
        | PixelFormat::R16G16_UINT
        | PixelFormat::R16G16_SINT => 16,
        PixelFormat::R32G32B32A32_UINT
        | PixelFormat::R32G32B32A32_SINT
        | PixelFormat::R32G32_SINT
        | PixelFormat::R32G32_UINT
        | PixelFormat::R32_UINT
        | PixelFormat::R32_SINT => 32,
        _ => 0,
    }
}

pub fn get_astc_block_size(format: PixelFormat) -> (u32, u32) {
    (default_block_width(format), default_block_height(format))
}

pub fn transcoded_astc_size(base_size: u64, format: PixelFormat) -> u64 {
    const RGBA8_PIXEL_SIZE: u64 = 4;
    let base_block_size = u64::from(default_block_width(format))
        * u64::from(default_block_height(format))
        * RGBA8_PIXEL_SIZE;
    let uncompressed_size = (base_size * base_block_size) / u64::from(bytes_per_block(format));

    match settings::get_astc_recompression() {
        AstcRecompression::Bc1 => uncompressed_size / 8,
        AstcRecompression::Bc3 => uncompressed_size / 4,
        _ => uncompressed_size,
    }
}
