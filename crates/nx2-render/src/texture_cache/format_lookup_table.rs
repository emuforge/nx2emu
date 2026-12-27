//! `video_core/texture_cache/format_lookup_table` (.h and.cpp) (upstream reference).
//!
//! SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
//! SPDX-License-Identifier: GPL-3.0-or-later
//! SPDX-License-Identifier: GPL-2.0-or-later
//!
//! C++ packs the tuple in one number (`Hash`) to switch on it; here the tuple itself is matched.

use crate::surface::PixelFormat;
use crate::textures::texture::{ComponentType, TextureFormat};

const SNORM: ComponentType = ComponentType::SNORM;
const UNORM: ComponentType = ComponentType::UNORM;
const SINT: ComponentType = ComponentType::SINT;
const UINT: ComponentType = ComponentType::UINT;
const FLOAT: ComponentType = ComponentType::FLOAT;
const LINEAR: bool = false;
const SRGB: bool = true;

/// Like pixel_format_from_texture_info, but returns nothing for a tuple it does not know.
#[rustfmt::skip]
pub fn try_pixel_format_from_texture_info(
    format: TextureFormat,
    red: ComponentType,
    green: ComponentType,
    blue: ComponentType,
    alpha: ComponentType,
    is_srgb: bool,
) -> Option<PixelFormat> {
    match (format, [red, green, blue, alpha], is_srgb) {
        (TextureFormat::A8B8G8R8, [UNORM, UNORM, UNORM, UNORM], LINEAR) => {
            Some(PixelFormat::A8B8G8R8_UNORM)
        }
        (TextureFormat::A8B8G8R8, [SNORM, SNORM, SNORM, SNORM], LINEAR) => {
            Some(PixelFormat::A8B8G8R8_SNORM)
        }
        (TextureFormat::A8B8G8R8, [UINT, UINT, UINT, UINT], LINEAR) => {
            Some(PixelFormat::A8B8G8R8_UINT)
        }
        (TextureFormat::A8B8G8R8, [SINT, SINT, SINT, SINT], LINEAR) => {
            Some(PixelFormat::A8B8G8R8_SINT)
        }
        (TextureFormat::A8B8G8R8, [UNORM, UNORM, UNORM, UNORM], SRGB) => {
            Some(PixelFormat::A8B8G8R8_SRGB)
        }
        (TextureFormat::B5G6R5, [UNORM, UNORM, UNORM, UNORM], LINEAR) => {
            Some(PixelFormat::B5G6R5_UNORM)
        }
        (TextureFormat::A2B10G10R10, [UNORM, UNORM, UNORM, UNORM], LINEAR) => {
            Some(PixelFormat::A2B10G10R10_UNORM)
        }
        (TextureFormat::A2B10G10R10, [UINT, UINT, UINT, UINT], LINEAR) => {
            Some(PixelFormat::A2B10G10R10_UINT)
        }
        (TextureFormat::A1B5G5R5, [UNORM, UNORM, UNORM, UNORM], LINEAR) => {
            Some(PixelFormat::A1B5G5R5_UNORM)
        }
        (TextureFormat::A4B4G4R4, [UNORM, UNORM, UNORM, UNORM], LINEAR) => {
            Some(PixelFormat::A4B4G4R4_UNORM)
        }
        (TextureFormat::G4R4, [UNORM, UNORM, UNORM, UNORM], LINEAR) => {
            Some(PixelFormat::G4R4_UNORM)
        }
        (TextureFormat::A5B5G5R1, [UNORM, UNORM, UNORM, UNORM], LINEAR) => {
            Some(PixelFormat::A5B5G5R1_UNORM)
        }
        (TextureFormat::R8, [UNORM, UNORM, UNORM, UNORM], LINEAR) => {
            Some(PixelFormat::R8_UNORM)
        }
        (TextureFormat::R8, [SNORM, SNORM, SNORM, SNORM], LINEAR) => {
            Some(PixelFormat::R8_SNORM)
        }
        (TextureFormat::R8, [UINT, UINT, UINT, UINT], LINEAR) => {
            Some(PixelFormat::R8_UINT)
        }
        (TextureFormat::R8, [SINT, SINT, SINT, SINT], LINEAR) => {
            Some(PixelFormat::R8_SINT)
        }
        (TextureFormat::G8R8, [UNORM, UNORM, UNORM, UNORM], LINEAR) => {
            Some(PixelFormat::R8G8_UNORM)
        }
        (TextureFormat::G8R8, [SNORM, SNORM, SNORM, SNORM], LINEAR) => {
            Some(PixelFormat::R8G8_SNORM)
        }
        (TextureFormat::G8R8, [UINT, UINT, UINT, UINT], LINEAR) => {
            Some(PixelFormat::R8G8_UINT)
        }
        (TextureFormat::G8R8, [SINT, SINT, SINT, SINT], LINEAR) => {
            Some(PixelFormat::R8G8_SINT)
        }
        (TextureFormat::R16G16B16A16, [FLOAT, FLOAT, FLOAT, FLOAT], LINEAR) => {
            Some(PixelFormat::R16G16B16A16_FLOAT)
        }
        (TextureFormat::R16G16B16A16, [UNORM, UNORM, UNORM, UNORM], LINEAR) => {
            Some(PixelFormat::R16G16B16A16_UNORM)
        }
        (TextureFormat::R16G16B16A16, [SNORM, SNORM, SNORM, SNORM], LINEAR) => {
            Some(PixelFormat::R16G16B16A16_SNORM)
        }
        (TextureFormat::R16G16B16A16, [UINT, UINT, UINT, UINT], LINEAR) => {
            Some(PixelFormat::R16G16B16A16_UINT)
        }
        (TextureFormat::R16G16B16A16, [SINT, SINT, SINT, SINT], LINEAR) => {
            Some(PixelFormat::R16G16B16A16_SINT)
        }
        (TextureFormat::R16G16, [FLOAT, FLOAT, FLOAT, FLOAT], LINEAR) => {
            Some(PixelFormat::R16G16_FLOAT)
        }
        (TextureFormat::R16G16, [UNORM, UNORM, UNORM, UNORM], LINEAR) => {
            Some(PixelFormat::R16G16_UNORM)
        }
        (TextureFormat::R16G16, [SNORM, SNORM, SNORM, SNORM], LINEAR) => {
            Some(PixelFormat::R16G16_SNORM)
        }
        (TextureFormat::R16G16, [UINT, UINT, UINT, UINT], LINEAR) => {
            Some(PixelFormat::R16G16_UINT)
        }
        (TextureFormat::R16G16, [SINT, SINT, SINT, SINT], LINEAR) => {
            Some(PixelFormat::R16G16_SINT)
        }
        (TextureFormat::R16, [FLOAT, FLOAT, FLOAT, FLOAT], LINEAR) => {
            Some(PixelFormat::R16_FLOAT)
        }
        (TextureFormat::R16, [UNORM, UNORM, UNORM, UNORM], LINEAR) => {
            Some(PixelFormat::R16_UNORM)
        }
        (TextureFormat::R16, [SNORM, SNORM, SNORM, SNORM], LINEAR) => {
            Some(PixelFormat::R16_SNORM)
        }
        (TextureFormat::R16, [UINT, UINT, UINT, UINT], LINEAR) => {
            Some(PixelFormat::R16_UINT)
        }
        (TextureFormat::R16, [SINT, SINT, SINT, SINT], LINEAR) => {
            Some(PixelFormat::R16_SINT)
        }
        (TextureFormat::B10G11R11, [FLOAT, FLOAT, FLOAT, FLOAT], LINEAR) => {
            Some(PixelFormat::B10G11R11_FLOAT)
        }
        (TextureFormat::R32G32B32A32, [FLOAT, FLOAT, FLOAT, FLOAT], LINEAR) => {
            Some(PixelFormat::R32G32B32A32_FLOAT)
        }
        (TextureFormat::R32G32B32A32, [UINT, UINT, UINT, UINT], LINEAR) => {
            Some(PixelFormat::R32G32B32A32_UINT)
        }
        (TextureFormat::R32G32B32A32, [SINT, SINT, SINT, SINT], LINEAR) => {
            Some(PixelFormat::R32G32B32A32_SINT)
        }
        (TextureFormat::R32G32B32, [FLOAT, FLOAT, FLOAT, FLOAT], LINEAR) => {
            Some(PixelFormat::R32G32B32_FLOAT)
        }
        (TextureFormat::R32G32, [FLOAT, FLOAT, FLOAT, FLOAT], LINEAR) => {
            Some(PixelFormat::R32G32_FLOAT)
        }
        (TextureFormat::R32G32, [UINT, UINT, UINT, UINT], LINEAR) => {
            Some(PixelFormat::R32G32_UINT)
        }
        (TextureFormat::R32G32, [SINT, SINT, SINT, SINT], LINEAR) => {
            Some(PixelFormat::R32G32_SINT)
        }
        (TextureFormat::R32, [FLOAT, FLOAT, FLOAT, FLOAT], LINEAR) => {
            Some(PixelFormat::R32_FLOAT)
        }
        (TextureFormat::R32, [UINT, UINT, UINT, UINT], LINEAR) => {
            Some(PixelFormat::R32_UINT)
        }
        (TextureFormat::R32, [SINT, SINT, SINT, SINT], LINEAR) => {
            Some(PixelFormat::R32_SINT)
        }
        (TextureFormat::E5B9G9R9, [FLOAT, FLOAT, FLOAT, FLOAT], LINEAR) => {
            Some(PixelFormat::E5B9G9R9_FLOAT)
        }
        (TextureFormat::Z32, [FLOAT, FLOAT, FLOAT, FLOAT], LINEAR) => {
            Some(PixelFormat::D32_FLOAT)
        }
        (TextureFormat::Z32, [FLOAT, UINT, UINT, UINT], LINEAR) => {
            Some(PixelFormat::D32_FLOAT)
        }
        (TextureFormat::Z16, [UNORM, UNORM, UNORM, UNORM], LINEAR) => {
            Some(PixelFormat::D16_UNORM)
        }
        (TextureFormat::Z16, [UNORM, UINT, UINT, UINT], LINEAR) => {
            Some(PixelFormat::D16_UNORM)
        }
        (TextureFormat::X8Z24, [UNORM, UNORM, UNORM, UNORM], LINEAR) => {
            Some(PixelFormat::X8_D24_UNORM)
        }
        (TextureFormat::X8Z24, [UNORM, UINT, UINT, UINT], LINEAR)
        | (TextureFormat::X8Z24, [UNORM, UINT, UNORM, UNORM], LINEAR) => {
            Some(PixelFormat::X8_D24_UNORM)
        }
        (TextureFormat::Z24S8, [UINT, UNORM, UNORM, UNORM], LINEAR) => {
            Some(PixelFormat::S8_UINT_D24_UNORM)
        }
        (TextureFormat::Z24S8, [UINT, UNORM, UINT, UINT], LINEAR) => {
            Some(PixelFormat::S8_UINT_D24_UNORM)
        }
        (TextureFormat::G24R8, [UINT, UNORM, UNORM, UNORM], LINEAR) => {
            Some(PixelFormat::S8_UINT_D24_UNORM)
        }
        (TextureFormat::S8Z24, [UNORM, UINT, UNORM, UNORM], LINEAR)
        | (TextureFormat::S8Z24, [UNORM, UINT, UINT, UINT], LINEAR)
        | (TextureFormat::G8R24, [UNORM, UINT, UNORM, UNORM], LINEAR)
        | (TextureFormat::G8R24, [UNORM, UINT, UINT, UINT], LINEAR) => {
            Some(PixelFormat::D24_UNORM_S8_UINT)
        }
        (TextureFormat::Z32_X24S8, [FLOAT, UINT, UNORM, UNORM], LINEAR) => {
            Some(PixelFormat::D32_FLOAT_S8_UINT)
        }
        (TextureFormat::R32B24G8, [FLOAT, UINT, UNORM, UNORM], LINEAR) => {
            Some(PixelFormat::D32_FLOAT_S8_UINT)
        }
        (TextureFormat::DXT1, [UNORM, UNORM, UNORM, UNORM], LINEAR) => {
            Some(PixelFormat::BC1_RGBA_UNORM)
        }
        (TextureFormat::DXT1, [UNORM, UNORM, UNORM, UNORM], SRGB) => {
            Some(PixelFormat::BC1_RGBA_SRGB)
        }
        (TextureFormat::DXT23, [UNORM, UNORM, UNORM, UNORM], LINEAR) => {
            Some(PixelFormat::BC2_UNORM)
        }
        (TextureFormat::DXT23, [UNORM, UNORM, UNORM, UNORM], SRGB) => {
            Some(PixelFormat::BC2_SRGB)
        }
        (TextureFormat::DXT45, [UNORM, UNORM, UNORM, UNORM], LINEAR) => {
            Some(PixelFormat::BC3_UNORM)
        }
        (TextureFormat::DXT45, [UNORM, UNORM, UNORM, UNORM], SRGB) => {
            Some(PixelFormat::BC3_SRGB)
        }
        (TextureFormat::DXN1, [UNORM, UNORM, UNORM, UNORM], LINEAR) => {
            Some(PixelFormat::BC4_UNORM)
        }
        (TextureFormat::DXN1, [SNORM, SNORM, SNORM, SNORM], LINEAR) => {
            Some(PixelFormat::BC4_SNORM)
        }
        (TextureFormat::DXN2, [UNORM, UNORM, UNORM, UNORM], LINEAR) => {
            Some(PixelFormat::BC5_UNORM)
        }
        (TextureFormat::DXN2, [SNORM, SNORM, SNORM, SNORM], LINEAR) => {
            Some(PixelFormat::BC5_SNORM)
        }
        (TextureFormat::BC7U, [UNORM, UNORM, UNORM, UNORM], LINEAR) => {
            Some(PixelFormat::BC7_UNORM)
        }
        (TextureFormat::BC7U, [UNORM, UNORM, UNORM, UNORM], SRGB) => {
            Some(PixelFormat::BC7_SRGB)
        }
        (TextureFormat::BC6H_S16, [FLOAT, FLOAT, FLOAT, FLOAT], LINEAR) => {
            Some(PixelFormat::BC6H_SFLOAT)
        }
        (TextureFormat::BC6H_U16, [FLOAT, FLOAT, FLOAT, FLOAT], LINEAR) => {
            Some(PixelFormat::BC6H_UFLOAT)
        }
        // ETC2
        (TextureFormat::ETC2_RGB, [UNORM, UNORM, UNORM, UNORM], LINEAR) => {
            Some(PixelFormat::ETC2_RGB_UNORM)
        }
        (TextureFormat::ETC2_RGB_PTA, [UNORM, UNORM, UNORM, UNORM], LINEAR) => {
            Some(PixelFormat::ETC2_RGB_PTA_UNORM)
        }
        (TextureFormat::ETC2_RGBA, [UNORM, UNORM, UNORM, UNORM], LINEAR) => {
            Some(PixelFormat::ETC2_RGBA_UNORM)
        }
        (TextureFormat::ETC2_RGB, [UNORM, UNORM, UNORM, UNORM], SRGB) => {
            Some(PixelFormat::ETC2_RGB_SRGB)
        }
        (TextureFormat::ETC2_RGB_PTA, [UNORM, UNORM, UNORM, UNORM], SRGB) => {
            Some(PixelFormat::ETC2_RGB_PTA_SRGB)
        }
        (TextureFormat::ETC2_RGBA, [UNORM, UNORM, UNORM, UNORM], SRGB) => {
            Some(PixelFormat::ETC2_RGBA_SRGB)
        }
        // EAC
        (TextureFormat::EAC, [UNORM, UNORM, UNORM, UNORM], LINEAR) => {
            Some(PixelFormat::EAC_R11_UNORM)
        }
        (TextureFormat::EAC, [SNORM, SNORM, SNORM, SNORM], LINEAR) => {
            Some(PixelFormat::EAC_R11_SNORM)
        }
        (TextureFormat::EACX2, [UNORM, UNORM, UNORM, UNORM], LINEAR) => {
            Some(PixelFormat::EAC_R11G11_UNORM)
        }
        (TextureFormat::EACX2, [SNORM, SNORM, SNORM, SNORM], LINEAR) => {
            Some(PixelFormat::EAC_R11G11_SNORM)
        }
        // ASTC
        (TextureFormat::ASTC_2D_4X4, [UNORM, UNORM, UNORM, UNORM], LINEAR) => {
            Some(PixelFormat::ASTC_2D_4X4_UNORM)
        }
        (TextureFormat::ASTC_2D_4X4, [UNORM, UNORM, UNORM, UNORM], SRGB) => {
            Some(PixelFormat::ASTC_2D_4X4_SRGB)
        }
        (TextureFormat::ASTC_2D_5X4, [UNORM, UNORM, UNORM, UNORM], LINEAR) => {
            Some(PixelFormat::ASTC_2D_5X4_UNORM)
        }
        (TextureFormat::ASTC_2D_5X4, [UNORM, UNORM, UNORM, UNORM], SRGB) => {
            Some(PixelFormat::ASTC_2D_5X4_SRGB)
        }
        (TextureFormat::ASTC_2D_5X5, [UNORM, UNORM, UNORM, UNORM], LINEAR) => {
            Some(PixelFormat::ASTC_2D_5X5_UNORM)
        }
        (TextureFormat::ASTC_2D_5X5, [UNORM, UNORM, UNORM, UNORM], SRGB) => {
            Some(PixelFormat::ASTC_2D_5X5_SRGB)
        }
        (TextureFormat::ASTC_2D_8X8, [UNORM, UNORM, UNORM, UNORM], LINEAR) => {
            Some(PixelFormat::ASTC_2D_8X8_UNORM)
        }
        (TextureFormat::ASTC_2D_8X8, [UNORM, UNORM, UNORM, UNORM], SRGB) => {
            Some(PixelFormat::ASTC_2D_8X8_SRGB)
        }
        (TextureFormat::ASTC_2D_8X5, [UNORM, UNORM, UNORM, UNORM], LINEAR) => {
            Some(PixelFormat::ASTC_2D_8X5_UNORM)
        }
        (TextureFormat::ASTC_2D_8X5, [UNORM, UNORM, UNORM, UNORM], SRGB) => {
            Some(PixelFormat::ASTC_2D_8X5_SRGB)
        }
        (TextureFormat::ASTC_2D_10X8, [UNORM, UNORM, UNORM, UNORM], LINEAR) => {
            Some(PixelFormat::ASTC_2D_10X8_UNORM)
        }
        (TextureFormat::ASTC_2D_10X8, [UNORM, UNORM, UNORM, UNORM], SRGB) => {
            Some(PixelFormat::ASTC_2D_10X8_SRGB)
        }
        (TextureFormat::ASTC_2D_6X6, [UNORM, UNORM, UNORM, UNORM], LINEAR) => {
            Some(PixelFormat::ASTC_2D_6X6_UNORM)
        }
        (TextureFormat::ASTC_2D_6X6, [UNORM, UNORM, UNORM, UNORM], SRGB) => {
            Some(PixelFormat::ASTC_2D_6X6_SRGB)
        }
        (TextureFormat::ASTC_2D_10X6, [UNORM, UNORM, UNORM, UNORM], LINEAR) => {
            Some(PixelFormat::ASTC_2D_10X6_UNORM)
        }
        (TextureFormat::ASTC_2D_10X6, [UNORM, UNORM, UNORM, UNORM], SRGB) => {
            Some(PixelFormat::ASTC_2D_10X6_SRGB)
        }
        (TextureFormat::ASTC_2D_10X5, [UNORM, UNORM, UNORM, UNORM], LINEAR) => {
            Some(PixelFormat::ASTC_2D_10X5_UNORM)
        }
        (TextureFormat::ASTC_2D_10X5, [UNORM, UNORM, UNORM, UNORM], SRGB) => {
            Some(PixelFormat::ASTC_2D_10X5_SRGB)
        }
        (TextureFormat::ASTC_2D_10X10, [UNORM, UNORM, UNORM, UNORM], LINEAR) => {
            Some(PixelFormat::ASTC_2D_10X10_UNORM)
        }
        (TextureFormat::ASTC_2D_10X10, [UNORM, UNORM, UNORM, UNORM], SRGB) => {
            Some(PixelFormat::ASTC_2D_10X10_SRGB)
        }
        (TextureFormat::ASTC_2D_12X10, [UNORM, UNORM, UNORM, UNORM], LINEAR) => {
            Some(PixelFormat::ASTC_2D_12X10_UNORM)
        }
        (TextureFormat::ASTC_2D_12X10, [UNORM, UNORM, UNORM, UNORM], SRGB) => {
            Some(PixelFormat::ASTC_2D_12X10_SRGB)
        }
        (TextureFormat::ASTC_2D_12X12, [UNORM, UNORM, UNORM, UNORM], LINEAR) => {
            Some(PixelFormat::ASTC_2D_12X12_UNORM)
        }
        (TextureFormat::ASTC_2D_12X12, [UNORM, UNORM, UNORM, UNORM], SRGB) => {
            Some(PixelFormat::ASTC_2D_12X12_SRGB)
        }
        (TextureFormat::ASTC_2D_8X6, [UNORM, UNORM, UNORM, UNORM], LINEAR) => {
            Some(PixelFormat::ASTC_2D_8X6_UNORM)
        }
        (TextureFormat::ASTC_2D_8X6, [UNORM, UNORM, UNORM, UNORM], SRGB) => {
            Some(PixelFormat::ASTC_2D_8X6_SRGB)
        }
        (TextureFormat::ASTC_2D_6X5, [UNORM, UNORM, UNORM, UNORM], LINEAR) => {
            Some(PixelFormat::ASTC_2D_6X5_UNORM)
        }
        (TextureFormat::ASTC_2D_6X5, [UNORM, UNORM, UNORM, UNORM], SRGB) => {
            Some(PixelFormat::ASTC_2D_6X5_SRGB)
        }
        _ => None,
    }
}

pub fn pixel_format_from_texture_info(
    format: TextureFormat,
    red: ComponentType,
    green: ComponentType,
    blue: ComponentType,
    alpha: ComponentType,
    is_srgb: bool,
) -> PixelFormat {
    if let Some(pixel_format) =
        try_pixel_format_from_texture_info(format, red, green, blue, alpha, is_srgb)
    {
        return pixel_format;
    }
    eprintln!(
        "Unimplemented texture format={} srgb={is_srgb} components={{{} {} {} {}}}",
        format.0, red.0, green.0, blue.0, alpha.0
    );
    PixelFormat::A8B8G8R8_UNORM
}
