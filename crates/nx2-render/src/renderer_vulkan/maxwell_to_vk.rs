// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

//! `video_core/renderer_vulkan/maxwell_to_vk` (.h and.cpp) (upstream reference).
//!
//! The register types keep the names of maxwell_3d.h. A register can hold any word, so every match has an arm for what
//! no name stands for, where C++ falls out of its `switch`.
#![allow(unreachable_patterns)]

use crate::shader_environment::shader_info::Stage;
use ash::vk;
use nx2_gpu::engines::maxwell_3d::{
    ComparisonOp, CullFace, FrontFace, IndexFormat, PolygonMode, PrimitiveTopology,
    ViewportSwizzle, blend, stencil_op, vertex_attribute,
};

use crate::common::settings::{self, AstcRecompression};
use crate::surface::{self, PixelFormat};
use crate::textures::texture::{MsaaMode, SamplerReduction, SwizzleSource};
use crate::vulkan_common::vulkan_device::{Device, FormatType};

/// `UNIMPLEMENTED_MSG`: logs, and the caller goes on.
fn unimplemented_msg(message: std::fmt::Arguments<'_>) {
    eprintln!("{message}");
}

pub mod sampler {
    use ash::vk;

    use super::unimplemented_msg;
    use crate::textures::texture::{
        DepthCompareFunc, TextureFilter, TextureMipmapFilter, WrapMode,
    };
    use crate::vulkan_common::vulkan_device::Device;

    pub fn filter(filter: TextureFilter) -> vk::Filter {
        match filter {
            TextureFilter::Nearest => vk::Filter::NEAREST,
            TextureFilter::Linear => vk::Filter::LINEAR,
            _ => {
                debug_assert!(false, "Invalid sampler filter={filter:?}");
                Default::default()
            }
        }
    }

    pub fn mipmap_mode(mipmap_filter: TextureMipmapFilter) -> vk::SamplerMipmapMode {
        match mipmap_filter {
            // There are no Vulkan filter modes that directly correspond to OpenGL minification filters of GL_LINEAR or
            // GL_NEAREST, but they can be emulated using VK_SAMPLER_MIPMAP_MODE_NEAREST, minLod = 0, and maxLod = 0.25,
            // and using minFilter = VK_FILTER_LINEAR or minFilter = VK_FILTER_NEAREST, respectively.
            TextureMipmapFilter::None => vk::SamplerMipmapMode::NEAREST,
            TextureMipmapFilter::Nearest => vk::SamplerMipmapMode::NEAREST,
            TextureMipmapFilter::Linear => vk::SamplerMipmapMode::LINEAR,
            _ => {
                debug_assert!(false, "Invalid sampler mipmap mode={mipmap_filter:?}");
                Default::default()
            }
        }
    }

    pub fn wrap_mode(
        _device: &Device,
        wrap_mode: WrapMode,
        filter: TextureFilter,
    ) -> vk::SamplerAddressMode {
        match wrap_mode {
            WrapMode::Wrap => vk::SamplerAddressMode::REPEAT,
            WrapMode::Mirror => vk::SamplerAddressMode::MIRRORED_REPEAT,
            WrapMode::ClampToEdge => vk::SamplerAddressMode::CLAMP_TO_EDGE,
            WrapMode::Border => vk::SamplerAddressMode::CLAMP_TO_BORDER,
            WrapMode::Clamp => match filter {
                TextureFilter::Nearest => vk::SamplerAddressMode::CLAMP_TO_EDGE,
                TextureFilter::Linear => vk::SamplerAddressMode::CLAMP_TO_BORDER,
                _ => {
                    debug_assert!(false);
                    vk::SamplerAddressMode::CLAMP_TO_EDGE
                }
            },
            WrapMode::MirrorOnceClampToEdge => vk::SamplerAddressMode::MIRROR_CLAMP_TO_EDGE,
            WrapMode::MirrorOnceBorder => {
                unimplemented_msg(format_args!("Unimplemented wrap mode={wrap_mode:?}"));
                vk::SamplerAddressMode::MIRROR_CLAMP_TO_EDGE
            }
            WrapMode::MirrorOnceClampOGL => vk::SamplerAddressMode::MIRROR_CLAMP_TO_EDGE,
            _ => {
                unimplemented_msg(format_args!("Unimplemented wrap mode={wrap_mode:?}"));
                Default::default()
            }
        }
    }

    pub fn depth_compare_function(depth_compare_func: DepthCompareFunc) -> vk::CompareOp {
        match depth_compare_func {
            DepthCompareFunc::Never => vk::CompareOp::NEVER,
            DepthCompareFunc::Less => vk::CompareOp::LESS,
            DepthCompareFunc::LessEqual => vk::CompareOp::LESS_OR_EQUAL,
            DepthCompareFunc::Equal => vk::CompareOp::EQUAL,
            DepthCompareFunc::NotEqual => vk::CompareOp::NOT_EQUAL,
            DepthCompareFunc::Greater => vk::CompareOp::GREATER,
            DepthCompareFunc::GreaterEqual => vk::CompareOp::GREATER_OR_EQUAL,
            DepthCompareFunc::Always => vk::CompareOp::ALWAYS,
            _ => {
                unimplemented_msg(format_args!(
                    "Unimplemented sampler depth compare function={depth_compare_func:?}"
                ));
                Default::default()
            }
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FormatInfo {
    pub format: vk::Format,
    pub attachable: bool,
    pub storage: bool,
}

/// Vulkan format, and what an image of it is used as.
#[derive(Clone, Copy, Default)]
struct FormatTuple {
    format: vk::Format,
    usage: u32,
}

const USAGE_ATTACHABLE: u32 = 1 << 0;
const USAGE_STORAGE: u32 = 1 << 1;

const fn is_zeta_format(pixel_format: PixelFormat) -> bool {
    pixel_format as u32 >= PixelFormat::MAX_COLOR_FORMAT
        && (pixel_format as u32) < PixelFormat::MAX_DEPTH_STENCIL_FORMAT
}

/// Returns format properties supported in the host
///
/// * `device`: host device
/// * `format_type`: type of image the buffer will use
/// * `with_srgb`: true when the format can be sRGB when converted to another format (ASTC)
/// * `pixel_format`: guest pixel format to describe
#[must_use]
#[rustfmt::skip]
pub fn surface_format(
    device: &Device,
    format_type: FormatType,
    with_srgb: bool,
    pixel_format: PixelFormat,
) -> FormatInfo {
    let (format, usage) = match pixel_format {
        PixelFormat::A8B8G8R8_UNORM => (vk::Format::A8B8G8R8_UNORM_PACK32, USAGE_ATTACHABLE | USAGE_STORAGE),
        PixelFormat::A8B8G8R8_SNORM => (vk::Format::A8B8G8R8_SNORM_PACK32, USAGE_ATTACHABLE | USAGE_STORAGE),
        PixelFormat::A8B8G8R8_SINT => (vk::Format::A8B8G8R8_SINT_PACK32, USAGE_ATTACHABLE | USAGE_STORAGE),
        PixelFormat::A8B8G8R8_UINT => (vk::Format::A8B8G8R8_UINT_PACK32, USAGE_ATTACHABLE | USAGE_STORAGE),
        PixelFormat::R5G6B5_UNORM => (vk::Format::R5G6B5_UNORM_PACK16, USAGE_ATTACHABLE),
        PixelFormat::B5G6R5_UNORM => (vk::Format::B5G6R5_UNORM_PACK16, 0),
        PixelFormat::A1R5G5B5_UNORM => (vk::Format::A1R5G5B5_UNORM_PACK16, USAGE_ATTACHABLE),
        PixelFormat::A2B10G10R10_UNORM => (vk::Format::A2B10G10R10_UNORM_PACK32, USAGE_ATTACHABLE | USAGE_STORAGE),
        PixelFormat::A2B10G10R10_UINT => (vk::Format::A2B10G10R10_UINT_PACK32, USAGE_ATTACHABLE | USAGE_STORAGE),
        PixelFormat::A2R10G10B10_UNORM => (vk::Format::A2R10G10B10_UNORM_PACK32, USAGE_ATTACHABLE),
        // flipped with swizzle
        PixelFormat::A1B5G5R5_UNORM => (vk::Format::A1R5G5B5_UNORM_PACK16, USAGE_ATTACHABLE),
        // specially swizzled
        PixelFormat::A5B5G5R1_UNORM => (vk::Format::R5G5B5A1_UNORM_PACK16, 0),
        PixelFormat::R8_UNORM => (vk::Format::R8_UNORM, USAGE_ATTACHABLE | USAGE_STORAGE),
        PixelFormat::R8_SNORM => (vk::Format::R8_SNORM, USAGE_ATTACHABLE | USAGE_STORAGE),
        PixelFormat::R8_SINT => (vk::Format::R8_SINT, USAGE_ATTACHABLE | USAGE_STORAGE),
        PixelFormat::R8_UINT => (vk::Format::R8_UINT, USAGE_ATTACHABLE | USAGE_STORAGE),
        PixelFormat::R16G16B16A16_FLOAT => (vk::Format::R16G16B16A16_SFLOAT, USAGE_ATTACHABLE | USAGE_STORAGE),
        PixelFormat::R16G16B16A16_UNORM => (vk::Format::R16G16B16A16_UNORM, USAGE_ATTACHABLE | USAGE_STORAGE),
        PixelFormat::R16G16B16A16_SNORM => (vk::Format::R16G16B16A16_SNORM, USAGE_ATTACHABLE | USAGE_STORAGE),
        PixelFormat::R16G16B16A16_SINT => (vk::Format::R16G16B16A16_SINT, USAGE_ATTACHABLE | USAGE_STORAGE),
        PixelFormat::R16G16B16A16_UINT => (vk::Format::R16G16B16A16_UINT, USAGE_ATTACHABLE | USAGE_STORAGE),
        PixelFormat::B10G11R11_FLOAT => (vk::Format::B10G11R11_UFLOAT_PACK32, USAGE_ATTACHABLE | USAGE_STORAGE),
        PixelFormat::R32G32B32A32_UINT => (vk::Format::R32G32B32A32_UINT, USAGE_ATTACHABLE | USAGE_STORAGE),
        PixelFormat::BC1_RGBA_UNORM => (vk::Format::BC1_RGBA_UNORM_BLOCK, 0),
        PixelFormat::BC2_UNORM => (vk::Format::BC2_UNORM_BLOCK, 0),
        PixelFormat::BC3_UNORM => (vk::Format::BC3_UNORM_BLOCK, 0),
        PixelFormat::BC4_UNORM => (vk::Format::BC4_UNORM_BLOCK, 0),
        PixelFormat::BC4_SNORM => (vk::Format::BC4_SNORM_BLOCK, 0),
        PixelFormat::BC5_UNORM => (vk::Format::BC5_UNORM_BLOCK, 0),
        PixelFormat::BC5_SNORM => (vk::Format::BC5_SNORM_BLOCK, 0),
        PixelFormat::BC7_UNORM => (vk::Format::BC7_UNORM_BLOCK, 0),
        PixelFormat::BC6H_UFLOAT => (vk::Format::BC6H_UFLOAT_BLOCK, 0),
        PixelFormat::BC6H_SFLOAT => (vk::Format::BC6H_SFLOAT_BLOCK, 0),
        PixelFormat::ASTC_2D_4X4_UNORM => (vk::Format::ASTC_4X4_UNORM_BLOCK, 0),
        PixelFormat::B8G8R8A8_UNORM => (vk::Format::B8G8R8A8_UNORM, USAGE_ATTACHABLE | USAGE_STORAGE),
        PixelFormat::R32G32B32A32_FLOAT => (vk::Format::R32G32B32A32_SFLOAT, USAGE_ATTACHABLE | USAGE_STORAGE),
        PixelFormat::R32G32B32A32_SINT => (vk::Format::R32G32B32A32_SINT, USAGE_ATTACHABLE | USAGE_STORAGE),
        PixelFormat::R32G32_FLOAT => (vk::Format::R32G32_SFLOAT, USAGE_ATTACHABLE | USAGE_STORAGE),
        PixelFormat::R32G32_SINT => (vk::Format::R32G32_SINT, USAGE_ATTACHABLE | USAGE_STORAGE),
        PixelFormat::R32_FLOAT => (vk::Format::R32_SFLOAT, USAGE_ATTACHABLE | USAGE_STORAGE),
        PixelFormat::R16_FLOAT => (vk::Format::R16_SFLOAT, USAGE_ATTACHABLE | USAGE_STORAGE),
        PixelFormat::R16_UNORM => (vk::Format::R16_UNORM, USAGE_ATTACHABLE | USAGE_STORAGE),
        PixelFormat::R16_SNORM => (vk::Format::R16_SNORM, USAGE_ATTACHABLE | USAGE_STORAGE),
        PixelFormat::R16_UINT => (vk::Format::R16_UINT, USAGE_ATTACHABLE | USAGE_STORAGE),
        PixelFormat::R16_SINT => (vk::Format::R16_SINT, USAGE_ATTACHABLE | USAGE_STORAGE),
        PixelFormat::R16G16_UNORM => (vk::Format::R16G16_UNORM, USAGE_ATTACHABLE | USAGE_STORAGE),
        PixelFormat::R16G16_FLOAT => (vk::Format::R16G16_SFLOAT, USAGE_ATTACHABLE | USAGE_STORAGE),
        PixelFormat::R16G16_UINT => (vk::Format::R16G16_UINT, USAGE_ATTACHABLE | USAGE_STORAGE),
        PixelFormat::R16G16_SINT => (vk::Format::R16G16_SINT, USAGE_ATTACHABLE | USAGE_STORAGE),
        PixelFormat::R16G16_SNORM => (vk::Format::R16G16_SNORM, USAGE_ATTACHABLE | USAGE_STORAGE),
        PixelFormat::R32G32B32_FLOAT => (vk::Format::R32G32B32_SFLOAT, 0),
        PixelFormat::A8B8G8R8_SRGB => (vk::Format::A8B8G8R8_SRGB_PACK32, USAGE_ATTACHABLE),
        PixelFormat::R8G8_UNORM => (vk::Format::R8G8_UNORM, USAGE_ATTACHABLE | USAGE_STORAGE),
        PixelFormat::R8G8_SNORM => (vk::Format::R8G8_SNORM, USAGE_ATTACHABLE | USAGE_STORAGE),
        PixelFormat::R8G8_SINT => (vk::Format::R8G8_SINT, USAGE_ATTACHABLE | USAGE_STORAGE),
        PixelFormat::R8G8_UINT => (vk::Format::R8G8_UINT, USAGE_ATTACHABLE | USAGE_STORAGE),
        PixelFormat::R32G32_UINT => (vk::Format::R32G32_UINT, USAGE_ATTACHABLE | USAGE_STORAGE),
        PixelFormat::R16G16B16X16_FLOAT => (vk::Format::R16G16B16A16_SFLOAT, USAGE_ATTACHABLE | USAGE_STORAGE),
        PixelFormat::R32_UINT => (vk::Format::R32_UINT, USAGE_ATTACHABLE | USAGE_STORAGE),
        PixelFormat::R32_SINT => (vk::Format::R32_SINT, USAGE_ATTACHABLE | USAGE_STORAGE),
        PixelFormat::ASTC_2D_8X8_UNORM => (vk::Format::ASTC_8X8_UNORM_BLOCK, 0),
        PixelFormat::ASTC_2D_8X5_UNORM => (vk::Format::ASTC_8X5_UNORM_BLOCK, 0),
        PixelFormat::ASTC_2D_5X4_UNORM => (vk::Format::ASTC_5X4_UNORM_BLOCK, 0),
        PixelFormat::B8G8R8A8_SRGB => (vk::Format::B8G8R8A8_SRGB, USAGE_ATTACHABLE),
        PixelFormat::BC1_RGBA_SRGB => (vk::Format::BC1_RGBA_SRGB_BLOCK, 0),
        PixelFormat::BC2_SRGB => (vk::Format::BC2_SRGB_BLOCK, 0),
        PixelFormat::BC3_SRGB => (vk::Format::BC3_SRGB_BLOCK, 0),
        PixelFormat::BC7_SRGB => (vk::Format::BC7_SRGB_BLOCK, 0),
        PixelFormat::A4B4G4R4_UNORM => (vk::Format::A4B4G4R4_UNORM_PACK16, 0),
        PixelFormat::G4R4_UNORM => (vk::Format::R4G4_UNORM_PACK8, 0),
        PixelFormat::ASTC_2D_4X4_SRGB => (vk::Format::ASTC_4X4_SRGB_BLOCK, 0),
        PixelFormat::ASTC_2D_8X8_SRGB => (vk::Format::ASTC_8X8_SRGB_BLOCK, 0),
        PixelFormat::ASTC_2D_8X5_SRGB => (vk::Format::ASTC_8X5_SRGB_BLOCK, 0),
        PixelFormat::ASTC_2D_5X4_SRGB => (vk::Format::ASTC_5X4_SRGB_BLOCK, 0),
        PixelFormat::ASTC_2D_5X5_UNORM => (vk::Format::ASTC_5X5_UNORM_BLOCK, 0),
        PixelFormat::ASTC_2D_5X5_SRGB => (vk::Format::ASTC_5X5_SRGB_BLOCK, 0),
        PixelFormat::ASTC_2D_10X8_UNORM => (vk::Format::ASTC_10X8_UNORM_BLOCK, 0),
        PixelFormat::ASTC_2D_10X8_SRGB => (vk::Format::ASTC_10X8_SRGB_BLOCK, 0),
        PixelFormat::ASTC_2D_6X6_UNORM => (vk::Format::ASTC_6X6_UNORM_BLOCK, 0),
        PixelFormat::ASTC_2D_6X6_SRGB => (vk::Format::ASTC_6X6_SRGB_BLOCK, 0),
        PixelFormat::ASTC_2D_10X6_UNORM => (vk::Format::ASTC_10X6_UNORM_BLOCK, 0),
        PixelFormat::ASTC_2D_10X6_SRGB => (vk::Format::ASTC_10X6_SRGB_BLOCK, 0),
        PixelFormat::ASTC_2D_10X5_UNORM => (vk::Format::ASTC_10X5_UNORM_BLOCK, 0),
        PixelFormat::ASTC_2D_10X5_SRGB => (vk::Format::ASTC_10X5_SRGB_BLOCK, 0),
        PixelFormat::ASTC_2D_10X10_UNORM => (vk::Format::ASTC_10X10_UNORM_BLOCK, 0),
        PixelFormat::ASTC_2D_10X10_SRGB => (vk::Format::ASTC_10X10_SRGB_BLOCK, 0),
        PixelFormat::ASTC_2D_12X10_UNORM => (vk::Format::ASTC_12X10_UNORM_BLOCK, 0),
        PixelFormat::ASTC_2D_12X10_SRGB => (vk::Format::ASTC_12X10_SRGB_BLOCK, 0),
        PixelFormat::ASTC_2D_12X12_UNORM => (vk::Format::ASTC_12X12_UNORM_BLOCK, 0),
        PixelFormat::ASTC_2D_12X12_SRGB => (vk::Format::ASTC_12X12_SRGB_BLOCK, 0),
        PixelFormat::ASTC_2D_8X6_UNORM => (vk::Format::ASTC_8X6_UNORM_BLOCK, 0),
        PixelFormat::ASTC_2D_8X6_SRGB => (vk::Format::ASTC_8X6_SRGB_BLOCK, 0),
        PixelFormat::ASTC_2D_6X5_UNORM => (vk::Format::ASTC_6X5_UNORM_BLOCK, 0),
        PixelFormat::ASTC_2D_6X5_SRGB => (vk::Format::ASTC_6X5_SRGB_BLOCK, 0),
        PixelFormat::E5B9G9R9_FLOAT => (vk::Format::E5B9G9R9_UFLOAT_PACK32, 0),
        PixelFormat::ETC2_RGB_UNORM => (vk::Format::ETC2_R8G8B8_UNORM_BLOCK, 0),
        PixelFormat::ETC2_RGBA_UNORM => (vk::Format::ETC2_R8G8B8A8_UNORM_BLOCK, 0),
        PixelFormat::ETC2_RGB_PTA_UNORM => (vk::Format::ETC2_R8G8B8A1_UNORM_BLOCK, 0),
        PixelFormat::ETC2_RGB_SRGB => (vk::Format::ETC2_R8G8B8_SRGB_BLOCK, 0),
        PixelFormat::ETC2_RGBA_SRGB => (vk::Format::ETC2_R8G8B8A8_SRGB_BLOCK, 0),
        PixelFormat::ETC2_RGB_PTA_SRGB => (vk::Format::ETC2_R8G8B8A1_SRGB_BLOCK, 0),
        PixelFormat::EAC_R11_UNORM => (vk::Format::EAC_R11_UNORM_BLOCK, 0),
        PixelFormat::EAC_R11_SNORM => (vk::Format::EAC_R11_SNORM_BLOCK, 0),
        PixelFormat::EAC_R11G11_UNORM => (vk::Format::EAC_R11G11_UNORM_BLOCK, 0),
        PixelFormat::EAC_R11G11_SNORM => (vk::Format::EAC_R11G11_SNORM_BLOCK, 0),
        // Depth formats
        PixelFormat::D32_FLOAT => (vk::Format::D32_SFLOAT, USAGE_ATTACHABLE),
        PixelFormat::D16_UNORM => (vk::Format::D16_UNORM, USAGE_ATTACHABLE),
        PixelFormat::X8_D24_UNORM => (vk::Format::X8_D24_UNORM_PACK32, USAGE_ATTACHABLE),
        // Stencil formats
        PixelFormat::S8_UINT => (vk::Format::S8_UINT, USAGE_ATTACHABLE),
        // DepthStencil formats
        PixelFormat::D24_UNORM_S8_UINT => (vk::Format::D24_UNORM_S8_UINT, USAGE_ATTACHABLE),
        // emulated
        PixelFormat::S8_UINT_D24_UNORM => (vk::Format::D24_UNORM_S8_UINT, USAGE_ATTACHABLE),
        PixelFormat::D32_FLOAT_S8_UINT => (vk::Format::D32_SFLOAT_S8_UINT, USAGE_ATTACHABLE),
        PixelFormat::Invalid => unreachable!("unknown format {pixel_format:?}"),
    };
    let mut tuple = FormatTuple { format, usage };
    let is_srgb = with_srgb && surface::is_pixel_format_srgb(pixel_format);
    // Transcode on hardware that doesn't support ASTC natively
    if !device.is_optimal_astc_supported() && surface::is_pixel_format_astc(pixel_format) {
        match settings::get_astc_recompression() {
            AstcRecompression::Uncompressed => {
                if is_srgb {
                    tuple.format = vk::Format::A8B8G8R8_SRGB_PACK32;
                } else {
                    tuple.format = vk::Format::A8B8G8R8_UNORM_PACK32;
                    tuple.usage |= USAGE_STORAGE;
                }
            }
            AstcRecompression::Bc1 => {
                tuple.format = if is_srgb {
                    vk::Format::BC1_RGBA_SRGB_BLOCK
                } else {
                    vk::Format::BC1_RGBA_UNORM_BLOCK
                };
            }
            AstcRecompression::Bc3 => {
                tuple.format = if is_srgb {
                    vk::Format::BC3_SRGB_BLOCK
                } else {
                    vk::Format::BC3_UNORM_BLOCK
                };
            }
        }
    }
    if !device.is_optimal_bcn_supported() && surface::is_pixel_format_bcn(pixel_format) {
        // Transcode on hardware that doesn't support BCn natively
        tuple.format = if pixel_format == PixelFormat::BC4_SNORM {
            vk::Format::R8_SNORM
        } else if pixel_format == PixelFormat::BC4_UNORM {
            vk::Format::R8_UNORM
        } else if pixel_format == PixelFormat::BC5_SNORM {
            vk::Format::R8G8_SNORM
        } else if pixel_format == PixelFormat::BC5_UNORM {
            vk::Format::R8G8_UNORM
        } else if pixel_format == PixelFormat::BC6H_SFLOAT
            || pixel_format == PixelFormat::BC6H_UFLOAT
        {
            vk::Format::R16G16B16A16_SFLOAT
        } else if is_srgb {
            vk::Format::A8B8G8R8_SRGB_PACK32
        } else {
            vk::Format::A8B8G8R8_UNORM_PACK32
        };
    } else if !device.is_optimal_etc2_supported() && surface::is_pixel_format_etc2(pixel_format) {
        // Transcode on hardware that doesn't support ETC2 natively
        tuple.format = if pixel_format == PixelFormat::EAC_R11_SNORM {
            vk::Format::R8_SNORM
        } else if pixel_format == PixelFormat::EAC_R11_UNORM {
            vk::Format::R8_UNORM
        } else if pixel_format == PixelFormat::EAC_R11G11_SNORM {
            vk::Format::R8G8_SNORM
        } else if pixel_format == PixelFormat::EAC_R11G11_UNORM {
            vk::Format::R8G8_UNORM
        } else if is_srgb {
            vk::Format::A8B8G8R8_SRGB_PACK32
        } else {
            vk::Format::A8B8G8R8_UNORM_PACK32
        };
    }
    let attachable = (tuple.usage & USAGE_ATTACHABLE) != 0;
    let storage = (tuple.usage & USAGE_STORAGE) != 0;
    let mut usage = vk::FormatFeatureFlags::empty();
    match format_type {
        FormatType::Buffer => {
            usage = vk::FormatFeatureFlags::STORAGE_TEXEL_BUFFER
                | vk::FormatFeatureFlags::UNIFORM_TEXEL_BUFFER;
        }
        FormatType::Linear | FormatType::Optimal => {
            usage |= vk::FormatFeatureFlags::SAMPLED_IMAGE
                | vk::FormatFeatureFlags::TRANSFER_DST
                | vk::FormatFeatureFlags::TRANSFER_SRC;
            if attachable {
                usage |= if is_zeta_format(pixel_format) {
                    vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT
                } else {
                    vk::FormatFeatureFlags::COLOR_ATTACHMENT
                };
            }
            if storage {
                usage |= vk::FormatFeatureFlags::STORAGE_IMAGE;
            }
        }
    }
    FormatInfo {
        format: device.get_supported_format(tuple.format, usage, format_type),
        attachable,
        storage,
    }
}

pub fn shader_stage(stage: Stage) -> vk::ShaderStageFlags {
    match stage {
        Stage::VertexA | Stage::VertexB => vk::ShaderStageFlags::VERTEX,
        Stage::TessellationControl => vk::ShaderStageFlags::TESSELLATION_CONTROL,
        Stage::TessellationEval => vk::ShaderStageFlags::TESSELLATION_EVALUATION,
        Stage::Geometry => vk::ShaderStageFlags::GEOMETRY,
        Stage::Fragment => vk::ShaderStageFlags::FRAGMENT,
        Stage::Compute => vk::ShaderStageFlags::COMPUTE,
        Stage::Task => vk::ShaderStageFlags::TASK_EXT,
        Stage::Mesh => vk::ShaderStageFlags::MESH_EXT,
        _ => {
            unimplemented_msg(format_args!("Unimplemented shader stage={stage:?}"));
            Default::default()
        }
    }
}

pub fn primitive_topology(_device: &Device, topology: PrimitiveTopology) -> vk::PrimitiveTopology {
    match topology {
        PrimitiveTopology::Points => vk::PrimitiveTopology::POINT_LIST,
        PrimitiveTopology::Lines => vk::PrimitiveTopology::LINE_LIST,
        PrimitiveTopology::LineLoop => vk::PrimitiveTopology::TRIANGLE_LIST,
        PrimitiveTopology::LineStrip => vk::PrimitiveTopology::LINE_STRIP,
        PrimitiveTopology::Triangles => vk::PrimitiveTopology::TRIANGLE_LIST,
        PrimitiveTopology::TriangleStrip => vk::PrimitiveTopology::TRIANGLE_STRIP,
        PrimitiveTopology::TriangleFan => vk::PrimitiveTopology::TRIANGLE_FAN,
        PrimitiveTopology::LinesAdjacency => vk::PrimitiveTopology::LINE_LIST_WITH_ADJACENCY,
        PrimitiveTopology::LineStripAdjacency => vk::PrimitiveTopology::LINE_STRIP_WITH_ADJACENCY,
        PrimitiveTopology::TrianglesAdjacency => {
            vk::PrimitiveTopology::TRIANGLE_LIST_WITH_ADJACENCY
        }
        PrimitiveTopology::TriangleStripAdjacency => {
            vk::PrimitiveTopology::TRIANGLE_STRIP_WITH_ADJACENCY
        }
        // TODO: Use VK_PRIMITIVE_TOPOLOGY_QUAD_LIST_EXT/VK_PRIMITIVE_TOPOLOGY_QUAD_STRIP_EXT whenever it releases
        PrimitiveTopology::Quads | PrimitiveTopology::QuadStrip => {
            vk::PrimitiveTopology::TRIANGLE_LIST
        }
        PrimitiveTopology::Patches => vk::PrimitiveTopology::PATCH_LIST,
        PrimitiveTopology::Polygon => {
            eprintln!(
                "Draw mode is Polygon with a polygon mode of lines should be a single body and not a bunch of triangles."
            );
            vk::PrimitiveTopology::TRIANGLE_FAN
        }
        _ => {
            unimplemented_msg(format_args!("Unimplemented topology={topology:?}"));
            Default::default()
        }
    }
}

pub fn vertex_format(
    device: &Device,
    mut r#type: vertex_attribute::Type,
    size: vertex_attribute::Size,
) -> vk::Format {
    use vertex_attribute::{Size, Type};

    if device.must_emulate_scaled_formats() {
        if r#type == Type::SScaled {
            r#type = Type::SInt;
        } else if r#type == Type::UScaled {
            r#type = Type::UInt;
        }
    }

    let format = match r#type {
        Type::UnusedEnumDoNotUseBecauseItWillGoAway => {
            debug_assert!(false, "Invalid vertex attribute type!");
            vk::Format::UNDEFINED
        }
        Type::UNorm => match size {
            Size::Size_R8 | Size::Size_A8 => vk::Format::R8_UNORM,
            Size::Size_R8_G8 | Size::Size_G8_R8 => vk::Format::R8G8_UNORM,
            Size::Size_R8_G8_B8 => vk::Format::R8G8B8_UNORM,
            Size::Size_R8_G8_B8_A8 | Size::Size_X8_B8_G8_R8 => vk::Format::R8G8B8A8_UNORM,
            Size::Size_R16 => vk::Format::R16_UNORM,
            Size::Size_R16_G16 => vk::Format::R16G16_UNORM,
            Size::Size_R16_G16_B16 => vk::Format::R16G16B16_UNORM,
            Size::Size_R16_G16_B16_A16 => vk::Format::R16G16B16A16_UNORM,
            Size::Size_A2_B10_G10_R10 => vk::Format::A2B10G10R10_UNORM_PACK32,
            _ => vk::Format::UNDEFINED,
        },
        Type::SNorm => match size {
            Size::Size_R8 | Size::Size_A8 => vk::Format::R8_SNORM,
            Size::Size_R8_G8 | Size::Size_G8_R8 => vk::Format::R8G8_SNORM,
            Size::Size_R8_G8_B8 => vk::Format::R8G8B8_SNORM,
            Size::Size_R8_G8_B8_A8 | Size::Size_X8_B8_G8_R8 => vk::Format::R8G8B8A8_SNORM,
            Size::Size_R16 => vk::Format::R16_SNORM,
            Size::Size_R16_G16 => vk::Format::R16G16_SNORM,
            Size::Size_R16_G16_B16 => vk::Format::R16G16B16_SNORM,
            Size::Size_R16_G16_B16_A16 => vk::Format::R16G16B16A16_SNORM,
            Size::Size_A2_B10_G10_R10 => vk::Format::A2B10G10R10_SNORM_PACK32,
            _ => vk::Format::UNDEFINED,
        },
        Type::UScaled => match size {
            Size::Size_R8 | Size::Size_A8 => vk::Format::R8_USCALED,
            Size::Size_R8_G8 | Size::Size_G8_R8 => vk::Format::R8G8_USCALED,
            Size::Size_R8_G8_B8 => vk::Format::R8G8B8_USCALED,
            Size::Size_R8_G8_B8_A8 | Size::Size_X8_B8_G8_R8 => vk::Format::R8G8B8A8_USCALED,
            Size::Size_R16 => vk::Format::R16_USCALED,
            Size::Size_R16_G16 => vk::Format::R16G16_USCALED,
            Size::Size_R16_G16_B16 => vk::Format::R16G16B16_USCALED,
            Size::Size_R16_G16_B16_A16 => vk::Format::R16G16B16A16_USCALED,
            Size::Size_A2_B10_G10_R10 => vk::Format::A2B10G10R10_USCALED_PACK32,
            _ => vk::Format::UNDEFINED,
        },
        Type::SScaled => match size {
            Size::Size_R8 | Size::Size_A8 => vk::Format::R8_SSCALED,
            Size::Size_R8_G8 | Size::Size_G8_R8 => vk::Format::R8G8_SSCALED,
            Size::Size_R8_G8_B8 => vk::Format::R8G8B8_SSCALED,
            Size::Size_R8_G8_B8_A8 | Size::Size_X8_B8_G8_R8 => vk::Format::R8G8B8A8_SSCALED,
            Size::Size_R16 => vk::Format::R16_SSCALED,
            Size::Size_R16_G16 => vk::Format::R16G16_SSCALED,
            Size::Size_R16_G16_B16 => vk::Format::R16G16B16_SSCALED,
            Size::Size_R16_G16_B16_A16 => vk::Format::R16G16B16A16_SSCALED,
            Size::Size_A2_B10_G10_R10 => vk::Format::A2B10G10R10_SSCALED_PACK32,
            _ => vk::Format::UNDEFINED,
        },
        Type::UInt => match size {
            Size::Size_R8 | Size::Size_A8 => vk::Format::R8_UINT,
            Size::Size_R8_G8 | Size::Size_G8_R8 => vk::Format::R8G8_UINT,
            Size::Size_R8_G8_B8 => vk::Format::R8G8B8_UINT,
            Size::Size_R8_G8_B8_A8 | Size::Size_X8_B8_G8_R8 => vk::Format::R8G8B8A8_UINT,
            Size::Size_R16 => vk::Format::R16_UINT,
            Size::Size_R16_G16 => vk::Format::R16G16_UINT,
            Size::Size_R16_G16_B16 => vk::Format::R16G16B16_UINT,
            Size::Size_R16_G16_B16_A16 => vk::Format::R16G16B16A16_UINT,
            Size::Size_R32 => vk::Format::R32_UINT,
            Size::Size_R32_G32 => vk::Format::R32G32_UINT,
            Size::Size_R32_G32_B32 => vk::Format::R32G32B32_UINT,
            Size::Size_R32_G32_B32_A32 => vk::Format::R32G32B32A32_UINT,
            Size::Size_A2_B10_G10_R10 => vk::Format::A2B10G10R10_UINT_PACK32,
            _ => vk::Format::UNDEFINED,
        },
        Type::SInt => match size {
            Size::Size_R8 | Size::Size_A8 => vk::Format::R8_SINT,
            Size::Size_R8_G8 | Size::Size_G8_R8 => vk::Format::R8G8_SINT,
            Size::Size_R8_G8_B8 => vk::Format::R8G8B8_SINT,
            Size::Size_R8_G8_B8_A8 | Size::Size_X8_B8_G8_R8 => vk::Format::R8G8B8A8_SINT,
            Size::Size_R16 => vk::Format::R16_SINT,
            Size::Size_R16_G16 => vk::Format::R16G16_SINT,
            Size::Size_R16_G16_B16 => vk::Format::R16G16B16_SINT,
            Size::Size_R16_G16_B16_A16 => vk::Format::R16G16B16A16_SINT,
            Size::Size_R32 => vk::Format::R32_SINT,
            Size::Size_R32_G32 => vk::Format::R32G32_SINT,
            Size::Size_R32_G32_B32 => vk::Format::R32G32B32_SINT,
            Size::Size_R32_G32_B32_A32 => vk::Format::R32G32B32A32_SINT,
            Size::Size_A2_B10_G10_R10 => vk::Format::A2B10G10R10_SINT_PACK32,
            _ => vk::Format::UNDEFINED,
        },
        Type::Float => match size {
            Size::Size_R16 => vk::Format::R16_SFLOAT,
            Size::Size_R16_G16 => vk::Format::R16G16_SFLOAT,
            Size::Size_R16_G16_B16 => vk::Format::R16G16B16_SFLOAT,
            Size::Size_R16_G16_B16_A16 => vk::Format::R16G16B16A16_SFLOAT,
            Size::Size_R32 => vk::Format::R32_SFLOAT,
            Size::Size_R32_G32 => vk::Format::R32G32_SFLOAT,
            Size::Size_R32_G32_B32 => vk::Format::R32G32B32_SFLOAT,
            Size::Size_R32_G32_B32_A32 => vk::Format::R32G32B32A32_SFLOAT,
            Size::Size_B10_G11_R11 => vk::Format::B10G11R11_UFLOAT_PACK32,
            _ => vk::Format::UNDEFINED,
        },
        _ => vk::Format::UNDEFINED,
    };

    if format == vk::Format::UNDEFINED {
        unimplemented_msg(format_args!(
            "Unimplemented vertex format of type={:?} and size={size:?}",
            r#type
        ));
    }

    device.get_supported_format(format, vk::FormatFeatureFlags::VERTEX_BUFFER, FormatType::Buffer)
}

pub fn comparison_op(comparison: ComparisonOp) -> vk::CompareOp {
    match comparison {
        ComparisonOp::Never_D3D | ComparisonOp::Never_GL => vk::CompareOp::NEVER,
        ComparisonOp::Less_D3D | ComparisonOp::Less_GL => vk::CompareOp::LESS,
        ComparisonOp::Equal_D3D | ComparisonOp::Equal_GL => vk::CompareOp::EQUAL,
        ComparisonOp::LessEqual_D3D | ComparisonOp::LessEqual_GL => vk::CompareOp::LESS_OR_EQUAL,
        ComparisonOp::Greater_D3D | ComparisonOp::Greater_GL => vk::CompareOp::GREATER,
        ComparisonOp::NotEqual_D3D | ComparisonOp::NotEqual_GL => vk::CompareOp::NOT_EQUAL,
        ComparisonOp::GreaterEqual_D3D | ComparisonOp::GreaterEqual_GL => {
            vk::CompareOp::GREATER_OR_EQUAL
        }
        ComparisonOp::Always_D3D | ComparisonOp::Always_GL => vk::CompareOp::ALWAYS,
        _ => {
            unimplemented_msg(format_args!("Unimplemented comparison op={comparison:?}"));
            Default::default()
        }
    }
}

pub fn index_format(index_format: IndexFormat) -> vk::IndexType {
    match index_format {
        IndexFormat::UnsignedByte => vk::IndexType::UINT8_EXT,
        IndexFormat::UnsignedShort => vk::IndexType::UINT16,
        IndexFormat::UnsignedInt => vk::IndexType::UINT32,
        _ => {
            unimplemented_msg(format_args!("Unimplemented index_format={index_format:?}"));
            Default::default()
        }
    }
}

pub fn stencil_op(stencil_op: stencil_op::Op) -> vk::StencilOp {
    match stencil_op {
        stencil_op::Op::Keep_D3D | stencil_op::Op::Keep_GL => vk::StencilOp::KEEP,
        stencil_op::Op::Zero_D3D | stencil_op::Op::Zero_GL => vk::StencilOp::ZERO,
        stencil_op::Op::Replace_D3D | stencil_op::Op::Replace_GL => vk::StencilOp::REPLACE,
        stencil_op::Op::IncrSaturate_D3D | stencil_op::Op::IncrSaturate_GL => {
            vk::StencilOp::INCREMENT_AND_CLAMP
        }
        stencil_op::Op::DecrSaturate_D3D | stencil_op::Op::DecrSaturate_GL => {
            vk::StencilOp::DECREMENT_AND_CLAMP
        }
        stencil_op::Op::Invert_D3D | stencil_op::Op::Invert_GL => vk::StencilOp::INVERT,
        stencil_op::Op::Incr_D3D | stencil_op::Op::Incr_GL => vk::StencilOp::INCREMENT_AND_WRAP,
        stencil_op::Op::Decr_D3D | stencil_op::Op::Decr_GL => vk::StencilOp::DECREMENT_AND_WRAP,
        _ => {
            unimplemented_msg(format_args!("Unimplemented stencil op={stencil_op:?}"));
            Default::default()
        }
    }
}

pub fn blend_equation(equation: blend::Equation) -> vk::BlendOp {
    match equation {
        blend::Equation::Add_D3D | blend::Equation::Add_GL => vk::BlendOp::ADD,
        blend::Equation::Subtract_D3D | blend::Equation::Subtract_GL => vk::BlendOp::SUBTRACT,
        blend::Equation::ReverseSubtract_D3D | blend::Equation::ReverseSubtract_GL => {
            vk::BlendOp::REVERSE_SUBTRACT
        }
        blend::Equation::Min_D3D | blend::Equation::Min_GL => vk::BlendOp::MIN,
        blend::Equation::Max_D3D | blend::Equation::Max_GL => vk::BlendOp::MAX,
        _ => {
            unimplemented_msg(format_args!("Unimplemented blend equation={equation:?}"));
            Default::default()
        }
    }
}

pub fn blend_factor(factor: blend::Factor) -> vk::BlendFactor {
    match factor {
        blend::Factor::Zero_D3D | blend::Factor::Zero_GL => vk::BlendFactor::ZERO,
        blend::Factor::One_D3D | blend::Factor::One_GL => vk::BlendFactor::ONE,
        blend::Factor::SourceColor_D3D | blend::Factor::SourceColor_GL => {
            vk::BlendFactor::SRC_COLOR
        }
        blend::Factor::OneMinusSourceColor_D3D | blend::Factor::OneMinusSourceColor_GL => {
            vk::BlendFactor::ONE_MINUS_SRC_COLOR
        }
        blend::Factor::SourceAlpha_D3D | blend::Factor::SourceAlpha_GL => {
            vk::BlendFactor::SRC_ALPHA
        }
        blend::Factor::OneMinusSourceAlpha_D3D | blend::Factor::OneMinusSourceAlpha_GL => {
            vk::BlendFactor::ONE_MINUS_SRC_ALPHA
        }
        blend::Factor::DestAlpha_D3D | blend::Factor::DestAlpha_GL => vk::BlendFactor::DST_ALPHA,
        blend::Factor::OneMinusDestAlpha_D3D | blend::Factor::OneMinusDestAlpha_GL => {
            vk::BlendFactor::ONE_MINUS_DST_ALPHA
        }
        blend::Factor::DestColor_D3D | blend::Factor::DestColor_GL => vk::BlendFactor::DST_COLOR,
        blend::Factor::OneMinusDestColor_D3D | blend::Factor::OneMinusDestColor_GL => {
            vk::BlendFactor::ONE_MINUS_DST_COLOR
        }
        blend::Factor::SourceAlphaSaturate_D3D | blend::Factor::SourceAlphaSaturate_GL => {
            vk::BlendFactor::SRC_ALPHA_SATURATE
        }
        blend::Factor::Source1Color_D3D | blend::Factor::Source1Color_GL => {
            vk::BlendFactor::SRC1_COLOR
        }
        blend::Factor::OneMinusSource1Color_D3D | blend::Factor::OneMinusSource1Color_GL => {
            vk::BlendFactor::ONE_MINUS_SRC1_COLOR
        }
        blend::Factor::Source1Alpha_D3D | blend::Factor::Source1Alpha_GL => {
            vk::BlendFactor::SRC1_ALPHA
        }
        blend::Factor::OneMinusSource1Alpha_D3D | blend::Factor::OneMinusSource1Alpha_GL => {
            vk::BlendFactor::ONE_MINUS_SRC1_ALPHA
        }
        blend::Factor::BlendFactor_D3D | blend::Factor::ConstantColor_GL => {
            vk::BlendFactor::CONSTANT_COLOR
        }
        blend::Factor::OneMinusBlendFactor_D3D | blend::Factor::OneMinusConstantColor_GL => {
            vk::BlendFactor::ONE_MINUS_CONSTANT_COLOR
        }
        blend::Factor::BothSourceAlpha_D3D | blend::Factor::ConstantAlpha_GL => {
            vk::BlendFactor::CONSTANT_ALPHA
        }
        blend::Factor::OneMinusBothSourceAlpha_D3D | blend::Factor::OneMinusConstantAlpha_GL => {
            vk::BlendFactor::ONE_MINUS_CONSTANT_ALPHA
        }
        _ => {
            unimplemented_msg(format_args!("Unimplemented blend factor={factor:?}"));
            Default::default()
        }
    }
}

pub fn front_face(front_face: FrontFace) -> vk::FrontFace {
    match front_face {
        FrontFace::ClockWise => vk::FrontFace::CLOCKWISE,
        FrontFace::CounterClockWise => vk::FrontFace::COUNTER_CLOCKWISE,
        _ => {
            unimplemented_msg(format_args!("Unimplemented front face={front_face:?}"));
            Default::default()
        }
    }
}

pub fn cull_face(cull_face: CullFace) -> vk::CullModeFlags {
    match cull_face {
        CullFace::Front => vk::CullModeFlags::FRONT,
        CullFace::Back => vk::CullModeFlags::BACK,
        CullFace::FrontAndBack => vk::CullModeFlags::FRONT_AND_BACK,
        _ => {
            unimplemented_msg(format_args!("Unimplemented cull face={cull_face:?}"));
            Default::default()
        }
    }
}

pub fn polygon_mode(polygon_mode: PolygonMode) -> vk::PolygonMode {
    match polygon_mode {
        PolygonMode::Point => vk::PolygonMode::POINT,
        PolygonMode::Line => vk::PolygonMode::LINE,
        PolygonMode::Fill => vk::PolygonMode::FILL,
        _ => {
            unimplemented_msg(format_args!("Unimplemented polygon mode={polygon_mode:?}"));
            Default::default()
        }
    }
}

pub fn swizzle_source(swizzle: SwizzleSource) -> vk::ComponentSwizzle {
    match swizzle {
        SwizzleSource::Zero => vk::ComponentSwizzle::ZERO,
        SwizzleSource::R => vk::ComponentSwizzle::R,
        SwizzleSource::G => vk::ComponentSwizzle::G,
        SwizzleSource::B => vk::ComponentSwizzle::B,
        SwizzleSource::A => vk::ComponentSwizzle::A,
        SwizzleSource::OneInt | SwizzleSource::OneFloat => vk::ComponentSwizzle::ONE,
        _ => {
            unimplemented_msg(format_args!("Unimplemented swizzle source={swizzle:?}"));
            Default::default()
        }
    }
}

pub fn viewport_swizzle(swizzle: ViewportSwizzle) -> vk::ViewportCoordinateSwizzleNV {
    match swizzle {
        ViewportSwizzle::PositiveX => vk::ViewportCoordinateSwizzleNV::POSITIVE_X,
        ViewportSwizzle::NegativeX => vk::ViewportCoordinateSwizzleNV::NEGATIVE_X,
        ViewportSwizzle::PositiveY => vk::ViewportCoordinateSwizzleNV::POSITIVE_Y,
        ViewportSwizzle::NegativeY => vk::ViewportCoordinateSwizzleNV::NEGATIVE_Y,
        ViewportSwizzle::PositiveZ => vk::ViewportCoordinateSwizzleNV::POSITIVE_Z,
        ViewportSwizzle::NegativeZ => vk::ViewportCoordinateSwizzleNV::NEGATIVE_Z,
        ViewportSwizzle::PositiveW => vk::ViewportCoordinateSwizzleNV::POSITIVE_W,
        ViewportSwizzle::NegativeW => vk::ViewportCoordinateSwizzleNV::NEGATIVE_W,
        _ => {
            debug_assert!(false, "Invalid swizzle={swizzle:?}");
            Default::default()
        }
    }
}

pub fn sampler_reduction(reduction: SamplerReduction) -> vk::SamplerReductionMode {
    match reduction {
        SamplerReduction::WeightedAverage => vk::SamplerReductionMode::WEIGHTED_AVERAGE,
        SamplerReduction::Min => vk::SamplerReductionMode::MIN,
        SamplerReduction::Max => vk::SamplerReductionMode::MAX,
        _ => {
            debug_assert!(false, "Invalid sampler mode={reduction:?}");
            vk::SamplerReductionMode::WEIGHTED_AVERAGE
        }
    }
}

pub fn msaa_mode(msaa_mode: MsaaMode) -> vk::SampleCountFlags {
    match msaa_mode {
        MsaaMode::Msaa1x1 => vk::SampleCountFlags::TYPE_1,
        MsaaMode::Msaa2x1 | MsaaMode::Msaa2x1_D3D => vk::SampleCountFlags::TYPE_2,
        MsaaMode::Msaa2x2 | MsaaMode::Msaa2x2_VC4 | MsaaMode::Msaa2x2_VC12 => {
            vk::SampleCountFlags::TYPE_4
        }
        MsaaMode::Msaa4x2
        | MsaaMode::Msaa4x2_D3D
        | MsaaMode::Msaa4x2_VC8
        | MsaaMode::Msaa4x2_VC24 => vk::SampleCountFlags::TYPE_8,
        MsaaMode::Msaa4x4 => vk::SampleCountFlags::TYPE_16,
        _ => {
            debug_assert!(false, "Invalid msaa_mode={msaa_mode:?}");
            vk::SampleCountFlags::TYPE_1
        }
    }
}
