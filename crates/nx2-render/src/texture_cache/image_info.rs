//! `video_core/texture_cache/image_info` (.h and.cpp) (upstream reference).
//!
//! SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
//! SPDX-License-Identifier: GPL-3.0-or-later
//! SPDX-License-Identifier: GPL-2.0-or-later

use crate::common::settings;
use crate::fermi_2d;
use crate::maxwell_3d::{RenderTargetConfig, Zeta, ZetaSize, tile_mode, zeta_size};
use crate::maxwell_dma::ImageOperand;
use crate::surface::{
    PixelFormat, SurfaceType, bytes_per_block, get_format_type, is_pixel_format_astc,
    pixel_format_from_depth_format, pixel_format_from_render_target_format,
};
use crate::texture_cache::format_lookup_table::pixel_format_from_texture_info;
use crate::texture_cache::samples_helper::{num_samples, num_samples_x, num_samples_y};
use crate::texture_cache::types::{Extent3D, ImageType, SubresourceExtent};
use crate::texture_cache::util::{calculate_layer_size, calculate_layer_stride};
use crate::textures::texture::{MsaaMode, TICEntry, TextureType};

/// Native descriptors address the selected view directly. The legacy NVN
/// layer-base bookkeeping is not an additional array prefix for this ABI.
pub const fn texture_view_header(mut entry: TICEntry, native: bool) -> TICEntry {
    if native {
        entry.assign_layer_base_0_2(0);
        entry.assign_layer_base_3_7(0);
        entry.assign_layer_base_8_10(0);
    }
    entry
}

/// The flags are first, for the cache line of `ImageBase` that every draw reads.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct ImageInfo {
    pub native_tiling: bool,
    pub maxwell_gob_layout: bool,
    pub rescaleable: bool,
    pub downscaleable: bool,
    pub forced_flushed: bool,
    pub dma_downloaded: bool,
    pub is_sparse: bool,
    /// ASTC data whose blocks carry no alpha: re-compressed to BC1 instead of BC3 (half the size).
    pub astc_opaque: bool,
    pub format: PixelFormat,
    pub r#type: ImageType,
    pub resources: SubresourceExtent,
    pub size: Extent3D,
    /// In C++ a union with `pitch`, which is `block.width` here (see [`ImageInfo::pitch`]).
    pub block: Extent3D,
    pub layer_stride: u32,
    pub maybe_unaligned_layer_stride: u32,
    pub num_samples: u32,
    pub tile_width_spacing: u32,
}

impl Default for ImageInfo {
    fn default() -> Self {
        Self {
            format: PixelFormat::Invalid,
            r#type: ImageType::E1D,
            resources: SubresourceExtent::default(),
            size: Extent3D { width: 1, height: 1, depth: 1 },
            block: Extent3D { width: 0, height: 0, depth: 0 },
            layer_stride: 0,
            maybe_unaligned_layer_stride: 0,
            num_samples: 1,
            tile_width_spacing: 0,
            native_tiling: false,
            maxwell_gob_layout: false,
            rescaleable: false,
            downscaleable: false,
            forced_flushed: false,
            dma_downloaded: false,
            is_sparse: false,
            astc_opaque: false,
        }
    }
}

const RESCALE_HEIGHT_THRESHOLD: u32 = 288;
const DOWNSCALE_HEIGHT_THRESHOLD: u32 = 512;

fn is_bc7(format: PixelFormat) -> bool {
    format == PixelFormat::BC7_UNORM || format == PixelFormat::BC7_SRGB
}

fn is_block_compressed(format: PixelFormat) -> bool {
    if is_pixel_format_astc(format) {
        return true;
    }
    matches!(
        format,
        PixelFormat::BC1_RGBA_UNORM
            | PixelFormat::BC2_UNORM
            | PixelFormat::BC3_UNORM
            | PixelFormat::BC4_UNORM
            | PixelFormat::BC4_SNORM
            | PixelFormat::BC5_UNORM
            | PixelFormat::BC5_SNORM
            | PixelFormat::BC6H_UFLOAT
            | PixelFormat::BC6H_SFLOAT
            | PixelFormat::BC7_UNORM
            | PixelFormat::BC7_SRGB
            // sRGB conversion picks another pixel format with the same stored blocks: both views of one
            // allocation have to select the same order.
            | PixelFormat::BC1_RGBA_SRGB
            | PixelFormat::BC2_SRGB
            | PixelFormat::BC3_SRGB
    )
}

/// Whether the header asks for the Maxwell GOB order on a surface that is uploaded that way: colour grading volumes,
/// block-compressed art and 8-bit coverage atlases. Sampled in the Switch 2 order those show a shifted grid over text and
/// UI art. With `any_format`, every hinted single-sample block-linear surface.
pub fn is_maxwell_gob_upload(info: &ImageInfo, config: &TICEntry, any_format: bool) -> bool {
    if config.load_store_hint() == 0
        || !config.is_block_linear()
        || is_bc7(info.format)
        || info.num_samples != 1
    {
        return false;
    }
    if any_format {
        return true;
    }
    if config.base_layer() != 0 {
        return false;
    }
    if info.r#type == ImageType::E3D {
        // The colour grading LUTs, and a 128^3 R8 cloud density volume. Other shapes have
        // no evidence of their order (and 3D DMA fills are never accelerated): they stay native.
        let cube = |side| Extent3D { width: side, height: side, depth: side };
        return info.resources.levels == 1
            && ((info.format == PixelFormat::A8B8G8R8_UNORM && info.size == cube(16))
                || (info.format == PixelFormat::R8_UNORM && info.size == cube(128)));
    }
    is_block_compressed(info.format) || info.format == PixelFormat::R8_UNORM
}

fn byte_size_to_format(bytes_per_pixel: u32) -> PixelFormat {
    match bytes_per_pixel {
        1 => PixelFormat::R8_UINT,
        2 => PixelFormat::R8G8_UINT,
        4 => PixelFormat::A8B8G8R8_UINT,
        8 => PixelFormat::R16G16B16A16_UINT,
        16 => PixelFormat::R32G32B32A32_UINT,
        _ => {
            eprintln!("Unimplemented bytes_per_pixel={bytes_per_pixel}");
            PixelFormat::Invalid
        }
    }
}

impl ImageInfo {
    /// The bytes of a row of a pitch linear image.
    pub const fn pitch(&self) -> u32 {
        self.block.width
    }

    pub const fn set_pitch(&mut self, pitch: u32) {
        self.block.width = pitch;
    }

    /// `ImageInfo(const TICEntry&)`
    pub fn from_tic(config: &TICEntry) -> Self {
        let mut info = Self::default();
        info.forced_flushed = config.is_pitch_linear() && !settings::reactive_flushing();
        info.dma_downloaded = info.forced_flushed;
        info.format = pixel_format_from_texture_info(
            config.format(),
            config.r_type(),
            config.g_type(),
            config.b_type(),
            config.a_type(),
            config.srgb_conversion() != 0,
        );
        info.num_samples = num_samples(config.msaa_mode()) as u32;
        info.resources.levels = config.max_mip_level() as i32 + 1;
        if config.is_pitch_linear() {
            info.set_pitch(config.pitch());
        } else if config.is_block_linear() {
            info.block = Extent3D {
                width: config.block_width(),
                height: config.block_height(),
                depth: config.block_depth(),
            };
            info.maxwell_gob_layout = config.load_store_hint() != 0
                && (config.texture_type() == TextureType::TextureCubeArray
                    || (config.texture_type() != TextureType::Texture3D && is_bc7(info.format)));
        }
        info.rescaleable = false;
        info.is_sparse = config.is_sparse() != 0;
        info.tile_width_spacing = config.tile_width_spacing();
        if config.texture_type() != TextureType::Texture2D
            && config.texture_type() != TextureType::Texture2DNoMipmap
        {
            debug_assert!(!config.is_pitch_linear());
        }
        let mut tex_type = config.texture_type();
        if config.depth() > 1 || config.base_layer() != 0 {
            tex_type = match tex_type {
                TextureType::Texture1D => TextureType::Texture1DArray,
                TextureType::Texture2D => TextureType::Texture2DArray,
                TextureType::TextureCubemap => TextureType::TextureCubeArray,
                other => other,
            };
        }
        let base_layer = config.base_layer() as i32;
        let depth = config.depth() as i32;
        match tex_type {
            TextureType::Texture1D => {
                debug_assert!(config.base_layer() == 0);
                info.r#type = ImageType::E1D;
                info.size.width = config.width();
                info.resources.layers = 1;
            }
            TextureType::Texture1DArray => {
                info.r#type = ImageType::E1D;
                info.size.width = config.width();
                info.resources.layers = base_layer + depth;
            }
            TextureType::Texture2D | TextureType::Texture2DNoMipmap => {
                debug_assert!(config.depth() == 1);
                info.r#type =
                    if config.is_pitch_linear() { ImageType::Linear } else { ImageType::E2D };
                info.rescaleable = !config.is_pitch_linear();
                info.size.width = config.width();
                info.size.height = config.height();
                info.resources.layers = base_layer + 1;
            }
            TextureType::Texture2DArray => {
                info.r#type = ImageType::E2D;
                info.rescaleable = true;
                info.size.width = config.width();
                info.size.height = config.height();
                info.resources.layers = base_layer + depth;
            }
            TextureType::TextureCubemap => {
                debug_assert!(config.depth() == 1);
                info.r#type = ImageType::E2D;
                info.size.width = config.width();
                info.size.height = config.height();
                info.resources.layers = base_layer + 6;
            }
            TextureType::TextureCubeArray => {
                if config.load_store_hint() != 0 && !info.maxwell_gob_layout {
                    eprintln!("Unimplemented load_store_hint of a cube array");
                }
                info.r#type = ImageType::E2D;
                info.size.width = config.width();
                info.size.height = config.height();
                info.resources.layers = base_layer + depth * 6;
            }
            TextureType::Texture3D => {
                debug_assert!(config.base_layer() == 0);
                info.r#type = ImageType::E3D;
                info.size.width = config.width();
                info.size.height = config.height();
                info.size.depth = config.depth();
                info.resources.layers = 1;
            }
            TextureType::Texture1DBuffer => {
                info.r#type = ImageType::Buffer;
                info.size.width = config.width();
                info.resources.layers = 1;
            }
            _ => debug_assert!(false, "Invalid texture_type={}", tex_type.0),
        }
        if info.num_samples > 1 {
            info.size.width *= num_samples_x(config.msaa_mode()) as u32;
            info.size.height *= num_samples_y(config.msaa_mode()) as u32;
        }
        if info.r#type != ImageType::Linear {
            info.layer_stride = calculate_layer_stride(&info);
            info.maybe_unaligned_layer_stride = calculate_layer_size(&info);
            info.rescaleable &= info.block.depth == 0 && info.resources.levels == 1;
            info.rescaleable &= info.size.height > RESCALE_HEIGHT_THRESHOLD
                || get_format_type(info.format) != SurfaceType::ColorTexture;
            info.downscaleable = info.size.height > DOWNSCALE_HEIGHT_THRESHOLD;
        }
        info
    }

    /// `ImageInfo(const RenderTargetConfig&, MsaaMode)`
    pub fn from_render_target(ct: &RenderTargetConfig, msaa_mode: MsaaMode) -> Self {
        let mut info = Self::default();
        let is_pitch_linear = ct.tile_mode.is_pitch_linear() != 0;
        info.forced_flushed = is_pitch_linear && !settings::reactive_flushing();
        info.dma_downloaded = info.forced_flushed;
        info.format = pixel_format_from_render_target_format(ct.format);
        info.rescaleable = false;
        if is_pitch_linear {
            debug_assert!(
                ct.tile_mode.dim_control() == tile_mode::DimensionControl::DefineArraySize
            );
            info.r#type = ImageType::Linear;
            info.set_pitch(ct.width);
            info.size = Extent3D {
                width: ct.width / bytes_per_block(info.format),
                height: ct.height,
                depth: 1,
            };
            return info;
        }
        info.size.width = ct.width;
        info.size.height = ct.height;
        info.layer_stride = ct.array_pitch.wrapping_mul(4);
        info.maybe_unaligned_layer_stride = info.layer_stride;
        info.num_samples = num_samples(msaa_mode) as u32;
        info.block = Extent3D {
            width: ct.tile_mode.block_width(),
            height: ct.tile_mode.block_height(),
            depth: ct.tile_mode.block_depth(),
        };
        if ct.tile_mode.dim_control() == tile_mode::DimensionControl::DefineDepthSize {
            info.r#type = ImageType::E3D;
            info.size.depth = ct.depth();
        } else {
            info.rescaleable = info.block.depth == 0;
            info.rescaleable &= info.size.height > RESCALE_HEIGHT_THRESHOLD;
            info.downscaleable = info.size.height > DOWNSCALE_HEIGHT_THRESHOLD;
            info.r#type = ImageType::E2D;
            info.resources.layers = ct.depth() as i32;
        }
        info
    }

    /// `ImageInfo(const Zeta&, const ZetaSize&, MsaaMode)`
    pub fn from_zeta(zt: &Zeta, zt_size: &ZetaSize, msaa_mode: MsaaMode) -> Self {
        let mut info = Self::default();
        let is_pitch_linear = zt.tile_mode.is_pitch_linear() != 0;
        info.forced_flushed = is_pitch_linear && !settings::reactive_flushing();
        info.dma_downloaded = info.forced_flushed;
        info.format = pixel_format_from_depth_format(zt.format);
        info.size.width = zt_size.width;
        info.size.height = zt_size.height;
        info.rescaleable = false;
        info.resources.levels = 1;
        info.layer_stride = zt.array_pitch.wrapping_mul(4);
        info.maybe_unaligned_layer_stride = info.layer_stride;
        info.num_samples = num_samples(msaa_mode) as u32;
        info.block = Extent3D {
            width: zt.tile_mode.block_width(),
            height: zt.tile_mode.block_height(),
            depth: zt.tile_mode.block_depth(),
        };
        if is_pitch_linear {
            debug_assert!(
                zt.tile_mode.dim_control() == tile_mode::DimensionControl::DefineArraySize
            );
            info.r#type = ImageType::Linear;
            info.set_pitch(info.size.width * bytes_per_block(info.format));
        } else if zt.tile_mode.dim_control() == tile_mode::DimensionControl::DefineDepthSize {
            debug_assert!(zt_size.dim_control() == zeta_size::DimensionControl::ArraySizeIsOne);
            info.r#type = ImageType::E3D;
            info.size.depth = zt_size.depth();
        } else {
            info.rescaleable = info.block.depth == 0;
            info.downscaleable = info.size.height > 512;
            info.r#type = ImageType::E2D;
            info.resources.layers =
                if zt_size.dim_control() == zeta_size::DimensionControl::DefineArraySize {
                    zt_size.depth() as i32
                } else {
                    1
                };
        }
        info
    }

    /// `ImageInfo(const Fermi2D::Surface&)`
    pub fn from_fermi_2d(config: &fermi_2d::Surface) -> Self {
        let mut info = Self::default();
        if config.layer != 0 {
            eprintln!("Unimplemented: Surface layer is not zero");
        }
        let is_pitch = config.linear == fermi_2d::MemoryLayout::Pitch;
        info.forced_flushed = is_pitch && !settings::reactive_flushing();
        info.dma_downloaded = info.forced_flushed;
        info.format = pixel_format_from_render_target_format(config.format);
        info.rescaleable = false;
        if is_pitch {
            info.r#type = ImageType::Linear;
            info.size = Extent3D {
                width: config.pitch / bytes_per_block(info.format),
                height: config.height,
                depth: 1,
            };
            info.set_pitch(config.pitch);
        } else {
            info.r#type = if config.block_depth() > 0 { ImageType::E3D } else { ImageType::E2D };

            info.block = Extent3D {
                width: config.block_width(),
                height: config.block_height(),
                depth: config.block_depth(),
            };
            // 3D blits with more than once slice are not implemented for now
            // Render to individual slices
            info.size = Extent3D { width: config.width, height: config.height, depth: 1 };
            info.rescaleable = info.block.depth == 0 && info.size.height > RESCALE_HEIGHT_THRESHOLD;
            info.downscaleable = info.size.height > DOWNSCALE_HEIGHT_THRESHOLD;
        }
        info
    }

    /// `ImageInfo(const Tegra::DMA::ImageOperand&)`
    pub fn from_dma(config: &ImageOperand) -> Self {
        let mut info = Self::default();
        let params = &config.params;
        info.format = byte_size_to_format(config.bytes_per_pixel);
        info.r#type = if params.block_size.depth() > 0 { ImageType::E3D } else { ImageType::E2D };
        info.num_samples = 1;
        info.block = Extent3D {
            width: params.block_size.width(),
            height: params.block_size.height(),
            depth: params.block_size.depth(),
        };
        info.size = Extent3D { width: params.width, height: params.height, depth: params.depth };
        info.tile_width_spacing = 0;
        info.resources.levels = 1;
        info.resources.layers = 1;
        info.layer_stride = calculate_layer_stride(&info);
        info.maybe_unaligned_layer_stride = calculate_layer_size(&info);
        info.rescaleable = info.block.depth == 0 && info.size.height > RESCALE_HEIGHT_THRESHOLD;
        info.downscaleable = info.size.height > DOWNSCALE_HEIGHT_THRESHOLD;
        info
    }
}
