// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

//! `video_core/renderer_vulkan/vk_texture_cache` (.h and.cpp) (upstream reference).
//!
//! What C++ reaches through references that `TextureCacheRuntime` stores is an argument here, in the order of its
//! constructor: scheduler, (the blit helper's) state tracker, memory allocator, staging buffer pool, blit helper,
//! render pass cache, descriptor pool, compute pass descriptor queue. Each function takes only those that it, or what
//! it calls, uses. `ImageView::slot_images`, a stored pointer in C++, is an argument too, as is the runtime for an `Image`.
//! What a destructor does through such a reference is in a function that the owner calls (`Image::destroy`).

use std::cell::{Cell, OnceCell};
use std::collections::VecDeque;
use std::ops::{Deref, DerefMut};
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::time::Instant;

use ash::vk;

use crate::cache_types::{DAddr, GPUVAddr, VAddr};
use crate::common::settings::{self, AstcDecodeMode, AstcRecompression, ResolutionScalingInfo};
use crate::common::slot_vector::SlotVector;
use crate::compatible_formats::is_view_compatible;
use crate::fermi_2d;
use crate::nx2::{self, SparseRegions};
use crate::renderer_vulkan::FastHashMap;
use crate::renderer_vulkan::blit_image::BlitImageHelper;
use crate::renderer_vulkan::framebuffer_limits::{FramebufferSize, clamp_framebuffer_size};
use crate::renderer_vulkan::maxwell_to_vk::{self, FormatInfo};
use crate::renderer_vulkan::vk_compute_pass::{
    ASTCDecoderPass, AstcBcPass, BcEncoderPass, BlockLinearSwizzle2DPass,
    BlockLinearUnswizzle2DPass, BlockLinearUnswizzle3DPass, DepthStencilPackPass,
    transcode_astc_batches,
};
use crate::renderer_vulkan::vk_depth_stencil_download::{
    D24S8DownloadPlanes, append_d24s8_download_scatter, split_d24s8_download,
};
use crate::renderer_vulkan::vk_descriptor_pool::DescriptorPool;
use crate::renderer_vulkan::vk_render_pass_cache::{
    RenderPassCache, RenderPassKey, supports_depth_stencil_resolve,
};
use crate::renderer_vulkan::vk_scheduler::Scheduler;
use crate::renderer_vulkan::vk_staging_buffer_pool::{StagingBufferPool, StagingBufferRef};
use crate::renderer_vulkan::vk_state_tracker::StateTracker;
use crate::renderer_vulkan::vk_update_descriptor::ComputePassDescriptorQueue;
use crate::shader_environment::shader_info::{
    ImageFormat, NUM_TEXTURE_TYPES, TexturePixelFormat, TextureType,
};
use crate::surface::{
    self, MAX_PIXEL_FORMAT, PixelFormat, SurfaceType, bytes_per_block, default_block_height,
    default_block_width, get_format_type, is_pixel_format_astc, is_pixel_format_bcn,
    is_pixel_format_etc2, is_pixel_format_integer, is_pixel_format_srgb,
};
use crate::texture_cache::depth_image_reuse::{
    DepthImageReuseKey, DepthImageReusePool, TransientImageReuseKey, TransientImageReusePool,
};
use crate::texture_cache::formatter;
use crate::texture_cache::host_mip_limits::{
    append_host_mip_entries, host_mip_level_count, is_host_mip_level, limit_host_mip_range,
};
use crate::texture_cache::image_base::{
    ImageAllocBase, ImageBase, ImageFlagBits, NullImageParams, note_sampling_change,
};
use crate::texture_cache::image_info::ImageInfo;
use crate::texture_cache::image_pool::ImagePool as ImagePoolBase;
use crate::texture_cache::image_view_base::{
    ImageViewBase, ImageViewFlagBits, NullImageViewParams,
};
use crate::texture_cache::image_view_info::ImageViewInfo;
use crate::texture_cache::render_targets::RenderTargets;
use crate::texture_cache::samples_helper::samples_log2;
use crate::texture_cache::texture_cache_base::{DepthFeedback, RasterizerFlush, RecycledFill};
use crate::texture_cache::types::{
    BufferCopy, BufferImageCopy, Extent3D, ImageCopy, ImageId, ImageType, ImageViewType, LevelRect,
    NULL_IMAGE_ID, NUM_RT, Offset2D, Offset3D, Region2D, SubresourceLayers, SubresourceRange,
    SwizzleParameters,
};
use crate::texture_cache::util;
use crate::textures::texture::{SwizzleSource, TSCEntry, TextureMipmapFilter};
use crate::vulkan_common::vulkan_device::{Device, FormatType};
use crate::vulkan_common::vulkan_memory_allocator::{
    self, MemoryAllocator, MemoryUsage, unbacked_fallback, vma,
};
use crate::vulkan_common::vulkan_wrapper::{
    self as vkw, PIPELINE_STAGE_GRAPHICS_COMPUTE, PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER,
    log_error, log_info, log_warning,
};

/// `std::getenv`.
fn getenv(name: &str) -> Option<String> {
    std::env::var(name).ok()
}

/// `std::strtoull(value, nullptr, 10)`.
fn strtoull(value: &str) -> u64 {
    let digits = value.trim_start();
    let end = digits.find(|c: char| !c.is_ascii_digit()).unwrap_or(digits.len());
    digits[..end].parse().unwrap_or(0)
}

/// `VkImageMemoryBarrier` with its fields in their order. Every one in this file ignores the queue families.
fn image_memory_barrier(
    src_access_mask: vk::AccessFlags,
    dst_access_mask: vk::AccessFlags,
    old_layout: vk::ImageLayout,
    new_layout: vk::ImageLayout,
    image: vk::Image,
    subresource_range: vk::ImageSubresourceRange,
) -> vk::ImageMemoryBarrier<'static> {
    vk::ImageMemoryBarrier {
        src_access_mask,
        dst_access_mask,
        old_layout,
        new_layout,
        src_queue_family_index: vk::QUEUE_FAMILY_IGNORED,
        dst_queue_family_index: vk::QUEUE_FAMILY_IGNORED,
        image,
        subresource_range,
        ..Default::default()
    }
}

fn buffer_memory_barrier(
    src_access_mask: vk::AccessFlags,
    dst_access_mask: vk::AccessFlags,
    buffer: vk::Buffer,
    offset: vk::DeviceSize,
    size: vk::DeviceSize,
) -> vk::BufferMemoryBarrier<'static> {
    vk::BufferMemoryBarrier {
        src_access_mask,
        dst_access_mask,
        src_queue_family_index: vk::QUEUE_FAMILY_IGNORED,
        dst_queue_family_index: vk::QUEUE_FAMILY_IGNORED,
        buffer,
        offset,
        size,
        ..Default::default()
    }
}

fn memory_barrier(
    src_access_mask: vk::AccessFlags,
    dst_access_mask: vk::AccessFlags,
) -> vk::MemoryBarrier<'static> {
    vk::MemoryBarrier { src_access_mask, dst_access_mask, ..Default::default() }
}

/// `VkImageSubresourceRange{aspect, level, levels, layer, layers}`.
const fn subresource_range(
    aspect_mask: vk::ImageAspectFlags,
    base_mip_level: u32,
    level_count: u32,
    base_array_layer: u32,
    layer_count: u32,
) -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange {
        aspect_mask,
        base_mip_level,
        level_count,
        base_array_layer,
        layer_count,
    }
}

/// `VkImageSubresourceLayers{aspect, level, layer, layers}`.
const fn subresource_layers(
    aspect_mask: vk::ImageAspectFlags,
    mip_level: u32,
    base_array_layer: u32,
    layer_count: u32,
) -> vk::ImageSubresourceLayers {
    vk::ImageSubresourceLayers { aspect_mask, mip_level, base_array_layer, layer_count }
}

const fn extent_3d(width: u32, height: u32, depth: u32) -> vk::Extent3D {
    vk::Extent3D { width, height, depth }
}

fn depth_stencil_aspect() -> vk::ImageAspectFlags {
    vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL
}

fn same_swizzle(a: &vk::ComponentMapping, b: &vk::ComponentMapping) -> bool {
    a.r == b.r && a.g == b.g && a.b == b.b && a.a == b.a
}

#[must_use]
fn host_mip_count(info: &ImageInfo) -> u32 {
    if info.num_samples > 1 {
        return 1;
    }
    host_mip_level_count(
        info.size.width,
        info.size.height,
        info.size.depth,
        info.resources.levels as u32,
    )
}

#[must_use]
fn host_image_copies(dst: &Image, src: &Image, copies: &[ImageCopy]) -> Vec<ImageCopy> {
    if src.host_mip_levels() >= src.info.resources.levels as u32
        && dst.host_mip_levels() >= dst.info.resources.levels as u32
    {
        return copies.to_vec();
    }
    let mut filtered = Vec::new();
    let src_skip = if (src.flags & ImageFlagBits::CompactLayers).any() {
        src.host_level_offset as i32
    } else {
        0
    };
    let dst_skip = if (dst.flags & ImageFlagBits::CompactLayers).any() {
        dst.host_level_offset as i32
    } else {
        0
    };
    for copy in copies {
        let src_level = copy.src_subresource.base_level - src_skip;
        let dst_level = copy.dst_subresource.base_level - dst_skip;
        if is_host_mip_level(src_level, src.host_mip_levels())
            && is_host_mip_level(dst_level, dst.host_mip_levels())
        {
            let mut adjusted = *copy;
            adjusted.src_subresource.base_level = src_level;
            adjusted.dst_subresource.base_level = dst_level;
            filtered.push(adjusted);
        }
    }
    filtered
}

const ENABLE_MSAA_TILER_RESOLVE: bool = true;
const ENABLE_MSAA_RESOLVE_CONSUME: bool = true;
const ENABLE_MSAA_COLOR_DISCARD: bool = true;
const ENABLE_MSAA_DEPTH_STENCIL_DISCARD: bool = true;

#[must_use]
fn needs_explicit_border_color_format(format: vk::Format) -> bool {
    matches!(
        format,
        vk::Format::B4G4R4A4_UNORM_PACK16
            | vk::Format::B5G6R5_UNORM_PACK16
            | vk::Format::B5G5R5A1_UNORM_PACK16
    )
}

fn convert_border_color(color: &[f32; 4]) -> vk::BorderColor {
    if *color == [0.0, 0.0, 0.0, 0.0] {
        return vk::BorderColor::FLOAT_TRANSPARENT_BLACK;
    } else if *color == [0.0, 0.0, 0.0, 1.0] {
        return vk::BorderColor::FLOAT_OPAQUE_BLACK;
    } else if *color == [1.0, 1.0, 1.0, 1.0] {
        return vk::BorderColor::FLOAT_OPAQUE_WHITE;
    }
    if color[0] + color[1] + color[2] > 1.35 {
        // If color elements are brighter than roughly 0.5 average, use white border
        vk::BorderColor::FLOAT_OPAQUE_WHITE
    } else if color[3] > 0.5 {
        vk::BorderColor::FLOAT_OPAQUE_BLACK
    } else {
        vk::BorderColor::FLOAT_TRANSPARENT_BLACK
    }
}

#[must_use]
fn convert_image_type(r#type: ImageType) -> vk::ImageType {
    match r#type {
        ImageType::E1D => vk::ImageType::TYPE_1D,
        ImageType::E2D | ImageType::Linear => vk::ImageType::TYPE_2D,
        ImageType::E3D => vk::ImageType::TYPE_3D,
        ImageType::Buffer => {
            debug_assert!(false, "Invalid image type={type:?}");
            vk::ImageType::default()
        }
    }
}

#[must_use]
fn convert_sample_count(num_samples: u32) -> vk::SampleCountFlags {
    match num_samples {
        1 => vk::SampleCountFlags::TYPE_1,
        2 => vk::SampleCountFlags::TYPE_2,
        4 => vk::SampleCountFlags::TYPE_4,
        8 => vk::SampleCountFlags::TYPE_8,
        16 => vk::SampleCountFlags::TYPE_16,
        _ => {
            debug_assert!(false, "Invalid number of samples={num_samples}");
            vk::SampleCountFlags::TYPE_1
        }
    }
}

#[must_use]
fn image_usage_flags(
    info: &FormatInfo,
    format: PixelFormat,
    allow_storage: bool,
) -> vk::ImageUsageFlags {
    let mut usage = vk::ImageUsageFlags::TRANSFER_SRC
        | vk::ImageUsageFlags::TRANSFER_DST
        | vk::ImageUsageFlags::SAMPLED;
    if info.attachable {
        match get_format_type(format) {
            SurfaceType::ColorTexture => usage |= vk::ImageUsageFlags::COLOR_ATTACHMENT,
            SurfaceType::Depth | SurfaceType::Stencil | SurfaceType::DepthStencil => {
                usage |= vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT;
            }
            SurfaceType::Invalid => debug_assert!(false, "Invalid surface type"),
        }
    }
    if info.storage && allow_storage {
        usage |= vk::ImageUsageFlags::STORAGE;
    }
    usage
}

/// The bytes of `info`'s host levels from `skip` on as RGBA8, of one layer.
fn decoded_layer_bytes(info: &ImageInfo, skip: u32) -> u64 {
    let mut bytes = 0;
    for level in skip..host_mip_count(info) {
        bytes += u64::from((info.size.width >> level).max(1))
            * u64::from((info.size.height >> level).max(1))
            * 4;
    }
    bytes
}

/// An ASTC 2D array whose RGBA8 decode exceeds 1 GiB. These stay on the GPU decoder as RGBA8 with trimmed levels
/// (`trimmed_host_info`) even when other ASTC images are re-compressed to BC1/BC3: re-compressing them would not fit
/// either.
#[must_use]
fn is_huge_astc_array(device: &Device, info: &ImageInfo) -> bool {
    if !is_pixel_format_astc(info.format)
        || device.is_optimal_astc_supported()
        || info.r#type != ImageType::E2D
        || info.size.depth != 1
    {
        return false;
    }
    decoded_layer_bytes(info, 0) * info.resources.layers as u64 > (1 << 30)
}

/// Whether a block-compressed copy of `info` has a mip level whose size in 4x4 blocks is not its level 0 block count
/// shifted down (341 texels: 86 blocks at level 0, 85 texels = 22 blocks at level 2, not 86 >> 2 = 21). On AMD the
/// BC1/BC3 copies of such images show dark lines along seams; RGBA8 copies don't.
#[must_use]
fn has_uneven_block_mips(info: &ImageInfo) -> bool {
    let blocks_x = info.size.width.div_ceil(4);
    let blocks_y = info.size.height.div_ceil(4);
    for level in 1..info.resources.levels {
        let level_x = (info.size.width >> level).max(1).div_ceil(4);
        let level_y = (info.size.height >> level).max(1).div_ceil(4);
        if level_x != (blocks_x >> level).max(1) || level_y != (blocks_y >> level).max(1) {
            return true;
        }
    }
    false
}

/// ASTC that would be re-compressed to BC1/BC3 but has uneven block mips on an AMD driver, which samples those wrong:
/// kept as the GPU decoder's RGBA8 instead, like huge arrays.
#[must_use]
fn is_uneven_mip_rgba8_astc(device: &Device, info: &ImageInfo) -> bool {
    if !is_pixel_format_astc(info.format)
        || device.is_optimal_astc_supported()
        || info.r#type != ImageType::E2D
        || info.size.depth != 1
        || info.resources.levels <= 1
        || settings::values.accelerate_astc != AstcDecodeMode::Gpu
        || settings::get_astc_recompression() == AstcRecompression::Uncompressed
    {
        return false;
    }
    let id = device.get_driver_id();
    if id != vk::DriverId::AMD_PROPRIETARY
        && id != vk::DriverId::AMD_OPEN_SOURCE
        && id != vk::DriverId::MESA_RADV
    {
        return false;
    }
    // RGBA8 is 4-16x the BC size. Integrated GPUs and cards under 6 GiB keep BC.
    if device.is_integrated() || device.get_device_local_heap_size() < (6 << 30) {
        return false;
    }
    has_uneven_block_mips(info) && !is_huge_astc_array(device, info)
}

/// A large image over Switch 2 sparse blocks nobody has written is all zeros: it gets no device memory until a write
/// makes the texture cache replace it.
#[must_use]
fn is_unwritten_sparse(
    device: &Device,
    regions: &SparseRegions,
    info: &ImageInfo,
    gpu_addr: GPUVAddr,
) -> bool {
    if !device.can_use_unbacked_sparse_images() {
        return false;
    }
    const MIN_SIZE: u64 = 32 << 20;
    let size = u64::from(util::calculate_guest_size_in_bytes(info));
    size >= MIN_SIZE
        && info.r#type != ImageType::E1D
        && info.r#type != ImageType::Buffer
        && info.r#type != ImageType::Linear
        && nx2::nx2_sparse_unwritten(regions, gpu_addr, size)
}

/// A large color array in a Switch 2 sparse region gets memory by layer, as its layers are written: unbacked at first,
/// then `Image::bind_layers`. Only formats uploaded layer by layer: huge ASTC arrays (GPU decode) and formats the host
/// samples as they are.
#[must_use]
fn uses_sparse_layers(
    device: &Device,
    regions: &SparseRegions,
    info: &ImageInfo,
    gpu_addr: GPUVAddr,
) -> bool {
    if !device.can_use_unbacked_sparse_images()
        || !device.is_sparse_residency_image_2d_supported()
        || info.r#type != ImageType::E2D
        || info.resources.layers <= 1
        || info.num_samples != 1
        || get_format_type(info.format) != SurfaceType::ColorTexture
    {
        return false;
    }
    let layer_uploads = is_huge_astc_array(device, info)
        || (!is_pixel_format_astc(info.format)
            && (!is_pixel_format_bcn(info.format) || device.is_optimal_bcn_supported()));
    let size = u64::from(util::calculate_guest_size_in_bytes(info));
    layer_uploads && size >= (32 << 20) && nx2::nx2_in_sparse_region(regions, gpu_addr, size)
}

#[must_use]
fn can_compact_layers(
    device: &Device,
    regions: &SparseRegions,
    info: &ImageInfo,
    gpu_addr: GPUVAddr,
) -> bool {
    let bytes = u64::from(util::calculate_guest_size_in_bytes(info));
    let compactable =
        if info.format == PixelFormat::BC6H_UFLOAT || info.format == PixelFormat::BC6H_SFLOAT {
            device.is_optimal_bcn_supported()
        } else {
            is_pixel_format_astc(info.format) && device.is_optimal_astc_supported()
        };
    info.r#type == ImageType::E2D
        && info.size.depth == 1
        && info.num_samples == 1
        && info.resources.layers > 1
        && host_mip_count(info) > 1
        && compactable
        && bytes > unbacked_fallback::MAX_BACKED_IMAGE_BYTES
        && nx2::nx2_in_sparse_region(regions, gpu_addr, bytes)
}

/// How SparseTiles images leave the blocks without data: unbound (reads give zero), or all bound to one zeroed block
/// where the driver can't sample unbound memory (AMD) but lets blocks share memory. NX2EMU_SPARSE_ALIASED=1 takes the
/// shared block wherever it is supported, =0 never.
#[derive(Clone, Copy, PartialEq, Eq)]
enum SparseTilesMode {
    None,
    Unbound,
    Aliased,
}

#[must_use]
fn sparse_tiles_mode_of(device: &Device) -> SparseTilesMode {
    static FORCE_ALIASED: OnceLock<u8> = OnceLock::new();
    let force_aliased = *FORCE_ALIASED.get_or_init(|| {
        getenv("NX2EMU_SPARSE_ALIASED").and_then(|value| value.bytes().next()).unwrap_or(0)
    });
    if !device.is_sparse_residency_image_2d_supported() {
        return SparseTilesMode::None;
    }
    let aliased = device.is_sparse_residency_aliased_supported() && force_aliased != b'0';
    if aliased && force_aliased == b'1' {
        return SparseTilesMode::Aliased;
    }
    if device.can_use_unbacked_sparse_images() {
        return SparseTilesMode::Unbound;
    }
    if aliased { SparseTilesMode::Aliased } else { SparseTilesMode::None }
}

/// A large single 2D image in a Switch 2 sparse region gets memory by sparse block where the guest memory under it can
/// hold data: unbacked at first, then `Image::bind_tiles`. Formats of one texel per block that the host samples as they
/// are.
#[must_use]
fn uses_sparse_tiles(
    device: &Device,
    regions: &SparseRegions,
    info: &ImageInfo,
    gpu_addr: GPUVAddr,
) -> bool {
    if sparse_tiles_mode_of(device) == SparseTilesMode::None
        || info.r#type != ImageType::E2D
        || info.resources.layers != 1
        || info.num_samples != 1
        || info.size.depth != 1
        || info.block.width != 0
        || default_block_width(info.format) != 1
        || default_block_height(info.format) != 1
        || get_format_type(info.format) != SurfaceType::ColorTexture
    {
        return false;
    }
    let size = u64::from(util::calculate_guest_size_in_bytes(info));
    size >= (32 << 20) && nx2::nx2_in_sparse_region(regions, gpu_addr, size)
}

/// Vulkan's standard sparse block shape for single-sampled 2D images (64 KiB blocks), in texel blocks, for a texel
/// block of `block_bytes`. Only valid when the device reports residencyStandard2DBlockShape.
#[must_use]
fn standard_sparse_block_shape(device: &Device, block_bytes: u64) -> Option<vk::Extent3D> {
    if device.get_physical().get_properties().sparse_properties.residency_standard2_d_block_shape
        == vk::FALSE
    {
        return None;
    }
    match block_bytes {
        1 => Some(extent_3d(256, 256, 1)),
        2 => Some(extent_3d(256, 128, 1)),
        4 => Some(extent_3d(128, 128, 1)),
        8 => Some(extent_3d(128, 64, 1)),
        16 => Some(extent_3d(64, 64, 1)),
        _ => None,
    }
}

/// The most device memory one SparseLayers image binds: 768 MiB, 384 MiB on GPUs with less than 7 GiB.
#[must_use]
fn sparse_layers_cap(device: &Device) -> vk::DeviceSize {
    if device.get_device_local_memory() < (7 << 30) { 384 << 20 } else { 768 << 20 }
}

/// The host format of a huge ASTC array or of ASTC with uneven block mips: the GPU decoder's RGBA8 (sRGB kept for
/// sampling).
#[must_use]
fn huge_astc_host_format(device: &Device, info: &ImageInfo) -> Option<vk::Format> {
    if !is_huge_astc_array(device, info) && !is_uneven_mip_rgba8_astc(device, info) {
        return None;
    }
    Some(if is_pixel_format_srgb(info.format) {
        vk::Format::A8B8G8R8_SRGB_PACK32
    } else {
        vk::Format::A8B8G8R8_UNORM_PACK32
    })
}

const HUGE_ASTC_VIEW_FORMATS: [vk::Format; 2] =
    [vk::Format::A8B8G8R8_UNORM_PACK32, vk::Format::A8B8G8R8_SRGB_PACK32];

/// Opaque ASTC (`ImageInfo::astc_opaque`) re-compressed to BC1 instead of BC3.
#[must_use]
fn is_opaque_bc1_astc(device: &Device, info: &ImageInfo) -> bool {
    info.astc_opaque
        && is_pixel_format_astc(info.format)
        && !is_huge_astc_array(device, info)
        && !is_uneven_mip_rgba8_astc(device, info)
}

const OPAQUE_ASTC_VIEW_FORMATS: [vk::Format; 2] =
    [vk::Format::BC1_RGBA_UNORM_BLOCK, vk::Format::BC1_RGBA_SRGB_BLOCK];

#[must_use]
fn astc_host_format(device: &Device, info: &ImageInfo) -> Option<vk::Format> {
    if is_opaque_bc1_astc(device, info) {
        return Some(if is_pixel_format_srgb(info.format) {
            vk::Format::BC1_RGBA_SRGB_BLOCK
        } else {
            vk::Format::BC1_RGBA_UNORM_BLOCK
        });
    }
    huge_astc_host_format(device, info)
}

/// Finished fallback decode images wait for the next texture of their shape, up to this much memory.
const MAX_FREE_TRANSCODE_BYTES: u64 = 64 << 20;

/// ASTC that the GPU decodes and re-compresses to BC1/BC3 itself (`transcode_astc_to_bcn`): no CPU decode, so streamed
/// textures are ready the frame they are first used instead of seconds later.
#[must_use]
fn will_use_gpu_bcn_transcode(device: &Device, info: &ImageInfo) -> bool {
    if !is_pixel_format_astc(info.format)
        || device.is_optimal_astc_supported()
        || is_huge_astc_array(device, info)
        || is_uneven_mip_rgba8_astc(device, info)
        || info.r#type != ImageType::E2D
        || info.size.depth != 1
    {
        return false;
    }
    settings::values.accelerate_astc == AstcDecodeMode::Gpu
        && settings::get_astc_recompression() != AstcRecompression::Uncompressed
}

#[must_use]
fn will_use_accelerated_astc_decode(device: &Device, info: &ImageInfo) -> bool {
    if !is_pixel_format_astc(info.format) || device.is_optimal_astc_supported() {
        return false;
    }
    if is_huge_astc_array(device, info) || is_uneven_mip_rgba8_astc(device, info) {
        return true;
    }
    if settings::values.accelerate_astc != AstcDecodeMode::Gpu {
        return false;
    }
    settings::get_astc_recompression() == AstcRecompression::Uncompressed && info.size.depth == 1
}

/// The most a trimmed ASTC array keeps on the host: 512 MiB, 256 MiB on GPUs with less than 7 GiB.
/// NX2EMU_ASTC_ARRAY_MIB=<MiB> sets it.
#[must_use]
fn trimmed_astc_array_limit(device: &Device) -> u64 {
    static FORCED: OnceLock<u64> = OnceLock::new();
    let forced = *FORCED
        .get_or_init(|| getenv("NX2EMU_ASTC_ARRAY_MIB").map_or(0, |value| strtoull(&value) << 20));
    if forced != 0 {
        return forced;
    }
    if device.get_device_local_memory() < (7 << 30) { 256 << 20 } else { 512 << 20 }
}

/// The host shape of an image whose decoded copy would not fit in VRAM: a GPU-decoded ASTC array over 1 GiB as RGBA8
/// keeps only its mip levels from `level_offset` on, so host mip 0 is guest mip `level_offset`. Normalized coordinates
/// and derivative LOD still address it correctly; explicit LODs sample one level lower.
#[must_use]
fn trimmed_host_info(device: &Device, info: &ImageInfo, level_offset: &mut u32) -> ImageInfo {
    *level_offset = 0;
    if !will_use_accelerated_astc_decode(device, info) || info.r#type != ImageType::E2D {
        return info.clone();
    }
    let decoded_bytes = |skip: u32| decoded_layer_bytes(info, skip) * info.resources.layers as u64;
    if decoded_bytes(0) <= (1 << 30) {
        return info.clone();
    }
    let limit = trimmed_astc_array_limit(device);
    while *level_offset + 1 < host_mip_count(info) && decoded_bytes(*level_offset) > limit {
        *level_offset += 1;
    }
    let mut host = info.clone();
    host.size.width = (info.size.width >> *level_offset).max(1);
    host.size.height = (info.size.height >> *level_offset).max(1);
    host.resources.levels -= *level_offset as i32;
    log_info!(
        "{}x{}x{} ASTC image would be {} MiB decoded; keeping mip levels {}+ ({}x{})",
        info.size.width,
        info.size.height,
        info.resources.layers,
        decoded_bytes(0) >> 20,
        level_offset,
        host.size.width,
        host.size.height
    );
    host
}

#[must_use]
fn is_cube_compatible(device: &Device, info: &ImageInfo) -> bool {
    info.r#type == ImageType::E2D
        && info.resources.layers >= 6
        && info.size.width == info.size.height
        && !device.has_broken_cube_image_compatibility()
}

#[must_use]
fn depth_image_key(info: &ImageInfo) -> Option<DepthImageReuseKey> {
    if !info.native_tiling
        || info.is_sparse
        || info.r#type != ImageType::E2D
        || info.format != PixelFormat::D32_FLOAT
        || info.num_samples != 1
        || info.resources.levels != 1
        || info.resources.layers < 2
        || info.resources.layers > 4
        || info.size.width == 0
        || info.size.height == 0
        || info.size.depth != 1
    {
        return None;
    }
    Some(DepthImageReuseKey {
        width: info.size.width,
        height: info.size.height,
        layers: info.resources.layers as u32,
    })
}

#[must_use]
fn make_image_create_info(
    device: &Device,
    info: &ImageInfo,
    format_override: Option<vk::Format>,
) -> vk::ImageCreateInfo<'static> {
    let mut format_info =
        maxwell_to_vk::surface_format(device, FormatType::Optimal, false, info.format);
    if let Some(format_override) = format_override {
        format_info.format = format_override;
        format_info.attachable = false;
        format_info.storage = true;
    }
    let mut flags = vk::ImageCreateFlags::empty();
    if is_cube_compatible(device, info) {
        flags |= vk::ImageCreateFlags::CUBE_COMPATIBLE;
    }
    if info.r#type == ImageType::E3D {
        flags |= vk::ImageCreateFlags::TYPE_2D_ARRAY_COMPATIBLE;
    }
    let (samples_x, samples_y) = samples_log2(info.num_samples as i32);
    let allow_storage = info.num_samples == 1 || device.is_storage_image_multisample_supported();
    if host_mip_count(info) < info.resources.levels as u32 {
        static REPORTED: AtomicU32 = AtomicU32::new(0);
        if REPORTED.fetch_add(1, Ordering::Relaxed) < 8 {
            log_info!(
                "Host mip limit: {}x{}x{} requested={} host={}; guest layout retained",
                info.size.width,
                info.size.height,
                info.size.depth,
                info.resources.levels,
                host_mip_count(info)
            );
        }
    }
    vk::ImageCreateInfo {
        flags,
        image_type: convert_image_type(info.r#type),
        format: format_info.format,
        extent: extent_3d(
            info.size.width >> samples_x,
            info.size.height >> samples_y,
            info.size.depth,
        ),
        mip_levels: host_mip_count(info),
        array_layers: info.resources.layers as u32,
        samples: convert_sample_count(info.num_samples),
        tiling: vk::ImageTiling::OPTIMAL,
        usage: image_usage_flags(&format_info, info.format, allow_storage),
        sharing_mode: vk::SharingMode::EXCLUSIVE,
        initial_layout: vk::ImageLayout::UNDEFINED,
        ..Default::default()
    }
}

#[must_use]
fn make_msaa_scratch_image_create_info(
    device: &Device,
    info: &ImageInfo,
    usage: vk::ImageUsageFlags,
) -> vk::ImageCreateInfo<'static> {
    let mut temp_info = info.clone();
    temp_info.num_samples = 1;
    let mut image_ci = make_image_create_info(device, &temp_info, None);
    image_ci.format =
        maxwell_to_vk::surface_format(device, FormatType::Optimal, true, info.format).format;
    image_ci.usage = usage;
    image_ci
}

#[must_use]
fn make_transient_image_reuse_key(
    device: &Device,
    info: &ImageInfo,
    view_formats: &[vk::Format],
) -> TransientImageReuseKey {
    if info.is_sparse
        || info.r#type != ImageType::E2D
        || info.size.width == 0
        || info.size.height == 0
        || info.size.depth != 1
    {
        return TransientImageReuseKey::default();
    }
    if device.disables_color_compression()
        && get_format_type(info.format) == SurfaceType::ColorTexture
    {
        return TransientImageReuseKey::default();
    }
    let mut image_ci = make_image_create_info(device, info, None);
    let mut view_formats_hash = 0u64;
    if view_formats.len() > 1 {
        image_ci.flags |=
            vk::ImageCreateFlags::MUTABLE_FORMAT | vk::ImageCreateFlags::EXTENDED_USAGE;
        let has_storage_compatible_view = view_formats.iter().any(|&view_format| {
            device.is_format_supported(
                view_format,
                vk::FormatFeatureFlags::STORAGE_IMAGE,
                FormatType::Optimal,
            )
        });
        if has_storage_compatible_view {
            image_ci.usage |= vk::ImageUsageFlags::STORAGE;
        }
        view_formats_hash = 14695981039346656037 ^ view_formats.len() as u64;
        for vf in view_formats {
            view_formats_hash ^= vf.as_raw() as u64;
            view_formats_hash = view_formats_hash.wrapping_mul(1099511628211);
        }
    }
    TransientImageReuseKey {
        format: image_ci.format.as_raw() as u32,
        width: image_ci.extent.width,
        height: image_ci.extent.height,
        layers: image_ci.array_layers,
        levels: image_ci.mip_levels,
        samples: image_ci.samples.as_raw(),
        flags: image_ci.flags.as_raw(),
        usage: image_ci.usage.as_raw(),
        view_formats_hash,
    }
}

/// NX2EMU_IMAGE_POOL=1: the host images of destroyed cache images (the texture cache sentenced them until the host
/// GPU was done) are kept for a few seconds, and a new image with the same create info takes one instead of a new
/// VkImage and allocation. A taken image starts with an undefined layout and its previous user's contents; where its
/// first use defines none of it, the texture cache gives it zeros (`define_recycled_contents`).
/// NX2EMU_IMAGE_POOL_MIB caps retained allocation bytes including deferred frees (initially 256 MiB, maximum 1024 MiB).
#[must_use]
fn image_pool_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| getenv("NX2EMU_IMAGE_POOL").is_some_and(|v| v.starts_with('1')))
}

type ImagePool = ImagePoolBase<vkw::Image, ImagePoolKey>;

/// The pool, made on first use (only with NX2EMU_IMAGE_POOL: every caller checks `image_pool_enabled` first) and kept
/// for the process. C++ goes on without it when there is no memory to make it; Rust has no such failure to catch.
#[must_use]
fn get_image_pool() -> &'static ImagePool {
    static STORAGE: OnceLock<ImagePool> = OnceLock::new();
    STORAGE.get_or_init(|| {
        let mib = getenv("NX2EMU_IMAGE_POOL_MIB").map_or(0, |value| strtoull(&value));
        ImagePool::new(mib.min(ImagePool::MAX_POOL_BYTES >> 20) << 20)
    })
}

/// The optional arguments of `make_image`, with the values that C++ gives them.
struct MakeImageOptions<'a> {
    format_override: Option<vk::Format>,
    unbacked: bool,
    aliased: bool,
    may_fail: bool,
    pool_key: Option<&'a mut ImagePoolKey>,
    taken: Option<&'a mut bool>,
    may_take: bool,
}

impl Default for MakeImageOptions<'_> {
    fn default() -> Self {
        Self {
            format_override: None,
            unbacked: false,
            aliased: false,
            may_fail: false,
            pool_key: None,
            taken: None,
            may_take: true,
        }
    }
}

#[must_use]
fn make_image(
    device: &Device,
    allocator: &MemoryAllocator,
    info: &ImageInfo,
    view_formats: &[vk::Format],
    options: MakeImageOptions<'_>,
) -> vkw::Image {
    let MakeImageOptions {
        format_override,
        unbacked,
        aliased,
        may_fail,
        mut pool_key,
        mut taken,
        may_take,
    } = options;
    if let Some(taken) = taken.as_deref_mut() {
        // Each make says whether its own image came from the pool.
        *taken = false;
    }
    if let Some(pool_key) = pool_key.as_deref_mut() {
        // The caller may make several images in turn: a key left from an earlier one must not describe this one.
        *pool_key = ImagePoolKey::default();
    }
    if info.r#type == ImageType::Buffer {
        return vkw::Image::default();
    }
    let mut image_ci = make_image_create_info(device, info, format_override);
    let mut image_format_list = vk::ImageFormatListCreateInfo::default().view_formats(view_formats);
    if view_formats.len() > 1 {
        image_ci.flags |=
            vk::ImageCreateFlags::MUTABLE_FORMAT | vk::ImageCreateFlags::EXTENDED_USAGE;

        let has_storage_compatible_view = view_formats.iter().any(|&view_format| {
            device.is_format_supported(
                view_format,
                vk::FormatFeatureFlags::STORAGE_IMAGE,
                FormatType::Optimal,
            )
        });
        if has_storage_compatible_view {
            image_ci.usage |= vk::ImageUsageFlags::STORAGE;
        }

        if device.is_khr_image_format_list_supported() {
            image_ci = image_ci.push_next(&mut image_format_list);
        }
    }
    let mut compression_control =
        vk::ImageCompressionControlEXT::default().flags(vk::ImageCompressionFlagsEXT::DISABLED);
    // Depth keeps its compression: disabling it would also drop HTILE (HiZ).
    let compression_disabled = device.disables_color_compression()
        && get_format_type(info.format) == SurfaceType::ColorTexture;
    if compression_disabled {
        image_ci = image_ci.push_next(&mut compression_control);
    }
    if unbacked {
        let image = allocator.create_unbacked_image(&image_ci, aliased);
        if image.is_some() {
            return image;
        }
    }
    let poolable = pool_key.is_some()
        && image_pool_enabled()
        && format_override.is_none()
        && info.format != PixelFormat::Invalid
        && (info.format != PixelFormat::S8_UINT || image_ci.format == vk::Format::S8_UINT)
        && default_block_width(info.format) == 1
        && default_block_height(info.format) == 1;
    let pool = poolable.then(get_image_pool);
    if let (Some(pool), Some(pool_key)) = (pool, pool_key) {
        let mut formats = view_formats.len() as u64;
        for format in view_formats {
            formats = formats.wrapping_mul(1000003) ^ format.as_raw() as u64;
        }
        *pool_key = ImagePoolKey {
            valid: true,
            compression_disabled,
            flags: image_ci.flags,
            r#type: image_ci.image_type,
            format: image_ci.format,
            width: image_ci.extent.width,
            height: image_ci.extent.height,
            depth: image_ci.extent.depth,
            levels: image_ci.mip_levels,
            layers: image_ci.array_layers,
            samples: image_ci.samples,
            tiling: image_ci.tiling,
            usage: image_ci.usage,
            view_formats: formats,
        };
        let image = if may_take { pool.take(pool_key) } else { None }.unwrap_or_default();
        if image.is_some() {
            if let Some(taken) = taken {
                *taken = true;
            }
            return image;
        }
    }
    if may_fail {
        allocator.try_create_image(&image_ci, false).expect("vmaCreateImage")
    } else {
        allocator.create_image(&image_ci, false).expect("CreateImage")
    }
}

#[must_use]
fn make_storage_view(
    device: &vkw::Device,
    level: u32,
    image: vk::Image,
    format: vk::Format,
    base_layer: u32,
    layer_count: u32,
    usage: vk::ImageUsageFlags,
) -> vkw::ImageView {
    let mut storage_image_view_usage_create_info =
        vk::ImageViewUsageCreateInfo::default().usage(usage);
    device
        .create_image_view(
            &vk::ImageViewCreateInfo {
                image,
                view_type: vk::ImageViewType::TYPE_2D_ARRAY,
                format,
                components: vk::ComponentMapping::default(), // identity
                subresource_range: subresource_range(
                    vk::ImageAspectFlags::COLOR,
                    level,
                    1,
                    base_layer,
                    layer_count,
                ),
                ..Default::default()
            }
            .push_next(&mut storage_image_view_usage_create_info),
        )
        .expect("vkCreateImageView")
}

#[must_use]
fn image_aspect_mask(format: PixelFormat) -> vk::ImageAspectFlags {
    match get_format_type(format) {
        SurfaceType::ColorTexture => vk::ImageAspectFlags::COLOR,
        SurfaceType::Depth => vk::ImageAspectFlags::DEPTH,
        SurfaceType::Stencil => vk::ImageAspectFlags::STENCIL,
        SurfaceType::DepthStencil => depth_stencil_aspect(),
        SurfaceType::Invalid => {
            debug_assert!(false, "Invalid surface type");
            vk::ImageAspectFlags::empty()
        }
    }
}

#[must_use]
fn is_ldr_astc_format(format: vk::Format) -> bool {
    format.as_raw() >= vk::Format::ASTC_4X4_UNORM_BLOCK.as_raw()
        && format.as_raw() <= vk::Format::ASTC_12X12_SRGB_BLOCK.as_raw()
}

#[must_use]
fn image_view_aspect_mask(info: &ImageViewInfo) -> vk::ImageAspectFlags {
    if info.is_render_target() {
        return image_aspect_mask(info.format);
    }
    let any_r = info.swizzle().contains(&SwizzleSource::R);
    match info.format {
        // R = depth, G = stencil
        PixelFormat::D24_UNORM_S8_UINT | PixelFormat::D32_FLOAT_S8_UINT => {
            if any_r {
                vk::ImageAspectFlags::DEPTH
            } else {
                vk::ImageAspectFlags::STENCIL
            }
        }
        // R = stencil, G = depth
        PixelFormat::S8_UINT_D24_UNORM => {
            if any_r {
                vk::ImageAspectFlags::STENCIL
            } else {
                vk::ImageAspectFlags::DEPTH
            }
        }
        PixelFormat::D16_UNORM | PixelFormat::D32_FLOAT | PixelFormat::X8_D24_UNORM => {
            vk::ImageAspectFlags::DEPTH
        }
        PixelFormat::S8_UINT => vk::ImageAspectFlags::STENCIL,
        _ => vk::ImageAspectFlags::COLOR,
    }
}

#[must_use]
#[allow(unreachable_patterns)]
fn component_swizzle(swizzle: SwizzleSource) -> vk::ComponentSwizzle {
    match swizzle {
        SwizzleSource::Zero => vk::ComponentSwizzle::ZERO,
        SwizzleSource::R => vk::ComponentSwizzle::R,
        SwizzleSource::G => vk::ComponentSwizzle::G,
        SwizzleSource::B => vk::ComponentSwizzle::B,
        SwizzleSource::A => vk::ComponentSwizzle::A,
        SwizzleSource::OneFloat | SwizzleSource::OneInt => vk::ComponentSwizzle::ONE,
        _ => {
            debug_assert!(false, "Invalid swizzle={swizzle:?}");
            vk::ComponentSwizzle::ZERO
        }
    }
}

fn sanitize_depth_stencil_swizzle(
    swizzle: &mut [SwizzleSource; 4],
    supports_depth_stencil_swizzle_one: bool,
) {
    if supports_depth_stencil_swizzle_one {
        return;
    }
    for value in swizzle {
        if *value == SwizzleSource::OneFloat || *value == SwizzleSource::OneInt {
            *value = SwizzleSource::Zero;
        }
    }
}

/// `ImageViewType(Shader::TextureType)`.
#[must_use]
fn image_view_type_shader(r#type: TextureType) -> vk::ImageViewType {
    match r#type {
        TextureType::Color1D => vk::ImageViewType::TYPE_1D,
        TextureType::Color2D | TextureType::Color2DRect => vk::ImageViewType::TYPE_2D,
        TextureType::ColorCube => vk::ImageViewType::CUBE,
        TextureType::Color3D => vk::ImageViewType::TYPE_3D,
        TextureType::ColorArray1D => vk::ImageViewType::TYPE_1D_ARRAY,
        TextureType::ColorArray2D => vk::ImageViewType::TYPE_2D_ARRAY,
        TextureType::ColorArrayCube => vk::ImageViewType::CUBE_ARRAY,
        TextureType::Buffer => {
            debug_assert!(false, "Texture buffers can't be image views");
            vk::ImageViewType::TYPE_1D
        }
    }
}

/// `ImageViewType(VideoCommon::ImageViewType)`.
#[must_use]
fn image_view_type(r#type: ImageViewType) -> vk::ImageViewType {
    match r#type {
        ImageViewType::E1D => vk::ImageViewType::TYPE_1D,
        ImageViewType::E2D | ImageViewType::Rect => vk::ImageViewType::TYPE_2D,
        ImageViewType::Cube => vk::ImageViewType::CUBE,
        ImageViewType::E3D => vk::ImageViewType::TYPE_3D,
        ImageViewType::E1DArray => vk::ImageViewType::TYPE_1D_ARRAY,
        ImageViewType::E2DArray => vk::ImageViewType::TYPE_2D_ARRAY,
        ImageViewType::CubeArray => vk::ImageViewType::CUBE_ARRAY,
        ImageViewType::Buffer => {
            debug_assert!(false, "Texture buffers can't be image views");
            vk::ImageViewType::TYPE_1D
        }
    }
}

#[must_use]
fn make_image_subresource_layers(
    subresource: SubresourceLayers,
    aspect_mask: vk::ImageAspectFlags,
) -> vk::ImageSubresourceLayers {
    vk::ImageSubresourceLayers {
        aspect_mask,
        mip_level: subresource.base_level as u32,
        base_array_layer: subresource.base_layer as u32,
        layer_count: subresource.num_layers as u32,
    }
}

#[must_use]
fn make_offset_3d(offset3d: Offset3D) -> vk::Offset3D {
    vk::Offset3D { x: offset3d.x, y: offset3d.y, z: offset3d.z }
}

#[must_use]
fn make_extent_3d(extent3d: Extent3D) -> vk::Extent3D {
    extent_3d(extent3d.width, extent3d.height, extent3d.depth)
}

#[must_use]
fn make_image_copy(copy: &ImageCopy, aspect_mask: vk::ImageAspectFlags) -> vk::ImageCopy {
    vk::ImageCopy {
        src_subresource: make_image_subresource_layers(copy.src_subresource, aspect_mask),
        src_offset: make_offset_3d(copy.src_offset),
        dst_subresource: make_image_subresource_layers(copy.dst_subresource, aspect_mask),
        dst_offset: make_offset_3d(copy.dst_offset),
        extent: make_extent_3d(copy.extent),
    }
}

#[must_use]
fn make_buffer_image_copy(
    copy: &ImageCopy,
    is_src: bool,
    aspect_mask: vk::ImageAspectFlags,
) -> vk::BufferImageCopy {
    vk::BufferImageCopy {
        buffer_offset: 0,
        buffer_row_length: 0,
        buffer_image_height: 0,
        image_subresource: make_image_subresource_layers(
            if is_src { copy.src_subresource } else { copy.dst_subresource },
            aspect_mask,
        ),
        image_offset: make_offset_3d(if is_src { copy.src_offset } else { copy.dst_offset }),
        image_extent: make_extent_3d(copy.extent),
    }
}

#[must_use]
fn transform_buffer_copies(copies: &[BufferCopy], buffer_offset: usize) -> Vec<vk::BufferCopy> {
    copies
        .iter()
        .map(|copy| vk::BufferCopy {
            src_offset: copy.src_offset + buffer_offset as u64,
            dst_offset: copy.dst_offset,
            size: copy.size as u64,
        })
        .collect()
}

#[must_use]
fn transform_buffer_image_copies(
    copies: &[BufferImageCopy],
    buffer_offset: usize,
    aspect_mask: vk::ImageAspectFlags,
) -> Vec<vk::BufferImageCopy> {
    let maker = |copy: &BufferImageCopy, aspect_mask: vk::ImageAspectFlags| vk::BufferImageCopy {
        buffer_offset: (copy.buffer_offset + buffer_offset) as u64,
        buffer_row_length: copy.buffer_row_length,
        buffer_image_height: copy.buffer_image_height,
        image_subresource: make_image_subresource_layers(copy.image_subresource, aspect_mask),
        image_offset: make_offset_3d(copy.image_offset),
        image_extent: make_extent_3d(copy.image_extent),
    };
    if aspect_mask == depth_stencil_aspect() {
        let depth = copies.iter().map(|copy| maker(copy, vk::ImageAspectFlags::DEPTH));
        let stencil = copies.iter().map(|copy| maker(copy, vk::ImageAspectFlags::STENCIL));
        depth.chain(stencil).collect()
    } else {
        copies.iter().map(|copy| maker(copy, aspect_mask)).collect()
    }
}

#[must_use]
fn make_subresource_range(
    aspect_mask: vk::ImageAspectFlags,
    range: &SubresourceRange,
) -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange {
        aspect_mask,
        base_mip_level: range.base.level as u32,
        level_count: range.extent.levels as u32,
        base_array_layer: range.base.layer as u32,
        layer_count: range.extent.layers as u32,
    }
}

/// A guest view's levels on a host image that keeps only levels >= host_level_offset.
#[must_use]
fn host_range(image: &Image, mut range: SubresourceRange) -> SubresourceRange {
    let skip = image.host_level_offset as i32;
    let host_levels = host_mip_count(&image.info) as i32 - skip;
    let limited =
        limit_host_mip_range(range.base.level - skip, range.extent.levels, host_levels as u32);
    range.base.level = limited.base;
    range.extent.levels = limited.count;
    range
}

/// `MakeSubresourceRange(const ImageView*)`.
#[must_use]
fn make_subresource_range_view(image_view: &ImageView) -> vk::ImageSubresourceRange {
    let mut range = image_view.range;
    if (image_view.flags & ImageViewFlagBits::Slice).any() {
        // Slice image views always affect a single layer, but their subresource range corresponds to the slice.
        // Override the value to affect a single layer.
        range.base.layer = 0;
        range.extent.layers = 1;
    }
    make_subresource_range(image_aspect_mask(image_view.format), &range)
}

#[must_use]
fn make_subresource_layers(image_view: &ImageView) -> vk::ImageSubresourceLayers {
    subresource_layers(
        image_aspect_mask(image_view.format),
        image_view.range.base.level as u32,
        image_view.range.base.layer as u32,
        image_view.range.extent.layers as u32,
    )
}

#[must_use]
fn convert_green_red(value: SwizzleSource) -> SwizzleSource {
    match value {
        SwizzleSource::G => SwizzleSource::R,
        _ => value,
    }
}

#[must_use]
fn swap_blue_red(value: SwizzleSource) -> SwizzleSource {
    match value {
        SwizzleSource::R => SwizzleSource::B,
        SwizzleSource::B => SwizzleSource::R,
        _ => value,
    }
}

#[must_use]
fn swap_green_red(value: SwizzleSource) -> SwizzleSource {
    match value {
        SwizzleSource::R => SwizzleSource::G,
        SwizzleSource::G => SwizzleSource::R,
        _ => value,
    }
}

#[must_use]
fn swap_special(value: SwizzleSource) -> SwizzleSource {
    match value {
        SwizzleSource::A => SwizzleSource::R,
        SwizzleSource::R => SwizzleSource::A,
        SwizzleSource::G => SwizzleSource::B,
        SwizzleSource::B => SwizzleSource::G,
        _ => value,
    }
}

struct RangedBarrierRange {
    min_mip: u32,
    max_mip: u32,
    min_layer: u32,
    max_layer: u32,
}

impl Default for RangedBarrierRange {
    fn default() -> Self {
        Self { min_mip: u32::MAX, max_mip: u32::MIN, min_layer: u32::MAX, max_layer: u32::MIN }
    }
}

impl RangedBarrierRange {
    fn add_layers(&mut self, layers: &vk::ImageSubresourceLayers) {
        self.min_mip = self.min_mip.min(layers.mip_level);
        self.max_mip = self.max_mip.max(layers.mip_level + 1);
        self.min_layer = self.min_layer.min(layers.base_array_layer);
        self.max_layer = self.max_layer.max(layers.base_array_layer + layers.layer_count);
    }

    fn subresource_range(&self, aspect_mask: vk::ImageAspectFlags) -> vk::ImageSubresourceRange {
        // Without a copy the range is what C++'s wrapping subtraction gives.
        vk::ImageSubresourceRange {
            aspect_mask,
            base_mip_level: self.min_mip,
            level_count: self.max_mip.wrapping_sub(self.min_mip),
            base_array_layer: self.min_layer,
            layer_count: self.max_layer.wrapping_sub(self.min_layer),
        }
    }
}

fn copy_buffer_to_image(
    cmdbuf: vkw::CommandBuffer,
    src_buffer: vk::Buffer,
    image: vk::Image,
    aspect_mask: vk::ImageAspectFlags,
    is_initialized: bool,
    copies: &[vk::BufferImageCopy],
) {
    const WRITE_ACCESS_FLAGS: vk::AccessFlags = vk::AccessFlags::from_raw(
        vk::AccessFlags::SHADER_WRITE.as_raw()
            | vk::AccessFlags::COLOR_ATTACHMENT_WRITE.as_raw()
            | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE.as_raw()
            | vk::AccessFlags::TRANSFER_WRITE.as_raw(),
    );
    const READ_ACCESS_FLAGS: vk::AccessFlags = vk::AccessFlags::from_raw(
        vk::AccessFlags::SHADER_READ.as_raw()
            | vk::AccessFlags::COLOR_ATTACHMENT_READ.as_raw()
            | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ.as_raw()
            | vk::AccessFlags::TRANSFER_READ.as_raw(),
    );

    // Compute exact mip/layer range being written to
    let mut range = RangedBarrierRange::default();
    for region in copies {
        range.add_layers(&region.image_subresource);
    }
    let subresource_range = range.subresource_range(aspect_mask);

    let read_barrier = image_memory_barrier(
        WRITE_ACCESS_FLAGS,
        vk::AccessFlags::TRANSFER_WRITE,
        if is_initialized { vk::ImageLayout::GENERAL } else { vk::ImageLayout::UNDEFINED },
        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        image,
        subresource_range,
    );
    let write_barrier = image_memory_barrier(
        vk::AccessFlags::TRANSFER_WRITE,
        WRITE_ACCESS_FLAGS | READ_ACCESS_FLAGS,
        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        vk::ImageLayout::GENERAL,
        image,
        subresource_range,
    );

    cmdbuf.pipeline_barrier(
        PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER,
        vk::PipelineStageFlags::TRANSFER,
        vk::DependencyFlags::empty(),
        &[],
        &[],
        &[read_barrier],
    );
    cmdbuf.copy_buffer_to_image(src_buffer, image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, copies);
    cmdbuf.pipeline_barrier(
        vk::PipelineStageFlags::TRANSFER,
        PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER,
        vk::DependencyFlags::empty(),
        &[],
        &[],
        &[write_barrier],
    );
}

#[must_use]
fn make_image_blit(
    dst_region: &Region2D,
    src_region: &Region2D,
    dst_layers: vk::ImageSubresourceLayers,
    src_layers: vk::ImageSubresourceLayers,
) -> vk::ImageBlit {
    vk::ImageBlit {
        src_subresource: src_layers,
        src_offsets: [
            vk::Offset3D { x: src_region.start.x, y: src_region.start.y, z: 0 },
            vk::Offset3D { x: src_region.end.x, y: src_region.end.y, z: 1 },
        ],
        dst_subresource: dst_layers,
        dst_offsets: [
            vk::Offset3D { x: dst_region.start.x, y: dst_region.start.y, z: 0 },
            vk::Offset3D { x: dst_region.end.x, y: dst_region.end.y, z: 1 },
        ],
    }
}

#[must_use]
fn have_same_extent(dst_region: &Region2D, src_region: &Region2D) -> bool {
    dst_region.end.x - dst_region.start.x == src_region.end.x - src_region.start.x
        && dst_region.end.y - dst_region.start.y == src_region.end.y - src_region.start.y
}

#[must_use]
fn make_image_resolve(
    dst_region: &Region2D,
    src_region: &Region2D,
    dst_layers: vk::ImageSubresourceLayers,
    src_layers: vk::ImageSubresourceLayers,
) -> vk::ImageResolve {
    vk::ImageResolve {
        src_subresource: src_layers,
        src_offset: vk::Offset3D { x: src_region.start.x, y: src_region.start.y, z: 0 },
        dst_subresource: dst_layers,
        dst_offset: vk::Offset3D { x: dst_region.start.x, y: dst_region.start.y, z: 0 },
        extent: extent_3d(
            (dst_region.end.x - dst_region.start.x) as u32,
            (dst_region.end.y - dst_region.start.y) as u32,
            1,
        ),
    }
}

fn try_transform_swizzle_if_needed(
    format: PixelFormat,
    swizzle: &mut [SwizzleSource; 4],
    emulate_bgr565: bool,
    emulate_a4b4g4r4: bool,
) {
    match format {
        PixelFormat::A1B5G5R5_UNORM => *swizzle = swizzle.map(swap_blue_red),
        PixelFormat::B5G6R5_UNORM => {
            if emulate_bgr565 {
                *swizzle = swizzle.map(swap_blue_red);
            }
        }
        PixelFormat::A5B5G5R1_UNORM => *swizzle = swizzle.map(swap_special),
        PixelFormat::G4R4_UNORM => *swizzle = swizzle.map(swap_green_red),
        PixelFormat::A4B4G4R4_UNORM => {
            if emulate_a4b4g4r4 {
                swizzle.reverse();
            }
        }
        _ => {}
    }
}

/// SPIR-V's Rgba8 family takes R8G8B8A8 views (the Vulkan formats it is compatible with), where the cache keeps
/// A8B8G8R8 images.
#[must_use]
fn typeless_read_view_format(host_format: vk::Format) -> Option<vk::Format> {
    match host_format {
        vk::Format::A8B8G8R8_UNORM_PACK32 => Some(vk::Format::R8G8B8A8_UNORM),
        vk::Format::A8B8G8R8_SNORM_PACK32 => Some(vk::Format::R8G8B8A8_SNORM),
        vk::Format::A8B8G8R8_UINT_PACK32 => Some(vk::Format::R8G8B8A8_UINT),
        vk::Format::A8B8G8R8_SINT_PACK32 => Some(vk::Format::R8G8B8A8_SINT),
        _ => None,
    }
}

/// `Format(Shader::ImageFormat)`.
#[must_use]
fn format(format: ImageFormat) -> vk::Format {
    match format {
        ImageFormat::Typeless => {
            debug_assert!(false, "Invalid image format={format:?}");
            vk::Format::R32_UINT
        }
        ImageFormat::R8_SINT => vk::Format::R8_SINT,
        ImageFormat::R8_UINT => vk::Format::R8_UINT,
        ImageFormat::R16_UINT => vk::Format::R16_UINT,
        ImageFormat::R16_SINT => vk::Format::R16_SINT,
        ImageFormat::R32_UINT => vk::Format::R32_UINT,
        ImageFormat::R32G32_UINT => vk::Format::R32G32_UINT,
        ImageFormat::R32G32B32A32_UINT => vk::Format::R32G32B32A32_UINT,
    }
}

#[allow(clippy::too_many_arguments)]
fn blit_scale(
    scheduler: &mut Scheduler,
    src_image: vk::Image,
    dst_image: vk::Image,
    info: &ImageInfo,
    aspect_mask: vk::ImageAspectFlags,
    resolution: &ResolutionScalingInfo,
    up_scaling: bool,
    odd_motion: bool,
) {
    let is_2d = info.r#type == ImageType::E2D;
    let mut resources = info.resources;
    resources.levels = host_mip_count(info) as i32;
    let extent = vk::Extent2D { width: info.size.width, height: info.size.height };
    // Depth and integer formats must use NEAREST filter for blits.
    let is_color = aspect_mask == vk::ImageAspectFlags::COLOR;
    let is_bilinear = is_color && !odd_motion && !is_pixel_format_integer(info.format);
    let vk_filter = if is_bilinear { vk::Filter::LINEAR } else { vk::Filter::NEAREST };
    let resolution = *resolution;

    scheduler.request_outside_render_pass_operation_context();
    scheduler.record(move |cmdbuf| {
        let scaled_width = resolution.scale_up(extent.width);
        let scaled_height = if is_2d { resolution.scale_up(extent.height) } else { extent.height };
        let src_size = vk::Offset2D {
            x: if up_scaling { extent.width } else { scaled_width } as i32,
            y: if up_scaling { extent.height } else { scaled_height } as i32,
        };
        let dst_size = vk::Offset2D {
            x: if up_scaling { scaled_width } else { extent.width } as i32,
            y: if up_scaling { scaled_height } else { extent.height } as i32,
        };
        let mut regions = Vec::with_capacity(resources.levels as usize);
        for level in 0..resources.levels {
            let layers = subresource_layers(aspect_mask, level as u32, 0, resources.layers as u32);
            regions.push(vk::ImageBlit {
                src_subresource: layers,
                // At exactly 2:1 a nearest blit samples on texel boundaries. Starting at (1,1) moves each centre
                // inside the guest's (2*x+1,2*y+1) texel.
                src_offsets: [
                    vk::Offset3D { x: i32::from(odd_motion), y: i32::from(odd_motion), z: 0 },
                    vk::Offset3D {
                        x: (src_size.x >> level).max(1),
                        y: (src_size.y >> level).max(1),
                        z: 1,
                    },
                ],
                dst_subresource: layers,
                dst_offsets: [
                    vk::Offset3D { x: 0, y: 0, z: 0 },
                    vk::Offset3D {
                        x: (dst_size.x >> level).max(1),
                        y: (dst_size.y >> level).max(1),
                        z: 1,
                    },
                ],
            });
        }
        let subresource_range = subresource_range(
            aspect_mask,
            0,
            vk::REMAINING_MIP_LEVELS,
            0,
            vk::REMAINING_ARRAY_LAYERS,
        );
        let read_barriers = [
            image_memory_barrier(
                vk::AccessFlags::MEMORY_WRITE,
                vk::AccessFlags::TRANSFER_READ,
                vk::ImageLayout::GENERAL,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                src_image,
                subresource_range,
            ),
            image_memory_barrier(
                vk::AccessFlags::SHADER_WRITE
                    | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE
                    | vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::ImageLayout::UNDEFINED, // Discard contents
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                dst_image,
                subresource_range,
            ),
        ];
        let write_barriers = [
            image_memory_barrier(
                vk::AccessFlags::empty(),
                vk::AccessFlags::MEMORY_WRITE | vk::AccessFlags::MEMORY_READ,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::ImageLayout::GENERAL,
                src_image,
                subresource_range,
            ),
            image_memory_barrier(
                vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::MEMORY_WRITE | vk::AccessFlags::MEMORY_READ,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::GENERAL,
                dst_image,
                subresource_range,
            ),
        ];
        cmdbuf.pipeline_barrier(
            PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER,
            vk::PipelineStageFlags::TRANSFER,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &read_barriers,
        );
        cmdbuf.blit_image(
            src_image,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            dst_image,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &regions,
            vk_filter,
        );
        cmdbuf.pipeline_barrier(
            vk::PipelineStageFlags::TRANSFER,
            PIPELINE_STAGE_GRAPHICS_COMPUTE,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &write_barriers,
        );
    });
}

/// Uncompressed ASTC needs more video memory than a Switch 2 title leaves under a 12 GiB budget: use BC3 for this
/// session.
fn use_bc3_for_switch2_on_small_cards(device: &Device) {
    // C++ asks first whether the program is a Switch 2 one; here all are.
    if device.is_optimal_astc_supported()
        || settings::get_astc_recompression() != AstcRecompression::Uncompressed
    {
        return;
    }
    let budget = device.get_device_memory_budget();
    let memory = if budget != 0 { budget } else { device.get_device_local_memory() };
    let keep = getenv("NX2EMU_KEEP_ASTC");
    if memory >= (20 << 30) || keep.is_some_and(|keep| keep.starts_with('1')) {
        return;
    }
    log_info!(
        "Switch 2 program with a {} MiB video memory budget: ASTC textures are re-compressed to BC3 for this session \
         (uncompressed ASTC needs a 20 GiB budget). Set NX2EMU_KEEP_ASTC=1 to keep them uncompressed",
        memory >> 20
    );
    settings::set_astc_recompression_override(Some(AstcRecompression::Bc3));
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ByteAddressedShadow {
    pub original: vk::Image,
    pub packed: vk::Image,
    pub view: vk::ImageView,
    pub bridge: vk::Buffer,
    pub extent: vk::Extent2D,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ByteAddressedRange {
    pub address: DAddr,
    pub size: u64,
}

impl ByteAddressedRange {
    #[must_use]
    pub const fn overlaps(&self, other: &Self) -> bool {
        self.size != 0
            && other.size != 0
            && if self.address < other.address {
                other.address - self.address < self.size
            } else {
                self.address - other.address < other.size
            }
    }
}

#[must_use]
pub const fn packed_byte_addressed_extent(width: u32, height: u32) -> Option<vk::Extent2D> {
    if width < 2 || (width & 1) != 0 || height == 0 {
        return None;
    }
    Some(vk::Extent2D { width: width / 2, height })
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Compatibility {
    pub mag_linear: bool,
    pub min_linear: bool,
    pub mipmap_linear: bool,
    pub anisotropy: bool,
    pub compare: bool,
    pub minmax: bool,
    pub clamp_to_border: bool,
    pub custom_border: bool,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct SamplerBinding {
    pub handle: vk::Sampler,
    pub compatibility: Compatibility,
}

#[derive(Default)]
pub struct ResolveShadow {
    pub image: vkw::Image,
    pub view: vkw::ImageView,
    pub format: vk::Format,
    pub extent: vk::Extent2D,
    pub layers: u32,
    pub aspect_mask: vk::ImageAspectFlags,
    /// Shared with the framebuffers that resolve into it, which have no pointer to the runtime.
    pub up_to_date: Arc<AtomicBool>,
}

/// Temporary decode images, reusable once the GPU is past `tick` (or in flight via barrier).
struct PendingTranscode {
    tick: u64,
    image: vkw::Image,
    views: Vec<vkw::ImageView>,
    width: u32,
    height: u32,
    levels: u32,
    layers: u32,
    unused_frames: u32,
}

#[derive(Default)]
struct AstcTranscodeMeter {
    window_start: Option<Instant>,
    fused: u64,
    two_pass: u64,
    chunked: u64,
    rgba8_bytes: u64,
    bc_bytes: u64,
    peak_in_flight: u64,
    peak_resident: u64,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct MsaaScratchKey {
    format: vk::Format,
    r#type: vk::ImageType,
    width: u32,
    height: u32,
    depth: u32,
    levels: u32,
    layers: u32,
    usage: vk::ImageUsageFlags,
    flags: vk::ImageCreateFlags,
}

struct MsaaScratchImage {
    key: MsaaScratchKey,
    image: vkw::Image,
    tick: u64,
    unused_frames: u32,
}

struct PendingByteAddressedShadow {
    tick: u64,
    image: vkw::Image,
    view: vkw::ImageView,
    bridge: vkw::Buffer,
}

struct ColorFeedbackSnapshot {
    image: vkw::Image,
    view: vkw::ImageView,
    size: Extent3D,
    swizzle: vk::ComponentMapping,
    tick: u64,
    unused_frames: u32,
    used_this_frame: bool,
}

struct ViewEntry {
    view: vkw::ImageView,
    view_type: vk::ImageViewType,
    swizzle: vk::ComponentMapping,
}

struct DepthFeedbackSnapshot {
    image: vkw::Image,
    views: Vec<ViewEntry>,
    format: vk::Format,
    size: Extent3D,
    tick: u64,
    unused_frames: u32,
    used_this_frame: bool,
}

#[derive(Clone, Copy, Default)]
struct ActiveDepthFeedback {
    source_image: vk::Image,
    source_image_id: ImageId,
    source_range: SubresourceRange,
    format: vk::Format,
    extent: Extent3D,
    snapshot_index: usize,
    valid: bool,
}

/// What `transient_pool_mutex` guards in C++. It is apart from the runtime, as the allocator's reclaim callback reaches
/// it while the runtime itself is borrowed.
struct TransientPools {
    depth_image_pool: Option<DepthImageReusePool<vkw::Image>>,
    depth_image_pool_frames: u64,
    transient_image_pool: Option<TransientImageReusePool<vkw::Image>>,
    transient_image_pool_frames: u64,
    transient_pool_normal_bytes: u64,
    transient_pool_normal_images: usize,
    transient_pool_normal_age: u64,
    transient_pool_configured_bytes: u64,
    transient_pool_configured_images: usize,
    transient_pool_configured_age: u64,
    transient_image_reuse_allowed: bool,
    transient_image_reuse_checked: bool,
    transient_image_commit_low: bool,
    transient_pool_soft_capped: bool,
}

impl Default for TransientPools {
    fn default() -> Self {
        Self {
            depth_image_pool: None,
            depth_image_pool_frames: 0,
            transient_image_pool: None,
            transient_image_pool_frames: 0,
            transient_pool_normal_bytes: 192 << 20,
            transient_pool_normal_images: 192,
            transient_pool_normal_age: 60,
            transient_pool_configured_bytes: 0,
            transient_pool_configured_images: 0,
            transient_pool_configured_age: 0,
            transient_image_reuse_allowed: false,
            transient_image_reuse_checked: false,
            transient_image_commit_low: false,
            transient_pool_soft_capped: false,
        }
    }
}

const INDEXING_SLOTS: usize = 8 * size_of::<usize>();

pub struct TextureCacheRuntime {
    pub device: Arc<Device>,

    pub fallback_sampler: SamplerBinding,

    pub depth_stencil_pack_pass: Option<DepthStencilPackPass>,
    pub astc_decoder_pass: Option<ASTCDecoderPass>,
    pub bc_encoder_pass: Option<BcEncoderPass>,
    pub astc_bc_pass: Option<AstcBcPass>,

    pending_transcodes: VecDeque<PendingTranscode>,
    /// Decode images the GPU is done with, for the next texture of the same shape.
    free_transcodes: Vec<PendingTranscode>,
    astc_transcode_meter: AstcTranscodeMeter,

    pub bl2d_unswizzle_pass: Option<BlockLinearUnswizzle2DPass>,
    pub bl2d_swizzle_pass: Option<BlockLinearSwizzle2DPass>,
    pub bl3d_unswizzle_pass: Option<BlockLinearUnswizzle3DPass>,
    pub resolution: ResolutionScalingInfo,
    pub view_formats: [Vec<vk::Format>; MAX_PIXEL_FORMAT],

    buffers: [vkw::Buffer; INDEXING_SLOTS],

    msaa_scratch_images: Vec<MsaaScratchImage>,
    resolve_shadows: FastHashMap<vk::Image, ResolveShadow>,
    pending_resolve_shadows: Vec<(u64, ResolveShadow)>,

    pending_byte_addressed_shadows: VecDeque<PendingByteAddressedShadow>,

    color_feedback_snapshots: Vec<ColorFeedbackSnapshot>,
    depth_feedback_snapshots: Vec<DepthFeedbackSnapshot>,
    active_depth_feedback: ActiveDepthFeedback,
    transient_pools: Arc<Mutex<TransientPools>>,
    format_view_caps: FastHashMap<vk::Format, u8>,
    /// Which sparse regions there are, of the console. C++ has them once for the process.
    pub sparse_regions: Arc<SparseRegions>,
    pub bindless_registry: Option<Arc<crate::renderer_vulkan::vk_bindless::BindlessRegistry>>,
}

/// The runtime with what it stores references to in C++, for the texture cache.
pub struct Runtime<'a> {
    pub this: &'a mut TextureCacheRuntime,
    pub scheduler: &'a mut Scheduler,
    pub state_tracker: &'a mut StateTracker,
    pub memory_allocator: &'a MemoryAllocator,
    pub staging_pool: &'a mut StagingBufferPool,
    pub blit_image: &'a mut BlitImageHelper,
    pub render_pass_cache: &'a mut RenderPassCache,
    pub descriptor_pool: &'a mut DescriptorPool,
    pub compute_pass_descriptor_queue: &'a mut ComputePassDescriptorQueue,
    /// `rasterizer->FlushRegion`, for a read of guest memory. Nothing where there is no rasterizer yet.
    pub flush: Option<&'a mut (dyn RasterizerFlush + 'a)>,
}

impl TextureCacheRuntime {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        device: &Arc<Device>,
        scheduler: &mut Scheduler,
        memory_allocator: &MemoryAllocator,
        staging_buffer_pool: &mut StagingBufferPool,
        blit_image_helper: &mut BlitImageHelper,
        render_pass_cache: &mut RenderPassCache,
        descriptor_pool: &mut DescriptorPool,
        compute_pass_descriptor_queue: &mut ComputePassDescriptorQueue,
        sparse_regions: Arc<SparseRegions>,
    ) -> Self {
        // Before anything below reads astc_recompression (passes, view formats).
        use_bc3_for_switch2_on_small_cards(device);
        let transient_pools = Arc::new(Mutex::new(TransientPools::default()));
        // Weak, so that the pools' images go with the runtime, where C++ takes the callback back in the destructor.
        let reclaimed = Arc::downgrade(&transient_pools);
        memory_allocator.set_image_reclaim_callback(Some(Box::new(move || {
            reclaimed.upgrade().is_some_and(|pools| reclaim_transient_images(&pools))
        })));
        let mut runtime = Self {
            device: Arc::clone(device),
            fallback_sampler: SamplerBinding::default(),
            depth_stencil_pack_pass: None,
            astc_decoder_pass: None,
            bc_encoder_pass: None,
            astc_bc_pass: None,
            pending_transcodes: VecDeque::new(),
            free_transcodes: Vec::new(),
            astc_transcode_meter: AstcTranscodeMeter::default(),
            bl2d_unswizzle_pass: None,
            bl2d_swizzle_pass: None,
            bl3d_unswizzle_pass: None,
            resolution: settings::values.resolution_info,
            view_formats: std::array::from_fn(|_| Vec::new()),
            buffers: std::array::from_fn(|_| vkw::Buffer::default()),
            msaa_scratch_images: Vec::new(),
            resolve_shadows: FastHashMap::default(),
            pending_resolve_shadows: Vec::new(),
            pending_byte_addressed_shadows: VecDeque::new(),
            color_feedback_snapshots: Vec::new(),
            depth_feedback_snapshots: Vec::new(),
            active_depth_feedback: ActiveDepthFeedback::default(),
            transient_pools,
            format_view_caps: FastHashMap::default(),
            sparse_regions,
            bindless_registry: None,
        };
        // Huge ASTC arrays always decode on the GPU (is_huge_astc_array), whatever the decode setting.
        if settings::values.accelerate_astc == AstcDecodeMode::Gpu
            || !device.is_optimal_astc_supported()
        {
            runtime.astc_decoder_pass = Some(ASTCDecoderPass::new(
                Arc::clone(device),
                scheduler,
                descriptor_pool,
                staging_buffer_pool,
                compute_pass_descriptor_queue,
                memory_allocator,
            ));
            if settings::get_astc_recompression() != AstcRecompression::Uncompressed {
                runtime.bc_encoder_pass = Some(BcEncoderPass::new(
                    Arc::clone(device),
                    scheduler,
                    descriptor_pool,
                    compute_pass_descriptor_queue,
                ));
                if getenv("NX2EMU_ASTC_FUSED").as_deref() == Some("1") {
                    runtime.astc_bc_pass = Some(AstcBcPass::new(
                        Arc::clone(device),
                        scheduler,
                        descriptor_pool,
                        compute_pass_descriptor_queue,
                    ));
                }
            }
        }
        if !device.is_khr_image_format_list_supported() {
            return runtime;
        }
        for index_a in 0..MAX_PIXEL_FORMAT {
            let image_format = surface::PIXEL_FORMATS[index_a];
            let view_formats = &mut runtime.view_formats[index_a];
            if is_pixel_format_astc(image_format)
                && !device.is_optimal_astc_supported()
                && settings::get_astc_recompression() == AstcRecompression::Uncompressed
            {
                view_formats.push(vk::Format::A8B8G8R8_UNORM_PACK32);
            }
            for &view_format in &surface::PIXEL_FORMATS[..MAX_PIXEL_FORMAT] {
                if is_view_compatible(image_format, view_format, false, true) {
                    let view_info = maxwell_to_vk::surface_format(
                        device,
                        FormatType::Optimal,
                        true,
                        view_format,
                    );
                    view_formats.push(view_info.format);
                    if !device.is_formatless_image_load_supported() {
                        if let Some(read_format) = typeless_read_view_format(view_info.format) {
                            view_formats.push(read_format);
                        }
                    }
                }
            }
            // A transcoded or recompressed image is made without sRGB (make_image_create_info asks surface_format for no
            // sRGB, which only the transcode paths read), its views with it. Where the view class has no linear twin of
            // the sRGB format (ASTC 8x6 recompressed to BC3, the default without native ASTC; ETC2 or BC1-3 decoded to
            // RGBA8), the list held the sRGB host format alone: no VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT, and the image's
            // own sRGB view broke VUID-VkImageViewCreateInfo-image-12397 (formerly 01762). The image's format goes in
            // too. Native formats keep sRGB in the image format and add nothing.
            let image_vk_format =
                maxwell_to_vk::surface_format(device, FormatType::Optimal, false, image_format)
                    .format;
            if !view_formats.contains(&image_vk_format) {
                view_formats.push(image_vk_format);
            }
        }

        let max_wg_size = device.get_max_compute_work_group_size();
        if device.is_storage_buffer_8bit_access_supported()
            && device.is_storage_buffer_16bit_access_supported()
            && device.get_max_compute_work_group_invocations() >= 128
            && max_wg_size[0] >= 16
            && max_wg_size[1] >= 8
        {
            runtime.bl2d_unswizzle_pass = Some(BlockLinearUnswizzle2DPass::new(
                Arc::clone(device),
                scheduler,
                descriptor_pool,
                compute_pass_descriptor_queue,
            ));
            runtime.bl2d_swizzle_pass = Some(BlockLinearSwizzle2DPass::new(
                Arc::clone(device),
                scheduler,
                descriptor_pool,
                compute_pass_descriptor_queue,
            ));
        }
        if settings::values.gpu_unswizzle_enabled {
            runtime.bl3d_unswizzle_pass = Some(BlockLinearUnswizzle3DPass::new(
                Arc::clone(device),
                scheduler,
                descriptor_pool,
                staging_buffer_pool,
                compute_pass_descriptor_queue,
            ));
        }
        runtime
    }

    fn transient_pools(&self) -> MutexGuard<'_, TransientPools> {
        self.transient_pools.lock().expect("transient_pool_mutex")
    }

    pub fn set_bindless_registry(
        &mut self,
        registry: Option<Arc<crate::renderer_vulkan::vk_bindless::BindlessRegistry>>,
    ) {
        self.bindless_registry = registry;
    }

    pub fn finish(&self, scheduler: &mut Scheduler, state_tracker: &mut StateTracker) {
        scheduler.finish(state_tracker);
    }

    pub fn upload_staging_buffer(
        &self,
        scheduler: &mut Scheduler,
        memory_allocator: &MemoryAllocator,
        staging_buffer_pool: &mut StagingBufferPool,
        size: usize,
        deferred: bool,
    ) -> StagingBufferRef {
        staging_buffer_pool.request(
            memory_allocator,
            scheduler,
            size,
            MemoryUsage::Upload,
            deferred,
        )
    }

    pub fn download_staging_buffer(
        &self,
        scheduler: &mut Scheduler,
        memory_allocator: &MemoryAllocator,
        staging_buffer_pool: &mut StagingBufferPool,
        size: usize,
        deferred: bool,
    ) -> StagingBufferRef {
        staging_buffer_pool.request(
            memory_allocator,
            scheduler,
            size,
            MemoryUsage::Download,
            deferred,
        )
    }

    pub fn free_deferred_staging_buffer(
        &self,
        scheduler: &Scheduler,
        staging_buffer_pool: &mut StagingBufferPool,
        r#ref: &mut StagingBufferRef,
    ) {
        staging_buffer_pool.free_deferred(r#ref);
    }

    /// Images that did not fit the device memory budget so far (see `MemoryAllocator`).
    #[must_use]
    pub fn memory_pressure_events(&self, memory_allocator: &MemoryAllocator) -> u32 {
        memory_allocator.memory_pressure_events()
    }

    #[must_use]
    pub fn failed_images(&self, memory_allocator: &MemoryAllocator) -> u32 {
        memory_allocator.failed_images()
    }

    /// Device-local bytes placed in host memory since the last call (see `MemoryAllocator`).
    #[must_use]
    pub fn take_spilled_bytes(&self, memory_allocator: &MemoryAllocator) -> u64 {
        memory_allocator.take_spilled_bytes()
    }

    #[must_use]
    pub const fn can_accelerate_image_upload(&self, _image: &Image) -> bool {
        false
    }

    /// Attachment-less passes are cut to their scissors where the render area costs (`AttachmentlessRenderArea`,
    /// `Device::has_render_area_cost`)
    #[must_use]
    pub fn cuts_attachmentless_render_area(&self) -> bool {
        self.device.has_render_area_cost()
    }

    #[must_use]
    pub const fn can_upload_msaa(&self) -> bool {
        true
    }

    /// Empty in C++ too: the barriers are in the uploads themselves.
    pub const fn insert_upload_memory_barrier(&self) {}

    #[must_use]
    pub const fn has_broken_texture_view_formats(&self) -> bool {
        // No known Vulkan driver has broken image views
        false
    }

    #[must_use]
    pub const fn has_native_bgr(&self) -> bool {
        // All known Vulkan drivers can natively handle BGR textures
        true
    }

    #[must_use]
    pub fn view_formats(&self, format: PixelFormat) -> &[vk::Format] {
        &self.view_formats[format as usize]
    }

    pub fn end_depth_feedback(&mut self) {
        if self.active_depth_feedback.valid {
            self.active_depth_feedback.valid = false;
        }
    }

    pub fn invalidate_depth_feedback(&mut self, handle: vk::Image) {
        if self.active_depth_feedback.valid && self.active_depth_feedback.source_image == handle {
            self.active_depth_feedback.valid = false;
        }
    }

    #[must_use]
    pub fn should_reinterpret(&self, dst: &Image, src: &Image) -> bool {
        if get_format_type(dst.info.format) == SurfaceType::DepthStencil
            && !self.device.is_ext_shader_stencil_export_supported()
        {
            return true;
        }

        if get_format_type(src.info.format) == SurfaceType::DepthStencil
            && !self.device.is_ext_shader_stencil_export_supported()
        {
            return true;
        }

        if dst.info.format == PixelFormat::D32_FLOAT_S8_UINT
            || src.info.format == PixelFormat::D32_FLOAT_S8_UINT
        {
            return true;
        }
        false
    }

    #[must_use]
    pub fn get_temporary_buffer(
        &mut self,
        memory_allocator: &MemoryAllocator,
        needed_size: usize,
    ) -> vk::Buffer {
        let level = INDEXING_SLOTS - needed_size.wrapping_sub(1).leading_zeros() as usize;
        if self.buffers[level].is_some() {
            return *self.buffers[level];
        }
        let new_size = needed_size.next_power_of_two();
        let temp_ci = vk::BufferCreateInfo {
            size: new_size as u64,
            usage: vk::BufferUsageFlags::TRANSFER_SRC
                | vk::BufferUsageFlags::TRANSFER_DST
                | vk::BufferUsageFlags::UNIFORM_TEXEL_BUFFER
                | vk::BufferUsageFlags::STORAGE_TEXEL_BUFFER,
            sharing_mode: vk::SharingMode::EXCLUSIVE,
            ..Default::default()
        };
        self.buffers[level] = memory_allocator
            .create_buffer(&temp_ci, MemoryUsage::DeviceLocal)
            .expect("CreateBuffer");
        *self.buffers[level]
    }

    #[allow(clippy::too_many_arguments)]
    pub fn get_or_create_resolve_shadow(
        &mut self,
        scheduler: &Scheduler,
        memory_allocator: &MemoryAllocator,
        msaa_image: vk::Image,
        format: vk::Format,
        extent: vk::Extent2D,
        layers: u32,
        aspect_mask: vk::ImageAspectFlags,
    ) -> vk::ImageView {
        let shadow = self.resolve_shadows.entry(msaa_image).or_default();
        if shadow.image.is_some()
            && shadow.format == format
            && shadow.extent.width == extent.width
            && shadow.extent.height == extent.height
            && shadow.layers == layers
            && shadow.aspect_mask == aspect_mask
        {
            return *shadow.view;
        }
        let mut shadow_usage = vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_SRC;
        if aspect_mask.intersects(depth_stencil_aspect()) {
            shadow_usage |= vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT;
        } else {
            shadow_usage |= vk::ImageUsageFlags::COLOR_ATTACHMENT;
        }
        if shadow.image.is_some() {
            let up_to_date = Arc::clone(&shadow.up_to_date);
            self.pending_resolve_shadows.push((scheduler.current_tick(), std::mem::take(shadow)));
            shadow.up_to_date = up_to_date;
        }
        shadow.image = memory_allocator
            .create_image(
                &vk::ImageCreateInfo {
                    image_type: vk::ImageType::TYPE_2D,
                    format,
                    extent: extent_3d(extent.width, extent.height, 1),
                    mip_levels: 1,
                    array_layers: layers,
                    samples: vk::SampleCountFlags::TYPE_1,
                    tiling: vk::ImageTiling::OPTIMAL,
                    usage: shadow_usage,
                    sharing_mode: vk::SharingMode::EXCLUSIVE,
                    initial_layout: vk::ImageLayout::UNDEFINED,
                    ..Default::default()
                },
                false,
            )
            .expect("CreateImage");
        shadow.view = self
            .device
            .get_logical()
            .create_image_view(&vk::ImageViewCreateInfo {
                image: *shadow.image,
                view_type: if layers > 1 {
                    vk::ImageViewType::TYPE_2D_ARRAY
                } else {
                    vk::ImageViewType::TYPE_2D
                },
                format,
                components: vk::ComponentMapping::default(),
                subresource_range: subresource_range(aspect_mask, 0, 1, 0, layers),
                ..Default::default()
            })
            .expect("vkCreateImageView");
        shadow.format = format;
        shadow.extent = extent;
        shadow.layers = layers;
        shadow.aspect_mask = aspect_mask;
        shadow.up_to_date.store(false, Ordering::Relaxed);
        *shadow.view
    }

    #[must_use]
    pub fn get_valid_resolve_shadow(&self, msaa_image: vk::Image) -> Option<&ResolveShadow> {
        self.resolve_shadows
            .get(&msaa_image)
            .filter(|shadow| shadow.up_to_date.load(Ordering::Relaxed) && shadow.image.is_some())
    }

    pub fn mark_resolve_shadow_up_to_date(&self, msaa_image: vk::Image) {
        if let Some(shadow) = self.resolve_shadows.get(&msaa_image) {
            shadow.up_to_date.store(true, Ordering::Relaxed);
        }
    }

    pub fn invalidate_resolve_shadow(&mut self, msaa_image: vk::Image) {
        if let Some(shadow) = self.resolve_shadows.get_mut(&msaa_image) {
            shadow.up_to_date.store(false, Ordering::Relaxed);
        }
    }

    pub fn erase_resolve_shadow(&mut self, scheduler: &Scheduler, msaa_image: vk::Image) {
        let Some(shadow) = self.resolve_shadows.remove(&msaa_image) else {
            return;
        };
        if shadow.image.is_some() {
            self.pending_resolve_shadows.push((scheduler.current_tick(), shadow));
        }
    }

    pub fn barrier_feedback_loop(&self, scheduler: &mut Scheduler) {
        scheduler.request_outside_render_pass_operation_context();
    }

    pub fn resolve_color_feedback(
        &mut self,
        scheduler: &mut Scheduler,
        memory_allocator: &MemoryAllocator,
        slot_images: &SlotVector<Image>,
        sampled: &ImageView,
        attachment: &ImageView,
    ) -> vk::ImageView {
        let is_2d = |view: &ImageView| {
            matches!(
                view.r#type,
                ImageViewType::E2D | ImageViewType::E2DArray | ImageViewType::Rect
            )
        };
        let Some(image) = sampled.backing_image(slot_images) else {
            return vk::ImageView::null();
        };
        if sampled.image_handle() == vk::Image::null()
            || sampled.image_handle() != attachment.image_handle()
            || !is_2d(sampled)
            || !is_2d(attachment)
            || sampled.samples() != vk::SampleCountFlags::TYPE_1
            || attachment.samples() != vk::SampleCountFlags::TYPE_1
            || sampled.format != PixelFormat::A2B10G10R10_UNORM
            || attachment.format != sampled.format
            || image.info.format != sampled.format
            || sampled.range.extent.levels != 1
            || sampled.range.extent.layers != 1
            || attachment.range != sampled.range
            || sampled.range.base.level < 0
            || sampled.range.base.layer < 0
            || sampled.range.base.level as u32 >= image.host_mip_levels()
            || sampled.range.base.layer >= image.info.resources.layers
            || image.info.r#type != ImageType::E2D
            || image.host_level_offset != 0
            || image.info.is_sparse
            || image.is_rescaled()
            || (image.flags
                & (ImageFlagBits::Converted
                    | ImageFlagBits::Unbacked
                    | ImageFlagBits::SparseLayers
                    | ImageFlagBits::SparseTiles))
                .any()
            || sampled.image_handle() != image.handle()
            || sampled.size.depth != 1
            || sampled.size.width == 0
            || sampled.size.height == 0
            || !image.usage_flags().contains(vk::ImageUsageFlags::TRANSFER_SRC)
        {
            return vk::ImageView::null();
        }
        const FORMAT: vk::Format = vk::Format::A2B10G10R10_UNORM_PACK32;
        if !self.device.is_format_supported(
            FORMAT,
            vk::FormatFeatureFlags::SAMPLED_IMAGE
                | vk::FormatFeatureFlags::TRANSFER_SRC
                | vk::FormatFeatureFlags::TRANSFER_DST,
            FormatType::Optimal,
        ) {
            return vk::ImageView::null();
        }
        let src = sampled.image_handle();
        let src_range = make_subresource_range(vk::ImageAspectFlags::COLOR, &sampled.range);

        let swizzle = *sampled.swizzle();
        let found = self.color_feedback_snapshots.iter().position(|candidate| {
            !candidate.used_this_frame
                && scheduler.is_free(candidate.tick)
                && candidate.size == sampled.size
                && same_swizzle(&candidate.swizzle, &swizzle)
        });
        let index = match found {
            Some(index) => index,
            None => {
                let mut created = ColorFeedbackSnapshot {
                    image: memory_allocator
                        .try_create_image(
                            &vk::ImageCreateInfo {
                                image_type: vk::ImageType::TYPE_2D,
                                format: FORMAT,
                                extent: extent_3d(sampled.size.width, sampled.size.height, 1),
                                mip_levels: 1,
                                array_layers: 1,
                                samples: vk::SampleCountFlags::TYPE_1,
                                tiling: vk::ImageTiling::OPTIMAL,
                                usage: vk::ImageUsageFlags::TRANSFER_DST
                                    | vk::ImageUsageFlags::SAMPLED,
                                sharing_mode: vk::SharingMode::EXCLUSIVE,
                                initial_layout: vk::ImageLayout::UNDEFINED,
                                ..Default::default()
                            },
                            false,
                        )
                        .expect("vmaCreateImage"),
                    view: vkw::ImageView::default(),
                    size: sampled.size,
                    swizzle,
                    tick: 0,
                    unused_frames: 0,
                    used_this_frame: false,
                };
                // Out of memory: sample the attachment as before rather than an unbacked copy.
                if created.image.is_null() || created.image.is_unbacked() {
                    return vk::ImageView::null();
                }
                created.view = self
                    .device
                    .get_logical()
                    .create_image_view(&vk::ImageViewCreateInfo {
                        image: *created.image,
                        view_type: vk::ImageViewType::TYPE_2D,
                        format: FORMAT,
                        components: swizzle,
                        subresource_range: subresource_range(
                            vk::ImageAspectFlags::COLOR,
                            0,
                            1,
                            0,
                            1,
                        ),
                        ..Default::default()
                    })
                    .expect("vkCreateImageView");
                self.color_feedback_snapshots.push(created);
                self.color_feedback_snapshots.len() - 1
            }
        };
        let snapshot = &mut self.color_feedback_snapshots[index];
        scheduler.request_outside_render_pass_operation_context();
        snapshot.used_this_frame = true;
        snapshot.unused_frames = 0;
        let dst = *snapshot.image;
        let copy = vk::ImageCopy {
            src_subresource: subresource_layers(
                vk::ImageAspectFlags::COLOR,
                src_range.base_mip_level,
                src_range.base_array_layer,
                1,
            ),
            src_offset: vk::Offset3D::default(),
            dst_subresource: subresource_layers(vk::ImageAspectFlags::COLOR, 0, 0, 1),
            dst_offset: vk::Offset3D::default(),
            extent: extent_3d(sampled.size.width, sampled.size.height, 1),
        };
        scheduler.record(move |cmdbuf| {
            let dst_range = subresource_range(vk::ImageAspectFlags::COLOR, 0, 1, 0, 1);
            let before = [
                image_memory_barrier(
                    vk::AccessFlags::MEMORY_WRITE,
                    vk::AccessFlags::TRANSFER_READ,
                    vk::ImageLayout::GENERAL,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    src,
                    src_range,
                ),
                image_memory_barrier(
                    vk::AccessFlags::empty(),
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    dst,
                    dst_range,
                ),
            ];
            cmdbuf.pipeline_barrier(
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &before,
            );
            cmdbuf.copy_image(
                src,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                dst,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[copy],
            );
            let after = [
                image_memory_barrier(
                    vk::AccessFlags::TRANSFER_READ,
                    vk::AccessFlags::COLOR_ATTACHMENT_READ
                        | vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                        | vk::AccessFlags::SHADER_READ,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    vk::ImageLayout::GENERAL,
                    src,
                    src_range,
                ),
                image_memory_barrier(
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::AccessFlags::SHADER_READ,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::ImageLayout::GENERAL,
                    dst,
                    dst_range,
                ),
            ];
            cmdbuf.pipeline_barrier(
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::ALL_GRAPHICS,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &after,
            );
        });
        *snapshot.view
    }

    #[must_use]
    pub fn matches_active_depth_feedback(&self, attachment: &ImageView) -> bool {
        self.active_depth_feedback.valid
            && self.active_depth_feedback.source_image == attachment.image_handle()
            && self.active_depth_feedback.source_image_id == attachment.image_id
            && self.active_depth_feedback.source_range == attachment.range
    }

    #[allow(clippy::too_many_arguments)]
    pub fn resolve_depth_feedback(
        &mut self,
        scheduler: &mut Scheduler,
        memory_allocator: &MemoryAllocator,
        slot_images: &SlotVector<Image>,
        sampled: &ImageView,
        attachment: &ImageView,
        texture_type: TextureType,
        mode: DepthFeedback,
    ) -> vk::ImageView {
        let is_2d = |view: &ImageView| {
            matches!(
                view.r#type,
                ImageViewType::E2D | ImageViewType::E2DArray | ImageViewType::Rect
            )
        };
        let vk_format = sampled.view_vk_format();
        let Some(image) = sampled.backing_image(slot_images) else {
            return vk::ImageView::null();
        };
        if sampled.image_handle() == vk::Image::null()
            || sampled.image_handle() != attachment.image_handle()
            || !is_2d(sampled)
            || !is_2d(attachment)
            || sampled.samples() != vk::SampleCountFlags::TYPE_1
            || attachment.samples() != vk::SampleCountFlags::TYPE_1
            || sampled.format != attachment.format
            || image.info.format != sampled.format
            || get_format_type(image.info.format) != SurfaceType::Depth
            || vk_format == vk::Format::UNDEFINED
            || sampled.range.extent.levels != 1
            || sampled.range.extent.layers != 1
            || attachment.range != sampled.range
            || sampled.range.base.level < 0
            || sampled.range.base.layer < 0
            || sampled.range.base.level as u32 >= image.host_mip_levels()
            || sampled.range.base.layer >= image.info.resources.layers
            || image.info.r#type != ImageType::E2D
            || image.host_level_offset != 0
            || image.info.is_sparse
            || (image.flags
                & (ImageFlagBits::Converted
                    | ImageFlagBits::Unbacked
                    | ImageFlagBits::SparseLayers
                    | ImageFlagBits::SparseTiles))
                .any()
            || sampled.image_handle() != image.handle()
            || sampled.size.depth != 1
            || sampled.size.width == 0
            || sampled.size.height == 0
            || !image.usage_flags().contains(vk::ImageUsageFlags::TRANSFER_SRC)
        {
            return vk::ImageView::null();
        }
        let level = sampled.range.base.level as u32;
        let rescaled = image.is_rescaled();
        let base_width = if rescaled {
            self.resolution.scale_up(image.info.size.width)
        } else {
            image.info.size.width
        };
        let base_height = if rescaled {
            self.resolution.scale_up(image.info.size.height)
        } else {
            image.info.size.height
        };
        let extent_width = (base_width >> level).max(1);
        let extent_height = (base_height >> level).max(1);
        let extent = Extent3D { width: extent_width, height: extent_height, depth: 1 };
        let vk_view_type = image_view_type_shader(texture_type);
        let swizzle = *sampled.swizzle();
        let device = Arc::clone(&self.device);
        let get_or_create_view = |snapshot: &mut DepthFeedbackSnapshot| -> vk::ImageView {
            for entry in &snapshot.views {
                if entry.view_type == vk_view_type && same_swizzle(&entry.swizzle, &swizzle) {
                    return *entry.view;
                }
            }
            let created = ViewEntry {
                view: device
                    .get_logical()
                    .create_image_view(&vk::ImageViewCreateInfo {
                        image: *snapshot.image,
                        view_type: vk_view_type,
                        format: snapshot.format,
                        components: swizzle,
                        subresource_range: subresource_range(
                            vk::ImageAspectFlags::DEPTH,
                            0,
                            1,
                            0,
                            1,
                        ),
                        ..Default::default()
                    })
                    .expect("vkCreateImageView"),
                view_type: vk_view_type,
                swizzle,
            };
            let handle = *created.view;
            snapshot.views.push(created);
            handle
        };

        if self.matches_active_depth_feedback(attachment)
            && self.active_depth_feedback.format == vk_format
            && self.active_depth_feedback.extent == extent
            && self.active_depth_feedback.snapshot_index < self.depth_feedback_snapshots.len()
        {
            let snapshot =
                &mut self.depth_feedback_snapshots[self.active_depth_feedback.snapshot_index];
            snapshot.used_this_frame = true;
            snapshot.unused_frames = 0;
            return get_or_create_view(snapshot);
        }
        if mode == DepthFeedback::Reuse {
            self.end_depth_feedback();
            return vk::ImageView::null();
        }
        if !self.device.is_format_supported(
            vk_format,
            vk::FormatFeatureFlags::SAMPLED_IMAGE
                | vk::FormatFeatureFlags::TRANSFER_SRC
                | vk::FormatFeatureFlags::TRANSFER_DST,
            FormatType::Optimal,
        ) {
            self.end_depth_feedback();
            return vk::ImageView::null();
        }

        let snapshot_index = self
            .depth_feedback_snapshots
            .iter()
            .position(|candidate| {
                !candidate.used_this_frame
                    && scheduler.is_free(candidate.tick)
                    && candidate.format == vk_format
                    && candidate.size == extent
            })
            .unwrap_or(self.depth_feedback_snapshots.len());
        if snapshot_index == self.depth_feedback_snapshots.len() {
            let created = DepthFeedbackSnapshot {
                image: memory_allocator
                    .try_create_image(
                        &vk::ImageCreateInfo {
                            image_type: vk::ImageType::TYPE_2D,
                            format: vk_format,
                            extent: extent_3d(extent_width, extent_height, 1),
                            mip_levels: 1,
                            array_layers: 1,
                            samples: vk::SampleCountFlags::TYPE_1,
                            tiling: vk::ImageTiling::OPTIMAL,
                            usage: vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED,
                            sharing_mode: vk::SharingMode::EXCLUSIVE,
                            initial_layout: vk::ImageLayout::UNDEFINED,
                            ..Default::default()
                        },
                        false,
                    )
                    .expect("vmaCreateImage"),
                views: Vec::new(),
                format: vk_format,
                size: extent,
                tick: 0,
                unused_frames: 0,
                used_this_frame: false,
            };
            if created.image.is_null() || created.image.is_unbacked() {
                self.end_depth_feedback();
                return vk::ImageView::null();
            }
            log_info!(
                "Depth target {}x{} format {} sampled by its own draw: copying it",
                extent_width,
                extent_height,
                sampled.format as u32
            );
            self.depth_feedback_snapshots.push(created);
        }

        let snapshot = &mut self.depth_feedback_snapshots[snapshot_index];
        let view_handle = get_or_create_view(snapshot);
        scheduler.request_outside_render_pass_operation_context();
        snapshot.used_this_frame = true;
        snapshot.unused_frames = 0;
        let src = sampled.image_handle();
        let dst = *snapshot.image;
        let src_range = make_subresource_range(vk::ImageAspectFlags::DEPTH, &sampled.range);
        let copy = vk::ImageCopy {
            src_subresource: subresource_layers(
                vk::ImageAspectFlags::DEPTH,
                src_range.base_mip_level,
                src_range.base_array_layer,
                1,
            ),
            src_offset: vk::Offset3D::default(),
            dst_subresource: subresource_layers(vk::ImageAspectFlags::DEPTH, 0, 0, 1),
            dst_offset: vk::Offset3D::default(),
            extent: extent_3d(extent_width, extent_height, 1),
        };
        scheduler.record(move |cmdbuf| {
            let dst_range = subresource_range(vk::ImageAspectFlags::DEPTH, 0, 1, 0, 1);
            let before = [
                image_memory_barrier(
                    vk::AccessFlags::MEMORY_WRITE,
                    vk::AccessFlags::TRANSFER_READ,
                    vk::ImageLayout::GENERAL,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    src,
                    src_range,
                ),
                image_memory_barrier(
                    vk::AccessFlags::empty(),
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    dst,
                    dst_range,
                ),
            ];
            cmdbuf.pipeline_barrier(
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &before,
            );
            cmdbuf.copy_image(
                src,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                dst,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[copy],
            );
            let after = [
                image_memory_barrier(
                    vk::AccessFlags::TRANSFER_READ,
                    vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ
                        | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE
                        | vk::AccessFlags::SHADER_READ,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    vk::ImageLayout::GENERAL,
                    src,
                    src_range,
                ),
                image_memory_barrier(
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::AccessFlags::SHADER_READ,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::ImageLayout::GENERAL,
                    dst,
                    dst_range,
                ),
            ];
            cmdbuf.pipeline_barrier(
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::ALL_GRAPHICS,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &after,
            );
        });
        self.active_depth_feedback = ActiveDepthFeedback {
            source_image: src,
            source_image_id: attachment.image_id,
            source_range: attachment.range,
            format: vk_format,
            extent,
            snapshot_index,
            valid: true,
        };
        view_handle
    }

    #[must_use]
    pub fn create_byte_addressed_shadow(
        &mut self,
        memory_allocator: &MemoryAllocator,
        slot_images: &SlotVector<Image>,
        view: &ImageView,
    ) -> ByteAddressedShadow {
        let extent = packed_byte_addressed_extent(view.size.width, view.size.height);
        let transfer = vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::TRANSFER_DST;
        let supported = view.backing_image(slot_images).filter(|image| {
            extent.is_some()
                && view.format == PixelFormat::R16_FLOAT
                && (view.r#type == ImageViewType::E2D || view.r#type == ImageViewType::Rect)
                && view.samples() == vk::SampleCountFlags::TYPE_1
                && view.range.base.level == 0
                && view.range.base.layer == 0
                && view.range.extent.layers == 1
                && view.range.extent.levels == 1
                && view.size.depth == 1
                && !view.is_rescaled()
                && !image.info.is_sparse
                && image.info.r#type == ImageType::E2D
                && !(image.flags & (ImageFlagBits::SparseLayers | ImageFlagBits::SparseTiles)).any()
                && host_mip_count(&image.info) == 1
                && image.info.resources.layers == 1
                && image.info.size == view.size
                && image.info.format == PixelFormat::R16_FLOAT
                && view.image_handle() == image.handle()
                && image.usage_flags().contains(transfer)
                && self.device.is_format_supported(
                    vk::Format::R16_SFLOAT,
                    vk::FormatFeatureFlags::TRANSFER_SRC | vk::FormatFeatureFlags::TRANSFER_DST,
                    FormatType::Optimal,
                )
                && self.device.is_format_supported(
                    vk::Format::R32_UINT,
                    vk::FormatFeatureFlags::STORAGE_IMAGE
                        | vk::FormatFeatureFlags::TRANSFER_SRC
                        | vk::FormatFeatureFlags::TRANSFER_DST,
                    FormatType::Optimal,
                )
        });
        let (Some(image), Some(extent)) = (supported, extent) else {
            // C++ throws Shader::RuntimeError, which nothing on this path catches.
            panic!("Unsupported packed R16 byte-addressed image binding");
        };
        let mut pending = PendingByteAddressedShadow {
            tick: u64::MAX,
            image: memory_allocator
                .create_image(
                    &vk::ImageCreateInfo {
                        image_type: vk::ImageType::TYPE_2D,
                        format: vk::Format::R32_UINT,
                        extent: extent_3d(extent.width, extent.height, 1),
                        mip_levels: 1,
                        array_layers: 1,
                        samples: vk::SampleCountFlags::TYPE_1,
                        tiling: vk::ImageTiling::OPTIMAL,
                        usage: vk::ImageUsageFlags::STORAGE
                            | vk::ImageUsageFlags::TRANSFER_SRC
                            | vk::ImageUsageFlags::TRANSFER_DST,
                        sharing_mode: vk::SharingMode::EXCLUSIVE,
                        initial_layout: vk::ImageLayout::UNDEFINED,
                        ..Default::default()
                    },
                    false,
                )
                .expect("CreateImage"),
            view: vkw::ImageView::default(),
            bridge: memory_allocator
                .create_buffer(
                    &vk::BufferCreateInfo {
                        size: u64::from(view.size.width) * u64::from(view.size.height) * 2,
                        usage: vk::BufferUsageFlags::TRANSFER_SRC
                            | vk::BufferUsageFlags::TRANSFER_DST,
                        sharing_mode: vk::SharingMode::EXCLUSIVE,
                        ..Default::default()
                    },
                    MemoryUsage::DeviceLocal,
                )
                .expect("CreateBuffer"),
        };
        pending.view = self
            .device
            .get_logical()
            .create_image_view(&vk::ImageViewCreateInfo {
                image: *pending.image,
                view_type: vk::ImageViewType::TYPE_2D,
                format: vk::Format::R32_UINT,
                subresource_range: subresource_range(vk::ImageAspectFlags::COLOR, 0, 1, 0, 1),
                ..Default::default()
            })
            .expect("vkCreateImageView");
        let result = ByteAddressedShadow {
            original: image.handle(),
            packed: *pending.image,
            view: *pending.view,
            bridge: *pending.bridge,
            extent,
        };
        self.pending_byte_addressed_shadows.push_back(pending);
        result
    }

    pub fn retire_byte_addressed_shadow(
        &mut self,
        scheduler: &Scheduler,
        shadow: &ByteAddressedShadow,
    ) {
        for pending in &mut self.pending_byte_addressed_shadows {
            if *pending.image == shadow.packed {
                pending.tick = scheduler.current_tick();
                return;
            }
        }
    }

    pub fn copy_byte_addressed_shadow(
        cmdbuf: vkw::CommandBuffer,
        shadow: &ByteAddressedShadow,
        unpack: bool,
    ) {
        let src = if unpack { shadow.packed } else { shadow.original };
        let dst = if unpack { shadow.original } else { shadow.packed };
        let range = subresource_range(vk::ImageAspectFlags::COLOR, 0, 1, 0, 1);
        let pre = [
            image_memory_barrier(
                vk::AccessFlags::MEMORY_WRITE,
                vk::AccessFlags::TRANSFER_READ,
                vk::ImageLayout::GENERAL,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                src,
                range,
            ),
            image_memory_barrier(
                if unpack {
                    vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE
                } else {
                    vk::AccessFlags::empty()
                },
                vk::AccessFlags::TRANSFER_WRITE,
                if unpack { vk::ImageLayout::GENERAL } else { vk::ImageLayout::UNDEFINED },
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                dst,
                range,
            ),
        ];
        let bridge_reuse = vk::BufferMemoryBarrier {
            src_access_mask: if unpack {
                vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE
            } else {
                vk::AccessFlags::empty()
            },
            dst_access_mask: vk::AccessFlags::TRANSFER_WRITE,
            src_queue_family_index: vk::QUEUE_FAMILY_IGNORED,
            dst_queue_family_index: vk::QUEUE_FAMILY_IGNORED,
            buffer: shadow.bridge,
            offset: 0,
            size: vk::WHOLE_SIZE,
            ..Default::default()
        };
        cmdbuf.pipeline_barrier(
            vk::PipelineStageFlags::ALL_COMMANDS,
            vk::PipelineStageFlags::TRANSFER,
            vk::DependencyFlags::empty(),
            &[],
            &[bridge_reuse],
            &pre,
        );
        let src_copy = vk::BufferImageCopy {
            image_subresource: subresource_layers(vk::ImageAspectFlags::COLOR, 0, 0, 1),
            image_extent: extent_3d(
                shadow.extent.width * if unpack { 1 } else { 2 },
                shadow.extent.height,
                1,
            ),
            ..Default::default()
        };
        let dst_copy = vk::BufferImageCopy {
            image_subresource: subresource_layers(vk::ImageAspectFlags::COLOR, 0, 0, 1),
            image_extent: extent_3d(
                shadow.extent.width * if unpack { 2 } else { 1 },
                shadow.extent.height,
                1,
            ),
            ..Default::default()
        };
        cmdbuf.copy_image_to_buffer(
            src,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            shadow.bridge,
            &[src_copy],
        );
        let bridge_barrier =
            memory_barrier(vk::AccessFlags::TRANSFER_WRITE, vk::AccessFlags::TRANSFER_READ);
        cmdbuf.pipeline_barrier(
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::TRANSFER,
            vk::DependencyFlags::empty(),
            &[bridge_barrier],
            &[],
            &[],
        );
        cmdbuf.copy_buffer_to_image(
            shadow.bridge,
            dst,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            &[dst_copy],
        );
        let post = [
            image_memory_barrier(
                vk::AccessFlags::TRANSFER_READ,
                vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::ImageLayout::GENERAL,
                src,
                range,
            ),
            image_memory_barrier(
                vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::GENERAL,
                dst,
                range,
            ),
        ];
        cmdbuf.pipeline_barrier(
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::ALL_COMMANDS,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &post,
        );
    }

    pub fn reinterpret_image(
        &mut self,
        scheduler: &mut Scheduler,
        memory_allocator: &MemoryAllocator,
        dst: &Image,
        src: &Image,
        copies: &[ImageCopy],
    ) {
        let copies = host_image_copies(dst, src, copies);
        if copies.is_empty() {
            return;
        }

        if ENABLE_MSAA_RESOLVE_CONSUME {
            self.invalidate_resolve_shadow(dst.handle());
        }
        let src_aspect_mask = src.aspect_mask();
        let dst_aspect_mask = dst.aspect_mask();
        // A VkBufferImageCopy region may name only one aspect (VUID-VkBufferImageCopy-aspectMask-09103). Combined
        // depth-stencil images were copied with DEPTH|STENCIL in a single region, which is undefined behaviour and loses
        // the device on NVIDIA (no VK_EXT_shader_stencil_export, so every colour <-> depth-stencil alias lands here).
        // Reinterpret through the depth aspect only.
        let copy_aspect = |mask: vk::ImageAspectFlags| {
            if mask == depth_stencil_aspect() { vk::ImageAspectFlags::DEPTH } else { mask }
        };
        let src_copy_aspect = copy_aspect(src_aspect_mask);
        let dst_copy_aspect = copy_aspect(dst_aspect_mask);

        let bpp_in = bytes_per_block(src.info.format) / default_block_width(src.info.format);
        let bpp_out = bytes_per_block(dst.info.format) / default_block_width(dst.info.format);
        let vk_in_copies: Vec<vk::BufferImageCopy> = copies
            .iter()
            .map(|copy| {
                let mut copy2 = *copy;
                // Unsigned in C++, where the block size is a u32.
                copy2.src_offset.x =
                    (bpp_out.wrapping_mul(copy.src_offset.x as u32) / bpp_in) as i32;
                copy2.extent.width = bpp_out.wrapping_mul(copy.extent.width) / bpp_in;
                make_buffer_image_copy(&copy2, true, src_copy_aspect)
            })
            .collect();
        let vk_out_copies: Vec<vk::BufferImageCopy> = copies
            .iter()
            .map(|copy| make_buffer_image_copy(copy, false, dst_copy_aspect))
            .collect();
        let img_bpp = bytes_per_block(dst.info.format);
        let mut total_size = 0usize;
        for copy in &copies {
            total_size += copy
                .extent
                .width
                .wrapping_mul(copy.extent.height)
                .wrapping_mul(copy.extent.depth)
                .wrapping_mul(img_bpp) as usize;
        }
        let copy_buffer = self.get_temporary_buffer(memory_allocator, total_size);
        let dst_image = dst.handle();
        let src_image = src.handle();
        scheduler.request_outside_render_pass_operation_context();
        scheduler.record(move |cmdbuf| {
            let mut dst_range = RangedBarrierRange::default();
            let mut src_range = RangedBarrierRange::default();
            for copy in &vk_in_copies {
                src_range.add_layers(&copy.image_subresource);
            }
            for copy in &vk_out_copies {
                dst_range.add_layers(&copy.image_subresource);
            }
            let read_barrier = memory_barrier(
                vk::AccessFlags::MEMORY_WRITE,
                vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE,
            );
            let write_barrier = memory_barrier(
                vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE,
            );
            let pre_barriers = [image_memory_barrier(
                vk::AccessFlags::SHADER_WRITE
                    | vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                    | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE
                    | vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::TRANSFER_READ,
                vk::ImageLayout::GENERAL,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                src_image,
                src_range.subresource_range(src_aspect_mask),
            )];
            let middle_in_barrier = [image_memory_barrier(
                vk::AccessFlags::empty(),
                vk::AccessFlags::empty(),
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::ImageLayout::GENERAL,
                src_image,
                src_range.subresource_range(src_aspect_mask),
            )];
            let middle_out_barrier = [image_memory_barrier(
                vk::AccessFlags::SHADER_WRITE
                    | vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                    | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE
                    | vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::ImageLayout::GENERAL,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                dst_image,
                dst_range.subresource_range(dst_aspect_mask),
            )];
            let post_barriers = [image_memory_barrier(
                vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::SHADER_READ
                    | vk::AccessFlags::SHADER_WRITE
                    | vk::AccessFlags::COLOR_ATTACHMENT_READ
                    | vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                    | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ
                    | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE
                    | vk::AccessFlags::TRANSFER_READ
                    | vk::AccessFlags::TRANSFER_WRITE,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::GENERAL,
                dst_image,
                dst_range.subresource_range(dst_aspect_mask),
            )];
            cmdbuf.pipeline_barrier(
                PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &pre_barriers,
            );

            cmdbuf.copy_image_to_buffer(
                src_image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                copy_buffer,
                &vk_in_copies,
            );
            cmdbuf.pipeline_barrier(
                vk::PipelineStageFlags::TRANSFER,
                PIPELINE_STAGE_GRAPHICS_COMPUTE,
                vk::DependencyFlags::empty(),
                &[write_barrier],
                &[],
                &middle_in_barrier,
            );

            cmdbuf.pipeline_barrier(
                PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[read_barrier],
                &[],
                &middle_out_barrier,
            );
            // middle_out_barrier moved dst to TRANSFER_DST_OPTIMAL; naming GENERAL here mismatched the actual layout
            // (VUID-vkCmdCopyBufferToImage-dstImageLayout-00180).
            cmdbuf.copy_buffer_to_image(
                copy_buffer,
                dst_image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &vk_out_copies,
            );
            cmdbuf.pipeline_barrier(
                vk::PipelineStageFlags::TRANSFER,
                PIPELINE_STAGE_GRAPHICS_COMPUTE,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &post_barriers,
            );
        });
    }

    #[allow(clippy::too_many_arguments)]
    pub fn blit_image(
        &mut self,
        scheduler: &mut Scheduler,
        state_tracker: &mut StateTracker,
        blit_image_helper: &mut BlitImageHelper,
        dst_framebuffer: &Framebuffer,
        dst: &ImageView,
        src: &ImageView,
        dst_region: &Region2D,
        src_region: &Region2D,
        filter: fermi_2d::Filter,
        operation: fermi_2d::Operation,
    ) {
        let aspect_mask = image_aspect_mask(src.format);
        let is_dst_msaa = dst.samples() != vk::SampleCountFlags::TYPE_1;
        let is_src_msaa = src.samples() != vk::SampleCountFlags::TYPE_1;
        if aspect_mask != image_aspect_mask(dst.format) {
            log_error!("Incompatible blit from format {:?} to {:?}", src.format, dst.format);
            return;
        }
        if aspect_mask == vk::ImageAspectFlags::COLOR && !is_src_msaa && !is_dst_msaa {
            blit_image_helper.blit_color(
                scheduler,
                state_tracker,
                dst_framebuffer,
                src,
                dst_region,
                src_region,
                filter,
                operation,
            );
            return;
        }
        debug_assert!(src.format == dst.format);
        if is_src_msaa && !is_dst_msaa && aspect_mask.intersects(depth_stencil_aspect()) {
            if !aspect_mask.contains(vk::ImageAspectFlags::DEPTH) {
                log_error!("Stencil-only MSAA resolve is not supported");
                return;
            }
            blit_image_helper.resolve_depth_stencil(
                scheduler,
                state_tracker,
                dst_framebuffer,
                src,
                dst_region,
                src_region,
            );
            return;
        }
        if aspect_mask == depth_stencil_aspect() {
            let can_blit_depth_stencil = match src.format {
                PixelFormat::D24_UNORM_S8_UINT | PixelFormat::S8_UINT_D24_UNORM => {
                    self.device.is_blit_depth24_stencil8_supported()
                }
                PixelFormat::D32_FLOAT_S8_UINT => self.device.is_blit_depth32_stencil8_supported(),
                _ => unreachable!(),
            };
            // Use shader-based depth/stencil blits if hardware doesn't support the format
            // Note: MSAA resolves (MSAA->single) use vkCmdResolveImage which works fine
            if !can_blit_depth_stencil {
                if is_src_msaa || is_dst_msaa {
                    log_error!("Unimplemented: depth stencil blit with MSAA");
                }
                blit_image_helper.blit_depth_stencil(
                    scheduler,
                    state_tracker,
                    dst_framebuffer,
                    src,
                    dst_region,
                    src_region,
                    filter,
                    operation,
                );
                return;
            }
        }
        debug_assert!(!(is_dst_msaa && !is_src_msaa));
        debug_assert!(operation == fermi_2d::Operation::SrcCopy);

        let is_msaa_to_msaa = is_src_msaa && is_dst_msaa;
        if is_msaa_to_msaa && aspect_mask == vk::ImageAspectFlags::COLOR {
            blit_image_helper.blit_color_msaa(
                scheduler,
                state_tracker,
                dst_framebuffer,
                src,
                dst_region,
                src_region,
            );
            return;
        }
        if is_msaa_to_msaa {
            blit_image_helper.blit_depth_stencil_msaa(
                scheduler,
                state_tracker,
                dst_framebuffer,
                src,
                dst_region,
                src_region,
            );
            return;
        }

        let is_resolve = is_src_msaa && !is_dst_msaa;
        if is_resolve && !have_same_extent(dst_region, src_region) {
            blit_image_helper.blit_color_msaa(
                scheduler,
                state_tracker,
                dst_framebuffer,
                src,
                dst_region,
                src_region,
            );
            return;
        }

        let dst_image = dst.image_handle();
        let src_image = src.image_handle();
        let dst_layers = make_subresource_layers(dst);
        let src_layers = make_subresource_layers(src);
        let dst_region = *dst_region;
        let src_region = *src_region;
        // A blit inside one image (a mip chain, say) keeps it in GENERAL: moving the whole image to TRANSFER_DST_OPTIMAL
        // would leave the source levels in another layout than the blit reads.
        let dst_layout = if src_image == dst_image {
            vk::ImageLayout::GENERAL
        } else {
            vk::ImageLayout::TRANSFER_DST_OPTIMAL
        };
        scheduler.request_outside_render_pass_operation_context();
        scheduler.record(move |cmdbuf| {
            let whole = subresource_range(
                aspect_mask,
                0,
                vk::REMAINING_MIP_LEVELS,
                0,
                vk::REMAINING_ARRAY_LAYERS,
            );
            let read_barriers = [
                image_memory_barrier(
                    vk::AccessFlags::SHADER_WRITE
                        | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE
                        | vk::AccessFlags::TRANSFER_WRITE,
                    vk::AccessFlags::TRANSFER_READ,
                    vk::ImageLayout::GENERAL,
                    vk::ImageLayout::GENERAL,
                    src_image,
                    whole,
                ),
                image_memory_barrier(
                    vk::AccessFlags::SHADER_WRITE
                        | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE
                        | vk::AccessFlags::TRANSFER_WRITE,
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::ImageLayout::GENERAL,
                    dst_layout,
                    dst_image,
                    whole,
                ),
            ];
            let write_barrier = image_memory_barrier(
                vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::SHADER_READ
                    | vk::AccessFlags::SHADER_WRITE
                    | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ
                    | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE
                    | vk::AccessFlags::TRANSFER_READ
                    | vk::AccessFlags::TRANSFER_WRITE,
                dst_layout,
                vk::ImageLayout::GENERAL,
                dst_image,
                whole,
            );
            cmdbuf.pipeline_barrier(
                PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &read_barriers,
            );
            if is_resolve {
                cmdbuf.resolve_image(
                    src_image,
                    vk::ImageLayout::GENERAL,
                    dst_image,
                    dst_layout,
                    &[make_image_resolve(&dst_region, &src_region, dst_layers, src_layers)],
                );
            } else {
                let is_linear = filter == fermi_2d::Filter::Bilinear;
                let vk_filter = if is_linear { vk::Filter::LINEAR } else { vk::Filter::NEAREST };
                cmdbuf.blit_image(
                    src_image,
                    vk::ImageLayout::GENERAL,
                    dst_image,
                    dst_layout,
                    &[make_image_blit(&dst_region, &src_region, dst_layers, src_layers)],
                    vk_filter,
                );
            }
            cmdbuf.pipeline_barrier(
                vk::PipelineStageFlags::TRANSFER,
                PIPELINE_STAGE_GRAPHICS_COMPUTE,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[write_barrier],
            );
        });
    }

    pub fn convert_image(
        &mut self,
        scheduler: &mut Scheduler,
        state_tracker: &mut StateTracker,
        blit_image_helper: &mut BlitImageHelper,
        dst: &Framebuffer,
        dst_view: &ImageView,
        src_view: &ImageView,
    ) {
        if dst.render_pass() == vk::RenderPass::null() {
            return;
        }

        let src_format = src_view.format;
        match dst_view.format {
            PixelFormat::R16_UNORM => {
                if src_format == PixelFormat::D16_UNORM {
                    return blit_image_helper.convert_d16_to_r16(
                        scheduler,
                        state_tracker,
                        dst,
                        src_view,
                    );
                }
            }
            PixelFormat::A8B8G8R8_SRGB
            | PixelFormat::B8G8R8A8_SRGB
            | PixelFormat::B8G8R8A8_UNORM => {
                if src_format == PixelFormat::D32_FLOAT {
                    return blit_image_helper.convert_d32f_to_abgr8(
                        scheduler,
                        state_tracker,
                        dst,
                        src_view,
                    );
                }
            }
            PixelFormat::A8B8G8R8_UNORM => {
                if src_format == PixelFormat::X8_D24_UNORM {
                    return blit_image_helper.convert_x8d24_to_abgr8(
                        scheduler,
                        state_tracker,
                        dst,
                        src_view,
                    );
                }
                if src_format == PixelFormat::S8_UINT_D24_UNORM {
                    return blit_image_helper.convert_d24s8_to_abgr8(
                        scheduler,
                        state_tracker,
                        dst,
                        src_view,
                    );
                }
                if src_format == PixelFormat::D24_UNORM_S8_UINT {
                    return blit_image_helper.convert_s8d24_to_abgr8(
                        scheduler,
                        state_tracker,
                        dst,
                        src_view,
                    );
                }
                if src_format == PixelFormat::D32_FLOAT {
                    return blit_image_helper.convert_d32f_to_abgr8(
                        scheduler,
                        state_tracker,
                        dst,
                        src_view,
                    );
                }
            }
            PixelFormat::R32_FLOAT => {
                if src_format == PixelFormat::D32_FLOAT {
                    return blit_image_helper.convert_d32_to_r32(
                        scheduler,
                        state_tracker,
                        dst,
                        src_view,
                    );
                }
            }
            PixelFormat::D16_UNORM => {
                if src_format == PixelFormat::R16_UNORM {
                    return blit_image_helper.convert_r16_to_d16(
                        scheduler,
                        state_tracker,
                        dst,
                        src_view,
                    );
                }
            }
            PixelFormat::X8_D24_UNORM => {
                if src_format == PixelFormat::A8B8G8R8_UNORM {
                    return blit_image_helper.convert_abgr8_to_x8d24(
                        scheduler,
                        state_tracker,
                        dst,
                        src_view,
                    );
                }
            }
            PixelFormat::S8_UINT_D24_UNORM => {
                if src_format == PixelFormat::A8B8G8R8_UNORM
                    || src_format == PixelFormat::B8G8R8A8_UNORM
                {
                    return blit_image_helper.convert_abgr8_to_d24s8(
                        scheduler,
                        state_tracker,
                        dst,
                        src_view,
                    );
                }
            }
            PixelFormat::D32_FLOAT => {
                if src_format == PixelFormat::A8B8G8R8_UNORM
                    || src_format == PixelFormat::B8G8R8A8_UNORM
                    || src_format == PixelFormat::A8B8G8R8_SRGB
                    || src_format == PixelFormat::B8G8R8A8_SRGB
                {
                    return blit_image_helper.convert_abgr8_to_d32f(
                        scheduler,
                        state_tracker,
                        dst,
                        src_view,
                    );
                }
                if src_format == PixelFormat::R32_FLOAT {
                    return blit_image_helper.convert_r32_to_d32(
                        scheduler,
                        state_tracker,
                        dst,
                        src_view,
                    );
                }
            }
            PixelFormat::D24_UNORM_S8_UINT => {
                if src_format == PixelFormat::A8B8G8R8_UNORM
                    || src_format == PixelFormat::B8G8R8A8_UNORM
                    || src_format == PixelFormat::A8B8G8R8_SRGB
                    || src_format == PixelFormat::B8G8R8A8_SRGB
                {
                    return blit_image_helper.convert_abgr8_to_d24s8(
                        scheduler,
                        state_tracker,
                        dst,
                        src_view,
                    );
                }
            }
            _ => {}
        }

        if src_format == PixelFormat::D32_FLOAT
            && get_format_type(dst_view.format) == SurfaceType::ColorTexture
            && (dst_view.format == PixelFormat::B5G6R5_UNORM || settings::values.fix_bloom_effects)
        {
            let region = Region2D {
                start: Offset2D { x: 0, y: 0 },
                end: Offset2D {
                    x: dst.render_area().width as i32,
                    y: dst.render_area().height as i32,
                },
            };
            blit_image_helper.blit_color(
                scheduler,
                state_tracker,
                dst,
                src_view,
                &region,
                &region,
                fermi_2d::Filter::Point,
                fermi_2d::Operation::SrcCopy,
            );
        }

        // C++ logs an unimplemented conversion here, at debug level only.
    }

    #[must_use]
    pub fn get_supported_format(
        &self,
        requested_format: vk::Format,
        required_features: vk::FormatFeatureFlags,
    ) -> vk::Format {
        if requested_format == vk::Format::A8B8G8R8_SRGB_PACK32
            && required_features.intersects(vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT)
        {
            // Force valid depth format when sRGB requested in depth context
            return vk::Format::D24_UNORM_S8_UINT;
        }
        requested_format
    }

    // Helper functions for format compatibility checks
    #[must_use]
    pub fn is_format_ditherable(&self, format: PixelFormat) -> bool {
        matches!(
            format,
            PixelFormat::B8G8R8A8_UNORM
                | PixelFormat::A8B8G8R8_UNORM
                | PixelFormat::B8G8R8A8_SRGB
                | PixelFormat::A8B8G8R8_SRGB
        )
    }

    #[must_use]
    pub fn is_format_scalable(&self, format: PixelFormat) -> bool {
        matches!(
            format,
            PixelFormat::B8G8R8A8_UNORM
                | PixelFormat::A8B8G8R8_UNORM
                | PixelFormat::R16G16B16A16_FLOAT
                | PixelFormat::R32G32B32A32_FLOAT
        )
    }

    pub fn copy_image(
        &mut self,
        scheduler: &mut Scheduler,
        memory_allocator: &MemoryAllocator,
        dst: &Image,
        src: &Image,
        copies: &[ImageCopy],
    ) {
        if ((src.flags | dst.flags) & ImageFlagBits::CompactLayers).any()
            && src.info.format != dst.info.format
        {
            return;
        }
        let copies = host_image_copies(dst, src, copies);
        if copies.is_empty() {
            return;
        }

        if ENABLE_MSAA_RESOLVE_CONSUME {
            self.invalidate_resolve_shadow(dst.handle());
        }
        // As per the size-compatible formats section of vulkan, copy manually via reinterpret_image these images that
        // aren't size-compatible
        if bytes_per_block(src.info.format) != bytes_per_block(dst.info.format) {
            // On Windows, linear images cause device loss when used in image copies.
            if cfg!(windows)
                && (src.info.r#type == ImageType::Linear || dst.info.r#type == ImageType::Linear)
            {
                return;
            }
            let one_copy = ImageCopy {
                src_offset: Offset3D { x: 0, y: 0, z: 0 },
                dst_offset: Offset3D { x: 0, y: 0, z: 0 },
                extent: dst.info.size,
                ..Default::default()
            };
            return self.reinterpret_image(scheduler, memory_allocator, dst, src, &[one_copy]);
        }
        let aspect_mask = dst.aspect_mask();
        debug_assert!(aspect_mask == src.aspect_mask());

        enum ImageCopies {
            One(vk::ImageCopy),
            Many(Vec<vk::ImageCopy>),
        }
        impl ImageCopies {
            fn as_slice(&self) -> &[vk::ImageCopy] {
                match self {
                    Self::One(copy) => std::slice::from_ref(copy),
                    Self::Many(copies) => copies,
                }
            }
        }
        let vk_copies = if copies.len() == 1 {
            ImageCopies::One(make_image_copy(&copies[0], aspect_mask))
        } else {
            ImageCopies::Many(
                copies.iter().map(|copy| make_image_copy(copy, aspect_mask)).collect(),
            )
        };
        let dst_image = dst.handle();
        let src_image = src.handle();
        scheduler.request_outside_render_pass_operation_context();
        scheduler.record(move |cmdbuf| {
            let vk_copies = vk_copies.as_slice();
            let mut dst_range = RangedBarrierRange::default();
            let mut src_range = RangedBarrierRange::default();
            for copy in vk_copies {
                dst_range.add_layers(&copy.dst_subresource);
                src_range.add_layers(&copy.src_subresource);
            }
            let written = vk::AccessFlags::SHADER_WRITE
                | vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE
                | vk::AccessFlags::TRANSFER_WRITE;
            let pre_barriers = [
                image_memory_barrier(
                    written,
                    vk::AccessFlags::TRANSFER_READ,
                    vk::ImageLayout::GENERAL,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    src_image,
                    src_range.subresource_range(aspect_mask),
                ),
                image_memory_barrier(
                    written,
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::ImageLayout::GENERAL,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    dst_image,
                    dst_range.subresource_range(aspect_mask),
                ),
            ];
            let post_barriers = [
                image_memory_barrier(
                    vk::AccessFlags::empty(),
                    vk::AccessFlags::empty(),
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    vk::ImageLayout::GENERAL,
                    src_image,
                    src_range.subresource_range(aspect_mask),
                ),
                image_memory_barrier(
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::AccessFlags::SHADER_READ
                        | vk::AccessFlags::SHADER_WRITE
                        | vk::AccessFlags::COLOR_ATTACHMENT_READ
                        | vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                        | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ
                        | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE
                        | vk::AccessFlags::TRANSFER_READ
                        | vk::AccessFlags::TRANSFER_WRITE,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::ImageLayout::GENERAL,
                    dst_image,
                    dst_range.subresource_range(aspect_mask),
                ),
            ];
            let stages = vk::PipelineStageFlags::LATE_FRAGMENT_TESTS
                | vk::PipelineStageFlags::COMPUTE_SHADER
                | vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                | vk::PipelineStageFlags::TRANSFER;
            cmdbuf.pipeline_barrier(
                stages,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &pre_barriers,
            );
            cmdbuf.copy_image(
                src_image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                dst_image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk_copies,
            );
            cmdbuf.pipeline_barrier(
                vk::PipelineStageFlags::TRANSFER,
                stages,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &post_barriers,
            );
        });
    }

    #[allow(clippy::too_many_arguments)]
    pub fn copy_image_msaa(
        &mut self,
        scheduler: &mut Scheduler,
        state_tracker: &mut StateTracker,
        blit_image_helper: &mut BlitImageHelper,
        render_pass_cache: &mut RenderPassCache,
        dst: &Image,
        src: &Image,
        copies: &[ImageCopy],
    ) {
        let copies = host_image_copies(dst, src, copies);
        if copies.is_empty() {
            return;
        }

        let msaa_to_non_msaa = src.info.num_samples > 1 && dst.info.num_samples == 1;
        let num_samples =
            if msaa_to_non_msaa { src.info.num_samples } else { dst.info.num_samples };
        if ENABLE_MSAA_RESOLVE_CONSUME
            && msaa_to_non_msaa
            && copies.len() == 1
            && src.info.format == dst.info.format
        {
            let copy = &copies[0];
            let valid = self.get_valid_resolve_shadow(src.handle()).filter(|shadow| {
                shadow.aspect_mask == dst.aspect_mask()
                    && copy.src_offset.x == 0
                    && copy.src_offset.y == 0
                    && copy.src_subresource.base_level == 0
                    && copy.extent.width <= shadow.extent.width
                    && copy.extent.height <= shadow.extent.height
                    && (copy.src_subresource.base_layer + copy.src_subresource.num_layers) as u32
                        <= shadow.layers
            });
            if let Some(shadow) = valid {
                let aspect_mask = shadow.aspect_mask;
                let mut attachment_stage = vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT;
                let mut attachment_write = vk::AccessFlags::COLOR_ATTACHMENT_WRITE;
                let mut attachment_read_write = vk::AccessFlags::COLOR_ATTACHMENT_READ
                    | vk::AccessFlags::COLOR_ATTACHMENT_WRITE;
                if aspect_mask.intersects(depth_stencil_aspect()) {
                    attachment_stage = vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
                        | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS;
                    attachment_write = vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE;
                    attachment_read_write = vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ
                        | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE;
                }
                let shadow_image = *shadow.image;
                let dst_image = dst.handle();
                let region = vk::ImageCopy {
                    src_subresource: subresource_layers(
                        aspect_mask,
                        0,
                        copy.src_subresource.base_layer as u32,
                        copy.src_subresource.num_layers as u32,
                    ),
                    src_offset: vk::Offset3D { x: 0, y: 0, z: 0 },
                    dst_subresource: subresource_layers(
                        aspect_mask,
                        copy.dst_subresource.base_level as u32,
                        copy.dst_subresource.base_layer as u32,
                        copy.dst_subresource.num_layers as u32,
                    ),
                    dst_offset: make_offset_3d(copy.dst_offset),
                    extent: extent_3d(copy.extent.width, copy.extent.height, 1),
                };
                scheduler.request_outside_render_pass_operation_context();
                scheduler.record(move |cmdbuf| {
                    let whole = subresource_range(
                        aspect_mask,
                        0,
                        vk::REMAINING_MIP_LEVELS,
                        0,
                        vk::REMAINING_ARRAY_LAYERS,
                    );
                    let pre_barriers = [
                        image_memory_barrier(
                            attachment_write,
                            vk::AccessFlags::TRANSFER_READ,
                            vk::ImageLayout::GENERAL,
                            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                            shadow_image,
                            whole,
                        ),
                        image_memory_barrier(
                            vk::AccessFlags::SHADER_WRITE
                                | attachment_write
                                | vk::AccessFlags::TRANSFER_WRITE,
                            vk::AccessFlags::TRANSFER_WRITE,
                            vk::ImageLayout::GENERAL,
                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            dst_image,
                            whole,
                        ),
                    ];
                    let post_barriers = [
                        image_memory_barrier(
                            vk::AccessFlags::empty(),
                            vk::AccessFlags::empty(),
                            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                            vk::ImageLayout::GENERAL,
                            shadow_image,
                            whole,
                        ),
                        image_memory_barrier(
                            vk::AccessFlags::TRANSFER_WRITE,
                            vk::AccessFlags::SHADER_READ
                                | attachment_read_write
                                | vk::AccessFlags::TRANSFER_READ
                                | vk::AccessFlags::TRANSFER_WRITE,
                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            vk::ImageLayout::GENERAL,
                            dst_image,
                            whole,
                        ),
                    ];
                    cmdbuf.pipeline_barrier(
                        attachment_stage | vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        &pre_barriers,
                    );
                    cmdbuf.copy_image(
                        shadow_image,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        dst_image,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &[region],
                    );
                    cmdbuf.pipeline_barrier(
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::ALL_COMMANDS,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        &post_barriers,
                    );
                });
                return;
            }
        }
        let dst_aspect_mask = dst.aspect_mask();
        if dst_aspect_mask.contains(vk::ImageAspectFlags::DEPTH) {
            let copies_stencil = dst_aspect_mask.contains(vk::ImageAspectFlags::STENCIL)
                && self.device.is_ext_shader_stencil_export_supported();
            blit_image_helper.copy_msaa_depth(
                scheduler,
                state_tracker,
                render_pass_cache,
                dst.handle(),
                dst.info.format,
                src.handle(),
                src.info.format,
                num_samples,
                &copies,
                copies_stencil,
                msaa_to_non_msaa,
            );
            return;
        }
        if !dst_aspect_mask.contains(vk::ImageAspectFlags::COLOR) {
            log_error!("Copying images with different samples is not supported.");
            return;
        }
        blit_image_helper.copy_msaa(
            scheduler,
            state_tracker,
            render_pass_cache,
            dst.handle(),
            dst.info.format,
            src.handle(),
            src.info.format,
            num_samples,
            &copies,
            msaa_to_non_msaa,
        );
    }

    #[must_use]
    pub fn get_device_local_memory(&self) -> u64 {
        self.device.get_device_local_memory()
    }

    /// NX2EMU_IMAGE_POOL: the bytes of the destroyed host images kept for reuse.
    #[must_use]
    pub fn pooled_image_bytes(&self) -> u64 {
        if !image_pool_enabled() {
            return 0;
        }
        get_image_pool().retained_bytes()
    }

    /// The most bytes the pool keeps (NX2EMU_IMAGE_POOL_MIB, when set, wins).
    pub fn set_image_pool_cap(&self, cap_bytes: u64) {
        if image_pool_enabled() {
            get_image_pool().set_cap(cap_bytes);
        }
    }

    /// Drops the oldest images of the pool until at most `target_bytes` are kept (the texture cache does when it needs
    /// the memory).
    pub fn trim_image_pool(&self, target_bytes: u64) {
        if image_pool_enabled() {
            get_image_pool().trim(target_bytes);
        }
    }

    #[must_use]
    pub fn get_device_memory_usage(&self) -> u64 {
        self.device.get_device_memory_usage()
    }

    /// GPU progress: the texture cache frees a deleted image once the GPU is past its last use.
    #[must_use]
    pub fn current_tick(&self, scheduler: &Scheduler) -> u64 {
        scheduler.current_tick()
    }

    #[must_use]
    pub fn is_free(&self, scheduler: &Scheduler, tick: u64) -> bool {
        scheduler.is_free(tick)
    }

    #[must_use]
    pub fn get_device_memory_budget(&self) -> u64 {
        self.device.get_device_memory_budget()
    }

    #[must_use]
    pub fn get_device_heap_memory_budget(&self) -> u64 {
        self.device.get_device_heap_memory_budget()
    }

    #[must_use]
    pub fn caps_device_memory_budget(&self) -> bool {
        self.device.caps_device_memory_budget()
    }

    #[must_use]
    pub fn get_device_memory_slack(&self) -> u64 {
        self.device.get_device_memory_slack()
    }

    /// The largest width and height a scaled image may take: the device's 2D image and framebuffer limits (16384 on AMD).
    #[must_use]
    pub fn get_max_scaled_extent(&self) -> u32 {
        self.device
            .get_max_image_dimension_2d()
            .min(self.device.get_max_framebuffer_width())
            .min(self.device.get_max_framebuffer_height())
    }

    #[must_use]
    pub fn can_download_msaa(&self, info: &ImageInfo) -> bool {
        can_download_msaa(&self.device, info)
    }

    #[must_use]
    pub fn can_report_memory_usage(&self) -> bool {
        self.device.can_report_memory_usage()
    }

    pub fn log_memory_statistics(&self) {
        vulkan_memory_allocator::log_memory_statistics(&self.device);
    }

    /// NX2EMU_MEM_TRACE: staging buffers, then the process, DXGI and VMA (`log_memory_trace`).
    pub fn log_memory_trace(&self, staging_buffer_pool: &mut StagingBufferPool) {
        log_info!(
            "Memory trace: staging upload {} MiB, download {} MiB, device {} MiB",
            staging_buffer_pool.cached_bytes(MemoryUsage::Upload) >> 20,
            staging_buffer_pool.cached_bytes(MemoryUsage::Download) >> 20,
            staging_buffer_pool.cached_bytes(MemoryUsage::DeviceLocal) >> 20
        );
        vulkan_memory_allocator::log_memory_trace(&self.device);
    }

    /// True when ASTC is re-compressed to BC3 and opaque images may use BC1 instead.
    #[must_use]
    pub fn use_opaque_astc_format(&self) -> bool {
        // NX2EMU_ASTC_BC1=0 keeps every re-compressed ASTC image in BC3.
        static ENABLED: OnceLock<bool> = OnceLock::new();
        let enabled =
            *ENABLED.get_or_init(|| !getenv("NX2EMU_ASTC_BC1").is_some_and(|v| v.starts_with('0')));
        enabled
            && !self.device.is_optimal_astc_supported()
            && settings::get_astc_recompression() == AstcRecompression::Bc3
    }

    pub fn flush_deferred_clear(&self, scheduler: &mut Scheduler) {
        scheduler.flush_deferred_clear();
    }

    #[must_use]
    pub fn acquire_msaa_scratch_image(
        &mut self,
        scheduler: &Scheduler,
        memory_allocator: &MemoryAllocator,
        image_ci: &vk::ImageCreateInfo<'_>,
    ) -> vk::Image {
        let key = MsaaScratchKey {
            format: image_ci.format,
            r#type: image_ci.image_type,
            width: image_ci.extent.width,
            height: image_ci.extent.height,
            depth: image_ci.extent.depth,
            levels: image_ci.mip_levels,
            layers: image_ci.array_layers,
            usage: image_ci.usage,
            flags: image_ci.flags,
        };
        for scratch in &mut self.msaa_scratch_images {
            if scratch.key != key || !scheduler.is_free(scratch.tick) {
                continue;
            }
            scratch.tick = u64::MAX;
            scratch.unused_frames = 0;
            return *scratch.image;
        }
        let scratch = MsaaScratchImage {
            key,
            image: memory_allocator.create_image(image_ci, false).expect("CreateImage"),
            tick: u64::MAX,
            unused_frames: 0,
        };
        let handle = *scratch.image;
        self.msaa_scratch_images.push(scratch);
        handle
    }

    pub fn release_msaa_scratch_image(&mut self, scheduler: &Scheduler, image: vk::Image) {
        for scratch in &mut self.msaa_scratch_images {
            if *scratch.image == image {
                scratch.tick = scheduler.current_tick();
                return;
            }
        }
    }

    /// Game-agnostic counterpart (upstream reference)'s `AllowDepthImageReuse` (`depth_image_reuse.h:14`).
    #[must_use]
    pub fn depth_image_reuse_enabled(&self) -> bool {
        crate::texture_cache::depth_image_reuse::allow_depth_image_reuse(
            self.device.get_driver_id() == vk::DriverId::MESA_RADV,
            self.can_report_memory_usage(),
        )
    }

    pub fn prepare_depth_image_retirement(&self, under_pressure: bool) -> bool {
        let clear_pool = under_pressure || get_process_commit_room().is_some_and(|room| room < GIB);
        // Dropped after the lock.
        let _evicted;
        {
            let mut pools = self.transient_pools();
            let Some(depth_image_pool) = pools.depth_image_pool.as_mut() else {
                return false;
            };
            if !self.depth_image_reuse_enabled() {
                return false;
            }
            if clear_pool {
                _evicted = depth_image_pool.take_entries();
                return false;
            }
        }
        true
    }

    pub fn retire_depth_image(&mut self, scheduler: &Scheduler, image: &mut Image) {
        let pools = Arc::clone(&self.transient_pools);
        let mut pools = pools.lock().expect("transient_pool_mutex");
        if let Some(pool) = pools.depth_image_pool.as_mut() {
            image.recycle_depth_image(self, scheduler, pool);
        }
    }

    #[must_use]
    pub fn acquire_depth_image(&self, info: &ImageInfo) -> vkw::Image {
        if !self.depth_image_reuse_enabled() {
            return vkw::Image::default();
        }
        if let Some(key) = depth_image_key(info) {
            if let Some(pool) = self.transient_pools().depth_image_pool.as_mut() {
                return pool.acquire(key).unwrap_or_default();
            }
        }
        vkw::Image::default()
    }

    #[must_use]
    pub fn transient_image_reuse_enabled(&self) -> bool {
        if image_pool_enabled() {
            return false;
        }
        self.transient_pools().transient_image_pool.is_some()
    }

    #[must_use]
    pub fn transient_image_pool_bytes(&self) -> u64 {
        let pools = self.transient_pools();
        let mut bytes = 0;
        if let Some(pool) = &pools.transient_image_pool {
            bytes += pool.bytes();
        }
        if let Some(pool) = &pools.depth_image_pool {
            bytes += pool.bytes();
        }
        bytes
    }

    pub fn reclaim_transient_images(&self) -> bool {
        reclaim_transient_images(&self.transient_pools)
    }

    /// Cached per-VkFormat optimal tiling bits: bit 0 = depth compare, bit 1 = minmax filter.
    #[must_use]
    pub fn get_format_view_caps(&mut self, vk_format: vk::Format) -> u8 {
        if let Some(&caps) = self.format_view_caps.get(&vk_format) {
            return caps;
        }
        let mut caps = 0;
        if self.device.api_version() >= vk::API_VERSION_1_3 {
            let properties3 = self.device.get_physical().get_format_properties3(vk_format);
            if properties3
                .optimal_tiling_features
                .contains(vk::FormatFeatureFlags2::SAMPLED_IMAGE_DEPTH_COMPARISON)
            {
                caps |= 1;
            }
            if properties3
                .optimal_tiling_features
                .contains(vk::FormatFeatureFlags2::SAMPLED_IMAGE_FILTER_MINMAX)
            {
                caps |= 2;
            }
        } else {
            caps |= 1;
            if self
                .device
                .get_physical()
                .get_format_properties(vk_format)
                .optimal_tiling_features
                .contains(vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_MINMAX)
            {
                caps |= 2;
            }
        }
        self.format_view_caps.insert(vk_format, caps);
        caps
    }

    pub fn prepare_transient_image_retirement(
        &self,
        hard_pressure: bool,
        soft_pressure: bool,
        headroom_bytes: u64,
    ) -> bool {
        // Dropped after the lock.
        let _evicted;
        {
            let mut guard = self.transient_pools();
            let pools = &mut *guard;
            let Some(transient_image_pool) = pools.transient_image_pool.as_mut() else {
                return false;
            };
            if hard_pressure || pools.transient_image_commit_low {
                _evicted = transient_image_pool.take_entries();
                pools.transient_pool_soft_capped = false;
                return false;
            }
            if soft_pressure {
                let min_bytes: u64 = if self.resolution.active { 96 * MIB } else { 64 * MIB };
                let target_bytes =
                    pools.transient_pool_normal_bytes.min(min_bytes.max(headroom_bytes / 2));
                let target_images = if self.resolution.active { 192 } else { 128 };
                let target_age = if self.resolution.active { 24 } else { 20 };
                if !pools.transient_pool_soft_capped
                    || pools.transient_pool_configured_bytes != target_bytes
                    || pools.transient_pool_configured_images != target_images
                    || pools.transient_pool_configured_age != target_age
                {
                    pools.transient_pool_soft_capped = true;
                    pools.transient_pool_configured_bytes = target_bytes;
                    pools.transient_pool_configured_images = target_images;
                    pools.transient_pool_configured_age = target_age;
                    transient_image_pool.configure(target_bytes, target_images, target_age);
                }
                return true;
            }
            if pools.transient_pool_soft_capped
                || pools.transient_pool_configured_bytes != pools.transient_pool_normal_bytes
                || pools.transient_pool_configured_images != pools.transient_pool_normal_images
                || pools.transient_pool_configured_age != pools.transient_pool_normal_age
            {
                pools.transient_pool_soft_capped = false;
                pools.transient_pool_configured_bytes = pools.transient_pool_normal_bytes;
                pools.transient_pool_configured_images = pools.transient_pool_normal_images;
                pools.transient_pool_configured_age = pools.transient_pool_normal_age;
                transient_image_pool.configure(
                    pools.transient_pool_normal_bytes,
                    pools.transient_pool_normal_images,
                    pools.transient_pool_normal_age,
                );
            }
        }
        true
    }

    pub fn retire_transient_images(&mut self, scheduler: &Scheduler, image: &mut Image) {
        let pools = Arc::clone(&self.transient_pools);
        let mut pools = pools.lock().expect("transient_pool_mutex");
        if let Some(pool) = pools.transient_image_pool.as_mut() {
            image.recycle_transient_images(self, scheduler, pool);
        }
    }

    #[must_use]
    pub fn acquire_transient_image(&self, key: &TransientImageReuseKey) -> vkw::Image {
        if !key.is_valid() {
            return vkw::Image::default();
        }
        if let Some(pool) = self.transient_pools().transient_image_pool.as_mut() {
            return pool.acquire(key).unwrap_or_default();
        }
        vkw::Image::default()
    }

    pub fn tick_frame(&mut self, scheduler: &Scheduler) {
        if image_pool_enabled() {
            get_image_pool().maintain();
        }
        {
            // Dropped after the lock.
            let mut _evicted_depth = None;
            let mut _evicted_transient = None;
            let depth_enabled = self.depth_image_reuse_enabled();
            let image_pool_enabled = image_pool_enabled();
            let mut guard = self.transient_pools();
            let pools = &mut *guard;
            let check_transient =
                !pools.transient_image_reuse_checked || pools.transient_image_pool_frames % 60 == 0;
            let budget = if check_transient && self.can_report_memory_usage() {
                self.get_device_memory_budget()
            } else {
                0
            };
            let commit_room = if check_transient { get_process_commit_room() } else { None };
            if depth_enabled {
                let pool = pools.depth_image_pool.get_or_insert_with(|| {
                    pools.depth_image_pool_frames = 0;
                    DepthImageReusePool::default()
                });
                pool.tick();
            } else if let Some(mut pool) = pools.depth_image_pool.take() {
                _evicted_depth = Some(pool.take_entries());
            }
            if check_transient {
                pools.transient_image_reuse_checked = true;
                pools.transient_image_commit_low = commit_room.is_some_and(|room| room < GIB);
                pools.transient_image_reuse_allowed = budget >= 5500 * MIB && !image_pool_enabled;
                if pools.transient_image_reuse_allowed {
                    if pools.transient_image_pool.is_none() {
                        pools.transient_image_pool = Some(TransientImageReusePool::default());
                        pools.transient_image_pool_frames = 0;
                    }
                    if budget >= 16000 * MIB {
                        pools.transient_pool_normal_bytes = 1024 * MIB;
                        pools.transient_pool_normal_images = 512;
                        pools.transient_pool_normal_age = 120;
                    } else if budget >= 9000 * MIB {
                        pools.transient_pool_normal_bytes = 512 * MIB;
                        pools.transient_pool_normal_images = 384;
                        pools.transient_pool_normal_age = 90;
                    } else {
                        pools.transient_pool_normal_bytes =
                            if self.resolution.active { 320 * MIB } else { 192 * MIB };
                        pools.transient_pool_normal_images =
                            if self.resolution.active { 256 } else { 192 };
                        pools.transient_pool_normal_age = 60;
                    }
                    if !pools.transient_pool_soft_capped
                        && (pools.transient_pool_configured_bytes
                            != pools.transient_pool_normal_bytes
                            || pools.transient_pool_configured_images
                                != pools.transient_pool_normal_images
                            || pools.transient_pool_configured_age
                                != pools.transient_pool_normal_age)
                    {
                        pools.transient_pool_configured_bytes = pools.transient_pool_normal_bytes;
                        pools.transient_pool_configured_images = pools.transient_pool_normal_images;
                        pools.transient_pool_configured_age = pools.transient_pool_normal_age;
                        if let Some(pool) = pools.transient_image_pool.as_mut() {
                            pool.configure(
                                pools.transient_pool_normal_bytes,
                                pools.transient_pool_normal_images,
                                pools.transient_pool_normal_age,
                            );
                        }
                    }
                }
            }
            if pools.transient_image_reuse_allowed {
                if pools.transient_image_pool.is_none() {
                    pools.transient_image_pool = Some(TransientImageReusePool::default());
                    pools.transient_image_pool_frames = 0;
                }
                if let Some(pool) = pools.transient_image_pool.as_mut() {
                    pool.tick();
                }
                pools.transient_image_pool_frames += 1;
            } else {
                pools.transient_image_pool_frames += 1;
                if let Some(mut pool) = pools.transient_image_pool.take() {
                    _evicted_transient = Some(pool.take_entries());
                }
            }
            drop(guard);
        }
        // Descriptor allocation/capture can submit between the copy and the draw. Retire at the frame boundary, after all
        // consuming draws, rather than using the copy's submission tick.
        for snapshot in &mut self.color_feedback_snapshots {
            if std::mem::replace(&mut snapshot.used_this_frame, false) {
                snapshot.tick = scheduler.current_tick();
            }
        }
        let bindless = self.bindless_registry.clone();
        self.color_feedback_snapshots.retain_mut(|snapshot| {
            let keep = !(scheduler.is_free(snapshot.tick) && {
                snapshot.unused_frames += 1;
                snapshot.unused_frames > 60
            });
            if !keep && let Some(registry) = &bindless {
                registry.retire_transient_image_view(*snapshot.view);
            }
            keep
        });
        self.end_depth_feedback();
        for snapshot in &mut self.depth_feedback_snapshots {
            if std::mem::replace(&mut snapshot.used_this_frame, false) {
                snapshot.tick = scheduler.current_tick();
            }
        }
        self.depth_feedback_snapshots.retain_mut(|snapshot| {
            let keep = !(scheduler.is_free(snapshot.tick) && {
                snapshot.unused_frames += 1;
                snapshot.unused_frames > 60
            });
            if !keep && let Some(registry) = &bindless {
                for entry in &snapshot.views {
                    registry.retire_transient_image_view(*entry.view);
                }
            }
            keep
        });
        while self
            .pending_byte_addressed_shadows
            .front()
            .is_some_and(|pending| scheduler.is_free(pending.tick))
        {
            if let Some(done) = self.pending_byte_addressed_shadows.pop_front()
                && let Some(registry) = &bindless
            {
                registry.retire_transient_image_view(*done.view);
            }
        }
        const MAX_UNUSED_SCRATCH_FRAMES: u32 = 60;
        let mut free_bytes = 0u64;
        for t in &self.free_transcodes {
            free_bytes += t.decode_bytes();
        }
        while self.pending_transcodes.front().is_some_and(|t| scheduler.is_free(t.tick)) {
            if let Some(mut done) = self.pending_transcodes.pop_front() {
                let bytes = done.decode_bytes();
                if free_bytes + bytes <= MAX_FREE_TRANSCODE_BYTES {
                    done.unused_frames = 0;
                    free_bytes += bytes;
                    self.free_transcodes.push(done);
                }
            }
        }
        self.free_transcodes.retain_mut(|t| {
            t.unused_frames += 1;
            t.unused_frames <= MAX_UNUSED_SCRATCH_FRAMES
        });
        self.msaa_scratch_images.retain_mut(|scratch| {
            if !scheduler.is_free(scratch.tick) {
                scratch.unused_frames = 0;
                return true;
            }
            scratch.unused_frames += 1;
            scratch.unused_frames <= MAX_UNUSED_SCRATCH_FRAMES
        });
        self.pending_resolve_shadows.retain(|pending| !scheduler.is_free(pending.0));
    }

    #[allow(clippy::too_many_arguments)]
    pub fn accelerate_image_upload(
        &mut self,
        scheduler: &mut Scheduler,
        state_tracker: &mut StateTracker,
        memory_allocator: &MemoryAllocator,
        staging_buffer_pool: &mut StagingBufferPool,
        blit_image_helper: &mut BlitImageHelper,
        render_pass_cache: &mut RenderPassCache,
        compute_pass_descriptor_queue: &mut ComputePassDescriptorQueue,
        image: &mut Image,
        map: &StagingBufferRef,
        swizzles: &[SwizzleParameters],
        z_start: u32,
        z_count: u32,
    ) {
        if is_pixel_format_astc(image.info.format) {
            if self.bc_encoder_pass.is_some()
                && will_use_gpu_bcn_transcode(&self.device, &image.info)
            {
                return self.transcode_astc_to_bcn(
                    scheduler,
                    state_tracker,
                    memory_allocator,
                    staging_buffer_pool,
                    blit_image_helper,
                    render_pass_cache,
                    compute_pass_descriptor_queue,
                    image,
                    map,
                    swizzles,
                );
            }
            return self.astc_decoder_pass.as_mut().expect("astc_decoder_pass").assemble(
                scheduler,
                state_tracker,
                compute_pass_descriptor_queue,
                image,
                map,
                swizzles,
            );
        }

        let is_bcn_3d =
            is_pixel_format_bcn(image.info.format) && image.info.r#type == ImageType::E3D;
        let Some(bl3d_unswizzle_pass) =
            self.bl3d_unswizzle_pass.as_mut().filter(|_| settings::values.gpu_unswizzle_enabled)
        else {
            debug_assert!(!is_bcn_3d, "GPU unswizzle is disabled for BCn 3D texture");
            debug_assert!(false);
            return;
        };

        if is_bcn_3d && image.info.resources.levels == 1 && image.info.resources.layers == 1 {
            return bl3d_unswizzle_pass.unswizzle(
                scheduler,
                memory_allocator,
                compute_pass_descriptor_queue,
                image,
                map,
                swizzles,
                z_start,
                z_count,
            );
        }

        debug_assert!(false);
    }

    /// Decodes only `layers` of an ASTC array; the staging buffer holds those layers in order.
    pub fn accelerate_image_upload_layers(
        &mut self,
        scheduler: &mut Scheduler,
        state_tracker: &mut StateTracker,
        compute_pass_descriptor_queue: &mut ComputePassDescriptorQueue,
        image: &mut Image,
        map: &StagingBufferRef,
        swizzles: &[SwizzleParameters],
        layers: &[u32],
    ) {
        self.astc_decoder_pass.as_mut().expect("astc_decoder_pass").assemble_layers(
            scheduler,
            state_tracker,
            compute_pass_descriptor_queue,
            image,
            map,
            swizzles,
            layers,
        );
    }

    /// Copies an existing GPU-modified texture image into a compute storage buffer before a dispatch so untouched pixels
    /// are preserved when the dispatch performs partial or sparse writes.
    #[must_use]
    pub fn copy_image_to_buffer_for_compute(
        &mut self,
        scheduler: &mut Scheduler,
        compute_pass_descriptor_queue: &mut ComputePassDescriptorQueue,
        image: &mut Image,
        dst_buffer: vk::Buffer,
        dst_offset: vk::DeviceSize,
        dst_size: vk::DeviceSize,
    ) -> bool {
        if dst_buffer == vk::Buffer::null()
            || image.handle() == vk::Image::null()
            || !image.is_initialized()
            || image.host_level_offset != 0
            || image.info.num_samples > 1
            || get_format_type(image.info.format) != SurfaceType::ColorTexture
        {
            return false;
        }
        let block_width = default_block_width(image.info.format);
        let block_height = default_block_height(image.info.format);
        let bpp = bytes_per_block(image.info.format);
        if block_width != 1 || block_height != 1 || bpp == 0 {
            return false;
        }
        if image.info.r#type == ImageType::Linear {
            if image.info.pitch() % bpp != 0 {
                return false;
            }
            let region = vk::BufferImageCopy {
                buffer_offset: dst_offset,
                buffer_row_length: image.info.pitch() / bpp,
                buffer_image_height: 0,
                image_subresource: subresource_layers(image.aspect_mask(), 0, 0, 1),
                image_offset: vk::Offset3D { x: 0, y: 0, z: 0 },
                image_extent: extent_3d(image.info.size.width, image.info.size.height, 1),
            };
            let src_image = image.handle();
            let aspect_mask = image.aspect_mask();
            scheduler.request_outside_render_pass_operation_context();
            scheduler.record(move |cmdbuf| {
                let buffer_access = vk::AccessFlags::SHADER_READ
                    | vk::AccessFlags::SHADER_WRITE
                    | vk::AccessFlags::TRANSFER_READ
                    | vk::AccessFlags::TRANSFER_WRITE;
                let image_access = vk::AccessFlags::SHADER_READ
                    | vk::AccessFlags::SHADER_WRITE
                    | vk::AccessFlags::COLOR_ATTACHMENT_READ
                    | vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                    | vk::AccessFlags::TRANSFER_READ
                    | vk::AccessFlags::TRANSFER_WRITE;
                let range = subresource_range(aspect_mask, 0, 1, 0, 1);
                let pre_buf_barrier = buffer_memory_barrier(
                    buffer_access,
                    vk::AccessFlags::TRANSFER_WRITE,
                    dst_buffer,
                    dst_offset,
                    dst_size,
                );
                let pre_img_barrier = image_memory_barrier(
                    image_access,
                    vk::AccessFlags::TRANSFER_READ,
                    vk::ImageLayout::GENERAL,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    src_image,
                    range,
                );
                cmdbuf.pipeline_barrier(
                    PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[pre_buf_barrier],
                    &[pre_img_barrier],
                );
                cmdbuf.copy_image_to_buffer(
                    src_image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    dst_buffer,
                    &[region],
                );
                let post_buf_barrier = buffer_memory_barrier(
                    vk::AccessFlags::TRANSFER_WRITE,
                    buffer_access,
                    dst_buffer,
                    dst_offset,
                    dst_size,
                );
                let post_img_barrier = image_memory_barrier(
                    vk::AccessFlags::TRANSFER_READ,
                    image_access,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    vk::ImageLayout::GENERAL,
                    src_image,
                    range,
                );
                cmdbuf.pipeline_barrier(
                    vk::PipelineStageFlags::TRANSFER,
                    PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[post_buf_barrier],
                    &[post_img_barrier],
                );
            });
            return true;
        }
        if image.info.r#type != ImageType::E2D
            || image.info.size.depth != 1
            || self.bl2d_unswizzle_pass.is_none()
        {
            return false;
        }
        let Some(bl2d_swizzle_pass) = self.bl2d_swizzle_pass.as_mut() else {
            return false;
        };
        let raw_storage_format = compute_raw_storage_format(
            &self.device,
            &self.view_formats[image.info.format as usize],
            bpp,
        );
        if raw_storage_format == vk::Format::UNDEFINED {
            return false;
        }
        bl2d_swizzle_pass.swizzle_to_buffer(
            scheduler,
            compute_pass_descriptor_queue,
            image,
            dst_buffer,
            dst_offset,
            dst_size,
            raw_storage_format,
        );
        true
    }

    /// Copies a compute shader's raw storage-buffer write directly into an overlapping texture image on the GPU
    /// (unswizzling block-linear 2D images or copying pitch-linear ones).
    #[must_use]
    pub fn copy_buffer_to_image_from_compute(
        &mut self,
        scheduler: &mut Scheduler,
        compute_pass_descriptor_queue: &mut ComputePassDescriptorQueue,
        image: &mut Image,
        src_buffer: vk::Buffer,
        src_offset: vk::DeviceSize,
        src_size: vk::DeviceSize,
    ) -> bool {
        if src_buffer == vk::Buffer::null()
            || image.handle() == vk::Image::null()
            || image.host_level_offset != 0
            || image.info.num_samples > 1
            || get_format_type(image.info.format) != SurfaceType::ColorTexture
        {
            return false;
        }
        let block_width = default_block_width(image.info.format);
        let block_height = default_block_height(image.info.format);
        let bpp = bytes_per_block(image.info.format);
        if block_width != 1 || block_height != 1 || bpp == 0 {
            return false;
        }
        if image.info.r#type == ImageType::Linear {
            if image.info.pitch() % bpp != 0 {
                return false;
            }
            let region = vk::BufferImageCopy {
                buffer_offset: src_offset,
                buffer_row_length: image.info.pitch() / bpp,
                buffer_image_height: 0,
                image_subresource: subresource_layers(image.aspect_mask(), 0, 0, 1),
                image_offset: vk::Offset3D { x: 0, y: 0, z: 0 },
                image_extent: extent_3d(image.info.size.width, image.info.size.height, 1),
            };
            let dst_image = image.handle();
            let aspect_mask = image.aspect_mask();
            let is_initialized = image.exchange_initialization();
            scheduler.request_outside_render_pass_operation_context();
            scheduler.record(move |cmdbuf| {
                let image_access = vk::AccessFlags::SHADER_READ
                    | vk::AccessFlags::SHADER_WRITE
                    | vk::AccessFlags::COLOR_ATTACHMENT_READ
                    | vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                    | vk::AccessFlags::TRANSFER_READ
                    | vk::AccessFlags::TRANSFER_WRITE;
                let range = subresource_range(aspect_mask, 0, 1, 0, 1);
                let buffer_barrier = buffer_memory_barrier(
                    vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE,
                    vk::AccessFlags::TRANSFER_READ,
                    src_buffer,
                    src_offset,
                    src_size,
                );
                let pre_barrier = image_memory_barrier(
                    if is_initialized { image_access } else { vk::AccessFlags::NONE },
                    vk::AccessFlags::TRANSFER_WRITE,
                    if is_initialized {
                        vk::ImageLayout::GENERAL
                    } else {
                        vk::ImageLayout::UNDEFINED
                    },
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    dst_image,
                    range,
                );
                cmdbuf.pipeline_barrier(
                    if is_initialized {
                        PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER
                    } else {
                        vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER
                    },
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[buffer_barrier],
                    &[pre_barrier],
                );
                cmdbuf.copy_buffer_to_image(
                    src_buffer,
                    dst_image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &[region],
                );
                let post_barrier = image_memory_barrier(
                    vk::AccessFlags::TRANSFER_WRITE,
                    image_access,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::ImageLayout::GENERAL,
                    dst_image,
                    range,
                );
                cmdbuf.pipeline_barrier(
                    vk::PipelineStageFlags::TRANSFER,
                    PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[post_barrier],
                );
            });
            return true;
        }
        if image.info.r#type != ImageType::E2D
            || image.info.size.depth != 1
            || self.bl2d_swizzle_pass.is_none()
        {
            return false;
        }
        let Some(bl2d_unswizzle_pass) = self.bl2d_unswizzle_pass.as_mut() else {
            return false;
        };
        let raw_storage_format = compute_raw_storage_format(
            &self.device,
            &self.view_formats[image.info.format as usize],
            bpp,
        );
        if raw_storage_format == vk::Format::UNDEFINED {
            return false;
        }
        bl2d_unswizzle_pass.unswizzle_from_buffer(
            scheduler,
            compute_pass_descriptor_queue,
            image,
            src_buffer,
            src_offset,
            src_size,
            raw_storage_format,
        );
        true
    }

    fn note_astc_transcode(
        &mut self,
        scheduler: &Scheduler,
        fused: bool,
        output_bytes: u64,
        rgba8_bytes: u64,
        chunked: bool,
    ) {
        static ENABLED: OnceLock<bool> = OnceLock::new();
        if !*ENABLED.get_or_init(|| getenv("NX2EMU_TRANSCODE_LOG").as_deref() == Some("1")) {
            return;
        }
        let meter = &mut self.astc_transcode_meter;
        let now = Instant::now();
        if meter.fused == 0 && meter.two_pass == 0 {
            meter.window_start = Some(now);
        }
        if fused {
            meter.fused += 1;
        } else {
            meter.two_pass += 1;
        }
        meter.chunked += u64::from(chunked);
        meter.rgba8_bytes += rgba8_bytes;
        meter.bc_bytes += output_bytes;
        let mut in_flight = 0;
        let mut resident = 0;
        for pending in &self.pending_transcodes {
            let bytes = pending.decode_bytes();
            resident += bytes;
            if !scheduler.is_free(pending.tick) {
                in_flight += bytes;
            }
        }
        for free in &self.free_transcodes {
            resident += free.decode_bytes();
        }
        meter.peak_in_flight = meter.peak_in_flight.max(in_flight);
        meter.peak_resident = meter.peak_resident.max(resident);
        let elapsed = now - meter.window_start.unwrap_or(now);
        if elapsed.as_secs() >= 5 {
            const MIB: f64 = 1.0 / (1024.0 * 1024.0);
            log_info!(
                "ASTC BC transcode: {} fused, {} two-pass in {} ms ({} chunked); RGBA8 payload {:.1} MiB, BC output {:.1} \
                 MiB; peak decode images {:.1} MiB in flight, {:.1} MiB resident",
                meter.fused,
                meter.two_pass,
                elapsed.as_millis(),
                meter.chunked,
                meter.rgba8_bytes as f64 * MIB,
                meter.bc_bytes as f64 * MIB,
                meter.peak_in_flight as f64 * MIB,
                meter.peak_resident as f64 * MIB
            );
            *meter = AstcTranscodeMeter::default();
        }
    }

    /// ASTC decoded and re-compressed to BC1/BC3 on the GPU.
    #[allow(clippy::too_many_arguments)]
    fn transcode_astc_to_bcn(
        &mut self,
        scheduler: &mut Scheduler,
        state_tracker: &mut StateTracker,
        memory_allocator: &MemoryAllocator,
        staging_buffer_pool: &mut StagingBufferPool,
        blit_image_helper: &mut BlitImageHelper,
        render_pass_cache: &mut RenderPassCache,
        compute_pass_descriptor_queue: &mut ComputePassDescriptorQueue,
        image: &mut Image,
        map: &StagingBufferRef,
        swizzles: &[SwizzleParameters],
    ) {
        let info = image.info.clone();
        let width = info.size.width;
        let height = info.size.height;
        let levels = host_mip_count(&info);
        let layers = info.resources.layers as u32;
        let bc3 = !is_opaque_bc1_astc(&self.device, &info)
            && settings::get_astc_recompression() != AstcRecompression::Bc1;
        let block_bytes: u64 = if bc3 { 16 } else { 8 };
        let mut copies: Vec<BufferImageCopy> = Vec::new();
        let mut total = 0u64;
        for level in 0..levels {
            let level_width = (width >> level).max(1);
            let level_height = (height >> level).max(1);
            let blocks_x = level_width.div_ceil(4);
            let blocks_y = level_height.div_ceil(4);
            let size = u64::from(blocks_x) * u64::from(blocks_y) * block_bytes * u64::from(layers);
            copies.push(BufferImageCopy {
                buffer_offset: total as usize,
                buffer_size: size as usize,
                buffer_row_length: blocks_x * 4,
                buffer_image_height: blocks_y * 4,
                image_subresource: SubresourceLayers {
                    base_level: level as i32,
                    base_layer: 0,
                    num_layers: layers as i32,
                },
                image_offset: Offset3D { x: 0, y: 0, z: 0 },
                image_extent: Extent3D { width: level_width, height: level_height, depth: 1 },
            });
            total += size;
        }
        macro_rules! copy_output {
            ($output:ident) => {
                scheduler.record(move |cmdbuf| {
                    let barrier = memory_barrier(
                        vk::AccessFlags::SHADER_WRITE,
                        vk::AccessFlags::TRANSFER_READ,
                    );
                    cmdbuf.pipeline_barrier(
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::DependencyFlags::empty(),
                        &[barrier],
                        &[],
                        &[],
                    );
                });
                image.upload_memory_staging(
                    self,
                    scheduler,
                    state_tracker,
                    memory_allocator,
                    blit_image_helper,
                    render_pass_cache,
                    &$output,
                    &copies,
                );
                staging_buffer_pool.free_deferred(&mut $output);
            };
        }

        const MAX_RECIPROCAL_EXTENT: u32 = 32768;
        let max_storage = self.device.get_max_storage_buffer_range();
        if self.astc_bc_pass.is_some()
            && image.guest_size_bytes <= max_storage
            && total <= max_storage
            && width <= MAX_RECIPROCAL_EXTENT
            && height <= MAX_RECIPROCAL_EXTENT
            && layers <= self.device.get_max_compute_work_group_count()[2]
        {
            let mut output = staging_buffer_pool.request(
                memory_allocator,
                scheduler,
                total as usize,
                MemoryUsage::DeviceLocal,
                true,
            );
            if let Some(astc_bc_pass) = self.astc_bc_pass.as_mut() {
                astc_bc_pass.transcode(
                    scheduler,
                    compute_pass_descriptor_queue,
                    &info,
                    image.guest_size_bytes as usize,
                    map,
                    &output,
                    total as usize,
                    swizzles,
                    &copies,
                    bc3,
                );
            }
            copy_output!(output);
            self.note_astc_transcode(scheduler, true, total, 0, false);
            return;
        }

        // The BC encoder declares layout(rgba8). Identical byte layout is not enough: its storage image view must have the
        // matching R8G8B8A8_UNORM format.
        const DECODE_FORMAT: vk::Format = vk::Format::R8G8B8A8_UNORM;
        // Decode images are made a size class larger than the texture and reused by any later texture that fits, even
        // while the GPU still works on their last decode: commands run in submission order and a reused image's decode
        // starts with a barrier after the encoder's reads (initialized below). Exact shapes only matched a few textures.
        let size_class = |size: u32| {
            if size <= 512 { size.max(4).next_power_of_two() } else { size.next_multiple_of(512) }
        };
        let decode_width = size_class(width);
        let decode_height = size_class(height);
        // A decode of more than 128 MiB goes a batch of layers at a time through a smaller image.
        const MAX_DECODE_BYTES: u64 = 128 << 20;
        let decode_chain_bytes = |mip_levels: u32| {
            let mut bytes = 0u64;
            for level in 0..mip_levels {
                bytes += u64::from((decode_width >> level).max(1))
                    * u64::from((decode_height >> level).max(1))
                    * 4;
            }
            bytes
        };
        // The full mip chain lets later textures with more levels reuse the image, but only when one layer of it fits the
        // budget: batching cannot go below a layer, so an 8192x4096 single-level texture would otherwise decode through
        // ~171 MiB instead of its exact 128 MiB.
        let capacity_levels = u32::BITS - decode_width.max(decode_height).leading_zeros();
        let decode_levels = if decode_chain_bytes(capacity_levels) <= MAX_DECODE_BYTES {
            levels.max(capacity_levels)
        } else {
            levels
        };
        let decode_layer_bytes = decode_chain_bytes(decode_levels);
        let mut batch = layers;
        if decode_layer_bytes * u64::from(layers) > MAX_DECODE_BYTES && info.layer_stride != 0 {
            batch = (MAX_DECODE_BYTES / decode_layer_bytes).clamp(1, u64::from(layers)) as u32;
        }
        let fits = |t: &PendingTranscode, batch_layers: u32| {
            t.width >= width && t.height >= height && t.levels >= levels && t.layers >= batch_layers
        };
        let size_of_transcode =
            |t: &PendingTranscode| u64::from(t.width) * u64::from(t.height) * u64::from(t.layers);
        // The smallest image that fits: one the GPU is done with first, else one in flight. `min_by_key` keeps the first
        // of equal ones, as the loops of C++ do.
        let take = |runtime: &mut Self, batch_layers: u32| -> Option<PendingTranscode> {
            let best_free = (0..runtime.free_transcodes.len())
                .filter(|&i| fits(&runtime.free_transcodes[i], batch_layers))
                .min_by_key(|&i| size_of_transcode(&runtime.free_transcodes[i]));
            if let Some(index) = best_free {
                return Some(runtime.free_transcodes.remove(index));
            }
            let best_busy = (0..runtime.pending_transcodes.len())
                .filter(|&i| fits(&runtime.pending_transcodes[i], batch_layers))
                .min_by_key(|&i| size_of_transcode(&runtime.pending_transcodes[i]));
            best_busy.and_then(|index| runtime.pending_transcodes.remove(index))
        };
        let make_decode = |batch_layers: u32| -> vkw::Image {
            let decode_ci = vk::ImageCreateInfo {
                image_type: vk::ImageType::TYPE_2D,
                format: DECODE_FORMAT,
                extent: extent_3d(decode_width, decode_height, 1),
                mip_levels: decode_levels,
                array_layers: batch_layers,
                samples: vk::SampleCountFlags::TYPE_1,
                tiling: vk::ImageTiling::OPTIMAL,
                usage: vk::ImageUsageFlags::STORAGE,
                sharing_mode: vk::SharingMode::EXCLUSIVE,
                initial_layout: vk::ImageLayout::UNDEFINED,
                ..Default::default()
            };
            memory_allocator.try_create_image(&decode_ci, true).expect("vmaCreateImage")
        };
        let planned_batch = batch;
        let mut taken = take(self, batch);
        let mut decode = vkw::Image::default();
        if taken.is_none() {
            decode = make_decode(batch);
            // It does not fit (#1035). An image for fewer layers comes first, then the free images' memory goes back to
            // the driver, then fewer layers a batch.
            let mut fewer = batch;
            while decode.is_null() && taken.is_none() && fewer > 1 {
                fewer = fewer.div_ceil(2);
                taken = take(self, fewer);
                if taken.is_some() {
                    batch = fewer;
                }
            }
            if decode.is_null() && taken.is_none() && !self.free_transcodes.is_empty() {
                // The GPU is done with these: their memory goes back to the driver now.
                self.free_transcodes.clear();
                decode = make_decode(batch);
            }
            while decode.is_null() && taken.is_none() && batch > 1 {
                batch = batch.div_ceil(2);
                decode = make_decode(batch);
            }
            if decode.is_null() && taken.is_none() {
                static LOGGED: AtomicU32 = AtomicU32::new(0);
                if LOGGED.fetch_add(1, Ordering::Relaxed) < 32 {
                    log_error!(
                        "No memory to decode ASTC image {:#x} ({}x{}, {} levels); uploading it again when it is next used",
                        image.gpu_addr,
                        width,
                        height,
                        levels
                    );
                }
                image.flags |= ImageFlagBits::CpuModified;
                note_sampling_change();
                self.transition_image_layout(scheduler, image);
                return;
            }
            if batch != planned_batch {
                static BATCH_LOGGED: AtomicU32 = AtomicU32::new(0);
                if BATCH_LOGGED.fetch_add(1, Ordering::Relaxed) < 32 {
                    log_warning!(
                        "ASTC image {:#x} ({}x{}, {} levels, {} layers) decoded {} layers at a time: not enough device \
                         memory for {}",
                        image.gpu_addr,
                        width,
                        height,
                        levels,
                        layers,
                        batch,
                        planned_batch
                    );
                }
            }
        }
        let reused = taken.is_some();
        let mut pending = match taken {
            Some(pending) => pending,
            None => {
                let mut pending = PendingTranscode {
                    tick: 0,
                    image: decode,
                    views: Vec::new(),
                    width: decode_width,
                    height: decode_height,
                    levels: decode_levels,
                    layers: batch,
                    unused_frames: 0,
                };
                for level in 0..decode_levels {
                    pending.views.push(make_storage_view(
                        self.device.get_logical(),
                        level,
                        *pending.image,
                        DECODE_FORMAT,
                        0,
                        vk::REMAINING_ARRAY_LAYERS,
                        vk::ImageUsageFlags::STORAGE,
                    ));
                }
                pending
            }
        };

        // Deferred, and stamped once the copy below is recorded. The decode submits (wait), so a buffer stamped now
        // carried the tick before that submit while the encode and the copy ran in the next one: the pool could hand it to
        // the next transcode, or free it, once the GPU was past the decode, and two textures' blocks met in one buffer.
        let mut output = staging_buffer_pool.request(
            memory_allocator,
            scheduler,
            total as usize,
            MemoryUsage::DeviceLocal,
            true,
        );

        let mut level_offsets: Vec<u64> = Vec::new();
        let mut layer_bytes: Vec<u64> = Vec::new();
        for copy in &copies {
            level_offsets.push(copy.buffer_offset as u64);
            layer_bytes.push(copy.buffer_size as u64 / u64::from(layers));
        }
        // A reused image may have more levels than this texture (and still be read by an encode in flight): only this
        // texture's levels are decoded and encoded.
        transcode_astc_batches(
            scheduler,
            state_tracker,
            compute_pass_descriptor_queue,
            self.astc_decoder_pass.as_mut().expect("astc_decoder_pass"),
            self.bc_encoder_pass.as_mut().expect("bc_encoder_pass"),
            &info,
            image.guest_size_bytes as usize,
            map,
            swizzles,
            *pending.image,
            &pending.views[..levels as usize],
            batch,
            bc3,
            output.buffer,
            output.offset,
            total,
            &level_offsets,
            &layer_bytes,
            reused,
        );
        copy_output!(output);
        pending.tick = scheduler.current_tick();
        self.pending_transcodes.push_back(pending);
        self.note_astc_transcode(
            scheduler,
            false,
            total,
            decode_layer_bytes * u64::from(layers),
            batch < layers,
        );
    }

    /// An image from the image pool whose first use defines none of it (an upload skipped or deferred) is given zeros
    /// instead of its previous user's contents: cleared on the GPU, or, for a BCn format, zero blocks uploaded if
    /// `may_allocate`. Left with only its layout, like `transition_image_layout`, when neither can be done.
    #[must_use]
    pub fn define_recycled_contents(
        &mut self,
        scheduler: &mut Scheduler,
        image: &mut Image,
        _may_allocate: bool,
    ) -> RecycledFill {
        let host_format = image.host_format();
        if host_format == PixelFormat::Invalid
            || default_block_width(host_format) != 1
            || default_block_height(host_format) != 1
        {
            self.transition_image_layout(scheduler, image);
            return RecycledFill::Left;
        }
        // One already initialized has contents of its own.
        if image.is_initialized() {
            return RecycledFill::HadContents;
        }
        let range = subresource_range(
            image.aspect_mask(),
            0,
            vk::REMAINING_MIP_LEVELS,
            0,
            vk::REMAINING_ARRAY_LAYERS,
        );
        let handle = image.handle();
        let depth_stencil = range.aspect_mask.intersects(depth_stencil_aspect());
        let to_clear = image_memory_barrier(
            vk::AccessFlags::NONE,
            vk::AccessFlags::TRANSFER_WRITE,
            vk::ImageLayout::UNDEFINED,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            handle,
            range,
        );
        let to_general = image_memory_barrier(
            vk::AccessFlags::TRANSFER_WRITE,
            vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            vk::ImageLayout::GENERAL,
            handle,
            range,
        );
        scheduler.request_outside_render_pass_operation_context();
        scheduler.record(move |cmdbuf| {
            cmdbuf.pipeline_barrier(
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[to_clear],
            );
            if depth_stencil {
                let zero = vk::ClearDepthStencilValue { depth: 0.0, stencil: 0 };
                cmdbuf.clear_depth_stencil_image(
                    handle,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    zero,
                    &[range],
                );
            } else {
                let zero = vk::ClearColorValue { uint32: [0, 0, 0, 0] };
                cmdbuf.clear_color_image(
                    handle,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    zero,
                    &[range],
                );
            }
            cmdbuf.pipeline_barrier(
                vk::PipelineStageFlags::TRANSFER,
                PIPELINE_STAGE_GRAPHICS_COMPUTE,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[to_general],
            );
        });
        // Only once the clear is recorded: if recording throws, the image is left unmarked, so a later definition still
        // gives it its zeros and its layout.
        let _ = image.exchange_initialization();
        RecycledFill::Zeroed
    }

    pub fn transition_image_layout(&mut self, scheduler: &mut Scheduler, image: &mut Image) {
        if !image.is_initialized() {
            let barrier = image_memory_barrier(
                vk::AccessFlags::NONE,
                vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::GENERAL,
                image.handle(),
                subresource_range(
                    image.aspect_mask(),
                    0,
                    vk::REMAINING_MIP_LEVELS,
                    0,
                    vk::REMAINING_ARRAY_LAYERS,
                ),
            );
            scheduler.request_outside_render_pass_operation_context();
            scheduler.record(move |cmdbuf| {
                cmdbuf.pipeline_barrier(
                    PIPELINE_STAGE_GRAPHICS_COMPUTE,
                    PIPELINE_STAGE_GRAPHICS_COMPUTE,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[barrier],
                );
            });
            // Only once the barrier is recorded: record can fail to allocate, and the image would stay marked initialized
            // with its layout still undefined.
            let _ = image.exchange_initialization();
        }
    }

    /// Whether `image` can be zero-initialized directly on the GPU via clear_color_image / clear_depth_stencil_image
    /// instead of staging and uploading zeros from the CPU.
    #[must_use]
    pub fn can_clear_zero_image(&self, image: &Image) -> bool {
        if image.info.r#type == ImageType::Buffer
            || image.info.num_samples != 1
            || image.handle() == vk::Image::null()
        {
            return false;
        }
        let excluded = ImageFlagBits::Converted
            | ImageFlagBits::Rescaled
            | ImageFlagBits::SparseTiles
            | ImageFlagBits::SparseLayers
            | ImageFlagBits::CompactLayers
            | ImageFlagBits::Unbacked
            | ImageFlagBits::TrimmedLevels;
        if (image.flags & excluded).any() {
            return false;
        }
        let format = image.info.format;
        if is_pixel_format_astc(format)
            || is_pixel_format_bcn(format)
            || is_pixel_format_etc2(format)
            || default_block_width(format) != 1
            || default_block_height(format) != 1
        {
            return false;
        }
        !image.aspect_mask().is_empty()
    }

    /// Clears every subresource of `image` to zero on the GPU and leaves it in GENERAL layout.
    pub fn clear_zero_image(&mut self, scheduler: &mut Scheduler, image: &mut Image) {
        if ENABLE_MSAA_RESOLVE_CONSUME {
            self.invalidate_resolve_shadow(image.handle());
        }
        let initialized = image.exchange_initialization();
        let vk_image = image.handle();
        let aspect_mask = image.aspect_mask();
        let range = subresource_range(
            aspect_mask,
            0,
            vk::REMAINING_MIP_LEVELS,
            0,
            vk::REMAINING_ARRAY_LAYERS,
        );
        scheduler.request_outside_render_pass_operation_context();
        scheduler.record(move |cmdbuf| {
            let pre_barrier = image_memory_barrier(
                if initialized {
                    vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE
                } else {
                    vk::AccessFlags::NONE
                },
                vk::AccessFlags::TRANSFER_WRITE,
                if initialized { vk::ImageLayout::GENERAL } else { vk::ImageLayout::UNDEFINED },
                vk::ImageLayout::GENERAL,
                vk_image,
                range,
            );
            cmdbuf.pipeline_barrier(
                if initialized {
                    PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER
                } else {
                    vk::PipelineStageFlags::TOP_OF_PIPE
                },
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[pre_barrier],
            );
            if aspect_mask.contains(vk::ImageAspectFlags::COLOR) {
                let zero_color = vk::ClearColorValue::default();
                cmdbuf.clear_color_image(vk_image, vk::ImageLayout::GENERAL, zero_color, &[range]);
            } else {
                let zero_ds = vk::ClearDepthStencilValue { depth: 0.0, stencil: 0 };
                cmdbuf.clear_depth_stencil_image(
                    vk_image,
                    vk::ImageLayout::GENERAL,
                    zero_ds,
                    &[range],
                );
            }
            let post_barrier = image_memory_barrier(
                vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE,
                vk::ImageLayout::GENERAL,
                vk::ImageLayout::GENERAL,
                vk_image,
                range,
            );
            cmdbuf.pipeline_barrier(
                vk::PipelineStageFlags::TRANSFER,
                PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[post_barrier],
            );
        });
    }
}

impl Drop for TextureCacheRuntime {
    fn drop(&mut self) {
        // The pool's images belong to this device: destroyed before it is.
        self.trim_image_pool(0);
    }
}

const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;

/// `Common::GetProcessCommitRoom` (common/memory_detect.cpp:222): only Windows has a commit limit.
const fn get_process_commit_room() -> Option<u64> {
    None
}

/// `TextureCacheRuntime::ReclaimTransientImages`, which the memory allocator calls too.
fn reclaim_transient_images(pools: &Mutex<TransientPools>) -> bool {
    // Dropped after the lock.
    let mut _evicted_transient = None;
    let mut _evicted_depth = None;
    let mut freed = false;
    {
        let mut pools = pools.lock().expect("transient_pool_mutex");
        if let Some(pool) = pools.transient_image_pool.as_mut().filter(|pool| pool.bytes() != 0) {
            _evicted_transient = Some(pool.take_entries());
            freed = true;
        }
        if let Some(pool) = pools.depth_image_pool.as_mut().filter(|pool| pool.bytes() != 0) {
            _evicted_depth = Some(pool.take_entries());
            freed = true;
        }
    }
    freed
}

fn can_download_msaa(device: &Device, info: &ImageInfo) -> bool {
    let aspect_mask = image_aspect_mask(info.format);
    if aspect_mask.contains(vk::ImageAspectFlags::COLOR) {
        return true;
    }
    if !aspect_mask.contains(vk::ImageAspectFlags::DEPTH) {
        return false;
    }
    if aspect_mask.contains(vk::ImageAspectFlags::STENCIL) {
        return device.is_ext_shader_stencil_export_supported();
    }
    true
}

impl PendingTranscode {
    fn decode_bytes(&self) -> u64 {
        let mut bytes = 0u64;
        for level in 0..self.levels {
            bytes += u64::from((self.width >> level).max(1))
                * u64::from((self.height >> level).max(1))
                * 4;
        }
        bytes * u64::from(self.layers)
    }
}

#[must_use]
fn compute_raw_storage_format(
    device: &Device,
    allowed_formats: &[vk::Format],
    bpp: u32,
) -> vk::Format {
    let raw_storage_format = match bpp {
        1 => vk::Format::R8_UINT,
        2 => vk::Format::R16_UINT,
        4 => vk::Format::R32_UINT,
        8 => vk::Format::R32G32_UINT,
        16 => vk::Format::R32G32B32A32_UINT,
        _ => return vk::Format::UNDEFINED,
    };
    if !device.is_format_supported(
        raw_storage_format,
        vk::FormatFeatureFlags::STORAGE_IMAGE | vk::FormatFeatureFlags::SAMPLED_IMAGE,
        FormatType::Optimal,
    ) {
        return vk::Format::UNDEFINED;
    }
    if !device.is_khr_image_format_list_supported()
        || allowed_formats.len() <= 1
        || !allowed_formats.contains(&raw_storage_format)
    {
        return vk::Format::UNDEFINED;
    }
    raw_storage_format
}

pub struct Framebuffer {
    framebuffer: vkw::Framebuffer,
    renderpass: vk::RenderPass,
    render_area: vk::Extent2D,
    layers: u32,
    samples: vk::SampleCountFlags,
    num_color_buffers: u32,
    num_images: u32,
    images: [vk::Image; 9],
    image_ranges: [vk::ImageSubresourceRange; 9],
    rt_map: [usize; NUM_RT],
    has_depth: bool,
    has_stencil: bool,
    is_rescaled: bool,
    misses_attachment: bool,
    resolve_shadow_images: [vk::Image; 9],
    /// `ResolveShadow::up_to_date` of each: C++ finds them through a pointer to the runtime.
    resolve_shadow_flags: Vec<Arc<AtomicBool>>,
    num_resolve_shadows: u32,
    render_pass_key: RenderPassKey,
    discard_msaa_color: bool,
    discard_msaa_depth_stencil: bool,
    // `mutable` in C++
    variant_keys: [Cell<u32>; NUM_MEMOIZED_RENDER_PASS_VARIANTS],
    variant_render_passes: [Cell<vk::RenderPass>; NUM_MEMOIZED_RENDER_PASS_VARIANTS],
    num_memoized_variants: Cell<u32>,
}

const NUM_MEMOIZED_RENDER_PASS_VARIANTS: usize = 8;
const NO_ATTACHMENT: usize = usize::MAX;

impl Framebuffer {
    pub fn new(
        runtime: &mut TextureCacheRuntime,
        scheduler: &Scheduler,
        memory_allocator: &MemoryAllocator,
        render_pass_cache: &mut RenderPassCache,
        color_buffers: &[Option<&ImageView>; NUM_RT],
        depth_buffer: Option<&ImageView>,
        key: &RenderTargets,
    ) -> Self {
        let mut framebuffer =
            Self::empty(vk::Extent2D { width: key.size.width, height: key.size.height });
        framebuffer.create_framebuffer(
            runtime,
            scheduler,
            memory_allocator,
            render_pass_cache,
            color_buffers,
            depth_buffer,
            key.is_rescaled,
        );
        if runtime.device.has_debugging_tool_attached() {
            framebuffer.framebuffer.set_object_name_ext(&formatter::name_render_targets(key));
        }
        framebuffer
    }

    /// `Framebuffer(runtime, color_buffer, depth_buffer, extent, is_rescaled)`.
    #[allow(clippy::too_many_arguments)]
    pub fn new_extent(
        runtime: &mut TextureCacheRuntime,
        scheduler: &Scheduler,
        memory_allocator: &MemoryAllocator,
        render_pass_cache: &mut RenderPassCache,
        color_buffer: Option<&ImageView>,
        depth_buffer: Option<&ImageView>,
        extent: vk::Extent2D,
        is_rescaled: bool,
    ) -> Self {
        let mut framebuffer = Self::empty(extent);
        let mut color_buffers = [None; NUM_RT];
        color_buffers[0] = color_buffer;
        framebuffer.create_framebuffer(
            runtime,
            scheduler,
            memory_allocator,
            render_pass_cache,
            &color_buffers,
            depth_buffer,
            is_rescaled,
        );
        framebuffer
    }

    /// The values that the C++ class gives its fields.
    fn empty(render_area: vk::Extent2D) -> Self {
        Self {
            framebuffer: vkw::Framebuffer::default(),
            renderpass: vk::RenderPass::null(),
            render_area,
            layers: 1,
            samples: vk::SampleCountFlags::TYPE_1,
            num_color_buffers: 0,
            num_images: 0,
            images: [vk::Image::null(); 9],
            image_ranges: [vk::ImageSubresourceRange::default(); 9],
            rt_map: [0; NUM_RT],
            has_depth: false,
            has_stencil: false,
            is_rescaled: false,
            misses_attachment: false,
            resolve_shadow_images: [vk::Image::null(); 9],
            resolve_shadow_flags: Vec::new(),
            num_resolve_shadows: 0,
            render_pass_key: Self::empty_render_pass_key(),
            discard_msaa_color: false,
            discard_msaa_depth_stencil: false,
            variant_keys: Default::default(),
            variant_render_passes: Default::default(),
            num_memoized_variants: Cell::new(0),
        }
    }

    fn empty_render_pass_key() -> RenderPassKey {
        RenderPassKey {
            color_formats: [PixelFormat::Invalid; 8],
            depth_format: PixelFormat::Invalid,
            samples: vk::SampleCountFlags::TYPE_1,
            resolve_color: false,
            resolve_depth_stencil: false,
            color_clear_mask: 0,
            depth_stencil_clear: false,
            color_discard_mask: 0,
            depth_stencil_discard: false,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn create_framebuffer(
        &mut self,
        runtime: &mut TextureCacheRuntime,
        scheduler: &Scheduler,
        memory_allocator: &MemoryAllocator,
        render_pass_cache: &mut RenderPassCache,
        color_buffers: &[Option<&ImageView>; NUM_RT],
        depth_buffer: Option<&ImageView>,
        is_rescaled: bool,
    ) {
        let device = Arc::clone(&runtime.device);
        // A slot left out below must not read as attachment 0.
        self.rt_map.fill(NO_ATTACHMENT);
        let mut attachments: Vec<vk::ImageView> = Vec::with_capacity(NUM_RT * 2 + 2);
        let mut renderpass_key = Self::empty_render_pass_key();
        // A framebuffer can't have more layers than any of its attachments: one with more layers than a color target makes
        // the driver write the extra layers past that image's memory.
        let mut num_layers = i32::MAX;

        self.is_rescaled = is_rescaled;
        self.misses_attachment = false;
        let resolution = runtime.resolution;
        let scale = |size: u32| if is_rescaled { resolution.scale_up(size) } else { size };

        let mut width = u32::MAX;
        let mut height = u32::MAX;
        for index in 0..NUM_RT {
            let color_buffer = color_buffers[index];
            let target = color_buffer.map_or(vk::ImageView::null(), ImageView::render_target);
            let Some(color_buffer) = color_buffer.filter(|_| target != vk::ImageView::null())
            else {
                self.misses_attachment |= color_buffer.is_some();
                renderpass_key.color_formats[index] = PixelFormat::Invalid;
                continue;
            };
            width = width.min(scale(color_buffer.size.width));
            height = height.min(scale(color_buffer.size.height));
            attachments.push(target);
            renderpass_key.color_formats[index] = color_buffer.format;
            num_layers = num_layers.min(color_buffer.range.extent.layers);
            self.images[self.num_images as usize] = color_buffer.image_handle();
            self.image_ranges[self.num_images as usize] = make_subresource_range_view(color_buffer);
            self.rt_map[index] = self.num_images as usize;
            self.samples = color_buffer.samples();
            self.num_images += 1;
        }
        let num_colors = attachments.len();
        let mut depth_image = vk::Image::null();
        let mut depth_aspect_mask = vk::ImageAspectFlags::empty();
        let target = depth_buffer.map_or(vk::ImageView::null(), ImageView::render_target);
        if let Some(depth_buffer) = depth_buffer.filter(|_| target != vk::ImageView::null()) {
            width = width.min(scale(depth_buffer.size.width));
            height = height.min(scale(depth_buffer.size.height));
            attachments.push(target);
            renderpass_key.depth_format = depth_buffer.format;
            num_layers = num_layers.min(depth_buffer.range.extent.layers);
            self.images[self.num_images as usize] = depth_buffer.image_handle();
            let subresource_range = make_subresource_range_view(depth_buffer);
            self.image_ranges[self.num_images as usize] = subresource_range;
            self.samples = depth_buffer.samples();
            self.num_images += 1;
            self.has_depth = subresource_range.aspect_mask.contains(vk::ImageAspectFlags::DEPTH);
            self.has_stencil =
                subresource_range.aspect_mask.contains(vk::ImageAspectFlags::STENCIL);
            depth_image = depth_buffer.image_handle();
            depth_aspect_mask = subresource_range.aspect_mask;
        } else {
            self.misses_attachment |= depth_buffer.is_some();
            renderpass_key.depth_format = PixelFormat::Invalid;
        }
        if num_layers == i32::MAX {
            num_layers = 1;
        }
        self.layers = num_layers.max(1) as u32;
        renderpass_key.samples = self.samples;
        let do_resolve_color = ENABLE_MSAA_TILER_RESOLVE
            && self.samples != vk::SampleCountFlags::TYPE_1
            && num_colors > 0
            && device.is_tiler();
        renderpass_key.resolve_color = do_resolve_color;

        let do_resolve_depth_stencil = ENABLE_MSAA_TILER_RESOLVE
            && self.samples != vk::SampleCountFlags::TYPE_1
            && depth_image != vk::Image::null()
            && device.is_tiler()
            && supports_depth_stencil_resolve(&device, renderpass_key.depth_format);
        renderpass_key.resolve_depth_stencil = do_resolve_depth_stencil;

        self.discard_msaa_color =
            ENABLE_MSAA_RESOLVE_CONSUME && ENABLE_MSAA_COLOR_DISCARD && do_resolve_color;
        self.discard_msaa_depth_stencil = ENABLE_MSAA_RESOLVE_CONSUME
            && ENABLE_MSAA_DEPTH_STENCIL_DISCARD
            && do_resolve_depth_stencil;

        self.renderpass = render_pass_cache.get(&renderpass_key);
        self.render_area.width = self.render_area.width.min(width);
        self.render_area.height = self.render_area.height.min(height);
        let size = clamp_framebuffer_size(
            FramebufferSize {
                width: self.render_area.width,
                height: self.render_area.height,
                layers: self.layers,
            },
            FramebufferSize {
                width: device.get_max_framebuffer_width(),
                height: device.get_max_framebuffer_height(),
                layers: device.get_max_framebuffer_layers(),
            },
        );
        self.render_area = vk::Extent2D { width: size.width, height: size.height };
        self.layers = size.layers;

        if do_resolve_color {
            for index in 0..NUM_RT {
                let format = renderpass_key.color_formats[index];
                if format == PixelFormat::Invalid {
                    continue;
                }
                let vk_format =
                    maxwell_to_vk::surface_format(&device, FormatType::Optimal, true, format)
                        .format;
                let msaa_image = self.images[self.rt_map[index]];
                attachments.push(runtime.get_or_create_resolve_shadow(
                    scheduler,
                    memory_allocator,
                    msaa_image,
                    vk_format,
                    self.render_area,
                    self.layers,
                    vk::ImageAspectFlags::COLOR,
                ));
                self.resolve_shadow_images[self.num_resolve_shadows as usize] = msaa_image;
                self.resolve_shadow_flags
                    .push(Arc::clone(&runtime.resolve_shadows[&msaa_image].up_to_date));
                self.num_resolve_shadows += 1;
            }
        }

        if do_resolve_depth_stencil {
            let vk_format = maxwell_to_vk::surface_format(
                &device,
                FormatType::Optimal,
                true,
                renderpass_key.depth_format,
            )
            .format;
            attachments.push(runtime.get_or_create_resolve_shadow(
                scheduler,
                memory_allocator,
                depth_image,
                vk_format,
                self.render_area,
                self.layers,
                depth_aspect_mask,
            ));
            self.resolve_shadow_images[self.num_resolve_shadows as usize] = depth_image;
            self.resolve_shadow_flags
                .push(Arc::clone(&runtime.resolve_shadows[&depth_image].up_to_date));
            self.num_resolve_shadows += 1;
        }
        self.render_pass_key = renderpass_key;

        self.num_color_buffers = num_colors as u32;
        self.framebuffer = device
            .get_logical()
            .create_framebuffer(
                &vk::FramebufferCreateInfo {
                    render_pass: self.renderpass,
                    width: self.render_area.width,
                    height: self.render_area.height,
                    layers: self.layers,
                    ..Default::default()
                }
                .attachments(&attachments),
            )
            .expect("vkCreateFramebuffer");
    }

    #[must_use]
    pub fn handle(&self) -> vk::Framebuffer {
        *self.framebuffer
    }

    #[must_use]
    pub const fn render_pass(&self) -> vk::RenderPass {
        self.renderpass
    }

    #[must_use]
    pub const fn render_pass_key_base(&self) -> &RenderPassKey {
        &self.render_pass_key
    }

    #[must_use]
    pub const fn render_area(&self) -> vk::Extent2D {
        self.render_area
    }

    #[must_use]
    pub const fn layers(&self) -> u32 {
        self.layers
    }

    #[must_use]
    pub const fn samples(&self) -> vk::SampleCountFlags {
        self.samples
    }

    #[must_use]
    pub const fn num_color_buffers(&self) -> u32 {
        self.num_color_buffers
    }

    #[must_use]
    pub const fn num_images(&self) -> u32 {
        self.num_images
    }

    #[must_use]
    pub const fn images(&self) -> &[vk::Image; 9] {
        &self.images
    }

    #[must_use]
    pub const fn image_ranges(&self) -> &[vk::ImageSubresourceRange; 9] {
        &self.image_ranges
    }

    /// The attachment this framebuffer packs for a guest color slot, or None when the slot has no attachment: an unbound
    /// target, or one whose view creation failed.
    #[must_use]
    pub const fn color_attachment(&self, index: usize) -> Option<u32> {
        if index >= self.rt_map.len() || self.rt_map[index] >= self.num_images as usize {
            return None;
        }
        Some(self.rt_map[index] as u32)
    }

    #[must_use]
    pub fn has_aspect_color_bit(&self, index: usize) -> bool {
        self.color_attachment(index).is_some_and(|attachment| {
            self.image_ranges[attachment as usize].aspect_mask.contains(vk::ImageAspectFlags::COLOR)
        })
    }

    #[must_use]
    pub const fn has_aspect_depth_bit(&self) -> bool {
        self.has_depth
    }

    #[must_use]
    pub const fn has_aspect_stencil_bit(&self) -> bool {
        self.has_stencil
    }

    #[must_use]
    pub const fn is_rescaled(&self) -> bool {
        self.is_rescaled
    }

    /// A bound target whose view creation failed was left out, so the render pass no longer matches what pipelines were
    /// built for.
    #[must_use]
    pub const fn misses_attachment(&self) -> bool {
        self.misses_attachment
    }

    /// Its render pass resolves the MSAA color attachments (tilers).
    #[must_use]
    pub const fn resolves_color(&self) -> bool {
        self.render_pass_key.resolve_color
    }

    #[must_use]
    pub const fn discards_msaa_color(&self) -> bool {
        self.discard_msaa_color
    }

    #[must_use]
    pub const fn discards_msaa_depth_stencil(&self) -> bool {
        self.discard_msaa_depth_stencil
    }

    /// Records that a render pass has begun, so its resolve attachments will hold valid contents once it ends.
    pub fn mark_resolve_shadows_up_to_date(&self) {
        for up_to_date in &self.resolve_shadow_flags {
            up_to_date.store(true, Ordering::Relaxed);
        }
    }

    #[must_use]
    pub fn render_pass_variant(
        &self,
        render_pass_cache: &mut RenderPassCache,
        color_clear_mask: u32,
        depth_stencil_clear: bool,
        color_discard_mask: u32,
        depth_stencil_discard: bool,
    ) -> vk::RenderPass {
        if color_clear_mask == 0
            && !depth_stencil_clear
            && color_discard_mask == 0
            && !depth_stencil_discard
        {
            return self.renderpass;
        }
        const { assert!(NUM_RT <= 8) };
        let variant_key = color_clear_mask
            | (color_discard_mask << 8)
            | (u32::from(depth_stencil_clear) << 16)
            | (u32::from(depth_stencil_discard) << 17);
        let num_memoized_variants = self.num_memoized_variants.get() as usize;
        for index in 0..num_memoized_variants {
            if self.variant_keys[index].get() == variant_key {
                return self.variant_render_passes[index].get();
            }
        }
        let mut key = self.render_pass_key.clone();
        key.color_clear_mask = color_clear_mask;
        key.depth_stencil_clear = depth_stencil_clear;
        key.color_discard_mask = color_discard_mask;
        key.depth_stencil_discard = depth_stencil_discard;
        let variant = render_pass_cache.get(&key);
        if num_memoized_variants < self.variant_keys.len() {
            self.variant_keys[num_memoized_variants].set(variant_key);
            self.variant_render_passes[num_memoized_variants].set(variant);
            self.num_memoized_variants.set(num_memoized_variants as u32 + 1);
        }
        variant
    }
}

/// What a host image was made from, for NX2EMU_IMAGE_POOL: a destroyed image whose key equals a new one's is handed to it
/// instead of a new VkImage and allocation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ImagePoolKey {
    pub valid: bool,
    pub compression_disabled: bool,
    pub flags: vk::ImageCreateFlags,
    pub r#type: vk::ImageType,
    pub format: vk::Format,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub levels: u32,
    pub layers: u32,
    pub samples: vk::SampleCountFlags,
    pub tiling: vk::ImageTiling,
    pub usage: vk::ImageUsageFlags,
    /// Hash of the format list
    pub view_formats: u64,
}

/// Memory bound to the layers of a SparseLayers image. It has to be released after the images (`Image::destroy`).
#[derive(Default)]
struct SparseLayerMemory {
    /// `allocator != nullptr` in C++.
    has_allocator: bool,
    requirements: vk::MemoryRequirements,
    sparse: vk::SparseImageMemoryRequirements,
    /// Host level 0
    width: u32,
    height: u32,
    /// Host levels
    levels: u32,
    /// Sparse block, in texels
    tile_width: u32,
    tile_height: u32,
    /// One layer's levels before the mip tail, and its own tail
    layer_bytes: vk::DeviceSize,
    /// Per layer, None until bound
    layer_memory: Vec<Option<vma::Allocation>>,
    /// SparseTiles: per level before the mip tail, per sparse block (rows), None until bound
    level_tiles: Vec<Vec<Option<vma::Allocation>>>,
    /// SparseTiles: first level of the mip tail
    tail_level: u32,
    /// SparseTiles: the zeroed block every block without memory of its own is bound to, where the driver can't sample
    /// unbound memory
    zero_block: Option<vma::Allocation>,
    /// The mip tail all layers share, if one
    tail_memory: Option<vma::Allocation>,
    bound_bytes: vk::DeviceSize,
    warned: bool,
}

impl SparseLayerMemory {
    fn release(&mut self, allocator: &MemoryAllocator) {
        if !self.has_allocator {
            return;
        }
        for allocation in self.layer_memory.drain(..) {
            allocator.free_sparse_memory(allocation);
        }
        for tiles in self.level_tiles.drain(..) {
            for allocation in tiles {
                allocator.free_sparse_memory(allocation);
            }
        }
        allocator.free_sparse_memory(self.tail_memory.take());
        allocator.free_sparse_memory(self.zero_block.take());
    }
}

/// `vk::Image Image::*current_image`.
#[derive(Clone, Copy, PartialEq, Eq)]
enum CurrentImage {
    OriginalImage,
    ScaledImage,
}

/// The fields are dropped in this order: what is made from the images goes before them.
pub struct Image {
    pub base: ImageBase,

    pub allocation_tick: u64,

    /// `runtime->device` in C++. A null image has none.
    device: Option<Arc<Device>>,

    scale_framebuffer: Option<Framebuffer>,
    normal_framebuffer: Option<Framebuffer>,
    scale_view: Option<Box<ImageView>>,
    normal_view: Option<Box<ImageView>>,

    storage_image_views: Vec<vkw::ImageView>,
    raw_storage_image_views: Vec<vkw::ImageView>,
    /// By host level * layers + layer
    storage_layer_views: Vec<vkw::ImageView>,

    pub(crate) compute_unswizzle_buffer: vkw::Buffer,
    pub(crate) compute_unswizzle_buffer_size: vk::DeviceSize,
    pub(crate) has_compute_unswizzle_buffer: bool,

    current_image: CurrentImage,
    original_image: vkw::Image,
    scaled_image: vkw::Image,
    original_reuse_key: TransientImageReuseKey,
    scaled_reuse_key: TransientImageReuseKey,

    sparse_layers: SparseLayerMemory,

    /// Describes original_image: `make_image` fills it while making that
    pool_key: ImagePoolKey,
    pool_allowed: bool,

    aspect_mask: vk::ImageAspectFlags,
    initialized: bool,
}

impl Deref for Image {
    type Target = ImageBase;

    fn deref(&self) -> &ImageBase {
        &self.base
    }
}

impl DerefMut for Image {
    fn deref_mut(&mut self) -> &mut ImageBase {
        &mut self.base
    }
}

impl Image {
    fn empty(base: ImageBase, device: Option<Arc<Device>>) -> Self {
        Self {
            base,
            allocation_tick: 0,
            device,
            scale_framebuffer: None,
            normal_framebuffer: None,
            scale_view: None,
            normal_view: None,
            storage_image_views: Vec::new(),
            raw_storage_image_views: Vec::new(),
            storage_layer_views: Vec::new(),
            compute_unswizzle_buffer: vkw::Buffer::default(),
            compute_unswizzle_buffer_size: 0,
            has_compute_unswizzle_buffer: false,
            current_image: CurrentImage::OriginalImage,
            original_image: vkw::Image::default(),
            scaled_image: vkw::Image::default(),
            original_reuse_key: TransientImageReuseKey::default(),
            scaled_reuse_key: TransientImageReuseKey::default(),
            sparse_layers: SparseLayerMemory::default(),
            pool_key: ImagePoolKey::default(),
            pool_allowed: false,
            aspect_mask: vk::ImageAspectFlags::empty(),
            initialized: false,
        }
    }

    /// `Image(const VideoCommon::NullImageParams&)`.
    #[must_use]
    pub fn new_null(_params: &NullImageParams) -> Self {
        Self::empty(ImageBase::null(), None)
    }

    #[must_use]
    pub fn new(
        runtime: &mut TextureCacheRuntime,
        scheduler: &mut Scheduler,
        memory_allocator: &MemoryAllocator,
        info: &ImageInfo,
        gpu_addr: GPUVAddr,
        cpu_addr: VAddr,
    ) -> Self {
        let device_arc = Arc::clone(&runtime.device);
        let device: &Device = &device_arc;
        let mut image =
            Self::empty(ImageBase::new(info, gpu_addr, cpu_addr), Some(Arc::clone(&device_arc)));
        // The base's constructor may have changed its copy.
        let info = image.info.clone();
        let info = &info;
        image.aspect_mask = image_aspect_mask(info.format);

        let layered = uses_sparse_layers(device, &runtime.sparse_regions, info, gpu_addr);
        let sparse_tiles = uses_sparse_tiles(device, &runtime.sparse_regions, info, gpu_addr);
        let unwritten = !layered
            && !sparse_tiles
            && is_unwritten_sparse(device, &runtime.sparse_regions, info, gpu_addr);
        let view_formats: &[vk::Format] =
            if is_huge_astc_array(device, info) || is_uneven_mip_rgba8_astc(device, info) {
                &HUGE_ASTC_VIEW_FORMATS
            } else if is_opaque_bc1_astc(device, info) {
                &OPAQUE_ASTC_VIEW_FORMATS
            } else {
                runtime.view_formats(info.format)
            };
        let format_override = astc_host_format(device, info);
        let make = |image: &mut Self, host: &ImageInfo, sparse: bool, aliased: bool| {
            // Each call leaves pool_key describing the image it returns, or invalid for an unbacked one, so the key always
            // matches whichever of these ends up as original_image.
            // An image of 64 MiB or more in guest memory does not take from the pool (the pool's key is the host shape
            // alone, which a smaller image may share). It still gets its key, so that the pool declines and counts it when
            // it is destroyed.
            let may_take = ImagePool::keeps_guest_size(image.guest_size_bytes);
            make_image(
                device,
                memory_allocator,
                host,
                view_formats,
                MakeImageOptions {
                    format_override,
                    unbacked: sparse,
                    aliased,
                    may_fail: true,
                    pool_key: Some(&mut image.pool_key),
                    taken: Some(&mut image.base.recycled),
                    may_take,
                },
            )
        };
        let host = trimmed_host_info(device, info, &mut image.host_level_offset);
        if !layered && !sparse_tiles && !unwritten {
            image.original_image = runtime.acquire_depth_image(&host);
            if format_override.is_none() && runtime.transient_image_reuse_enabled() {
                image.original_reuse_key =
                    make_transient_image_reuse_key(device, &host, view_formats);
                if image.original_image.is_null() && image.original_reuse_key.is_valid() {
                    image.original_image =
                        runtime.acquire_transient_image(&image.original_reuse_key);
                }
            }
            if image.original_image.is_some() {
                image.recycled = true;
            }
        }
        if image.original_image.is_null() {
            image.original_image = make(
                &mut image,
                &host,
                layered || sparse_tiles || unwritten,
                sparse_tiles && sparse_tiles_mode_of(device) == SparseTilesMode::Aliased,
            );
        }
        if image.original_image.is_unbacked() {
            if layered && image.init_sparse_layers() {
                image.flags |= ImageFlagBits::Unbacked | ImageFlagBits::SparseLayers;
            } else if sparse_tiles && image.init_sparse_tiles(scheduler, memory_allocator) {
                image.flags |= ImageFlagBits::Unbacked | ImageFlagBits::SparseTiles;
            } else if unwritten {
                image.flags |= ImageFlagBits::Unbacked | ImageFlagBits::UnwrittenSparse;
            } else {
                image.original_image = vkw::Image::default();
                image.sparse_layers.release(memory_allocator);
                image.original_image = make(&mut image, &host, false, false);
            }
        }
        if image.out_of_memory()
            && can_compact_layers(device, &runtime.sparse_regions, info, gpu_addr)
        {
            let host_levels = host_mip_count(info);
            let first_level = unbacked_fallback::compact_first_mip(
                info.size.width,
                info.size.height,
                host_levels,
                info.resources.layers as u32,
                default_block_width(info.format),
                default_block_height(info.format),
            );
            for level in first_level..host_levels {
                let mut compact = host.clone();
                compact.size.width = (info.size.width >> level).max(1);
                compact.size.height = (info.size.height >> level).max(1);
                compact.resources.levels = (host_levels - level) as i32;
                image.original_image = make(&mut image, &compact, false, false);
                if image.original_image.is_some() {
                    image.host_level_offset = level;
                    image.flags |= ImageFlagBits::CompactLayers;
                    log_warning!(
                        "{} array at {:#x}: keeping mips {}+ ({}x{}, {} layers) in backed memory",
                        if is_pixel_format_astc(info.format) { "ASTC" } else { "BC6H" },
                        gpu_addr,
                        level,
                        compact.size.width,
                        compact.size.height,
                        compact.resources.layers
                    );
                    break;
                }
            }
        }
        if image.out_of_memory() {
            return image;
        }
        if image.host_level_offset != 0 {
            image.flags |= ImageFlagBits::TrimmedLevels;
        }
        if image.host_level_offset == 0
            && info.r#type == ImageType::E2D
            && info.resources.layers > 1
            && u64::from(info.size.width)
                * u64::from(info.size.height)
                * u64::from(info.size.depth)
                * info.resources.layers as u64
                > unbacked_fallback::MAX_BACKED_IMAGE_TEXELS
        {
            // Backed densely only because the allocator admitted it (nothing sparse could hold it, and a discrete card would
            // have rejected it): stream its layers instead of re-uploading all of it whenever the guest writes one.
            image.flags |= ImageFlagBits::StreamedLayers;
        }
        if is_huge_astc_array(device, info) {
            image.flags |= ImageFlagBits::AcceleratedUpload;
            image.flags |= ImageFlagBits::Converted;
            image.flags |= ImageFlagBits::CostlyLoad;
        } else if is_pixel_format_astc(info.format) && !device.is_optimal_astc_supported() {
            match settings::values.accelerate_astc {
                AstcDecodeMode::Gpu => {
                    if will_use_accelerated_astc_decode(device, info)
                        || will_use_gpu_bcn_transcode(device, info)
                    {
                        image.flags |= ImageFlagBits::AcceleratedUpload;
                    }
                    if is_uneven_mip_rgba8_astc(device, info) {
                        static UNEVEN_IMAGES: AtomicU32 = AtomicU32::new(0);
                        let count = UNEVEN_IMAGES.fetch_add(1, Ordering::Relaxed) + 1;
                        if count <= 4 || (count & (count - 1)) == 0 {
                            log_info!(
                                "ASTC {}x{}x{} with {} levels kept as RGBA8 (uneven BC block mips), {} images so far",
                                info.size.width,
                                info.size.height,
                                info.resources.layers,
                                info.resources.levels,
                                count
                            );
                        }
                    }
                }
                AstcDecodeMode::CpuAsynchronous => {
                    image.flags |= ImageFlagBits::AsynchronousDecode;
                }
                AstcDecodeMode::Cpu => {}
            }
            image.flags |= ImageFlagBits::Converted;
            image.flags |= ImageFlagBits::CostlyLoad;
        }
        if is_pixel_format_bcn(info.format) && !device.is_optimal_bcn_supported() {
            image.flags |= ImageFlagBits::Converted;
            image.flags |= ImageFlagBits::CostlyLoad;
        }
        if device.names_objects() {
            image.original_image.set_object_name_ext(&formatter::name_image(&image.base));
        }
        image.current_image = CurrentImage::OriginalImage;
        let host_levels = host_mip_count(info) - image.host_level_offset;
        image.storage_image_views.resize_with(host_levels as usize, Default::default);
        if will_use_accelerated_astc_decode(device, info) {
            let logical = device.get_logical();
            let storage_format = vk::Format::A8B8G8R8_UNORM_PACK32;
            for level in 0..host_levels {
                image.storage_image_views[level as usize] = make_storage_view(
                    logical,
                    level,
                    *image.original_image,
                    storage_format,
                    0,
                    vk::REMAINING_ARRAY_LAYERS,
                    vk::ImageUsageFlags::STORAGE,
                );
            }
        }
        image
    }

    /// `~Image`. It reaches the runtime, the scheduler and the allocator, so the owner calls it where C++ destroys an image.
    pub fn destroy(
        mut self,
        runtime: &mut TextureCacheRuntime,
        scheduler: &Scheduler,
        memory_allocator: &MemoryAllocator,
    ) {
        if self.device.is_some() {
            if self.original_image.is_some() {
                runtime.invalidate_depth_feedback(*self.original_image);
                if ENABLE_MSAA_RESOLVE_CONSUME {
                    runtime.erase_resolve_shadow(scheduler, *self.original_image);
                }
            }
            if self.scaled_image.is_some() {
                runtime.invalidate_depth_feedback(*self.scaled_image);
                if ENABLE_MSAA_RESOLVE_CONSUME {
                    runtime.erase_resolve_shadow(scheduler, *self.scaled_image);
                }
            }
        }
        if self.pool_allowed
            && self.pool_key.valid
            && self.original_image.is_some()
            && !self.original_image.is_unbacked()
            && image_pool_enabled()
        {
            let size = self.original_image.get_memory_block().size;
            get_image_pool().put(
                &self.pool_key,
                std::mem::take(&mut self.original_image),
                size,
                self.guest_size_bytes,
            );
        }
        let mut sparse_layers = std::mem::take(&mut self.sparse_layers);
        drop(self);
        sparse_layers.release(memory_allocator);
    }

    pub fn recycle_depth_image(
        &mut self,
        runtime: &mut TextureCacheRuntime,
        scheduler: &Scheduler,
        pool: &mut DepthImageReusePool<vkw::Image>,
    ) {
        let Some(key) = depth_image_key(&self.info) else {
            return;
        };
        if self.host_level_offset != 0
            || (self.flags & (ImageFlagBits::Remapped | ImageFlagBits::Sparse)).any()
        {
            return;
        }
        if self.original_image.is_null()
            || self.original_image.is_unbacked()
            || self.sparse_layers.has_allocator
            || self.scaled_image.is_some()
            || self.compute_unswizzle_buffer.is_some()
            || self.scale_framebuffer.is_some()
            || self.normal_framebuffer.is_some()
            || self.scale_view.is_some()
            || self.normal_view.is_some()
        {
            return;
        }
        let has_view = |view: &vkw::ImageView| view.is_some();
        if self.storage_image_views.iter().any(has_view)
            || self.raw_storage_image_views.iter().any(has_view)
            || self.storage_layer_views.iter().any(has_view)
        {
            return;
        }
        let memory = self.original_image.get_memory_block();
        let handle = *self.original_image;
        let mut resource = Some(std::mem::take(&mut self.original_image));
        let recycled = pool.recycle(key, &mut resource, memory.size.max(memory.block_size));
        self.original_image = resource.unwrap_or_default();
        if recycled && ENABLE_MSAA_RESOLVE_CONSUME {
            runtime.erase_resolve_shadow(scheduler, handle);
        }
    }

    pub fn recycle_transient_images(
        &mut self,
        runtime: &mut TextureCacheRuntime,
        scheduler: &Scheduler,
        pool: &mut TransientImageReusePool<vkw::Image>,
    ) {
        if self.host_level_offset != 0
            || (self.flags
                & (ImageFlagBits::Remapped | ImageFlagBits::Sparse | ImageFlagBits::Unbacked))
                .any()
            || self.sparse_layers.has_allocator
            || self.compute_unswizzle_buffer.is_some()
        {
            return;
        }
        let can_original = self.original_image.is_some()
            && !self.original_image.is_unbacked()
            && self.original_reuse_key.is_valid();
        let can_scaled = self.scaled_image.is_some()
            && !self.scaled_image.is_unbacked()
            && self.scaled_reuse_key.is_valid();
        if !can_original && !can_scaled {
            return;
        }
        // Destroy views and framebuffers attached to these images before pooling the VkImage handles.
        self.scale_framebuffer = None;
        self.normal_framebuffer = None;
        self.scale_view = None;
        self.normal_view = None;
        self.storage_image_views.clear();
        self.raw_storage_image_views.clear();
        self.storage_layer_views.clear();

        if can_original {
            let memory = self.original_image.get_memory_block();
            let handle = *self.original_image;
            let mut resource = Some(std::mem::take(&mut self.original_image));
            let recycled = pool.recycle(&self.original_reuse_key, &mut resource, memory.size);
            self.original_image = resource.unwrap_or_default();
            if recycled && ENABLE_MSAA_RESOLVE_CONSUME && self.device.is_some() {
                runtime.erase_resolve_shadow(scheduler, handle);
            }
        }
        if can_scaled {
            let memory = self.scaled_image.get_memory_block();
            let handle = *self.scaled_image;
            let mut resource = Some(std::mem::take(&mut self.scaled_image));
            let recycled = pool.recycle(&self.scaled_reuse_key, &mut resource, memory.size);
            self.scaled_image = resource.unwrap_or_default();
            if recycled && ENABLE_MSAA_RESOLVE_CONSUME && self.device.is_some() {
                runtime.erase_resolve_shadow(scheduler, handle);
            }
        }
    }

    fn device(&self) -> &Arc<Device> {
        self.device.as_ref().expect("a null image has no device")
    }

    fn current(&self) -> &vkw::Image {
        match self.current_image {
            CurrentImage::OriginalImage => &self.original_image,
            CurrentImage::ScaledImage => &self.scaled_image,
        }
    }

    /// The texture cache sentenced it until the host GPU is done with it: once destroyed, its host image may go to the pool
    /// (NX2EMU_IMAGE_POOL).
    pub fn allow_pooling(&mut self) {
        self.pool_allowed = true;
    }

    /// No memory was left to make it: the texture cache drops it instead of using it.
    #[must_use]
    pub fn out_of_memory(&self) -> bool {
        self.original_image.is_null() && self.info.r#type != ImageType::Buffer
    }

    #[must_use]
    pub fn handle(&self) -> vk::Image {
        **self.current()
    }

    #[must_use]
    pub const fn aspect_mask(&self) -> vk::ImageAspectFlags {
        self.aspect_mask
    }

    #[must_use]
    pub fn usage_flags(&self) -> vk::ImageUsageFlags {
        self.current().usage_flags()
    }

    /// Where the image's memory lies, for the collector (`TextureCache::run_garbage_collector`).
    #[must_use]
    pub fn memory_block(&self) -> vkw::MemoryBlock {
        self.original_image.get_memory_block()
    }

    /// Returns true when the image is already initialized
    #[must_use]
    pub const fn is_initialized(&self) -> bool {
        self.initialized
    }

    /// Returns true when the image is already initialized and mark it as initialized
    #[must_use]
    pub fn exchange_initialization(&mut self) -> bool {
        std::mem::replace(&mut self.initialized, true)
    }

    /// SparseTiles images: the host sparse block, in texels, and the first level of the mip tail.
    #[must_use]
    pub const fn sparse_tile_width(&self) -> u32 {
        self.sparse_layers.tile_width
    }
    #[must_use]
    pub const fn sparse_tile_height(&self) -> u32 {
        self.sparse_layers.tile_height
    }
    #[must_use]
    pub const fn sparse_tail_level(&self) -> i32 {
        self.sparse_layers.tail_level as i32
    }

    /// SparseTiles images whose blocks without memory of their own share one zeroed block.
    #[must_use]
    pub const fn sparse_tiles_share_zero_block(&self) -> bool {
        self.sparse_layers.zero_block.is_some()
    }

    /// Device memory `bind_layers` has bound to the image's layers (an unbacked image has no other).
    #[must_use]
    pub const fn sparse_bound_bytes(&self) -> u64 {
        self.sparse_layers.bound_bytes
    }

    pub(crate) fn allocate_compute_unswizzle_buffer(
        &mut self,
        memory_allocator: &MemoryAllocator,
        max_slices: u32,
    ) {
        let block_bytes = bytes_per_block(self.info.format); // 8 for BC1, 16 for BC6H
        let block_width = 4;
        let block_height = 4;

        // BCn is 4x4x1 blocks
        let blocks_x = (self.info.size.width + block_width - 1) / block_width;
        let blocks_y = (self.info.size.height + block_height - 1) / block_height;
        let blocks_z = max_slices.min(self.info.size.depth);

        let block_count = u64::from(blocks_x) * u64::from(blocks_y) * u64::from(blocks_z);

        let required_size: vk::DeviceSize = block_count * u64::from(block_bytes);
        if self.has_compute_unswizzle_buffer && required_size <= self.compute_unswizzle_buffer_size
        {
            return;
        }

        self.compute_unswizzle_buffer_size = required_size;

        let ci = vk::BufferCreateInfo {
            size: self.compute_unswizzle_buffer_size,
            usage: vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC,
            sharing_mode: vk::SharingMode::EXCLUSIVE,
            ..Default::default()
        };

        self.compute_unswizzle_buffer =
            memory_allocator.create_buffer(&ci, MemoryUsage::DeviceLocal).expect("CreateBuffer");

        self.has_compute_unswizzle_buffer = true;
    }

    #[allow(clippy::too_many_arguments)]
    pub fn upload_memory(
        &mut self,
        runtime: &mut TextureCacheRuntime,
        scheduler: &mut Scheduler,
        state_tracker: &mut StateTracker,
        memory_allocator: &MemoryAllocator,
        blit_image_helper: &mut BlitImageHelper,
        render_pass_cache: &mut RenderPassCache,
        buffer: vk::Buffer,
        offset: vk::DeviceSize,
        copies: &[BufferImageCopy],
    ) {
        let mut host_copies: Vec<BufferImageCopy> = Vec::new();
        let mut copies = copies;
        if self.host_mip_levels() < self.info.resources.levels as u32 {
            append_host_mip_entries(copies, &mut host_copies, self.host_mip_levels(), |copy| {
                copy.image_subresource.base_level
            });
            copies = &host_copies;
            if copies.is_empty() {
                return;
            }
        }

        // TODO: Move this to another API
        if ENABLE_MSAA_RESOLVE_CONSUME && self.device.is_some() {
            runtime.invalidate_resolve_shadow(self.handle());
        }
        let is_rescaled = (self.flags & ImageFlagBits::Rescaled).any();
        if is_rescaled {
            self.scale_down(
                runtime,
                scheduler,
                state_tracker,
                memory_allocator,
                blit_image_helper,
                render_pass_cache,
                true,
            );
        }

        let msaa_upload_is_depth = self.aspect_mask.contains(vk::ImageAspectFlags::DEPTH);
        let wants_msaa_upload = self.info.num_samples > 1
            && (self.aspect_mask.contains(vk::ImageAspectFlags::COLOR) || msaa_upload_is_depth);

        if wants_msaa_upload {
            let msaa_upload_copies_stencil = msaa_upload_is_depth
                && self.aspect_mask.contains(vk::ImageAspectFlags::STENCIL)
                && runtime.device.is_ext_shader_stencil_export_supported();
            let mut upload_aspect_mask = self.aspect_mask;
            if msaa_upload_is_depth {
                upload_aspect_mask = vk::ImageAspectFlags::DEPTH;
                if msaa_upload_copies_stencil {
                    upload_aspect_mask |= vk::ImageAspectFlags::STENCIL;
                }
            }
            let image_ci = make_msaa_scratch_image_create_info(
                &runtime.device,
                &self.info,
                vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED,
            );
            let temp_vk_image =
                runtime.acquire_msaa_scratch_image(scheduler, memory_allocator, &image_ci);

            scheduler.request_outside_render_pass_operation_context();
            let vk_copies =
                transform_buffer_image_copies(copies, offset as usize, upload_aspect_mask);
            let src_buffer = buffer;
            let vk_aspect_mask = upload_aspect_mask;

            scheduler.record(move |cmdbuf| {
                copy_buffer_to_image(
                    cmdbuf,
                    src_buffer,
                    temp_vk_image,
                    vk_aspect_mask,
                    false,
                    &vk_copies,
                );
            });

            let (samples_x, samples_y) = samples_log2(self.info.num_samples as i32);
            let mut image_copies: Vec<ImageCopy> = Vec::with_capacity(copies.len());
            for copy in copies {
                image_copies.push(ImageCopy {
                    src_offset: Offset3D { x: 0, y: 0, z: 0 },
                    dst_offset: Offset3D {
                        x: copy.image_offset.x >> samples_x,
                        y: copy.image_offset.y >> samples_y,
                        z: copy.image_offset.z,
                    },
                    src_subresource: copy.image_subresource,
                    dst_subresource: copy.image_subresource,
                    extent: Extent3D {
                        width: copy.image_extent.width >> samples_x,
                        height: copy.image_extent.height >> samples_y,
                        depth: copy.image_extent.depth,
                    },
                });
            }

            if msaa_upload_is_depth {
                blit_image_helper.copy_msaa_depth(
                    scheduler,
                    state_tracker,
                    render_pass_cache,
                    self.handle(),
                    self.info.format,
                    temp_vk_image,
                    self.info.format,
                    self.info.num_samples,
                    &image_copies,
                    msaa_upload_copies_stencil,
                    false,
                );
            } else {
                blit_image_helper.copy_msaa(
                    scheduler,
                    state_tracker,
                    render_pass_cache,
                    self.handle(),
                    self.info.format,
                    temp_vk_image,
                    self.info.format,
                    self.info.num_samples,
                    &image_copies,
                    false,
                );
            }
            self.initialized = true;
            runtime.release_msaa_scratch_image(scheduler, temp_vk_image);

            if is_rescaled {
                self.scale_up(
                    runtime,
                    scheduler,
                    state_tracker,
                    memory_allocator,
                    blit_image_helper,
                    render_pass_cache,
                    false,
                );
            }
            return;
        }

        if self.info.num_samples > 1 {
            if is_rescaled {
                self.scale_up(
                    runtime,
                    scheduler,
                    state_tracker,
                    memory_allocator,
                    blit_image_helper,
                    render_pass_cache,
                    false,
                );
            }
            return;
        }

        scheduler.request_outside_render_pass_operation_context();
        let vk_copies = transform_buffer_image_copies(copies, offset as usize, self.aspect_mask);
        let src_buffer = buffer;
        let vk_image = *self.original_image;
        let vk_aspect_mask = self.aspect_mask;
        let compact = (self.flags & ImageFlagBits::CompactLayers).any();
        if compact {
            runtime.transition_image_layout(scheduler, self);
        }
        // Marked initialized only once the copy is recorded, as transition_image_layout does: the capture of vk_copies can
        // allocate and record can fail to, and an image marked before would keep that mark with its layout still undefined,
        // so that the recovery's transition and any later copy would take it for GENERAL.
        let was_initialized = self.initialized;
        scheduler.record(move |cmdbuf| {
            copy_buffer_to_image(
                cmdbuf,
                src_buffer,
                vk_image,
                vk_aspect_mask,
                was_initialized,
                &vk_copies,
            );
        });
        self.initialized = true;

        if is_rescaled {
            self.scale_up(
                runtime,
                scheduler,
                state_tracker,
                memory_allocator,
                blit_image_helper,
                render_pass_cache,
                false,
            );
        }
    }

    /// `UploadMemory(const StagingBufferRef&, copies)`.
    #[allow(clippy::too_many_arguments)]
    pub fn upload_memory_staging(
        &mut self,
        runtime: &mut TextureCacheRuntime,
        scheduler: &mut Scheduler,
        state_tracker: &mut StateTracker,
        memory_allocator: &MemoryAllocator,
        blit_image_helper: &mut BlitImageHelper,
        render_pass_cache: &mut RenderPassCache,
        map: &StagingBufferRef,
        copies: &[BufferImageCopy],
    ) {
        self.upload_memory(
            runtime,
            scheduler,
            state_tracker,
            memory_allocator,
            blit_image_helper,
            render_pass_cache,
            map.buffer,
            map.offset,
            copies,
        );
    }

    #[must_use]
    fn packed_depth_stencil_host_format(&self) -> vk::Format {
        if self.info.num_samples != 1
            || (self.info.format != PixelFormat::S8_UINT_D24_UNORM
                && self.info.format != PixelFormat::D24_UNORM_S8_UINT)
        {
            return vk::Format::UNDEFINED;
        }
        let format = maxwell_to_vk::surface_format(
            self.device(),
            FormatType::Optimal,
            false,
            self.info.format,
        )
        .format;
        if format == vk::Format::D24_UNORM_S8_UINT || format == vk::Format::D32_SFLOAT_S8_UINT {
            format
        } else {
            vk::Format::UNDEFINED
        }
    }

    #[must_use]
    pub fn can_pack_depth_stencil(&self) -> bool {
        self.packed_depth_stencil_host_format() != vk::Format::UNDEFINED
    }

    #[allow(clippy::too_many_arguments)]
    pub fn download_memory(
        &mut self,
        runtime: &mut TextureCacheRuntime,
        scheduler: &mut Scheduler,
        state_tracker: &mut StateTracker,
        memory_allocator: &MemoryAllocator,
        staging_buffer_pool: &mut StagingBufferPool,
        blit_image_helper: &mut BlitImageHelper,
        render_pass_cache: &mut RenderPassCache,
        descriptor_pool: &mut DescriptorPool,
        compute_pass_descriptor_queue: &mut ComputePassDescriptorQueue,
        buffer: vk::Buffer,
        offset: usize,
        copies: &[BufferImageCopy],
    ) {
        self.download_memory_buffers(
            runtime,
            scheduler,
            state_tracker,
            memory_allocator,
            staging_buffer_pool,
            blit_image_helper,
            render_pass_cache,
            descriptor_pool,
            compute_pass_descriptor_queue,
            &[buffer],
            &[offset],
            copies,
            None,
        );
    }

    /// `DownloadMemory(std::span<VkBuffer>, std::span<size_t>, copies, stencil_low_override)`.
    #[allow(clippy::too_many_arguments)]
    pub fn download_memory_buffers(
        &mut self,
        runtime: &mut TextureCacheRuntime,
        scheduler: &mut Scheduler,
        state_tracker: &mut StateTracker,
        memory_allocator: &MemoryAllocator,
        staging_buffer_pool: &mut StagingBufferPool,
        blit_image_helper: &mut BlitImageHelper,
        render_pass_cache: &mut RenderPassCache,
        descriptor_pool: &mut DescriptorPool,
        compute_pass_descriptor_queue: &mut ComputePassDescriptorQueue,
        buffers_span: &[vk::Buffer],
        offsets_span: &[usize],
        copies: &[BufferImageCopy],
        stencil_low_override: Option<bool>,
    ) {
        let mut host_copies: Vec<BufferImageCopy> = Vec::new();
        let mut copies = copies;
        if self.host_mip_levels() < self.info.resources.levels as u32 {
            append_host_mip_entries(copies, &mut host_copies, self.host_mip_levels(), |copy| {
                copy.image_subresource.base_level
            });
            copies = &host_copies;
        }
        if copies.is_empty() {
            return;
        }

        if self.original_image.is_null() {
            log_error!(
                "Missing image at download: gpu={:#x}, cpu={:#x}, type={:?}, format={:?}, flags={:?}, size={}, \
                 dimensions={}x{}",
                self.gpu_addr,
                self.cpu_addr,
                self.info.r#type,
                self.info.format,
                self.flags,
                self.unswizzled_size_bytes,
                self.info.size.width,
                self.info.size.height
            );
        }
        let is_rescaled = (self.flags & ImageFlagBits::Rescaled).any();
        if is_rescaled {
            self.scale_down(
                runtime,
                scheduler,
                state_tracker,
                memory_allocator,
                blit_image_helper,
                render_pass_cache,
                false,
            );
        }
        let whole = subresource_range(
            self.aspect_mask,
            0,
            vk::REMAINING_MIP_LEVELS,
            0,
            vk::REMAINING_ARRAY_LAYERS,
        );
        // The same barriers and copies stand twice in C++, for the scratch image and for the image itself.
        let copy_image_to_buffers =
            move |cmdbuf: vkw::CommandBuffer,
                  image: vk::Image,
                  buffers: &[vk::Buffer],
                  vk_copies: &[Vec<vk::BufferImageCopy>]| {
                let read_barrier = image_memory_barrier(
                    vk::AccessFlags::MEMORY_WRITE,
                    vk::AccessFlags::TRANSFER_READ,
                    vk::ImageLayout::GENERAL,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    image,
                    whole,
                );
                cmdbuf.pipeline_barrier(
                    PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[read_barrier],
                );

                for index in 0..buffers.len() {
                    cmdbuf.copy_image_to_buffer(
                        image,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        buffers[index],
                        &vk_copies[index],
                    );
                }

                let memory_write_barrier = memory_barrier(
                    vk::AccessFlags::MEMORY_WRITE,
                    vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE,
                );
                let image_write_barrier = image_memory_barrier(
                    vk::AccessFlags::empty(),
                    vk::AccessFlags::MEMORY_WRITE,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    vk::ImageLayout::GENERAL,
                    image,
                    whole,
                );
                cmdbuf.pipeline_barrier(
                    vk::PipelineStageFlags::TRANSFER,
                    PIPELINE_STAGE_GRAPHICS_COMPUTE,
                    vk::DependencyFlags::empty(),
                    &[memory_write_barrier],
                    &[],
                    &[image_write_barrier],
                );
            };

        if self.info.num_samples > 1 {
            if runtime.can_download_msaa(&self.info) {
                let msaa_download_is_depth = self.aspect_mask.contains(vk::ImageAspectFlags::DEPTH);
                let msaa_download_copies_stencil = msaa_download_is_depth
                    && self.aspect_mask.contains(vk::ImageAspectFlags::STENCIL)
                    && runtime.device.is_ext_shader_stencil_export_supported();
                let mut scratch_usage = vk::ImageUsageFlags::TRANSFER_SRC;
                if msaa_download_is_depth {
                    scratch_usage |= vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT;
                } else {
                    scratch_usage |= vk::ImageUsageFlags::COLOR_ATTACHMENT;
                }
                let image_ci =
                    make_msaa_scratch_image_create_info(&runtime.device, &self.info, scratch_usage);
                let temp_vk_image =
                    runtime.acquire_msaa_scratch_image(scheduler, memory_allocator, &image_ci);

                let attachment_access = if msaa_download_is_depth {
                    vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ
                        | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE
                } else {
                    vk::AccessFlags::COLOR_ATTACHMENT_READ | vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                };
                let attachment_stage = if msaa_download_is_depth {
                    vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS
                        | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS
                } else {
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                };

                scheduler.request_outside_render_pass_operation_context();
                scheduler.record(move |cmdbuf| {
                    let init_barrier = image_memory_barrier(
                        vk::AccessFlags::empty(),
                        attachment_access,
                        vk::ImageLayout::UNDEFINED,
                        vk::ImageLayout::GENERAL,
                        temp_vk_image,
                        whole,
                    );
                    cmdbuf.pipeline_barrier(
                        vk::PipelineStageFlags::TOP_OF_PIPE,
                        attachment_stage,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        &[init_barrier],
                    );
                });

                let image_copies: Vec<ImageCopy> = copies
                    .iter()
                    .map(|copy| ImageCopy {
                        src_offset: copy.image_offset,
                        dst_offset: copy.image_offset,
                        src_subresource: copy.image_subresource,
                        dst_subresource: copy.image_subresource,
                        extent: copy.image_extent,
                    })
                    .collect();

                if msaa_download_is_depth {
                    blit_image_helper.copy_msaa_depth(
                        scheduler,
                        state_tracker,
                        render_pass_cache,
                        temp_vk_image,
                        self.info.format,
                        self.handle(),
                        self.info.format,
                        self.info.num_samples,
                        &image_copies,
                        msaa_download_copies_stencil,
                        true,
                    );
                } else {
                    blit_image_helper.copy_msaa(
                        scheduler,
                        state_tracker,
                        render_pass_cache,
                        temp_vk_image,
                        self.info.format,
                        self.handle(),
                        self.info.format,
                        self.info.num_samples,
                        &image_copies,
                        true,
                    );
                }

                let buffers = buffers_span.to_vec();
                let vk_copies: Vec<Vec<vk::BufferImageCopy>> = (0..buffers_span.len())
                    .map(|index| {
                        transform_buffer_image_copies(copies, offsets_span[index], self.aspect_mask)
                    })
                    .collect();

                scheduler.request_outside_render_pass_operation_context();
                scheduler.record(move |cmdbuf| {
                    copy_image_to_buffers(cmdbuf, temp_vk_image, &buffers, &vk_copies);
                });
                runtime.release_msaa_scratch_image(scheduler, temp_vk_image);
            }
            if is_rescaled {
                self.scale_up(
                    runtime,
                    scheduler,
                    state_tracker,
                    memory_allocator,
                    blit_image_helper,
                    render_pass_cache,
                    true,
                );
            }
            return;
        }

        let mut buffers: Vec<vk::Buffer> = Vec::new();
        let mut vk_copies: Vec<Vec<vk::BufferImageCopy>> = Vec::new();
        let packed_format = self.packed_depth_stencil_host_format();
        let mut scratch = None;
        let mut planes: Vec<D24S8DownloadPlanes> = Vec::new();
        let mut packed_copies: Vec<vk::BufferImageCopy> = Vec::new();
        if packed_format != vk::Format::UNDEFINED {
            packed_copies = transform_buffer_image_copies(copies, 0, vk::ImageAspectFlags::DEPTH);
            let alignment = runtime.device.get_storage_buffer_alignment().max(4);
            let mut size: vk::DeviceSize = 0;
            for copy in &packed_copies {
                let plane = split_d24s8_download(*copy, size, alignment);
                size = plane.end();
                planes.push(plane);
            }
            let request = staging_buffer_pool.request(
                memory_allocator,
                scheduler,
                size as usize,
                MemoryUsage::DeviceLocal,
                false,
            );
            buffers.push(request.buffer);
            let mut regions = Vec::new();
            for plane in &planes {
                for mut copy in plane.copies {
                    copy.buffer_offset += request.offset;
                    regions.push(copy);
                }
            }
            vk_copies.push(regions);
            scratch = Some(request);
        } else {
            for index in 0..buffers_span.len() {
                buffers.push(buffers_span[index]);
                vk_copies.push(transform_buffer_image_copies(
                    copies,
                    offsets_span[index],
                    self.aspect_mask,
                ));
            }
        }
        scheduler.request_outside_render_pass_operation_context();
        let image = *self.original_image;
        scheduler.record(move |cmdbuf| {
            copy_image_to_buffers(cmdbuf, image, &buffers, &vk_copies);
        });
        if let Some(scratch) = scratch {
            let device = Arc::clone(&runtime.device);
            let pack = runtime.depth_stencil_pack_pass.get_or_insert_with(|| {
                DepthStencilPackPass::new(
                    device,
                    scheduler,
                    descriptor_pool,
                    compute_pass_descriptor_queue,
                )
            });
            for plane in &planes {
                let stencil_low = stencil_low_override
                    .unwrap_or(self.info.format == PixelFormat::S8_UINT_D24_UNORM);
                pack.pack(
                    scheduler,
                    compute_pass_descriptor_queue,
                    scratch.buffer,
                    scratch.offset + plane.copies[0].buffer_offset,
                    scratch.offset + plane.copies[1].buffer_offset,
                    plane.texels,
                    packed_format == vk::Format::D32_SFLOAT_S8_UINT,
                    stencil_low,
                );
            }
            let mut destinations: Vec<(vk::Buffer, Vec<vk::BufferCopy>)> = Vec::new();
            for i in 0..buffers_span.len() {
                let mut dst_copies = Vec::new();
                for j in 0..planes.len() {
                    append_d24s8_download_scatter(
                        &packed_copies[j],
                        scratch.offset + planes[j].copies[0].buffer_offset,
                        offsets_span[i] as u64,
                        &mut dst_copies,
                    );
                }
                destinations.push((buffers_span[i], dst_copies));
            }
            let src = scratch.buffer;
            scheduler.record(move |cmdbuf| {
                let to_copy = memory_barrier(
                    vk::AccessFlags::MEMORY_WRITE,
                    vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE,
                );
                cmdbuf.pipeline_barrier(
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[to_copy],
                    &[],
                    &[],
                );
                for (buffer, copies) in &destinations {
                    cmdbuf.copy_buffer(src, *buffer, copies);
                }
                let copied = memory_barrier(
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::AccessFlags::MEMORY_READ
                        | vk::AccessFlags::MEMORY_WRITE
                        | vk::AccessFlags::HOST_READ,
                );
                cmdbuf.pipeline_barrier(
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::ALL_COMMANDS | vk::PipelineStageFlags::HOST,
                    vk::DependencyFlags::empty(),
                    &[copied],
                    &[],
                    &[],
                );
            });
        }

        if is_rescaled {
            self.scale_up(
                runtime,
                scheduler,
                state_tracker,
                memory_allocator,
                blit_image_helper,
                render_pass_cache,
                true,
            );
        }
    }

    /// `DownloadMemory(const StagingBufferRef&, copies)`.
    #[allow(clippy::too_many_arguments)]
    pub fn download_memory_staging(
        &mut self,
        runtime: &mut TextureCacheRuntime,
        scheduler: &mut Scheduler,
        state_tracker: &mut StateTracker,
        memory_allocator: &MemoryAllocator,
        staging_buffer_pool: &mut StagingBufferPool,
        blit_image_helper: &mut BlitImageHelper,
        render_pass_cache: &mut RenderPassCache,
        descriptor_pool: &mut DescriptorPool,
        compute_pass_descriptor_queue: &mut ComputePassDescriptorQueue,
        map: &StagingBufferRef,
        copies: &[BufferImageCopy],
    ) {
        self.download_memory_buffers(
            runtime,
            scheduler,
            state_tracker,
            memory_allocator,
            staging_buffer_pool,
            blit_image_helper,
            render_pass_cache,
            descriptor_pool,
            compute_pass_descriptor_queue,
            &[map.buffer],
            &[map.offset as usize],
            copies,
            None,
        );
    }

    #[must_use]
    pub fn host_mip_levels(&self) -> u32 {
        host_mip_count(&self.info) - self.host_level_offset
    }

    /// The format a copy out of the host image yields: the guest format, or what a converted one (ASTC re-compressed to
    /// BC1/BC3 or decoded to RGBA8, BCn decoded without host support) is kept as.
    #[must_use]
    pub fn host_format(&self) -> PixelFormat {
        if (self.flags & ImageFlagBits::Converted).none() {
            return self.info.format;
        }
        let device = self.device();
        let srgb = is_pixel_format_srgb(self.info.format);
        match astc_host_format(device, &self.info).unwrap_or_else(|| {
            maxwell_to_vk::surface_format(device, FormatType::Optimal, false, self.info.format)
                .format
        }) {
            vk::Format::BC1_RGBA_UNORM_BLOCK | vk::Format::BC1_RGBA_SRGB_BLOCK => {
                if srgb {
                    PixelFormat::BC1_RGBA_SRGB
                } else {
                    PixelFormat::BC1_RGBA_UNORM
                }
            }
            vk::Format::BC3_UNORM_BLOCK | vk::Format::BC3_SRGB_BLOCK => {
                if srgb {
                    PixelFormat::BC3_SRGB
                } else {
                    PixelFormat::BC3_UNORM
                }
            }
            vk::Format::A8B8G8R8_UNORM_PACK32 | vk::Format::A8B8G8R8_SRGB_PACK32 => {
                if srgb {
                    PixelFormat::A8B8G8R8_SRGB
                } else {
                    PixelFormat::A8B8G8R8_UNORM
                }
            }
            vk::Format::R8_UNORM => PixelFormat::R8_UNORM,
            vk::Format::R8_SNORM => PixelFormat::R8_SNORM,
            vk::Format::R8G8_UNORM => PixelFormat::R8G8_UNORM,
            vk::Format::R8G8_SNORM => PixelFormat::R8G8_SNORM,
            vk::Format::R16G16B16A16_SFLOAT => PixelFormat::R16G16B16A16_FLOAT,
            _ => PixelFormat::Invalid,
        }
    }

    pub fn storage_image_view(&mut self, level: i32) -> vk::ImageView {
        let index = level as usize;
        if self.storage_image_views[index].is_null() {
            let device = self.device();
            let mut format_info =
                maxwell_to_vk::surface_format(device, FormatType::Optimal, true, self.info.format);
            if will_use_accelerated_astc_decode(device, &self.info) {
                format_info.format = vk::Format::A8B8G8R8_UNORM_PACK32;
            }
            let view = make_storage_view(
                device.get_logical(),
                level as u32,
                self.handle(),
                format_info.format,
                0,
                vk::REMAINING_ARRAY_LAYERS,
                vk::ImageUsageFlags::STORAGE,
            );
            self.storage_image_views[index] = view;
        }
        *self.storage_image_views[index]
    }

    /// A 2D-array storage view of `original_image` reinterpreted as a raw unsigned integer format.
    pub fn raw_storage_image_view(&mut self, level: i32, format: vk::Format) -> vk::ImageView {
        if self.original_image.is_null()
            || level < 0
            || level as usize >= self.storage_image_views.len()
        {
            return vk::ImageView::null();
        }
        let index = level as usize;
        if self.raw_storage_image_views.len() < self.storage_image_views.len() {
            self.raw_storage_image_views
                .resize_with(self.storage_image_views.len(), Default::default);
        }
        if self.raw_storage_image_views[index].is_null() {
            let view = make_storage_view(
                self.device().get_logical(),
                level as u32,
                *self.original_image,
                format,
                0,
                vk::REMAINING_ARRAY_LAYERS,
                vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED,
            );
            self.raw_storage_image_views[index] = view;
        }
        *self.raw_storage_image_views[index]
    }

    /// The sparse requirements of the color aspect.
    fn color_sparse_requirements(&self) -> Option<vk::SparseImageMemoryRequirements> {
        self.device()
            .get_logical()
            .get_image_sparse_memory_requirements(*self.original_image)
            .into_iter()
            .find(|r| r.format_properties.aspect_mask.contains(vk::ImageAspectFlags::COLOR))
    }

    /// Reads the image's sparse requirements; false when it can't be bound by layer.
    fn init_sparse_layers(&mut self) -> bool {
        let device_arc = Arc::clone(self.device());
        let device: &Device = &device_arc;
        let handle = *self.original_image;
        let Some(it) = self.color_sparse_requirements() else {
            return false;
        };
        let gpu_addr = self.gpu_addr;
        let info = self.info.clone();
        let mut offset = self.host_level_offset;
        let host = trimmed_host_info(device, &info, &mut offset);
        let s = &mut self.sparse_layers;
        s.has_allocator = true;
        s.requirements = device.get_logical().get_image_memory_requirements(handle);
        s.sparse = it;
        s.width = host.size.width;
        s.height = host.size.height;
        s.levels = host_mip_count(&host);
        // Sparse block size in texels (drivers give it in texels or in compressed blocks).
        let huge_astc = is_huge_astc_array(device, &info);
        let block_width = if huge_astc { 1 } else { default_block_width(info.format) };
        let block_height = if huge_astc { 1 } else { default_block_height(info.format) };
        let block_bytes = if huge_astc { 4 } else { u64::from(bytes_per_block(info.format)) };
        let mut granularity = it.format_properties.image_granularity;
        if granularity.width == 0 || granularity.height == 0 {
            // Seen with AMD's driver: the sparse block size comes back as 0, and the size computation below divided by it.
            // Use the standard 2D block shape when the device promises it.
            let Some(shape) = standard_sparse_block_shape(device, block_bytes) else {
                log_warning!(
                    "Sparse layered image {:#x}: the driver reports no sparse block size and no standard block shape; not \
                     using sparse layers",
                    gpu_addr
                );
                return false;
            };
            granularity = shape;
            granularity.width *= block_width;
            granularity.height *= block_height;
            log_info!(
                "Sparse layered image {:#x}: no block size from the driver, using the standard {}x{} texel block",
                gpu_addr,
                granularity.width,
                granularity.height
            );
        }
        s.tile_width = granularity.width;
        s.tile_height = granularity.height;
        let tile = s.requirements.alignment;
        if u64::from(granularity.width / block_width)
            * u64::from(granularity.height / block_height)
            * block_bytes
            != tile
            && u64::from(granularity.width) * u64::from(granularity.height) * block_bytes == tile
        {
            s.tile_width *= block_width;
            s.tile_height *= block_height;
        }
        // A block that is not one sparse page of the image can't be bound by (AMD reported 65549 x 339860304 for Mario Kart
        // World's RGBA8 terrain arrays on an RX 9070 XT).
        if s.tile_width < block_width
            || s.tile_height < block_height
            || u64::from(s.tile_width / block_width)
                * u64::from(s.tile_height / block_height)
                * block_bytes
                != tile
        {
            log_warning!(
                "Sparse layered image {:#x}: driver block {}x{} is not a {} byte page; not using sparse layers",
                gpu_addr,
                granularity.width,
                granularity.height,
                tile
            );
            return false;
        }
        let tail_lod = it.image_mip_tail_first_lod.min(s.levels);
        let mut bytes: vk::DeviceSize = 0;
        for level in 0..tail_lod {
            let width = (s.width >> level).max(1);
            let height = (s.height >> level).max(1);
            bytes += u64::from(width.div_ceil(s.tile_width))
                * u64::from(height.div_ceil(s.tile_height))
                * tile;
        }
        if tail_lod < s.levels
            && !it.format_properties.flags.contains(vk::SparseImageFormatFlags::SINGLE_MIPTAIL)
        {
            bytes += it.image_mip_tail_size;
        }
        s.layer_bytes = bytes.next_multiple_of(tile);
        s.layer_memory.clear();
        s.layer_memory.resize_with(info.resources.layers as usize, || None);
        log_info!(
            "Sparse layered image {:#x}: {}x{} {} levels {} layers, {} KiB a layer, block {}x{}",
            gpu_addr,
            s.width,
            s.height,
            s.levels,
            info.resources.layers,
            s.layer_bytes >> 10,
            s.tile_width,
            s.tile_height
        );
        true
    }

    /// Reads the image's sparse requirements; false when it can't be bound by sparse block.
    fn init_sparse_tiles(
        &mut self,
        scheduler: &mut Scheduler,
        memory_allocator: &MemoryAllocator,
    ) -> bool {
        let device_arc = Arc::clone(self.device());
        let device: &Device = &device_arc;
        let handle = *self.original_image;
        let Some(it) = self.color_sparse_requirements() else {
            return false;
        };
        let gpu_addr = self.gpu_addr;
        let info = self.info.clone();
        let s = &mut self.sparse_layers;
        s.requirements = device.get_logical().get_image_memory_requirements(handle);
        let granularity = it.format_properties.image_granularity;
        let bytes = bytes_per_block(info.format);
        // Rectangles are uploaded by whole GOB columns (64 bytes across).
        if granularity.width == 0
            || granularity.height == 0
            || (granularity.width * bytes) % 64 != 0
            || u64::from(granularity.width) * u64::from(granularity.height) * u64::from(bytes)
                != s.requirements.alignment
        {
            return false;
        }
        s.has_allocator = true;
        s.sparse = it;
        s.width = info.size.width;
        s.height = info.size.height;
        s.levels = host_mip_count(&info);
        s.tile_width = granularity.width;
        s.tile_height = granularity.height;
        s.tail_level = it.image_mip_tail_first_lod.min(s.levels);
        s.level_tiles.resize_with(s.tail_level as usize, Vec::new);
        for level in 0..s.tail_level {
            let width = (s.width >> level).max(1);
            let height = (s.height >> level).max(1);
            let tiles = &mut s.level_tiles[level as usize];
            tiles.clear();
            tiles.resize_with(
                width.div_ceil(s.tile_width) as usize * height.div_ceil(s.tile_height) as usize,
                || None,
            );
        }
        if sparse_tiles_mode_of(device) == SparseTilesMode::Aliased
            && !self.bind_zero_block(scheduler, memory_allocator)
        {
            log_warning!("Sparse tiled image {:#x}: no zeroed block to share", gpu_addr);
            self.sparse_layers.release(memory_allocator);
            self.sparse_layers.has_allocator = false;
            self.sparse_layers.bound_bytes = 0;
            return false;
        }
        let s = &self.sparse_layers;
        log_info!(
            "Sparse tiled image {:#x}: {}x{} {} levels, block {}x{}, mip tail from {}{}",
            gpu_addr,
            s.width,
            s.height,
            s.levels,
            s.tile_width,
            s.tile_height,
            s.tail_level,
            if s.zero_block.is_some() { ", empty blocks share a zeroed one" } else { "" }
        );
        true
    }

    /// The bind and the wait for it, which stand in `BindZeroBlock`, `BindTiles` and `BindLayers` of C++ alike. It is bound
    /// before the command buffer that uploads the blocks is submitted (as the multi-range buffer cache does).
    fn bind_sparse(
        &self,
        scheduler: &Scheduler,
        image_binds: &[vk::SparseImageMemoryBind],
        opaque_binds: &[vk::SparseMemoryBind],
    ) -> vk::Result {
        let device = self.device();
        let image_bind_info = [vk::SparseImageMemoryBindInfo::default()
            .image(*self.original_image)
            .binds(image_binds)];
        let opaque_bind_info = [vk::SparseImageOpaqueMemoryBindInfo::default()
            .image(*self.original_image)
            .binds(opaque_binds)];
        let mut bind_info = vk::BindSparseInfo::default();
        if !opaque_binds.is_empty() {
            bind_info = bind_info.image_opaque_binds(&opaque_bind_info);
        }
        if !image_binds.is_empty() {
            bind_info = bind_info.image_binds(&image_bind_info);
        }
        let fence = device
            .get_logical()
            .create_fence(&vk::FenceCreateInfo::default())
            .expect("vkCreateFence");
        let result = {
            let _lock = scheduler.submit_mutex.lock().expect("submit_mutex");
            device.get_graphics_queue().bind_sparse(&[bind_info], *fence)
        };
        if result == vk::Result::SUCCESS {
            let _ = fence.wait(u64::MAX);
        }
        result
    }

    /// Binds one zeroed block to every block of a SparseTiles image (and memory to its mip tail).
    fn bind_zero_block(
        &mut self,
        scheduler: &mut Scheduler,
        memory_allocator: &MemoryAllocator,
    ) -> bool {
        let s = &mut self.sparse_layers;
        let tile = s.requirements.alignment;
        s.zero_block = memory_allocator.allocate_sparse_memory(&vk::MemoryRequirements {
            size: tile,
            alignment: tile,
            memory_type_bits: s.requirements.memory_type_bits,
        });
        let Some(zero_block) = &s.zero_block else {
            return false;
        };
        let memory = zero_block.memory();
        let offset = zero_block.offset();
        s.bound_bytes += tile;
        let mut image_binds: Vec<vk::SparseImageMemoryBind> = Vec::new();
        for level in 0..s.tail_level {
            let width = (s.width >> level).max(1);
            let height = (s.height >> level).max(1);
            for y in (0..height).step_by(s.tile_height as usize) {
                for x in (0..width).step_by(s.tile_width as usize) {
                    image_binds.push(vk::SparseImageMemoryBind {
                        subresource: vk::ImageSubresource {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            mip_level: level,
                            array_layer: 0,
                        },
                        offset: vk::Offset3D { x: x as i32, y: y as i32, z: 0 },
                        extent: extent_3d(
                            s.tile_width.min(width - x),
                            s.tile_height.min(height - y),
                            1,
                        ),
                        memory,
                        memory_offset: offset,
                        flags: vk::SparseMemoryBindFlags::empty(),
                    });
                }
            }
        }
        // The mip tail gets memory of its own: it is small, and the clear below zeroes it too.
        let mut opaque_binds: Vec<vk::SparseMemoryBind> = Vec::new();
        if s.tail_level < s.levels {
            let requirements = vk::MemoryRequirements {
                size: s.sparse.image_mip_tail_size.next_multiple_of(tile),
                alignment: tile,
                memory_type_bits: s.requirements.memory_type_bits,
            };
            s.tail_memory = memory_allocator.allocate_sparse_memory(&requirements);
            let Some(tail_memory) = &s.tail_memory else {
                return false;
            };
            s.bound_bytes += requirements.size;
            opaque_binds.push(vk::SparseMemoryBind {
                resource_offset: s.sparse.image_mip_tail_offset,
                size: s.sparse.image_mip_tail_size,
                memory: tail_memory.memory(),
                memory_offset: tail_memory.offset(),
                flags: vk::SparseMemoryBindFlags::empty(),
            });
        }
        let result = self.bind_sparse(scheduler, &image_binds, &opaque_binds);
        if result != vk::Result::SUCCESS {
            log_error!(
                "Sparse tiled image {:#x}: binding the zeroed block failed ({})",
                self.gpu_addr,
                result.as_raw()
            );
            return false;
        }
        // Every block now reads the shared block (and the tail its own memory): zero them all.
        self.clear_tiles(scheduler);
        true
    }

    /// Records a clear of the whole image to zero.
    fn clear_tiles(&mut self, scheduler: &mut Scheduler) {
        scheduler.request_outside_render_pass_operation_context();
        let vk_image = *self.original_image;
        // Marked initialized only once the clear is recorded (see upload_memory).
        let was_initialized = self.initialized;
        scheduler.record(move |cmdbuf| {
            const RANGE: vk::ImageSubresourceRange = subresource_range(
                vk::ImageAspectFlags::COLOR,
                0,
                vk::REMAINING_MIP_LEVELS,
                0,
                vk::REMAINING_ARRAY_LAYERS,
            );
            let to_transfer = image_memory_barrier(
                vk::AccessFlags::SHADER_WRITE
                    | vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                    | vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::TRANSFER_WRITE,
                if was_initialized { vk::ImageLayout::GENERAL } else { vk::ImageLayout::UNDEFINED },
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk_image,
                RANGE,
            );
            let to_general = image_memory_barrier(
                vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::SHADER_READ
                    | vk::AccessFlags::SHADER_WRITE
                    | vk::AccessFlags::COLOR_ATTACHMENT_READ
                    | vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                    | vk::AccessFlags::TRANSFER_READ
                    | vk::AccessFlags::TRANSFER_WRITE,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::GENERAL,
                vk_image,
                RANGE,
            );
            cmdbuf.pipeline_barrier(
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[to_transfer],
            );
            cmdbuf.clear_color_image(
                vk_image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ClearColorValue::default(),
                &[RANGE],
            );
            cmdbuf.pipeline_barrier(
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[to_general],
            );
        });
        self.initialized = true;
    }

    /// SparseTiles images sharing a zeroed block, before the GPU renders into them: every block gets memory of its own, all
    /// cleared (the caller loads the data again). False on failure.
    #[must_use]
    pub fn back_tiles_whole(
        &mut self,
        scheduler: &mut Scheduler,
        memory_allocator: &MemoryAllocator,
    ) -> bool {
        let s = &self.sparse_layers;
        if s.zero_block.is_none() {
            return true;
        }
        let rects: Vec<LevelRect> = (0..s.levels)
            .map(|level| LevelRect {
                level: level as i32,
                x: 0,
                y: 0,
                width: (s.width >> level).max(1),
                height: (s.height >> level).max(1),
            })
            .collect();
        if !self.bind_tiles(scheduler, memory_allocator, &rects) {
            return false;
        }
        // No block reads the shared one any more.
        let s = &mut self.sparse_layers;
        memory_allocator.free_sparse_memory(s.zero_block.take());
        s.bound_bytes -= s.requirements.alignment;
        self.clear_tiles(scheduler);
        true
    }

    /// SparseTiles images: gives the host sparse blocks under `rects` (and the mip tail, for levels in it) device memory where
    /// they have none yet. False if that failed.
    #[must_use]
    pub fn bind_tiles(
        &mut self,
        scheduler: &Scheduler,
        memory_allocator: &MemoryAllocator,
        rects: &[LevelRect],
    ) -> bool {
        if !self.sparse_layers.has_allocator {
            return false;
        }
        let gpu_addr = self.gpu_addr;
        let s = &mut self.sparse_layers;
        let tile = s.requirements.alignment;
        let tile_requirements = vk::MemoryRequirements {
            size: tile,
            alignment: tile,
            memory_type_bits: s.requirements.memory_type_bits,
        };
        let mut image_binds: Vec<vk::SparseImageMemoryBind> = Vec::new();
        let mut opaque_binds: Vec<vk::SparseMemoryBind> = Vec::new();
        // Blocks given memory by this call: the level and the index in it
        let mut fresh: Vec<(usize, usize)> = Vec::new();
        let mut fresh_tail = false;
        // A failed bind leaves the blocks as they were, so the next call tries them again.
        let roll_back = |s: &mut SparseLayerMemory, fresh: &[(usize, usize)], fresh_tail: bool| {
            for &(level, index) in fresh {
                memory_allocator.free_sparse_memory(s.level_tiles[level][index].take());
                s.bound_bytes -= tile;
            }
            if fresh_tail {
                memory_allocator.free_sparse_memory(s.tail_memory.take());
                s.bound_bytes -= s.sparse.image_mip_tail_size.next_multiple_of(tile);
            }
        };
        let mut needs_tail = false;
        for rect in rects {
            let level = rect.level as u32;
            if level >= s.tail_level {
                needs_tail = true;
                continue;
            }
            let width = (s.width >> level).max(1);
            let height = (s.height >> level).max(1);
            let tiles_x = width.div_ceil(s.tile_width);
            for ty in rect.y / s.tile_height..=(rect.y + rect.height - 1) / s.tile_height {
                for tx in rect.x / s.tile_width..=(rect.x + rect.width - 1) / s.tile_width {
                    let index = ty as usize * tiles_x as usize + tx as usize;
                    if s.level_tiles[level as usize][index].is_some() {
                        continue;
                    }
                    let Some(allocation) =
                        memory_allocator.allocate_sparse_memory(&tile_requirements)
                    else {
                        log_warning!("Sparse tiled image {:#x}: out of device memory", gpu_addr);
                        roll_back(s, &fresh, fresh_tail);
                        return false;
                    };
                    let memory = allocation.memory();
                    let offset = allocation.offset();
                    s.level_tiles[level as usize][index] = Some(allocation);
                    fresh.push((level as usize, index));
                    s.bound_bytes += tile;
                    let x = tx * s.tile_width;
                    let y = ty * s.tile_height;
                    image_binds.push(vk::SparseImageMemoryBind {
                        subresource: vk::ImageSubresource {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            mip_level: level,
                            array_layer: 0,
                        },
                        offset: vk::Offset3D { x: x as i32, y: y as i32, z: 0 },
                        extent: extent_3d(
                            s.tile_width.min(width - x),
                            s.tile_height.min(height - y),
                            1,
                        ),
                        memory,
                        memory_offset: offset,
                        flags: vk::SparseMemoryBindFlags::empty(),
                    });
                }
            }
        }
        if needs_tail && s.tail_level < s.levels && s.tail_memory.is_none() {
            let requirements = vk::MemoryRequirements {
                size: s.sparse.image_mip_tail_size.next_multiple_of(tile),
                alignment: tile,
                memory_type_bits: s.requirements.memory_type_bits,
            };
            s.tail_memory = memory_allocator.allocate_sparse_memory(&requirements);
            let Some(tail_memory) = &s.tail_memory else {
                log_warning!(
                    "Sparse tiled image {:#x}: out of device memory for the mip tail",
                    gpu_addr
                );
                roll_back(s, &fresh, fresh_tail);
                return false;
            };
            fresh_tail = true;
            s.bound_bytes += requirements.size;
            opaque_binds.push(vk::SparseMemoryBind {
                resource_offset: s.sparse.image_mip_tail_offset,
                size: s.sparse.image_mip_tail_size,
                memory: tail_memory.memory(),
                memory_offset: tail_memory.offset(),
                flags: vk::SparseMemoryBindFlags::empty(),
            });
        }
        if image_binds.is_empty() && opaque_binds.is_empty() {
            return true;
        }
        let result = self.bind_sparse(scheduler, &image_binds, &opaque_binds);
        if result != vk::Result::SUCCESS {
            log_error!("Sparse tiled image {:#x}: binding failed ({})", gpu_addr, result.as_raw());
            roll_back(&mut self.sparse_layers, &fresh, fresh_tail);
            return false;
        }
        true
    }

    /// SparseLayers images: gives `layers` device memory where they have none yet. Returns the layers that have memory
    /// afterwards (a cap per image can leave some out).
    pub fn bind_layers(
        &mut self,
        scheduler: &Scheduler,
        memory_allocator: &MemoryAllocator,
        layers: &[u32],
    ) -> Vec<u32> {
        let mut bound: Vec<u32> = Vec::new();
        if self.sparse_layers.layer_memory.is_empty() {
            return bound;
        }
        let cap = sparse_layers_cap(self.device());
        let gpu_addr = self.gpu_addr;
        let s = &mut self.sparse_layers;
        let tile = s.requirements.alignment;
        let tail_lod = s.sparse.image_mip_tail_first_lod.min(s.levels);
        let has_tail = tail_lod < s.levels;
        let single_tail =
            s.sparse.format_properties.flags.contains(vk::SparseImageFormatFlags::SINGLE_MIPTAIL);
        let mut image_binds: Vec<vk::SparseImageMemoryBind> = Vec::new();
        let mut opaque_binds: Vec<vk::SparseMemoryBind> = Vec::new();
        let tail_was_bound = s.tail_memory.is_some();
        // Layers given memory by this call
        let mut fresh: Vec<u32> = Vec::new();
        // A failed bind leaves the layers as they were, so the next call tries them again.
        let roll_back = |s: &mut SparseLayerMemory, fresh: &[u32]| {
            for &layer in fresh {
                memory_allocator.free_sparse_memory(s.layer_memory[layer as usize].take());
                s.bound_bytes -= s.layer_bytes;
            }
            if s.tail_memory.is_some() && !tail_was_bound {
                memory_allocator.free_sparse_memory(s.tail_memory.take());
            }
        };
        for &layer in layers {
            if s.layer_memory[layer as usize].is_some() {
                bound.push(layer);
                continue;
            }
            if s.bound_bytes + s.layer_bytes > cap {
                if !std::mem::replace(&mut s.warned, true) {
                    log_warning!(
                        "Sparse layered image {:#x}: {} MiB bound, more layers stay without memory",
                        gpu_addr,
                        s.bound_bytes >> 20
                    );
                }
                continue;
            }
            let requirements = vk::MemoryRequirements {
                size: s.layer_bytes,
                alignment: tile,
                memory_type_bits: s.requirements.memory_type_bits,
            };
            let Some(allocation) = memory_allocator.allocate_sparse_memory(&requirements) else {
                log_warning!("Sparse layered image {:#x}: out of device memory", gpu_addr);
                break;
            };
            let memory = allocation.memory();
            let mut offset = allocation.offset();
            s.layer_memory[layer as usize] = Some(allocation);
            s.bound_bytes += s.layer_bytes;
            fresh.push(layer);
            for level in 0..tail_lod {
                let width = (s.width >> level).max(1);
                let height = (s.height >> level).max(1);
                image_binds.push(vk::SparseImageMemoryBind {
                    subresource: vk::ImageSubresource {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: level,
                        array_layer: layer,
                    },
                    offset: vk::Offset3D { x: 0, y: 0, z: 0 },
                    extent: extent_3d(width, height, 1),
                    memory,
                    memory_offset: offset,
                    flags: vk::SparseMemoryBindFlags::empty(),
                });
                offset += u64::from(width.div_ceil(s.tile_width))
                    * u64::from(height.div_ceil(s.tile_height))
                    * tile;
            }
            if has_tail && !single_tail {
                opaque_binds.push(vk::SparseMemoryBind {
                    resource_offset: s.sparse.image_mip_tail_offset
                        + u64::from(layer) * s.sparse.image_mip_tail_stride,
                    size: s.sparse.image_mip_tail_size,
                    memory,
                    memory_offset: offset,
                    flags: vk::SparseMemoryBindFlags::empty(),
                });
            }
            bound.push(layer);
        }
        if has_tail && single_tail && s.tail_memory.is_none() && !bound.is_empty() {
            let requirements = vk::MemoryRequirements {
                size: s.sparse.image_mip_tail_size.next_multiple_of(tile),
                alignment: tile,
                memory_type_bits: s.requirements.memory_type_bits,
            };
            s.tail_memory = memory_allocator.allocate_sparse_memory(&requirements);
            if let Some(tail_memory) = &s.tail_memory {
                opaque_binds.push(vk::SparseMemoryBind {
                    resource_offset: s.sparse.image_mip_tail_offset,
                    size: s.sparse.image_mip_tail_size,
                    memory: tail_memory.memory(),
                    memory_offset: tail_memory.offset(),
                    flags: vk::SparseMemoryBindFlags::empty(),
                });
            } else {
                log_warning!(
                    "Sparse layered image {:#x}: out of device memory for the mip tail",
                    gpu_addr
                );
                roll_back(s, &fresh);
                return Vec::new();
            }
        }
        if image_binds.is_empty() && opaque_binds.is_empty() {
            return bound;
        }
        let result = self.bind_sparse(scheduler, &image_binds, &opaque_binds);
        if result != vk::Result::SUCCESS {
            log_error!(
                "Sparse layered image {:#x}: binding failed ({})",
                gpu_addr,
                result.as_raw()
            );
            roll_back(&mut self.sparse_layers, &fresh);
            return Vec::new();
        }
        bound
    }

    /// A storage view of one layer of a host level (decoding only some layers of an array).
    pub fn storage_image_layer_view(&mut self, level: i32, layer: u32) -> vk::ImageView {
        let layers = self.info.resources.layers as u32;
        if self.storage_layer_views.is_empty() {
            self.storage_layer_views
                .resize_with(self.storage_image_views.len() * layers as usize, Default::default);
        }
        let index = level as usize * layers as usize + layer as usize;
        if self.storage_layer_views[index].is_null() {
            let view = make_storage_view(
                self.device().get_logical(),
                level as u32,
                self.handle(),
                vk::Format::A8B8G8R8_UNORM_PACK32,
                layer,
                1,
                vk::ImageUsageFlags::STORAGE,
            );
            self.storage_layer_views[index] = view;
        }
        *self.storage_layer_views[index]
    }

    #[must_use]
    pub fn is_rescaled(&self) -> bool {
        (self.flags & ImageFlagBits::Rescaled).any()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn scale_up(
        &mut self,
        runtime: &mut TextureCacheRuntime,
        scheduler: &mut Scheduler,
        state_tracker: &mut StateTracker,
        memory_allocator: &MemoryAllocator,
        blit_image_helper: &mut BlitImageHelper,
        render_pass_cache: &mut RenderPassCache,
        mut ignore: bool,
    ) -> bool {
        let resolution = runtime.resolution;
        if !resolution.active || (self.flags & ImageFlagBits::CompactLayers).any() {
            return false;
        }
        if (self.flags & ImageFlagBits::Rescaled).any() {
            return false;
        }
        debug_assert!(self.info.r#type != ImageType::Linear);
        let is_2d = self.info.r#type == ImageType::E2D;
        let scaled_width = resolution.scale_up(self.info.size.width);
        let scaled_height =
            if is_2d { resolution.scale_up(self.info.size.height) } else { self.info.size.height };
        if host_mip_level_count(
            scaled_width,
            scaled_height,
            self.info.size.depth,
            host_mip_count(&self.info),
        ) < host_mip_count(&self.info)
        {
            // Keep both images on the same mip chain; downscaling can otherwise lose its tail.
            return false;
        }

        self.flags |= ImageFlagBits::Rescaled;
        self.has_scaled = true;
        if self.scaled_image.is_null() {
            let mut scaled_info = self.info.clone();
            scaled_info.size.width = scaled_width;
            scaled_info.size.height = scaled_height;
            let view_formats = runtime.view_formats(self.info.format);
            if runtime.transient_image_reuse_enabled() {
                self.scaled_reuse_key =
                    make_transient_image_reuse_key(&runtime.device, &scaled_info, view_formats);
                if self.scaled_reuse_key.is_valid() {
                    self.scaled_image = runtime.acquire_transient_image(&self.scaled_reuse_key);
                }
            }
            if self.scaled_image.is_null() {
                self.scaled_image = make_image(
                    &runtime.device,
                    memory_allocator,
                    &scaled_info,
                    view_formats,
                    MakeImageOptions::default(),
                );
            }
            ignore = false;
        }
        self.current_image = CurrentImage::ScaledImage;
        if ignore {
            return true;
        }
        if self.aspect_mask.is_empty() {
            self.aspect_mask = image_aspect_mask(self.info.format);
        }
        if self.needs_scale_helper() {
            if !self.blit_scale_helper(
                runtime,
                scheduler,
                state_tracker,
                memory_allocator,
                blit_image_helper,
                render_pass_cache,
                true,
            ) {
                self.current_image = CurrentImage::OriginalImage;
                return false;
            }
        } else {
            blit_scale(
                scheduler,
                *self.original_image,
                *self.scaled_image,
                &self.info,
                self.aspect_mask,
                &resolution,
                true,
                false,
            );
        }
        true
    }

    #[allow(clippy::too_many_arguments)]
    pub fn scale_down(
        &mut self,
        runtime: &mut TextureCacheRuntime,
        scheduler: &mut Scheduler,
        state_tracker: &mut StateTracker,
        memory_allocator: &MemoryAllocator,
        blit_image_helper: &mut BlitImageHelper,
        render_pass_cache: &mut RenderPassCache,
        ignore: bool,
    ) -> bool {
        let resolution = runtime.resolution;
        if !resolution.active {
            return false;
        }
        if (self.flags & ImageFlagBits::Rescaled).none() {
            return false;
        }
        debug_assert!(self.info.r#type != ImageType::Linear);
        self.flags &= !ImageFlagBits::Rescaled;
        self.current_image = CurrentImage::OriginalImage;
        if ignore {
            return true;
        }
        if self.aspect_mask.is_empty() {
            self.aspect_mask = image_aspect_mask(self.info.format);
        }
        if self.needs_scale_helper() {
            if !self.blit_scale_helper(
                runtime,
                scheduler,
                state_tracker,
                memory_allocator,
                blit_image_helper,
                render_pass_cache,
                false,
            ) {
                self.current_image = CurrentImage::ScaledImage;
                self.flags |= ImageFlagBits::Rescaled;
                return false;
            }
        } else {
            blit_scale(
                scheduler,
                *self.scaled_image,
                *self.original_image,
                &self.info,
                self.aspect_mask,
                &resolution,
                false,
                false,
            );
        }
        true
    }

    #[allow(clippy::too_many_arguments)]
    fn blit_scale_helper(
        &mut self,
        runtime: &mut TextureCacheRuntime,
        scheduler: &mut Scheduler,
        state_tracker: &mut StateTracker,
        memory_allocator: &MemoryAllocator,
        blit_image_helper: &mut BlitImageHelper,
        render_pass_cache: &mut RenderPassCache,
        scale_up: bool,
    ) -> bool {
        const BLIT_OPERATION: fermi_2d::Operation = fermi_2d::Operation::SrcCopy;
        let is_color = self.aspect_mask == vk::ImageAspectFlags::COLOR;
        let is_bilinear = is_color && !is_pixel_format_integer(self.info.format);
        let operation =
            if is_bilinear { fermi_2d::Filter::Bilinear } else { fermi_2d::Filter::Point };

        let is_2d = self.info.r#type == ImageType::E2D;
        let resolution = runtime.resolution;
        let size = self.info.size;
        let scaled_width = resolution.scale_up(size.width);
        let scaled_height = if is_2d { resolution.scale_up(size.height) } else { size.height };
        if (if scale_up { &self.scale_view } else { &self.normal_view }).is_none() {
            let view_info = ImageViewInfo::new(
                ImageViewType::E2D,
                self.info.format,
                SubresourceRange::default(),
            );
            let view = Box::new(ImageView::new(runtime, &view_info, NULL_IMAGE_ID, self));
            *(if scale_up { &mut self.scale_view } else { &mut self.normal_view }) = Some(view);
        }

        let (samples_x, samples_y) = samples_log2(self.info.num_samples as i32);
        let src_width = (if scale_up { size.width } else { scaled_width }) >> samples_x;
        let src_height = (if scale_up { size.height } else { scaled_height }) >> samples_y;
        let dst_width = (if scale_up { scaled_width } else { size.width }) >> samples_x;
        let dst_height = (if scale_up { scaled_height } else { size.height }) >> samples_y;
        let src_region = Region2D {
            start: Offset2D { x: 0, y: 0 },
            end: Offset2D { x: src_width as i32, y: src_height as i32 },
        };
        let dst_region = Region2D {
            start: Offset2D { x: 0, y: 0 },
            end: Offset2D { x: dst_width as i32, y: dst_height as i32 },
        };
        let extent = vk::Extent2D {
            width: scaled_width.max(size.width) >> samples_x,
            height: scaled_height.max(size.height) >> samples_y,
        };

        let aspect_mask = self.aspect_mask;
        let num_samples = self.info.num_samples;
        let (blit_view, blit_framebuffer) = if scale_up {
            (&self.scale_view, &mut self.scale_framebuffer)
        } else {
            (&self.normal_view, &mut self.normal_framebuffer)
        };
        let blit_view = blit_view.as_deref().expect("blit_view");
        if aspect_mask == vk::ImageAspectFlags::COLOR {
            let blit_framebuffer = blit_framebuffer.get_or_insert_with(|| {
                Framebuffer::new_extent(
                    runtime,
                    scheduler,
                    memory_allocator,
                    render_pass_cache,
                    Some(blit_view),
                    None,
                    extent,
                    scale_up,
                )
            });
            if num_samples > 1 {
                blit_image_helper.blit_color_msaa(
                    scheduler,
                    state_tracker,
                    blit_framebuffer,
                    blit_view,
                    &dst_region,
                    &src_region,
                );
            } else {
                blit_image_helper.blit_color(
                    scheduler,
                    state_tracker,
                    blit_framebuffer,
                    blit_view,
                    &dst_region,
                    &src_region,
                    operation,
                    BLIT_OPERATION,
                );
            }
        } else if aspect_mask.contains(vk::ImageAspectFlags::DEPTH) {
            let blit_framebuffer = blit_framebuffer.get_or_insert_with(|| {
                Framebuffer::new_extent(
                    runtime,
                    scheduler,
                    memory_allocator,
                    render_pass_cache,
                    None,
                    Some(blit_view),
                    extent,
                    scale_up,
                )
            });
            let has_stencil = aspect_mask.contains(vk::ImageAspectFlags::STENCIL);
            let can_blit_stencil =
                has_stencil && runtime.device.is_ext_shader_stencil_export_supported();
            if num_samples > 1 {
                blit_image_helper.blit_depth_stencil_msaa(
                    scheduler,
                    state_tracker,
                    blit_framebuffer,
                    blit_view,
                    &dst_region,
                    &src_region,
                );
            } else if can_blit_stencil {
                blit_image_helper.blit_depth_stencil(
                    scheduler,
                    state_tracker,
                    blit_framebuffer,
                    blit_view,
                    &dst_region,
                    &src_region,
                    operation,
                    BLIT_OPERATION,
                );
            } else {
                blit_image_helper.blit_depth(
                    scheduler,
                    state_tracker,
                    blit_framebuffer,
                    blit_view,
                    &dst_region,
                    &src_region,
                );
            }
        } else {
            // TODO: Use helper blits where applicable
            self.flags &= !ImageFlagBits::Rescaled;
            log_error!("Device does not support scaling format {:?}", self.info.format);
            return false;
        }
        true
    }

    #[must_use]
    fn needs_scale_helper(&self) -> bool {
        let device = self.device();
        if self.info.num_samples > 1 {
            return true;
        }
        const OPTIMAL_FORMAT: FormatType = FormatType::Optimal;
        let vk_format =
            maxwell_to_vk::surface_format(device, OPTIMAL_FORMAT, false, self.info.format).format;
        let blit_usage = vk::FormatFeatureFlags::BLIT_SRC | vk::FormatFeatureFlags::BLIT_DST;
        !device.is_format_supported(vk_format, blit_usage, OPTIMAL_FORMAT)
    }
}

#[derive(Default)]
struct StorageViews {
    formats:
        [[vkw::ImageView; NUM_TEXTURE_TYPES as usize]; ImageFormat::R32G32B32A32_UINT as usize + 1],
    format_slots: [[u32; NUM_TEXTURE_TYPES as usize]; ImageFormat::R32G32B32A32_UINT as usize + 1],
    typeless: [vkw::ImageView; NUM_TEXTURE_TYPES as usize],
    typeless_slots: [u32; NUM_TEXTURE_TYPES as usize],
}

#[derive(Default)]
struct NullImages {
    one_dimensional: vkw::Image,
    two_dimensional: vkw::Image,
}

struct ReadFormatView {
    format: PixelFormat,
    texture_type: TextureType,
    handle: vkw::ImageView,
    bindless_storage_slot: u32,
}

/// The views are dropped before the null images that they are made from.
///
/// A view that C++ makes in a `const` function, or on first use, is in a `OnceCell`: the source and the destination of a
/// blit can be the same view.
pub struct ImageView {
    pub base: ImageViewBase,

    device: Option<Arc<Device>>,
    bindless_registry: Option<Arc<crate::renderer_vulkan::vk_bindless::BindlessRegistry>>,
    bindless_sampled_slots: [Cell<u32>; NUM_TEXTURE_TYPES as usize],

    image_views: [OnceCell<vkw::ImageView>; NUM_TEXTURE_TYPES as usize],
    storage_views: Option<Box<StorageViews>>,
    typeless_read_views: Vec<ReadFormatView>,
    depth_view: OnceCell<vkw::ImageView>,
    stencil_view: OnceCell<vkw::ImageView>,
    color_view: OnceCell<vkw::ImageView>,
    null_images: Option<Box<NullImages>>,
    compact_view_range: Option<SubresourceRange>,
    image_handle: vk::Image,
    render_target: Cell<vk::ImageView>,
    samples: vk::SampleCountFlags,
    buffer_size: u32,

    swizzle_mapping: vk::ComponentMapping,
    view_vk_format: vk::Format,
    view_clamped_usage: vk::ImageUsageFlags,
    view_subresource_range: vk::ImageSubresourceRange,
    allowed_view_types_mask: u8,
    rt_texture_type: u8,
    view_astc_decode_mode: bool,
    is_rescaled_cached: bool,

    /// `ImageViewFlagBits::CreationFailed`, which C++ sets in `flags` from a `const` function.
    creation_failed: Cell<bool>,

    supports_depth_comparison: bool,
    requires_border_color_format: bool,
    supports_minmax_filter: bool,
    has_identity_swizzle: bool,
    /// Bitmask of properties that can require a non-default Sampler variant:
    /// 0: !supports_anisotropy, 1: is_pixel_format_integer, 2: !supports_minmax_filter,
    /// 3: requires_border_color_format, 4: is_pixel_format_srgb, 5: !has_identity_swizzle.
    sampler_variant_mask: u8,
}

impl Deref for ImageView {
    type Target = ImageViewBase;

    fn deref(&self) -> &ImageViewBase {
        &self.base
    }
}

impl DerefMut for ImageView {
    fn deref_mut(&mut self) -> &mut ImageViewBase {
        &mut self.base
    }
}

impl ImageView {
    fn empty(base: ImageViewBase, device: Option<Arc<Device>>) -> Self {
        Self {
            base,
            device,
            bindless_registry: None,
            bindless_sampled_slots: std::array::from_fn(|_| Cell::new(0)),
            image_views: Default::default(),
            storage_views: None,
            typeless_read_views: Vec::new(),
            depth_view: OnceCell::new(),
            stencil_view: OnceCell::new(),
            color_view: OnceCell::new(),
            null_images: None,
            compact_view_range: None,
            image_handle: vk::Image::null(),
            render_target: Cell::new(vk::ImageView::null()),
            samples: vk::SampleCountFlags::TYPE_1,
            buffer_size: 0,
            swizzle_mapping: vk::ComponentMapping::default(),
            view_vk_format: vk::Format::UNDEFINED,
            view_clamped_usage: vk::ImageUsageFlags::empty(),
            view_subresource_range: vk::ImageSubresourceRange::default(),
            allowed_view_types_mask: 0,
            rt_texture_type: NUM_TEXTURE_TYPES as u8,
            view_astc_decode_mode: false,
            is_rescaled_cached: false,
            creation_failed: Cell::new(false),
            supports_depth_comparison: false,
            requires_border_color_format: false,
            supports_minmax_filter: false,
            has_identity_swizzle: true,
            sampler_variant_mask: 0x3f,
        }
    }

    /// Both `ImageView(runtime, info, image_id, image)` and the one with `slot_images`, which is an argument of
    /// `backing_image` here.
    #[must_use]
    pub fn new(
        runtime: &mut TextureCacheRuntime,
        info: &ImageViewInfo,
        image_id: ImageId,
        image: &Image,
    ) -> Self {
        let device_arc = Arc::clone(&runtime.device);
        let device: &Device = &device_arc;
        let mut view = Self::empty(
            ImageViewBase::new(info, &image.info, image_id, image.gpu_addr),
            Some(Arc::clone(&device_arc)),
        );
        view.bindless_registry = runtime.bindless_registry.clone();
        view.image_handle = image.handle();
        view.samples = convert_sample_count(image.info.num_samples);
        if image.host_level_offset == 0 {
            view.range = host_range(image, view.range);
        } else if (image.flags & ImageFlagBits::CompactLayers).any() {
            view.compact_view_range = Some(host_range(image, view.range));
        }

        let format = view.format;
        let aspect_mask = image_view_aspect_mask(info);
        let mut swizzle = [SwizzleSource::R, SwizzleSource::G, SwizzleSource::B, SwizzleSource::A];
        if !info.is_render_target() {
            swizzle = info.swizzle();
            try_transform_swizzle_if_needed(
                format,
                &mut swizzle,
                device.must_emulate_bgr565(),
                !device.is_ext_4444_formats_supported(),
            );
            if aspect_mask.intersects(depth_stencil_aspect()) {
                swizzle = swizzle.map(convert_green_red);
                sanitize_depth_stencil_swizzle(
                    &mut swizzle,
                    device.supports_depth_stencil_swizzle_one(),
                );
            }
        }
        let mut format_info =
            maxwell_to_vk::surface_format(device, FormatType::Optimal, true, format);
        if is_huge_astc_array(device, &image.info) || is_uneven_mip_rgba8_astc(device, &image.info)
        {
            format_info.format = if is_pixel_format_srgb(format) {
                vk::Format::A8B8G8R8_SRGB_PACK32
            } else {
                vk::Format::A8B8G8R8_UNORM_PACK32
            };
        } else if is_opaque_bc1_astc(device, &image.info) && is_pixel_format_astc(format) {
            format_info.format = if is_pixel_format_srgb(format) {
                vk::Format::BC1_RGBA_SRGB_BLOCK
            } else {
                vk::Format::BC1_RGBA_UNORM_BLOCK
            };
        }
        let view_caps = runtime.get_format_view_caps(format_info.format);
        view.supports_depth_comparison = (view_caps & 1) != 0;
        view.supports_minmax_filter = (view_caps & 2) != 0;
        view.requires_border_color_format = needs_explicit_border_color_format(format_info.format);
        view.swizzle_mapping = vk::ComponentMapping {
            r: component_swizzle(swizzle[0]),
            g: component_swizzle(swizzle[1]),
            b: component_swizzle(swizzle[2]),
            a: component_swizzle(swizzle[3]),
        };
        view.has_identity_swizzle =
            swizzle == [SwizzleSource::R, SwizzleSource::G, SwizzleSource::B, SwizzleSource::A];
        view.init_sampler_variant_mask();
        let requested_view_usage = image_usage_flags(&format_info, format, true);
        let image_usage = image.usage_flags();
        view.view_vk_format = format_info.format;
        view.view_clamped_usage = requested_view_usage & image_usage;
        view.view_subresource_range =
            make_subresource_range(aspect_mask, &host_range(image, info.range));
        view.view_astc_decode_mode =
            device.is_ext_astc_decode_mode_supported() && is_ldr_astc_format(format_info.format);
        view.is_rescaled_cached = image.is_rescaled();
        match info.r#type {
            ImageViewType::E1D | ImageViewType::E1DArray => {
                view.allow(TextureType::Color1D);
                view.allow(TextureType::ColorArray1D);
                view.rt_texture_type = TextureType::ColorArray1D as u8;
            }
            ImageViewType::E2D | ImageViewType::E2DArray | ImageViewType::Rect => {
                view.allow(TextureType::Color2D);
                view.allow(TextureType::ColorArray2D);
                view.rt_texture_type = TextureType::ColorArray2D as u8;
                // Native shaders can sample six layers of a 2D array as a cube (point-light shadows).
                if info.r#type == ImageViewType::E2DArray
                    && info.range.extent.layers >= 6
                    && image.info.num_samples == 1
                    && is_cube_compatible(device, &image.info)
                {
                    view.allow(TextureType::ColorCube);
                    if info.range.extent.layers % 6 == 0 {
                        view.allow(TextureType::ColorArrayCube);
                    }
                }
            }
            ImageViewType::E3D => {
                view.allow(TextureType::Color3D);
                view.rt_texture_type = TextureType::Color3D as u8;
            }
            ImageViewType::Cube | ImageViewType::CubeArray => {
                view.allow(TextureType::ColorCube);
                view.allow(TextureType::ColorArrayCube);
            }
            ImageViewType::Buffer => debug_assert!(false),
        }
        if info.is_render_target() {
            if let Some(texture_type) = TextureType::from_u32(u32::from(view.rt_texture_type)) {
                view.render_target.set(view.create_lazy_view(texture_type));
            }
        }
        view
    }

    /// `ImageView(runtime, ImageInfo, ImageViewInfo, gpu_addr)`: a view of a buffer.
    #[must_use]
    pub fn new_buffer(
        _runtime: &TextureCacheRuntime,
        info: &ImageInfo,
        view_info: &ImageViewInfo,
        gpu_addr: GPUVAddr,
    ) -> Self {
        let mut view = Self::empty(ImageViewBase::new_buffer(info, view_info, gpu_addr), None);
        view.buffer_size = util::calculate_guest_size_in_bytes(info) as u32;
        view.init_sampler_variant_mask();
        view
    }

    /// `ImageView(runtime, const VideoCommon::NullImageViewParams&)`.
    #[must_use]
    pub fn new_null(
        runtime: &TextureCacheRuntime,
        scheduler: &mut Scheduler,
        memory_allocator: &MemoryAllocator,
        _params: &NullImageViewParams,
    ) -> Self {
        let device = Arc::clone(&runtime.device);
        let mut view = Self::empty(ImageViewBase::null(), Some(Arc::clone(&device)));
        view.bindless_registry = runtime.bindless_registry.clone();
        view.init_sampler_variant_mask();
        if device.has_null_descriptor() {
            return view;
        }

        // Handle fallback for devices without nullDescriptor
        let mut info = ImageInfo { format: PixelFormat::A8B8G8R8_UNORM, ..Default::default() };

        let mut null_images = Box::<NullImages>::default();
        null_images.one_dimensional =
            make_image(&device, memory_allocator, &info, &[], MakeImageOptions::default());
        view.image_handle = *null_images.one_dimensional;
        for i in 0..NUM_TEXTURE_TYPES as usize {
            view.image_views[i] = OnceCell::from(view.make_view(
                vk::Format::A8B8G8R8_UNORM_PACK32,
                vk::ImageAspectFlags::COLOR,
                None,
            ));
        }

        info.r#type = ImageType::E2D;
        null_images.two_dimensional =
            make_image(&device, memory_allocator, &info, &[], MakeImageOptions::default());
        let array_handle = *null_images.two_dimensional;
        const ARRAY_RANGE: vk::ImageSubresourceRange =
            subresource_range(vk::ImageAspectFlags::COLOR, 0, 1, 0, 1);
        view.image_views[TextureType::ColorArray2D as usize] = OnceCell::from(
            device
                .get_logical()
                .create_image_view(&vk::ImageViewCreateInfo {
                    image: array_handle,
                    view_type: vk::ImageViewType::TYPE_2D_ARRAY,
                    format: vk::Format::A8B8G8R8_UNORM_PACK32,
                    subresource_range: ARRAY_RANGE,
                    ..Default::default()
                })
                .expect("vkCreateImageView"),
        );
        view.null_images = Some(null_images);
        scheduler.record(move |cmdbuf| {
            let mut barrier = image_memory_barrier(
                vk::AccessFlags::empty(),
                vk::AccessFlags::TRANSFER_WRITE,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                array_handle,
                ARRAY_RANGE,
            );
            cmdbuf.pipeline_barrier(
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[barrier],
            );
            cmdbuf.clear_color_image(
                array_handle,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ClearColorValue::default(),
                &[ARRAY_RANGE],
            );
            barrier.src_access_mask = vk::AccessFlags::TRANSFER_WRITE;
            barrier.dst_access_mask = vk::AccessFlags::SHADER_READ;
            barrier.old_layout = vk::ImageLayout::TRANSFER_DST_OPTIMAL;
            barrier.new_layout = vk::ImageLayout::GENERAL;
            cmdbuf.pipeline_barrier(
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[barrier],
            );
        });
        view
    }

    fn allow(&mut self, tex_type: TextureType) {
        self.allowed_view_types_mask |= 1 << tex_type as u32;
    }

    fn device(&self) -> &Arc<Device> {
        self.device.as_ref().expect("the view has no device")
    }

    #[cold]
    #[inline(never)]
    fn create_lazy_view(&self, tex_type: TextureType) -> vk::ImageView {
        let Some(device) = &self.device else {
            return vk::ImageView::null();
        };
        if self.image_handle == vk::Image::null() {
            return vk::ImageView::null();
        }
        let idx = tex_type as usize;
        let mut image_view_usage =
            vk::ImageViewUsageCreateInfo::default().usage(self.view_clamped_usage);
        let mut astc_decode_mode =
            vk::ImageViewASTCDecodeModeEXT::default().decode_mode(vk::Format::R8G8B8A8_UNORM);
        let mut ci = vk::ImageViewCreateInfo {
            image: self.image_handle,
            view_type: image_view_type_shader(tex_type),
            format: self.view_vk_format,
            components: self.swizzle_mapping,
            subresource_range: self.view_subresource_range,
            ..Default::default()
        }
        .push_next(&mut image_view_usage);
        if self.view_astc_decode_mode {
            ci = ci.push_next(&mut astc_decode_mode);
        }
        match tex_type {
            TextureType::Color1D | TextureType::Color2D => ci.subresource_range.layer_count = 1,
            TextureType::ColorCube => ci.subresource_range.layer_count = 6,
            _ => {}
        }
        let handle = match device.get_logical().create_image_view(&ci) {
            Ok(handle) => handle,
            Err(result) => {
                static LOGGED: AtomicU32 = AtomicU32::new(0);
                if LOGGED.fetch_add(1, Ordering::Relaxed) < 32
                    || result == vk::Result::ERROR_DEVICE_LOST
                {
                    log_error!(
                        "vkCreateImageView failed: VkResult={} image={:#x} format={} type={} size={}x{}x{} levels={}+{} \
                         layers={}+{}",
                        result.as_raw(),
                        self.gpu_addr,
                        ci.format.as_raw(),
                        ci.view_type.as_raw(),
                        self.size.width,
                        self.size.height,
                        self.size.depth,
                        ci.subresource_range.base_mip_level,
                        ci.subresource_range.level_count,
                        ci.subresource_range.base_array_layer,
                        ci.subresource_range.layer_count
                    );
                }
                if result == vk::Result::ERROR_DEVICE_LOST {
                    device.report_loss();
                }
                self.creation_failed.set(true);
                return vk::ImageView::null();
            }
        };
        if device.has_debugging_tool_attached() {
            handle.set_object_name_ext(&formatter::name_image_view(&self.base, self.gpu_addr));
        }
        **self.image_views[idx].get_or_init(|| handle)
    }

    /// `True(flags & ImageViewFlagBits::CreationFailed)`: the host failed to create some of its handles; it is created again on
    /// its next lookup.
    #[must_use]
    pub fn creation_failed(&self) -> bool {
        self.creation_failed.get()
    }

    /// A view of the whole format with another aspect, made on first use.
    fn aspect_view(
        &self,
        view: &OnceCell<vkw::ImageView>,
        aspect_mask: vk::ImageAspectFlags,
    ) -> vk::ImageView {
        if self.image_handle == vk::Image::null() {
            return vk::ImageView::null();
        }
        **view.get_or_init(|| {
            let info = maxwell_to_vk::surface_format(
                self.device(),
                FormatType::Optimal,
                true,
                self.format,
            );
            self.make_view(info.format, aspect_mask, None)
        })
    }

    #[must_use]
    pub fn depth_view(&self) -> vk::ImageView {
        self.aspect_view(&self.depth_view, vk::ImageAspectFlags::DEPTH)
    }

    #[must_use]
    pub fn stencil_view(&self) -> vk::ImageView {
        self.aspect_view(&self.stencil_view, vk::ImageAspectFlags::STENCIL)
    }

    #[must_use]
    pub fn color_view(&self) -> vk::ImageView {
        if self.image_handle == vk::Image::null() {
            return vk::ImageView::null();
        }
        **self.color_view.get_or_init(|| {
            self.make_view(vk::Format::R8G8B8A8_UNORM, vk::ImageAspectFlags::COLOR, None)
        })
    }

    #[must_use]
    pub fn storage_view(
        &mut self,
        texture_type: TextureType,
        image_format: ImageFormat,
        is_byte_addressed: bool,
        read_format: Option<TexturePixelFormat>,
    ) -> vk::ImageView {
        // C++ throws Shader::RuntimeError here, which nobody catches.
        assert!(
            !(is_byte_addressed
                && (texture_type != TextureType::Color2D
                    || image_format != ImageFormat::R32_UINT
                    || !is_byte_addressed_32_bit_color_format(self.format)
                    || (self.r#type != ImageViewType::E2D && self.r#type != ImageViewType::Rect)
                    || self.samples != vk::SampleCountFlags::TYPE_1
                    || self.range.extent.layers != 1
                    || self.range.extent.levels != 1
                    || self.size.depth != 1
                    || self.size.width == 0
                    || self.size.height == 0
                    || self.image_handle == vk::Image::null())),
            "Unsupported byte-addressed B32 image binding: format {:?} type {:?} samples {:?} layers {} levels {} size \
             {}x{}x{}",
            self.format,
            self.r#type,
            self.samples,
            self.range.extent.layers,
            self.range.extent.levels,
            self.size.width,
            self.size.height,
            self.size.depth
        );
        if self.image_handle == vk::Image::null() {
            return vk::ImageView::null();
        }
        if image_format == ImageFormat::Typeless {
            if let Some(read_format) = read_format {
                let view = self.typeless_read_view(texture_type, read_format);
                if view != vk::ImageView::null() {
                    return view;
                }
            }
            let index = texture_type as usize;
            if self.storage_views.get_or_insert_default().typeless[index].is_null() {
                let info = maxwell_to_vk::surface_format(
                    self.device(),
                    FormatType::Optimal,
                    true,
                    self.format,
                );
                let view =
                    self.make_view(info.format, vk::ImageAspectFlags::COLOR, Some(texture_type));
                self.storage_views.get_or_insert_default().typeless[index] = view;
            }
            return *self.storage_views.get_or_insert_default().typeless[index];
        }
        let (row, index) = (image_format as usize, texture_type as usize);
        if self.storage_views.get_or_insert_default().formats[row][index].is_null() {
            let view = self.make_view(
                format(image_format),
                vk::ImageAspectFlags::COLOR,
                Some(texture_type),
            );
            self.storage_views.get_or_insert_default().formats[row][index] = view;
        }
        *self.storage_views.get_or_insert_default().formats[row][index]
    }

    #[must_use]
    fn typeless_read_view(
        &mut self,
        texture_type: TextureType,
        read_format: TexturePixelFormat,
    ) -> vk::ImageView {
        // The numbers of the two enums are the same.
        let read_pixel_format = surface::PIXEL_FORMATS[read_format.0 as usize];
        for view in &self.typeless_read_views {
            if view.format == read_pixel_format && view.texture_type == texture_type {
                return *view.handle;
            }
        }
        let device = Arc::clone(self.device());
        let host_format =
            maxwell_to_vk::surface_format(&device, FormatType::Optimal, false, read_pixel_format)
                .format;
        // Without format lists images aren't mutable: keep the layout-identical A8B8G8R8 format.
        let rgba_format = if device.is_khr_image_format_list_supported() {
            typeless_read_view_format(host_format)
        } else {
            None
        };
        let vk_format = rgba_format.unwrap_or(host_format);
        let view_compatible = is_view_compatible(self.format, read_pixel_format, false, true);
        let same_host_format = rgba_format.is_none()
            && host_format
                == maxwell_to_vk::surface_format(&device, FormatType::Optimal, true, self.format)
                    .format;
        if !view_compatible && !same_host_format {
            static LOGGED: AtomicBool = AtomicBool::new(false);
            if !LOGGED.swap(true, Ordering::SeqCst) {
                log_warning!(
                    "Typeless image read declared format {:?} but the bound image at 0x{:x} is {:?}, which it can't view \
                     as; reading it in its own format",
                    read_pixel_format,
                    self.gpu_addr,
                    self.format
                );
            }
            return vk::ImageView::null();
        }
        if typeless_read_format(self.format, true) != Some(read_pixel_format) {
            static LOGGED: AtomicBool = AtomicBool::new(false);
            if !LOGGED.swap(true, Ordering::SeqCst) {
                log_warning!(
                    "Typeless image read translated for a {:?} image now binds a {:?} image at 0x{:x}, whose texels it \
                     reads as {:?}",
                    read_pixel_format,
                    self.format,
                    self.gpu_addr,
                    read_pixel_format
                );
            }
        }
        let handle = self.make_view(vk_format, vk::ImageAspectFlags::COLOR, Some(texture_type));
        let view = *handle;
        self.typeless_read_views.push(ReadFormatView {
            format: read_pixel_format,
            texture_type,
            handle,
            bindless_storage_slot: 0,
        });
        view
    }

    /// O(1) cached global bindless storage-image slot for `(texture_type, image_format,
    /// read_format)`, allocating and scheduling its 1-shot descriptor write on first use without
    /// locking the bindless registry on subsequent draws/dispatches.
    #[must_use]
    pub fn bindless_storage_slot(
        &mut self,
        texture_type: TextureType,
        image_format: ImageFormat,
        is_byte_addressed: bool,
        read_format: Option<TexturePixelFormat>,
        scheduler: &mut Scheduler,
    ) -> (u32, vk::ImageView) {
        let view = self.storage_view(texture_type, image_format, is_byte_addressed, read_format);
        if view == vk::ImageView::null() {
            return (0, vk::ImageView::null());
        }
        if image_format == ImageFormat::Typeless {
            if let Some(read_format) = read_format {
                let read_pixel_format = surface::PIXEL_FORMATS[read_format.0 as usize];
                if let Some(entry) = self.typeless_read_views.iter_mut().find(|entry| {
                    entry.format == read_pixel_format && entry.texture_type == texture_type
                }) {
                    if entry.bindless_storage_slot == 0
                        && let Some(registry) = &self.bindless_registry
                    {
                        entry.bindless_storage_slot =
                            registry.allocate_storage_image(scheduler, view);
                    }
                    return (entry.bindless_storage_slot, view);
                }
            }
            let index = texture_type as usize;
            let slot = &mut self.storage_views.get_or_insert_default().typeless_slots[index];
            if *slot == 0
                && let Some(registry) = &self.bindless_registry
            {
                *slot = registry.allocate_storage_image(scheduler, view);
            }
            return (*slot, view);
        }
        let (row, index) = (image_format as usize, texture_type as usize);
        let slot = &mut self.storage_views.get_or_insert_default().format_slots[row][index];
        if *slot == 0
            && let Some(registry) = &self.bindless_registry
        {
            *slot = registry.allocate_storage_image(scheduler, view);
        }
        (*slot, view)
    }

    #[must_use]
    pub const fn is_rescaled(&self) -> bool {
        self.is_rescaled_cached
    }

    #[must_use]
    fn make_view(
        &self,
        vk_format: vk::Format,
        aspect_mask: vk::ImageAspectFlags,
        mut texture_type: Option<TextureType>,
    ) -> vkw::ImageView {
        let mut view_type = image_view_type(self.r#type);
        let mut subresource_range =
            make_subresource_range(aspect_mask, &self.compact_view_range.unwrap_or(self.range));
        let is_3d = |t: vk::ImageViewType| t == vk::ImageViewType::TYPE_3D;
        if let Some(declared) =
            texture_type.filter(|&t| is_3d(image_view_type_shader(t)) != is_3d(view_type))
        {
            // A 3D view of a 2D image (or the reverse) is invalid in Vulkan and aborts on Metal; keep the image's own type
            // when the shader's declared dimension disagrees with it.
            log_warning!(
                "Shader image type {:?} does not match view type {:?} at 0x{:x} (format={:?} size={}x{}x{}), using the \
                 view type",
                declared,
                self.r#type,
                self.gpu_addr,
                self.format,
                self.size.width,
                self.size.height,
                self.size.depth
            );
            texture_type = None;
        }
        if let Some(texture_type) = texture_type {
            view_type = image_view_type_shader(texture_type);
            match view_type {
                vk::ImageViewType::TYPE_1D_ARRAY
                | vk::ImageViewType::TYPE_2D_ARRAY
                | vk::ImageViewType::CUBE_ARRAY => {}
                _ => subresource_range.layer_count = 1,
            }
        }
        self.device()
            .get_logical()
            .create_image_view(&vk::ImageViewCreateInfo {
                image: self.image_handle,
                view_type,
                format: vk_format,
                components: vk::ComponentMapping::default(), // identity
                subresource_range,
                ..Default::default()
            })
            .expect("vkCreateImageView")
    }

    #[inline]
    #[must_use]
    pub fn handle(&self, texture_type: TextureType) -> vk::ImageView {
        let idx = texture_type as usize;
        if let Some(existing) = self.image_views[idx].get().filter(|view| view.is_some()) {
            return **existing;
        }
        if (self.allowed_view_types_mask & (1u32 << idx) as u8) == 0 {
            return vk::ImageView::null();
        }
        self.create_lazy_view(texture_type)
    }

    /// O(1) cached global bindless sampled-image slot for `texture_type`, allocating and
    /// scheduling its 1-shot descriptor write on first use. Returns `(slot, vk_image_view)`.
    #[inline(always)]
    #[must_use]
    pub fn bindless_sampled_slot(
        &self,
        texture_type: TextureType,
        scheduler: &mut Scheduler,
    ) -> (u32, vk::ImageView) {
        let idx = texture_type as usize;
        let slot = self.bindless_sampled_slots[idx].get();
        if slot != 0
            && let Some(existing) = self.image_views[idx].get()
        {
            return (slot, **existing);
        }
        self.bindless_sampled_slot_slow(texture_type, scheduler)
    }

    #[cold]
    #[inline(never)]
    fn bindless_sampled_slot_slow(
        &self,
        texture_type: TextureType,
        scheduler: &mut Scheduler,
    ) -> (u32, vk::ImageView) {
        let idx = texture_type as usize;
        let view = self.handle(texture_type);
        if view == vk::ImageView::null() {
            return (0, vk::ImageView::null());
        }
        let slot = self.bindless_sampled_slots[idx].get();
        if slot != 0 {
            return (slot, view);
        }
        let slot = self
            .bindless_registry
            .as_ref()
            .map_or(0, |registry| registry.allocate_sampled_image(scheduler, view));
        self.bindless_sampled_slots[idx].set(slot);
        (slot, view)
    }

    #[must_use]
    pub const fn image_handle(&self) -> vk::Image {
        self.image_handle
    }

    /// `slot_images` is None where C++ has made the view without them.
    #[must_use]
    pub fn backing_image<'a>(&self, slot_images: &'a SlotVector<Image>) -> Option<&'a Image> {
        self.image_id.is_valid().then(|| &slot_images[self.image_id])
    }

    #[must_use]
    pub fn render_target(&self) -> vk::ImageView {
        if self.render_target.get() != vk::ImageView::null() {
            return self.render_target.get();
        }
        if let Some(texture_type) = TextureType::from_u32(u32::from(self.rt_texture_type)) {
            self.render_target.set(self.handle(texture_type));
        }
        self.render_target.get()
    }

    #[must_use]
    pub const fn samples(&self) -> vk::SampleCountFlags {
        self.samples
    }

    #[must_use]
    pub const fn supports_depth_comparison(&self) -> bool {
        self.supports_depth_comparison
    }

    #[must_use]
    pub const fn requires_border_color_format(&self) -> bool {
        self.requires_border_color_format
    }

    #[must_use]
    pub const fn supports_minmax_filter(&self) -> bool {
        self.supports_minmax_filter
    }

    #[must_use]
    pub const fn swizzle(&self) -> &vk::ComponentMapping {
        &self.swizzle_mapping
    }

    #[must_use]
    pub const fn view_vk_format(&self) -> vk::Format {
        self.view_vk_format
    }

    #[must_use]
    pub const fn has_identity_swizzle(&self) -> bool {
        self.has_identity_swizzle
    }

    #[must_use]
    pub const fn sampler_variant_mask(&self) -> u8 {
        self.sampler_variant_mask
    }

    #[must_use]
    pub const fn gpu_addr(&self) -> GPUVAddr {
        self.base.gpu_addr
    }

    #[must_use]
    pub const fn buffer_size(&self) -> u32 {
        self.buffer_size
    }

    fn init_sampler_variant_mask(&mut self) {
        self.sampler_variant_mask = u8::from(!self.supports_anisotropy())
            | u8::from(is_pixel_format_integer(self.format)) << 1
            | u8::from(!self.supports_minmax_filter) << 2
            | u8::from(self.requires_border_color_format) << 3
            | u8::from(is_pixel_format_srgb(self.format)) << 4
            | u8::from(!self.has_identity_swizzle) << 5;
    }
}

/// `Shader::IsByteAddressed32BitColorFormat` (shader_recompiler/byte_addressed_image.h:9). `Shader::TexturePixelFormat` has the
/// numbers of `PixelFormat`.
const fn is_byte_addressed_32_bit_color_format(format: PixelFormat) -> bool {
    matches!(
        format,
        PixelFormat::R32_UINT
            | PixelFormat::R32_SINT
            | PixelFormat::R32_FLOAT
            | PixelFormat::R16G16_UNORM
            | PixelFormat::R16G16_FLOAT
            | PixelFormat::R16G16_UINT
            | PixelFormat::R16G16_SINT
            | PixelFormat::R16G16_SNORM
            | PixelFormat::A8B8G8R8_UNORM
            | PixelFormat::A8B8G8R8_SNORM
            | PixelFormat::A8B8G8R8_SINT
            | PixelFormat::A8B8G8R8_UINT
    )
}

/// `Shader::IsExtendedStorageFormat` (shader_recompiler/typeless_read_format.h:12): true for the formats SPIR-V declares only
/// with StorageImageExtendedFormats.
const fn is_extended_storage_format(format: PixelFormat) -> bool {
    !matches!(
        format,
        PixelFormat::A8B8G8R8_UNORM
            | PixelFormat::A8B8G8R8_SNORM
            | PixelFormat::A8B8G8R8_UINT
            | PixelFormat::A8B8G8R8_SINT
            | PixelFormat::R16G16B16A16_FLOAT
            | PixelFormat::R16G16B16A16_UINT
            | PixelFormat::R16G16B16A16_SINT
            | PixelFormat::R32G32B32A32_FLOAT
            | PixelFormat::R32G32B32A32_UINT
            | PixelFormat::R32G32B32A32_SINT
            | PixelFormat::R32_FLOAT
            | PixelFormat::R32_UINT
            | PixelFormat::R32_SINT
    )
}

/// `Shader::TypelessReadFormat` (shader_recompiler/typeless_read_format.h:37): the format a typeless image read declares on a
/// host without formatless storage image reads: that of the image bound when the shader was translated, sRGB read as UNORM
/// since storage images have no sRGB. None when SPIR-V has no such format (BGRA, packed 16-bit, compressed, depth) or it is an
/// extended format the host doesn't support.
const fn typeless_read_format(bound: PixelFormat, extended_formats: bool) -> Option<PixelFormat> {
    let format = match bound {
        PixelFormat::A8B8G8R8_SRGB => PixelFormat::A8B8G8R8_UNORM,
        PixelFormat::R16G16B16X16_FLOAT => PixelFormat::R16G16B16A16_FLOAT,
        PixelFormat::A8B8G8R8_UNORM
        | PixelFormat::A8B8G8R8_SNORM
        | PixelFormat::A8B8G8R8_UINT
        | PixelFormat::A8B8G8R8_SINT
        | PixelFormat::A2B10G10R10_UNORM
        | PixelFormat::A2B10G10R10_UINT
        | PixelFormat::B10G11R11_FLOAT
        | PixelFormat::R16G16B16A16_FLOAT
        | PixelFormat::R16G16B16A16_UNORM
        | PixelFormat::R16G16B16A16_SNORM
        | PixelFormat::R16G16B16A16_UINT
        | PixelFormat::R16G16B16A16_SINT
        | PixelFormat::R32G32B32A32_FLOAT
        | PixelFormat::R32G32B32A32_UINT
        | PixelFormat::R32G32B32A32_SINT
        | PixelFormat::R32G32_FLOAT
        | PixelFormat::R32G32_UINT
        | PixelFormat::R32G32_SINT
        | PixelFormat::R16G16_FLOAT
        | PixelFormat::R16G16_UNORM
        | PixelFormat::R16G16_SNORM
        | PixelFormat::R16G16_UINT
        | PixelFormat::R16G16_SINT
        | PixelFormat::R8G8_UNORM
        | PixelFormat::R8G8_SNORM
        | PixelFormat::R8G8_UINT
        | PixelFormat::R8G8_SINT
        | PixelFormat::R32_FLOAT
        | PixelFormat::R32_UINT
        | PixelFormat::R32_SINT
        | PixelFormat::R16_FLOAT
        | PixelFormat::R16_UNORM
        | PixelFormat::R16_SNORM
        | PixelFormat::R16_UINT
        | PixelFormat::R16_SINT
        | PixelFormat::R8_UNORM
        | PixelFormat::R8_SNORM
        | PixelFormat::R8_UINT
        | PixelFormat::R8_SINT => bound,
        _ => return None,
    };
    if is_extended_storage_format(format) && !extended_formats {
        return None;
    }
    Some(format)
}

/// `class ImageAlloc : public VideoCommon::ImageAllocBase {}`.
pub type ImageAlloc = ImageAllocBase;

#[derive(Default)]
pub struct CustomBorderColorBudget {
    device_ptr: Option<Arc<Device>>,
    held: usize,
}

impl CustomBorderColorBudget {
    pub fn try_acquire(&mut self, device: &Arc<Device>, count: usize) -> bool {
        if !device.try_reserve_custom_border_color_samplers(count) {
            return false;
        }
        self.device_ptr = Some(Arc::clone(device));
        self.held += count;
        true
    }

    /// `Release(count)`.
    pub fn release_count(&mut self, count: usize) {
        if let Some(device) = &self.device_ptr {
            device.release_custom_border_color_samplers(count);
        }
        self.held -= count;
    }

    fn release(&mut self) {
        if self.device_ptr.is_some() {
            self.release_count(self.held);
        }
        self.device_ptr = None;
    }
}

impl Drop for CustomBorderColorBudget {
    fn drop(&mut self) {
        self.release();
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct VariantKey {
    reduce_anisotropy: bool,
    force_nearest: bool,
    drop_reduction: bool,
    drop_custom_border: bool,
    srgb_border: bool,
    drop_compare: bool,
    swizzle: [vk::ComponentSwizzle; 4],
}

impl VariantKey {
    fn has_swizzle(&self) -> bool {
        self.swizzle != [vk::ComponentSwizzle::default(); 4]
    }
}

struct Variant {
    key: VariantKey,
    sampler: vkw::Sampler,
    binding: SamplerBinding,
    bindless_slot: u32,
}

impl Drop for ImageView {
    fn drop(&mut self) {
        let Some(registry) = &self.bindless_registry else {
            return;
        };
        for slot in &self.bindless_sampled_slots {
            let s = slot.get();
            if s != 0 {
                registry.retire_sampled_image_slot(s);
            }
        }
        if let Some(storage) = &self.storage_views {
            for row in &storage.format_slots {
                for &slot in row {
                    if slot != 0 {
                        registry.retire_storage_image_slot(slot);
                    }
                }
            }
            for &slot in &storage.typeless_slots {
                if slot != 0 {
                    registry.retire_storage_image_slot(slot);
                }
            }
            for row in &storage.formats {
                for view in row {
                    if view.is_some() {
                        registry.retire_transient_image_view(**view);
                    }
                }
            }
            for view in &storage.typeless {
                if view.is_some() {
                    registry.retire_transient_image_view(**view);
                }
            }
        }
        for view in &self.typeless_read_views {
            if view.bindless_storage_slot != 0 {
                registry.retire_storage_image_slot(view.bindless_storage_slot);
            }
            if view.handle.is_some() {
                registry.retire_transient_image_view(*view.handle);
            }
        }
    }
}

const MAX_VARIANTS: usize = 32;

/// Left out, as they are for one game each: the LOD bias that Ocarina's FSR adds (`OcarinaFsrLodBias`,
/// vk_texture_cache.cpp:6178, with `added_lod_bias`, `drop_lod_bias` and `drop_lod_bias_handle`), and the LOD clamps of The
/// Duskbloods for a sampler without mipmap filtering (6247).
pub struct Sampler {
    variants: Vec<Variant>,
    custom_border_color_budget: CustomBorderColorBudget,
    default_handle: vk::Sampler,
    variant_check_mask: u8,

    device_ptr: Arc<Device>,
    bindless_registry: Option<Arc<crate::renderer_vulkan::vk_bindless::BindlessRegistry>>,
    descriptor: TSCEntry,
    base_ci: vk::SamplerCreateInfo<'static>,
    reduction_mode: vk::SamplerReductionMode,
    border_color: [f32; 4],
    srgb_border_color: [f32; 4],
    default_anisotropy: f32,

    has_added_anisotropy: bool,
    has_linear_filtering: bool,
    has_depth_comparison: bool,
    has_minmax_reduction: bool,
    has_custom_border_colors: bool,
    has_srgb_border_color: bool,
    needs_swizzle_mapping: bool,
}

// SAFETY: the only pointer is `base_ci.p_next`, which is null.
unsafe impl Send for Sampler {}
// SAFETY: as above.
unsafe impl Sync for Sampler {}

impl Sampler {
    #[must_use]
    pub fn new(runtime: &mut TextureCacheRuntime, tsc: &TSCEntry) -> Self {
        let device = Arc::clone(&runtime.device);
        let border_color = tsc.border_color();
        let srgb_border_color = tsc.srgb_border_color();

        let max_anisotropy = tsc.max_anisotropy().clamp(1.0, 16.0);
        let default_anisotropy = (1u32 << tsc.max_anisotropy_field()) as f32;

        let mag_filter = maxwell_to_vk::sampler::filter(tsc.mag_filter());
        let min_filter = maxwell_to_vk::sampler::filter(tsc.min_filter());
        let mipmap_mode = maxwell_to_vk::sampler::mipmap_mode(tsc.mipmap_filter());

        let wrap_u = maxwell_to_vk::sampler::wrap_mode(&device, tsc.wrap_u(), tsc.mag_filter());
        let wrap_v = maxwell_to_vk::sampler::wrap_mode(&device, tsc.wrap_v(), tsc.mag_filter());
        let wrap_p = maxwell_to_vk::sampler::wrap_mode(&device, tsc.wrap_p(), tsc.mag_filter());
        let samples_border = wrap_u == vk::SamplerAddressMode::CLAMP_TO_BORDER
            || wrap_v == vk::SamplerAddressMode::CLAMP_TO_BORDER
            || wrap_p == vk::SamplerAddressMode::CLAMP_TO_BORDER;

        let reduction_mode = maxwell_to_vk::sampler_reduction(tsc.reduction_filter());

        let has_added_anisotropy = max_anisotropy > default_anisotropy;
        let has_linear_filtering = mag_filter == vk::Filter::LINEAR
            || min_filter == vk::Filter::LINEAR
            || mipmap_mode == vk::SamplerMipmapMode::LINEAR;
        let has_depth_comparison = tsc.depth_compare_enabled() != 0;
        let mut has_minmax_reduction = reduction_mode != vk::SamplerReductionMode::WEIGHTED_AVERAGE;
        let has_srgb_border_color = tsc.srgb_conversion() != 0 && srgb_border_color != border_color;
        if has_minmax_reduction && !device.is_ext_sampler_filter_minmax_supported() {
            log_warning!("VK_EXT_sampler_filter_minmax is required");
            has_minmax_reduction = false;
        }
        let has_custom_border_colors = samples_border && device.is_custom_border_color_usable();
        let needs_swizzle_mapping =
            has_custom_border_colors && device.needs_border_color_swizzle_mapping();

        let mut min_lod = 0.0;
        let mut max_lod = 0.25;
        if tsc.mipmap_filter() != TextureMipmapFilter::None {
            min_lod = tsc.min_lod();
            max_lod = tsc.max_lod();
            // NX2EMU_FORCE_LOD0: sample only the top mip level (debug aid for mip layout problems).
            static FORCE_LOD0: OnceLock<bool> = OnceLock::new();
            if *FORCE_LOD0.get_or_init(|| getenv("NX2EMU_FORCE_LOD0").is_some()) {
                min_lod = 0.0;
                max_lod = 0.25;
            }
        }
        let mut lod_bias = tsc.lod_bias();
        if !device.supports_sampler_mip_lod_bias() {
            lod_bias = 0.0;
        }
        let base_ci = vk::SamplerCreateInfo {
            mag_filter,
            min_filter,
            mipmap_mode,
            address_mode_u: wrap_u,
            address_mode_v: wrap_v,
            address_mode_w: wrap_p,
            mip_lod_bias: lod_bias,
            anisotropy_enable: vk::Bool32::from(max_anisotropy > 1.0),
            max_anisotropy,
            compare_enable: tsc.depth_compare_enabled(),
            compare_op: maxwell_to_vk::sampler::depth_compare_function(tsc.depth_compare_func()),
            min_lod,
            max_lod,
            border_color: vk::BorderColor::FLOAT_CUSTOM_EXT,
            unnormalized_coordinates: vk::FALSE,
            ..Default::default()
        };
        let mut sampler = Self {
            variants: Vec::with_capacity(1),
            custom_border_color_budget: CustomBorderColorBudget::default(),
            default_handle: vk::Sampler::null(),
            variant_check_mask: 0xff,
            device_ptr: device,
            bindless_registry: runtime.bindless_registry.clone(),
            descriptor: *tsc,
            base_ci,
            reduction_mode,
            border_color,
            srgb_border_color,
            default_anisotropy,
            has_added_anisotropy,
            has_linear_filtering,
            has_depth_comparison,
            has_minmax_reduction,
            has_custom_border_colors,
            has_srgb_border_color,
            needs_swizzle_mapping,
        };
        sampler.emplace(VariantKey::default(), Some(&runtime.fallback_sampler));
        sampler.default_handle = sampler.variants[0].binding.handle;
        sampler.variant_check_mask = u8::from(has_added_anisotropy)
            | u8::from(has_linear_filtering) << 1
            | u8::from(has_minmax_reduction) << 2
            | u8::from(has_custom_border_colors) << 3
            | u8::from(has_srgb_border_color) << 4
            | u8::from(needs_swizzle_mapping) << 5
            | u8::from(has_depth_comparison) << 6;
        if runtime.fallback_sampler.handle == vk::Sampler::null() {
            runtime.fallback_sampler = sampler.variants[0].binding;
        }
        sampler
    }

    #[must_use]
    pub const fn handle(&self) -> vk::Sampler {
        self.default_handle
    }

    #[inline]
    #[must_use]
    pub fn handle_for(&mut self, image_view: &ImageView, is_depth: bool) -> vk::Sampler {
        let low_check = image_view.sampler_variant_mask() | if is_depth { 0x00 } else { 0x40 };
        if (self.variant_check_mask & low_check) == 0 {
            return self.default_handle;
        }
        self.handle_for_slow(image_view, is_depth)
    }

    /// The guest descriptor and the host state built from it, for NX2EMU_FRAME_DUMP_SAMPLED.
    #[must_use]
    pub const fn descriptor(&self) -> &TSCEntry {
        &self.descriptor
    }

    #[must_use]
    pub const fn create_info(&self) -> &vk::SamplerCreateInfo<'static> {
        &self.base_ci
    }

    #[must_use]
    fn make_key(&self, image_view: &ImageView, is_depth: bool) -> VariantKey {
        let mut key = VariantKey {
            reduce_anisotropy: self.has_added_anisotropy && !image_view.supports_anisotropy(),
            force_nearest: self.has_linear_filtering && is_pixel_format_integer(image_view.format),
            drop_reduction: self.has_minmax_reduction && !image_view.supports_minmax_filter(),
            drop_custom_border: self.has_custom_border_colors
                && image_view.requires_border_color_format(),
            srgb_border: self.has_srgb_border_color && is_pixel_format_srgb(image_view.format),
            // A compare-enabled TSC read by a plain (non-Dref) sample: Maxwell ignores the comparison, Vulkan leaves it
            // undefined and AMD returns the 0/1 compare result (Ocarina forest fog composite read alpha 0 -> black screen).
            // Use a variant without comparison.
            drop_compare: self.has_depth_comparison && !is_depth,
            swizzle: Default::default(),
        };
        if self.needs_swizzle_mapping
            && !key.drop_custom_border
            && !image_view.has_identity_swizzle()
        {
            let mapping = image_view.swizzle();
            key.swizzle = [mapping.r, mapping.g, mapping.b, mapping.a];
        }
        key
    }

    #[must_use]
    fn find(&self, key: &VariantKey) -> vk::Sampler {
        self.variants
            .iter()
            .find(|variant| variant.key == *key)
            .map_or(vk::Sampler::null(), |variant| variant.binding.handle)
    }

    fn emplace(&mut self, mut key: VariantKey, fallback: Option<&SamplerBinding>) -> vk::Sampler {
        let mut custom_border = self.has_custom_border_colors && !key.drop_custom_border;
        if custom_border && !self.custom_border_color_budget.try_acquire(&self.device_ptr, 1) {
            custom_border = false;
            key.drop_custom_border = true;
            key.swizzle = Default::default();
            let existing = self.find(&key);
            if existing != vk::Sampler::null() {
                return existing;
            }
        }

        let mut color = self.border_color;
        if key.srgb_border {
            color = self.srgb_border_color;
        }
        // The chain is put together from its end, as in C++: border, mapping, reduction.
        let mut border_ci = vk::SamplerCustomBorderColorCreateInfoEXT::default()
            .custom_border_color(vk::ClearColorValue { float32: color })
            .format(vk::Format::UNDEFINED);
        let mut mapping_ci = vk::SamplerBorderColorComponentMappingCreateInfoEXT::default()
            .components(vk::ComponentMapping {
                r: key.swizzle[0],
                g: key.swizzle[1],
                b: key.swizzle[2],
                a: key.swizzle[3],
            })
            .srgb(false);
        let mut reduction_ci =
            vk::SamplerReductionModeCreateInfo::default().reduction_mode(self.reduction_mode);

        let mut create_info = self.base_ci;
        if key.drop_compare {
            create_info.compare_enable = vk::FALSE;
        }
        if custom_border {
            create_info = create_info.push_next(&mut border_ci);
            if key.has_swizzle() {
                create_info = create_info.push_next(&mut mapping_ci);
            }
        }
        if self.has_minmax_reduction && !key.drop_reduction {
            create_info = create_info.push_next(&mut reduction_ci);
        }
        if key.force_nearest {
            create_info.mag_filter = vk::Filter::NEAREST;
            create_info.min_filter = vk::Filter::NEAREST;
            create_info.mipmap_mode = vk::SamplerMipmapMode::NEAREST;
            create_info.anisotropy_enable = vk::FALSE;
            create_info.max_anisotropy = 1.0;
        } else if key.reduce_anisotropy {
            create_info.anisotropy_enable = vk::Bool32::from(self.default_anisotropy > 1.0);
            create_info.max_anisotropy = self.default_anisotropy;
        }
        if !custom_border {
            create_info.border_color = convert_border_color(&color);
        }
        let mut variant = Variant {
            key,
            sampler: vkw::Sampler::default(),
            binding: SamplerBinding {
                handle: vk::Sampler::null(),
                compatibility: Compatibility {
                    mag_linear: create_info.mag_filter == vk::Filter::LINEAR,
                    min_linear: create_info.min_filter == vk::Filter::LINEAR,
                    mipmap_linear: create_info.mipmap_mode == vk::SamplerMipmapMode::LINEAR,
                    anisotropy: create_info.anisotropy_enable != vk::FALSE,
                    compare: create_info.compare_enable != vk::FALSE,
                    minmax: self.has_minmax_reduction && !key.drop_reduction,
                    clamp_to_border: create_info.address_mode_u
                        == vk::SamplerAddressMode::CLAMP_TO_BORDER
                        || create_info.address_mode_v == vk::SamplerAddressMode::CLAMP_TO_BORDER
                        || create_info.address_mode_w == vk::SamplerAddressMode::CLAMP_TO_BORDER,
                    custom_border,
                },
            },
            bindless_slot: 0,
        };
        match self.device_ptr.get_logical().create_sampler(&create_info) {
            Ok(sampler) => {
                variant.sampler = sampler;
                variant.binding.handle = *variant.sampler;
            }
            Err(result) => {
                if custom_border {
                    self.custom_border_color_budget.release_count(1);
                }
                assert!(
                    result == vk::Result::ERROR_TOO_MANY_OBJECTS
                        || result == vk::Result::ERROR_OUT_OF_HOST_MEMORY
                        || result == vk::Result::ERROR_OUT_OF_DEVICE_MEMORY,
                    "vkCreateSampler: {result}"
                );
                let compatible = self.variants.iter().find(|existing| {
                    existing.binding.compatibility == variant.binding.compatibility
                        && (!custom_border || existing.key.swizzle == key.swizzle)
                });
                if let Some(compatible) = compatible {
                    variant.binding.handle = compatible.binding.handle;
                } else if let Some(fallback) = fallback.filter(|fallback| {
                    fallback.compatibility == variant.binding.compatibility && !custom_border
                }) {
                    variant.binding.handle = fallback.handle;
                }
                assert!(variant.binding.handle != vk::Sampler::null(), "vkCreateSampler: {result}");
                static WARNINGS: AtomicU32 = AtomicU32::new(0);
                if WARNINGS.fetch_add(1, Ordering::Relaxed) < 8 {
                    log_error!(
                        "The driver refused a sampler ({}, its limit is {}): using another one",
                        result,
                        self.device_ptr.get_max_sampler_allocation_count()
                    );
                }
            }
        }
        let handle = variant.binding.handle;
        self.variants.push(variant);
        handle
    }

    #[cold]
    #[inline(never)]
    fn handle_for_slow(&mut self, image_view: &ImageView, is_depth: bool) -> vk::Sampler {
        let mut key = self.make_key(image_view, is_depth);
        if self.variants.len() >= MAX_VARIANTS {
            key.srgb_border = false;
            key.swizzle = Default::default();
        }
        let mut handle =
            if key == VariantKey::default() { self.default_handle } else { self.find(&key) };
        if handle == vk::Sampler::null() {
            handle = self.emplace(key, None);
        }
        handle
    }

    /// O(1) cached global bindless sampler slot for `(image_view, is_depth)`, allocating and
    /// scheduling its 1-shot descriptor write on first use.
    #[inline(always)]
    #[must_use]
    pub fn bindless_slot_for(
        &mut self,
        image_view: &ImageView,
        is_depth: bool,
        scheduler: &mut Scheduler,
    ) -> u32 {
        let low_check = image_view.sampler_variant_mask() | if is_depth { 0x00 } else { 0x40 };
        if (self.variant_check_mask & low_check) == 0 {
            let slot = self.variants[0].bindless_slot;
            if slot != 0 {
                return slot;
            }
        }
        self.bindless_slot_for_slow(image_view, is_depth, scheduler)
    }

    #[cold]
    #[inline(never)]
    fn bindless_slot_for_slow(
        &mut self,
        image_view: &ImageView,
        is_depth: bool,
        scheduler: &mut Scheduler,
    ) -> u32 {
        let low_check = image_view.sampler_variant_mask() | if is_depth { 0x00 } else { 0x40 };
        let idx = if (self.variant_check_mask & low_check) == 0 {
            0
        } else {
            let mut key = self.make_key(image_view, is_depth);
            if self.variants.len() >= MAX_VARIANTS {
                key.srgb_border = false;
                key.swizzle = Default::default();
            }
            if let Some(pos) = self.variants.iter().position(|v| v.key == key) {
                pos
            } else {
                let _ = self.emplace(key, None);
                self.variants.len() - 1
            }
        };
        let slot = self.variants[idx].bindless_slot;
        if slot != 0 {
            return slot;
        }
        let handle = self.variants[idx].binding.handle;
        let slot = self
            .bindless_registry
            .as_ref()
            .map_or(0, |registry| registry.allocate_sampler(scheduler, handle));
        self.variants[idx].bindless_slot = slot;
        slot
    }
}

impl Drop for Sampler {
    fn drop(&mut self) {
        let Some(registry) = &self.bindless_registry else {
            return;
        };
        for variant in &self.variants {
            if variant.bindless_slot != 0 {
                registry.retire_sampler_slot(variant.bindless_slot);
            }
        }
    }
}

/// `TextureCacheParams`: the texture cache is written for Vulkan alone, so the types that it names there are used directly.
pub struct TextureCacheParams;

impl TextureCacheParams {
    pub const ENABLE_VALIDATION: bool = true;
    pub const FRAMEBUFFER_BLITS: bool = false;
    pub const HAS_EMULATED_COPIES: bool = false;
    pub const HAS_DEVICE_MEMORY_INFO: bool = true;
    pub const IMPLEMENTS_ASYNC_DOWNLOADS: bool = true;
    pub const HAS_MSAA_DOWNLOADS: bool = true;
}

pub type AsyncBuffer = StagingBufferRef;
pub type BufferType = vk::Buffer;
