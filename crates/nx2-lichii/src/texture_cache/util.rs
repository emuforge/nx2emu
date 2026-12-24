//! `video_core/texture_cache/util` (.h and .cpp) of Lichii.
//!
//! SPDX-FileCopyrightText: Copyright 2025 Eden Emulator Project
//! SPDX-FileCopyrightText: Ryujinx Team and Contributors
//! SPDX-License-Identifier: GPL-3.0-or-later AND GPL-2.0-or-later AND MIT
//!
//! This files contains code from Ryujinx
//! A copy of the code can be obtained from https://github.com/Ryujinx/Ryujinx
//! The sections using code from Ryujinx are marked with a link to the original version
//!
//! Guest memory gives no pointers here (see `memory_manager`), so what C++ reads or writes in place goes through a buffer.
//! `PrefaultGuestMemory` (util.cpp:869) only does something on Windows and is left out.

use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};

use crate::cache_types::{DAddr, GPUVAddr, VAddr};
use crate::common::alignment::{align_up, align_up_log2};
use crate::common::div_ceil::{div_ceil, div_ceil_log2, div_ceil_u64};
use crate::common::scratch_buffer::ScratchBuffer;
use crate::common::settings::{AstcRecompression, ResolutionScalingInfo, get_astc_recompression};
use crate::compatible_formats::is_view_compatible;
use crate::maxwell_dma;
use crate::memory_manager::MemoryManager;
use crate::surface::{
    PixelFormat, SurfaceType, bytes_per_block, default_block_height, default_block_width,
    get_format_type, is_pixel_format_astc,
};
use crate::texture_cache::decode_bc::{converted_bytes_per_block, decompress_bcn};
use crate::texture_cache::format_lookup_table::pixel_format_from_texture_info;
use crate::texture_cache::host_mip_limits::{host_mip_level_count, is_host_mip_level};
use crate::texture_cache::image_base::{ImageBase, ImageFlagBits};
use crate::texture_cache::image_info::ImageInfo;
use crate::texture_cache::samples_helper::samples_log2;
use crate::texture_cache::types::{
    BufferImageCopy, Extent2D, Extent3D, ImageCopy, ImageType, ImageViewType, LevelRect,
    MAX_MIP_LEVELS, Offset3D, RelaxedOptions, SubresourceBase, SubresourceExtent,
    SubresourceLayers, SwizzleParameters,
};
use crate::textures::decoders::{
    GOB_SIZE, GOB_SIZE_SHIFT, GOB_SIZE_X, GOB_SIZE_X_SHIFT, GOB_SIZE_Y, GOB_SIZE_Y_SHIFT,
    GOB_SIZE_Z, GOB_SIZE_Z_SHIFT, swizzle_texture, unswizzle_texture,
};
use crate::textures::texture::TICEntry;
use crate::textures::unswizzle_worker::UnswizzleWorker;
use crate::textures::workers::{SharedOutput, run_with_helpers};
use crate::textures::{astc, bcn};

pub type LevelArray = [u32; MAX_MIP_LEVELS];

#[derive(Clone, Copy, Debug)]
pub struct OverlapResult {
    pub gpu_addr: GPUVAddr,
    pub cpu_addr: VAddr,
    pub resources: SubresourceExtent,
}

#[derive(Clone, Copy, Debug)]
pub struct UnswizzleRowRun {
    pub src_addr: GPUVAddr,
    pub guest_bytes: usize,
    pub host_offset: usize,
    pub host_bytes: usize,
    pub run_tiles: u32,
    pub tile_rows: u32,
    pub block: Extent3D,
    pub run_alignment: u32,
}

#[derive(Clone, Debug)]
pub struct UnswizzlePlan {
    pub copies: Vec<BufferImageCopy>,
    pub runs: Vec<UnswizzleRowRun>,
    pub total_host_bytes: usize,
    pub bpp_log2: u32,
    pub native_tiling: bool,
    pub layout_valid: bool,
}

impl Default for UnswizzlePlan {
    fn default() -> Self {
        Self {
            copies: Vec::new(),
            runs: Vec::new(),
            total_host_bytes: 0,
            bpp_log2: 0,
            native_tiling: false,
            layout_valid: true,
        }
    }
}

/// The surface clip's right edge the bound render targets were looked up with. A padded target's
/// lookup width depends on it, and the clip sets only the shared render-target dirty flag.
#[derive(Clone, Copy, Debug, Default)]
pub struct RenderTargetClip {
    pub right: u32,
}

impl RenderTargetClip {
    /// Records `clip_right` and returns whether the targets must be looked up again for it.
    pub const fn update(&mut self, clip_right: u32) -> bool {
        let moved = clip_right != self.right;
        self.right = clip_right;
        moved
    }
}

#[derive(Clone, Copy, Debug)]
struct LevelInfo {
    size: Extent3D,
    block: Extent3D,
    tile_size: Extent2D,
    bpp_log2: u32,
    tile_width_spacing: u32,
    num_levels: u32,
}

const fn extent_3d(width: u32, height: u32, depth: u32) -> Extent3D {
    Extent3D { width, height, depth }
}

const fn adjust_tile_shift(mut shift: u32, unit_factor: u32, dimension: u32) -> u32 {
    if shift == 0 {
        return 0;
    }
    let mut x = unit_factor.wrapping_shl(shift - 1);
    if x >= dimension {
        loop {
            shift -= 1;
            if shift == 0 {
                break;
            }
            x >>= 1;
            if x < dimension {
                break;
            }
        }
    }
    shift
}

const fn adjust_mip_dimension(size: u32, level: u32) -> u32 {
    let size = size >> level;
    if size > 1 { size } else { 1 }
}

const fn adjust_mip_size(size: Extent3D, level: u32) -> Extent3D {
    extent_3d(
        adjust_mip_dimension(size.width, level),
        adjust_mip_dimension(size.height, level),
        adjust_mip_dimension(size.depth, level),
    )
}

fn adjust_samples_size(size: Extent3D, num_samples: u32) -> Extent3D {
    let (samples_x, samples_y) = samples_log2(num_samples as i32);
    extent_3d(size.width >> samples_x, size.height >> samples_y, size.depth)
}

const fn adjust_mip_block_dimension(
    gob_extent: u32,
    num_tiles: u32,
    mut block_size: u32,
    mut level: u32,
) -> u32 {
    loop {
        while block_size > 0 && num_tiles <= (1u32 << (block_size - 1)) * gob_extent {
            block_size -= 1;
        }
        if level == 0 {
            break;
        }
        level -= 1;
    }
    block_size
}

const fn adjust_mip_block_size(
    num_tiles: Extent3D,
    block_size: Extent3D,
    level: u32,
    num_levels: u32,
) -> Extent3D {
    extent_3d(
        adjust_mip_block_dimension(GOB_SIZE_X, num_tiles.width, block_size.width, level),
        adjust_mip_block_dimension(GOB_SIZE_Y, num_tiles.height, block_size.height, level),
        if level == 0 && num_levels == 1 {
            block_size.depth
        } else {
            adjust_mip_block_dimension(GOB_SIZE_Z, num_tiles.depth, block_size.depth, level)
        },
    )
}

const fn adjust_tile_size(size: Extent3D, tile_size: Extent2D) -> Extent3D {
    extent_3d(
        div_ceil(size.width, tile_size.width),
        div_ceil(size.height, tile_size.height),
        size.depth,
    )
}

const fn bytes_per_block_log2(bytes_per_block: u32) -> u32 {
    bytes_per_block.leading_zeros() ^ 0x1F
}

const fn format_bytes_per_block_log2(format: PixelFormat) -> u32 {
    bytes_per_block_log2(bytes_per_block(format))
}

const fn num_blocks(size: Extent3D, tile_size: Extent2D) -> u32 {
    let num_blocks = adjust_tile_size(size, tile_size);
    num_blocks.width.wrapping_mul(num_blocks.height).wrapping_mul(num_blocks.depth)
}

const fn adjust_size(size: u32, level: u32, block_size: u32) -> u32 {
    div_ceil(adjust_mip_dimension(size, level), block_size)
}

const fn default_block_size(format: PixelFormat) -> Extent2D {
    Extent2D { width: default_block_width(format), height: default_block_height(format) }
}

const fn num_level_blocks(info: &LevelInfo, level: u32) -> Extent3D {
    extent_3d(
        adjust_size(info.size.width, level, info.tile_size.width) << info.bpp_log2,
        adjust_size(info.size.height, level, info.tile_size.height),
        adjust_mip_dimension(info.size.depth, level),
    )
}

const fn tile_shift(info: &LevelInfo, level: u32) -> Extent3D {
    if level == 0 && info.num_levels == 1 {
        return info.block;
    }
    let blocks = num_level_blocks(info, level);
    extent_3d(
        adjust_tile_shift(info.block.width, GOB_SIZE_X, blocks.width),
        adjust_tile_shift(info.block.height, GOB_SIZE_Y, blocks.height),
        adjust_tile_shift(info.block.depth, GOB_SIZE_Z, blocks.depth),
    )
}

const fn gob_size(bpp_log2: u32, block_height: u32, tile_width_spacing: u32) -> Extent2D {
    Extent2D {
        width: GOB_SIZE_X_SHIFT - bpp_log2 + tile_width_spacing,
        height: GOB_SIZE_Y_SHIFT + block_height,
    }
}

const fn is_smaller_than_gob_size(num_tiles: Extent3D, gob: Extent2D, block_depth: u32) -> bool {
    num_tiles.width <= (1u32 << gob.width)
        || num_tiles.height <= (1u32 << gob.height)
        || num_tiles.depth < (1u32 << block_depth)
}

const fn stride_alignment_gob(
    num_tiles: Extent3D,
    block: Extent3D,
    gob: Extent2D,
    bpp_log2: u32,
) -> u32 {
    if is_smaller_than_gob_size(num_tiles, gob, block.depth) {
        GOB_SIZE_X_SHIFT - bpp_log2
    } else {
        gob.width
    }
}

const fn stride_alignment(
    num_tiles: Extent3D,
    block: Extent3D,
    bpp_log2: u32,
    tile_width_spacing: u32,
) -> u32 {
    let gob = gob_size(bpp_log2, block.height, tile_width_spacing);
    stride_alignment_gob(num_tiles, block, gob, bpp_log2)
}

const fn num_gobs(info: &LevelInfo, level: u32) -> Extent2D {
    let blocks = num_level_blocks(info, level);
    let gobs = Extent2D {
        width: div_ceil_log2(blocks.width, GOB_SIZE_X_SHIFT),
        height: div_ceil_log2(blocks.height, GOB_SIZE_Y_SHIFT),
    };
    let gob = gob_size(info.bpp_log2, info.block.height, info.tile_width_spacing);
    let is_small = is_smaller_than_gob_size(blocks, gob, info.block.depth);
    let alignment = if is_small { 0 } else { info.tile_width_spacing };
    Extent2D { width: align_up_log2(gobs.width, alignment as usize), height: gobs.height }
}

const fn level_tiles(info: &LevelInfo, level: u32) -> Extent3D {
    let blocks = num_level_blocks(info, level);
    let tile_shift = tile_shift(info, level);
    let gobs = num_gobs(info, level);
    extent_3d(
        div_ceil_log2(gobs.width, tile_shift.width),
        div_ceil_log2(gobs.height, tile_shift.height),
        div_ceil_log2(blocks.depth, tile_shift.depth),
    )
}

const fn calculate_level_size(info: &LevelInfo, level: u32) -> u32 {
    let tile_shift = tile_shift(info, level);
    let tiles = level_tiles(info, level);
    let num_tiles = tiles.width.wrapping_mul(tiles.height).wrapping_mul(tiles.depth);
    let shift = GOB_SIZE_SHIFT + tile_shift.width + tile_shift.height + tile_shift.depth;
    num_tiles.wrapping_shl(shift)
}

fn calculate_level_sizes(info: &LevelInfo, num_levels: u32) -> LevelArray {
    debug_assert!(num_levels as usize <= MAX_MIP_LEVELS);
    let mut sizes = [0; MAX_MIP_LEVELS];
    for (level, size) in sizes.iter_mut().enumerate().take(num_levels as usize) {
        *size = calculate_level_size(info, level as u32);
    }
    sizes
}

fn calculate_level_bytes(sizes: &LevelArray, num_levels: u32) -> u32 {
    sizes[..num_levels as usize].iter().fold(0, |sum, size| sum.wrapping_add(*size))
}

const fn make_level_info_of(
    format: PixelFormat,
    size: Extent3D,
    block: Extent3D,
    tile_width_spacing: u32,
    num_levels: u32,
) -> LevelInfo {
    LevelInfo {
        size,
        block,
        tile_size: default_block_size(format),
        bpp_log2: bytes_per_block_log2(bytes_per_block(format)),
        tile_width_spacing,
        num_levels,
    }
}

const fn make_level_info(info: &ImageInfo) -> LevelInfo {
    make_level_info_of(
        info.format,
        info.size,
        info.block,
        info.tile_width_spacing,
        info.resources.levels as u32,
    )
}

const fn calculate_level_offset(
    format: PixelFormat,
    size: Extent3D,
    block: Extent3D,
    tile_width_spacing: u32,
    level: u32,
) -> u32 {
    let info = make_level_info_of(format, size, block, tile_width_spacing, level);
    let mut offset = 0u32;
    let mut current_level = 0;
    while current_level < level {
        offset = offset.wrapping_add(calculate_level_size(&info, current_level));
        current_level += 1;
    }
    offset
}

const fn align_layer_size(
    size_bytes: u32,
    size: Extent3D,
    mut block: Extent3D,
    tile_size_y: u32,
    tile_width_spacing: u32,
) -> u32 {
    // https://github.com/Ryujinx/Ryujinx/blob/1c9aba6de1520aea5480c032e0ff5664ac1bb36f/Ryujinx.Graphics.Texture/SizeCalculator.cs#L134
    if tile_width_spacing > 0 {
        let alignment_log2 = GOB_SIZE_SHIFT + tile_width_spacing + block.height + block.depth;
        return align_up_log2(size_bytes, alignment_log2 as usize);
    }
    let aligned_height = align_up(size.height, tile_size_y as usize);
    while block.height != 0 && aligned_height <= (1u32 << (block.height - 1)) * GOB_SIZE_Y {
        block.height -= 1;
    }
    while block.depth != 0 && size.depth <= (1u32 << (block.depth - 1)) {
        block.depth -= 1;
    }
    let block_shift = GOB_SIZE_SHIFT + block.height + block.depth;
    let num_blocks = size_bytes >> block_shift;
    if size_bytes != num_blocks << block_shift {
        return (num_blocks + 1) << block_shift;
    }
    size_bytes
}

fn resolve_overlap_equal_address(
    new_info: &ImageInfo,
    overlap: &ImageBase,
    strict_size: bool,
) -> Option<SubresourceExtent> {
    let info = &overlap.info;
    if !is_block_linear_size_compatible(new_info, info, 0, 0, strict_size) {
        return None;
    }
    if new_info.block != info.block {
        return None;
    }
    let resources = new_info.resources;
    Some(SubresourceExtent {
        levels: resources.levels.max(info.resources.levels),
        layers: resources.layers.max(info.resources.layers),
    })
}

fn resolve_overlap_right_address_3d(
    new_info: &ImageInfo,
    gpu_addr: GPUVAddr,
    overlap: &ImageBase,
    strict_size: bool,
) -> Option<SubresourceExtent> {
    let slice_offsets = calculate_slice_offsets(new_info);
    let diff = (overlap.gpu_addr - gpu_addr) as u32;
    let index = slice_offsets.iter().position(|&offset| offset == diff)?;
    let subresources = calculate_slice_subresources(new_info);
    let base = subresources[index];
    let info = &overlap.info;
    if !is_block_linear_size_compatible(new_info, info, base.level as u32, 0, strict_size) {
        return None;
    }
    let mip_depth = adjust_mip_dimension(new_info.size.depth, base.level as u32);
    if mip_depth < info.size.depth + base.layer as u32 {
        return None;
    }
    if mip_block_size(new_info, base.level as u32) != info.block {
        return None;
    }
    Some(SubresourceExtent {
        levels: new_info.resources.levels.max(info.resources.levels + base.level),
        layers: 1,
    })
}

fn resolve_overlap_right_address_2d(
    new_info: &ImageInfo,
    gpu_addr: GPUVAddr,
    overlap: &ImageBase,
    strict_size: bool,
) -> Option<SubresourceExtent> {
    let layer_stride = u64::from(new_info.layer_stride);
    let new_size = layer_stride * new_info.resources.layers as u64;
    let diff = overlap.gpu_addr - gpu_addr;
    if diff > new_size {
        return None;
    }
    // A stride of zero, which C++ divides by, has no layer.
    let base_layer = diff.checked_div(layer_stride)? as i32;
    let mip_offset = (diff % layer_stride) as u32;
    let offsets = calculate_mip_level_offsets(new_info);
    let levels = (new_info.resources.levels as usize).min(MAX_MIP_LEVELS);
    // Without one, the mipmap is not aligned to any valid size
    let level = offsets[..levels].iter().position(|&offset| offset == mip_offset)?;
    let base = SubresourceBase { level: level as i32, layer: base_layer };
    let info = &overlap.info;
    if !is_block_linear_size_compatible(new_info, info, base.level as u32, 0, strict_size) {
        return None;
    }
    if mip_block_size(new_info, base.level as u32) != info.block {
        return None;
    }
    Some(SubresourceExtent {
        levels: new_info.resources.levels.max(info.resources.levels + base.level),
        layers: new_info.resources.layers.max(info.resources.layers + base.layer),
    })
}

fn resolve_overlap_right_address(
    new_info: &ImageInfo,
    gpu_addr: GPUVAddr,
    cpu_addr: VAddr,
    overlap: &ImageBase,
    strict_size: bool,
) -> Option<OverlapResult> {
    let resources = if new_info.r#type != ImageType::E3D {
        resolve_overlap_right_address_2d(new_info, gpu_addr, overlap, strict_size)
    } else {
        resolve_overlap_right_address_3d(new_info, gpu_addr, overlap, strict_size)
    }?;
    Some(OverlapResult { gpu_addr, cpu_addr, resources })
}

fn resolve_overlap_left_address(
    new_info: &ImageInfo,
    gpu_addr: GPUVAddr,
    _cpu_addr: VAddr,
    overlap: &ImageBase,
    strict_size: bool,
) -> Option<OverlapResult> {
    let base = overlap.try_find_base(gpu_addr)?;
    let info = &overlap.info;
    if !is_block_linear_size_compatible(new_info, info, base.level as u32, 0, strict_size) {
        return None;
    }
    if new_info.block != mip_block_size(info, base.level as u32) {
        return None;
    }
    let resources = new_info.resources;
    let layers = if info.r#type == ImageType::E3D {
        let mip_depth = adjust_mip_dimension(info.size.depth, base.level as u32);
        if mip_depth < new_info.size.depth + base.layer as u32 {
            return None;
        }
        1
    } else {
        info.resources.layers.max(resources.layers + base.layer)
    };
    Some(OverlapResult {
        gpu_addr: overlap.gpu_addr,
        cpu_addr: overlap.cpu_addr,
        resources: SubresourceExtent {
            levels: (resources.levels + base.level).max(info.resources.levels),
            layers,
        },
    })
}

fn pitch_linear_aligned_size(info: &ImageInfo) -> Extent2D {
    // https://github.com/Ryujinx/Ryujinx/blob/1c9aba6de1520aea5480c032e0ff5664ac1bb36f/Ryujinx.Graphics.Texture/SizeCalculator.cs#L212
    const STRIDE_ALIGNMENT: u32 = 32;
    debug_assert!(info.r#type == ImageType::Linear);
    let num_tiles = Extent2D {
        width: div_ceil(info.size.width, default_block_width(info.format)),
        height: div_ceil(info.size.height, default_block_height(info.format)),
    };
    let width_alignment = STRIDE_ALIGNMENT / bytes_per_block(info.format);
    Extent2D {
        width: align_up(num_tiles.width, width_alignment as usize),
        height: num_tiles.height,
    }
}

fn block_linear_aligned_size(info: &ImageInfo, level: u32) -> Extent3D {
    // https://github.com/Ryujinx/Ryujinx/blob/1c9aba6de1520aea5480c032e0ff5664ac1bb36f/Ryujinx.Graphics.Texture/SizeCalculator.cs#L176
    debug_assert!(info.r#type != ImageType::Linear);
    let size = adjust_mip_size(info.size, level);
    let num_tiles = adjust_tile_size(size, default_block_size(info.format));
    let bpp_log2 = format_bytes_per_block_log2(info.format);
    let alignment = stride_alignment(num_tiles, info.block, bpp_log2, info.tile_width_spacing);
    let mip_block =
        adjust_mip_block_size(num_tiles, info.block, 0, info.resources.levels as u32);
    extent_3d(
        align_up_log2(num_tiles.width, alignment as usize),
        align_up_log2(num_tiles.height, (GOB_SIZE_Y_SHIFT + mip_block.height) as usize),
        align_up_log2(num_tiles.depth, (GOB_SIZE_Z_SHIFT + mip_block.depth) as usize),
    )
}

fn num_blocks_per_layer(info: &ImageInfo, tile_size: Extent2D) -> u32 {
    let mut blocks = 0u32;
    for level in 0..info.resources.levels as u32 {
        blocks = blocks.wrapping_add(num_blocks(adjust_mip_size(info.size, level), tile_size));
    }
    blocks
}

fn num_slices(info: &ImageInfo) -> u32 {
    debug_assert!(info.r#type == ImageType::E3D);
    (0..info.resources.levels as u32)
        .map(|level| adjust_mip_dimension(info.size.depth, level))
        .sum()
}

fn swizzle_pitch_linear_image(
    gpu_memory: &MemoryManager,
    gpu_addr: GPUVAddr,
    info: &ImageInfo,
    copy: &BufferImageCopy,
    memory: &[u8],
) {
    debug_assert!(copy.image_offset.z == 0);
    debug_assert!(copy.image_extent.depth == 1);
    debug_assert!(copy.image_subresource.base_level == 0);
    debug_assert!(copy.image_subresource.base_layer == 0);
    debug_assert!(copy.image_subresource.num_layers == 1);

    let bytes_per_block = bytes_per_block(info.format);
    let row_length = copy.image_extent.width * bytes_per_block;
    let guest_offset_x = copy.image_offset.x as u32 * bytes_per_block;

    for line in 0..copy.image_extent.height {
        let host_offset_y = (line * info.pitch()) as usize;
        let guest_offset_y = (copy.image_offset.y as u32 + line) * info.pitch();
        let guest_offset = guest_offset_x + guest_offset_y;
        gpu_memory.write_block_unsafe(
            gpu_addr + u64::from(guest_offset),
            &memory[host_offset_y..host_offset_y + row_length as usize],
        );
    }
}

fn swizzle_block_linear_image(
    gpu_memory: &MemoryManager,
    gpu_addr: GPUVAddr,
    info: &ImageInfo,
    copy: &BufferImageCopy,
    input: &[u8],
    level_info: &LevelInfo,
    sizes: &LevelArray,
    layer_stride: usize,
    tmp_buffer: &mut ScratchBuffer<u8>,
) {
    let size = info.size;
    let tile_size = level_info.tile_size;
    let bytes_per_block = bytes_per_block(info.format);

    let level = copy.image_subresource.base_level as u32;
    let level_size = adjust_mip_size(size, level);
    let num_blocks_per_layer = num_blocks(level_size, tile_size);
    let host_bytes_per_layer = (num_blocks_per_layer * bytes_per_block) as usize;

    if copy.image_offset != Offset3D::default() {
        eprintln!("Unimplemented image offset {:?}", copy.image_offset);
    }
    if copy.image_extent != level_size {
        eprintln!("Unimplemented image extent {:?}", copy.image_extent);
    }

    let num_tiles = adjust_tile_size(level_size, tile_size);
    let block = adjust_mip_block_size(num_tiles, level_info.block, level, level_info.num_levels);

    let mut host_offset = copy.buffer_offset;

    let mut guest_offset = calculate_level_bytes(sizes, level) as usize;
    let subresource_size = sizes[level as usize] as usize;

    for _layer in 0..info.resources.layers {
        let src = &input[host_offset..];
        tmp_buffer.resize_destructive(subresource_size);
        gpu_memory.read_block_unsafe(gpu_addr + guest_offset as u64, tmp_buffer);
        swizzle_texture(
            tmp_buffer,
            src,
            bytes_per_block,
            num_tiles.width,
            num_tiles.height,
            num_tiles.depth,
            block.height,
            block.depth,
            1,
            info.native_tiling,
        );
        gpu_memory.write_block_unsafe(gpu_addr + guest_offset as u64, tmp_buffer);

        host_offset += host_bytes_per_layer;
        guest_offset += layer_stride;
    }
    debug_assert!(host_offset - copy.buffer_offset == copy.buffer_size);
}

/// Whether every guest byte of a single-level, single-layer 2D image is one of its pixels (no
/// tiling padding past its width or height): a whole-surface zero clear zeroes its whole range.
pub fn guest_bytes_are_pixels(info: &ImageInfo) -> bool {
    if info.r#type != ImageType::E2D
        || info.resources.levels != 1
        || info.resources.layers != 1
        || info.num_samples != 1
        || default_block_width(info.format) != 1
        || default_block_height(info.format) != 1
    {
        return false;
    }
    let pixels = u64::from(info.size.width)
        * u64::from(info.size.height)
        * u64::from(bytes_per_block(info.format));
    calculate_guest_size_in_bytes(info) == pixels
}

pub fn calculate_guest_size_in_bytes(info: &ImageInfo) -> u64 {
    if info.r#type == ImageType::Buffer {
        return u64::from(info.size.width.wrapping_mul(bytes_per_block(info.format)));
    }
    if info.r#type == ImageType::Linear {
        return u64::from(
            info.pitch()
                .wrapping_mul(div_ceil(info.size.height, default_block_height(info.format))),
        );
    }
    if info.resources.layers > 1 {
        debug_assert!(info.layer_stride != 0);
        u64::from(info.layer_stride) * info.resources.layers as u64
    } else {
        u64::from(calculate_layer_size(info))
    }
}

pub fn calculate_unswizzled_size_bytes(info: &ImageInfo) -> u32 {
    if info.r#type == ImageType::Buffer {
        return info.size.width.wrapping_mul(bytes_per_block(info.format));
    }
    if info.r#type == ImageType::Linear {
        return info
            .pitch()
            .wrapping_mul(div_ceil(info.size.height, default_block_height(info.format)));
    }
    let tile_size = default_block_size(info.format);
    num_blocks_per_layer(info, tile_size)
        .wrapping_mul(info.resources.layers as u32)
        .wrapping_mul(bytes_per_block(info.format))
}

/// True if no 16-byte ASTC block in `data` decodes to alpha below 1.
pub fn astc_data_looks_opaque(data: &[u8]) -> bool {
    astc::is_opaque(data)
}

/// Scans ASTC guest memory for alpha. C++ scans mapped memory in place where it can, which gives the same.
pub fn astc_gpu_data_looks_opaque(
    gpu_memory: &MemoryManager,
    gpu_addr: GPUVAddr,
    scan_bytes: usize,
    fallback_buffer: &mut ScratchBuffer<u8>,
) -> bool {
    if scan_bytes < 16 {
        return true;
    }
    fallback_buffer.resize_destructive(scan_bytes);
    read_block_parallel(gpu_memory, gpu_addr, fallback_buffer);
    astc::is_opaque(fallback_buffer)
}

pub fn calculate_converted_size_bytes(info: &ImageInfo) -> u32 {
    if info.r#type == ImageType::Buffer {
        return info.size.width.wrapping_mul(bytes_per_block(info.format));
    }
    const TILE_SIZE: Extent2D = Extent2D { width: 1, height: 1 };
    let recompression = get_astc_recompression();
    if is_pixel_format_astc(info.format) && recompression != AstcRecompression::Uncompressed {
        let bpp_div =
            if recompression == AstcRecompression::Bc1 || info.astc_opaque { 2 } else { 1 };
        // NumBlocksPerLayer doesn't account for this correctly, so we have to do it manually.
        let mut output_size = 0u32;
        for level in 0..info.resources.levels as u32 {
            let mip_size = adjust_mip_size(info.size, level);
            let plane_dim = align_up(mip_size.width, 4).wrapping_mul(align_up(mip_size.height, 4));
            output_size = output_size.wrapping_add(
                plane_dim
                    .wrapping_mul(info.size.depth)
                    .wrapping_mul(info.resources.layers as u32)
                    / bpp_div,
            );
        }
        return output_size;
    }
    num_blocks_per_layer(info, TILE_SIZE)
        .wrapping_mul(info.resources.layers as u32)
        .wrapping_mul(converted_bytes_per_block(info.format))
}

pub fn calculate_layer_stride(info: &ImageInfo) -> u32 {
    debug_assert!(info.r#type != ImageType::Linear);
    let layer_size = calculate_layer_size(info);
    let tile_size_y = default_block_height(info.format);
    align_layer_size(layer_size, info.size, info.block, tile_size_y, info.tile_width_spacing)
}

pub fn calculate_layer_size(info: &ImageInfo) -> u32 {
    debug_assert!(info.r#type != ImageType::Linear);
    calculate_level_offset(
        info.format,
        info.size,
        info.block,
        info.tile_width_spacing,
        info.resources.levels as u32,
    )
}

pub fn calculate_mip_level_offsets(info: &ImageInfo) -> LevelArray {
    let mut offsets = [0; MAX_MIP_LEVELS];
    if info.r#type == ImageType::Linear {
        return offsets;
    }
    if info.resources.levels > MAX_MIP_LEVELS as i32 {
        eprintln!(
            "Image has too many mip levels={}, maximum supported is={MAX_MIP_LEVELS}",
            info.resources.levels
        );
        return offsets;
    }
    let level_info = make_level_info(info);
    let mut offset = 0u32;
    for level in 0..info.resources.levels {
        offsets[level as usize] = offset;
        offset = offset.wrapping_add(calculate_level_size(&level_info, level as u32));
    }
    offsets
}

pub fn calculate_mip_level_sizes(info: &ImageInfo) -> LevelArray {
    calculate_level_sizes(&make_level_info(info), info.resources.levels as u32)
}

pub fn calculate_slice_offsets(info: &ImageInfo) -> Vec<u32> {
    debug_assert!(info.r#type == ImageType::E3D);
    let mut offsets = Vec::with_capacity(num_slices(info) as usize);

    let level_info = make_level_info(info);
    let mut mip_offset = 0u32;
    for level in 0..info.resources.levels as u32 {
        let tile_shift = tile_shift(&level_info, level);
        let tiles = level_tiles(&level_info, level);
        let gob_size_shift = tile_shift.height + GOB_SIZE_SHIFT;
        let slice_size = tiles.width.wrapping_mul(tiles.height).wrapping_shl(gob_size_shift);
        let z_mask = (1u32 << tile_shift.depth) - 1;
        let depth = adjust_mip_dimension(info.size.depth, level);
        for slice in 0..depth {
            let z_low = slice & z_mask;
            let z_high = slice & !z_mask;
            offsets.push(
                mip_offset
                    .wrapping_add(z_low << gob_size_shift)
                    .wrapping_add(z_high.wrapping_mul(slice_size)),
            );
        }
        mip_offset = mip_offset.wrapping_add(calculate_level_size(&level_info, level));
    }
    offsets
}

pub fn calculate_slice_subresources(info: &ImageInfo) -> Vec<SubresourceBase> {
    debug_assert!(info.r#type == ImageType::E3D);
    let mut subresources = Vec::with_capacity(num_slices(info) as usize);
    for level in 0..info.resources.levels {
        let depth = adjust_mip_dimension(info.size.depth, level as u32) as i32;
        for slice in 0..depth {
            subresources.push(SubresourceBase { level, layer: slice });
        }
    }
    subresources
}

pub fn calculate_level_stride_alignment(info: &ImageInfo, level: u32) -> u32 {
    let tile_size = default_block_size(info.format);
    let level_size = adjust_mip_size(info.size, level);
    let num_tiles = adjust_tile_size(level_size, tile_size);
    let block =
        adjust_mip_block_size(num_tiles, info.block, level, info.resources.levels as u32);
    let bpp_log2 = format_bytes_per_block_log2(info.format);
    stride_alignment(num_tiles, block, bpp_log2, info.tile_width_spacing)
}

pub fn pixel_format_from_tic(config: &TICEntry) -> PixelFormat {
    pixel_format_from_texture_info(
        config.format(),
        config.r_type(),
        config.g_type(),
        config.b_type(),
        config.a_type(),
        config.srgb_conversion() != 0,
    )
}

pub fn render_target_image_view_type(info: &ImageInfo) -> ImageViewType {
    match info.r#type {
        ImageType::E2D => {
            if info.resources.layers > 1 {
                ImageViewType::E2DArray
            } else {
                ImageViewType::E2D
            }
        }
        ImageType::E3D => ImageViewType::E2DArray,
        ImageType::Linear => ImageViewType::E2D,
        _ => {
            eprintln!("Unimplemented image type={}", info.r#type as u32);
            ImageViewType::default()
        }
    }
}

pub fn make_shrink_image_copies(
    dst: &ImageInfo,
    src: &ImageInfo,
    base: SubresourceBase,
    up_scale: u32,
    down_shift: u32,
) -> Vec<ImageCopy> {
    debug_assert!(dst.resources.levels >= src.resources.levels);

    let is_dst_3d = dst.r#type == ImageType::E3D;
    if is_dst_3d {
        debug_assert!(src.r#type == ImageType::E3D);
        debug_assert!(src.resources.levels == 1);
    }
    let both_2d = src.r#type == ImageType::E2D && dst.r#type == ImageType::E2D;
    let mut copies = Vec::with_capacity(src.resources.levels.max(0) as usize);
    for level in 0..src.resources.levels {
        let mip_size = adjust_mip_size(dst.size, (base.level + level) as u32);
        let mut extent = adjust_samples_size(mip_size, dst.num_samples);
        if is_dst_3d {
            extent.depth = src.size.depth;
        }
        extent.width = ((extent.width * up_scale) >> down_shift).max(1);
        if both_2d {
            extent.height = ((extent.height * up_scale) >> down_shift).max(1);
        }
        copies.push(ImageCopy {
            src_subresource: SubresourceLayers {
                base_level: level,
                base_layer: 0,
                num_layers: src.resources.layers,
            },
            dst_subresource: SubresourceLayers {
                base_level: base.level + level,
                base_layer: if is_dst_3d { 0 } else { base.layer },
                num_layers: if is_dst_3d { 1 } else { src.resources.layers },
            },
            src_offset: Offset3D::default(),
            dst_offset: Offset3D { x: 0, y: 0, z: if is_dst_3d { base.layer } else { 0 } },
            extent,
        });
    }
    copies
}

pub fn make_reinterpret_image_copies(
    src: &ImageInfo,
    up_scale: u32,
    down_shift: u32,
) -> Vec<ImageCopy> {
    let mut copies = Vec::with_capacity(src.resources.levels.max(0) as usize);
    let is_3d = src.r#type == ImageType::E3D;
    for level in 0..src.resources.levels {
        let subresource = SubresourceLayers {
            base_level: level,
            base_layer: 0,
            num_layers: src.resources.layers,
        };
        let mip_size = adjust_mip_size(src.size, level as u32);
        let mut extent = adjust_samples_size(mip_size, src.num_samples);
        if is_3d {
            extent.depth = src.size.depth;
        }
        extent.width = ((extent.width * up_scale) >> down_shift).max(1);
        extent.height = ((extent.height * up_scale) >> down_shift).max(1);
        copies.push(ImageCopy {
            src_subresource: subresource,
            dst_subresource: subresource,
            src_offset: Offset3D::default(),
            dst_offset: Offset3D::default(),
            extent,
        });
    }
    copies
}

pub fn is_valid_entry(gpu_memory: &MemoryManager, config: &TICEntry) -> bool {
    let address = config.address();
    if address == 0 {
        return false;
    }
    if address >= (1 << 40) {
        return false;
    }
    if gpu_memory.gpu_to_cpu_address(address).is_some() {
        return true;
    }
    let info = ImageInfo::from_tic(config);
    let guest_size_bytes = calculate_guest_size_in_bytes(&info) as usize;
    gpu_memory.gpu_to_cpu_address_size(address, guest_size_bytes).is_some()
}

const CHECK_STRIDE: usize = 4096;

fn is_span_all_zero(
    gpu_memory: &MemoryManager,
    addr: DAddr,
    length: usize,
    abort_flag: &AtomicBool,
) -> bool {
    let mut buffer = [0u8; CHECK_STRIDE];
    let mut offset = 0;
    while offset < length {
        if abort_flag.load(Ordering::Relaxed) {
            return false;
        }
        let chunk_end = (offset + CHECK_STRIDE).min(length);
        let chunk = &mut buffer[..chunk_end - offset];
        gpu_memory.memory().read_block_unsafe(addr + offset as u64, chunk);
        let (words, rest) = chunk.as_chunks::<8>();
        if words.iter().fold(0, |acc, word| acc | u64::from_ne_bytes(*word)) != 0
            || rest.iter().any(|&byte| byte != 0)
        {
            return false;
        }
        offset = chunk_end;
    }
    true
}

/// Checks in parallel whether every byte in [gpu_addr, gpu_addr + size) is zero. Samples a few
/// offsets first so non-zero images return false in microseconds; returns true only when every
/// byte of every mapped span is verified zero (and any unmapped gap is unbacked zero).
pub fn is_guest_image_all_zero(gpu_memory: &MemoryManager, gpu_addr: GPUVAddr, size: usize) -> bool {
    if size == 0 {
        return true;
    }
    if gpu_memory.is_range_unbacked_zero(gpu_addr, size) {
        return true;
    }
    let mut spans = Vec::new();
    if !gpu_memory.collect_readable_host_spans(gpu_addr, size, &mut spans) {
        return false;
    }
    if spans.is_empty() {
        return true;
    }

    // Fast 8-point probe across the mapped spans so real non-zero textures bail out immediately.
    let total_mapped: usize = spans.iter().map(|span| span.1).sum();
    const NUM_PROBES: usize = 8;
    for probe in 0..NUM_PROBES {
        let target = (probe * total_mapped) / NUM_PROBES;
        let mut acc = 0;
        for &(address, length) in &spans {
            if target < acc + length {
                let off = target - acc;
                let mut word = [0u8; 8];
                let count = if off + 8 <= length { 8 } else { 1 };
                gpu_memory.memory().read_block_unsafe(address + off as u64, &mut word[..count]);
                if word != [0; 8] {
                    return false;
                }
                break;
            }
            acc += length;
        }
    }

    const CHUNK_BYTES: usize = 256 << 10;
    let mut chunks = Vec::with_capacity(total_mapped.div_ceil(CHUNK_BYTES) + spans.len());
    for &(address, length) in &spans {
        for off in (0..length).step_by(CHUNK_BYTES) {
            chunks.push((address + off as u64, CHUNK_BYTES.min(length - off)));
        }
    }
    let next_chunk = AtomicUsize::new(0);
    let found_nonzero = AtomicBool::new(false);
    run_with_helpers(
        |queued| queued + 1 < chunks.len(),
        &|| loop {
            if found_nonzero.load(Ordering::Relaxed) {
                return;
            }
            let Some(&(address, length)) = chunks.get(next_chunk.fetch_add(1, Ordering::Relaxed))
            else {
                return;
            };
            if !is_span_all_zero(gpu_memory, address, length, &found_nonzero) {
                found_nonzero.store(true, Ordering::Relaxed);
                return;
            }
        },
    );
    !found_nonzero.load(Ordering::Relaxed)
}

/// Reads a large guest range in parallel across the texture workers when >= 1 MiB.
pub fn read_block_parallel(gpu_memory: &MemoryManager, gpu_addr: GPUVAddr, dst: &mut [u8]) {
    const MIN_BYTES: usize = 1 << 20;
    const CHUNK_BYTES: usize = 256 << 10;
    let size = dst.len();
    let num_chunks = size.div_ceil(CHUNK_BYTES);
    if size < MIN_BYTES || num_chunks < 2 {
        gpu_memory.read_block_unsafe(gpu_addr, dst);
        return;
    }
    let out = SharedOutput::new(dst);
    let next_chunk = AtomicUsize::new(0);
    run_with_helpers(
        |queued| queued + 1 < num_chunks,
        &|| loop {
            let chunk = next_chunk.fetch_add(1, Ordering::Relaxed);
            if chunk >= num_chunks {
                return;
            }
            let offset = chunk * CHUNK_BYTES;
            let len = CHUNK_BYTES.min(size - offset);
            // SAFETY: each chunk is taken once, and `dst` is borrowed until all are done.
            let part = unsafe { out.slice(offset, len) };
            gpu_memory.read_block_unsafe(gpu_addr + offset as u64, part);
        },
    );
}

/// Compacts and reads only the active z=0 GOB columns of a single-slice 3D image with
/// block.depth > 0, avoiding reading unused interleaved slices from guest memory.
pub fn try_read_single_slice_3d(
    gpu_memory: &MemoryManager,
    gpu_addr: GPUVAddr,
    info: &ImageInfo,
    guest_size_bytes: usize,
    compact_swizzle: &mut ScratchBuffer<u8>,
) -> bool {
    if info.r#type != ImageType::E3D
        || info.size.depth != 1
        || info.resources.levels != 1
        || info.resources.layers != 1
        || info.block.depth == 0
        || info.num_samples != 1
    {
        return false;
    }
    let bpp_log2 = format_bytes_per_block_log2(info.format);
    let tile_size = default_block_size(info.format);
    let level_info = make_level_info(info);
    let num_tiles = adjust_tile_size(info.size, tile_size);
    let block = adjust_mip_block_size(num_tiles, level_info.block, 0, level_info.num_levels);
    if block.depth == 0 {
        return false;
    }
    let gob = gob_size(bpp_log2, info.block.height, info.tile_width_spacing);
    let orig_alignment = stride_alignment_gob(num_tiles, info.block, gob, bpp_log2);
    let mut compact_block = info.block;
    compact_block.depth = 0;
    if stride_alignment_gob(num_tiles, compact_block, gob, bpp_log2) != orig_alignment {
        return false;
    }
    let stride = align_up_log2(num_tiles.width, orig_alignment as usize) << bpp_log2;
    let gobs_in_x = div_ceil_log2(stride, GOB_SIZE_X_SHIFT);
    let num_bands = div_ceil_log2(num_tiles.height, block.height + GOB_SIZE_Y_SHIFT);
    let gob_col_bytes = (GOB_SIZE as usize) << block.height;
    let gob_col_stride = gob_col_bytes << block.depth;
    let num_cols = num_bands as usize * gobs_in_x as usize;
    if num_cols == 0 || num_cols * gob_col_stride > guest_size_bytes {
        return false;
    }
    let compact_bytes = num_cols * gob_col_bytes;
    compact_swizzle.resize_destructive(compact_bytes);
    // Parallelize across GOB columns when reading >= 512 KiB of active slice bytes.
    if compact_bytes >= (512 << 10) && num_cols >= 16 {
        let dst = SharedOutput::new(compact_swizzle);
        let cols_per_task = (num_cols / 16).max(1);
        let num_tasks = num_cols.div_ceil(cols_per_task);
        let next_task = AtomicUsize::new(0);
        run_with_helpers(
            |queued| queued + 1 < num_tasks,
            &|| loop {
                let task = next_task.fetch_add(1, Ordering::Relaxed);
                if task >= num_tasks {
                    return;
                }
                let c0 = task * cols_per_task;
                let c1 = (c0 + cols_per_task).min(num_cols);
                for c in c0..c1 {
                    // SAFETY: each column is taken once, and the buffer is borrowed until all are done.
                    let part = unsafe { dst.slice(c * gob_col_bytes, gob_col_bytes) };
                    gpu_memory.read_block_unsafe(gpu_addr + (c * gob_col_stride) as u64, part);
                }
            },
        );
    } else {
        for (c, part) in compact_swizzle.chunks_exact_mut(gob_col_bytes).enumerate() {
            gpu_memory.read_block_unsafe(gpu_addr + (c * gob_col_stride) as u64, part);
        }
    }
    true
}

fn parallel_unswizzle_texture(
    output: &mut [u8],
    input: &[u8],
    bytes_per_pixel: u32,
    width: u32,
    height: u32,
    depth: u32,
    block_height: u32,
    block_depth: u32,
    stride_alignment: u32,
    native_tiling: bool,
) {
    let pitch = width as usize * bytes_per_pixel as usize;
    let slice_host_bytes = pitch * height as usize;
    let total_host_bytes = slice_host_bytes * depth as usize;
    let stride = align_up_log2(width, stride_alignment as usize) * bytes_per_pixel;
    let gobs_in_x = div_ceil_log2(stride, GOB_SIZE_X_SHIFT);
    let block_size = (gobs_in_x as usize) << (GOB_SIZE_SHIFT + block_height + block_depth);

    if depth == 1 && block_depth == 0 && total_host_bytes >= (2 << 20) {
        let band_rows = GOB_SIZE_Y << block_height;
        let num_bands = div_ceil(height, band_rows);
        let total_guest_bytes = num_bands as usize * block_size;
        if num_bands >= 2 && input.len() >= total_guest_bytes && output.len() >= total_host_bytes {
            let bands_per_task = (num_bands / 16).max(1);
            let num_tasks = div_ceil(num_bands, bands_per_task);
            let next_task = AtomicU32::new(0);
            let output = SharedOutput::new(output);
            run_with_helpers(
                |queued| queued + 1 < num_tasks as usize,
                &|| loop {
                    let task = next_task.fetch_add(1, Ordering::Relaxed);
                    if task >= num_tasks {
                        return;
                    }
                    let b0 = task * bands_per_task;
                    let b1 = (b0 + bands_per_task).min(num_bands);
                    let first_row = b0 * band_rows;
                    let rows = (height - first_row).min((b1 - b0) * band_rows);
                    // SAFETY: each task has rows of its own, and the output is borrowed until all are done.
                    let dst =
                        unsafe { output.slice(first_row as usize * pitch, rows as usize * pitch) };
                    let src =
                        &input[b0 as usize * block_size..][..(b1 - b0) as usize * block_size];
                    unswizzle_texture(
                        dst,
                        src,
                        bytes_per_pixel,
                        width,
                        rows,
                        1,
                        block_height,
                        0,
                        stride_alignment,
                        native_tiling,
                    );
                },
            );
            return;
        }
    } else if depth > 1 && total_host_bytes >= (4 << 20) {
        let group_slices = 1u32 << block_depth;
        let num_groups = div_ceil(depth, group_slices);
        let slice_guest_bytes =
            div_ceil_log2(height, block_height + GOB_SIZE_Y_SHIFT) as usize * block_size;
        let total_guest_bytes = num_groups as usize * slice_guest_bytes;
        if num_groups >= 2 && input.len() >= total_guest_bytes && output.len() >= total_host_bytes {
            let next_group = AtomicU32::new(0);
            let output = SharedOutput::new(output);
            run_with_helpers(
                |queued| queued + 1 < num_groups as usize,
                &|| loop {
                    let group = next_group.fetch_add(1, Ordering::Relaxed);
                    if group >= num_groups {
                        return;
                    }
                    let first_slice = group * group_slices;
                    let slices = (depth - first_slice).min(group_slices);
                    // SAFETY: each group has slices of its own, and the output is borrowed until all are done.
                    let dst = unsafe {
                        output.slice(
                            first_slice as usize * slice_host_bytes,
                            slices as usize * slice_host_bytes,
                        )
                    };
                    let src = &input[group as usize * slice_guest_bytes..][..slice_guest_bytes];
                    unswizzle_texture(
                        dst,
                        src,
                        bytes_per_pixel,
                        width,
                        height,
                        slices,
                        block_height,
                        block_depth,
                        stride_alignment,
                        native_tiling,
                    );
                },
            );
            return;
        }
    }

    unswizzle_texture(
        output,
        input,
        bytes_per_pixel,
        width,
        height,
        depth,
        block_height,
        block_depth,
        stride_alignment,
        native_tiling,
    );
}

/// `first_level` is 0 where C++ leaves it out.
pub fn unswizzle_image(
    gpu_memory: &MemoryManager,
    gpu_addr: GPUVAddr,
    info: &ImageInfo,
    input: &[u8],
    output: &mut [u8],
    mut worker: Option<&mut UnswizzleWorker>,
    first_level: u32,
) -> Vec<BufferImageCopy> {
    let guest_size_bytes = input.len();
    let bpp_log2 = format_bytes_per_block_log2(info.format);
    let tile_size = default_block_size(info.format);
    let size = info.size;

    if info.r#type == ImageType::Linear {
        let copy_size = output.len().min(guest_size_bytes);
        gpu_memory.read_block_unsafe(gpu_addr, &mut output[..copy_size]);

        debug_assert!((info.pitch() >> bpp_log2) << bpp_log2 == info.pitch());
        return vec![BufferImageCopy {
            buffer_offset: 0,
            buffer_size: copy_size,
            buffer_row_length: info.pitch() * tile_size.width >> bpp_log2,
            buffer_image_height: size.height,
            image_subresource: SubresourceLayers { base_level: 0, base_layer: 0, num_layers: 1 },
            image_offset: Offset3D::default(),
            image_extent: size,
        }];
    }
    let level_info = make_level_info(info);
    let num_layers = info.resources.layers as u32;
    let num_levels = info.resources.levels as u32;
    let level_sizes = calculate_level_sizes(&level_info, num_levels);
    let gob = gob_size(bpp_log2, info.block.height, info.tile_width_spacing);
    let layer_size = calculate_level_bytes(&level_sizes, num_levels);
    let layer_stride = align_layer_size(
        layer_size,
        size,
        level_info.block,
        tile_size.height,
        info.tile_width_spacing,
    ) as usize;
    let mut guest_offset = 0;
    let mut host_offset = 0u32;
    let mut copies = Vec::with_capacity(num_levels.saturating_sub(first_level) as usize);

    for level in first_level..num_levels {
        let level_bytes = level_sizes[level as usize] as usize;
        let level_size = adjust_mip_size(size, level);
        let num_blocks_per_layer = num_blocks(level_size, tile_size);
        let host_bytes_per_layer = num_blocks_per_layer << bpp_log2;
        copies.push(BufferImageCopy {
            buffer_offset: host_offset as usize,
            buffer_size: host_bytes_per_layer as usize * num_layers as usize,
            buffer_row_length: align_up(level_size.width, tile_size.width as usize),
            buffer_image_height: align_up(level_size.height, tile_size.height as usize),
            image_subresource: SubresourceLayers {
                base_level: level as i32 - first_level as i32,
                base_layer: 0,
                num_layers: info.resources.layers,
            },
            image_offset: Offset3D::default(),
            image_extent: level_size,
        });
        let num_tiles = adjust_tile_size(level_size, tile_size);
        let block =
            adjust_mip_block_size(num_tiles, level_info.block, level, level_info.num_levels);
        let stride_alignment = stride_alignment_gob(num_tiles, info.block, gob, bpp_log2);
        let mut guest_layer_offset = 0;
        let total_level_host_bytes = host_bytes_per_layer as usize * num_layers as usize;
        let can_parallel_layers = num_layers >= 4
            && total_level_host_bytes >= (2 << 20)
            && guest_offset + (num_layers as usize - 1) * layer_stride + level_bytes
                <= input.len()
            && host_offset as usize + total_level_host_bytes <= output.len();
        if can_parallel_layers {
            let layers_per_task = (num_layers / 16).max(1);
            let num_tasks = div_ceil(num_layers, layers_per_task);
            let next_task = AtomicU32::new(0);
            let shared = SharedOutput::new(output);
            run_with_helpers(
                |queued| queued + 1 < num_tasks as usize,
                &|| loop {
                    let task = next_task.fetch_add(1, Ordering::Relaxed);
                    if task >= num_tasks {
                        return;
                    }
                    let l0 = task * layers_per_task;
                    let l1 = (l0 + layers_per_task).min(num_layers);
                    for layer in l0..l1 {
                        // SAFETY: each layer is taken once, and the output is borrowed until all are done.
                        let dst = unsafe {
                            shared.slice(
                                host_offset as usize
                                    + layer as usize * host_bytes_per_layer as usize,
                                host_bytes_per_layer as usize,
                            )
                        };
                        let src =
                            &input[guest_offset + layer as usize * layer_stride..][..level_bytes];
                        unswizzle_texture(
                            dst,
                            src,
                            1 << bpp_log2,
                            num_tiles.width,
                            num_tiles.height,
                            num_tiles.depth,
                            block.height,
                            block.depth,
                            stride_alignment,
                            info.native_tiling,
                        );
                    }
                },
            );
            host_offset += total_level_host_bytes as u32;
            guest_offset += level_bytes;
            continue;
        }

        for _layer in 0..num_layers {
            let dst = &mut output[host_offset as usize..];
            let src = &input[guest_offset + guest_layer_offset..];
            let done = info.r#type == ImageType::E2D
                && info.num_samples == 1
                && worker.as_deref_mut().is_some_and(|worker| {
                    worker.try_unswizzle(
                        &mut dst[..host_bytes_per_layer as usize],
                        &src[..level_bytes],
                        1 << bpp_log2,
                        num_tiles.width,
                        num_tiles.height,
                        num_tiles.depth,
                        block.height,
                        block.depth,
                        stride_alignment,
                        info.native_tiling,
                        // Nx2Perf::Verify()
                        false,
                        None,
                    )
                });
            if !done {
                parallel_unswizzle_texture(
                    dst,
                    src,
                    1 << bpp_log2,
                    num_tiles.width,
                    num_tiles.height,
                    num_tiles.depth,
                    block.height,
                    block.depth,
                    stride_alignment,
                    info.native_tiling,
                );
            }
            guest_layer_offset += layer_stride;
            host_offset += host_bytes_per_layer;
        }
        guest_offset += level_bytes;
    }
    copies
}

// One level of a single-layer 2D block-linear image of 1x1-texel blocks, laid out as
// UnswizzleImage reads it: rows of blocks, each block one GOB wide and 2^block_height GOBs tall.
#[derive(Clone, Copy)]
struct BlockLinearLevel {
    /// Into the image
    offset: u32,
    /// Texels
    width: u32,
    height: u32,
    /// Log2 of the GOBs a block is tall
    block_height: u32,
    /// Texels across a block
    block_texels: u32,
    /// Texel rows in a block
    block_rows: u32,
    block_bytes: u32,
    blocks_per_row: u32,
}

fn block_linear_levels(info: &ImageInfo) -> Vec<BlockLinearLevel> {
    let level_info = make_level_info(info);
    let bpp_log2 = format_bytes_per_block_log2(info.format);
    let gob = gob_size(bpp_log2, info.block.height, info.tile_width_spacing);
    let mut levels = Vec::new();
    let mut offset = 0;
    for level in 0..info.resources.levels as u32 {
        let level_size = adjust_mip_size(info.size, level);
        let num_tiles = adjust_tile_size(level_size, level_info.tile_size);
        let block =
            adjust_mip_block_size(num_tiles, level_info.block, level, level_info.num_levels);
        let stride_alignment = stride_alignment_gob(num_tiles, info.block, gob, bpp_log2);
        let stride = align_up_log2(num_tiles.width, stride_alignment as usize) << bpp_log2;
        levels.push(BlockLinearLevel {
            offset,
            width: level_size.width,
            height: level_size.height,
            block_height: block.height,
            block_texels: GOB_SIZE_X >> bpp_log2,
            block_rows: GOB_SIZE_Y << block.height,
            block_bytes: GOB_SIZE << block.height,
            blocks_per_row: div_ceil_log2(stride, GOB_SIZE_X_SHIFT),
        });
        offset += calculate_level_size(&level_info, level);
    }
    levels
}

// Rows of blocks a rectangle covers, and its blocks across.
struct RectBlocks {
    first_row: u32,
    last_row: u32,
    first_block: u32,
    num_blocks: u32,
}

fn blocks_of(level: &BlockLinearLevel, rect: &LevelRect) -> RectBlocks {
    let first_block = rect.x / level.block_texels;
    RectBlocks {
        first_row: rect.y / level.block_rows,
        last_row: (rect.y + rect.height - 1) / level.block_rows,
        first_block,
        num_blocks: div_ceil(rect.width, level.block_texels)
            .min(level.blocks_per_row - first_block),
    }
}

fn block_row_texel_rows(level: &BlockLinearLevel, row: u32) -> u32 {
    level.block_rows.min(level.height - row * level.block_rows)
}

/// For a single-layer 2D block-linear image of 1x1-texel blocks: the host sparse blocks
/// (tile_width x tile_height texels) that the guest byte ranges (offset, size) touch, merged into
/// runs along x. Levels from tail_level on (the host's mip tail) come whole.
pub fn sparse_tile_rects(
    info: &ImageInfo,
    ranges: &[(u64, u64)],
    tile_width: u32,
    tile_height: u32,
    tail_level: i32,
) -> Vec<LevelRect> {
    let mut rects = Vec::new();
    let levels = block_linear_levels(info);
    let num_levels = info.resources.levels as u32;
    let image_end = u64::from(calculate_level_bytes(
        &calculate_level_sizes(&make_level_info(info), num_levels),
        num_levels,
    ));
    for (index, level) in levels.iter().enumerate() {
        let level_end = levels.get(index + 1).map_or(image_end, |next| u64::from(next.offset));
        let level_offset = u64::from(level.offset);
        let overlaps =
            |range: &(u64, u64)| range.0 < level_end && range.0 + range.1 > level_offset;
        if index as i32 >= tail_level {
            if ranges.iter().any(overlaps) {
                rects.push(LevelRect {
                    level: index as i32,
                    x: 0,
                    y: 0,
                    width: level.width,
                    height: level.height,
                });
            }
            continue;
        }
        let tiles_x = div_ceil(level.width, tile_width);
        let tiles_y = div_ceil(level.height, tile_height);
        let mut touched = vec![false; tiles_x as usize * tiles_y as usize];
        let block_bytes = u64::from(level.block_bytes);
        let blocks_per_row = u64::from(level.blocks_per_row);
        for range in ranges {
            if !overlaps(range) {
                continue;
            }
            let begin = range.0.max(level_offset) - level_offset;
            let end = (range.0 + range.1).min(level_end) - level_offset;
            let first = begin / block_bytes;
            let last = (end - 1) / block_bytes;
            for row in first / blocks_per_row..=last / blocks_per_row {
                let row_start = row * blocks_per_row;
                let low = first.max(row_start) - row_start;
                let high = last.min(row_start + blocks_per_row - 1) - row_start;
                let x0 = low * u64::from(level.block_texels);
                let y0 = row * u64::from(level.block_rows);
                if x0 >= u64::from(level.width) || y0 >= u64::from(level.height) {
                    continue;
                }
                let x1 = ((high + 1) * u64::from(level.block_texels)).min(u64::from(level.width));
                let y1 = (y0 + u64::from(level.block_rows)).min(u64::from(level.height));
                for ty in y0 / u64::from(tile_height)..=(y1 - 1) / u64::from(tile_height) {
                    for tx in x0 / u64::from(tile_width)..=(x1 - 1) / u64::from(tile_width) {
                        touched[(ty * u64::from(tiles_x) + tx) as usize] = true;
                    }
                }
            }
        }
        for ty in 0..tiles_y {
            let row = &touched[ty as usize * tiles_x as usize..][..tiles_x as usize];
            let mut tx = 0;
            while tx < tiles_x {
                if !row[tx as usize] {
                    tx += 1;
                    continue;
                }
                let first_tile = tx;
                while tx < tiles_x && row[tx as usize] {
                    tx += 1;
                }
                let x = first_tile * tile_width;
                let y = ty * tile_height;
                rects.push(LevelRect {
                    level: index as i32,
                    x,
                    y,
                    width: (tx * tile_width).min(level.width) - x,
                    height: (y + tile_height).min(level.height) - y,
                });
            }
        }
    }
    rects
}

/// Bytes UnswizzleImageRects writes for `rects`.
pub fn unswizzled_rects_bytes(info: &ImageInfo, rects: &[LevelRect]) -> usize {
    let levels = block_linear_levels(info);
    let bpp_log2 = format_bytes_per_block_log2(info.format);
    let mut bytes = 0;
    for rect in rects {
        let level = &levels[rect.level as usize];
        let blocks = blocks_of(level, rect);
        for row in blocks.first_row..=blocks.last_row {
            bytes += (((blocks.num_blocks * level.block_texels) as usize) << bpp_log2)
                * block_row_texel_rows(level, row) as usize;
        }
    }
    bytes
}

/// Unswizzles `rects` (from SparseTileRects: on GOB columns) of a single-layer 2D block-linear
/// image into output, reading only the guest blocks under them.
pub fn unswizzle_image_rects(
    gpu_memory: &MemoryManager,
    gpu_addr: GPUVAddr,
    info: &ImageInfo,
    rects: &[LevelRect],
    output: &mut [u8],
) -> Vec<BufferImageCopy> {
    let levels = block_linear_levels(info);
    let bpp_log2 = format_bytes_per_block_log2(info.format);
    let mut copies = Vec::new();
    let mut swizzled = Vec::new();
    let mut output_offset = 0;
    for rect in rects {
        let level = &levels[rect.level as usize];
        let blocks = blocks_of(level, rect);
        let width = blocks.num_blocks * level.block_texels;
        let row_bytes = blocks.num_blocks as usize * level.block_bytes as usize;
        for row in blocks.first_row..=blocks.last_row {
            // A row of whole blocks is laid out like an image of that width on its own.
            let texel_rows = block_row_texel_rows(level, row);
            let bytes = ((width as usize) << bpp_log2) * texel_rows as usize;
            let row_addr = gpu_addr
                + u64::from(level.offset)
                + u64::from(row) * u64::from(level.blocks_per_row) * u64::from(level.block_bytes)
                + u64::from(blocks.first_block) * u64::from(level.block_bytes);
            swizzled.clear();
            swizzled.resize(row_bytes, 0);
            gpu_memory.read_block_unsafe(row_addr, &mut swizzled);
            unswizzle_texture(
                &mut output[output_offset..output_offset + bytes],
                &swizzled,
                1 << bpp_log2,
                width,
                texel_rows,
                1,
                level.block_height,
                0,
                0,
                info.native_tiling,
            );
            let row_y = row * level.block_rows;
            let y0 = rect.y.max(row_y);
            let y1 = (rect.y + rect.height).min(row_y + texel_rows);
            copies.push(BufferImageCopy {
                buffer_offset: output_offset
                    + (((y0 - row_y) as usize * width as usize) << bpp_log2),
                buffer_size: bytes,
                buffer_row_length: width,
                buffer_image_height: texel_rows,
                image_subresource: SubresourceLayers {
                    base_level: rect.level,
                    base_layer: 0,
                    num_layers: 1,
                },
                image_offset: Offset3D { x: rect.x as i32, y: y0 as i32, z: 0 },
                image_extent: extent_3d(rect.width, y1 - y0, 1),
            });
            output_offset += bytes;
        }
    }
    copies
}

/// Plans the unswizzle copies and runs for a 2D block-linear image overlapping `dirty_ranges`.
/// Computes destination offsets and required buffer size without reading guest memory or copying.
pub fn plan_unswizzle_image_rows(
    gpu_addr: GPUVAddr,
    info: &ImageInfo,
    dirty_ranges: &[(u64, u64)],
) -> UnswizzlePlan {
    let mut plan = UnswizzlePlan::default();
    if info.r#type != ImageType::E2D
        || info.size.depth != 1
        || info.block.depth != 0
        || info.num_samples != 1
        || dirty_ranges.is_empty()
    {
        plan.layout_valid = false;
        return plan;
    }
    let bpp_log2 = format_bytes_per_block_log2(info.format);
    plan.bpp_log2 = bpp_log2;
    plan.native_tiling = info.native_tiling;
    let tile_size = default_block_size(info.format);
    let level_info = make_level_info(info);
    let num_levels = info.resources.levels as u32;
    let level_sizes = calculate_level_sizes(&level_info, num_levels);
    let layer_size = calculate_level_bytes(&level_sizes, num_levels);
    let layer_stride = align_layer_size(
        layer_size,
        info.size,
        level_info.block,
        tile_size.height,
        info.tile_width_spacing,
    );
    // Tiles across one GOB (64 bytes). Runs of blocks are unswizzled one GOB aligned: tile width
    // spacing only pads the end of each block row.
    let gob_tiles = 1u32 << (GOB_SIZE_X_SHIFT - bpp_log2);
    let run_alignment = GOB_SIZE_X_SHIFT - bpp_log2;
    let mut dirty_blocks = Vec::new();
    let mut level_offset = 0u32;
    let mut host_offset = 0usize;
    for level in 0..num_levels {
        let level_bytes = level_sizes[level as usize];
        let level_size = adjust_mip_size(info.size, level);
        let num_tiles = adjust_tile_size(level_size, tile_size);
        let block =
            adjust_mip_block_size(num_tiles, level_info.block, level, level_info.num_levels);
        // Each block (one GOB wide, GOB height << block height tall) is contiguous, and blocks are
        // stored left to right, one block row after the other.
        let rows_per_band = GOB_SIZE_Y << block.height;
        let block_bytes = GOB_SIZE << block.height;
        let num_bands = div_ceil(num_tiles.height, rows_per_band);
        if num_bands == 0
            || level_bytes % num_bands != 0
            || (level_bytes / num_bands) % block_bytes != 0
        {
            plan.layout_valid = false;
            return plan;
        }
        let band_bytes = level_bytes / num_bands;
        let blocks_per_band = band_bytes / block_bytes;
        for layer in 0..info.resources.layers {
            let segment_begin = layer as u64 * u64::from(layer_stride) + u64::from(level_offset);
            let segment_end = segment_begin + u64::from(level_bytes);
            let mut any = false;
            for &(begin, end) in dirty_ranges {
                if end <= segment_begin || begin >= segment_end {
                    continue;
                }
                if !any {
                    dirty_blocks.clear();
                    dirty_blocks.resize(num_bands as usize * blocks_per_band as usize, false);
                    any = true;
                }
                let low = begin.max(segment_begin) - segment_begin;
                let high = end.min(segment_end) - segment_begin;
                let last = div_ceil_u64(high, u64::from(block_bytes));
                for index in low / u64::from(block_bytes)..last {
                    dirty_blocks[index as usize] = true;
                }
            }
            if !any {
                continue;
            }
            for band in 0..num_bands {
                let first_row = band * rows_per_band;
                let tile_rows = rows_per_band.min(num_tiles.height - first_row);
                let blocks =
                    &dirty_blocks[band as usize * blocks_per_band as usize..][..blocks_per_band as usize];
                let mut first = 0;
                while first < blocks_per_band {
                    if !blocks[first as usize] {
                        first += 1;
                        continue;
                    }
                    let mut last = first;
                    while last < blocks_per_band && blocks[last as usize] {
                        last += 1;
                    }
                    let first_tile = first * gob_tiles;
                    if first_tile >= num_tiles.width {
                        break; // padding blocks past the image's width
                    }
                    // A run of consecutive blocks is laid out like an image that many GOBs wide.
                    let run_tiles = (last - first) * gob_tiles;
                    let guest_bytes = (last - first) as usize * block_bytes as usize;
                    let host_bytes = (tile_rows as usize * run_tiles as usize) << bpp_log2;
                    plan.runs.push(UnswizzleRowRun {
                        src_addr: gpu_addr
                            + segment_begin
                            + u64::from(band) * u64::from(band_bytes)
                            + u64::from(first) * u64::from(block_bytes),
                        guest_bytes,
                        host_offset,
                        host_bytes,
                        run_tiles,
                        tile_rows,
                        block,
                        run_alignment,
                    });
                    let x = first_tile * tile_size.width;
                    let y = first_row * tile_size.height;
                    plan.copies.push(BufferImageCopy {
                        buffer_offset: host_offset,
                        buffer_size: host_bytes,
                        buffer_row_length: run_tiles * tile_size.width,
                        buffer_image_height: tile_rows * tile_size.height,
                        image_subresource: SubresourceLayers {
                            base_level: level as i32,
                            base_layer: layer,
                            num_layers: 1,
                        },
                        image_offset: Offset3D { x: x as i32, y: y as i32, z: 0 },
                        image_extent: extent_3d(
                            (run_tiles * tile_size.width).min(level_size.width - x),
                            (tile_rows * tile_size.height).min(level_size.height - y),
                            1,
                        ),
                    });
                    host_offset += host_bytes;
                    first = last;
                }
            }
        }
        level_offset += level_bytes;
    }
    plan.total_host_bytes = host_offset;
    plan
}

/// Executes a precalculated unswizzle plan directly into destination memory (e.g. mapped staging span).
pub fn execute_unswizzle_plan(gpu_memory: &MemoryManager, plan: &UnswizzlePlan, output: &mut [u8]) {
    if plan.runs.is_empty() {
        return;
    }
    let bpp = 1u32 << plan.bpp_log2;
    if plan.runs.len() >= 2 && plan.total_host_bytes >= (2 << 20) {
        thread_local! {
            static LOCAL_SCRATCH: RefCell<ScratchBuffer<u8>> = RefCell::new(ScratchBuffer::default());
        }
        let next_idx = AtomicUsize::new(0);
        let output = SharedOutput::new(output);
        run_with_helpers(
            |queued| queued + 1 < plan.runs.len(),
            &|| {
                LOCAL_SCRATCH.with_borrow_mut(|scratch| {
                    while let Some(run) = plan.runs.get(next_idx.fetch_add(1, Ordering::Relaxed)) {
                        scratch.resize_destructive(run.guest_bytes);
                        gpu_memory.read_block_unsafe(run.src_addr, scratch);
                        // SAFETY: the runs' parts lie one after another, each run is taken once, and the output is
                        // borrowed until all are done.
                        let dst = unsafe { output.slice(run.host_offset, run.host_bytes) };
                        unswizzle_texture(
                            dst,
                            scratch,
                            bpp,
                            run.run_tiles,
                            run.tile_rows,
                            1,
                            run.block.height,
                            run.block.depth,
                            run.run_alignment,
                            plan.native_tiling,
                        );
                    }
                });
            },
        );
        return;
    }

    let mut scratch = ScratchBuffer::<u8>::default();
    for run in &plan.runs {
        scratch.resize_destructive(run.guest_bytes);
        gpu_memory.read_block_unsafe(run.src_addr, &mut scratch);
        parallel_unswizzle_texture(
            &mut output[run.host_offset..run.host_offset + run.host_bytes],
            &scratch,
            bpp,
            run.run_tiles,
            run.tile_rows,
            1,
            run.block.height,
            run.block.depth,
            run.run_alignment,
            plan.native_tiling,
        );
    }
}

/// Rewrites `copies` (from UnswizzleImage) to the layout ConvertImage produces, without converting.
pub fn converted_layout(info: &ImageInfo, copies: &mut [BufferImageCopy]) {
    // Same offsets and sizes as ConvertImage below.
    let recompression = get_astc_recompression();
    let astc = is_pixel_format_astc(info.format);
    let mut output_offset = 0u64;
    for copy in copies {
        let mip_size = adjust_mip_size(info.size, copy.image_subresource.base_level as u32);
        let layers =
            copy.image_subresource.num_layers as u64 * u64::from(copy.image_extent.depth);
        let texels = u64::from(copy.image_extent.width) * u64::from(copy.image_extent.height);
        let size = if astc && recompression == AstcRecompression::Uncompressed {
            texels * layers * u64::from(bytes_per_block(PixelFormat::A8B8G8R8_UNORM))
        } else if astc {
            let bpp_div =
                if recompression == AstcRecompression::Bc1 || info.astc_opaque { 2 } else { 1 };
            u64::from(align_up(copy.image_extent.width, 4))
                * u64::from(align_up(copy.image_extent.height, 4))
                * layers
                / bpp_div
        } else {
            texels * layers * u64::from(converted_bytes_per_block(info.format))
        };
        copy.buffer_offset = output_offset as usize;
        copy.buffer_size = size as usize;
        copy.buffer_row_length = mip_size.width;
        copy.buffer_image_height = mip_size.height;
        output_offset += size;
    }
}

pub fn convert_image(
    input: &[u8],
    info: &ImageInfo,
    output: &mut [u8],
    copies: &mut [BufferImageCopy],
) {
    let mut output_offset = 0u32;
    let mut decode_scratch = ScratchBuffer::<u8>::default();

    let tile_size = default_block_size(info.format);
    for copy in copies {
        let level = copy.image_subresource.base_level as u32;
        let mip_size = adjust_mip_size(info.size, level);
        debug_assert!(copy.image_offset == Offset3D::default());
        debug_assert!(copy.image_subresource.base_layer == 0);
        debug_assert!(copy.image_extent == mip_size);
        debug_assert!(
            copy.buffer_row_length == align_up(mip_size.width, tile_size.width as usize)
        );
        debug_assert!(
            copy.buffer_image_height == align_up(mip_size.height, tile_size.height as usize)
        );

        let input_offset = &input[copy.buffer_offset..];
        copy.buffer_offset = output_offset as usize;

        let recompression_setting = get_astc_recompression();
        let astc = is_pixel_format_astc(info.format);
        let Extent3D { width, height, depth } = copy.image_extent;
        let num_layers = copy.image_subresource.num_layers as u32;

        if astc && recompression_setting == AstcRecompression::Uncompressed {
            astc::decompress(
                input_offset,
                width,
                height,
                num_layers * depth,
                tile_size.width,
                tile_size.height,
                &mut output[output_offset as usize..],
            );

            output_offset +=
                width * height * num_layers * bytes_per_block(PixelFormat::A8B8G8R8_UNORM);
        } else if astc {
            // BC1 uses 0.5 bytes per texel
            // BC3 uses 1 byte per texel
            let bc1 = recompression_setting == AstcRecompression::Bc1 || info.astc_opaque;
            let compress = if bc1 { bcn::compress_bc1 } else { bcn::compress_bc3 };
            let bpp_div = if bc1 { 2 } else { 1 };

            let plane_dim = width * height;
            let level_size =
                plane_dim * depth * num_layers * bytes_per_block(PixelFormat::A8B8G8R8_UNORM);
            decode_scratch.resize_destructive(level_size as usize);

            astc::decompress(
                input_offset,
                width,
                height,
                num_layers * depth,
                tile_size.width,
                tile_size.height,
                &mut decode_scratch,
            );

            compress(
                &decode_scratch,
                width,
                height,
                num_layers * depth,
                &mut output[output_offset as usize..],
            );

            let aligned_plane_dim = align_up(width, 4) * align_up(height, 4);

            copy.buffer_size = ((aligned_plane_dim * depth * num_layers) / bpp_div) as usize;
            output_offset += copy.buffer_size as u32;
        } else {
            decompress_bcn(input_offset, &mut output[output_offset as usize..], copy, info.format);
            output_offset +=
                width * height * num_layers * converted_bytes_per_block(info.format);
        }

        copy.buffer_row_length = mip_size.width;
        copy.buffer_image_height = mip_size.height;
    }
}

pub fn full_download_copies(info: &ImageInfo) -> Vec<BufferImageCopy> {
    let size = info.size;
    let bytes_per_block = bytes_per_block(info.format);
    if info.r#type == ImageType::Linear {
        debug_assert!(info.pitch() % bytes_per_block == 0);
        return vec![BufferImageCopy {
            buffer_offset: 0,
            buffer_size: info.pitch() as usize * size.height as usize,
            buffer_row_length: info.pitch() / bytes_per_block,
            buffer_image_height: size.height,
            image_subresource: SubresourceLayers { base_level: 0, base_layer: 0, num_layers: 1 },
            image_offset: Offset3D::default(),
            image_extent: size,
        }];
    }
    if info.tile_width_spacing > 0 {
        eprintln!("Unimplemented download with tile_width_spacing={}", info.tile_width_spacing);
    }

    let tile_size = default_block_size(info.format);

    let mut host_offset = 0u32;

    let mut copies = Vec::with_capacity(info.resources.levels as usize);
    for level in 0..info.resources.levels {
        let level_size = adjust_mip_size(size, level as u32);
        let num_blocks_per_layer = num_blocks(level_size, tile_size);
        let host_bytes_per_level =
            num_blocks_per_layer * bytes_per_block * info.resources.layers as u32;
        copies.push(BufferImageCopy {
            buffer_offset: host_offset as usize,
            buffer_size: host_bytes_per_level as usize,
            buffer_row_length: level_size.width,
            buffer_image_height: level_size.height,
            image_subresource: SubresourceLayers {
                base_level: level,
                base_layer: 0,
                num_layers: info.resources.layers,
            },
            image_offset: Offset3D::default(),
            image_extent: level_size,
        });
        host_offset += host_bytes_per_level;
    }
    copies
}

pub const fn mip_size(size: Extent3D, level: u32) -> Extent3D {
    adjust_mip_size(size, level)
}

pub fn mip_block_size(info: &ImageInfo, level: u32) -> Extent3D {
    let level_info = make_level_info(info);
    let tile_size = default_block_size(info.format);
    let level_size = adjust_mip_size(info.size, level);
    let num_tiles = adjust_tile_size(level_size, tile_size);
    adjust_mip_block_size(num_tiles, level_info.block, level, level_info.num_levels)
}

/// Number of level/layer (2D) or level/depth-slice (3D) entries MarkSubresourcesWrittenWhole tracks.
pub fn whole_image_slice_count(info: &ImageInfo) -> usize {
    if info.r#type == ImageType::E2D {
        return (info.resources.levels * info.resources.layers) as usize;
    }
    if info.r#type == ImageType::E3D && info.resources.layers == 1 {
        return (0..info.resources.levels as u32)
            .map(|level| mip_size(info.size, level).depth as usize)
            .sum();
    }
    0
}

/// Sets `written` for each level/layer (2D) or level/depth-slice (3D) of `dst` that `copies` from
/// `src` write whole, unscaled and from the origin. Sets none when the images differ in format or
/// type, the format is compressed, or either image is rescaled or lacks part of its host memory
/// (sparse, unbacked, trimmed levels).
pub fn mark_subresources_written_whole(
    dst: &ImageBase,
    src: &ImageBase,
    copies: &[ImageCopy],
    written: &mut [u8],
) {
    let excluded = ImageFlagBits::Rescaled
        | ImageFlagBits::TrimmedLevels
        | ImageFlagBits::Unbacked
        | ImageFlagBits::UnwrittenSparse
        | ImageFlagBits::SparseLayers
        | ImageFlagBits::SparseTiles;
    let both_2d = dst.info.r#type == ImageType::E2D && src.info.r#type == ImageType::E2D;
    let both_3d = dst.info.r#type == ImageType::E3D
        && src.info.r#type == ImageType::E3D
        && dst.info.resources.layers == 1;
    if (!both_2d && !both_3d)
        || src.info.format != dst.info.format
        || src.info.astc_opaque != dst.info.astc_opaque
        || ((src.flags | dst.flags) & excluded).any()
    {
        return;
    }
    // Alias copies count a compressed extent in blocks, but the backends copy it as texels, so
    // such a copy writes only part of the image.
    if default_block_width(dst.info.format) != 1 || default_block_height(dst.info.format) != 1 {
        return;
    }
    if both_3d {
        for copy in copies {
            let level = copy.dst_subresource.base_level;
            if level < 0 || level >= dst.info.resources.levels {
                continue;
            }
            let size = mip_size(dst.info.size, level as u32);
            if copy.dst_offset.x != 0
                || copy.dst_offset.y != 0
                || copy.extent.width < size.width
                || copy.extent.height < size.height
            {
                continue;
            }
            let level_base: usize = (0..level as u32)
                .map(|previous| mip_size(dst.info.size, previous).depth as usize)
                .sum();
            let first = copy.dst_offset.z.max(0);
            let last = (copy.dst_offset.z + copy.extent.depth as i32).min(size.depth as i32);
            for z in first..last {
                if let Some(entry) = written.get_mut(level_base + z as usize) {
                    *entry = 1;
                }
            }
        }
        return;
    }
    let layers = dst.info.resources.layers;
    for copy in copies {
        let level = copy.dst_subresource.base_level;
        if level < 0 || level >= dst.info.resources.levels {
            continue;
        }
        let size = mip_size(dst.info.size, level as u32);
        if copy.dst_offset != Offset3D::default()
            || copy.extent.width < size.width
            || copy.extent.height < size.height
        {
            continue;
        }
        let first = copy.dst_subresource.base_layer.max(0);
        let last =
            (copy.dst_subresource.base_layer + copy.dst_subresource.num_layers).min(layers);
        for layer in first..last {
            written[(level * layers + layer) as usize] = 1;
        }
    }
}

/// Whether `copies` from `src` write every texel of `dst` (MarkSubresourcesWrittenWhole).
pub fn copies_write_whole_image(dst: &ImageBase, src: &ImageBase, copies: &[ImageCopy]) -> bool {
    let count = whole_image_slice_count(&dst.info);
    if count == 0 {
        return false;
    }
    let mut written = vec![0; count];
    mark_subresources_written_whole(dst, src, copies, &mut written);
    written.iter().all(|&whole| whole != 0)
}

pub fn full_upload_swizzles(info: &ImageInfo) -> Vec<SwizzleParameters> {
    let tile_size = default_block_size(info.format);
    if info.r#type == ImageType::Linear {
        return vec![SwizzleParameters {
            num_tiles: adjust_tile_size(info.size, tile_size),
            block: Extent3D::default(),
            buffer_offset: 0,
            level: 0,
        }];
    }
    let level_info = make_level_info(info);
    let size = info.size;

    let mut guest_offset = 0u32;
    let mut params = Vec::with_capacity(info.resources.levels as usize);
    for level in 0..info.resources.levels {
        let level_size = adjust_mip_size(size, level as u32);
        let num_tiles = adjust_tile_size(level_size, tile_size);
        let block = adjust_mip_block_size(
            num_tiles,
            level_info.block,
            level as u32,
            level_info.num_levels,
        );
        params.push(SwizzleParameters {
            num_tiles,
            block,
            buffer_offset: guest_offset as usize,
            level,
        });
        guest_offset = guest_offset.wrapping_add(calculate_level_size(&level_info, level as u32));
    }
    params
}

pub fn swizzle_image(
    gpu_memory: &MemoryManager,
    gpu_addr: GPUVAddr,
    info: &ImageInfo,
    copies: &[BufferImageCopy],
    memory: &[u8],
    tmp_buffer: &mut ScratchBuffer<u8>,
) {
    let is_pitch_linear = info.r#type == ImageType::Linear;
    let levels = if info.num_samples > 1 {
        1
    } else {
        host_mip_level_count(
            info.size.width,
            info.size.height,
            info.size.depth,
            info.resources.levels as u32,
        )
    };
    if is_pitch_linear {
        for copy in copies {
            if is_host_mip_level(copy.image_subresource.base_level, levels) {
                swizzle_pitch_linear_image(gpu_memory, gpu_addr, info, copy, memory);
            }
        }
        return;
    }
    if copies.is_empty() || info.resources.layers <= 0 {
        return;
    }

    let level_info = make_level_info(info);
    let sizes = calculate_level_sizes(&level_info, info.resources.levels as u32);
    let layer_size = calculate_level_bytes(&sizes, info.resources.levels as u32);
    let layer_stride = align_layer_size(
        layer_size,
        info.size,
        level_info.block,
        level_info.tile_size.height,
        info.tile_width_spacing,
    ) as usize;
    let mut scratch_size = tmp_buffer.capacity();
    for copy in copies {
        let level = copy.image_subresource.base_level;
        if is_host_mip_level(level, levels) {
            scratch_size = scratch_size.max(sizes[level as usize] as usize);
        }
    }
    if scratch_size > tmp_buffer.capacity() {
        tmp_buffer.resize_destructive(scratch_size);
    }
    for copy in copies {
        // Leave guest bytes alone for tail levels the host did not download.
        if is_host_mip_level(copy.image_subresource.base_level, levels) {
            swizzle_block_linear_image(
                gpu_memory,
                gpu_addr,
                info,
                copy,
                memory,
                &level_info,
                &sizes,
                layer_stride,
                tmp_buffer,
            );
        }
    }
}

/// Whether an image scaled by the resolution setting is at most max_extent texels wide and tall
/// on the host (MSAA images have their sample grid in info.size).
pub fn scaled_image_fits(
    info: &ImageInfo,
    resolution: &ResolutionScalingInfo,
    max_extent: u32,
) -> bool {
    let (samples_x, samples_y) = samples_log2(info.num_samples as i32);
    let width = resolution.scale_up(info.size.width) >> samples_x;
    let height = if info.r#type == ImageType::E2D {
        resolution.scale_up(info.size.height)
    } else {
        info.size.height
    } >> samples_y;
    width <= max_extent && height <= max_extent
}

pub fn is_block_linear_size_compatible(
    lhs: &ImageInfo,
    rhs: &ImageInfo,
    lhs_level: u32,
    rhs_level: u32,
    strict_size: bool,
) -> bool {
    debug_assert!(lhs.r#type != ImageType::Linear);
    debug_assert!(rhs.r#type != ImageType::Linear);
    let (lhs_size, rhs_size) = if strict_size {
        (adjust_mip_size(lhs.size, lhs_level), adjust_mip_size(rhs.size, rhs_level))
    } else {
        (block_linear_aligned_size(lhs, lhs_level), block_linear_aligned_size(rhs, rhs_level))
    };
    lhs_size.width == rhs_size.width && lhs_size.height == rhs_size.height
}

/// Whether a block-linear 2D image is wider than `width` by padding only: made `width` wide, it
/// takes the same guest memory with the same layout.
pub fn is_padded_width(info: &ImageInfo, width: u32) -> bool {
    if info.r#type != ImageType::E2D
        || info.num_samples != 1
        || width == 0
        || info.size.width <= width
    {
        return false;
    }
    let mut narrow = *info;
    narrow.size.width = width;
    is_block_linear_size_compatible(info, &narrow, 0, 0, false)
}

/// Whether a block-linear 2D image is wider than tall by padding only.
pub fn is_padded_square(info: &ImageInfo) -> bool {
    is_padded_width(info, info.size.height)
}

/// The width a Switch 2 render target is looked up at: the surface clip's right edge when the
/// target is wider than that by padding only, else its own.
pub fn padded_target_width(info: &ImageInfo, clip_right: u32) -> u32 {
    if is_padded_width(info, clip_right) { clip_right } else { info.size.width }
}

/// The width a Switch 2 blit surface is looked up at for the copy span [x0, x1): x1 for a forward
/// span from 0 or after that ends where the padding starts, else its own.
pub fn padded_blit_width(info: &ImageInfo, x0: i32, x1: i32) -> u32 {
    if x0 < 0 || x0 >= x1 || !is_padded_width(info, x1 as u32) {
        return info.size.width;
    }
    x1 as u32
}

pub fn is_block_linear_size_compatible_bpp_relaxed(
    lhs: &ImageInfo,
    rhs: &ImageInfo,
    lhs_level: u32,
    rhs_level: u32,
) -> bool {
    debug_assert!(lhs.r#type != ImageType::Linear);
    debug_assert!(rhs.r#type != ImageType::Linear);
    let lhs_bpp = bytes_per_block(lhs.format);
    let rhs_bpp = bytes_per_block(rhs.format);
    let lhs_size = adjust_mip_size(lhs.size, lhs_level);
    let rhs_size = adjust_mip_size(rhs.size, rhs_level);
    align_up_log2(lhs_size.width * lhs_bpp, GOB_SIZE_X_SHIFT as usize)
        == align_up_log2(rhs_size.width * rhs_bpp, GOB_SIZE_X_SHIFT as usize)
        && align_up_log2(lhs_size.height, GOB_SIZE_Y_SHIFT as usize)
            == align_up_log2(rhs_size.height, GOB_SIZE_Y_SHIFT as usize)
}

pub fn is_pitch_linear_same_size(lhs: &ImageInfo, rhs: &ImageInfo, strict_size: bool) -> bool {
    debug_assert!(lhs.r#type == ImageType::Linear);
    debug_assert!(rhs.r#type == ImageType::Linear);
    if strict_size {
        lhs.size.width == rhs.size.width && lhs.size.height == rhs.size.height
    } else {
        pitch_linear_aligned_size(lhs) == pitch_linear_aligned_size(rhs)
    }
}

pub fn resolve_overlap(
    new_info: &ImageInfo,
    gpu_addr: GPUVAddr,
    cpu_addr: VAddr,
    overlap: &ImageBase,
    strict_size: bool,
    broken_views: bool,
    native_bgr: bool,
) -> Option<OverlapResult> {
    debug_assert!(new_info.r#type != ImageType::Linear);
    debug_assert!(overlap.info.r#type != ImageType::Linear);
    if !is_layer_stride_compatible(new_info, &overlap.info) {
        return None;
    }
    if !is_view_compatible(overlap.info.format, new_info.format, broken_views, native_bgr) {
        return None;
    }
    if gpu_addr == overlap.gpu_addr {
        let resources = resolve_overlap_equal_address(new_info, overlap, strict_size)?;
        return Some(OverlapResult { gpu_addr, cpu_addr, resources });
    }
    if overlap.gpu_addr > gpu_addr {
        return resolve_overlap_right_address(new_info, gpu_addr, cpu_addr, overlap, strict_size);
    }
    // if overlap.gpu_addr < gpu_addr
    resolve_overlap_left_address(new_info, gpu_addr, cpu_addr, overlap, strict_size)
}

pub const fn is_layer_stride_compatible(lhs: &ImageInfo, rhs: &ImageInfo) -> bool {
    // If either of the layer strides is zero, we can assume they are compatible
    // These images generally come from rendertargets
    if lhs.layer_stride == 0 {
        return true;
    }
    if rhs.layer_stride == 0 {
        return true;
    }
    // It's definitely compatible if the layer stride matches
    if lhs.layer_stride == rhs.layer_stride {
        return true;
    }
    // Although we also have to compare for cases where it can be unaligned
    // This can happen if the image doesn't have layers, so the stride is not aligned
    lhs.maybe_unaligned_layer_stride == rhs.maybe_unaligned_layer_stride
}

pub fn find_subresource(
    candidate: &ImageInfo,
    image: &ImageBase,
    candidate_addr: GPUVAddr,
    options: RelaxedOptions,
    broken_views: bool,
    native_bgr: bool,
) -> Option<SubresourceBase> {
    let base = image.try_find_base(candidate_addr)?;
    let existing = &image.info;
    if (options & RelaxedOptions::Format).any() {
        // Format checking is relaxed, but we still have to check for matching bytes per block.
        // This avoids creating a view for blits on UE4 titles where formats with different bytes
        // per block are aliased.
        if bytes_per_block(existing.format) != bytes_per_block(candidate.format) {
            return None;
        }
    } else {
        // Format compatibility is not relaxed, ensure we are creating a view on a compatible format
        if !is_view_compatible(existing.format, candidate.format, broken_views, native_bgr) {
            return None;
        }
    }
    if !is_layer_stride_compatible(existing, candidate) {
        return None;
    }
    if existing.r#type != candidate.r#type {
        return None;
    }
    if (options & RelaxedOptions::Samples).none() && existing.num_samples != candidate.num_samples {
        return None;
    }
    if existing.resources.levels < candidate.resources.levels + base.level {
        return None;
    }
    if existing.r#type == ImageType::E3D {
        let mip_depth = adjust_mip_dimension(existing.size.depth, base.level as u32);
        if mip_depth < candidate.size.depth + base.layer as u32 {
            return None;
        }
    } else if existing.resources.layers < candidate.resources.layers + base.layer {
        return None;
    }
    let strict_size = (options & RelaxedOptions::Size).none();
    if !is_block_linear_size_compatible(existing, candidate, base.level as u32, 0, strict_size) {
        return None;
    }
    if (options & RelaxedOptions::RequireBlockLayout).any() {
        let existing_layout = make_level_info(existing);
        let candidate_layout = make_level_info(candidate);
        if existing.format != candidate.format
            || tile_shift(&existing_layout, base.level as u32) != tile_shift(&candidate_layout, 0)
            || num_gobs(&existing_layout, base.level as u32) != num_gobs(&candidate_layout, 0)
        {
            return None;
        }
    }
    Some(base)
}

pub fn is_subresource(
    candidate: &ImageInfo,
    image: &ImageBase,
    candidate_addr: GPUVAddr,
    options: RelaxedOptions,
    broken_views: bool,
    native_bgr: bool,
) -> bool {
    find_subresource(candidate, image, candidate_addr, options, broken_views, native_bgr).is_some()
}

pub fn is_sub_copy(candidate: &ImageInfo, image: &ImageBase, candidate_addr: GPUVAddr) -> bool {
    let Some(base) = image.try_find_base(candidate_addr) else { return false };
    let existing = &image.info;
    if existing.resources.levels < candidate.resources.levels + base.level {
        return false;
    }
    if existing.r#type == ImageType::E3D {
        let mip_depth = adjust_mip_dimension(existing.size.depth, base.level as u32);
        if mip_depth < candidate.size.depth + base.layer as u32 {
            return false;
        }
    } else if existing.resources.layers < candidate.resources.layers + base.layer {
        return false;
    }
    is_block_linear_size_compatible_bpp_relaxed(existing, candidate, base.level as u32, 0)
}

pub fn deduce_blit_images(
    dst_info: &mut ImageInfo,
    src_info: &mut ImageInfo,
    dst: Option<&ImageBase>,
    src: Option<&ImageBase>,
) {
    let is_color =
        |image: &ImageBase| get_format_type(image.info.format) == SurfaceType::ColorTexture;
    let original_dst_format = dst_info.format;
    if let Some(src) = src.filter(|src| !is_color(src)) {
        src_info.format = src.info.format;
    }
    if let Some(dst) = dst.filter(|dst| !is_color(dst)) {
        dst_info.format = dst.info.format;
    }
    if let Some(src) = src.filter(|src| !is_color(src)) {
        dst_info.format = src.info.format;
    }
    if let Some(dst) = dst.filter(|dst| !is_color(dst)) {
        if let Some(src) = src {
            if is_color(src) {
                dst_info.format = original_dst_format;
            }
        } else {
            src_info.format = dst.info.format;
        }
    }
}

pub fn map_size_bytes(image: &ImageBase) -> u32 {
    if (image.flags & ImageFlagBits::AcceleratedUpload).any() && image.host_level_offset != 0 {
        // Each layer's mip chain from host_level_offset on (see UploadImageContents).
        let uploads = full_upload_swizzles(&image.info);
        let tail = image.info.layer_stride.wrapping_sub(
            uploads[image.host_level_offset as usize].buffer_offset as u32,
        );
        return tail.wrapping_mul(image.info.resources.layers as u32);
    }
    if (image.flags & ImageFlagBits::AcceleratedUpload).any() {
        image.guest_size_bytes as u32
    } else if (image.flags & ImageFlagBits::Converted).any() {
        image.converted_size_bytes
    } else {
        image.unswizzled_size_bytes
    }
}

pub fn is_dma_block_layout_compatible(
    existing: &ImageInfo,
    level: u32,
    operand: &maxwell_dma::ImageOperand,
) -> bool {
    let params = &operand.params;
    if existing.r#type != ImageType::E2D
        || params.depth != 1
        || params.block_size.width() != 0
        || params.block_size.depth() != 0
        || default_block_width(existing.format) > 1
        || default_block_height(existing.format) > 1
    {
        return false;
    }
    let bpp = bytes_per_block(existing.format);
    if bpp == 0 || operand.bytes_per_pixel == 0 {
        return false;
    }
    if !bpp.is_power_of_two() && existing.tile_width_spacing != 0 {
        return false;
    }
    let gobs = |bytes: u64| div_ceil_u64(bytes, u64::from(GOB_SIZE_X));
    let level_size = adjust_mip_size(existing.size, level);
    let existing_gobs_x = if bpp.is_power_of_two() {
        u64::from(num_gobs(&make_level_info(existing), level).width)
    } else {
        gobs(u64::from(level_size.width) * u64::from(bpp))
    };
    let operand_width_bytes = u64::from(params.width) * u64::from(operand.bytes_per_pixel);
    if operand_width_bytes == 0 || operand_width_bytes > u64::from(u32::MAX) {
        return false;
    }
    if existing_gobs_x != gobs(operand_width_bytes) {
        return false;
    }
    let existing_block = mip_block_size(existing, level);
    existing_block.width == params.block_size.width()
        && existing_block.height == params.block_size.height()
        && existing_block.depth == params.block_size.depth()
}

pub fn is_dma_image_copy_valid(
    format: PixelFormat,
    level_size: Extent3D,
    image_operand: &maxwell_dma::ImageOperand,
    copy_info: &maxwell_dma::ImageCopy,
    buffer_operand: &maxwell_dma::BufferOperand,
    is_upload: bool,
) -> bool {
    use maxwell_dma::RemapKind;

    let bpp = u64::from(bytes_per_block(format));
    let operand_bpp = u64::from(image_operand.bytes_per_pixel);
    if bpp == 0 || operand_bpp == 0 {
        return false;
    }
    if default_block_width(format) > 1 || default_block_height(format) > 1 {
        return false;
    }
    if is_upload {
        if image_operand.remap != RemapKind::Identity
            || get_format_type(format) == SurfaceType::DepthStencil
            || format == PixelFormat::X8_D24_UNORM
        {
            return false;
        }
    } else {
        if image_operand.remap == RemapKind::RotateRight1
            && format != PixelFormat::D24_UNORM_S8_UINT
        {
            return false;
        }
        if image_operand.remap == RemapKind::RotateLeft1
            && format != PixelFormat::S8_UINT_D24_UNORM
        {
            return false;
        }
    }
    let pitch = u64::from(buffer_operand.pitch);
    let origin_x_bytes = operand_bpp * u64::from(image_operand.origin_x());
    let width_bytes = operand_bpp * u64::from(copy_info.length_x);
    let buffer_size = pitch * u64::from(buffer_operand.height);
    if width_bytes == 0
        || copy_info.length_y == 0
        || buffer_size == 0
        || buffer_size > u64::from(u32::MAX)
        || origin_x_bytes % bpp != 0
        || width_bytes % bpp != 0
        || pitch % bpp != 0
        || pitch < width_bytes
        || copy_info.length_y > buffer_operand.height
    {
        return false;
    }
    let right = origin_x_bytes / bpp + width_bytes / bpp;
    let bottom = u64::from(image_operand.origin_y()) + u64::from(copy_info.length_y);
    right <= u64::from(level_size.width)
        && bottom <= u64::from(level_size.height)
        && bottom <= u64::from(image_operand.params.height)
}

pub fn make_dma_buffer_image_copy(
    format: PixelFormat,
    level: u32,
    base_layer: u32,
    copy_info: &maxwell_dma::ImageCopy,
    buffer_operand: &maxwell_dma::BufferOperand,
    image_operand: &maxwell_dma::ImageOperand,
) -> BufferImageCopy {
    let buffer_size = buffer_operand.pitch.wrapping_mul(buffer_operand.height);
    let bpp = bytes_per_block(format);
    let convert = |value: u32| {
        (u64::from(image_operand.bytes_per_pixel) * u64::from(value) / u64::from(bpp)) as u32
    };
    let base_x = convert(image_operand.origin_x());
    let base_y = image_operand.origin_y();
    let length_x = convert(copy_info.length_x);
    let length_y = copy_info.length_y;

    BufferImageCopy {
        buffer_offset: 0,
        buffer_size: buffer_size as usize,
        buffer_row_length: buffer_operand.pitch / bpp,
        buffer_image_height: buffer_operand.height,
        image_subresource: SubresourceLayers {
            base_level: level as i32,
            base_layer: base_layer as i32,
            num_layers: 1,
        },
        image_offset: Offset3D { x: base_x as i32, y: base_y as i32, z: 0 },
        image_extent: extent_3d(length_x, length_y, 1),
    }
}

const fn test_level_size(size: [u32; 3], block: [u32; 3], bpp_log2: u32) -> u32 {
    let info = LevelInfo {
        size: extent_3d(size[0], size[1], size[2]),
        block: extent_3d(block[0], block[1], block[2]),
        tile_size: Extent2D { width: 1, height: 1 },
        bpp_log2,
        tile_width_spacing: 0,
        num_levels: 1,
    };
    calculate_level_size(&info, 0)
}

const _: () = {
    assert!(test_level_size([1920, 1080, 1], [0, 2, 0], 2) == 0x7f8000);
    assert!(test_level_size([32, 32, 1], [0, 0, 4], 4) == 0x40000);
    assert!(test_level_size([128, 8, 1], [0, 4, 0], 4) == 0x40000);
};

const fn test_level_offset(
    format: PixelFormat,
    width: u32,
    height: u32,
    block_height: u32,
    level: u32,
) -> u32 {
    let size = extent_3d(width, height, 1);
    calculate_level_offset(format, size, extent_3d(0, block_height, 0), 0, level)
}

const _: () = {
    assert!(test_level_offset(PixelFormat::R8_SINT, 1920, 1080, 2, 7) == 0x2afc00);
    assert!(test_level_offset(PixelFormat::ASTC_2D_12X12_UNORM, 8192, 4096, 2, 12) == 0x50d200);
    const OFFSETS: [u32; 10] = [
        0, 0x400000, 0x500000, 0x540000, 0x550000, 0x554000, 0x555000, 0x555400, 0x555600, 0x555800,
    ];
    let mut level = 0;
    while level < OFFSETS.len() {
        let offset =
            test_level_offset(PixelFormat::A8B8G8R8_UNORM, 1024, 1024, 4, level as u32);
        assert!(offset == OFFSETS[level]);
        level += 1;
    }
};

const fn validate_layer_size(
    format: PixelFormat,
    width: u32,
    height: u32,
    block_height: u32,
    tile_width_spacing: u32,
    level: u32,
) -> u32 {
    let size = extent_3d(width, height, 1);
    let block = extent_3d(0, block_height, 0);
    let offset = calculate_level_offset(format, size, block, tile_width_spacing, level);
    align_layer_size(offset, size, block, default_block_height(format), tile_width_spacing)
}

const _: () = {
    assert!(
        validate_layer_size(PixelFormat::ASTC_2D_12X12_UNORM, 8192, 4096, 2, 0, 12) == 0x50d800
    );
    assert!(validate_layer_size(PixelFormat::A8B8G8R8_UNORM, 1024, 1024, 2, 0, 10) == 0x556000);
    assert!(validate_layer_size(PixelFormat::BC3_UNORM, 128, 128, 2, 0, 8) == 0x6000);

    assert!(
        validate_layer_size(PixelFormat::A8B8G8R8_UNORM, 518, 572, 4, 3, 1) == 0x190000,
        "Tile width spacing is not working"
    );
    assert!(
        validate_layer_size(PixelFormat::BC5_UNORM, 1024, 1024, 3, 4, 11) == 0x160000,
        "Compressed tile width spacing is not working"
    );
};
