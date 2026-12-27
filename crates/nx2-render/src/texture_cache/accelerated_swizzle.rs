//! `video_core/texture_cache/accelerated_swizzle` (.h and.cpp) (upstream reference).
//!
//! SPDX-License-Identifier: GPL-2.0-or-later

use crate::common::alignment::align_up_log2;
use crate::common::div_ceil::div_ceil_log2;
use crate::surface::bytes_per_block;
use crate::texture_cache::image_info::ImageInfo;
use crate::texture_cache::types::SwizzleParameters;
use crate::texture_cache::util::calculate_level_stride_alignment;
use crate::textures::decoders::{GOB_SIZE_SHIFT, GOB_SIZE_X, GOB_SIZE_X_SHIFT, GOB_SIZE_Y_SHIFT};

/// The two arrays are `alignas(16)`: the words behind each are what that leaves free.
#[derive(Clone, Copy, Debug, Default)]
#[repr(C, align(16))]
pub struct BlockLinearSwizzle2DParams {
    pub origin: [u32; 3],
    pub padding: u32,
    pub destination: [i32; 3],
    pub bytes_per_block_log2: u32,
    pub layer_stride: u32,
    pub block_size: u32,
    pub x_shift: u32,
    pub block_height: u32,
    pub block_height_mask: u32,
    pub native_tiling: u32,
}

#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
pub struct BlockLinearSwizzle3DParams {
    pub origin: [u32; 3],
    pub destination: [i32; 3],
    pub bytes_per_block_log2: u32,
    pub slice_size: u32,
    pub block_size: u32,
    pub x_shift: u32,
    pub block_height: u32,
    pub block_height_mask: u32,
    pub block_depth: u32,
    pub block_depth_mask: u32,
    pub native_tiling: u32,
}

pub fn make_block_linear_swizzle_2d_params(
    swizzle: &SwizzleParameters,
    info: &ImageInfo,
) -> BlockLinearSwizzle2DParams {
    let block = swizzle.block;
    let num_tiles = swizzle.num_tiles;
    let bytes_per_block = bytes_per_block(info.format);
    let stride_alignment = calculate_level_stride_alignment(info, swizzle.level as u32);
    let stride = align_up_log2(num_tiles.width, stride_alignment as usize) * bytes_per_block;
    let gobs_in_x = div_ceil_log2(stride, GOB_SIZE_X_SHIFT);
    BlockLinearSwizzle2DParams {
        origin: [0, 0, 0],
        padding: 0,
        destination: [0, 0, 0],
        bytes_per_block_log2: bytes_per_block.trailing_zeros(),
        layer_stride: info.layer_stride,
        block_size: gobs_in_x << (GOB_SIZE_SHIFT + block.height + block.depth),
        x_shift: GOB_SIZE_SHIFT + block.height + block.depth,
        block_height: block.height,
        block_height_mask: (1 << block.height) - 1,
        native_tiling: u32::from(info.native_tiling),
    }
}

pub fn make_block_linear_swizzle_3d_params(
    swizzle: &SwizzleParameters,
    info: &ImageInfo,
) -> BlockLinearSwizzle3DParams {
    let block = swizzle.block;
    let num_tiles = swizzle.num_tiles;
    let bytes_per_block = bytes_per_block(info.format);
    let stride_alignment = calculate_level_stride_alignment(info, swizzle.level as u32);
    let stride = align_up_log2(num_tiles.width, stride_alignment as usize) * bytes_per_block;

    let gobs_in_x = (stride + GOB_SIZE_X - 1) >> GOB_SIZE_X_SHIFT;
    let block_size = gobs_in_x << (GOB_SIZE_SHIFT + block.height + block.depth);
    let slice_size = div_ceil_log2(num_tiles.height, block.height + GOB_SIZE_Y_SHIFT) * block_size;
    BlockLinearSwizzle3DParams {
        origin: [0, 0, 0],
        destination: [0, 0, 0],
        bytes_per_block_log2: bytes_per_block.trailing_zeros(),
        slice_size,
        block_size,
        x_shift: GOB_SIZE_SHIFT + block.height + block.depth,
        block_height: block.height,
        block_height_mask: (1 << block.height) - 1,
        block_depth: block.depth,
        block_depth_mask: (1 << block.depth) - 1,
        native_tiling: u32::from(info.native_tiling),
    }
}
