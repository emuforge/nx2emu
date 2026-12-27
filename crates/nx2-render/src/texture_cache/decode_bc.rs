//! `video_core/texture_cache/decode_bc` (.h and.cpp) (upstream reference).
//!
//! SPDX-FileCopyrightText: Copyright 2025 Eden Emulator Project
//! SPDX-License-Identifier: GPL-3.0-or-later

use crate::surface::PixelFormat;
use crate::texture_cache::types::BufferImageCopy;
use crate::textures::bc_decoder as bcn;

const BLOCK_SIZE: u32 = 4;

const fn block_size(pixel_format: PixelFormat) -> u32 {
    match pixel_format {
        PixelFormat::BC1_RGBA_SRGB
        | PixelFormat::BC1_RGBA_UNORM
        | PixelFormat::BC4_SNORM
        | PixelFormat::BC4_UNORM => 8,
        _ => 16,
    }
}

pub const fn converted_bytes_per_block(pixel_format: PixelFormat) -> u32 {
    match pixel_format {
        PixelFormat::BC4_SNORM | PixelFormat::BC4_UNORM => 1,
        PixelFormat::BC5_SNORM | PixelFormat::BC5_UNORM => 2,
        PixelFormat::BC6H_SFLOAT | PixelFormat::BC6H_UFLOAT => 8,
        _ => 4,
    }
}

/// `decompress` gets the block, the output from the block's first texel on, x, y, width and height. Whether the format is
/// signed is in the closure, where C++ has a constexpr branch.
fn decompress_blocks(
    decompress: impl Fn(&[u8], &mut [u8], usize, usize, usize, usize),
    pixel_format: PixelFormat,
    input: &[u8],
    output: &mut [u8],
    copy: &BufferImageCopy,
) {
    let out_bpp = converted_bytes_per_block(pixel_format);
    let block_size = block_size(pixel_format);
    let width = copy.image_extent.width;
    let height = copy.image_extent.height * copy.image_subresource.num_layers as u32;
    let depth = copy.image_extent.depth;
    let block_width = width.min(BLOCK_SIZE);
    let block_height = height.min(BLOCK_SIZE);
    let pitch = width * out_bpp;
    let mut input_offset = 0usize;
    let mut output_offset = 0usize;
    for _slice in 0..depth {
        let mut y = 0;
        while y < height {
            let mut src_offset = input_offset;
            let mut dst_offset = output_offset;
            let mut x = 0;
            while x < width {
                decompress(
                    &input[src_offset..],
                    &mut output[dst_offset..],
                    x as usize,
                    y as usize,
                    width as usize,
                    height as usize,
                );
                src_offset += block_size as usize;
                dst_offset += (block_width * out_bpp) as usize;
                x += block_width;
            }
            input_offset += (copy.buffer_row_length * block_size / block_width) as usize;
            output_offset += (block_height * pitch) as usize;
            y += block_height;
        }
    }
}

pub fn decompress_bcn(
    input: &[u8],
    output: &mut [u8],
    copy: &mut BufferImageCopy,
    pixel_format: PixelFormat,
) {
    match pixel_format {
        PixelFormat::BC1_RGBA_UNORM | PixelFormat::BC1_RGBA_SRGB => {
            decompress_blocks(bcn::decode_bc1, PixelFormat::BC1_RGBA_UNORM, input, output, copy);
        }
        PixelFormat::BC2_UNORM | PixelFormat::BC2_SRGB => {
            decompress_blocks(bcn::decode_bc2, PixelFormat::BC2_UNORM, input, output, copy);
        }
        PixelFormat::BC3_UNORM | PixelFormat::BC3_SRGB => {
            decompress_blocks(bcn::decode_bc3, PixelFormat::BC3_UNORM, input, output, copy);
        }
        PixelFormat::BC4_SNORM | PixelFormat::BC4_UNORM => {
            let is_signed = pixel_format == PixelFormat::BC4_SNORM;
            let decode = |src: &[u8], dst: &mut [u8], x, y, w, h| {
                bcn::decode_bc4(src, dst, x, y, w, h, is_signed);
            };
            decompress_blocks(decode, PixelFormat::BC4_UNORM, input, output, copy);
        }
        PixelFormat::BC5_SNORM | PixelFormat::BC5_UNORM => {
            let is_signed = pixel_format == PixelFormat::BC5_SNORM;
            let decode = |src: &[u8], dst: &mut [u8], x, y, w, h| {
                bcn::decode_bc5(src, dst, x, y, w, h, is_signed);
            };
            decompress_blocks(decode, PixelFormat::BC5_UNORM, input, output, copy);
        }
        PixelFormat::BC6H_SFLOAT | PixelFormat::BC6H_UFLOAT => {
            let is_signed = pixel_format == PixelFormat::BC6H_SFLOAT;
            let decode = |src: &[u8], dst: &mut [u8], x, y, w, h| {
                bcn::decode_bc6(src, dst, x, y, w, h, is_signed);
            };
            decompress_blocks(decode, PixelFormat::BC6H_UFLOAT, input, output, copy);
        }
        PixelFormat::BC7_SRGB | PixelFormat::BC7_UNORM => {
            decompress_blocks(bcn::decode_bc7, PixelFormat::BC7_UNORM, input, output, copy);
        }
        _ => eprintln!("Unimplemented BCn decompression {pixel_format:?}"),
    }
}
