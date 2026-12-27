//! `video_core/textures/decoders` (.h,.cpp) (upstream reference): `SwizzleSubrect`, `UnswizzleSubrect` and `CalculateSize`, which the
//! engines use. Whole textures are the renderer's.
//
// SPDX-FileCopyrightText: Copyright 2025 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-License-Identifier: GPL-2.0-or-later
#![allow(clippy::too_many_arguments, reason = "the arguments are those of the C++ functions")]

use crate::log;

/// A block of 64 bytes by 8 lines.
pub const GOB_SIZE_X: u32 = 64;
/// See [`GOB_SIZE_X`].
pub const GOB_SIZE_Y: u32 = 8;
/// See [`GOB_SIZE_X`].
pub const GOB_SIZE_Z: u32 = 1;
/// The bytes of a GOB.
pub const GOB_SIZE: u32 = GOB_SIZE_X * GOB_SIZE_Y * GOB_SIZE_Z;

/// The base-2 logarithm of [`GOB_SIZE_X`].
pub const GOB_SIZE_X_SHIFT: u32 = 6;
/// The base-2 logarithm of [`GOB_SIZE_Y`].
pub const GOB_SIZE_Y_SHIFT: u32 = 3;
/// The base-2 logarithm of [`GOB_SIZE_Z`].
pub const GOB_SIZE_Z_SHIFT: u32 = 0;
/// The base-2 logarithm of [`GOB_SIZE`].
pub const GOB_SIZE_SHIFT: u32 = GOB_SIZE_X_SHIFT + GOB_SIZE_Y_SHIFT + GOB_SIZE_Z_SHIFT;

/// Which bits of an offset in a GOB come from x.
pub const SWIZZLE_X_BITS: u32 = 0b1_0010_1111;
/// Which bits of an offset in a GOB come from y.
pub const SWIZZLE_Y_BITS: u32 = 0b0_1101_0000;

const fn native_gob_offset(offset: u32, native_tiling: bool) -> u32 {
    if !native_tiling {
        return offset;
    }
    let difference = ((offset >> 5) ^ (offset >> 6)) & 1;
    offset ^ (difference << 5) ^ (difference << 6)
}

const fn pdep(mask: u32, value: u32) -> u32 {
    let mut result = 0;
    let mut m = mask;
    let mut bit = 1u32;
    while m != 0 {
        if value & bit != 0 {
            result |= m & (!m).wrapping_add(1);
        }
        m &= m - 1;
        bit = bit.wrapping_add(bit);
    }
    result
}

/// `Common::AlignUpLog2`.
const fn align_up_log2(value: u32, align_log2: u32) -> u32 {
    let mask = (1 << align_log2) - 1;
    value.wrapping_add(mask) & !mask
}

/// `Common::DivCeilLog2`.
const fn div_ceil_log2(value: u32, align_log2: u32) -> u32 {
    value.wrapping_add((1 << align_log2) - 1) >> align_log2
}

/// Where each 16-byte unit of a GOB row lies within the GOB, by row (y & 7) and unit (x / 16 & 3). The 16 bytes of a unit
/// are contiguous. A GOB's own offset is a multiple of `GOB_SIZE`, so the native tiling's swap of bits 5 and 6 only moves
/// units within it.
const fn build_gob_unit_offsets(native_tiling: bool) -> [u32; GOB_SIZE_Y as usize * 4] {
    let mut table = [0u32; GOB_SIZE_Y as usize * 4];
    let mut index = 0usize;
    while index < table.len() {
        let row = (index as u32) / 4;
        let unit = (index as u32) % 4;
        table[index] = native_gob_offset(
            pdep(SWIZZLE_X_BITS, unit * 16) | pdep(SWIZZLE_Y_BITS, row),
            native_tiling,
        );
        index += 1;
    }
    table
}

const GOB_UNIT_OFFSETS_LEGACY: [u32; GOB_SIZE_Y as usize * 4] = build_gob_unit_offsets(false);
const GOB_UNIT_OFFSETS_NATIVE: [u32; GOB_SIZE_Y as usize * 4] = build_gob_unit_offsets(true);

const fn gob_unit_offsets(native_tiling: bool) -> &'static [u32; GOB_SIZE_Y as usize * 4] {
    if native_tiling { &GOB_UNIT_OFFSETS_NATIVE } else { &GOB_UNIT_OFFSETS_LEGACY }
}

/// Copies a fixed 16-byte GOB unit without calling into libc `memcpy`.
#[inline(always)]
fn copy_unit16(dst: &mut [u8], to: usize, src: &[u8], from: usize) {
    let bytes: [u8; 16] = src[from..from + 16].try_into().unwrap();
    dst[to..to + 16].copy_from_slice(&bytes);
}

/// `std::memcpy(&output[to], &input[from], size)`. A place outside of the two is said and left out.
fn copy(output: &mut [u8], to: u32, input: &[u8], from: u32, size: u32) {
    let range = |at: u32| at as usize..at as usize + size as usize;
    match (output.get_mut(range(to)), input.get(range(from))) {
        (Some(output), Some(input)) => output.copy_from_slice(input),
        _ => log::error(format_args!("a copy of a part of an image goes outside of its memory")),
    }
}

fn swizzle_subrect_impl(
    to_linear: bool,
    output: &mut [u8],
    input: &[u8],
    bytes_per_pixel: u32,
    width: u32,
    height: u32,
    depth: u32,
    origin_x: u32,
    origin_y: u32,
    extent_x: u32,
    num_lines: u32,
    block_height: u32,
    block_depth: u32,
    pitch_linear: u32,
    native_tiling: bool,
) {
    let pitch = pitch_linear;
    let stride = align_up_log2(width.wrapping_mul(bytes_per_pixel), GOB_SIZE_X_SHIFT);

    let gobs_in_x = div_ceil_log2(stride, GOB_SIZE_X_SHIFT);
    let block_size = gobs_in_x.wrapping_shl(GOB_SIZE_SHIFT + block_height + block_depth);
    let slice_size =
        div_ceil_log2(height, block_height + GOB_SIZE_Y_SHIFT).wrapping_mul(block_size);

    let block_height_mask = (1 << block_height) - 1;
    let block_depth_mask = (1 << block_depth) - 1;
    let x_shift = GOB_SIZE_SHIFT + block_height + block_depth;

    let mut unprocessed_lines = num_lines;
    let extent_y = num_lines.min(height.wrapping_sub(origin_y));
    // Power of two pixels never straddle a 16-byte unit: copy each row in runs of whole units (and the partial ones at its
    // ends) from the unit table.
    let unit_runs = bytes_per_pixel.is_power_of_two();
    let unit_offsets = gob_unit_offsets(native_tiling);

    for slice in 0..depth {
        let z = slice;
        let offset_z = (z >> block_depth)
            .wrapping_mul(slice_size)
            .wrapping_add((z & block_depth_mask) << (GOB_SIZE_SHIFT + block_height));
        let lines_in_y = unprocessed_lines.min(extent_y);
        for line in 0..lines_in_y {
            let y = line + origin_y;
            let swizzled_y = pdep(SWIZZLE_Y_BITS, y);

            let block_y = y >> GOB_SIZE_Y_SHIFT;
            let offset_y = (block_y >> block_height)
                .wrapping_mul(block_size)
                .wrapping_add((block_y & block_height_mask) << GOB_SIZE_SHIFT);
            let row_linear =
                slice.wrapping_mul(pitch).wrapping_mul(height).wrapping_add(line * pitch);

            if unit_runs {
                let row_offsets = &unit_offsets[((y & (GOB_SIZE_Y - 1)) * 4) as usize..][..4];
                let x_begin = origin_x * bytes_per_pixel;
                let x_end = (origin_x + extent_x) * bytes_per_pixel;
                if (x_begin | x_end) & 15 == 0 && x_begin < x_end {
                    let base_zy = offset_z.wrapping_add(offset_y);
                    let last_x = x_end - 16;
                    let max_swz = base_zy
                        .wrapping_add((last_x >> GOB_SIZE_X_SHIFT) << x_shift)
                        .wrapping_add(GOB_SIZE) as usize;
                    let lin_end = row_linear.wrapping_add(x_end - x_begin) as usize;
                    if to_linear && max_swz <= output.len() && lin_end <= input.len() {
                        let mut x = x_begin;
                        let mut lin = row_linear as usize;
                        while x < x_end {
                            let swz = base_zy
                                .wrapping_add((x >> GOB_SIZE_X_SHIFT) << x_shift)
                                .wrapping_add(row_offsets[((x >> 4) & 3) as usize])
                                as usize;
                            copy_unit16(output, swz, input, lin);
                            x += 16;
                            lin += 16;
                        }
                        continue;
                    } else if !to_linear && max_swz <= input.len() && lin_end <= output.len() {
                        let mut x = x_begin;
                        let mut lin = row_linear as usize;
                        while x < x_end {
                            let swz = base_zy
                                .wrapping_add((x >> GOB_SIZE_X_SHIFT) << x_shift)
                                .wrapping_add(row_offsets[((x >> 4) & 3) as usize])
                                as usize;
                            copy_unit16(output, lin, input, swz);
                            x += 16;
                            lin += 16;
                        }
                        continue;
                    }
                }
                let mut x = x_begin;
                while x < x_end {
                    let run = (16 - (x & 15)).min(x_end - x);
                    let swizzled_offset = offset_z
                        .wrapping_add(offset_y)
                        .wrapping_add((x >> GOB_SIZE_X_SHIFT) << x_shift)
                        .wrapping_add(row_offsets[((x >> 4) & 3) as usize] + (x & 15));
                    let unswizzled_offset = row_linear.wrapping_add(x - x_begin);
                    if to_linear {
                        copy(output, swizzled_offset, input, unswizzled_offset, run);
                    } else {
                        copy(output, unswizzled_offset, input, swizzled_offset, run);
                    }
                    x += run;
                }
                continue;
            }

            for column in 0..extent_x {
                let x = (column + origin_x) * bytes_per_pixel;
                let swizzled_x = pdep(SWIZZLE_X_BITS, x);
                let offset_x = (x >> GOB_SIZE_X_SHIFT) << x_shift;

                let base_swizzled_offset = offset_z.wrapping_add(offset_y).wrapping_add(offset_x);
                let swizzled_offset = native_gob_offset(
                    base_swizzled_offset.wrapping_add(swizzled_x | swizzled_y),
                    native_tiling,
                );
                let unswizzled_offset = row_linear.wrapping_add(column * bytes_per_pixel);
                if to_linear {
                    copy(output, swizzled_offset, input, unswizzled_offset, bytes_per_pixel);
                } else {
                    copy(output, unswizzled_offset, input, swizzled_offset, bytes_per_pixel);
                }
            }
        }
        unprocessed_lines -= lines_in_y;
        if unprocessed_lines == 0 {
            return;
        }
    }
}

fn is_valid_bpp(bytes_per_pixel: u32) -> bool {
    let is_valid = matches!(bytes_per_pixel, 1 | 2 | 3 | 4 | 6 | 8 | 12 | 16);
    if !is_valid {
        log::error(format_args!("Invalid bytes_per_pixel={bytes_per_pixel}"));
    }
    is_valid
}

/// `SwizzleSubrect`: from linear memory into a block-linear image.
pub fn swizzle_subrect(
    output: &mut [u8],
    input: &[u8],
    bytes_per_pixel: u32,
    width: u32,
    height: u32,
    depth: u32,
    origin_x: u32,
    origin_y: u32,
    extent_x: u32,
    extent_y: u32,
    block_height: u32,
    block_depth: u32,
    pitch_linear: u32,
    native_tiling: bool,
) {
    if is_valid_bpp(bytes_per_pixel) {
        swizzle_subrect_impl(
            true,
            output,
            input,
            bytes_per_pixel,
            width,
            height,
            depth,
            origin_x,
            origin_y,
            extent_x,
            extent_y,
            block_height,
            block_depth,
            pitch_linear,
            native_tiling,
        );
    }
}

/// `UnswizzleSubrect`: out of a block-linear image into linear memory.
pub fn unswizzle_subrect(
    output: &mut [u8],
    input: &[u8],
    bytes_per_pixel: u32,
    width: u32,
    height: u32,
    depth: u32,
    origin_x: u32,
    origin_y: u32,
    extent_x: u32,
    extent_y: u32,
    block_height: u32,
    block_depth: u32,
    pitch_linear: u32,
    native_tiling: bool,
) {
    if is_valid_bpp(bytes_per_pixel) {
        swizzle_subrect_impl(
            false,
            output,
            input,
            bytes_per_pixel,
            width,
            height,
            depth,
            origin_x,
            origin_y,
            extent_x,
            extent_y,
            block_height,
            block_depth,
            pitch_linear,
            native_tiling,
        );
    }
}

/// `CalculateSize`.
#[must_use]
pub fn calculate_size(
    tiled: bool,
    bytes_per_pixel: u32,
    width: u32,
    height: u32,
    depth: u32,
    block_height: u32,
    block_depth: u32,
) -> usize {
    if tiled {
        let aligned_width = align_up_log2(width.wrapping_mul(bytes_per_pixel), GOB_SIZE_X_SHIFT);
        let aligned_height = align_up_log2(height, GOB_SIZE_Y_SHIFT + block_height);
        let aligned_depth = align_up_log2(depth, GOB_SIZE_Z_SHIFT + block_depth);
        aligned_width.wrapping_mul(aligned_height).wrapping_mul(aligned_depth) as usize
    } else {
        width.wrapping_mul(height).wrapping_mul(depth).wrapping_mul(bytes_per_pixel) as usize
    }
}
