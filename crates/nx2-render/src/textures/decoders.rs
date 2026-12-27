//! `video_core/textures/decoders` (.h and.cpp) (upstream reference).
//!
//! SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
//! SPDX-License-Identifier: GPL-3.0-or-later
//! SPDX-License-Identifier: GPL-2.0-or-later

use crate::common::alignment::align_up_log2;
use crate::common::div_ceil::{div_ceil, div_ceil_log2};

pub const GOB_SIZE_X: u32 = 64;
pub const GOB_SIZE_Y: u32 = 8;
pub const GOB_SIZE_Z: u32 = 1;
pub const GOB_SIZE: u32 = GOB_SIZE_X * GOB_SIZE_Y * GOB_SIZE_Z;

pub const GOB_SIZE_X_SHIFT: u32 = 6;
pub const GOB_SIZE_Y_SHIFT: u32 = 3;
pub const GOB_SIZE_Z_SHIFT: u32 = 0;
pub const GOB_SIZE_SHIFT: u32 = GOB_SIZE_X_SHIFT + GOB_SIZE_Y_SHIFT + GOB_SIZE_Z_SHIFT;

pub const SWIZZLE_X_BITS: u32 = 0b1_0010_1111;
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
            result |= m & m.wrapping_neg();
        }
        m &= m - 1;
        bit = bit.wrapping_add(bit);
    }
    result
}

const fn incrpdep(mask: u32, swizzled_incr: u32, value: u32) -> u32 {
    (value | !mask).wrapping_add(swizzled_incr) & mask
}

type UnitOffsets = [u32; GOB_SIZE_Y as usize * 4];

// Where each 16-byte unit of a GOB row lies within the GOB, by row (y & 7) and unit (x / 16 & 3).
// The 16 bytes of a unit are contiguous. A GOB's own offset is a multiple of GOB_SIZE, so the
// native tiling's swap of bits 5 and 6 only moves units within it.
fn gob_unit_offsets(native_tiling: bool) -> UnitOffsets {
    let mut offsets = [0; GOB_SIZE_Y as usize * 4];
    for row in 0..GOB_SIZE_Y {
        for unit in 0..4 {
            offsets[(row * 4 + unit) as usize] = native_gob_offset(
                pdep(SWIZZLE_X_BITS, unit * 16) | pdep(SWIZZLE_Y_BITS, row),
                native_tiling,
            );
        }
    }
    offsets
}

/// The copy of `size` bytes between the two sides that every loop below ends in.
#[inline(always)]
fn copy<const TO_LINEAR: bool>(
    output: &mut [u8],
    input: &[u8],
    swizzled_offset: u32,
    unswizzled_offset: u32,
    size: usize,
) {
    let (dst, src) = if TO_LINEAR {
        (swizzled_offset as usize, unswizzled_offset as usize)
    } else {
        (unswizzled_offset as usize, swizzled_offset as usize)
    };
    output[dst..dst + size].copy_from_slice(&input[src..src + size]);
}

fn swizzle_impl<const TO_LINEAR: bool, const BYTES_PER_PIXEL: u32>(
    output: &mut [u8],
    input: &[u8],
    width: u32,
    height: u32,
    depth: u32,
    block_height: u32,
    block_depth: u32,
    stride: u32,
    native_tiling: bool,
) {
    // The origin of the transformation can be configured here, leave it as zero as the current API
    // doesn't expose it.
    const ORIGIN_X: u32 = 0;
    const ORIGIN_Y: u32 = 0;
    const ORIGIN_Z: u32 = 0;

    // We can configure here a custom pitch
    // As it's not exposed 'width * BYTES_PER_PIXEL' will be the expected pitch.
    let pitch = width * BYTES_PER_PIXEL;

    let gobs_in_x = div_ceil_log2(stride, GOB_SIZE_X_SHIFT);
    let block_size = gobs_in_x << (GOB_SIZE_SHIFT + block_height + block_depth);
    let slice_size = div_ceil_log2(height, block_height + GOB_SIZE_Y_SHIFT) * block_size;

    let block_height_mask = (1u32 << block_height) - 1;
    let block_depth_mask = (1u32 << block_depth) - 1;
    let x_shift = GOB_SIZE_SHIFT + block_height + block_depth;

    if BYTES_PER_PIXEL == 16 {
        // 16-byte units (unswizzle_texture and swizzle_texture widen to them when a row allows it):
        // their offsets in a GOB come from a table instead of being computed one by one.
        let unit_offsets = gob_unit_offsets(native_tiling);
        let gobs_wide = div_ceil(width, 4);
        let total_linear =
            (depth as usize).saturating_mul(height as usize).saturating_mul(pitch as usize);
        let total_swizzled = (depth as usize)
            .saturating_sub(1)
            .checked_shr(block_depth)
            .unwrap_or(0)
            .saturating_add(1)
            .saturating_mul(slice_size as usize);
        if TO_LINEAR {
            // Swizzling, the writes go to the block linear side: walk it GOB by GOB, in address
            // order, so each 512-byte GOB is filled whole from 8 rows of 64 linear bytes. Row by
            // row, each step wrote 64 bytes to another GOB and a GOB took eight passes far apart.
            // (Unswizzling keeps the row order, which writes the linear side in order.)
            let gobs_high = div_ceil_log2(height, GOB_SIZE_Y_SHIFT);
            let block_gobs = 1u32 << block_height;
            let fast_unchecked =
                total_linear <= input.len() && total_swizzled <= output.len() && width > 0;
            let out_ptr = output.as_mut_ptr();
            let in_ptr = input.as_ptr();
            for slice in 0..depth {
                let offset_z = (slice >> block_depth) * slice_size
                    + ((slice & block_depth_mask) << (GOB_SIZE_SHIFT + block_height));
                let slice_linear = slice * pitch * height;
                let mut block_y = 0;
                while block_y * block_gobs < gobs_high {
                    let gob_rows = block_gobs.min(gobs_high - block_y * block_gobs);
                    for gob_x in 0..gobs_wide {
                        let units = (width - gob_x * 4).min(4);
                        let mut gob_offset = offset_z + block_y * block_size + (gob_x << x_shift);
                        if fast_unchecked && units == 4 {
                            for gob_y in 0..gob_rows {
                                let first_line = (block_y * block_gobs + gob_y) * GOB_SIZE_Y;
                                let lines = GOB_SIZE_Y.min(height - first_line);
                                for row in 0..lines {
                                    let r = row as usize * 4;
                                    let src =
                                        (slice_linear + (first_line + row) * pitch + gob_x * 64)
                                            as usize;
                                    let d0 = (gob_offset + unit_offsets[r]) as usize;
                                    let d1 = (gob_offset + unit_offsets[r + 1]) as usize;
                                    let d2 = (gob_offset + unit_offsets[r + 2]) as usize;
                                    let d3 = (gob_offset + unit_offsets[r + 3]) as usize;
                                    // SAFETY: `total_linear <= input.len()` and
                                    // `total_swizzled <= output.len()` were checked above, and
                                    // every unit offset lies within its 512-byte GOB.
                                    unsafe {
                                        std::ptr::copy_nonoverlapping(
                                            in_ptr.add(src),
                                            out_ptr.add(d0),
                                            16,
                                        );
                                        std::ptr::copy_nonoverlapping(
                                            in_ptr.add(src + 16),
                                            out_ptr.add(d1),
                                            16,
                                        );
                                        std::ptr::copy_nonoverlapping(
                                            in_ptr.add(src + 32),
                                            out_ptr.add(d2),
                                            16,
                                        );
                                        std::ptr::copy_nonoverlapping(
                                            in_ptr.add(src + 48),
                                            out_ptr.add(d3),
                                            16,
                                        );
                                    }
                                }
                                gob_offset += GOB_SIZE;
                            }
                            continue;
                        }
                        for gob_y in 0..gob_rows {
                            let first_line = (block_y * block_gobs + gob_y) * GOB_SIZE_Y;
                            let lines = GOB_SIZE_Y.min(height - first_line);
                            for row in 0..lines {
                                let row_offsets = &unit_offsets[row as usize * 4..][..4];
                                let src = slice_linear + (first_line + row) * pitch + gob_x * 64;
                                for unit in 0..units {
                                    copy::<true>(
                                        output,
                                        input,
                                        gob_offset + row_offsets[unit as usize],
                                        src + unit * 16,
                                        16,
                                    );
                                }
                            }
                            gob_offset += GOB_SIZE;
                        }
                    }
                    block_y += 1;
                }
            }
            return;
        }
        let fast_unchecked =
            total_linear <= output.len() && total_swizzled <= input.len() && width > 0;
        let out_ptr = output.as_mut_ptr();
        let in_ptr = input.as_ptr();
        for slice in 0..depth {
            let offset_z = (slice >> block_depth) * slice_size
                + ((slice & block_depth_mask) << (GOB_SIZE_SHIFT + block_height));
            for line in 0..height {
                let block_y = line >> GOB_SIZE_Y_SHIFT;
                let offset_y = (block_y >> block_height) * block_size
                    + ((block_y & block_height_mask) << GOB_SIZE_SHIFT);
                let r = (line & (GOB_SIZE_Y - 1)) as usize * 4;
                let row_offsets = &unit_offsets[r..r + 4];
                let row_linear = slice * pitch * height + line * pitch;
                if fast_unchecked {
                    let full_gobs = width >> 2;
                    let base_y = offset_z + offset_y;
                    let (o0, o1, o2, o3) =
                        (row_offsets[0], row_offsets[1], row_offsets[2], row_offsets[3]);
                    for gob_x in 0..full_gobs {
                        let gob_offset = base_y + (gob_x << x_shift);
                        let dst = (row_linear + gob_x * 64) as usize;
                        // SAFETY: `total_linear <= output.len()` and
                        // `total_swizzled <= input.len()` were checked above, and every unit
                        // offset lies within its 512-byte GOB.
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                in_ptr.add((gob_offset + o0) as usize),
                                out_ptr.add(dst),
                                16,
                            );
                            std::ptr::copy_nonoverlapping(
                                in_ptr.add((gob_offset + o1) as usize),
                                out_ptr.add(dst + 16),
                                16,
                            );
                            std::ptr::copy_nonoverlapping(
                                in_ptr.add((gob_offset + o2) as usize),
                                out_ptr.add(dst + 32),
                                16,
                            );
                            std::ptr::copy_nonoverlapping(
                                in_ptr.add((gob_offset + o3) as usize),
                                out_ptr.add(dst + 48),
                                16,
                            );
                        }
                    }
                    let tail_units = width & 3;
                    if tail_units != 0 {
                        let gob_offset = base_y + (full_gobs << x_shift);
                        for unit in 0..tail_units {
                            copy::<TO_LINEAR>(
                                output,
                                input,
                                gob_offset + row_offsets[unit as usize],
                                row_linear + (full_gobs * 4 + unit) * 16,
                                16,
                            );
                        }
                    }
                    continue;
                }
                for gob_x in 0..gobs_wide {
                    let gob_offset = offset_z + offset_y + (gob_x << x_shift);
                    let units = (width - gob_x * 4).min(4);
                    for unit in 0..units {
                        let swizzled_offset = gob_offset + row_offsets[unit as usize];
                        let unswizzled_offset = row_linear + (gob_x * 4 + unit) * 16;
                        copy::<TO_LINEAR>(output, input, swizzled_offset, unswizzled_offset, 16);
                    }
                }
            }
        }
        return;
    }

    let swizzled_incr = pdep(SWIZZLE_X_BITS, BYTES_PER_PIXEL);
    for slice in 0..depth {
        let z = slice + ORIGIN_Z;
        let offset_z = (z >> block_depth) * slice_size
            + ((z & block_depth_mask) << (GOB_SIZE_SHIFT + block_height));
        for line in 0..height {
            let y = line + ORIGIN_Y;
            let swizzled_y = pdep(SWIZZLE_Y_BITS, y);

            let block_y = y >> GOB_SIZE_Y_SHIFT;
            let offset_y = (block_y >> block_height) * block_size
                + ((block_y & block_height_mask) << GOB_SIZE_SHIFT);

            let mut swizzled_x = pdep(SWIZZLE_X_BITS, ORIGIN_X * BYTES_PER_PIXEL);
            for column in 0..width {
                let x = (column + ORIGIN_X) * BYTES_PER_PIXEL;
                let offset_x = (x >> GOB_SIZE_X_SHIFT) << x_shift;

                let base_swizzled_offset = offset_z + offset_y + offset_x;
                let swizzled_offset = native_gob_offset(
                    base_swizzled_offset + (swizzled_x | swizzled_y),
                    native_tiling,
                );

                let unswizzled_offset =
                    slice * pitch * height + line * pitch + column * BYTES_PER_PIXEL;

                copy::<TO_LINEAR>(
                    output,
                    input,
                    swizzled_offset,
                    unswizzled_offset,
                    BYTES_PER_PIXEL as usize,
                );
                swizzled_x = incrpdep(SWIZZLE_X_BITS, swizzled_incr, swizzled_x);
            }
        }
    }
}

fn swizzle_subrect_impl<const TO_LINEAR: bool, const BYTES_PER_PIXEL: u32>(
    output: &mut [u8],
    input: &[u8],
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
    // The origin of the transformation can be configured here, leave it as zero as the current API
    // doesn't expose it.
    const ORIGIN_Z: u32 = 0;

    // We can configure here a custom pitch
    // As it's not exposed 'width * BYTES_PER_PIXEL' will be the expected pitch.
    let pitch = pitch_linear;
    let stride = align_up_log2(width * BYTES_PER_PIXEL, GOB_SIZE_X_SHIFT as usize);

    let gobs_in_x = div_ceil_log2(stride, GOB_SIZE_X_SHIFT);
    let block_size = gobs_in_x << (GOB_SIZE_SHIFT + block_height + block_depth);
    let slice_size = div_ceil_log2(height, block_height + GOB_SIZE_Y_SHIFT) * block_size;

    let block_height_mask = (1u32 << block_height) - 1;
    let block_depth_mask = (1u32 << block_depth) - 1;
    let x_shift = GOB_SIZE_SHIFT + block_height + block_depth;

    let mut unprocessed_lines = num_lines;
    let extent_y = num_lines.min(height.wrapping_sub(origin_y));
    // Power of two pixels never straddle a 16-byte unit: copy each row in runs of whole units
    // (and the partial ones at its ends) from the unit table.
    let unit_runs = BYTES_PER_PIXEL.is_power_of_two();
    let unit_offsets = gob_unit_offsets(native_tiling);
    let swizzled_incr = pdep(SWIZZLE_X_BITS, BYTES_PER_PIXEL);

    for slice in 0..depth {
        let z = slice + ORIGIN_Z;
        let offset_z = (z >> block_depth) * slice_size
            + ((z & block_depth_mask) << (GOB_SIZE_SHIFT + block_height));
        let lines_in_y = unprocessed_lines.min(extent_y);
        for line in 0..lines_in_y {
            let y = line + origin_y;
            let swizzled_y = pdep(SWIZZLE_Y_BITS, y);

            let block_y = y >> GOB_SIZE_Y_SHIFT;
            let offset_y = (block_y >> block_height) * block_size
                + ((block_y & block_height_mask) << GOB_SIZE_SHIFT);

            if unit_runs {
                let row_offsets = &unit_offsets[(y & (GOB_SIZE_Y - 1)) as usize * 4..][..4];
                let x_begin = origin_x * BYTES_PER_PIXEL;
                let x_end = (origin_x + extent_x) * BYTES_PER_PIXEL;
                let row_linear = slice * pitch * height + line * pitch;
                let mut x = x_begin;
                while x < x_end {
                    let run = (16 - (x & 15)).min(x_end - x);
                    let swizzled_offset = offset_z
                        + offset_y
                        + ((x >> GOB_SIZE_X_SHIFT) << x_shift)
                        + row_offsets[((x >> 4) & 3) as usize]
                        + (x & 15);
                    let unswizzled_offset = row_linear + (x - x_begin);
                    copy::<TO_LINEAR>(
                        output,
                        input,
                        swizzled_offset,
                        unswizzled_offset,
                        run as usize,
                    );
                    x += run;
                }
                continue;
            }

            let mut swizzled_x = pdep(SWIZZLE_X_BITS, origin_x * BYTES_PER_PIXEL);
            for column in 0..extent_x {
                let x = (column + origin_x) * BYTES_PER_PIXEL;
                let offset_x = (x >> GOB_SIZE_X_SHIFT) << x_shift;

                let base_swizzled_offset = offset_z + offset_y + offset_x;
                let swizzled_offset = native_gob_offset(
                    base_swizzled_offset + (swizzled_x | swizzled_y),
                    native_tiling,
                );

                let unswizzled_offset =
                    slice * pitch * height + line * pitch + column * BYTES_PER_PIXEL;

                copy::<TO_LINEAR>(
                    output,
                    input,
                    swizzled_offset,
                    unswizzled_offset,
                    BYTES_PER_PIXEL as usize,
                );
                swizzled_x = incrpdep(SWIZZLE_X_BITS, swizzled_incr, swizzled_x);
            }
        }
        unprocessed_lines -= lines_in_y;
        if unprocessed_lines == 0 {
            return;
        }
    }
}

macro_rules! bpp_case {
    ($function:ident, $to_linear:expr, $bytes_per_pixel:expr, ($($argument:expr),*)) => {
        match $bytes_per_pixel {
            1 => $function::<$to_linear, 1>($($argument),*),
            2 => $function::<$to_linear, 2>($($argument),*),
            3 => $function::<$to_linear, 3>($($argument),*),
            4 => $function::<$to_linear, 4>($($argument),*),
            6 => $function::<$to_linear, 6>($($argument),*),
            8 => $function::<$to_linear, 8>($($argument),*),
            12 => $function::<$to_linear, 12>($($argument),*),
            16 => $function::<$to_linear, 16>($($argument),*),
            _ => debug_assert!(false, "Invalid bytes_per_pixel={}", $bytes_per_pixel),
        }
    };
}

/// Unswizzles a block linear texture into linear memory.
pub fn unswizzle_texture(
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
    let stride = align_up_log2(width, stride_alignment as usize) * bytes_per_pixel;
    let new_bpp = (width * bytes_per_pixel).trailing_zeros().min(4);
    let width = (width * bytes_per_pixel) >> new_bpp;
    let bytes_per_pixel = 1u32 << new_bpp;
    bpp_case!(
        swizzle_impl,
        false,
        bytes_per_pixel,
        (output, input, width, height, depth, block_height, block_depth, stride, native_tiling)
    );
}

/// Swizzles linear memory into a block linear texture.
pub fn swizzle_texture(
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
    let stride = align_up_log2(width, stride_alignment as usize) * bytes_per_pixel;
    let new_bpp = (width * bytes_per_pixel).trailing_zeros().min(4);
    let width = (width * bytes_per_pixel) >> new_bpp;
    let bytes_per_pixel = 1u32 << new_bpp;
    bpp_case!(
        swizzle_impl,
        true,
        bytes_per_pixel,
        (output, input, width, height, depth, block_height, block_depth, stride, native_tiling)
    );
}

/// Copies an untiled subrectangle into a tiled surface.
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
    bpp_case!(
        swizzle_subrect_impl,
        true,
        bytes_per_pixel,
        (
            output,
            input,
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
            native_tiling
        )
    );
}

/// Copies a tiled subrectangle into a linear surface.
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
    bpp_case!(
        swizzle_subrect_impl,
        false,
        bytes_per_pixel,
        (
            output,
            input,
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
            native_tiling
        )
    );
}

/// This function calculates the correct size of a texture depending if it's tiled or not.
pub const fn calculate_size(
    tiled: bool,
    bytes_per_pixel: u32,
    width: u32,
    height: u32,
    depth: u32,
    block_height: u32,
    block_depth: u32,
) -> usize {
    if tiled {
        let aligned_width =
            align_up_log2(width.wrapping_mul(bytes_per_pixel), GOB_SIZE_X_SHIFT as usize);
        let aligned_height = align_up_log2(height, (GOB_SIZE_Y_SHIFT + block_height) as usize);
        let aligned_depth = align_up_log2(depth, (GOB_SIZE_Z_SHIFT + block_depth) as usize);
        aligned_width.wrapping_mul(aligned_height).wrapping_mul(aligned_depth) as usize
    } else {
        width.wrapping_mul(height).wrapping_mul(depth).wrapping_mul(bytes_per_pixel) as usize
    }
}

/// Obtains the offset of the gob for positions 'dst_x' & 'dst_y'
pub const fn get_gob_offset(
    width: u32,
    _height: u32,
    dst_x: u32,
    dst_y: u32,
    block_height: u32,
    bytes_per_pixel: u32,
) -> u64 {
    let gobs_in_block = 1u32 << block_height;
    let y_blocks = GOB_SIZE_Y << block_height;
    let x_per_gob = GOB_SIZE_X / bytes_per_pixel;
    let x_blocks = div_ceil(width, x_per_gob);
    let block_size = GOB_SIZE * gobs_in_block;
    let stride = block_size * x_blocks;
    let base = (dst_y / y_blocks) * stride + (dst_x / x_per_gob) * block_size;
    let relative_y = dst_y % y_blocks;
    (base + (relative_y / GOB_SIZE_Y) * GOB_SIZE) as u64
}
