//! `video_core/engines/sw_blitter/blitter` (.h,.cpp) (upstream reference): a copy of the 2D class in guest memory, for when the renderer
//! does not do it.
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Left out: `ReleaseLargeBuffers` and the kept buffers (blitter.cpp:176-203), as a buffer lives as long as its copy here.

pub(crate) mod converter;

use self::converter::{Converter, bytes_per_pixel};
use crate::cache_types::CacheType;
use crate::engines::fermi_2d::{Config, Filter, MemoryLayout, Surface};
use crate::gpu::Context;
use crate::log;
use crate::memory_manager::{GPUVAddr, Order};
use crate::textures::decoders::{calculate_size, swizzle_subrect, unswizzle_subrect};

const IR_COMPONENTS: usize = 4;
/// `GOB_SIZE_X_SHIFT` and `GOB_SIZE_Y_SHIFT`.
const GOB_SIZE_X_SHIFT: u32 = 6;
const GOB_SIZE_Y_SHIFT: u32 = 3;

fn step(from: u32, to: u32) -> u64 {
    ((f64::from(from) / f64::from(to)) * (1u64 << 32) as f64).round() as u64
}

/// `NearestNeighbor` and `NearestNeighborFast`: `size` values for a pixel. A pixel outside of the input stays as it is.
fn nearest_neighbor<T: Copy>(
    input: &[T],
    output: &mut [T],
    (src_width, src_height): (u32, u32),
    (dst_width, dst_height): (u32, u32),
    size: usize,
) {
    let dx_du = step(src_width, dst_width);
    let dy_dv = step(src_height, dst_height);
    let mut src_y = 0u64;
    for y in 0..dst_height as usize {
        let mut src_x = 0u64;
        for x in 0..dst_width as usize {
            let read_from = ((src_y * u64::from(src_width) + src_x) >> 32) as usize * size;
            let write_to = (y * dst_width as usize + x) * size;
            if let Some(pixel) = input.get(read_from..read_from + size) {
                output[write_to..write_to + size].copy_from_slice(pixel);
            }
            src_x += dx_du;
        }
        src_y += dy_dv;
    }
}

fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + t * (b - a)
}

/// `Bilinear`. The place it reads from is shifted by 32 as in the upstream reference, although the coordinates are whole pixels here.
fn bilinear(
    input: &[f32],
    output: &mut [f32],
    (src_width, src_height): (usize, usize),
    (dst_width, dst_height): (usize, usize),
) {
    let ratio = |from: usize, to: usize| {
        if to > 1 { from.wrapping_sub(1) as f32 / (to - 1) as f32 } else { 0.0 }
    };
    let dx_du = ratio(src_width, dst_width);
    let dy_dv = ratio(src_height, dst_height);
    let read_src = |x: f32, y: f32| {
        let read_from = ((x as usize * src_width + y as usize) >> 32) * IR_COMPONENTS;
        &input[read_from..read_from + IR_COMPONENTS]
    };
    for y in 0..dst_height {
        for x in 0..dst_width {
            let (at_x, at_y) = (x as f32 * dx_du, y as f32 * dy_dv);
            let (x_low, y_low) = (at_x.floor(), at_y.floor());
            let (x_high, y_high) = (at_x.ceil(), at_y.ceil());
            let (weight_x, weight_y) = (at_x - x_low, at_y - y_low);
            let (x0_y0, x1_y0) = (read_src(x_low, y_low), read_src(x_high, y_low));
            let (x0_y1, x1_y1) = (read_src(x_low, y_high), read_src(x_high, y_high));
            let write_to = (y * dst_width + x) * IR_COMPONENTS;
            for i in 0..IR_COMPONENTS {
                let a = lerp(x0_y0[i], x1_y0[i], weight_x);
                let b = lerp(x0_y1[i], x1_y1[i], weight_x);
                output[write_to + i] = lerp(a, b, weight_y);
            }
        }
    }
}

/// `ProcessPitchLinear`: lines between a surface with a pitch and one without a gap. Lines that are not in both are left out.
fn process_pitch_linear(
    unpack: bool,
    input: &[u8],
    output: &mut [u8],
    (extent_x, extent_y): (u32, u32),
    pitch: u32,
    (x0, y0): (u32, u32),
    bpp: u32,
) {
    let base_offset = x0 as usize * bpp as usize;
    let copy_size = extent_x as usize * bpp as usize;
    for y in 0..extent_y as usize {
        let first_offset = (y + y0 as usize) * pitch as usize + base_offset;
        let second_offset = y * copy_size;
        let (write_to, read_from) =
            if unpack { (first_offset, second_offset) } else { (second_offset, first_offset) };
        let from = input.get(read_from..read_from + copy_size);
        let to = output.get_mut(write_to..write_to + copy_size);
        let (Some(from), Some(to)) = (from, to) else { break };
        to.copy_from_slice(from);
    }
}

/// `SubSurface`: a part of a surface.
#[derive(Clone, Copy)]
struct SubSurface {
    /// From the surface's address.
    offset: u64,
    /// Bytes.
    size: usize,
    /// Lines the part has.
    height: u32,
    /// The blit's first line in it.
    origin_y: u32,
}

/// `CoveredRows`: the part of a surface a blit covers, the rows of blocks (block linear) or the lines (pitch) from its first
/// line to its last.
fn covered_rows(
    surface: &Surface,
    bytes_per_pixel: u32,
    (x0, y0): (i32, i32),
    (extent_x, extent_y): (u32, u32),
    surface_size: usize,
) -> SubSurface {
    let height = surface.height;
    let whole = SubSurface { offset: 0, size: surface_size, height, origin_y: y0.cast_unsigned() };
    if x0 < 0 || y0 < 0 || extent_y == 0 {
        return whole;
    }
    let first_line = u64::from(y0.cast_unsigned());
    let part = if surface.linear == MemoryLayout::BlockLinear {
        if surface.depth != 1 {
            return whole;
        }
        let lines_shift = GOB_SIZE_Y_SHIFT + surface.block_height();
        let width = u64::from(surface.width.wrapping_mul(bytes_per_pixel));
        let row_size =
            width.next_multiple_of(1 << GOB_SIZE_X_SHIFT) << (lines_shift + surface.block_depth());
        let first_row = first_line >> lines_shift;
        let rows = ((first_line + u64::from(extent_y) - 1) >> lines_shift) - first_row + 1;
        SubSurface {
            offset: first_row * row_size,
            size: (rows * row_size) as usize,
            height: (rows << lines_shift) as u32,
            origin_y: (first_line - (first_row << lines_shift)) as u32,
        }
    } else {
        let end_of_line =
            (u64::from(x0.cast_unsigned()) + u64::from(extent_x)) * u64::from(bytes_per_pixel);
        let size = u64::from(extent_y - 1) * u64::from(surface.pitch) + end_of_line;
        SubSurface {
            offset: first_line * u64::from(surface.pitch),
            size: size as usize,
            height: extent_y,
            origin_y: 0,
        }
    };
    if part.offset + part.size as u64 <= surface_size as u64 { part } else { whole }
}

fn get_surface_size(surface: &Surface, bytes_per_pixel: u32) -> usize {
    if surface.linear == MemoryLayout::BlockLinear {
        return calculate_size(
            true,
            bytes_per_pixel,
            surface.width,
            surface.height,
            surface.depth,
            surface.block_height(),
            surface.block_depth(),
        );
    }
    surface.pitch.wrapping_mul(surface.height) as usize
}

impl Context<'_> {
    /// `SoftwareBlitEngine::Blit`. Gives the range that is in the native order now, if any. `None` when nothing was copied.
    pub(crate) fn software_blit(
        &mut self,
        src: &Surface,
        dst: &Surface,
        config: &Config,
    ) -> Option<Option<(GPUVAddr, usize)>> {
        const WHO: &str = "a copy of the 2D engine";
        let extent = |from: i32, to: i32| to.wrapping_sub(from).cast_unsigned();
        let src_extent =
            (extent(config.src_x0, config.src_x1), extent(config.src_y0, config.src_y1));
        let dst_extent =
            (extent(config.dst_x0, config.dst_x1), extent(config.dst_y0, config.dst_y1));
        // Both sizes below drive the row arithmetic of this copy. Guessing a size for a format that is not known would make it
        // write past the end, so such a copy is refused.
        let (Some(src_bytes_per_pixel), Some(dst_bytes_per_pixel)) =
            (bytes_per_pixel(src.format), bytes_per_pixel(dst.format))
        else {
            log::error(format_args!(
                "a copy between the formats {:#x} and {:#x}, of which one is not known, is left out",
                src.format.0, dst.format.0
            ));
            return None;
        };
        // A mirrored copy has a negative extent. the reference sizes wrap there and its copy reads outside of its buffers.
        if [src_extent.0, src_extent.1, dst_extent.0, dst_extent.1]
            .iter()
            .any(|&v| v > i32::MAX as u32)
        {
            log::error(format_args!(
                "a mirrored copy of the 2D engine in guest memory is left out"
            ));
            return None;
        }
        let src_size = get_surface_size(src, src_bytes_per_pixel);
        let src_origin = (config.src_x0, config.src_y0);
        let src_part = covered_rows(src, src_bytes_per_pixel, src_origin, src_extent, src_size);
        let mut tmp_buffer = vec![0; src_part.size];
        let src_address = src.address() + src_part.offset;
        self.read_block(src_address, &mut tmp_buffer, CacheType::ALL);

        let pixels = |extent: (u32, u32)| extent.0 as usize * extent.1 as usize;
        let mut src_buffer = vec![0; pixels(src_extent) * src_bytes_per_pixel as usize];
        let src_x0 = config.src_x0.cast_unsigned();
        if src.linear == MemoryLayout::BlockLinear {
            unswizzle_subrect(
                &mut src_buffer,
                &tmp_buffer,
                src_bytes_per_pixel,
                src.width,
                src_part.height,
                src.depth,
                src_x0,
                src_part.origin_y,
                src_extent.0,
                src_extent.1,
                src.block_height(),
                src.block_depth(),
                src_extent.0 * src_bytes_per_pixel,
                true,
            );
        } else {
            process_pitch_linear(
                false,
                &tmp_buffer,
                &mut src_buffer,
                src_extent,
                src.pitch,
                (src_x0, src_part.origin_y),
                src_bytes_per_pixel,
            );
        }

        // Conversion Phase
        let no_passthrough = src.format != dst.format || src_extent != dst_extent;
        let dst_buffer = if no_passthrough {
            let mut dst_buffer = vec![0; pixels(dst_extent) * dst_bytes_per_pixel as usize];
            if src.format != dst.format || config.filter == Filter::Bilinear {
                let mut intermediate_src = vec![0.0; pixels(src_extent) * IR_COMPONENTS];
                let mut intermediate_dst = vec![0.0; pixels(dst_extent) * IR_COMPONENTS];
                Converter::of(src.format).convert_to(&src_buffer, &mut intermediate_src);
                if config.filter == Filter::Bilinear {
                    let whole = |extent: (u32, u32)| (extent.0 as usize, extent.1 as usize);
                    if !intermediate_src.is_empty() {
                        bilinear(
                            &intermediate_src,
                            &mut intermediate_dst,
                            whole(src_extent),
                            whole(dst_extent),
                        );
                    }
                } else {
                    nearest_neighbor(
                        &intermediate_src,
                        &mut intermediate_dst,
                        src_extent,
                        dst_extent,
                        IR_COMPONENTS,
                    );
                }
                Converter::of(dst.format).convert_from(&intermediate_dst, &mut dst_buffer);
            } else {
                nearest_neighbor(
                    &src_buffer,
                    &mut dst_buffer,
                    src_extent,
                    dst_extent,
                    dst_bytes_per_pixel as usize,
                );
            }
            dst_buffer
        } else {
            src_buffer
        };

        let dst_size = get_surface_size(dst, dst_bytes_per_pixel);
        let dst_origin = (config.dst_x0, config.dst_y0);
        let dst_part = covered_rows(dst, dst_bytes_per_pixel, dst_origin, dst_extent, dst_size);
        let dst_address = dst.address() + dst_part.offset;
        let mut tmp_buffer = vec![0; dst_part.size];
        self.read_block(dst_address, &mut tmp_buffer, CacheType::ALL);
        let dst_x0 = config.dst_x0.cast_unsigned();
        if dst.linear == MemoryLayout::BlockLinear {
            swizzle_subrect(
                &mut tmp_buffer,
                &dst_buffer,
                dst_bytes_per_pixel,
                dst.width,
                dst_part.height,
                dst.depth,
                dst_x0,
                dst_part.origin_y,
                dst_extent.0,
                dst_extent.1,
                dst.block_height(),
                dst.block_depth(),
                dst_extent.0 * dst_bytes_per_pixel,
                true,
            );
        } else {
            process_pitch_linear(
                true,
                &dst_buffer,
                &mut tmp_buffer,
                dst_extent,
                dst.pitch,
                (dst_x0, dst_part.origin_y),
                dst_bytes_per_pixel,
            );
        }
        self.write_block(dst_address, &tmp_buffer, Order::Copy, WHO);

        let is_native = dst.linear == MemoryLayout::BlockLinear
            && dst.depth == 1
            && src_extent.0 > 0
            && src_extent.1 > 0
            && dst_extent.0 > 0
            && dst_extent.1 > 0
            && config.dst_x0 == 0
            && dst_extent.0 == dst.width
            && dst_part.origin_y == 0
            && (dst_extent.1 == dst_part.height
                || (config.dst_y0 == 0 && dst_extent.1 == dst.height));
        Some(is_native.then_some((dst_address, dst_part.size)))
    }
}
