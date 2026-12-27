//! The fast draw's part of `video_core/engines/maxwell_3d.cpp` (upstream reference) (359-565, 1574-1590, 1765-1796): which registers
//! and methods end the reuse of the draw before (`crate::nx2_fast_draw`).
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-License-Identifier: GPL-2.0-or-later

use std::mem::{offset_of, size_of};
use std::sync::LazyLock;

use super::{
    BlendPerTarget, CONST_BUFFER_DATA, CONST_BUFFER_DATA_END, DrawManager, MAX_SHADER_PROGRAM,
    NUM_REGS, NUM_RENDER_TARGETS, NUM_VERTEX_ARRAYS, NUM_VERTEX_ATTRIBUTES, NUM_VIEWPORTS,
    Pipeline, RENDER_ENABLE_MODE, REPORT_SEMAPHORE_QUERY, Regs, SamplerBinding, VertexStream,
    VertexStreamLimit, ViewportTransform, bind_group, reg_index,
};
use crate::gpu::Context;
use crate::memory_manager::{DAddr, GPUVAddr, MemoryManager};
use crate::nx2_fast_draw::{self, DynamicStateBit as Bit, Reason, SpansMemory};

/// `MAXWELL3D_REG_INDEX`.
macro_rules! reg {
    ($($field:tt)+) => {
        offset_of!(Regs, $($field)+) / 4
    };
}

/// How many words a field has.
const fn words_of<T>(_: fn(&Regs) -> &T) -> usize {
    size_of::<T>() / 4
}

/// `kFastDrawParamTable`: registers that only parameterize the next draw, the next constant buffer bind or the buffers a
/// delta draw binds again, or that `process_method_call` handles, so writing them doesn't end draw reuse.
static FAST_DRAW_PARAM_TABLE: LazyLock<Box<[u8; NUM_REGS]>> =
    LazyLock::new(make_fast_draw_param_table);

/// `MakeFastDrawParamTable`.
fn make_fast_draw_param_table() -> Box<[u8; NUM_REGS]> {
    let mut table = Box::new([0; NUM_REGS]);
    let mut mark = |begin: usize, count: usize, bit: u8| {
        table[begin..begin + count].iter_mut().for_each(|bits| *bits |= bit);
    };

    for m in 0..NUM_REGS {
        if DrawManager::is_instance_loop_method(m)
            || is_fast_draw_delta_method(m)
            || is_fast_draw_query_method(m)
        {
            mark(m, 1, Bit::ALWAYS);
        }
    }
    for m in [
        reg!(const_buffer.size),
        reg!(const_buffer.address_high),
        reg!(const_buffer.address_low),
        reg!(const_buffer.offset),
        reg!(global_base_vertex_index),
        reg!(global_base_instance_index),
        reg!(vertex_id_base),
        reg!(index_buffer.start_addr_high),
        reg!(index_buffer.start_addr_low),
        reg!(index_buffer.limit_addr_high),
        reg!(index_buffer.limit_addr_low),
        reg!(index_buffer.format),
        reg!(inline_draw.mode),
        reg!(inline_draw.instance_count),
        reg!(inline_draw.index_first),
        reg!(inline_draw.index_count),
        reg!(inline_draw.vertex_first),
        reg!(inline_draw.vertex_count),
    ] {
        mark(m, 1, Bit::ALWAYS);
    }
    // MME DMA address/RAM/triggers (macro_engine.rs only; flushes break on their own).
    mark(0x154, 9, Bit::ALWAYS);
    // Unread registers that never affect pipeline keys or draw state.
    mark(reg!(const_color_rendering), words_of(|regs| &regs.const_color_rendering), Bit::ALWAYS);
    for i in 0..MAX_SHADER_PROGRAM {
        let base = reg!(pipelines) + i * (size_of::<Pipeline>() / 4);
        let reserved = offset_of!(Pipeline, reserved) / 4;
        mark(base + offset_of!(Pipeline, reserved_a) / 4, 1, Bit::ALWAYS);
        mark(base + offset_of!(Pipeline, register_count) / 4, 1, Bit::ALWAYS);
        mark(base + offset_of!(Pipeline, binding_group) / 4, 1, Bit::ALWAYS);
        mark(base + reserved + 2, 2, Bit::ALWAYS);
    }

    // Vertex buffers (address/size/limit always; stride/enable/divisor when dynamic).
    for i in 0..NUM_VERTEX_ARRAYS {
        let base = reg!(vertex_streams) + i * (size_of::<VertexStream>() / 4);
        mark(base + 1, 2, Bit::ALWAYS);
        mark(base, 1, Bit::VERTEX_STREAMS);
        mark(base + 3, 1, Bit::VERTEX_STREAMS);
    }
    // SET_VERTEX_STREAM_SIZE_A/B (`NativeVertexStreamSize`)
    mark(0x600 / 4, NUM_VERTEX_ARRAYS * 2, Bit::ALWAYS);
    mark(
        reg!(vertex_stream_limits),
        NUM_VERTEX_ARRAYS * (size_of::<VertexStreamLimit>() / 4),
        Bit::ALWAYS,
    );
    mark(reg!(vertex_attrib_format), NUM_VERTEX_ATTRIBUTES, Bit::VERTEX_INPUT);

    // Core Vulkan dynamic states (never in FixedPipelineState; updated in UpdateDynamicStates).
    mark(reg!(viewports), words_of(|regs| &regs.viewports), Bit::CORE);
    for i in 0..NUM_VIEWPORTS {
        // Words 0..5 are scale/translate; word 6 (swizzle) is in FixedPipelineState.
        mark(reg!(viewport_transform) + i * (size_of::<ViewportTransform>() / 4), 6, Bit::CORE);
    }
    mark(reg!(scissor_test), words_of(|regs| &regs.scissor_test), Bit::CORE);
    mark(reg!(blend_color), words_of(|regs| &regs.blend_color), Bit::CORE);
    for m in [
        reg!(viewport_scale_offset_enabled),
        reg!(depth_bias),
        reg!(depth_bias_clamp),
        reg!(slope_scale_depth_bias),
        reg!(stencil_front_ref),
        reg!(stencil_front_mask),
        reg!(stencil_front_func_mask),
        reg!(stencil_back_ref),
        reg!(stencil_back_mask),
        reg!(stencil_back_func_mask),
        reg!(line_width_smooth),
        reg!(line_width_aliased),
    ] {
        mark(m, 1, Bit::CORE);
    }

    // VK_EXT_extended_dynamic_state (DynamicState::Refresh skipped when supported).
    mark(reg!(stencil_front_op), words_of(|regs| &regs.stencil_front_op), Bit::EXT1);
    mark(reg!(stencil_back_op), words_of(|regs| &regs.stencil_back_op), Bit::EXT1);
    for m in [
        reg!(gl_cull_face),
        reg!(gl_cull_test_enabled),
        reg!(gl_front_face),
        reg!(depth_test_enable),
        reg!(depth_write_enabled),
        reg!(depth_test_func),
        reg!(depth_bounds_enable),
        reg!(stencil_enable),
        reg!(stencil_two_side_enable),
    ] {
        mark(m, 1, Bit::EXT1);
    }

    // VK_EXT_extended_dynamic_state2 (Refresh2 skipped when supported).
    for m in [
        reg!(rasterize_enable),
        reg!(primitive_restart.enabled),
        reg!(polygon_offset_point_enable),
        reg!(polygon_offset_line_enable),
        reg!(polygon_offset_fill_enable),
    ] {
        mark(m, 1, Bit::EXT2);
    }

    // VK_EXT_extended_dynamic_state3 blending (dual-source blend checked in take_reusable_draw).
    mark(reg!(color_mask), words_of(|regs| &regs.color_mask), Bit::EXT3_BLEND);
    mark(reg!(blend), words_of(|regs| &regs.blend), Bit::EXT3_BLEND);
    mark(
        reg!(blend_per_target),
        NUM_RENDER_TARGETS * (size_of::<BlendPerTarget>() / 4),
        Bit::EXT3_BLEND,
    );
    mark(reg!(color_mask_common), 1, Bit::EXT3_BLEND);
    mark(reg!(blend_per_target_enabled), 1, Bit::EXT3_BLEND);

    table
}

/// `IsFastDrawParameter`.
pub(crate) fn is_fast_draw_parameter(method: usize) -> bool {
    FAST_DRAW_PARAM_TABLE
        .get(method)
        .is_some_and(|bits| bits & nx2_fast_draw::dynamic_state_mask() != 0)
}

/// `IsFastDrawQueryMethod`: counter resets and the render enable mode, query state every draw applies itself.
pub(super) const fn is_fast_draw_query_method(method: usize) -> bool {
    const REPORT_BEGIN: usize = reg_index::REPORT_SEMAPHORE;
    // Neither is in what a delta draw keeps: the draw manager asks should_execute for every draw,
    // every draw resumes the counters and host conditional rendering (notify_segment,
    // counter_enable), and a resolve that leaves the render pass ends the delta chain there.
    matches!(
        method,
        REPORT_BEGIN..=REPORT_SEMAPHORE_QUERY | reg_index::CLEAR_REPORT_VALUE | RENDER_ENABLE_MODE
    )
}

/// `IsFastDrawDeltaMethod`: methods fast draw records as light changes (constant buffer data and binds).
pub(super) const fn is_fast_draw_delta_method(method: usize) -> bool {
    matches!(method, CONST_BUFFER_DATA..=CONST_BUFFER_DATA_END) || bind_group(method).is_some()
}

/// Texture and sampler headers are read when image views are resolved, which delta draws skip.
const FAST_DRAW_HEADER_SIZE: u64 = 0x20;

/// `FastDrawHeadersSize`.
pub(super) fn fast_draw_headers_size(regs: &Regs) -> u64 {
    (u64::from(regs.tex_header.limit) + 1) * FAST_DRAW_HEADER_SIZE
}

/// `FastDrawSamplersSize`: as `synchronize_descriptors` of the texture cache sizes the sampler table.
pub(super) fn fast_draw_samplers_size(regs: &Regs) -> u64 {
    let limit = match regs.sampler_binding {
        SamplerBinding::ViaHeaderBinding => regs.tex_header.limit,
        _ => regs.tex_sampler.limit,
    };
    (u64::from(limit) + 1) * FAST_DRAW_HEADER_SIZE
}

/// The channel's memory manager, with what tells its mappings from others.
pub(super) struct ChannelMemory<'a>(pub MemoryManager<'a>, pub (usize, u64));

impl SpansMemory for ChannelMemory<'_> {
    fn mappings(&self) -> (usize, u64) {
        self.1
    }

    fn get_submapped_device_range(&self, address: GPUVAddr, size: usize) -> Vec<(DAddr, usize)> {
        self.0.get_submapped_device_range(address, size)
    }
}

impl Context<'_> {
    /// `NoteFastDrawConstantData`.
    pub(super) fn note_fast_draw_constant_data(&mut self, begin: GPUVAddr, end: GPUVAddr) {
        // Nothing else reuses draws.
        if !self.shared.renderer.is_rasterizer() {
            return;
        }
        let break_at_headers = || {
            nx2_fast_draw::break_(Reason::TextureHeaders, 0);
            nx2_fast_draw::with_delta(|delta| delta.no_uniform_keeps = true);
        };
        let map_serial = self.map_serial();
        let maxwell_3d = &mut self.channel.engines.maxwell_3d;
        let regs = &maxwell_3d.regs;
        let (tic, tic_size) = (regs.tex_header.address(), fast_draw_headers_size(regs));
        let (tsc, tsc_size) = (regs.tex_sampler.address(), fast_draw_samplers_size(regs));
        if (begin < tic + tic_size && tic < end) || (begin < tsc + tsc_size && tsc < end) {
            return break_at_headers();
        }
        nx2_fast_draw::note_constant_data(begin, end);
        // The same device memory can be mapped at other GPU addresses: compare where it lands.
        let space = self.shared.spaces.get(&self.channel.space);
        let memory = MemoryManager { space, memory: &self.shared.memory };
        let memory = ChannelMemory(memory, (self.channel.space as usize, map_serial));
        let headers = &mut maxwell_3d.fast_draw_header_spans;
        let samplers = &mut maxwell_3d.fast_draw_sampler_spans;
        headers.update(&memory, tic, tic_size);
        samplers.update(&memory, tsc, tsc_size);
        /// The smallest GPU page
        const PAGE_SIZE: u64 = 0x1000;
        let mut page = begin;
        while page < end {
            let page_end = end.min((page & !(PAGE_SIZE - 1)) + PAGE_SIZE);
            let gpu_page = page & !(PAGE_SIZE - 1);
            let slot = ((gpu_page >> 12) & 3) as usize;
            let cached = self.channel.query_page_cache[slot];
            let device_page = if cached.0 == gpu_page && cached.1 == map_serial {
                (cached.2 != !0).then_some(cached.2)
            } else {
                let d = memory.0.gpu_to_cpu_address(gpu_page).map(|a| a & !(PAGE_SIZE - 1));
                self.channel.query_page_cache[slot] = (gpu_page, map_serial, d.unwrap_or(!0));
                d
            };
            if let Some(dev_page) = device_page {
                let device = dev_page + (page & (PAGE_SIZE - 1));
                let device_end = device + (page_end - page);
                if headers.intersects(device, device_end) || samplers.intersects(device, device_end)
                {
                    return break_at_headers();
                }
                nx2_fast_draw::note_device_data(device, device_end);
            }
            page = page_end;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registers_of_the_pipeline_key_end_the_reuse_of_draws() {
        let table = make_fast_draw_param_table();
        assert_eq!(table[reg!(color_mask)], Bit::EXT3_BLEND);
        assert_eq!(table[reg!(blend.enable)], Bit::EXT3_BLEND);
        assert_eq!(table[reg!(viewport_transform)], Bit::CORE);
        assert_eq!(table[reg!(viewport_transform) + 6], 0);
        assert_eq!(table[reg!(tex_header)], 0);
        assert_eq!(table[reg!(vertex_streams)], Bit::VERTEX_STREAMS);
        assert_eq!(table[reg!(vertex_streams) + 1], Bit::ALWAYS);
        assert_eq!(table[CONST_BUFFER_DATA], Bit::ALWAYS);
        assert_eq!(table[0x904], Bit::ALWAYS);
    }
}
