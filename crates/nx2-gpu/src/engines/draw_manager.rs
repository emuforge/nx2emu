//! `video_core/engines/draw_manager.cpp` (upstream reference): `Maxwell3D::DrawManager`, which collects what a list says about a draw.
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-License-Identifier: GPL-2.0-or-later
#![allow(missing_docs, reason = "the names are those of the C++ file")]

use bytemuck::Zeroable;

use crate::classes::Class;
use crate::dirty_flags;
use crate::engines::maxwell_3d::{
    IndexBuffer, IndexBufferSmall, IndexFormat, Maxwell3D, PrimitiveTopology,
    PrimitiveTopologyControl, PrimitiveTopologyOverride, VertexBuffer, draw, reg_index,
    window_origin,
};
use crate::gpu::Context;
use crate::memory_manager::GPUVAddr;
use crate::renderer::{Draw, DrawKind};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DrawMode {
    #[default]
    General,
    Instance,
    InlineIndex,
}

/// `DrawManager::State`.
#[derive(Clone, Debug)]
pub struct State {
    pub topology: PrimitiveTopology,
    pub draw_mode: DrawMode,
    pub draw_indexed: bool,
    /// Zero for indirect draws whose count is not known yet.
    pub draw_element_count: u32,
    pub base_index: u32,
    pub vertex_buffer: VertexBuffer,
    pub index_buffer: IndexBuffer,
    pub base_instance: u32,
    pub instance_count: u32,
    /// Deferred instances already drawn by flushes in the middle of the current loop.
    pub drawn_instances: u32,
    pub inline_index_draw_indexes: Vec<u8>,
}

impl Default for State {
    fn default() -> Self {
        Self {
            topology: PrimitiveTopology(0),
            draw_mode: DrawMode::General,
            draw_indexed: false,
            draw_element_count: 0,
            base_index: 0,
            vertex_buffer: VertexBuffer::zeroed(),
            index_buffer: IndexBuffer::zeroed(),
            base_instance: 0,
            instance_count: 0,
            drawn_instances: 0,
            inline_index_draw_indexes: Vec::new(),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DrawTextureState {
    pub dst_x0: f32,
    pub dst_y0: f32,
    pub dst_x1: f32,
    pub dst_y1: f32,
    pub src_x0: f32,
    pub src_y0: f32,
    pub src_x1: f32,
    pub src_y1: f32,
    pub src_sampler: u32,
    pub src_texture: u32,
}

/// `DrawManager::IndirectParams`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IndirectParams {
    pub is_byte_count: bool,
    pub is_indexed: bool,
    pub include_count: bool,
    pub count_start_address: GPUVAddr,
    pub indirect_start_address: GPUVAddr,
    pub buffer_size: usize,
    pub max_draw_counts: usize,
    pub stride: usize,
}

#[derive(Clone, Debug, Default)]
pub struct DrawManager {
    pub draw_state: State,
    pub draw_texture_state: DrawTextureState,
    pub indirect_state: IndirectParams,
}

/// The second register of each: it has the indices, and the first one their number.
pub(crate) const INLINE_INDEX_2X16_EVEN: usize = reg_index::INLINE_INDEX_2X16 + 1;
pub(crate) const INLINE_INDEX_4X8_INDEX0: usize = reg_index::INLINE_INDEX_4X8 + 1;
pub(crate) const VERTEX_BUFFER_FIRST: usize = reg_index::VERTEX_BUFFER;
pub(crate) const VERTEX_BUFFER_COUNT: usize = reg_index::VERTEX_BUFFER + 1;
pub(crate) const INDEX_BUFFER_FIRST: usize = reg_index::INDEX_BUFFER + 5;
pub(crate) const INDEX_BUFFER_COUNT: usize = reg_index::INDEX_BUFFER + 6;
pub(crate) const DRAW_END: usize = reg_index::DRAW;
pub(crate) const DRAW_BEGIN: usize = reg_index::DRAW + 1;
pub(crate) const INLINE_DRAW_INDEX_COUNT: usize = reg_index::INLINE_DRAW + 3;
pub(crate) const INLINE_DRAW_VERTEX_COUNT: usize = reg_index::INLINE_DRAW + 5;
/// `draw_texture.src_y0`: behind 4 words, two values of 64 bits, the sampler, the texture and `src_x0`.
pub(crate) const DRAW_TEXTURE_SRC_Y0: usize = reg_index::DRAW_TEXTURE + 11;

impl DrawManager {
    /// Instances after the first wait to be drawn together (DrawDeferred).
    #[must_use]
    pub fn has_deferred_draw(&self) -> bool {
        self.draw_state.draw_mode == DrawMode::Instance && self.draw_state.instance_count != 0
    }

    /// Adds coalesced `draw.begin(Subsequent)` instances during an active instance loop.
    pub fn add_deferred_instances(&mut self, topology: PrimitiveTopology, count: u32) {
        self.draw_state.instance_count += count;
        self.draw_state.draw_mode = DrawMode::Instance;
        self.draw_state.topology = topology;
    }

    /// Methods an instance loop writes between its draws; any other write ends the loop.
    #[must_use]
    pub const fn is_instance_loop_method(method: usize) -> bool {
        matches!(
            method,
            DRAW_BEGIN
                | DRAW_END
                | VERTEX_BUFFER_FIRST
                | VERTEX_BUFFER_COUNT
                | INDEX_BUFFER_FIRST
                | INDEX_BUFFER_COUNT
                | reg_index::INDEX_BUFFER32_FIRST
                | reg_index::INDEX_BUFFER16_FIRST
                | reg_index::INDEX_BUFFER8_FIRST
                | reg_index::INDEX_BUFFER32_SUBSEQUENT
                | reg_index::INDEX_BUFFER16_SUBSEQUENT
                | reg_index::INDEX_BUFFER8_SUBSEQUENT
                | reg_index::DRAW_INLINE_INDEX
                | reg_index::INLINE_INDEX_2X16
                | INLINE_INDEX_2X16_EVEN
                | reg_index::INLINE_INDEX_4X8
                | INLINE_INDEX_4X8_INDEX0
                | reg_index::VERTEX_ARRAY_INSTANCE_FIRST
                | reg_index::VERTEX_ARRAY_INSTANCE_SUBSEQUENT
        )
    }

    fn set_inline_index_buffer(&mut self, index: u32) {
        self.draw_state.inline_index_draw_indexes.extend(index.to_le_bytes());
        self.draw_state.draw_mode = DrawMode::InlineIndex;
    }

    /// `SetInlineIndexBuffer` of several words.
    pub(crate) fn set_inline_index_buffer_words(&mut self, method: usize, words: &[u32]) {
        let index_buffer = &mut self.draw_state.inline_index_draw_indexes;
        for &word in words {
            match method {
                reg_index::DRAW_INLINE_INDEX => index_buffer.extend(word.to_le_bytes()),
                INLINE_INDEX_2X16_EVEN => {
                    let indexes = [word & 0xffff, word >> 16];
                    index_buffer.extend(indexes.iter().flat_map(|index| index.to_le_bytes()));
                }
                INLINE_INDEX_4X8_INDEX0 => {
                    let indexes = [word & 0xff, word >> 8 & 0xff, word >> 16 & 0xff, word >> 24];
                    index_buffer.extend(indexes.iter().flat_map(|index| index.to_le_bytes()));
                }
                _ => {}
            }
        }
        self.draw_state.draw_mode = DrawMode::InlineIndex;
    }
}

/// `Maxwell3D::DrawManager`, where it calls the rasterizer or the 3D engine.
impl Context<'_> {
    fn draw_state(&mut self) -> &mut State {
        &mut self.channel.engines.maxwell_3d.draw_manager.draw_state
    }

    pub(crate) fn draw_manager_process_method_call(&mut self, method: usize, argument: u32) {
        let Maxwell3D { regs, draw_manager, dirty, .. } = &mut self.channel.engines.maxwell_3d;
        match method {
            reg_index::CLEAR_SURFACE => self.draw_manager_clear(1),
            DRAW_BEGIN => self.draw_begin(),
            DRAW_END => self.draw_end(1, false),
            VERTEX_BUFFER_FIRST | VERTEX_BUFFER_COUNT | INDEX_BUFFER_FIRST => {}
            INDEX_BUFFER_COUNT => draw_manager.draw_state.draw_indexed = true,
            reg_index::INDEX_BUFFER32_SUBSEQUENT
            | reg_index::INDEX_BUFFER16_SUBSEQUENT
            | reg_index::INDEX_BUFFER8_SUBSEQUENT => {
                let count = &mut draw_manager.draw_state.instance_count;
                *count = count.wrapping_add(1);
                self.draw_index_small(argument);
            }
            reg_index::INDEX_BUFFER32_FIRST
            | reg_index::INDEX_BUFFER16_FIRST
            | reg_index::INDEX_BUFFER8_FIRST => self.draw_index_small(argument),
            reg_index::DRAW_INLINE_INDEX => draw_manager.set_inline_index_buffer(argument),
            INLINE_INDEX_2X16_EVEN => {
                draw_manager.set_inline_index_buffer(regs.inline_index_2x16.even());
                draw_manager.set_inline_index_buffer(regs.inline_index_2x16.odd());
            }
            INLINE_INDEX_4X8_INDEX0 => {
                draw_manager.set_inline_index_buffer(regs.inline_index_4x8.index0());
                draw_manager.set_inline_index_buffer(regs.inline_index_4x8.index1());
                draw_manager.set_inline_index_buffer(regs.inline_index_4x8.index2());
                draw_manager.set_inline_index_buffer(regs.inline_index_4x8.index3());
            }
            reg_index::VERTEX_ARRAY_INSTANCE_FIRST => {
                let array = regs.vertex_array_instance_first;
                self.draw_array_instanced(array.topology(), array.start(), array.count(), false);
            }
            reg_index::VERTEX_ARRAY_INSTANCE_SUBSEQUENT => {
                let array = regs.vertex_array_instance_subsequent;
                self.draw_array_instanced(array.topology(), array.start(), array.count(), true);
            }
            INLINE_DRAW_INDEX_COUNT | INLINE_DRAW_VERTEX_COUNT => {
                let inline_draw = regs.inline_draw;
                let instances =
                    if inline_draw.mode & 0x200 != 0 { inline_draw.instance_count } else { 1 };
                if argument != 0 && instances != 0 {
                    let topology = regs.draw.topology();
                    let base_instance = regs.global_base_instance_index;
                    let base_index = regs.global_base_vertex_index;
                    if method == INLINE_DRAW_INDEX_COUNT {
                        dirty.flags.set(usize::from(dirty_flags::IndexBuffer));
                        self.draw_index(
                            topology,
                            inline_draw.index_first,
                            argument,
                            base_index,
                            base_instance,
                            instances,
                        );
                    } else {
                        self.draw_array(
                            topology,
                            inline_draw.vertex_first,
                            argument,
                            base_instance,
                            instances,
                        );
                    }
                }
            }
            DRAW_TEXTURE_SRC_Y0 => self.draw_texture(),
            _ => {}
        }
    }

    fn draw_manager_clear(&mut self, layer_count: u32) {
        self.shared.counts.clears += 1;
        if self.should_execute() {
            self.render(Class::Threed, |renderer, state| renderer.clear(state, layer_count));
        }
    }

    /// Draws the waiting instances. `loop_continues` is set when the loop goes on afterwards.
    pub(crate) fn draw_deferred(&mut self, loop_continues: bool) {
        let draw_state = self.draw_state();
        if draw_state.draw_mode != DrawMode::Instance || draw_state.instance_count == 0 {
            if !loop_continues {
                draw_state.drawn_instances = 0;
            }
            return;
        }
        // The first draw of a batch also covers the loop's first instance; a batch that continues a
        // loop split by a register write draws only the instances after the ones already drawn.
        let continued = draw_state.drawn_instances != 0;
        let instance_count = draw_state.instance_count + u32::from(!continued);
        self.draw_end(instance_count, true);
        let draw_state = self.draw_state();
        draw_state.drawn_instances =
            if loop_continues { draw_state.drawn_instances + draw_state.instance_count } else { 0 };
        draw_state.instance_count = 0;
    }

    fn draw_array(
        &mut self,
        topology: PrimitiveTopology,
        vertex_first: u32,
        vertex_count: u32,
        base_instance: u32,
        num_instances: u32,
    ) {
        let draw_state = self.draw_state();
        draw_state.topology = topology;
        draw_state.vertex_buffer.first = vertex_first;
        draw_state.vertex_buffer.count = vertex_count;
        draw_state.base_instance = base_instance;
        self.process_draw(false, num_instances);
    }

    fn draw_array_instanced(
        &mut self,
        topology: PrimitiveTopology,
        vertex_first: u32,
        vertex_count: u32,
        subsequent: bool,
    ) {
        let draw_state = self.draw_state();
        draw_state.topology = topology;
        draw_state.vertex_buffer.first = vertex_first;
        draw_state.vertex_buffer.count = vertex_count;
        if !subsequent {
            draw_state.instance_count = 1;
            draw_state.drawn_instances = 0;
        }
        draw_state.base_instance = draw_state.instance_count.wrapping_sub(1);
        // Each method draws its instance here: the count only numbers the next one. Staying in the
        // Instance mode would have the next draw.begin, or a method that ends an instance loop, draw
        // the array again through DrawDeferred.
        draw_state.draw_mode = DrawMode::General;
        draw_state.instance_count = draw_state.instance_count.wrapping_add(1);
        self.process_draw(false, 1);
    }

    fn draw_index(
        &mut self,
        topology: PrimitiveTopology,
        index_first: u32,
        index_count: u32,
        base_index: u32,
        base_instance: u32,
        num_instances: u32,
    ) {
        let index_buffer = self.channel.engines.maxwell_3d.regs.index_buffer;
        let draw_state = self.draw_state();
        draw_state.topology = topology;
        draw_state.index_buffer = index_buffer;
        draw_state.index_buffer.first = index_first;
        draw_state.index_buffer.count = index_count;
        draw_state.base_index = base_index;
        draw_state.base_instance = base_instance;
        self.process_draw(true, num_instances);
    }

    /// `DrawManager::DrawArrayIndirect`.
    #[allow(dead_code)]
    pub(crate) fn draw_array_indirect(&mut self, topology: PrimitiveTopology) {
        self.draw_state().topology = topology;
        self.process_draw_indirect();
    }

    /// `DrawManager::DrawIndexedIndirect`.
    #[allow(dead_code)]
    pub(crate) fn draw_indexed_indirect(
        &mut self,
        topology: PrimitiveTopology,
        index_first: u32,
        index_count: u32,
    ) {
        let index_buffer = self.channel.engines.maxwell_3d.regs.index_buffer;
        let draw_state = self.draw_state();
        draw_state.topology = topology;
        draw_state.index_buffer = index_buffer;
        draw_state.index_buffer.first = index_first;
        draw_state.index_buffer.count = index_count;
        self.process_draw_indirect();
    }

    /// `DrawManager::ProcessDrawIndirect`.
    pub(crate) fn process_draw_indirect(&mut self) {
        self.draw_state().draw_element_count = 0;
        self.update_topology();
        self.shared.counts.draws += 1;
        if self.should_execute() {
            self.render(Class::Threed, |renderer, state| renderer.draw_indirect(state));
        }
    }

    pub(crate) fn draw_begin(&mut self) {
        let draw = self.channel.engines.maxwell_3d.regs.draw;
        if draw.instance_id() == draw::InstanceId::First {
            self.draw_deferred(false);
            let draw_state = self.draw_state();
            draw_state.instance_count = 0;
            draw_state.draw_mode = DrawMode::General;
        } else if draw.instance_id() == draw::InstanceId::Subsequent {
            let draw_state = self.draw_state();
            draw_state.instance_count += 1;
            draw_state.draw_mode = DrawMode::Instance;
        }
        self.draw_state().topology = draw.topology();
    }

    pub(crate) fn draw_end(&mut self, instance_count: u32, force_draw: bool) {
        let Maxwell3D { regs, draw_manager, dirty, .. } = &mut self.channel.engines.maxwell_3d;
        let draw_state = &mut draw_manager.draw_state;
        match draw_state.draw_mode {
            DrawMode::Instance if !force_draw => {}
            DrawMode::Instance | DrawMode::General => {
                draw_state.base_instance = regs.global_base_instance_index;
                if draw_state.draw_mode == DrawMode::Instance && draw_state.drawn_instances != 0 {
                    draw_state.base_instance =
                        draw_state.base_instance.wrapping_add(draw_state.drawn_instances + 1);
                }
                draw_state.base_index = regs.global_base_vertex_index;
                let draw_indexed = draw_state.draw_indexed;
                if draw_indexed {
                    draw_state.index_buffer = regs.index_buffer;
                } else {
                    draw_state.vertex_buffer = regs.vertex_buffer;
                }
                self.process_draw(draw_indexed, instance_count);
                self.draw_state().draw_indexed = false;
            }
            DrawMode::InlineIndex => {
                draw_state.base_instance = regs.global_base_instance_index;
                draw_state.base_index = regs.global_base_vertex_index;
                draw_state.index_buffer = regs.index_buffer;
                draw_state.index_buffer.count =
                    (draw_state.inline_index_draw_indexes.len() / 4) as u32;
                draw_state.index_buffer.format = IndexFormat::UnsignedInt;
                dirty.flags.set(usize::from(dirty_flags::IndexBuffer));
                self.process_draw(true, instance_count);
                self.draw_state().inline_index_draw_indexes.clear();
            }
        }
    }

    fn draw_index_small(&mut self, argument: u32) {
        let index_small_params = IndexBufferSmall { raw: argument };
        let Maxwell3D { regs, draw_manager, dirty, .. } = &mut self.channel.engines.maxwell_3d;
        let draw_state = &mut draw_manager.draw_state;
        draw_state.base_instance = regs.global_base_instance_index;
        draw_state.base_index = regs.global_base_vertex_index;
        draw_state.index_buffer = regs.index_buffer;
        draw_state.index_buffer.first = index_small_params.first();
        draw_state.index_buffer.count = index_small_params.count();
        draw_state.topology = index_small_params.topology();
        dirty.flags.set(usize::from(dirty_flags::IndexBuffer));
        self.process_draw(true, 1);
    }

    fn draw_texture(&mut self) {
        let Maxwell3D { regs, draw_manager, .. } = &mut self.channel.engines.maxwell_3d;
        let from = regs.draw_texture;
        let to = &mut draw_manager.draw_texture_state;
        to.dst_x0 = from.dst_x0 as f32 / 4096.0;
        to.dst_y0 = from.dst_y0 as f32 / 4096.0;
        let dst_width = from.dst_width as f32 / 4096.0;
        let dst_height = from.dst_height as f32 / 4096.0;
        let lower_left = regs.window_origin.mode() != window_origin::Mode::UpperLeft;
        if lower_left {
            to.dst_y0 = regs.surface_clip.height() as f32 - to.dst_y0;
        }
        to.dst_x1 = to.dst_x0 + dst_width;
        to.dst_y1 = to.dst_y0 + dst_height;
        to.src_x0 = from.src_x0 as f32 / 4096.0;
        to.src_y0 = from.src_y0 as f32 / 4096.0;
        to.src_x1 = from.dx_du.value() as f32 / 4_294_967_296.0 * dst_width + to.src_x0;
        to.src_y1 = from.dy_dv.value() as f32 / 4_294_967_296.0 * dst_height + to.src_y0;
        to.src_sampler = from.src_sampler;
        to.src_texture = from.src_texture;
        self.render(Class::Threed, |renderer, state| renderer.draw_texture(state));
    }

    fn update_topology(&mut self) {
        let regs = &self.channel.engines.maxwell_3d.regs;
        if regs.primitive_topology_control != PrimitiveTopologyControl::UseSeparateState {
            return;
        }
        let topology = match regs.topology_override {
            PrimitiveTopologyOverride::None => return,
            PrimitiveTopologyOverride::Points => PrimitiveTopology::Points,
            PrimitiveTopologyOverride::Lines => PrimitiveTopology::Lines,
            PrimitiveTopologyOverride::LineStrip => PrimitiveTopology::LineStrip,
            other => PrimitiveTopology(other.0),
        };
        self.draw_state().topology = topology;
    }

    fn process_draw(&mut self, draw_indexed: bool, instance_count: u32) {
        let draw_state = self.draw_state();
        draw_state.draw_element_count = if draw_indexed {
            draw_state.index_buffer.count
        } else {
            draw_state.vertex_buffer.count
        };
        self.update_topology();
        let is_mesh = self.channel.engines.maxwell_3d.regs.is_mesh_enabled();
        let counts = &mut self.shared.counts;
        counts.draws += 1;
        counts.repeats += u64::from(instance_count.saturating_sub(1));
        counts.meshes += u64::from(is_mesh && !draw_indexed);
        if !self.should_execute() {
            return;
        }
        // The same draw as a value, for a renderer that is not written after the reference's. That one looks at the draw state.
        let draw_state = self.draw_state();
        let (first, count) = match draw_indexed {
            true => (draw_state.index_buffer.first, draw_state.index_buffer.count),
            false => (draw_state.vertex_buffer.first, draw_state.vertex_buffer.count),
        };
        let inline_indices = draw_state.inline_index_draw_indexes.clone();
        let format = draw_state.index_buffer.format;
        let base_vertex = draw_state.base_index.cast_signed();
        let topology = draw_state.topology.0;
        let first_instance = draw_state.base_instance;
        let format = match format {
            IndexFormat::UnsignedByte => crate::renderer::IndexFormat::U8,
            IndexFormat::UnsignedShort => crate::renderer::IndexFormat::U16,
            IndexFormat::UnsignedInt => crate::renderer::IndexFormat::U32,
            other => {
                self.shared.unknown(format!("indices of the size {}", other.0));
                crate::renderer::IndexFormat::U32
            }
        };
        let kind = match draw_indexed {
            true if !inline_indices.is_empty() => DrawKind::Inline { format, count },
            true => DrawKind::Indexed { first, count, base_vertex, format },
            false if is_mesh => DrawKind::Mesh { first, count },
            false => DrawKind::Array { first, count },
        };
        if count == 0 {
            self.shared.counts.hollow += 1;
            if !self.shared.renderer.is_rasterizer() {
                return;
            }
        }
        let instances = instance_count;
        let draw =
            Draw { kind, topology, first_instance, instances, inline_indices: &inline_indices };
        self.render(Class::Threed, |renderer, state| renderer.draw(state, &draw));
    }
}
