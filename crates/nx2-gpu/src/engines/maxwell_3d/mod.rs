//! `video_core/engines/maxwell_3d` (.h,.cpp) (upstream reference): the 3D class.
//!
//! The registers with their names are in `regs.rs`, and what a list says about draws is collected in
//! [`super::draw_manager`].
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-License-Identifier: GPL-2.0-or-later
//
// Left out:
// - the front half of the split graphics thread (maxwell_3d.cpp:1883-3586) and what its back half calls in place of
//   `CallMethod` (735-1235), which do the same faster;
// - `RefreshParameters` (278-292) and the replaced attributes (1877-1881), which the macros of the first Switch use;
// - `StampQueryResult` (1386-1400), which nothing calls, and the traces.
#![allow(missing_docs, reason = "the names are those of the C++ file")]

mod bound_constants;
pub(crate) mod fast_draw;
pub mod regs;

pub use super::draw_manager;
pub use regs::*;

use std::collections::BTreeMap;

use crate::cache_types::CacheType;
use crate::classes::Class;
use crate::dirty_flags::{self, Flags, Tables};
use crate::engines::const_buffer_info::ConstBufferInfo;
use crate::engines::draw_manager::{
    DRAW_BEGIN, DRAW_END, DRAW_TEXTURE_SRC_Y0, DrawManager, INDEX_BUFFER_COUNT, INDEX_BUFFER_FIRST,
    INLINE_DRAW_INDEX_COUNT, INLINE_DRAW_VERTEX_COUNT, INLINE_INDEX_2X16_EVEN,
    INLINE_INDEX_4X8_INDEX0, VERTEX_BUFFER_COUNT, VERTEX_BUFFER_FIRST,
};
use crate::engines::engine_upload;
use crate::gpu::{Context, MACRO_REGISTERS_START};
use crate::memory_manager::Order;
use crate::nx2_fast_draw::{self, DeviceSpans, Reason};
use crate::nx2_render_view;
use crate::query_cache::types::{QueryPropertiesFlags, QueryType};
use crate::renderer::Dirty;

/// `DirtyState`: what of the state changed since the renderer last looked, a flag for each number of
/// [`crate::dirty_flags`] and of the renderer's own state tracker, which writes the tables.
pub struct DirtyState {
    pub flags: Flags,
    pub tables: Box<Tables>,
}

impl Default for DirtyState {
    fn default() -> Self {
        let mut tables = Box::new([[dirty_flags::NullEntry; NUM_REGS]; 2]);
        dirty_flags::setup_dirty_flags(&mut tables);
        Self { flags: Flags::ALL, tables }
    }
}

/// `State::ShaderStageInfo`: the constant buffers of a stage.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ShaderStageInfo {
    pub const_buffers: [ConstBufferInfo; MAX_CONST_BUFFERS],
}

/// `Maxwell3D::State`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct State {
    pub shader_stages: [ShaderStageInfo; MAX_SHADER_STAGE],
}

/// `RootTables`: eight tables of 64 words that a list loads into the front end itself.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RootTables {
    pub tables: [[u32; 64]; 8],
    pub selected: u32,
    pub offset: u32,
    pub serial: u64,
    pub loaded: bool,
}

impl RootTables {
    pub const SELECT_METHOD: usize = 0x504 / 4;
    pub const LOAD_METHOD: usize = 0x508 / 4;
}

impl Default for RootTables {
    fn default() -> Self {
        Self { tables: [[0; 64]; 8], selected: 0, offset: 0, serial: 1, loaded: false }
    }
}

/// `EngineHint`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum EngineHint {
    #[default]
    None,
    OnHLEMacro,
}

/// `HLEReplacementAttributeType`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum HLEReplacementAttributeType {
    BaseVertex,
    BaseInstance,
    DrawID,
}

/// `Maxwell3D`.
pub struct Maxwell3D {
    pub regs: Box<Regs>,
    /// Store temporary hw register values, used by some calls to restore state after a operation
    pub shadow_state: Box<Regs>,
    pub dirty: DirtyState,
    pub state: State,
    pub root_tables: RootTables,
    /// Always [`EngineHint::None`]: only the macros of the first Switch set another.
    pub engine_state: EngineHint,
    /// Always empty, for the same reason.
    pub replace_table: BTreeMap<u64, HLEReplacementAttributeType>,
    pub draw_manager: DrawManager,
    /// Whether draws and clears are on.
    pub(crate) execute_on: bool,
    pub(crate) upload_state: engine_upload::State,
    /// `cb_bind_tokens`: how often the mappings had changed when a buffer was bound.
    bind_tokens: [[u64; MAX_CONST_BUFFERS]; MAX_SHADER_STAGE],
    /// Device memory of the texture and sampler header tables (`note_fast_draw_constant_data`).
    fast_draw_header_spans: DeviceSpans,
    fast_draw_sampler_spans: DeviceSpans,
    /// The constant buffers that `write_bound_constant_buffer` last translated.
    bound_constant_buffers: bound_constants::BoundConstantBuffers,
    /// The macro whose parameters are collected, and those.
    pub(crate) executing_macro: usize,
    pub(crate) macro_params: Vec<u32>,
    /// What changed, in the groups of a renderer that is not written after the reference's.
    pub(crate) groups: Dirty,
    /// `render_view_writes`: back-side delta tracker for GPURender's view of this engine.
    pub render_view_writes: Option<Box<nx2_render_view::Writes>>,
}

impl Default for Maxwell3D {
    fn default() -> Self {
        let mut regs = Box::new(<Regs as bytemuck::Zeroable>::zeroed());
        initialize_register_defaults(&mut regs);
        Self {
            shadow_state: regs.clone(),
            regs,
            dirty: DirtyState::default(),
            state: State::default(),
            root_tables: RootTables::default(),
            engine_state: EngineHint::None,
            replace_table: BTreeMap::new(),
            draw_manager: DrawManager::default(),
            execute_on: true,
            upload_state: engine_upload::State::default(),
            bind_tokens: [[u64::MAX; MAX_CONST_BUFFERS]; MAX_SHADER_STAGE],
            fast_draw_header_spans: DeviceSpans::default(),
            fast_draw_sampler_spans: DeviceSpans::default(),
            bound_constant_buffers: bound_constants::BoundConstantBuffers::default(),
            executing_macro: 0,
            macro_params: Vec::new(),
            groups: Dirty::ALL,
            render_view_writes: None,
        }
    }
}

impl Maxwell3D {
    /// Lazily initializes and returns the GPURender delta tracker for this 3D engine.
    pub fn render_view_writes_mut(&mut self) -> &mut nx2_render_view::Writes {
        self.render_view_writes.get_or_insert_with(|| Box::new(nx2_render_view::Writes::new()))
    }

    /// Checks whether a constant buffer bind matches the current state without mutating it.
    #[must_use]
    pub(crate) fn is_same_bind(
        &self,
        stage: usize,
        slot: usize,
        buffer: ConstBufferInfo,
        map_serial: u64,
    ) -> bool {
        let old = self.state.shader_stages[stage].const_buffers[slot];
        let token = self.bind_tokens[stage][slot];
        let is_same = old.enabled == buffer.enabled && (!buffer.enabled || old == buffer);
        is_same && token == map_serial
    }

    /// Invalidates cached bind-group tokens for `stage` (when a back-executed macro wrote its bind group).
    pub(crate) fn invalidate_bind_stage(&mut self, stage: usize) {
        if let Some(tokens) = self.bind_tokens.get_mut(stage) {
            tokens.fill(u64::MAX);
        }
    }

    /// Keeps a bind. `false` when it was the same with the same mappings.
    pub(crate) fn is_new_bind(
        &mut self,
        stage: usize,
        slot: usize,
        buffer: ConstBufferInfo,
        map_serial: u64,
    ) -> bool {
        let old = &mut self.state.shader_stages[stage].const_buffers[slot];
        let token = &mut self.bind_tokens[stage][slot];
        let is_same = old.enabled == buffer.enabled && (!buffer.enabled || *old == buffer);
        if is_same && *token == map_serial {
            return false;
        }
        (*old, *token) = (buffer, map_serial);
        true
    }

    pub(crate) fn process_shadow_ram(&mut self, method: usize, argument: u32) -> u32 {
        let shadow_state = self.shadow_state.reg_array_mut();
        match ShadowRamControl(shadow_state[reg_index::SHADOW_RAM_CONTROL]) {
            ShadowRamControl::Track | ShadowRamControl::TrackWithFilter => {
                shadow_state[method] = argument;
                argument
            }
            ShadowRamControl::Replay => shadow_state[method],
            _ => argument,
        }
    }
}

/// What games expect registers to be at boot. This is for certain registers that may not be explicitly set by games.
fn initialize_register_defaults(regs: &mut Regs) {
    // Depth range near/far is not always set, but is expected to be the default 0.0f, 1.0f. This is
    // needed for ARMS.
    for viewport in &mut regs.viewports {
        viewport.depth_range_near = 0.0;
        viewport.depth_range_far = 1.0;
    }
    for viewport in &mut regs.viewport_transform {
        // PositiveX, PositiveY, PositiveZ, PositiveW.
        viewport.swizzle.raw = 0x6420;
    }

    // Doom and Bomberman seems to use the uninitialized registers and just enable blend
    // so initialize blend registers with sane values
    regs.blend.color_op = blend::Equation::Add_D3D;
    regs.blend.color_source = blend::Factor::One_D3D;
    regs.blend.color_dest = blend::Factor::Zero_D3D;
    regs.blend.alpha_op = blend::Equation::Add_D3D;
    regs.blend.alpha_source = blend::Factor::One_D3D;
    regs.blend.alpha_dest = blend::Factor::Zero_D3D;
    for blend in &mut regs.blend_per_target {
        blend.color_op = blend::Equation::Add_D3D;
        blend.color_source = blend::Factor::One_D3D;
        blend.color_dest = blend::Factor::Zero_D3D;
        blend.alpha_op = blend::Equation::Add_D3D;
        blend.alpha_source = blend::Factor::One_D3D;
        blend.alpha_dest = blend::Factor::Zero_D3D;
    }
    for op in [&mut regs.stencil_front_op, &mut regs.stencil_back_op] {
        op.fail = stencil_op::Op::Keep_D3D;
        op.zfail = stencil_op::Op::Keep_D3D;
        op.zpass = stencil_op::Op::Keep_D3D;
        op.func = ComparisonOp::Always_GL;
    }
    regs.stencil_front_func_mask = u32::MAX;
    regs.stencil_front_mask = u32::MAX;
    regs.stencil_two_side_enable = 1;
    regs.stencil_back_func_mask = u32::MAX;
    regs.stencil_back_mask = u32::MAX;

    regs.depth_test_func = ComparisonOp::Always_GL;
    regs.gl_cull_face = CullFace::Back;

    // TODO(Rodrigo): Most games do not set a point size. I think this is a case of a
    // register carrying a default value. Assume it's OpenGL's default (1).
    regs.point_size = 1.0;

    // TODO(bunnei): Some games do not initialize the color masks (e.g. Sonic Mania). Assuming a
    // default of enabled fixes rendering here.
    for color_mask in &mut regs.color_mask {
        color_mask.raw = 0x1111;
    }
    for format in &mut regs.vertex_attrib_format {
        // `constant`.
        format.hex = 1 << 6;
    }

    // NVN games expect these values to be enabled at boot
    regs.rasterize_enable = 1;
    regs.color_target_mrt_enable = 1;
    regs.framebuffer_srgb = 1;
    regs.line_width_aliased = 1.0;
    regs.line_width_smooth = 1.0;
    regs.gl_front_face = FrontFace::ClockWise;
    regs.polygon_mode_back = PolygonMode::Fill;
    regs.polygon_mode_front = PolygonMode::Fill;
    // GeometryShaderSelectsLayer.
    regs.rt_layer.raw = 1 << 16;
    bind_stages(regs.reg_array_mut());
}

/// Gives each program the constant buffers of its stage (SET_PIPELINE_BINDING), for [`crate::EngineState::constant_buffer`].
/// The upstream reference always takes the stage's.
pub(crate) fn bind_stages(words: &mut [u32]) {
    (2..6).for_each(|pipeline| words[0x804 + pipeline * 16] = pipeline as u32 - 1);
}

pub(crate) const LOAD_MME_INSTRUCTION_PTR: usize = reg_index::LOAD_MME;
pub(crate) const LOAD_MME_INSTRUCTION: usize = reg_index::LOAD_MME + 1;
pub(crate) const LOAD_MME_START_ADDRESS: usize = reg_index::LOAD_MME + 3;
pub(crate) const FALCON_4: usize = reg_index::FALCON + 4;
pub(crate) const CONST_BUFFER_DATA: usize = reg_index::CONST_BUFFER + 4;
pub(crate) const CONST_BUFFER_DATA_END: usize = CONST_BUFFER_DATA + NUM_CB_DATA - 1;
pub(crate) const REPORT_SEMAPHORE_QUERY: usize = reg_index::REPORT_SEMAPHORE + 3;
pub(crate) const RENDER_ENABLE_MODE: usize = reg_index::RENDER_ENABLE + 2;

/// `bind_groups[..].raw_config`, by stage.
pub(crate) const fn bind_group(method: usize) -> Option<usize> {
    match method {
        0x904 | 0x90c | 0x914 | 0x91c | 0x924 => Some((method - 0x904) / 8),
        _ => None,
    }
}

pub(crate) const fn is_method_executable(method: usize) -> bool {
    if method >= MACRO_REGISTERS_START || bind_group(method).is_some() {
        return true;
    }
    matches!(
        method,
        DRAW_END
            | DRAW_BEGIN
            | VERTEX_BUFFER_FIRST
            | VERTEX_BUFFER_COUNT
            | INDEX_BUFFER_FIRST
            | INDEX_BUFFER_COUNT
            | reg_index::DRAW_INLINE_INDEX
            | reg_index::INDEX_BUFFER32_SUBSEQUENT
            | reg_index::INDEX_BUFFER16_SUBSEQUENT
            | reg_index::INDEX_BUFFER8_SUBSEQUENT
            | reg_index::INDEX_BUFFER32_FIRST
            | reg_index::INDEX_BUFFER16_FIRST
            | reg_index::INDEX_BUFFER8_FIRST
            | INLINE_INDEX_2X16_EVEN
            | INLINE_INDEX_4X8_INDEX0
            | reg_index::VERTEX_ARRAY_INSTANCE_FIRST
            | reg_index::VERTEX_ARRAY_INSTANCE_SUBSEQUENT
            | INLINE_DRAW_INDEX_COUNT
            | INLINE_DRAW_VERTEX_COUNT
            | DRAW_TEXTURE_SRC_Y0
            | RootTables::SELECT_METHOD
            | RootTables::LOAD_METHOD
            | reg_index::WAIT_FOR_IDLE
            | reg_index::SHADOW_RAM_CONTROL
            | LOAD_MME_INSTRUCTION_PTR
            | LOAD_MME_INSTRUCTION
            | LOAD_MME_START_ADDRESS
            | FALCON_4
            | CONST_BUFFER_DATA
            ..=CONST_BUFFER_DATA_END
                | reg_index::TOPOLOGY_OVERRIDE
                | reg_index::CLEAR_SURFACE
                | REPORT_SEMAPHORE_QUERY
                | RENDER_ENABLE_MODE
                | reg_index::CLEAR_REPORT_VALUE
                | reg_index::SYNC_INFO
                | reg_index::LAUNCH_DMA
                | reg_index::INLINE_DATA
                | reg_index::FRAGMENT_BARRIER
                | reg_index::INVALIDATE_TEXTURE_DATA_CACHE
                | reg_index::TILED_CACHE_BARRIER
    )
}

/// `Maxwell3D`, where it calls the memory manager, the rasterizer or the macros.
impl Context<'_> {
    /// `ShouldExecute`.
    pub(crate) fn should_execute(&mut self) -> bool {
        let is_on = self.channel.engines.maxwell_3d.execute_on;
        self.shared.counts.off += u64::from(!is_on);
        is_on
    }

    fn maxwell_3d_process_dirty_registers(&mut self, method: usize, argument: u32) {
        if self.channel.engines.maxwell_3d.draw_manager.has_deferred_draw()
            && !DrawManager::is_instance_loop_method(method)
        {
            self.draw_deferred(true);
        }
        let maxwell_3d = &mut self.channel.engines.maxwell_3d;
        if std::mem::replace(&mut maxwell_3d.regs.reg_array_mut()[method], argument) != argument {
            // A changed register that doesn't only parameterize the next draw ends fast draw reuse.
            if nx2_fast_draw::enabled() && !fast_draw::is_fast_draw_parameter(method) {
                nx2_fast_draw::break_(Reason::Register, method as u32);
            }
            maxwell_3d.groups = maxwell_3d.groups | self.shared.groups[method];
        }
        let DirtyState { flags, tables } = &mut maxwell_3d.dirty;
        flags.set(usize::from(tables[0][method]));
        flags.set(usize::from(tables[1][method]));
        if let Some(writes) = &mut maxwell_3d.render_view_writes {
            writes.note(method as u32);
        }
    }

    /// Coalesced back-side state register block write (`Maxwell3D::StoreStateRegisters`).
    /// Each packed word holds `method (0..12) | watched (bit 12) | is_key (bit 13) | d0 (16..24) |
    /// d1 (24..32) | (value << 32)`, so the hot loop needs zero `dirty.tables`/`WATCH_MASK`/
    /// `key_mask` memory loads per register.
    #[inline]
    pub(crate) fn maxwell_3d_store_state_registers(
        &mut self,
        writes: &[u64],
        has_fast_draw_break: bool,
        first_break_method: u32,
        groups: Dirty,
        mut dirty_bits: [u64; 4],
    ) {
        if crate::perf_counters::enabled() {
            crate::perf_counters::DRAWS.state_calls.inc();
            crate::perf_counters::DRAWS.state_regs.add(writes.len() as u64);
        }
        if self.channel.engines.maxwell_3d.draw_manager.has_deferred_draw() {
            self.draw_deferred(true);
        }
        let control = self.channel.engines.maxwell_3d.shadow_state.shadow_ram_control;
        if control == ShadowRamControl::Replay {
            // The upstream reference `WriteStateRegisters` (`maxwell_3d.cpp:960-968`): Replay substitutes shadow
            // values per register, so fall back to `CallMethod`.
            for &entry in writes {
                let method = (entry as u32 & 0xfff) as usize;
                let value = (entry >> 32) as u32;
                if method < NUM_REGS {
                    self.maxwell_3d_call_method(method, value, true, &mut []);
                }
            }
            return;
        }
        if has_fast_draw_break && nx2_fast_draw::enabled() {
            nx2_fast_draw::break_(Reason::Register, first_break_method);
        }
        let maxwell_3d = &mut self.channel.engines.maxwell_3d;
        maxwell_3d.groups = maxwell_3d.groups | groups;
        let regs = maxwell_3d.regs.reg_array_fixed_mut();
        let shadow = maxwell_3d.shadow_state.reg_array_fixed_mut();
        let track_shadow =
            matches!(control, ShadowRamControl::Track | ShadowRamControl::TrackWithFilter);
        if let Some(rv) = maxwell_3d.render_view_writes.as_deref_mut()
            && rv.has_custom_key_mask()
            && self.shared.prepacked_key_mask == Some(rv.key_mask())
        {
            rv.mark_key_mask_prepacked();
        }
        // The upstream reference `StoreStateRegisters` (`maxwell_3d.cpp:990-1065`): the front already filtered
        // unchanged writes and accumulated unique dirty flag bits into `dirty_bits`, so the back
        // stores registers straight through without per-register reads or `flags[]` writes.
        match (track_shadow, maxwell_3d.render_view_writes.as_deref_mut()) {
            (true, Some(rv)) if !rv.has_custom_key_mask() => {
                let mut words_mask = rv.dirty_words_mask();
                let mut key = rv.key_dirty();
                for &entry in writes {
                    let lo = entry as u32;
                    let method = (lo & 0xfff) as usize;
                    if method >= NUM_REGS {
                        continue;
                    }
                    let value = (entry >> 32) as u32;
                    regs[method] = value;
                    shadow[method] = value;
                    rv.note_prepacked_into(
                        method,
                        u64::from((lo >> 12) & 1),
                        u64::from((lo >> 13) & 1),
                        &mut words_mask,
                        &mut key,
                    );
                }
                rv.commit_noted(words_mask, key);
            }
            (false, Some(rv)) if !rv.has_custom_key_mask() => {
                let mut words_mask = rv.dirty_words_mask();
                let mut key = rv.key_dirty();
                for &entry in writes {
                    let lo = entry as u32;
                    let method = (lo & 0xfff) as usize;
                    if method >= NUM_REGS {
                        continue;
                    }
                    let value = (entry >> 32) as u32;
                    regs[method] = value;
                    rv.note_prepacked_into(
                        method,
                        u64::from((lo >> 12) & 1),
                        u64::from((lo >> 13) & 1),
                        &mut words_mask,
                        &mut key,
                    );
                }
                rv.commit_noted(words_mask, key);
            }
            (true, Some(rv)) => {
                let mut words_mask = rv.dirty_words_mask();
                let mut key = rv.key_dirty();
                for &entry in writes {
                    let lo = entry as u32;
                    let method = (lo & 0xfff) as usize;
                    if method >= NUM_REGS {
                        continue;
                    }
                    let value = (entry >> 32) as u32;
                    regs[method] = value;
                    shadow[method] = value;
                    rv.note_prepacked_custom_key_into(
                        method,
                        u64::from((lo >> 12) & 1),
                        &mut words_mask,
                        &mut key,
                    );
                }
                rv.commit_noted(words_mask, key);
            }
            (false, Some(rv)) => {
                let mut words_mask = rv.dirty_words_mask();
                let mut key = rv.key_dirty();
                for &entry in writes {
                    let lo = entry as u32;
                    let method = (lo & 0xfff) as usize;
                    if method >= NUM_REGS {
                        continue;
                    }
                    let value = (entry >> 32) as u32;
                    regs[method] = value;
                    rv.note_prepacked_custom_key_into(
                        method,
                        u64::from((lo >> 12) & 1),
                        &mut words_mask,
                        &mut key,
                    );
                }
                rv.commit_noted(words_mask, key);
            }
            (true, None) => {
                for &entry in writes {
                    let lo = entry as u32;
                    let method = (lo & 0xfff) as usize;
                    if method >= NUM_REGS {
                        continue;
                    }
                    let value = (entry >> 32) as u32;
                    regs[method] = value;
                    shadow[method] = value;
                }
            }
            (false, None) => {
                for &entry in writes {
                    let lo = entry as u32;
                    let method = (lo & 0xfff) as usize;
                    if method >= NUM_REGS {
                        continue;
                    }
                    let value = (entry >> 32) as u32;
                    regs[method] = value;
                }
            }
        }
        // Apply unique non-null dirty flags once for the entire block (bit 0 is `NullEntry`).
        dirty_bits[0] &= !1;
        maxwell_3d.dirty.flags.or_words(dirty_bits);
    }

    /// Coalesced back-side constant buffer block write (`WriteConstBufferBlock`,
    /// `maxwell_3d.cpp:1138-1163`).
    #[inline]
    pub(crate) fn maxwell_3d_write_cb_block(
        &mut self,
        base_offset: u32,
        slot_mask: u16,
        slot_last: [u8; 16],
        words: &[u32],
        draw_pending: bool,
    ) {
        if draw_pending && self.channel.engines.maxwell_3d.draw_manager.has_deferred_draw() {
            self.draw_deferred(true);
        }
        let maxwell_3d = &mut self.channel.engines.maxwell_3d;
        let track_shadow = matches!(
            maxwell_3d.shadow_state.shadow_ram_control,
            ShadowRamControl::Track | ShadowRamControl::TrackWithFilter
        );
        if track_shadow {
            let regs_cb =
                &mut maxwell_3d.regs.reg_array_fixed_mut()[CONST_BUFFER_DATA..CONST_BUFFER_DATA + 16];
            let shadow_cb = &mut maxwell_3d.shadow_state.reg_array_fixed_mut()
                [CONST_BUFFER_DATA..CONST_BUFFER_DATA + 16];
            let mut mask = slot_mask;
            while mask != 0 {
                let slot = (mask.trailing_zeros() as usize) & 15;
                mask &= mask - 1;
                let word_idx = usize::from(slot_last[slot]);
                if let Some(&val) = words.get(word_idx) {
                    regs_cb[slot] = val;
                    shadow_cb[slot] = val;
                }
            }
        }
        maxwell_3d.regs.const_buffer.offset = base_offset;
        self.process_cb_multi_data(words);
    }

    /// Coalesced back-side constant buffer bind (`BindConstBufferFast`, `maxwell_3d.cpp:1104-1125`).
    #[inline]
    pub(crate) fn maxwell_3d_bind_cb_fast(
        &mut self,
        stage: usize,
        raw_config: u32,
        draw_pending: bool,
    ) {
        if draw_pending && self.channel.engines.maxwell_3d.draw_manager.has_deferred_draw() {
            self.draw_deferred(true);
        }
        let method = 0x904 + stage * 8;
        let maxwell_3d = &mut self.channel.engines.maxwell_3d;
        let control = maxwell_3d.shadow_state.shadow_ram_control;
        let argument = match control {
            ShadowRamControl::Track | ShadowRamControl::TrackWithFilter => {
                maxwell_3d.shadow_state.reg_array_fixed_mut()[method] = raw_config;
                raw_config
            }
            ShadowRamControl::Replay => maxwell_3d.shadow_state.reg_array_fixed()[method],
            _ => raw_config,
        };
        maxwell_3d.regs.reg_array_fixed_mut()[method] = argument;
        let DirtyState { flags, tables } = &mut maxwell_3d.dirty;
        flags.set(usize::from(tables[0][method]));
        flags.set(usize::from(tables[1][method]));
        if let Some(rv) = &mut maxwell_3d.render_view_writes {
            rv.note(method as u32);
        }
        self.process_cb_bind(stage);
    }

    /// Fast split-back dispatch for `Class::Threed` (`Maxwell3D::CallMethodBackExecutable`,
    /// `maxwell_3d.cpp:728-785`): skips macro, front-side, and non-executable overhead and routes
    /// hot executable methods directly to their handlers.
    #[inline]
    pub(crate) fn maxwell_3d_call_method_back(
        &mut self,
        method: usize,
        method_argument: u32,
        is_last_call: bool,
    ) {
        if method >= MACRO_REGISTERS_START
            || self.channel.engines.maxwell_3d.executing_macro != 0
            || method == reg_index::SHADOW_RAM_CONTROL
        {
            return self.maxwell_3d_call_method(method, method_argument, is_last_call, &mut []);
        }
        let maxwell_3d = &mut self.channel.engines.maxwell_3d;
        let argument = maxwell_3d.process_shadow_ram(method, method_argument);
        // Ultra-fast path for instance-loop draw triggers (`DRAW_BEGIN`, `DRAW_END`,
        // `VERTEX_BUFFER_FIRST`, `VERTEX_BUFFER_COUNT`): all 4 are unwatched, carry no dirty
        // flags or state groups, and are fast-draw parameters, so writing the register directly
        // skips `is_method_executable`, `dirty.tables`, `fast_draw`, and `WATCH_MASK` work.
        match method {
            draw_manager::DRAW_BEGIN => {
                maxwell_3d.regs.reg_array_fixed_mut()[method] = argument;
                self.draw_begin();
                return;
            }
            draw_manager::DRAW_END => {
                maxwell_3d.regs.reg_array_fixed_mut()[method] = argument;
                self.draw_end(1, false);
                return;
            }
            draw_manager::VERTEX_BUFFER_FIRST | draw_manager::VERTEX_BUFFER_COUNT => {
                maxwell_3d.regs.reg_array_fixed_mut()[method] = argument;
                return;
            }
            _ => {}
        }
        if !is_method_executable(method) {
            if maxwell_3d.regs.reg_array_fixed()[method] != argument {
                self.maxwell_3d_process_dirty_registers(method, argument);
            }
            return;
        }
        self.maxwell_3d_process_dirty_registers(method, argument);
        if method.wrapping_sub(CONST_BUFFER_DATA) < NUM_CB_DATA {
            return self.process_cb_multi_data(&[argument]);
        }
        match method {
            draw_manager::INDEX_BUFFER_FIRST => {}
            reg_index::TOPOLOGY_OVERRIDE => {
                nx2_fast_draw::break_(Reason::Method, method as u32);
            }
            0x904 => self.process_cb_bind(0),
            0x90c => self.process_cb_bind(1),
            0x914 => self.process_cb_bind(2),
            0x91c => self.process_cb_bind(3),
            0x924 => self.process_cb_bind(4),
            _ => {
                self.maxwell_3d_process_method_call(method, argument, method_argument, is_last_call)
            }
        }
    }

    /// `Maxwell3D::CallMethod`.
    pub(crate) fn maxwell_3d_call_method(
        &mut self,
        method: usize,
        method_argument: u32,
        is_last_call: bool,
        data_ram: &mut [u32],
    ) {
        // Methods after 0xE00 are special, they're actually triggers for some microcode that was
        // uploaded to the GPU during initialization.
        if method >= MACRO_REGISTERS_START {
            return self.maxwell_3d_process_macro(
                method,
                &[method_argument],
                is_last_call,
                data_ram,
            );
        }
        let maxwell_3d = &mut self.channel.engines.maxwell_3d;
        if maxwell_3d.executing_macro != 0 {
            let executing_macro = maxwell_3d.executing_macro;
            self.shared.unknown(format!(
                "3D method {method:#x} before macro {executing_macro:#x} has its parameters"
            ));
        }
        if self.is_front() {
            return self.front_threed(method, method_argument, is_last_call);
        }
        let maxwell_3d = &mut self.channel.engines.maxwell_3d;
        let argument = maxwell_3d.process_shadow_ram(method, method_argument);
        // A state register written with the value it holds changes nothing: no dirty flags (they
        // would make the next draw re-check that state), no method processing.
        // Methods with side effects (execution_mask: draws, clears, constant buffer data and
        // binds, semaphores, ...) always run.
        if !is_method_executable(method) {
            if maxwell_3d.regs.reg_array()[method] != argument {
                self.maxwell_3d_process_dirty_registers(method, argument);
            }
            self.named(Class::Threed, method);
            return;
        }
        self.maxwell_3d_process_dirty_registers(method, argument);
        self.maxwell_3d_process_method_call(method, argument, method_argument, is_last_call);
    }

    /// `Maxwell3D::CallMultiMethod`.
    pub(crate) fn maxwell_3d_call_multi_method(
        &mut self,
        method: usize,
        words: &[u32],
        methods_pending: usize,
        data_ram: &mut [u32],
    ) {
        if method >= MACRO_REGISTERS_START {
            let is_last_call = words.len() == methods_pending;
            return self.maxwell_3d_process_macro(method, words, is_last_call, data_ram);
        }
        if self.is_front() {
            if !self.front_threed_words(method, words, methods_pending) {
                for (i, &word) in words.iter().enumerate() {
                    let is_last_call = methods_pending - i <= 1;
                    self.maxwell_3d_call_method(method, word, is_last_call, data_ram);
                }
            }
            return;
        }
        // As in ProcessDirtyRegisters: the paths below write without it.
        if self.channel.engines.maxwell_3d.draw_manager.has_deferred_draw()
            && !DrawManager::is_instance_loop_method(method)
        {
            self.draw_deferred(true);
        }
        let shadow = self.channel.engines.maxwell_3d.shadow_state.shadow_ram_control;
        match method {
            CONST_BUFFER_DATA..=CONST_BUFFER_DATA_END => self.process_cb_multi_data(words),
            reg_index::INLINE_DATA => {
                nx2_fast_draw::break_(Reason::InlineData, 0);
                self.upload_process_data_words(Class::Threed, words);
            }
            reg_index::DRAW_INLINE_INDEX | INLINE_INDEX_2X16_EVEN | INLINE_INDEX_4X8_INDEX0
                if shadow != ShadowRamControl::Replay =>
            {
                self.process_inline_index_multi_data(method, words);
            }
            _ => {
                for (i, &word) in words.iter().enumerate() {
                    let is_last_call = methods_pending - i <= 1;
                    self.maxwell_3d_call_method(method, word, is_last_call, data_ram);
                }
            }
        }
    }

    fn maxwell_3d_process_macro(
        &mut self,
        method: usize,
        words: &[u32],
        is_last_call: bool,
        data_ram: &mut [u32],
    ) {
        if crate::perf_counters::enabled() {
            crate::perf_counters::FRONT.macro_calls.inc();
        }
        let maxwell_3d = &mut self.channel.engines.maxwell_3d;
        // Fast path for complete single-packet macro invocations (99%+ of calls): read directly
        // from `words` without copying into `macro_params` (`FrontCallMacroDirect`).
        if maxwell_3d.executing_macro == 0 && is_last_call {
            if !method.is_multiple_of(2) {
                self.shared.unknown("a 3D macro starts with its argument".into());
            }
            let mut scratch = std::mem::take(&mut self.channel.engines.maxwell_3d.macro_params);
            self.execute_macro_slice(Class::Threed, method, words, &mut scratch, data_ram);
            self.end_of_macro();
            scratch.clear();
            self.channel.engines.maxwell_3d.macro_params = scratch;
            return;
        }
        if maxwell_3d.executing_macro == 0 {
            // A macro call must begin by writing the macro method's register, not its argument.
            if !method.is_multiple_of(2) {
                self.shared.unknown("a 3D macro starts with its argument".into());
            }
            self.channel.engines.maxwell_3d.executing_macro = method;
        }
        let maxwell_3d = &mut self.channel.engines.maxwell_3d;
        maxwell_3d.macro_params.extend_from_slice(words);
        // Call the macro when there are no more parameters in the command buffer
        if is_last_call {
            // Reset the current macro.
            let method = std::mem::take(&mut maxwell_3d.executing_macro);
            let mut parameters = std::mem::take(&mut maxwell_3d.macro_params);
            self.execute_macro(Class::Threed, method, &mut parameters, data_ram);
            self.end_of_macro();
            parameters.clear();
            self.channel.engines.maxwell_3d.macro_params = parameters;
        }
    }

    fn maxwell_3d_process_method_call(
        &mut self,
        method: usize,
        argument: u32,
        nonshadow_argument: u32,
        is_last_call: bool,
    ) {
        if !DrawManager::is_instance_loop_method(method)
            && !fast_draw::is_fast_draw_delta_method(method)
            && !fast_draw::is_fast_draw_query_method(method)
        {
            nx2_fast_draw::break_(Reason::Method, method as u32);
        }
        let class = Class::Threed;
        let maxwell_3d = &mut self.channel.engines.maxwell_3d;
        match method {
            RootTables::SELECT_METHOD => {
                maxwell_3d.root_tables.selected = argument & 7;
                maxwell_3d.root_tables.offset = argument >> 8 & 0xff;
            }
            RootTables::LOAD_METHOD => {
                let RootTables { tables, selected, offset, serial, loaded } =
                    &mut maxwell_3d.root_tables;
                if *offset < 256 && offset.is_multiple_of(4) {
                    let dst = &mut tables[*selected as usize][*offset as usize / 4];
                    if std::mem::replace(dst, argument) != argument {
                        *serial += 1;
                        maxwell_3d.groups = maxwell_3d.groups | Dirty::CONSTANTS;
                    }
                    *loaded = true;
                }
                *offset = offset.wrapping_add(4);
            }
            reg_index::WAIT_FOR_IDLE => self.wait_for_idle(),
            reg_index::SHADOW_RAM_CONTROL => {
                maxwell_3d.shadow_state.reg_array_mut()[method] = nonshadow_argument;
            }
            LOAD_MME_INSTRUCTION_PTR => self.shared.macros[0].clear_code(argument),
            LOAD_MME_INSTRUCTION => self.shared.add_code(0, argument),
            LOAD_MME_START_ADDRESS => {
                let pointer = &mut maxwell_3d.regs.load_mme.start_address_ptr;
                let index = *pointer as usize;
                *pointer = pointer.wrapping_add(1);
                self.shared.bind_macro(0, index, argument);
            }
            // Firmware call 4 is a blob that changes some registers depending on its parameters.
            // These registers don't affect emulation and so are stubbed by setting 0xd00 to 1.
            FALCON_4 => maxwell_3d.regs.shadow_scratch[0] = 1,
            CONST_BUFFER_DATA..=CONST_BUFFER_DATA_END => self.process_cb_multi_data(&[argument]),
            REPORT_SEMAPHORE_QUERY => self.process_query_get(),
            RENDER_ENABLE_MODE => self.process_query_condition(),
            reg_index::CLEAR_REPORT_VALUE => self.process_counter_reset(),
            reg_index::SYNC_INFO => {
                let sync_point = maxwell_3d.regs.sync_info.sync_point();
                self.signal_sync_point(sync_point);
            }
            reg_index::LAUNCH_DMA => {
                let layout = maxwell_3d.regs.launch_dma.memory_layout();
                self.upload_process_exec(class, layout == launch_dma::Layout::Pitch);
            }
            reg_index::INLINE_DATA => self.upload_process_data(class, argument, is_last_call),
            reg_index::FRAGMENT_BARRIER => {
                self.render(class, |renderer, _| renderer.fragment_barrier());
            }
            reg_index::INVALIDATE_TEXTURE_DATA_CACHE => {
                self.render(class, |renderer, _| renderer.invalidate_gpu_cache());
                self.wait_for_idle();
            }
            reg_index::TILED_CACHE_BARRIER => {
                self.render(class, |renderer, _| renderer.tiled_cache_barrier());
            }
            _ => match bind_group(method) {
                Some(stage) => self.process_cb_bind(stage),
                None => self.draw_manager_process_method_call(method, argument),
            },
        }
    }

    fn process_query_get(&mut self) {
        let regs = &self.channel.engines.maxwell_3d.regs;
        let report_semaphore = regs.report_semaphore;
        let query = report_semaphore.query;
        let mut flags = QueryPropertiesFlags::default();
        if query.short_query() == 0 {
            flags |= QueryPropertiesFlags::HasTimeout;
        }
        let sequence_address = report_semaphore.address();
        let query_type = QueryType(query.report().0);
        let (payload, subreport) = (report_semaphore.payload, query.sub_report());
        if nx2_fast_draw::enabled()
            && query_type == QueryType::Payload
            && matches!(
                query.operation(),
                report_semaphore::Operation::Release | report_semaphore::Operation::ReportOnly
            )
        {
            let bytes = if query.short_query() != 0 { 4 } else { 16 };
            self.note_fast_draw_constant_data(sequence_address, sequence_address + bytes);
        }
        match query.operation() {
            report_semaphore::Operation::Release => {
                if query.short_query() != 0 {
                    flags |= QueryPropertiesFlags::IsAFence;
                }
                self.query(Class::Threed, sequence_address, query_type, flags, payload, subreport);
            }
            report_semaphore::Operation::ReportOnly => {
                self.query(Class::Threed, sequence_address, query_type, flags, payload, subreport)
            }
            // TODO(Blinkhawk): Under Acquire, the GPU waits for the CPU to write a value that
            // matches the current payload.
            other => self.shared.unknown(format!("3D query operation {}", other.0)),
        }
    }

    fn process_query_condition(&mut self) {
        if self.render(Class::Threed, |renderer, state| {
            renderer.accelerate_conditional_rendering(state)
        }) {
            self.channel.engines.maxwell_3d.execute_on = true;
            return;
        }
        let regs = &self.channel.engines.maxwell_3d.regs;
        let (render_enable, enable_override) = (regs.render_enable, regs.render_enable_override);
        let read = |context: &mut Self| {
            context.shared.counts.conditional += 1;
            let mut words = [0; 24];
            if !context.read_block(render_enable.address(), &mut words, CacheType::ALL) {
                context.shared.unknown("a condition where nothing is mapped".into());
            }
            bytemuck::pod_read_unaligned::<report_semaphore::Compare>(&words)
        };
        let execute_on = match enable_override {
            render_enable::Override::AlwaysRender => true,
            render_enable::Override::NeverRender => false,
            render_enable::Override::UseRenderEnable => match render_enable.mode {
                render_enable::Mode::True => true,
                render_enable::Mode::False => false,
                render_enable::Mode::Conditional => {
                    let cmp = read(self);
                    cmp.initial_sequence != 0 && cmp.initial_mode != 0
                }
                render_enable::Mode::IfEqual => {
                    let cmp = read(self);
                    cmp.initial_sequence == cmp.current_sequence
                        && cmp.initial_mode == cmp.current_mode
                }
                render_enable::Mode::IfNotEqual => {
                    let cmp = read(self);
                    cmp.initial_sequence != cmp.current_sequence
                        || cmp.initial_mode != cmp.current_mode
                }
                other => {
                    self.shared.unknown(format!("SET_RENDER_ENABLE_C with {}", other.0));
                    true
                }
            },
            // The switch of the C++ file has no case for it, and what was stays.
            _ => return,
        };
        self.channel.engines.maxwell_3d.execute_on = execute_on;
    }

    fn process_counter_reset(&mut self) {
        let query_type = match self.channel.engines.maxwell_3d.regs.clear_report_value {
            ClearReport::ZPassPixelCount => QueryType::ZPassPixelCount64,
            ClearReport::StreamingPrimitivesSucceeded => QueryType::StreamingPrimitivesSucceeded,
            ClearReport::PrimitivesGenerated => QueryType::PrimitivesGenerated,
            ClearReport::VtgPrimitivesOut => QueryType::VtgPrimitivesOut,
            other => {
                self.shared.missing(&format!("a reset of counter {:#x}", other.0));
                QueryType::Payload
            }
        };
        self.render(Class::Threed, |renderer, state| {
            renderer.reset_counter_type(state, query_type);
        });
    }

    fn process_cb_bind(&mut self, stage_index: usize) {
        // Bind the buffer currently in CB_ADDRESS to the specified index in the desired shader
        // stage.
        let map_serial = self.map_serial();
        let maxwell_3d = &mut self.channel.engines.maxwell_3d;
        let regs = &maxwell_3d.regs;
        let bind_data = regs.bind_groups[stage_index];
        let slot = bind_data.shader_slot() as usize;
        let buffer = ConstBufferInfo {
            address: regs.const_buffer.address(),
            size: regs.const_buffer.size,
            enabled: bind_data.valid() != 0,
        };
        if slot >= MAX_CONST_BUFFERS {
            return; // slot field is 5 bits; the state array holds 18
        }
        let old = maxwell_3d.state.shader_stages[stage_index].const_buffers[slot];
        // The upstream reference `maxwell_3d.cpp:1549`: include whether `render_view_writes` is active in the
        // bind token so enabling GPURender view tracking mid-stream never skips `note_bind`.
        let token = (map_serial << 1) | u64::from(maxwell_3d.render_view_writes.is_some());
        if !maxwell_3d.is_new_bind(stage_index, slot, buffer, token) {
            return;
        }
        if old != buffer {
            nx2_fast_draw::note_bind(stage_index, slot as u32);
        }
        if let Some(writes) = &mut maxwell_3d.render_view_writes {
            writes.note_bind(stage_index, slot as u32);
        }
        if old.enabled != buffer.enabled || buffer.enabled && old != buffer {
            maxwell_3d.groups = maxwell_3d.groups | Dirty::CONSTANTS;
        }
        self.with_renderer(Class::Threed, |renderer, state| {
            if buffer.enabled {
                renderer.bind_graphics_uniform_buffer(
                    state,
                    stage_index,
                    slot as u32,
                    buffer.address,
                    buffer.size,
                );
            } else {
                renderer.disable_graphics_uniform_buffer(state, stage_index, slot as u32);
            }
        });
    }

    /// The part of `StateAccess::Rebind` for one channel.
    pub(crate) fn rebind_constant_buffers(&mut self) {
        let stages = self.channel.engines.maxwell_3d.state.shader_stages;
        self.with_renderer(Class::Threed, |renderer, state| {
            for (stage, info) in stages.iter().enumerate() {
                for (slot, buffer) in info.const_buffers.iter().enumerate() {
                    let (slot, ConstBufferInfo { address, size, enabled }) = (slot as u32, *buffer);
                    if enabled {
                        renderer.bind_graphics_uniform_buffer(state, stage, slot, address, size);
                    } else {
                        renderer.disable_graphics_uniform_buffer(state, stage, slot);
                    }
                }
            }
        });
        self.channel.engines.maxwell_3d.dirty.flags.fill(true);
        nx2_fast_draw::break_(Reason::TickWork, 0);
    }

    #[cold]
    #[inline(never)]
    fn note_unknown_cb(&mut self, msg: &'static str) {
        self.shared.unknown(msg.into());
    }

    #[cold]
    #[inline(never)]
    fn process_cb_multi_data_fallback(&mut self, address: u64, bytes: &[u8]) {
        if nx2_fast_draw::has_deferred_direct() {
            self.shared.renderer.flush_deferred_direct_reads(0, u64::MAX);
        }
        if nx2_fast_draw::uniform_delta_enabled() {
            self.note_fast_draw_constant_data(address, address + bytes.len() as u64);
        }
        self.write_block_cached(address, bytes, Order::List, "a constant");
    }

    /// `ProcessCBMultiData`.
    #[inline]
    fn process_cb_multi_data(&mut self, words: &[u32]) {
        // Write the input value to the current const buffer at the current position.
        let const_buffer = self.channel.engines.maxwell_3d.regs.const_buffer;
        let (address, offset, size) =
            (const_buffer.address(), const_buffer.offset, const_buffer.size);
        if address == 0 {
            self.note_unknown_cb("constants for a buffer without an address");
        }
        // Don't allow writing past the end of the buffer.
        let room = size.saturating_sub(offset) as usize / 4;
        const { assert!(cfg!(target_endian = "little"), "the console's order of bytes") };
        let bytes: &[u8] = bytemuck::cast_slice(&words[..words.len().min(room)]);
        if !bytes.is_empty() {
            let fast = self.write_bound_constant_buffer(address, size, offset, bytes);
            if crate::perf_counters::enabled() {
                crate::perf_counters::DRAWS.cb_multi_calls.inc();
                crate::perf_counters::DRAWS.cb_multi_bytes.add(bytes.len() as u64);
                if fast {
                    crate::perf_counters::DRAWS.cb_multi_fast.inc();
                } else {
                    crate::perf_counters::DRAWS.cb_multi_fallback.inc();
                }
            }
            if !fast {
                self.process_cb_multi_data_fallback(address + u64::from(offset), bytes);
            }
        }
        if bytes.len() != words.len() * 4 {
            self.note_unknown_cb("constants past the end of their buffer");
        }
        // Increment the current buffer position.
        let const_buffer = &mut self.channel.engines.maxwell_3d.regs.const_buffer;
        const_buffer.offset = offset.wrapping_add(words.len() as u32 * 4);
    }

    fn process_inline_index_multi_data(&mut self, method: usize, words: &[u32]) {
        let Some(&last) = words.last() else { return };
        let argument = self.channel.engines.maxwell_3d.process_shadow_ram(method, last);
        self.maxwell_3d_process_dirty_registers(method, argument);
        let draw_manager = &mut self.channel.engines.maxwell_3d.draw_manager;
        draw_manager.set_inline_index_buffer_words(method, words);
    }
}
