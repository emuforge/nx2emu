//! `video_core/renderer_vulkan/vk_state_tracker` (.h and .cpp) of Lichii.
//!
//! SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
//! SPDX-License-Identifier: GPL-3.0-or-later
//! SPDX-License-Identifier: GPL-2.0-or-later
//!
//! Left out: `SwapFlags` (vk_state_tracker.h:311), with which the split's render thread plays an unlent draw.

use nx2_gpu::engines::maxwell_3d::Maxwell3D;
use nx2_gpu::engines::maxwell_3d::regs::{PrimitiveTopology, reg_index as off};

use crate::dirty_flags::{self as common_dirty, Flags, Tables, fill_block, setup_dirty_flags};

#[allow(non_snake_case, non_upper_case_globals)]
pub mod Dirty {
    use crate::dirty_flags::LastCommonEntry;

    pub const First: u8 = LastCommonEntry;

    pub const VertexInput: u8 = First + 1;
    pub const VertexAttribute0: u8 = VertexInput + 1;
    pub const VertexAttribute31: u8 = VertexAttribute0 + 31;
    pub const VertexBinding0: u8 = VertexAttribute31 + 1;
    pub const VertexBinding31: u8 = VertexBinding0 + 31;
    pub const Viewports: u8 = VertexBinding31 + 1;
    pub const Scissors: u8 = Viewports + 1;
    pub const DepthBias: u8 = Scissors + 1;
    pub const BlendConstants: u8 = DepthBias + 1;
    pub const DepthBounds: u8 = BlendConstants + 1;
    pub const StencilProperties: u8 = DepthBounds + 1;
    pub const StencilReference: u8 = StencilProperties + 1;
    pub const StencilWriteMask: u8 = StencilReference + 1;
    pub const StencilCompare: u8 = StencilWriteMask + 1;
    pub const LineWidth: u8 = StencilCompare + 1;

    pub const CullMode: u8 = LineWidth + 1;
    pub const DepthBoundsEnable: u8 = CullMode + 1;
    pub const DepthTestEnable: u8 = DepthBoundsEnable + 1;
    pub const DepthWriteEnable: u8 = DepthTestEnable + 1;
    pub const DepthCompareOp: u8 = DepthWriteEnable + 1;
    pub const FrontFace: u8 = DepthCompareOp + 1;
    pub const StencilOp: u8 = FrontFace + 1;
    pub const StencilTestEnable: u8 = StencilOp + 1;
    pub const PrimitiveRestartEnable: u8 = StencilTestEnable + 1;
    pub const RasterizerDiscardEnable: u8 = PrimitiveRestartEnable + 1;
    pub const ConservativeRasterizationMode: u8 = RasterizerDiscardEnable + 1;
    pub const LineRasterizationMode: u8 = ConservativeRasterizationMode + 1;
    pub const LineStippleEnable: u8 = LineRasterizationMode + 1;
    pub const LineStippleParams: u8 = LineStippleEnable + 1;
    pub const DepthBiasEnable: u8 = LineStippleParams + 1;
    pub const StateEnable: u8 = DepthBiasEnable + 1;
    pub const LogicOp: u8 = StateEnable + 1;
    pub const LogicOpEnable: u8 = LogicOp + 1;
    pub const DepthClampEnable: u8 = LogicOpEnable + 1;
    pub const AlphaToCoverageEnable: u8 = DepthClampEnable + 1;
    pub const AlphaToOneEnable: u8 = AlphaToCoverageEnable + 1;

    pub const Blending: u8 = AlphaToOneEnable + 1;
    pub const BlendEnable: u8 = Blending + 1;
    pub const BlendEquations: u8 = BlendEnable + 1;
    pub const ColorMask: u8 = BlendEquations + 1;
    pub const ViewportSwizzles: u8 = ColorMask + 1;

    pub const Last: u8 = ViewportSwizzles + 1;
}

/// `NUM` of the registers that are filled as a block, in words
mod num {
    pub const VIEWPORT_TRANSFORM_0: usize = 8;
    pub const VIEWPORT_TRANSFORM: usize = super::NUM_VIEWPORTS * VIEWPORT_TRANSFORM_0;
    pub const VIEWPORTS: usize = super::NUM_VIEWPORTS * 4;
    pub const SURFACE_CLIP: usize = 2;
    pub const SCISSOR_TEST: usize = super::NUM_VIEWPORTS * 4;
    pub const BLEND_COLOR: usize = 4;
    pub const DEPTH_BOUNDS: usize = 2;
    pub const COLOR_MASK: usize = super::NUM_RENDER_TARGETS;
    pub const BLEND_ENABLE: usize = super::NUM_RENDER_TARGETS;
    pub const BLEND: usize = BLEND_ENABLE_WORD + BLEND_ENABLE;
    pub const BLEND_PER_TARGET: usize = super::NUM_RENDER_TARGETS * 8;
    pub const VERTEX_ATTRIB_FORMAT_0: usize = 1;
    pub const VERTEX_STREAMS_0: usize = 4;

    /// `offsetof(Blend, enable)`, in words
    pub const BLEND_ENABLE_WORD: usize = 9;
}

const NUM_RENDER_TARGETS: usize = 8;
const NUM_VIEWPORTS: usize = 16;
const NUM_VERTEX_ARRAYS: usize = 32;
const NUM_VERTEX_ATTRIBUTES: usize = 32;

fn make_invalidation_flags() -> Flags {
    const INVALIDATION_FLAGS: [u8; 37] = [
        Dirty::Viewports,
        Dirty::Scissors,
        Dirty::DepthBias,
        Dirty::BlendConstants,
        Dirty::DepthBounds,
        Dirty::StencilProperties,
        Dirty::StencilReference,
        Dirty::StencilWriteMask,
        Dirty::StencilCompare,
        Dirty::LineWidth,
        Dirty::CullMode,
        Dirty::DepthBoundsEnable,
        Dirty::DepthTestEnable,
        Dirty::DepthWriteEnable,
        Dirty::DepthCompareOp,
        Dirty::FrontFace,
        Dirty::StencilOp,
        Dirty::StencilTestEnable,
        Dirty::RasterizerDiscardEnable,
        common_dirty::VertexBuffers,
        Dirty::VertexInput,
        Dirty::StateEnable,
        Dirty::PrimitiveRestartEnable,
        Dirty::DepthBiasEnable,
        Dirty::LogicOpEnable,
        Dirty::DepthClampEnable,
        Dirty::AlphaToCoverageEnable,
        Dirty::AlphaToOneEnable,
        Dirty::LineRasterizationMode,
        Dirty::LogicOp,
        Dirty::Blending,
        Dirty::ColorMask,
        Dirty::BlendEquations,
        Dirty::BlendEnable,
        Dirty::ConservativeRasterizationMode,
        Dirty::LineStippleEnable,
        Dirty::LineStippleParams,
    ];
    let mut flags: Flags = [false; 256];
    for flag in INVALIDATION_FLAGS {
        flags[flag as usize] = true;
    }
    for index in common_dirty::VertexBuffer0..=common_dirty::VertexBuffer31 {
        flags[index as usize] = true;
    }
    for index in Dirty::VertexAttribute0..=Dirty::VertexAttribute31 {
        flags[index as usize] = true;
    }
    for index in Dirty::VertexBinding0..=Dirty::VertexBinding31 {
        flags[index as usize] = true;
    }
    flags
}

fn setup_dirty_viewports(tables: &mut Tables) {
    fill_block(&mut tables[0], off::VIEWPORT_TRANSFORM, num::VIEWPORT_TRANSFORM, Dirty::Viewports);
    fill_block(&mut tables[0], off::VIEWPORTS, num::VIEWPORTS, Dirty::Viewports);
    fill_block(&mut tables[1], off::SURFACE_CLIP, num::SURFACE_CLIP, Dirty::Viewports);
    tables[0][off::VIEWPORT_SCALE_OFFSET_ENABLED] = Dirty::Viewports;
    tables[1][off::WINDOW_ORIGIN] = Dirty::Viewports;
}

fn setup_dirty_scissors(tables: &mut Tables) {
    fill_block(&mut tables[0], off::SCISSOR_TEST, num::SCISSOR_TEST, Dirty::Scissors);
}

fn setup_dirty_depth_bias(tables: &mut Tables) {
    let table = &mut tables[0];
    table[off::DEPTH_BIAS] = Dirty::DepthBias;
    table[off::DEPTH_BIAS_CLAMP] = Dirty::DepthBias;
    table[off::SLOPE_SCALE_DEPTH_BIAS] = Dirty::DepthBias;
}

fn setup_dirty_blend_constants(tables: &mut Tables) {
    fill_block(&mut tables[0], off::BLEND_COLOR, num::BLEND_COLOR, Dirty::BlendConstants);
}

fn setup_dirty_depth_bounds(tables: &mut Tables) {
    fill_block(&mut tables[0], off::DEPTH_BOUNDS, num::DEPTH_BOUNDS, Dirty::DepthBounds);
}

fn setup_dirty_stencil_properties(tables: &mut Tables) {
    let mut setup = |position: usize, flag: u8| {
        tables[0][position] = flag;
        tables[1][position] = Dirty::StencilProperties;
    };
    setup(off::STENCIL_FRONT_REF, Dirty::StencilReference);
    setup(off::STENCIL_FRONT_MASK, Dirty::StencilWriteMask);
    setup(off::STENCIL_FRONT_FUNC_MASK, Dirty::StencilCompare);
    setup(off::STENCIL_BACK_REF, Dirty::StencilReference);
    setup(off::STENCIL_BACK_MASK, Dirty::StencilWriteMask);
    setup(off::STENCIL_BACK_FUNC_MASK, Dirty::StencilCompare);
    tables[0][off::STENCIL_TWO_SIDE_ENABLE] = Dirty::StencilProperties;
}

fn setup_dirty_line_width(tables: &mut Tables) {
    tables[0][off::LINE_WIDTH_SMOOTH] = Dirty::LineWidth;
    tables[0][off::LINE_WIDTH_ALIASED] = Dirty::LineWidth;
}

fn setup_dirty_cull_mode(tables: &mut Tables) {
    let table = &mut tables[0];
    table[off::GL_CULL_FACE] = Dirty::CullMode;
    table[off::GL_CULL_TEST_ENABLED] = Dirty::CullMode;
}

fn setup_dirty_state_enable(tables: &mut Tables) {
    let mut setup = |position: usize, flag: u8| {
        tables[0][position] = flag;
        tables[1][position] = Dirty::StateEnable;
    };
    setup(off::DEPTH_BOUNDS_ENABLE, Dirty::DepthBoundsEnable);
    setup(off::DEPTH_TEST_ENABLE, Dirty::DepthTestEnable);
    setup(off::DEPTH_WRITE_ENABLED, Dirty::DepthWriteEnable);
    setup(off::STENCIL_ENABLE, Dirty::StencilTestEnable);
    // primitive_restart.enabled
    setup(off::PRIMITIVE_RESTART, Dirty::PrimitiveRestartEnable);
    setup(off::RASTERIZE_ENABLE, Dirty::RasterizerDiscardEnable);
    setup(off::POLYGON_OFFSET_POINT_ENABLE, Dirty::DepthBiasEnable);
    setup(off::POLYGON_OFFSET_LINE_ENABLE, Dirty::DepthBiasEnable);
    setup(off::POLYGON_OFFSET_FILL_ENABLE, Dirty::DepthBiasEnable);
    // logic_op.enable
    setup(off::LOGIC_OP, Dirty::LogicOpEnable);
    // viewport_clip_control.geometry_clip
    setup(off::VIEWPORT_CLIP_CONTROL, Dirty::DepthClampEnable);
    setup(off::LINE_STIPPLE_ENABLE, Dirty::LineStippleEnable);
    // alpha_to_coverage and alpha_to_one are bits of one word, so the second flag is what stays, as in C++.
    setup(off::ANTI_ALIAS_ALPHA_CONTROL, Dirty::AlphaToCoverageEnable);
    setup(off::ANTI_ALIAS_ALPHA_CONTROL, Dirty::AlphaToOneEnable);
}

fn setup_dirty_depth_compare_op(tables: &mut Tables) {
    tables[0][off::DEPTH_TEST_FUNC] = Dirty::DepthCompareOp;
}

fn setup_dirty_front_face(tables: &mut Tables) {
    let table = &mut tables[0];
    table[off::GL_FRONT_FACE] = Dirty::FrontFace;
    table[off::WINDOW_ORIGIN] = Dirty::FrontFace;
}

fn setup_dirty_stencil_op(tables: &mut Tables) {
    // fail, zfail, zpass and func
    const NUM_STENCIL_OP: usize = 4;
    fill_block(&mut tables[0], off::STENCIL_FRONT_OP, NUM_STENCIL_OP, Dirty::StencilOp);
    fill_block(&mut tables[0], off::STENCIL_BACK_OP, NUM_STENCIL_OP, Dirty::StencilOp);

    // Table 0 is used by StencilProperties
    tables[1][off::STENCIL_TWO_SIDE_ENABLE] = Dirty::StencilOp;
}

fn setup_dirty_blending(tables: &mut Tables) {
    const BLEND_ENABLE: usize = off::BLEND + num::BLEND_ENABLE_WORD;
    tables[0][off::COLOR_MASK_COMMON] = Dirty::Blending;
    tables[1][off::COLOR_MASK_COMMON] = Dirty::ColorMask;
    tables[0][off::BLEND_PER_TARGET_ENABLED] = Dirty::Blending;
    tables[1][off::BLEND_PER_TARGET_ENABLED] = Dirty::BlendEquations;
    fill_block(&mut tables[0], off::COLOR_MASK, num::COLOR_MASK, Dirty::Blending);
    fill_block(&mut tables[1], off::COLOR_MASK, num::COLOR_MASK, Dirty::ColorMask);
    fill_block(&mut tables[0], off::BLEND, num::BLEND, Dirty::Blending);
    fill_block(&mut tables[1], off::BLEND, num::BLEND, Dirty::BlendEquations);
    fill_block(&mut tables[1], BLEND_ENABLE, num::BLEND_ENABLE, Dirty::BlendEnable);
    fill_block(&mut tables[0], off::BLEND_PER_TARGET, num::BLEND_PER_TARGET, Dirty::Blending);
    fill_block(&mut tables[1], off::BLEND_PER_TARGET, num::BLEND_PER_TARGET, Dirty::BlendEquations);
}

fn setup_dirty_special_ops(tables: &mut Tables) {
    // logic_op.op
    tables[0][off::LOGIC_OP + 1] = Dirty::LogicOp;
}

fn setup_dirty_viewport_swizzles(tables: &mut Tables) {
    const SWIZZLE_OFFSET: usize = 6;
    for index in 0..NUM_VIEWPORTS {
        tables[1][off::VIEWPORT_TRANSFORM + index * num::VIEWPORT_TRANSFORM_0 + SWIZZLE_OFFSET] =
            Dirty::ViewportSwizzles;
    }
}

fn setup_dirty_vertex_attributes(tables: &mut Tables) {
    for i in 0..NUM_VERTEX_ATTRIBUTES {
        let offset = off::VERTEX_ATTRIB_FORMAT + i * num::VERTEX_ATTRIB_FORMAT_0;
        fill_block(
            &mut tables[0],
            offset,
            num::VERTEX_ATTRIB_FORMAT_0,
            Dirty::VertexAttribute0 + i as u8,
        );
    }
    fill_block(
        &mut tables[1],
        off::VERTEX_ATTRIB_FORMAT,
        NUM_VERTEX_ATTRIBUTES,
        Dirty::VertexInput,
    );
}

fn setup_dirty_vertex_bindings(tables: &mut Tables) {
    // Do NOT include stride here, it's implicit in VertexBuffer
    const DIVISOR_OFFSET: usize = 3;
    for i in 0..NUM_VERTEX_ARRAYS {
        let flag = Dirty::VertexBinding0 + i as u8;
        let divisor = off::VERTEX_STREAMS + i * num::VERTEX_STREAMS_0 + DIVISOR_OFFSET;
        tables[0][off::VERTEX_STREAM_INSTANCES + i] = Dirty::VertexInput;
        tables[1][off::VERTEX_STREAM_INSTANCES + i] = flag;
        tables[0][divisor] = Dirty::VertexInput;
        tables[1][divisor] = flag;
    }
}

fn setup_raster_modes(tables: &mut Tables) {
    let table = &mut tables[0];
    table[off::LINE_STIPPLE_PARAMS] = Dirty::LineStippleParams;
    table[off::CONSERVATIVE_RASTER_ENABLE] = Dirty::ConservativeRasterizationMode;
    table[off::LINE_ANTI_ALIAS_ENABLE] = Dirty::LineRasterizationMode;
}

const INVALID_TOPOLOGY: PrimitiveTopology = PrimitiveTopology(!0);

#[derive(Clone, Copy, Debug, Default)]
struct StencilProperties {
    r#ref: u32,
    write_mask: u32,
    compare_mask: u32,
}

fn exchange_check<T: PartialEq>(old_value: &mut T, new_value: T) -> bool {
    let result = *old_value != new_value;
    *old_value = new_value;
    result
}

pub struct StateTracker {
    /// The bound channel's flags, or null for `default_flags`. As in C++, the channel's `Maxwell3D` stays where it is
    /// until `clear_channel` or the next `change_channel`.
    flags: *mut Flags,
    default_flags: Flags,
    invalidation_flags: Flags,
    current_topology: PrimitiveTopology,
    two_sided_stencil: bool,
    front: StencilProperties,
    back: StencilProperties,
    stencil_reset: bool,
}

// SAFETY: the flags belong to the channel that the GPU thread, which has the tracker too, works on.
unsafe impl Send for StateTracker {}

impl Default for StateTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl StateTracker {
    #[must_use]
    pub fn new() -> Self {
        Self {
            flags: std::ptr::null_mut(),
            default_flags: [false; 256],
            invalidation_flags: make_invalidation_flags(),
            current_topology: INVALID_TOPOLOGY,
            two_sided_stencil: false,
            front: StencilProperties::default(),
            back: StencilProperties::default(),
            stencil_reset: false,
        }
    }

    /// Swaps the active dirty-flags pointer (`StateTracker::SwapFlags`, `vk_state_tracker.h:311`)
    /// so `GPURender` tracks dynamic state against its per-channel `Maxwell3D` view instead of
    /// `GPUBack`'s engine.
    ///
    /// # Safety
    /// If `new_flags` is non-null, it must remain valid for exclusive access by `StateTracker`
    /// until swapped back.
    pub unsafe fn swap_flags(&mut self, new_flags: *mut Flags) -> *mut Flags {
        std::mem::replace(&mut self.flags, new_flags)
    }

    /// `*flags`
    fn flags(&mut self) -> &mut Flags {
        if self.flags.is_null() {
            return &mut self.default_flags;
        }
        // SAFETY: the bound channel is alive (see the field), and nobody holds its flags across a call into the tracker.
        unsafe { &mut *self.flags }
    }

    pub fn invalidate_command_buffer_state(&mut self) {
        let invalidation_flags = self.invalidation_flags;
        for (flag, invalid) in self.flags().iter_mut().zip(invalidation_flags) {
            *flag |= invalid;
        }
        self.current_topology = INVALID_TOPOLOGY;
        self.stencil_reset = true;
    }

    /// Applies command-buffer invalidation flags directly to a cached `GPURender` shadow view
    /// whose `recording_epoch` predates a `GPUBack` submit/state-invalidation (such as `composite`
    /// or a lent blit/clear).
    pub fn apply_command_buffer_invalidation(&mut self, flags: &mut Flags) {
        for (flag, invalid) in flags.iter_mut().zip(self.invalidation_flags) {
            *flag |= invalid;
        }
        self.current_topology = INVALID_TOPOLOGY;
        self.stencil_reset = true;
    }

    pub fn invalidate_input_state(&mut self) {
        let flags = self.flags();
        flags[Dirty::VertexInput as usize] = true;
        flags[Dirty::PrimitiveRestartEnable as usize] = true;
        for index in common_dirty::VertexBuffer0..=common_dirty::VertexBuffer31 {
            flags[index as usize] = true;
        }
        self.current_topology = INVALID_TOPOLOGY;
    }

    pub fn invalidate_viewports(&mut self) {
        self.flags()[Dirty::Viewports as usize] = true;
    }

    pub fn invalidate_scissors(&mut self) {
        self.flags()[Dirty::Scissors as usize] = true;
    }

    pub fn invalidate_state_enable_flag(&mut self) {
        self.flags()[Dirty::StateEnable as usize] = true;
    }

    pub fn touch_viewports(&mut self) -> bool {
        let dirty_viewports = self.exchange(Dirty::Viewports, false);
        let rescale_viewports = self.exchange(common_dirty::RescaleViewports, false);
        dirty_viewports || rescale_viewports
    }

    pub fn touch_scissors(&mut self) -> bool {
        let dirty_scissors = self.exchange(Dirty::Scissors, false);
        let rescale_scissors = self.exchange(common_dirty::RescaleScissors, false);
        dirty_scissors || rescale_scissors
    }

    pub fn touch_depth_bias(&mut self) -> bool {
        self.exchange(Dirty::DepthBias, false)
            || self.exchange(common_dirty::DepthBiasGlobal, false)
    }

    pub fn touch_blend_constants(&mut self) -> bool {
        self.exchange(Dirty::BlendConstants, false)
    }

    pub fn touch_depth_bounds(&mut self) -> bool {
        self.exchange(Dirty::DepthBounds, false)
    }

    pub fn touch_stencil_properties(&mut self) -> bool {
        self.exchange(Dirty::StencilProperties, false)
    }

    pub fn touch_stencil_reference(&mut self) -> bool {
        self.exchange(Dirty::StencilReference, false)
    }

    pub fn touch_stencil_write_mask(&mut self) -> bool {
        self.exchange(Dirty::StencilWriteMask, false)
    }

    pub fn touch_stencil_compare(&mut self) -> bool {
        self.exchange(Dirty::StencilCompare, false)
    }

    pub fn touch_stencil_side(&mut self, two_sided_stencil_new: bool) -> bool {
        exchange_check(&mut self.two_sided_stencil, two_sided_stencil_new) || self.stencil_reset
    }

    pub fn check_stencil_reference_front(&mut self, new_value: u32) -> bool {
        exchange_check(&mut self.front.r#ref, new_value) || self.stencil_reset
    }

    pub fn check_stencil_reference_back(&mut self, new_value: u32) -> bool {
        exchange_check(&mut self.back.r#ref, new_value) || self.stencil_reset
    }

    pub fn check_stencil_write_mask_front(&mut self, new_value: u32) -> bool {
        exchange_check(&mut self.front.write_mask, new_value) || self.stencil_reset
    }

    pub fn check_stencil_write_mask_back(&mut self, new_value: u32) -> bool {
        exchange_check(&mut self.back.write_mask, new_value) || self.stencil_reset
    }

    pub fn check_stencil_compare_mask_front(&mut self, new_value: u32) -> bool {
        exchange_check(&mut self.front.compare_mask, new_value) || self.stencil_reset
    }

    pub fn check_stencil_compare_mask_back(&mut self, new_value: u32) -> bool {
        exchange_check(&mut self.back.compare_mask, new_value) || self.stencil_reset
    }

    pub const fn clear_stencil_reset(&mut self) {
        self.stencil_reset = false;
    }

    #[must_use]
    pub const fn stencil_reset(&self) -> bool {
        self.stencil_reset
    }

    pub fn touch_line_width(&mut self) -> bool {
        self.exchange(Dirty::LineWidth, false)
    }

    pub fn touch_cull_mode(&mut self) -> bool {
        self.exchange(Dirty::CullMode, false)
    }

    pub fn touch_state_enable(&mut self) -> bool {
        self.exchange(Dirty::StateEnable, false)
    }

    pub fn touch_depth_bounds_test_enable(&mut self) -> bool {
        self.exchange(Dirty::DepthBoundsEnable, false)
    }

    pub fn touch_depth_test_enable(&mut self) -> bool {
        self.exchange(Dirty::DepthTestEnable, false)
    }

    pub fn touch_depth_write_enable(&mut self) -> bool {
        self.exchange(Dirty::DepthWriteEnable, false)
    }

    pub fn touch_primitive_restart_enable(&mut self) -> bool {
        self.exchange(Dirty::PrimitiveRestartEnable, false)
    }

    pub fn touch_rasterizer_discard_enable(&mut self) -> bool {
        self.exchange(Dirty::RasterizerDiscardEnable, false)
    }

    pub fn touch_conservative_rasterization_mode(&mut self) -> bool {
        self.exchange(Dirty::ConservativeRasterizationMode, false)
    }

    pub fn touch_line_stipple_enable(&mut self) -> bool {
        self.exchange(Dirty::LineStippleEnable, false)
    }

    pub fn touch_line_stipple(&mut self) -> bool {
        self.exchange(Dirty::LineStippleParams, false)
    }

    pub fn touch_depth_bias_enable(&mut self) -> bool {
        self.exchange(Dirty::DepthBiasEnable, false)
    }

    pub fn touch_logic_op_enable(&mut self) -> bool {
        self.exchange(Dirty::LogicOpEnable, false)
    }

    pub fn touch_depth_clamp_enable(&mut self) -> bool {
        self.exchange(Dirty::DepthClampEnable, false)
    }

    pub fn touch_alpha_to_coverage_enable(&mut self) -> bool {
        self.exchange(Dirty::AlphaToCoverageEnable, false)
    }

    pub fn touch_alpha_to_one_enable(&mut self) -> bool {
        self.exchange(Dirty::AlphaToOneEnable, false)
    }

    pub fn touch_depth_compare_op(&mut self) -> bool {
        self.exchange(Dirty::DepthCompareOp, false)
    }

    pub fn touch_front_face(&mut self) -> bool {
        self.exchange(Dirty::FrontFace, false)
    }

    pub fn touch_stencil_op(&mut self) -> bool {
        self.exchange(Dirty::StencilOp, false)
    }

    pub fn touch_blending(&mut self) -> bool {
        self.exchange(Dirty::Blending, false)
    }

    pub fn touch_blend_enable(&mut self) -> bool {
        self.exchange(Dirty::BlendEnable, false)
    }

    pub fn touch_blend_equations(&mut self) -> bool {
        self.exchange(Dirty::BlendEquations, false)
    }

    pub fn touch_color_mask(&mut self) -> bool {
        self.exchange(Dirty::ColorMask, false)
    }

    pub fn touch_stencil_test_enable(&mut self) -> bool {
        self.exchange(Dirty::StencilTestEnable, false)
    }

    pub fn touch_logic_op(&mut self) -> bool {
        self.exchange(Dirty::LogicOp, false)
    }

    pub fn touch_line_rasterization_mode(&mut self) -> bool {
        self.exchange(Dirty::LineRasterizationMode, false)
    }

    pub fn change_primitive_topology(&mut self, new_topology: PrimitiveTopology) -> bool {
        let has_changed = self.current_topology != new_topology;
        self.current_topology = new_topology;
        has_changed
    }

    pub fn setup_tables(&mut self, maxwell3d: &mut Maxwell3D) {
        let tables: &mut Tables = &mut maxwell3d.dirty.tables;
        setup_dirty_flags(tables);
        setup_dirty_viewports(tables);
        setup_dirty_scissors(tables);
        setup_dirty_depth_bias(tables);
        setup_dirty_blend_constants(tables);
        setup_dirty_depth_bounds(tables);
        setup_dirty_stencil_properties(tables);
        setup_dirty_line_width(tables);
        setup_dirty_cull_mode(tables);
        setup_dirty_state_enable(tables);
        setup_dirty_depth_compare_op(tables);
        setup_dirty_front_face(tables);
        setup_dirty_stencil_op(tables);
        setup_dirty_blending(tables);
        setup_dirty_viewport_swizzles(tables);
        setup_dirty_vertex_attributes(tables);
        setup_dirty_vertex_bindings(tables);
        setup_dirty_special_ops(tables);
        setup_raster_modes(tables);
    }

    pub const fn change_channel(&mut self, maxwell3d: &mut Maxwell3D) {
        self.flags = &raw mut maxwell3d.dirty.flags;
    }

    /// Stops using the bound channel's flags, for when it goes away.
    pub const fn clear_channel(&mut self) {
        self.flags = std::ptr::null_mut();
    }

    pub fn invalidate_state(&mut self) {
        self.flags().fill(true);
        self.current_topology = INVALID_TOPOLOGY;
        self.stencil_reset = true;
    }

    fn exchange(&mut self, id: u8, new_value: bool) -> bool {
        std::mem::replace(&mut self.flags()[id as usize], new_value)
    }
}
