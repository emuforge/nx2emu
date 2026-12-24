//! `video_core/renderer_vulkan/fixed_pipeline_state` (.h and .cpp) of Lichii.
//!
//! The state is hashed, compared and saved as bytes, so it has the layout of C++. A bit field is a pair of functions, to
//! read and to set it.
//!
//! Left out: the blending of `use_squashed_iterated_blend` (fixed_pipeline_state.cpp:326-333), which one game's settings turn
//! on (core/game_settings.cpp:129).
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-License-Identifier: GPL-2.0-or-later

pub mod disabled_color_aliases;
pub mod vertex_repack;

use std::hash::{Hash, Hasher};
use std::mem::offset_of;

use nx2_gpu::engines::maxwell_3d::Maxwell3D;
use nx2_gpu::engines::maxwell_3d::regs::{
    self as maxwell, NUM_RENDER_TARGETS, NUM_TRANSFORM_FEEDBACK_BUFFERS, NUM_VERTEX_ARRAYS,
    NUM_VERTEX_ATTRIBUTES, NUM_VIEWPORTS, PrimitiveTopology, Regs, StreamOutLayout, blend,
    logic_op, stencil_op, tessellation, vertex_attribute, viewport_clip_control, window_origin,
};
use nx2_gpu::formats::MsaaMode;

use self::disabled_color_aliases::draw_color_formats;
use self::vertex_repack::{repacked_vertex_offset, repacked_vertex_stride, vertex_repack_mask};
use crate::renderer_vulkan::vk_state_tracker::Dirty;
use crate::shader_cache::transform_feedback::{Layout, TransformFeedbackState};
use crate::shader_environment::cityhash::city_hash64;
use crate::shader_environment::log::log_error;

#[derive(Clone, Copy, Debug, Default)]
pub struct DynamicFeatures {
    pub driver_id: u32,
    pub driver_version: u32,
    pub has_extended_dynamic_state: bool,
    pub has_extended_dynamic_state_2: bool,
    pub has_extended_dynamic_state_2_logic_op: bool,
    pub has_extended_dynamic_state_2_patch_control_points: bool,
    pub has_extended_dynamic_state_3_blend: bool,
    pub has_extended_dynamic_state_3_enables: bool,
    pub has_dynamic_state3_depth_clamp_enable: bool,
    pub has_dynamic_state3_logic_op_enable: bool,
    pub has_dynamic_state3_line_stipple_enable: bool,
    pub has_dynamic_vertex_input: bool,
    pub has_static_vertex_repack: bool,
    pub has_color_write_enable: bool,
    pub has_provoking_vertex: bool,
    pub has_provoking_vertex_first_mode: bool,
    pub has_provoking_vertex_last_mode: bool,
    pub has_provoking_vertex_tf_preserve: bool,
}

/// `BitField<position, bits, u32>` of a word: `name()` and `set_name(value)`
macro_rules! bit_fields {
    ($word:ident: $($position:expr, $bits:expr, $get:ident, $set:ident;)*) => {
        $(
            #[must_use]
            pub const fn $get(&self) -> u32 {
                (self.$word >> $position) & ((1 << $bits) - 1)
            }

            pub const fn $set(&mut self, value: u32) {
                let mask = ((1 << $bits) - 1) << $position;
                self.$word = (self.$word & !mask) | ((value << $position) & mask);
            }
        )*
    };
}

/// The factors of `Blend` or `BlendPerTarget`, which have the same names
macro_rules! blend_factors {
    ($blend:expr) => {
        [$blend.color_source, $blend.color_dest, $blend.alpha_source, $blend.alpha_dest]
    };
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(transparent)]
pub struct BlendingAttachment {
    pub raw: u32,
}

impl BlendingAttachment {
    bit_fields! { raw:
        0, 1, mask_r, set_mask_r;
        1, 1, mask_g, set_mask_g;
        2, 1, mask_b, set_mask_b;
        3, 1, mask_a, set_mask_a;
        4, 3, packed_equation_rgb, set_equation_rgb;
        7, 3, packed_equation_a, set_equation_a;
        10, 5, packed_factor_source_rgb, set_factor_source_rgb;
        15, 5, packed_factor_dest_rgb, set_factor_dest_rgb;
        20, 5, packed_factor_source_a, set_factor_source_a;
        25, 5, packed_factor_dest_a, set_factor_dest_a;
        30, 1, enable, set_enable;
    }

    pub fn refresh(&mut self, regs: &Regs, index: usize) {
        let mask = &regs.color_mask[if regs.color_mask_common != 0 { 0 } else { index }];

        self.raw = 0;
        self.set_mask_r(mask.r());
        self.set_mask_g(mask.g());
        self.set_mask_b(mask.b());
        self.set_mask_a(mask.a());

        if regs.blend.enable[index] == 0 {
            return;
        }
        let mut setup_blend = |color_op, alpha_op, factors: [blend::Factor; 4]| {
            self.set_equation_rgb(FixedPipelineState::pack_blend_equation(color_op));
            self.set_equation_a(FixedPipelineState::pack_blend_equation(alpha_op));
            self.set_factor_source_rgb(FixedPipelineState::pack_blend_factor(factors[0]));
            self.set_factor_dest_rgb(FixedPipelineState::pack_blend_factor(factors[1]));
            self.set_factor_source_a(FixedPipelineState::pack_blend_factor(factors[2]));
            self.set_factor_dest_a(FixedPipelineState::pack_blend_factor(factors[3]));
            self.set_enable(1);
        };
        if regs.blend_per_target_enabled != 0 {
            let src = &regs.blend_per_target[index];
            setup_blend(src.color_op, src.alpha_op, blend_factors!(src));
            return;
        }
        let src = &regs.blend;
        setup_blend(src.color_op, src.alpha_op, blend_factors!(src));
    }

    #[must_use]
    pub const fn mask(&self) -> [bool; 4] {
        [self.mask_r() != 0, self.mask_g() != 0, self.mask_b() != 0, self.mask_a() != 0]
    }

    #[must_use]
    pub fn equation_rgb(&self) -> blend::Equation {
        FixedPipelineState::unpack_blend_equation(self.packed_equation_rgb())
    }

    #[must_use]
    pub fn equation_alpha(&self) -> blend::Equation {
        FixedPipelineState::unpack_blend_equation(self.packed_equation_a())
    }

    #[must_use]
    pub fn source_rgb_factor(&self) -> blend::Factor {
        FixedPipelineState::unpack_blend_factor(self.packed_factor_source_rgb())
    }

    #[must_use]
    pub fn dest_rgb_factor(&self) -> blend::Factor {
        FixedPipelineState::unpack_blend_factor(self.packed_factor_dest_rgb())
    }

    #[must_use]
    pub fn source_alpha_factor(&self) -> blend::Factor {
        FixedPipelineState::unpack_blend_factor(self.packed_factor_source_a())
    }

    #[must_use]
    pub fn dest_alpha_factor(&self) -> blend::Factor {
        FixedPipelineState::unpack_blend_factor(self.packed_factor_dest_a())
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(transparent)]
pub struct VertexAttribute {
    pub raw: u32,
}

impl VertexAttribute {
    bit_fields! { raw:
        0, 1, enabled, set_enabled;
        1, 5, buffer, set_buffer;
        6, 14, offset, set_offset;
        20, 3, raw_type, set_type;
        23, 6, raw_size, set_size;
    }

    #[must_use]
    pub const fn type_(&self) -> vertex_attribute::Type {
        vertex_attribute::Type(self.raw_type())
    }

    #[must_use]
    pub const fn size(&self) -> vertex_attribute::Size {
        vertex_attribute::Size(self.raw_size())
    }
}

/// `StencilFace<Position>`: the 12 bits of a face
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StencilFace {
    raw: u32,
}

impl StencilFace {
    bit_fields! { raw:
        0, 3, packed_stencil_fail, set_action_stencil_fail;
        3, 3, packed_depth_fail, set_action_depth_fail;
        6, 3, packed_depth_pass, set_action_depth_pass;
        9, 3, packed_test_func, set_test_func;
    }

    #[must_use]
    pub fn action_stencil_fail(&self) -> stencil_op::Op {
        FixedPipelineState::unpack_stencil_op(self.packed_stencil_fail())
    }

    #[must_use]
    pub fn action_depth_fail(&self) -> stencil_op::Op {
        FixedPipelineState::unpack_stencil_op(self.packed_depth_fail())
    }

    #[must_use]
    pub fn action_depth_pass(&self) -> stencil_op::Op {
        FixedPipelineState::unpack_stencil_op(self.packed_depth_pass())
    }

    #[must_use]
    pub fn test_func(&self) -> maxwell::ComparisonOp {
        FixedPipelineState::unpack_comparison_op(self.packed_test_func())
    }

    fn pack(op: &maxwell::StencilOp) -> Self {
        let mut face = Self::default();
        face.set_action_stencil_fail(FixedPipelineState::pack_stencil_op(op.fail));
        face.set_action_depth_fail(FixedPipelineState::pack_stencil_op(op.zfail));
        face.set_action_depth_pass(FixedPipelineState::pack_stencil_op(op.zpass));
        face.set_test_func(FixedPipelineState::pack_comparison_op(op.func));
        face
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(C)]
pub struct DynamicState {
    pub raw1: u32,
    pub raw2: u32,
}

impl DynamicState {
    bit_fields! { raw1:
        0, 2, packed_cull_face, set_cull_face;
        2, 1, cull_enable, set_cull_enable;
        3, 1, primitive_restart_enable, set_primitive_restart_enable;
        4, 1, depth_bias_enable, set_depth_bias_enable;
        5, 1, rasterize_enable, set_rasterize_enable;
        6, 4, logic_op, set_logic_op;
        10, 1, logic_op_enable, set_logic_op_enable;
        11, 1, depth_clamp_disabled, set_depth_clamp_disabled;
        12, 1, line_stipple_enable, set_line_stipple_enable;
    }
    bit_fields! { raw2:
        0, 12, raw_front, set_front;
        12, 12, raw_back, set_back;
        24, 1, stencil_enable, set_stencil_enable;
        25, 1, depth_write_enable, set_depth_write_enable;
        26, 1, depth_bounds_enable, set_depth_bounds_enable;
        27, 1, depth_test_enable, set_depth_test_enable;
        28, 1, packed_front_face, set_front_face;
        29, 3, packed_depth_test_func, set_depth_test_func;
    }

    #[must_use]
    pub const fn front(&self) -> StencilFace {
        StencilFace { raw: self.raw_front() }
    }

    #[must_use]
    pub const fn back(&self) -> StencilFace {
        StencilFace { raw: self.raw_back() }
    }

    pub fn refresh(&mut self, regs: &Regs) {
        let mut packed_front_face = FixedPipelineState::pack_front_face(regs.gl_front_face);
        if regs.window_origin.flip_y() != 0 {
            // Flip front face
            packed_front_face = 1u32.wrapping_sub(packed_front_face);
        }

        let front = StencilFace::pack(&regs.stencil_front_op);
        self.set_front(front.raw);
        if regs.stencil_two_side_enable != 0 {
            self.set_back(StencilFace::pack(&regs.stencil_back_op).raw);
        } else {
            self.set_back(front.raw);
        }
        self.set_stencil_enable(regs.stencil_enable);
        self.set_depth_write_enable(regs.depth_write_enabled);
        self.set_depth_bounds_enable(regs.depth_bounds_enable);
        self.set_depth_test_enable(regs.depth_test_enable);
        self.set_front_face(packed_front_face);
        self.set_depth_test_func(FixedPipelineState::pack_comparison_op(regs.depth_test_func));
        self.set_cull_face(FixedPipelineState::pack_cull_face(regs.gl_cull_face));
        self.set_cull_enable(u32::from(regs.gl_cull_test_enabled != 0));
    }

    pub fn refresh2(
        &mut self,
        regs: &Regs,
        topology: PrimitiveTopology,
        base_features_supported: bool,
    ) {
        self.set_logic_op(FixedPipelineState::pack_logic_op(regs.logic_op.op));

        if base_features_supported {
            return;
        }

        let enabled_lut = [
            regs.polygon_offset_point_enable,
            regs.polygon_offset_line_enable,
            regs.polygon_offset_fill_enable,
        ];
        let class = POLYGON_OFFSET_ENABLE_LUT[topology.0 as usize];

        self.set_rasterize_enable(u32::from(regs.rasterize_enable != 0));
        self.set_primitive_restart_enable(u32::from(regs.primitive_restart.enabled != 0));
        self.set_depth_bias_enable(u32::from(enabled_lut[class] != 0));
    }

    pub fn refresh3(&mut self, regs: &Regs, features: &DynamicFeatures) {
        use viewport_clip_control::GeometryClip;
        if !features.has_dynamic_state3_logic_op_enable {
            self.set_logic_op_enable(u32::from(regs.logic_op.enable != 0));
        }
        if !features.has_dynamic_state3_depth_clamp_enable {
            self.set_depth_clamp_disabled(u32::from(matches!(
                regs.viewport_clip_control.geometry_clip(),
                GeometryClip::Passthrough | GeometryClip::FrustumXYZ | GeometryClip::FrustumZ
            )));
        }
        if !features.has_dynamic_state3_line_stipple_enable {
            self.set_line_stipple_enable(regs.line_stipple_enable);
        }
    }

    #[must_use]
    pub fn depth_test_func(&self) -> maxwell::ComparisonOp {
        FixedPipelineState::unpack_comparison_op(self.packed_depth_test_func())
    }

    #[must_use]
    pub fn cull_face(&self) -> maxwell::CullFace {
        FixedPipelineState::unpack_cull_face(self.packed_cull_face())
    }

    #[must_use]
    pub const fn front_face(&self) -> maxwell::FrontFace {
        FixedPipelineState::unpack_front_face(self.packed_front_face())
    }
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct FixedPipelineState {
    pub raw1: u32,
    pub raw2: u32,
    pub color_formats: [u8; NUM_RENDER_TARGETS],

    pub driver_id: u32,
    pub driver_version: u32,
    pub alpha_test_ref: u32,
    pub point_size: u32,

    pub viewport_swizzles: [u16; NUM_VIEWPORTS],
    /// Used with VK_EXT_vertex_input_dynamic_state; without it these are the `enabled_divisors`.
    pub attribute_types: u64,

    pub dynamic_state: DynamicState,
    pub attachments: [BlendingAttachment; NUM_RENDER_TARGETS],
    pub attributes: [VertexAttribute; NUM_VERTEX_ATTRIBUTES],
    pub binding_divisors: [u32; NUM_VERTEX_ARRAYS],
    /// Vertex stride is a 12 bits value, we have 4 bits to spare per element
    pub vertex_strides: [u16; NUM_VERTEX_ARRAYS],

    pub xfb_state: TransformFeedbackState,

    pub depth_bounds_min: u32,
    pub depth_bounds_max: u32,

    pub line_stipple_factor: u32,
    pub line_stipple_pattern: u32,
}
// The sum of the fields: no byte of it is padding.
const _: () = assert!(
    size_of::<FixedPipelineState>()
        == 32 + 32 + 8 + 8 + 32 + 128 + 128 + 64 + size_of::<TransformFeedbackState>() + 16
        && size_of::<TransformFeedbackState>() == 48 + 512
);

impl Default for FixedPipelineState {
    /// All bytes 0
    fn default() -> Self {
        Self {
            raw1: 0,
            raw2: 0,
            color_formats: [0; NUM_RENDER_TARGETS],
            driver_id: 0,
            driver_version: 0,
            alpha_test_ref: 0,
            point_size: 0,
            viewport_swizzles: [0; NUM_VIEWPORTS],
            attribute_types: 0,
            dynamic_state: DynamicState::default(),
            attachments: [BlendingAttachment::default(); NUM_RENDER_TARGETS],
            attributes: [VertexAttribute::default(); NUM_VERTEX_ATTRIBUTES],
            binding_divisors: [0; NUM_VERTEX_ARRAYS],
            vertex_strides: [0; NUM_VERTEX_ARRAYS],
            xfb_state: TransformFeedbackState {
                layouts: [Layout::default(); NUM_TRANSFORM_FEEDBACK_BUFFERS],
                varyings: [[StreamOutLayout { raw: 0 }; 32]; NUM_TRANSFORM_FEEDBACK_BUFFERS],
            },
            depth_bounds_min: 0,
            depth_bounds_max: 0,
            line_stipple_factor: 0,
            line_stipple_pattern: 0,
        }
    }
}

const POINT: usize = 0;
const LINE: usize = 1;
const POLYGON: usize = 2;
const POLYGON_OFFSET_ENABLE_LUT: [usize; 15] = [
    POINT,   // Points
    LINE,    // Lines
    LINE,    // LineLoop
    LINE,    // LineStrip
    POLYGON, // Triangles
    POLYGON, // TriangleStrip
    POLYGON, // TriangleFan
    POLYGON, // Quads
    POLYGON, // QuadStrip
    POLYGON, // Polygon
    LINE,    // LinesAdjacency
    LINE,    // LineStripAdjacency
    POLYGON, // TrianglesAdjacency
    POLYGON, // TriangleStripAdjacency
    POLYGON, // Patches
];

const TOPOLOGY_CLASS_REPRESENTATIVE_LUT: [PrimitiveTopology; 15] = [
    PrimitiveTopology::Points,             // Points
    PrimitiveTopology::Lines,              // Lines
    PrimitiveTopology::LineLoop,           // LineLoop
    PrimitiveTopology::LineStrip,          // LineStrip
    PrimitiveTopology::Triangles,          // Triangles
    PrimitiveTopology::Triangles,          // TriangleStrip
    PrimitiveTopology::Triangles,          // TriangleFan
    PrimitiveTopology::Triangles,          // Quads
    PrimitiveTopology::Triangles,          // QuadStrip
    PrimitiveTopology::Triangles,          // Polygon
    PrimitiveTopology::LinesAdjacency,     // LinesAdjacency
    PrimitiveTopology::LinesAdjacency,     // LineStripAdjacency
    PrimitiveTopology::TrianglesAdjacency, // TrianglesAdjacency
    PrimitiveTopology::TrianglesAdjacency, // TriangleStripAdjacency
    PrimitiveTopology::Patches,            // Patches
];

fn is_dual_source_blend_factor(factor: blend::Factor) -> bool {
    use blend::Factor as F;
    matches!(
        factor,
        F::Source1Color_D3D
            | F::OneMinusSource1Color_D3D
            | F::Source1Alpha_D3D
            | F::OneMinusSource1Alpha_D3D
            | F::Source1Color_GL
            | F::OneMinusSource1Color_GL
            | F::Source1Alpha_GL
            | F::OneMinusSource1Alpha_GL
    )
}

fn refresh_xfb_state(state: &mut TransformFeedbackState, regs: &Regs) {
    for (layout, control) in state.layouts.iter_mut().zip(&regs.transform_feedback.controls) {
        *layout = Layout {
            stream: control.stream,
            varying_count: control.varying_count,
            stride: control.stride,
        };
    }
    state.varyings = regs.stream_out_layout;
}

impl FixedPipelineState {
    bit_fields! { raw1:
        0, 1, extended_dynamic_state, set_extended_dynamic_state;
        1, 1, extended_dynamic_state_2, set_extended_dynamic_state_2;
        2, 1, extended_dynamic_state_2_logic_op, set_extended_dynamic_state_2_logic_op;
        3, 1, extended_dynamic_state_3_blend, set_extended_dynamic_state_3_blend;
        4, 1, extended_dynamic_state_3_enables, set_extended_dynamic_state_3_enables;
        5, 1, dynamic_vertex_input, set_dynamic_vertex_input;
        6, 1, xfb_enabled, set_xfb_enabled;
        7, 1, ndc_minus_one_to_one, set_ndc_minus_one_to_one;
        8, 2, polygon_mode, set_polygon_mode;
        10, 2, tessellation_primitive, set_tessellation_primitive;
        12, 2, tessellation_spacing, set_tessellation_spacing;
        14, 1, tessellation_clockwise, set_tessellation_clockwise;
        15, 5, patch_control_points_minus_one, set_patch_control_points_minus_one;
        20, 1, color_write_enable_dynamic, set_color_write_enable_dynamic;
        21, 1, attachment0_dual_source_blend, set_attachment0_dual_source_blend;
        24, 4, raw_topology, set_topology;
        28, 4, raw_msaa_mode, set_msaa_mode;
    }
    bit_fields! { raw2:
        1, 3, alpha_test_func, set_alpha_test_func;
        4, 1, early_z, set_early_z;
        5, 1, depth_enabled, set_depth_enabled;
        6, 5, depth_format, set_depth_format;
        11, 1, y_negate, set_y_negate;
        12, 1, provoking_vertex_last, set_provoking_vertex_last;
        13, 1, conservative_raster_enable, set_conservative_raster_enable;
        14, 1, smooth_lines, set_smooth_lines;
        15, 1, alpha_to_coverage_enabled, set_alpha_to_coverage_enabled;
        16, 1, alpha_to_one_enabled, set_alpha_to_one_enabled;
        17, 3, app_stage, set_app_stage;
    }

    #[must_use]
    pub const fn topology(&self) -> PrimitiveTopology {
        PrimitiveTopology(self.raw_topology())
    }

    #[must_use]
    pub const fn msaa_mode(&self) -> MsaaMode {
        MsaaMode(self.raw_msaa_mode())
    }

    /// The other name of `attribute_types`, without dynamic vertex input
    #[must_use]
    pub const fn enabled_divisors(&self) -> u64 {
        self.attribute_types
    }

    /// `Attachment0DualSourceBlend`: whether attachment 0 uses a dual-source blend factor (in the key even with EDS3 blend).
    #[must_use]
    pub fn attachment0_dual_source_blend_of(regs: &Regs) -> bool {
        if regs.blend.enable[0] == 0 {
            return false;
        }
        let factors = if regs.blend_per_target_enabled != 0 {
            blend_factors!(regs.blend_per_target[0])
        } else {
            blend_factors!(regs.blend)
        };
        factors.into_iter().any(is_dual_source_blend_factor)
    }

    /// attribute_types as the registers give it: with VK_EXT_vertex_input_dynamic_state, all that
    /// the vertex attribute formats put in the key.
    #[must_use]
    pub fn dynamic_attribute_types(regs: &Regs) -> u64 {
        const LUT: [u32; 8] = [
            0, // Invalid
            1, // SignedNorm
            1, // UnsignedNorm
            2, // SignedInt
            3, // UnsignedInt
            1, // UnsignedScaled
            1, // SignedScaled
            1, // Float
        ];
        let mut types = 0;
        for (i, attribute) in regs.vertex_attrib_format.iter().enumerate() {
            let mask = if attribute.constant() != 0 { 0 } else { 3 };
            let type_ = LUT[attribute.r#type().0 as usize];
            types |= u64::from(type_ & mask) << (i * 2);
        }
        types
    }

    pub fn refresh(&mut self, maxwell3d: &mut Maxwell3D, features: &DynamicFeatures) {
        let topology = maxwell3d.draw_manager.draw_state.topology;
        let engine_state = maxwell3d.engine_state as u32;
        let flags = &mut maxwell3d.dirty.flags;
        let regs = &*maxwell3d.regs;

        self.driver_id = features.driver_id;
        self.driver_version = features.driver_version;

        self.raw1 = 0;
        self.set_extended_dynamic_state(u32::from(features.has_extended_dynamic_state));
        self.set_extended_dynamic_state_2(u32::from(features.has_extended_dynamic_state_2));
        self.set_extended_dynamic_state_2_logic_op(u32::from(
            features.has_extended_dynamic_state_2_logic_op,
        ));
        self.set_extended_dynamic_state_3_blend(u32::from(
            features.has_extended_dynamic_state_3_blend,
        ));
        self.set_extended_dynamic_state_3_enables(u32::from(
            features.has_extended_dynamic_state_3_enables,
        ));
        self.set_color_write_enable_dynamic(u32::from(features.has_color_write_enable));
        self.set_dynamic_vertex_input(u32::from(features.has_dynamic_vertex_input));
        self.set_xfb_enabled(u32::from(regs.transform_feedback_enabled != 0));
        self.set_ndc_minus_one_to_one(u32::from(
            regs.depth_mode == maxwell::DepthMode::MinusOneToOne,
        ));
        self.set_polygon_mode(Self::pack_polygon_mode(regs.polygon_mode_front));
        let params = &regs.tessellation.params;
        self.set_tessellation_primitive(params.domain_type().0);
        self.set_tessellation_spacing(params.spacing().0);
        self.set_tessellation_clockwise(u32::from(
            params.output_primitives() == tessellation::OutputPrimitives::Triangles_CW,
        ));
        // The field holds 1..32 points; an unset (0) or oversized register would wrap or truncate.
        self.set_patch_control_points_minus_one(regs.patch_vertices.clamp(1, 32) - 1);
        let can_collapse_topology_class =
            features.has_extended_dynamic_state && features.has_extended_dynamic_state_2;
        self.set_topology(if can_collapse_topology_class {
            TOPOLOGY_CLASS_REPRESENTATIVE_LUT[topology.0 as usize].0
        } else {
            topology.0
        });
        self.set_msaa_mode(regs.anti_alias_samples_mode.0);
        self.set_attachment0_dual_source_blend(u32::from(Self::attachment0_dual_source_blend_of(
            regs,
        )));

        self.raw2 = 0;

        let test_func = if regs.alpha_test_enabled != 0 {
            regs.alpha_test_func
        } else {
            maxwell::ComparisonOp::Always_GL
        };
        self.set_alpha_test_func(Self::pack_comparison_op(test_func));
        self.set_early_z(u32::from(regs.mandated_early_z != 0));
        self.set_depth_enabled(u32::from(regs.zeta_enable != 0));
        self.set_depth_format(regs.zeta.format.0);
        self.set_y_negate(u32::from(regs.window_origin.mode() != window_origin::Mode::UpperLeft));

        let mut use_last_provoking_vertex = false;
        let supports_first_mode = features.has_provoking_vertex_first_mode;
        let supports_last_mode = features.has_provoking_vertex_last_mode;
        let transform_feedback_active = regs.transform_feedback_enabled != 0;

        if features.has_provoking_vertex && (supports_first_mode || supports_last_mode) {
            use_last_provoking_vertex = regs.provoking_vertex == maxwell::ProvokingVertex::Last;

            if transform_feedback_active && !features.has_provoking_vertex_tf_preserve {
                use_last_provoking_vertex = false;
            }

            if use_last_provoking_vertex && !supports_last_mode {
                use_last_provoking_vertex = false;
            } else if !use_last_provoking_vertex && !supports_first_mode {
                use_last_provoking_vertex = true;
            }
        }

        self.set_provoking_vertex_last(u32::from(use_last_provoking_vertex));
        self.set_conservative_raster_enable(u32::from(regs.conservative_raster_enable != 0));
        self.set_smooth_lines(u32::from(regs.line_anti_alias_enable != 0));
        let alpha_control = &regs.anti_alias_alpha_control;
        self.set_alpha_to_coverage_enabled(u32::from(alpha_control.alpha_to_coverage() != 0));
        self.set_alpha_to_one_enabled(u32::from(alpha_control.alpha_to_one() != 0));
        self.set_app_stage(engine_state);

        self.depth_bounds_min = regs.depth_bounds[0] as u32;
        self.depth_bounds_max = regs.depth_bounds[1] as u32;

        self.line_stipple_factor = regs.line_stipple_params.factor();
        self.line_stipple_pattern = regs.line_stipple_params.pattern();

        self.color_formats = draw_color_formats(regs);
        // The reference is part of the pipeline only while the test compares with it: a game can
        // animate the register with the test off (text fading in and out), which made a new
        // pipeline, translated on the GPU thread, for every value (~84% of its runtime pipelines).
        // Other titles fade with the test on, moving the reference by less than one step of 8-bit
        // alpha per frame. Rounding it to 1/255 keeps those fades to one pipeline per step that
        // the textures can tell apart, instead of one per frame and a new set every run.
        let packed_alpha_test = self.alpha_test_func();
        let compares = packed_alpha_test
            != Self::pack_comparison_op(maxwell::ComparisonOp::Never_GL)
            && packed_alpha_test != Self::pack_comparison_op(maxwell::ComparisonOp::Always_GL);
        self.alpha_test_ref =
            if compares { ((regs.alpha_test_ref * 255.0).round() / 255.0).to_bits() } else { 0 };
        self.point_size = regs.point_size.to_bits();

        if flags[Dirty::VertexInput as usize] {
            if features.has_dynamic_vertex_input {
                // Dirty flag will be reset by the command buffer update
                self.attribute_types = Self::dynamic_attribute_types(regs);
            } else {
                flags[Dirty::VertexInput as usize] = false;
                self.attribute_types = 0;
                for index in 0..NUM_VERTEX_ARRAYS {
                    let is_enabled = regs.vertex_stream_instances.is_instancing_enabled(index);
                    self.binding_divisors[index] =
                        if is_enabled { regs.vertex_streams[index].frequency } else { 0 };
                    self.attribute_types |= u64::from(is_enabled) << index;
                }
                for (attribute, input) in
                    self.attributes.iter_mut().zip(&regs.vertex_attrib_format)
                {
                    attribute.raw = 0;
                    attribute.set_enabled(u32::from(input.constant() == 0));
                    attribute.set_buffer(input.buffer());
                    attribute.set_offset(input.offset());
                    attribute.set_type(input.r#type().0);
                    attribute.set_size(input.size().0);
                }
            }
        }
        if flags[Dirty::ViewportSwizzles as usize] {
            flags[Dirty::ViewportSwizzles as usize] = false;
            for (swizzle, viewport) in
                self.viewport_swizzles.iter_mut().zip(&regs.viewport_transform)
            {
                *swizzle = viewport.swizzle.raw as u16;
            }
        }
        self.dynamic_state = DynamicState::default();
        if self.extended_dynamic_state() == 0 {
            self.dynamic_state.refresh(regs);
            for (stride, stream) in self.vertex_strides.iter_mut().zip(&regs.vertex_streams) {
                *stride = stream.stride() as u16;
            }
        }
        if self.extended_dynamic_state_2_logic_op() == 0 {
            let base_features_supported = self.extended_dynamic_state_2() != 0;
            self.dynamic_state.refresh2(regs, topology, base_features_supported);
        }
        if self.extended_dynamic_state_3_blend() == 0 {
            // Always rebuilt: a blend register written without raising Dirty::Blending (native
            // Switch 2 command paths) left a stale state in the key (Ocarina forest fog drawn
            // without blending = black screen on GPUs without dynamic blend state, e.g. AMD).
            flags[Dirty::Blending as usize] = false;
            let write_enable_dynamic = self.color_write_enable_dynamic() != 0;
            for (index, attachment) in self.attachments.iter_mut().enumerate() {
                attachment.refresh(regs, index);
                if write_enable_dynamic && attachment.mask() == [false; 4] {
                    attachment.set_mask_r(1);
                    attachment.set_mask_g(1);
                    attachment.set_mask_b(1);
                    attachment.set_mask_a(1);
                }
            }
        }
        self.dynamic_state.refresh3(regs, features);
        if self.xfb_enabled() != 0 {
            refresh_xfb_state(&mut self.xfb_state, regs);
        }
        if self.dynamic_vertex_input() == 0 && features.has_static_vertex_repack {
            let repack_mask = vertex_repack_mask(regs);
            // Refresh from guest values even when only the stride changed: offsets must not accumulate.
            for (attribute, input) in self.attributes.iter_mut().zip(&regs.vertex_attrib_format) {
                attribute.set_offset(repacked_vertex_offset(
                    repack_mask,
                    input.buffer(),
                    input.offset(),
                ));
            }
            for (binding, stride) in self.vertex_strides.iter_mut().enumerate() {
                *stride = repacked_vertex_stride(
                    repack_mask,
                    binding as u32,
                    regs.vertex_streams[binding].stride(),
                ) as u16;
            }
        }
    }

    /// The bytes of the key that `size` says count
    #[must_use]
    pub fn bytes(&self) -> &[u8] {
        // SAFETY: the structure is `repr(C)` and has no padding, and `size` is not more than it has.
        unsafe { std::slice::from_raw_parts(std::ptr::from_ref(self).cast(), self.size()) }
    }

    /// `Hash`
    #[must_use]
    pub fn hash_value(&self) -> u64 {
        city_hash64(self.bytes())
    }

    /// `Size`
    #[must_use]
    pub const fn size(&self) -> usize {
        if self.xfb_enabled() != 0 {
            // When transform feedback is enabled, use the whole struct
            return size_of::<Self>();
        }
        if self.dynamic_vertex_input() != 0 && self.extended_dynamic_state_3_blend() != 0 {
            return offset_of!(Self, attachments);
        }
        if self.dynamic_vertex_input() != 0 {
            // Exclude dynamic state
            return offset_of!(Self, attributes);
        }
        if self.extended_dynamic_state() != 0 {
            // Exclude dynamic state
            return offset_of!(Self, vertex_strides);
        }
        // Default
        offset_of!(Self, xfb_state)
    }

    #[must_use]
    pub const fn dynamic_attribute_type(&self, index: usize) -> u32 {
        (self.attribute_types >> (index * 2)) as u32 & 0b11
    }

    #[must_use]
    pub const fn pack_comparison_op(op: maxwell::ComparisonOp) -> u32 {
        // OpenGL enums go from 0x200 to 0x207 and the others from 1 to 8
        // If we subtract 0x200 to OpenGL enums and 1 to the others we get a 0-7 range.
        // Perfect for a hash.
        op.0.wrapping_sub(if op.0 >= 0x200 { 0x200 } else { 1 })
    }

    #[must_use]
    pub const fn unpack_comparison_op(packed: u32) -> maxwell::ComparisonOp {
        // Read pack_comparison_op for the logic behind this.
        maxwell::ComparisonOp(packed + 1)
    }

    #[must_use]
    pub fn pack_stencil_op(op: stencil_op::Op) -> u32 {
        use stencil_op::Op;
        match op {
            Op::Zero_D3D | Op::Zero_GL => 1,
            Op::Replace_D3D | Op::Replace_GL => 2,
            Op::IncrSaturate_D3D | Op::IncrSaturate_GL => 3,
            Op::DecrSaturate_D3D | Op::DecrSaturate_GL => 4,
            Op::Invert_D3D | Op::Invert_GL => 5,
            Op::Incr_D3D | Op::Incr_GL => 6,
            Op::Decr_D3D | Op::Decr_GL => 7,
            // Keep_D3D, Keep_GL and any other value
            _ => 0,
        }
    }

    #[must_use]
    pub const fn unpack_stencil_op(packed: u32) -> stencil_op::Op {
        use stencil_op::Op;
        const LUT: [Op; 8] = [
            Op::Keep_D3D,
            Op::Zero_D3D,
            Op::Replace_D3D,
            Op::IncrSaturate_D3D,
            Op::DecrSaturate_D3D,
            Op::Invert_D3D,
            Op::Incr_D3D,
            Op::Decr_D3D,
        ];
        LUT[packed as usize]
    }

    #[must_use]
    pub const fn pack_cull_face(cull: maxwell::CullFace) -> u32 {
        // FrontAndBack is 0x408, by subtracting 0x406 in it we get 2.
        // Individual cull faces are in 0x404 and 0x405, subtracting 0x404 we get 0 and 1.
        cull.0.wrapping_sub(if cull.0 == 0x408 { 0x406 } else { 0x404 })
    }

    #[must_use]
    pub const fn unpack_cull_face(packed: u32) -> maxwell::CullFace {
        const LUT: [maxwell::CullFace; 3] =
            [maxwell::CullFace::Front, maxwell::CullFace::Back, maxwell::CullFace::FrontAndBack];
        LUT[packed as usize]
    }

    #[must_use]
    pub const fn pack_front_face(face: maxwell::FrontFace) -> u32 {
        face.0.wrapping_sub(0x900)
    }

    #[must_use]
    pub const fn unpack_front_face(packed: u32) -> maxwell::FrontFace {
        maxwell::FrontFace(packed + 0x900)
    }

    #[must_use]
    pub const fn pack_polygon_mode(mode: maxwell::PolygonMode) -> u32 {
        mode.0.wrapping_sub(0x1B00)
    }

    #[must_use]
    pub const fn unpack_polygon_mode(packed: u32) -> maxwell::PolygonMode {
        maxwell::PolygonMode(packed + 0x1B00)
    }

    #[must_use]
    pub const fn pack_logic_op(op: logic_op::Op) -> u32 {
        op.0.wrapping_sub(0x1500)
    }

    #[must_use]
    pub const fn unpack_logic_op(packed: u32) -> logic_op::Op {
        logic_op::Op(packed + 0x1500)
    }

    #[must_use]
    pub fn pack_blend_equation(equation: blend::Equation) -> u32 {
        use blend::Equation as E;
        match equation {
            E::Subtract_D3D | E::Subtract_GL => 1,
            E::ReverseSubtract_D3D | E::ReverseSubtract_GL => 2,
            E::Min_D3D | E::Min_GL => 3,
            E::Max_D3D | E::Max_GL => 4,
            // Add_D3D, Add_GL and any other value
            _ => 0,
        }
    }

    #[must_use]
    pub const fn unpack_blend_equation(packed: u32) -> blend::Equation {
        use blend::Equation as E;
        const LUT: [E; 5] =
            [E::Add_D3D, E::Subtract_D3D, E::ReverseSubtract_D3D, E::Min_D3D, E::Max_D3D];
        LUT[packed as usize]
    }

    #[must_use]
    pub fn pack_blend_factor(factor: blend::Factor) -> u32 {
        use blend::Factor as F;
        match factor {
            F::Zero_D3D | F::Zero_GL => 0,
            F::One_D3D | F::One_GL => 1,
            F::SourceColor_D3D | F::SourceColor_GL => 2,
            F::OneMinusSourceColor_D3D | F::OneMinusSourceColor_GL => 3,
            F::SourceAlpha_D3D | F::SourceAlpha_GL => 4,
            F::OneMinusSourceAlpha_D3D | F::OneMinusSourceAlpha_GL => 5,
            F::DestAlpha_D3D | F::DestAlpha_GL => 6,
            F::OneMinusDestAlpha_D3D | F::OneMinusDestAlpha_GL => 7,
            F::DestColor_D3D | F::DestColor_GL => 8,
            F::OneMinusDestColor_D3D | F::OneMinusDestColor_GL => 9,
            F::SourceAlphaSaturate_D3D | F::SourceAlphaSaturate_GL => 10,
            F::Source1Color_D3D | F::Source1Color_GL => 11,
            F::OneMinusSource1Color_D3D | F::OneMinusSource1Color_GL => 12,
            F::Source1Alpha_D3D | F::Source1Alpha_GL => 13,
            F::OneMinusSource1Alpha_D3D | F::OneMinusSource1Alpha_GL => 14,
            F::BlendFactor_D3D | F::ConstantColor_GL => 15,
            F::OneMinusBlendFactor_D3D | F::OneMinusConstantColor_GL => 16,
            F::BothSourceAlpha_D3D | F::ConstantAlpha_GL => 17,
            F::OneMinusBothSourceAlpha_D3D | F::OneMinusConstantAlpha_GL => 18,
            _ => {
                log_error!("Unknown blend factor {}", factor.0);
                0
            }
        }
    }

    #[must_use]
    pub const fn unpack_blend_factor(packed: u32) -> blend::Factor {
        use blend::Factor as F;
        const LUT: [F; 19] = [
            F::Zero_D3D,
            F::One_D3D,
            F::SourceColor_D3D,
            F::OneMinusSourceColor_D3D,
            F::SourceAlpha_D3D,
            F::OneMinusSourceAlpha_D3D,
            F::DestAlpha_D3D,
            F::OneMinusDestAlpha_D3D,
            F::DestColor_D3D,
            F::OneMinusDestColor_D3D,
            F::SourceAlphaSaturate_D3D,
            F::Source1Color_D3D,
            F::OneMinusSource1Color_D3D,
            F::Source1Alpha_D3D,
            F::OneMinusSource1Alpha_D3D,
            F::BlendFactor_D3D,
            F::OneMinusBlendFactor_D3D,
            F::BothSourceAlpha_D3D,
            F::OneMinusBothSourceAlpha_D3D,
        ];
        LUT[packed as usize]
    }
}

impl PartialEq for FixedPipelineState {
    fn eq(&self, other: &Self) -> bool {
        // `memcmp` over this state's size: the words that `size` reads are among the first compared.
        let size = self.size();
        self.raw1 == other.raw1 && self.bytes() == &other.whole_bytes()[..size]
    }
}
impl Eq for FixedPipelineState {}

impl Hash for FixedPipelineState {
    fn hash<H: Hasher>(&self, state: &mut H) {
        state.write_u64(self.hash_value());
    }
}

impl FixedPipelineState {
    fn whole_bytes(&self) -> &[u8] {
        // SAFETY: the structure is `repr(C)` and has no padding.
        unsafe {
            std::slice::from_raw_parts(std::ptr::from_ref(self).cast(), size_of::<Self>())
        }
    }
}
