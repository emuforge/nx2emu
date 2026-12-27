//! Backend target profile and device capabilities (ported from upstream `profile.h`).

use crate::stage::Stage;

/// Host Vulkan/SPIR-V capability profile controlling code generation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Profile {
    pub supported_spirv: u32,
    pub unified_descriptor_binding: bool,
    /// Graphics stages put large sampled texture arrays in descriptor set 1.
    pub separate_texture_arrays: bool,
    pub support_descriptor_aliasing: bool,
    pub support_int8: bool,
    pub support_uniform_and_storage_buffer_8bit: bool,
    pub support_storage_buffer_8bit: bool,
    pub support_int16: bool,
    pub support_uniform_and_storage_buffer_16bit: bool,
    pub support_storage_buffer_16bit: bool,
    pub support_int64: bool,
    pub support_vertex_instance_id: bool,
    pub support_float_controls: bool,
    pub support_separate_denorm_behavior: bool,
    pub support_separate_rounding_mode: bool,
    pub support_fp16_denorm_preserve: bool,
    /// The device converts to fp16 with round-to-nearest-even when requested.
    pub support_fp16_rounding_rte: bool,
    /// fp16 and fp64 float controls must be set identically (independence 32_BIT_ONLY).
    pub fp16_float_controls_shared_with_fp64: bool,
    /// fp16 float controls can differ from fp32 ones.
    pub fp16_float_controls_independent_of_fp32: bool,
    pub support_fp64_rounding_rte: bool,
    pub support_fp64_denorm_preserve: bool,
    pub support_fp32_denorm_preserve: bool,
    pub support_fp16_denorm_flush: bool,
    pub support_fp32_denorm_flush: bool,
    pub support_fp16_signed_zero_nan_preserve: bool,
    pub support_fp32_signed_zero_nan_preserve: bool,
    pub support_fp64_signed_zero_nan_preserve: bool,
    pub support_explicit_workgroup_layout: bool,
    pub support_workgroup_layout_8bit_access: bool,
    pub support_workgroup_layout_16bit_access: bool,
    pub support_shader_quad_control: bool,
    pub support_maximal_reconvergence: bool,
    pub support_quad_shuffles: bool,
    pub support_vote: bool,
    pub support_shuffle_relative: bool,
    pub supported_subgroup_stages: u32,
    pub support_viewport_index_layer_non_geometry: bool,
    pub support_viewport_mask: bool,
    pub support_typeless_image_loads: bool,
    pub support_demote_to_helper_invocation: bool,
    pub support_int64_atomics: bool,
    pub support_shared_int64_atomics: bool,
    pub support_derivative_control: bool,
    pub support_geometry_shader_passthrough: bool,
    pub support_native_ndc: bool,
    pub support_scaled_attributes: bool,
    pub support_multi_viewport: bool,
    pub support_geometry_streams: bool,
    pub support_sampled_image_array_nonuniform_indexing: bool,
    pub support_storage_image_array_nonuniform_indexing: bool,
    pub support_uniform_texel_buffer_array_nonuniform_indexing: bool,
    pub support_storage_texel_buffer_array_nonuniform_indexing: bool,
    /// Routed global memory accesses pick their storage buffer with OpSelect on a NonUniform
    /// variable pointer instead of one branch per candidate buffer.
    pub select_global_memory_buffer: bool,
    pub route_single_candidates: bool,
    pub warp_size_potentially_larger_than_guest: bool,
    pub lower_left_origin_mode: bool,
    /// Fragment outputs must be declared even if not written to avoid undefined values.
    pub need_declared_frag_colors: bool,
    /// Apply a subpixel offset for ImageGather coordinates when rounding differs from Maxwell.
    pub need_gather_subpixel_offset: bool,
    /// OpFClamp is broken and OpFMax + OpFMin should be used instead.
    pub has_broken_spirv_clamp: bool,
    /// The Position builtin needs to be wrapped in a struct when used as an input.
    pub has_broken_spirv_position_input: bool,
    /// Offset image operands with an unsigned type do not work.
    pub has_broken_unsigned_image_offsets: bool,
    /// Signed instructions with unsigned data types are misinterpreted.
    pub has_broken_signed_operations: bool,
    /// Float controls break when fp16 is enabled.
    pub has_broken_fp16_float_controls: bool,
    /// Shared memory limit for compute shaders in bytes (0 = unknown).
    pub max_compute_shared_memory_size: u32,
    /// Declaring fp32 denorm flush to zero miscompiles on some drivers.
    pub has_broken_fp32_denorm_flush: bool,
    /// Ignores SPIR-V ordered vs unordered using GLSL semantics.
    pub ignore_nan_fp_comparisons: bool,
    /// Broken support for OpVectorExtractDynamic on subgroup mask inputs.
    pub has_broken_spirv_subgroup_mask_vector_extract_dynamic: bool,
    pub has_broken_spirv_subgroup_shuffle: bool,
    pub has_broken_spirv_fragment_shuffle: bool,
    /// Guest HMMA.16816.F16 runs on a native cooperative matrix in compute shaders.
    pub support_cooperative_hmma: bool,
    /// HMMA runs on 16x16x16 cooperative matrices through shared memory.
    pub support_cooperative_hmma_16x16x16: bool,
    /// HMMA runs on 8x8x8 cooperative matrices through shared memory.
    pub support_cooperative_hmma_8x8x8: bool,
    /// HMMA runs through shared memory as one transposed 8x16x16 cooperative matrix product.
    pub support_cooperative_hmma_8x16x16: bool,
    /// Software HMMA reads its operands from shared memory instead of subgroup shuffles.
    pub software_hmma_through_shared_memory: bool,
    pub max_subgroup_size: u32,
    /// Older architectures with broken robust buffer access.
    pub has_broken_robust: bool,
    /// Older drivers where non-inlined global memory search calls miscompile.
    pub has_broken_global_memory_search_call: bool,
    /// Drivers where native mesh shaders must read grid size to preserve user SGPRs.
    pub has_broken_mesh_user_sgprs: bool,
    pub min_ssbo_alignment: u64,
    pub max_user_clip_distances: u32,
    /// Optional SPIR-V emission toggle (replaces the reference `Settings::values.fix_bloom_effects`).
    pub fix_bloom_effects: bool,
    /// Optional SPIR-V loop guard toggle (replaces `disable_shader_loop_safety_checks`).
    pub disable_shader_loop_safety_checks: bool,
}

impl Default for Profile {
    fn default() -> Self {
        Self {
            supported_spirv: 0x0001_0000,
            unified_descriptor_binding: false,
            separate_texture_arrays: false,
            support_descriptor_aliasing: false,
            support_int8: false,
            support_uniform_and_storage_buffer_8bit: false,
            support_storage_buffer_8bit: false,
            support_int16: false,
            support_uniform_and_storage_buffer_16bit: false,
            support_storage_buffer_16bit: false,
            support_int64: false,
            support_vertex_instance_id: false,
            support_float_controls: false,
            support_separate_denorm_behavior: false,
            support_separate_rounding_mode: false,
            support_fp16_denorm_preserve: false,
            support_fp16_rounding_rte: false,
            fp16_float_controls_shared_with_fp64: false,
            fp16_float_controls_independent_of_fp32: false,
            support_fp64_rounding_rte: false,
            support_fp64_denorm_preserve: false,
            support_fp32_denorm_preserve: false,
            support_fp16_denorm_flush: false,
            support_fp32_denorm_flush: false,
            support_fp16_signed_zero_nan_preserve: false,
            support_fp32_signed_zero_nan_preserve: false,
            support_fp64_signed_zero_nan_preserve: false,
            support_explicit_workgroup_layout: false,
            support_workgroup_layout_8bit_access: false,
            support_workgroup_layout_16bit_access: false,
            support_shader_quad_control: false,
            support_maximal_reconvergence: false,
            support_quad_shuffles: false,
            support_vote: false,
            support_shuffle_relative: false,
            supported_subgroup_stages: 0x7F,
            support_viewport_index_layer_non_geometry: false,
            support_viewport_mask: false,
            support_typeless_image_loads: false,
            support_demote_to_helper_invocation: false,
            support_int64_atomics: false,
            support_shared_int64_atomics: false,
            support_derivative_control: false,
            support_geometry_shader_passthrough: false,
            support_native_ndc: false,
            support_scaled_attributes: false,
            support_multi_viewport: false,
            support_geometry_streams: false,
            support_sampled_image_array_nonuniform_indexing: false,
            support_storage_image_array_nonuniform_indexing: false,
            support_uniform_texel_buffer_array_nonuniform_indexing: false,
            support_storage_texel_buffer_array_nonuniform_indexing: false,
            select_global_memory_buffer: false,
            route_single_candidates: false,
            warp_size_potentially_larger_than_guest: false,
            lower_left_origin_mode: false,
            need_declared_frag_colors: false,
            need_gather_subpixel_offset: false,
            has_broken_spirv_clamp: false,
            has_broken_spirv_position_input: false,
            has_broken_unsigned_image_offsets: false,
            has_broken_signed_operations: false,
            has_broken_fp16_float_controls: false,
            max_compute_shared_memory_size: 0,
            has_broken_fp32_denorm_flush: false,
            ignore_nan_fp_comparisons: false,
            has_broken_spirv_subgroup_mask_vector_extract_dynamic: false,
            has_broken_spirv_subgroup_shuffle: false,
            has_broken_spirv_fragment_shuffle: false,
            support_cooperative_hmma: false,
            support_cooperative_hmma_16x16x16: false,
            support_cooperative_hmma_8x8x8: false,
            support_cooperative_hmma_8x16x16: false,
            software_hmma_through_shared_memory: false,
            max_subgroup_size: 0,
            has_broken_robust: false,
            has_broken_global_memory_search_call: false,
            has_broken_mesh_user_sgprs: false,
            min_ssbo_alignment: 0,
            max_user_clip_distances: 0,
            fix_bloom_effects: false,
            disable_shader_loop_safety_checks: false,
        }
    }
}

impl Profile {
    /// Returns true if subgroup operations are supported in `stage`.
    #[must_use]
    pub const fn supports_subgroup_stage(&self, stage: Stage) -> bool {
        (self.supported_subgroup_stages & (1u32 << (stage as u32))) != 0
    }
}
