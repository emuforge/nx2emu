//! Host capabilities that influence IR translation and optimization
//! (ported from upstream `host_translate_info.h`).

/// Resolution scaling parameters used by `rescaling_pass`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ResolutionInfo {
    pub active: bool,
    pub up_scale: u32,
    pub down_shift: u32,
    pub up_factor: f32,
    pub down_factor: f32,
}

impl Default for ResolutionInfo {
    fn default() -> Self {
        Self { active: false, up_scale: 1, down_shift: 0, up_factor: 1.0, down_factor: 1.0 }
    }
}

/// Miscellaneous information about the host device needed during translation.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct HostTranslateInfo {
    /// Minimum alignment supported by the device for SSBOs.
    pub min_ssbo_alignment: u64,
    /// Maximum sampled image descriptors per stage.
    pub max_per_stage_descriptor_sampled_images: u32,
    /// Maximum resources per stage.
    pub max_per_stage_resources: u32,
    /// Maximum storage buffers per stage.
    pub max_per_stage_descriptor_storage_buffers: u32,
    /// Maximum samplers per stage, which combined image samplers also count against.
    pub max_per_stage_descriptor_samplers: u32,
    pub max_descriptor_set_samplers: u32,
    pub max_descriptor_set_uniform_buffers: u32,
    pub max_descriptor_set_uniform_buffers_dynamic: u32,
    pub max_descriptor_set_storage_buffers: u32,
    pub max_descriptor_set_storage_buffers_dynamic: u32,
    pub max_descriptor_set_sampled_images: u32,
    pub max_descriptor_set_storage_images: u32,
    pub max_descriptor_set_input_attachments: u32,
    /// Zero when unknown.
    pub max_compute_shared_memory_size: u32,
    /// True when the device supports 64-bit floats.
    pub support_float64: bool,
    /// True when the device supports 16-bit floats.
    pub support_float16: bool,
    /// True when the device supports 64-bit integers.
    pub support_int64: bool,
    /// True when the device needs DemoteToHelperInvocation reordered.
    pub needs_demote_reorder: bool,
    /// True when the device supports SNORM render buffers.
    pub support_snorm_render_buffer: bool,
    /// True when the device supports Layer output in vertex shaders.
    pub support_viewport_index_layer: bool,
    pub support_viewport_mask: bool,
    /// True when the device supports geometry shader passthrough.
    pub support_geometry_shader_passthrough: bool,
    /// True when the device supports barriers in conditional control flow.
    pub support_conditional_barrier: bool,
    pub single_lane_geometry_subgroups: bool,
    pub support_byte_addressed_r16: bool,
    /// True when a handle read from a table at a per-invocation index may become a descriptor
    /// array of the table's entries.
    pub support_handle_table_arrays: bool,
    /// True when fragment shaders must write depth to disable low-resolution Z culling.
    pub needs_lrz_disable: bool,
    /// True when typeless image reads must declare a format.
    pub needs_typeless_read_formats: bool,
    pub support_storage_image_extended_formats: bool,
    /// Resolution scaling settings (passed explicitly instead of reading global settings).
    pub resolution_info: ResolutionInfo,
    /// Run IR verification pass after translation when true.
    pub renderer_debug: bool,
}

impl HostTranslateInfo {
    pub const DEFAULT_DESCRIPTOR_LIMIT: u32 = 1024;

    /// Bitmask of properties that affect which values translation reads from the environment.
    #[must_use]
    pub const fn environment_read_properties(&self) -> u32 {
        let props = [
            self.support_float64,
            self.support_float16,
            self.support_int64,
            self.support_conditional_barrier,
            self.needs_demote_reorder,
            self.support_geometry_shader_passthrough,
            self.support_viewport_mask,
            self.single_lane_geometry_subgroups,
            self.support_snorm_render_buffer,
            self.support_handle_table_arrays,
        ];
        let mut properties = 0u32;
        let mut i = 0;
        while i < props.len() {
            if props[i] {
                properties |= 1u32 << i;
            }
            i += 1;
        }
        properties
    }

    /// Fills zero descriptor limits with [`Self::DEFAULT_DESCRIPTOR_LIMIT`].
    pub fn apply_descriptor_limit_policy(&mut self) {
        if self.min_ssbo_alignment == 0 {
            self.min_ssbo_alignment = 1;
        }
        Self::apply_fallback(&mut self.max_per_stage_descriptor_sampled_images);
        Self::apply_fallback(&mut self.max_per_stage_resources);
        Self::apply_fallback(&mut self.max_per_stage_descriptor_storage_buffers);
        Self::apply_fallback(&mut self.max_per_stage_descriptor_samplers);
        Self::apply_fallback(&mut self.max_descriptor_set_samplers);
        Self::apply_fallback(&mut self.max_descriptor_set_uniform_buffers);
        Self::apply_fallback(&mut self.max_descriptor_set_uniform_buffers_dynamic);
        Self::apply_fallback(&mut self.max_descriptor_set_storage_buffers);
        Self::apply_fallback(&mut self.max_descriptor_set_storage_buffers_dynamic);
        Self::apply_fallback(&mut self.max_descriptor_set_sampled_images);
        Self::apply_fallback(&mut self.max_descriptor_set_storage_images);
        Self::apply_fallback(&mut self.max_descriptor_set_input_attachments);
    }

    fn apply_fallback(limit: &mut u32) {
        if *limit == 0 {
            *limit = Self::DEFAULT_DESCRIPTOR_LIMIT;
        }
    }
}
