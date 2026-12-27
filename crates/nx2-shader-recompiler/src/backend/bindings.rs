//! Vulkan/SPIR-V descriptor binding counters shared between stages.

/// Running descriptor binding indices updated during SPIR-V emission.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct Bindings {
    /// Unified binding index when `Profile::unified_descriptor_binding` is enabled.
    pub unified: u32,
    /// Constant buffer binding index when bindings are split by type.
    pub uniform_buffer: u32,
    /// Storage buffer binding index when bindings are split by type.
    pub storage_buffer: u32,
    /// Sampled texture binding index when bindings are split by type.
    pub texture: u32,
    /// Storage image binding index when bindings are split by type.
    pub image: u32,
    /// Running texture bit index in the rescaling push constants.
    pub texture_scaling_index: u32,
    /// Running image bit index in the rescaling push constants.
    pub image_scaling_index: u32,
    /// Bindings in descriptor set 1 (`Profile::separate_texture_arrays`).
    pub separate_texture: u32,
}
