//! The upstream reference: `video_core/vulkan_common/vulkan_device.h`, `vulkan_device.cpp`, and in modules of their own `descriptor_limits.h`,
//! `device_buffer_pool.h`, `graphics_pipeline_library_policy.h`, `push_descriptor_policy.h` and `integrated_vram_cap.h`.
//!
//! SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
//! SPDX-License-Identifier: GPL-3.0-or-later
//! SPDX-License-Identifier: GPL-2.0-or-later
//!
//! Left out: what NVIDIA's DLSS, AMD's FSR 4 and the guest's HMMA on the host's matrices ask of a device, Nsight Aftermath,
//! `GPU::Logging`, the address map (`NX2EMU_FAULT_MAP`), the patched Adreno driver on Android, `VK_KHR_present_id2` with
//! `VK_KHR_present_wait2`, which `ash` 0.38 does not have, and the timing of memory calls for `NX2EMU_STUTTER_TRACE`.

use std::collections::BTreeSet;
use std::ffi::{CStr, CString, c_int, c_void};
use std::io::Write as _;
use std::ops::Deref;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};
use std::time::Duration;

use ash::prelude::VkResult;
use ash::vk;

use self::descriptor_limits::{
    SampledDescriptorLimits, core_sampled_descriptor_limits,
    update_after_bind_sampled_descriptor_limits,
};
use self::device_buffer_pool::{
    DEFAULT_SEPARATE_POOL_BLOCK_SIZE, select_device_buffer_pool_block_size,
};
use self::graphics_pipeline_library_policy::can_use_fast_linked_graphics_pipeline_library;
use self::integrated_vram_cap::select_integrated_vram_cap;
use self::pipeline_binary::{
    PhysicalDevicePipelineBinaryFeaturesKHR, PhysicalDevicePipelineBinaryPropertiesKHR,
};
use self::push_descriptor_policy::should_disable_push_descriptors;
use self::settings::{ExtendedDynamicState, MeshShaderMode};
use super::vma;
use super::vulkan_wrapper::{
    self as vkw, DeviceDispatch, InstanceDispatch, PhysicalDevice, Queue, log_error, log_info,
    log_warning,
};
use crate::common::settings::{self as common_settings, VramUsageMode};

const GIB: u64 = 1 << 30;

/// The settings that only the reference device reads, with their defaults on the desktop (`common/settings.h`).
pub mod settings {
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum ExtendedDynamicState {
        Disabled,
        Eds1,
        Eds2,
        Eds3,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum MeshShaderMode {
        Automatic,
        Native,
        Compute,
    }

    /// `settings.h:750`
    pub const ENABLE_COMPUTE_PIPELINES: bool = false;
    /// `settings.h:835`
    pub const EMULATE_BGR565: bool = false;
    /// `settings.h:865`
    pub const DYNA_STATE: ExtendedDynamicState = ExtendedDynamicState::Eds2;
    /// `settings.h:884`
    pub const VERTEX_INPUT_DYNAMIC_STATE: bool = true;
    /// `settings.h:892`
    pub const MESH_SHADERS: MeshShaderMode = MeshShaderMode::Automatic;
    /// `settings.h:895`
    pub const RENDERER_DEBUG: bool = false;
    /// `settings.h:896`
    pub const RENDERER_SHADER_FEEDBACK: bool = false;
    /// `settings.h:898`
    pub const USE_GRAPHICS_PIPELINE_LIBRARY: bool = true;
    /// `CurrentProgramIsSwitch2()`: this emulator runs nothing else.
    pub const CURRENT_PROGRAM_IS_SWITCH2: bool = true;
}

/// `Common::FS::EdenPath::ShaderDir`, where the pipeline cache of the device is kept. The app sets it before it opens a device;
/// without one the cache starts empty and is not saved, as in C++ when the folder cannot be made.
pub static SHADER_DIR: OnceLock<PathBuf> = OnceLock::new();

fn on(value: vk::Bool32) -> bool {
    value != vk::FALSE
}

/// Extension names that `ash` does not have, or not under a constant.
const KHR_ROBUSTNESS_2_NAME: &CStr = c"VK_KHR_robustness2";
const KHR_MAINTENANCE7_NAME: &CStr = c"VK_KHR_maintenance7";
const KHR_MAINTENANCE8_NAME: &CStr = c"VK_KHR_maintenance8";
const KHR_PIPELINE_BINARY_NAME: &CStr = c"VK_KHR_pipeline_binary";

/// `VK_KHR_pipeline_binary`, as the Vulkan specification has it: `ash` 0.38 does not know it yet.
pub mod pipeline_binary {
    use std::ffi::c_void;

    use ash::vk;

    #[repr(C)]
    #[derive(Clone, Copy, Debug)]
    pub struct PhysicalDevicePipelineBinaryFeaturesKHR {
        pub s_type: vk::StructureType,
        pub p_next: *mut c_void,
        pub pipeline_binaries: vk::Bool32,
    }

    // SAFETY: the structure begins as all of Vulkan's do, and this is its type.
    unsafe impl vk::TaggedStructure for PhysicalDevicePipelineBinaryFeaturesKHR {
        const STRUCTURE_TYPE: vk::StructureType = vk::StructureType::from_raw(1_000_483_000);
    }

    impl Default for PhysicalDevicePipelineBinaryFeaturesKHR {
        fn default() -> Self {
            Self {
                s_type: <Self as vk::TaggedStructure>::STRUCTURE_TYPE,
                p_next: std::ptr::null_mut(),
                pipeline_binaries: vk::FALSE,
            }
        }
    }

    #[repr(C)]
    #[derive(Clone, Copy, Debug)]
    pub struct PhysicalDevicePipelineBinaryPropertiesKHR {
        pub s_type: vk::StructureType,
        pub p_next: *mut c_void,
        pub pipeline_binary_internal_cache: vk::Bool32,
        pub pipeline_binary_internal_cache_control: vk::Bool32,
        pub pipeline_binary_prefers_internal_cache: vk::Bool32,
        pub pipeline_binary_precompiled_internal_cache: vk::Bool32,
        pub pipeline_binary_compressed_data: vk::Bool32,
    }

    // SAFETY: as above.
    unsafe impl vk::TaggedStructure for PhysicalDevicePipelineBinaryPropertiesKHR {
        const STRUCTURE_TYPE: vk::StructureType = vk::StructureType::from_raw(1_000_483_004);
    }

    // SAFETY: the specification lets it extend `VkPhysicalDeviceProperties2`.
    unsafe impl vk::ExtendsPhysicalDeviceProperties2 for PhysicalDevicePipelineBinaryPropertiesKHR {}

    impl Default for PhysicalDevicePipelineBinaryPropertiesKHR {
        fn default() -> Self {
            Self {
                s_type: <Self as vk::TaggedStructure>::STRUCTURE_TYPE,
                p_next: std::ptr::null_mut(),
                pipeline_binary_internal_cache: vk::FALSE,
                pipeline_binary_internal_cache_control: vk::FALSE,
                pipeline_binary_prefers_internal_cache: vk::FALSE,
                pipeline_binary_precompiled_internal_cache: vk::FALSE,
                pipeline_binary_compressed_data: vk::FALSE,
            }
        }
    }

    // SAFETY: the pointers are only followed by the driver, during the calls that they are linked for.
    unsafe impl Send for PhysicalDevicePipelineBinaryFeaturesKHR {}
    // SAFETY: as above.
    unsafe impl Sync for PhysicalDevicePipelineBinaryFeaturesKHR {}
    // SAFETY: as above.
    unsafe impl Send for PhysicalDevicePipelineBinaryPropertiesKHR {}
    // SAFETY: as above.
    unsafe impl Sync for PhysicalDevicePipelineBinaryPropertiesKHR {}
}

/// The start that all structures of a chain have in common.
fn base<T: vk::TaggedStructure>(data: &mut T) -> &mut vk::BaseOutStructure<'static> {
    // SAFETY: a tagged structure begins with its type and the pointer to the next one.
    unsafe { &mut *std::ptr::from_mut(data).cast() }
}

/// A structure whose type is 0 is not part of the chain, as C++ has them until it links them.
const NOT_CHAINED: vk::StructureType = vk::StructureType::from_raw(0);

/// `SetNext`, for a structure that is part of the chain.
///
/// # Safety
/// `next` points at the `p_next` of the chain's last structure.
unsafe fn set_next<T: vk::TaggedStructure>(next: &mut *mut *mut c_void, data: &mut T) {
    let data = base(data);
    if data.s_type == NOT_CHAINED {
        return;
    }
    data.p_next = std::ptr::null_mut();
    let data: *mut vk::BaseOutStructure<'static> = data;
    // SAFETY: by the caller's word.
    unsafe {
        **next = data.cast();
        *next = (&raw mut (*data).p_next).cast();
    }
}

/// The lists of features and extensions (`FOR_EACH_VK_FEATURE_*`, `FOR_EACH_VK_EXTENSION`).
macro_rules! vk_lists {
    (
        features { $($set:ident { $($name:expr, $feature:ty, $var:ident;)* })* }
        extensions { $($extension_name:expr, $extension_var:ident;)* }
    ) => {
        #[derive(Clone, Debug, Default)]
        pub struct Extensions {
            $($(pub $var: bool,)*)*
            $(pub $extension_var: bool,)*
        }

        impl Extensions {
            $(
                /// Loads the extensions of these features, as far as they are supported.
                fn $set(
                    &mut self,
                    supported: &BTreeSet<CString>,
                    loaded: &mut BTreeSet<&'static CStr>,
                ) {
                    $(
                        if supported.contains($name) {
                            loaded.insert($name);
                            self.$var = true;
                        }
                    )*
                }
            )*

            fn others(
                &mut self,
                supported: &BTreeSet<CString>,
                loaded: &mut BTreeSet<&'static CStr>,
            ) {
                $(
                    if supported.contains($extension_name) {
                        loaded.insert($extension_name);
                        self.$extension_var = true;
                    }
                )*
            }
        }

        pub struct Features {
            $($(pub $var: $feature,)*)*
            pub features: vk::PhysicalDeviceFeatures,

            // Fields of `Device` in C++. They are here because they are part of the same chain.
            pub features2: vk::PhysicalDeviceFeatures2<'static>,
            pub device_fault_features: vk::PhysicalDeviceFaultFeaturesEXT<'static>,
            pub present_id_features: vk::PhysicalDevicePresentIdFeaturesKHR<'static>,
            pub present_wait_features: vk::PhysicalDevicePresentWaitFeaturesKHR<'static>,
            /// Enabled as the driver reports them (VK_KHR_portability_subset devices only).
            pub portability_subset_features: vk::PhysicalDevicePortabilitySubsetFeaturesKHR<'static>,
        }

        impl Features {
            fn new() -> Self {
                let mut features = Self {
                    $($($var: Default::default(),)*)*
                    features: Default::default(),
                    features2: Default::default(),
                    device_fault_features: Default::default(),
                    present_id_features: Default::default(),
                    present_wait_features: Default::default(),
                    portability_subset_features: Default::default(),
                };
                $($(base(&mut features.$var).s_type = NOT_CHAINED;)*)*
                features.device_fault_features.s_type = NOT_CHAINED;
                features.present_id_features.s_type = NOT_CHAINED;
                features.present_wait_features.s_type = NOT_CHAINED;
                features.portability_subset_features.s_type = NOT_CHAINED;
                features
            }

            $(
                /// Puts these features in the chain: all of them, or those whose extension is loaded.
                fn $set(&mut self, extensions: Option<&Extensions>) {
                    $(
                        if extensions.is_none_or(|extensions| extensions.$var) {
                            base(&mut self.$var).s_type =
                                <$feature as vk::TaggedStructure>::STRUCTURE_TYPE;
                        }
                    )*
                }
            )*

            /// Links the chain and gives its head. C++ links it once and keeps it, as its device does not move. Here it is
            /// linked for each call.
            fn link(&mut self) -> *mut vk::PhysicalDeviceFeatures2<'static> {
                self.features2.p_next = std::ptr::null_mut();
                let mut next = &raw mut self.features2.p_next;
                // SAFETY: each call moves `next` to the last structure, and all of them are fields of `self`.
                unsafe {
                    $($(set_next(&mut next, &mut self.$var);)*)*
                    set_next(&mut next, &mut self.device_fault_features);
                    set_next(&mut next, &mut self.present_id_features);
                    set_next(&mut next, &mut self.present_wait_features);
                    set_next(&mut next, &mut self.portability_subset_features);
                }
                &raw mut self.features2
            }
        }
    };
}

vk_lists! {
    features {
        // Vulkan version in the name describes the minimum version required for feature availability. If the Vulkan version is
        // lower than the required version, the named extension is required.
        feature_1_1 {
            vk::KHR_16BIT_STORAGE_NAME, vk::PhysicalDevice16BitStorageFeatures<'static>, bit16_storage;
            vk::KHR_SHADER_ATOMIC_INT64_NAME, vk::PhysicalDeviceShaderAtomicInt64Features<'static>, shader_atomic_int64;
            vk::KHR_SHADER_DRAW_PARAMETERS_NAME, vk::PhysicalDeviceShaderDrawParametersFeatures<'static>, shader_draw_parameters;
            vk::KHR_SHADER_FLOAT16_INT8_NAME, vk::PhysicalDeviceShaderFloat16Int8Features<'static>, shader_float16_int8;
            vk::KHR_UNIFORM_BUFFER_STANDARD_LAYOUT_NAME, vk::PhysicalDeviceUniformBufferStandardLayoutFeatures<'static>, uniform_buffer_standard_layout;
            vk::KHR_VARIABLE_POINTERS_NAME, vk::PhysicalDeviceVariablePointersFeatures<'static>, variable_pointer;
        }
        // The features which may be used by the implementation and require an extension here.
        feature_ext {
            vk::EXT_BORDER_COLOR_SWIZZLE_NAME, vk::PhysicalDeviceBorderColorSwizzleFeaturesEXT<'static>, border_color_swizzle;
            vk::EXT_COLOR_WRITE_ENABLE_NAME, vk::PhysicalDeviceColorWriteEnableFeaturesEXT<'static>, color_write_enable;
            vk::EXT_CUSTOM_BORDER_COLOR_NAME, vk::PhysicalDeviceCustomBorderColorFeaturesEXT<'static>, custom_border_color;
            vk::EXT_DEPTH_BIAS_CONTROL_NAME, vk::PhysicalDeviceDepthBiasControlFeaturesEXT<'static>, depth_bias_control;
            vk::EXT_DEPTH_CLIP_CONTROL_NAME, vk::PhysicalDeviceDepthClipControlFeaturesEXT<'static>, depth_clip_control;
            vk::EXT_DESCRIPTOR_BUFFER_NAME, vk::PhysicalDeviceDescriptorBufferFeaturesEXT<'static>, descriptor_buffer;
            vk::EXT_EXTENDED_DYNAMIC_STATE_NAME, vk::PhysicalDeviceExtendedDynamicStateFeaturesEXT<'static>, extended_dynamic_state;
            vk::EXT_EXTENDED_DYNAMIC_STATE2_NAME, vk::PhysicalDeviceExtendedDynamicState2FeaturesEXT<'static>, extended_dynamic_state2;
            vk::EXT_EXTENDED_DYNAMIC_STATE3_NAME, vk::PhysicalDeviceExtendedDynamicState3FeaturesEXT<'static>, extended_dynamic_state3;
            vk::EXT_GRAPHICS_PIPELINE_LIBRARY_NAME, vk::PhysicalDeviceGraphicsPipelineLibraryFeaturesEXT<'static>, graphics_pipeline_library;
            vk::EXT_IMAGE_COMPRESSION_CONTROL_NAME, vk::PhysicalDeviceImageCompressionControlFeaturesEXT<'static>, image_compression_control;
            vk::EXT_4444_FORMATS_NAME, vk::PhysicalDevice4444FormatsFeaturesEXT<'static>, format_a4b4g4r4;
            vk::EXT_INDEX_TYPE_UINT8_NAME, vk::PhysicalDeviceIndexTypeUint8FeaturesKHR<'static>, index_type_uint8;
            vk::EXT_LINE_RASTERIZATION_NAME, vk::PhysicalDeviceLineRasterizationFeaturesKHR<'static>, line_rasterization;
            vk::EXT_MESH_SHADER_NAME, vk::PhysicalDeviceMeshShaderFeaturesEXT<'static>, mesh_shader;
            vk::EXT_PRIMITIVE_TOPOLOGY_LIST_RESTART_NAME, vk::PhysicalDevicePrimitiveTopologyListRestartFeaturesEXT<'static>, primitive_topology_list_restart;
            vk::EXT_PROVOKING_VERTEX_NAME, vk::PhysicalDeviceProvokingVertexFeaturesEXT<'static>, provoking_vertex;
            vk::EXT_ROBUSTNESS2_NAME, vk::PhysicalDeviceRobustness2FeaturesEXT<'static>, robustness2;
            vk::EXT_TEXEL_BUFFER_ALIGNMENT_NAME, vk::PhysicalDeviceTexelBufferAlignmentFeaturesEXT<'static>, texel_buffer_alignment;
            vk::EXT_TRANSFORM_FEEDBACK_NAME, vk::PhysicalDeviceTransformFeedbackFeaturesEXT<'static>, transform_feedback;
            vk::EXT_VERTEX_INPUT_DYNAMIC_STATE_NAME, vk::PhysicalDeviceVertexInputDynamicStateFeaturesEXT<'static>, vertex_input_dynamic_state;
            vk::KHR_COOPERATIVE_MATRIX_NAME, vk::PhysicalDeviceCooperativeMatrixFeaturesKHR<'static>, cooperative_matrix;
            vk::KHR_MAINTENANCE5_NAME, vk::PhysicalDeviceMaintenance5FeaturesKHR<'static>, maintenance5;
            vk::KHR_MAINTENANCE6_NAME, vk::PhysicalDeviceMaintenance6FeaturesKHR<'static>, maintenance6;
            KHR_PIPELINE_BINARY_NAME, PhysicalDevicePipelineBinaryFeaturesKHR, pipeline_binary;
            vk::KHR_PIPELINE_EXECUTABLE_PROPERTIES_NAME, vk::PhysicalDevicePipelineExecutablePropertiesFeaturesKHR<'static>, pipeline_executable_properties;
            vk::KHR_SHADER_QUAD_CONTROL_NAME, vk::PhysicalDeviceShaderQuadControlFeaturesKHR<'static>, shader_quad_control;
            vk::KHR_SHADER_MAXIMAL_RECONVERGENCE_NAME, vk::PhysicalDeviceShaderMaximalReconvergenceFeaturesKHR<'static>, shader_maximal_reconvergence;
            vk::KHR_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_NAME, vk::PhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR<'static>, workgroup_memory_explicit_layout;
        }
        feature_1_2 {
            vk::EXT_DESCRIPTOR_INDEXING_NAME, vk::PhysicalDeviceDescriptorIndexingFeatures<'static>, descriptor_indexing;
            vk::EXT_HOST_QUERY_RESET_NAME, vk::PhysicalDeviceHostQueryResetFeatures<'static>, host_query_reset;
            vk::KHR_8BIT_STORAGE_NAME, vk::PhysicalDevice8BitStorageFeatures<'static>, bit8_storage;
            vk::KHR_BUFFER_DEVICE_ADDRESS_NAME, vk::PhysicalDeviceBufferDeviceAddressFeatures<'static>, buffer_device_address;
            vk::KHR_TIMELINE_SEMAPHORE_NAME, vk::PhysicalDeviceTimelineSemaphoreFeatures<'static>, timeline_semaphore;
            vk::KHR_VULKAN_MEMORY_MODEL_NAME, vk::PhysicalDeviceVulkanMemoryModelFeatures<'static>, vulkan_memory_model;
        }
        feature_1_3 {
            vk::EXT_IMAGE_ROBUSTNESS_NAME, vk::PhysicalDeviceImageRobustnessFeatures<'static>, robust_image_access;
            vk::EXT_SHADER_DEMOTE_TO_HELPER_INVOCATION_NAME, vk::PhysicalDeviceShaderDemoteToHelperInvocationFeatures<'static>, shader_demote_to_helper_invocation;
            vk::EXT_SUBGROUP_SIZE_CONTROL_NAME, vk::PhysicalDeviceSubgroupSizeControlFeatures<'static>, subgroup_size_control;
            vk::KHR_MAINTENANCE4_NAME, vk::PhysicalDeviceMaintenance4Features<'static>, maintenance4;
            vk::KHR_SYNCHRONIZATION2_NAME, vk::PhysicalDeviceSynchronization2Features<'static>, synchronization2;
        }
    }
    // Miscellaneous extensions which may be used by the implementation here.
    extensions {
        vk::EXT_ASTC_DECODE_MODE_NAME, astc_decode_mode;
        vk::EXT_CONDITIONAL_RENDERING_NAME, conditional_rendering;
        vk::EXT_CONSERVATIVE_RASTERIZATION_NAME, conservative_rasterization;
        vk::EXT_DEPTH_RANGE_UNRESTRICTED_NAME, depth_range_unrestricted;
        vk::EXT_HDR_METADATA_NAME, hdr_metadata;
        vk::EXT_MEMORY_BUDGET_NAME, memory_budget;
        vk::EXT_ROBUSTNESS2_NAME, robustness_2;
        vk::EXT_SAMPLER_FILTER_MINMAX_NAME, sampler_filter_minmax;
        vk::EXT_SHADER_STENCIL_EXPORT_NAME, shader_stencil_export;
        vk::EXT_SHADER_VIEWPORT_INDEX_LAYER_NAME, shader_viewport_index_layer;
        vk::EXT_TOOLING_INFO_NAME, tooling_info;
        vk::EXT_VERTEX_ATTRIBUTE_DIVISOR_NAME, vertex_attribute_divisor;
        vk::KHR_CREATE_RENDERPASS2_NAME, create_renderpass2;
        vk::KHR_DEPTH_STENCIL_RESOLVE_NAME, depth_stencil_resolve;
        vk::KHR_DRAW_INDIRECT_COUNT_NAME, draw_indirect_count;
        vk::KHR_DRIVER_PROPERTIES_NAME, driver_properties;
        // Not in the upstream reference: share.rs hands pictures to other programs with these.
        vk::KHR_EXTERNAL_MEMORY_FD_NAME, external_memory_fd;
        vk::KHR_EXTERNAL_SEMAPHORE_FD_NAME, external_semaphore_fd;
        vk::EXT_EXTERNAL_MEMORY_DMA_BUF_NAME, external_memory_dma_buf;
        vk::KHR_PIPELINE_LIBRARY_NAME, pipeline_library;
        vk::KHR_PUSH_DESCRIPTOR_NAME, push_descriptor;
        vk::KHR_SAMPLER_MIRROR_CLAMP_TO_EDGE_NAME, sampler_mirror_clamp_to_edge;
        vk::KHR_SHADER_FLOAT_CONTROLS_NAME, shader_float_controls;
        vk::KHR_SPIRV_1_4_NAME, spirv_1_4;
        vk::KHR_SWAPCHAIN_NAME, swapchain;
        vk::KHR_SWAPCHAIN_MUTABLE_FORMAT_NAME, swapchain_mutable_format;
        vk::KHR_IMAGE_FORMAT_LIST_NAME, image_format_list;
        vk::KHR_MAINTENANCE1_NAME, maintenance1;
        vk::KHR_MAINTENANCE2_NAME, maintenance2;
        vk::KHR_MAINTENANCE3_NAME, maintenance3;
        KHR_MAINTENANCE7_NAME, maintenance7;
        KHR_MAINTENANCE8_NAME, maintenance8;
        vk::NV_DEVICE_DIAGNOSTICS_CONFIG_NAME, device_diagnostics_config;
        vk::NV_GEOMETRY_SHADER_PASSTHROUGH_NAME, geometry_shader_passthrough;
        vk::NV_VIEWPORT_ARRAY2_NAME, viewport_array2;
        vk::NV_VIEWPORT_SWIZZLE_NAME, viewport_swizzle;
        vk::EXT_FILTER_CUBIC_NAME, filter_cubic;
        vk::IMG_FILTER_CUBIC_NAME, filter_cubic_img;
        vk::QCOM_FILTER_CUBIC_WEIGHTS_NAME, filter_cubic_weights;
    }
}

/// Extensions which must be supported. (`FOR_EACH_VK_MANDATORY_EXTENSION`)
const MANDATORY_EXTENSIONS: [&CStr; 4] = [
    vk::EXT_VERTEX_ATTRIBUTE_DIVISOR_NAME,
    vk::KHR_DRIVER_PROPERTIES_NAME,
    vk::KHR_SAMPLER_MIRROR_CLAMP_TO_EDGE_NAME,
    vk::KHR_SHADER_FLOAT_CONTROLS_NAME,
];

/// Extensions where the absence of the extension may result in a degraded experience. (`FOR_EACH_VK_RECOMMENDED_EXTENSION`)
const RECOMMENDED_EXTENSIONS: [&CStr; 15] = [
    vk::EXT_CONDITIONAL_RENDERING_NAME,
    vk::EXT_CONSERVATIVE_RASTERIZATION_NAME,
    vk::EXT_DEPTH_BIAS_CONTROL_NAME,
    vk::EXT_DEPTH_RANGE_UNRESTRICTED_NAME,
    vk::EXT_EXTENDED_DYNAMIC_STATE_NAME,
    vk::EXT_EXTENDED_DYNAMIC_STATE2_NAME,
    vk::EXT_EXTENDED_DYNAMIC_STATE3_NAME,
    vk::EXT_EXTERNAL_MEMORY_HOST_NAME,
    vk::EXT_4444_FORMATS_NAME,
    vk::EXT_LINE_RASTERIZATION_NAME,
    vk::EXT_ROBUSTNESS2_NAME,
    vk::EXT_VERTEX_INPUT_DYNAMIC_STATE_NAME,
    vk::NV_GEOMETRY_SHADER_PASSTHROUGH_NAME,
    vk::NV_VIEWPORT_ARRAY2_NAME,
    vk::NV_VIEWPORT_SWIZZLE_NAME,
];

/// Names of features beside whether the device has them.
macro_rules! feature_names {
    ($features:expr; $($feature:ident.$name:ident,)*) => {
        [$((stringify!($name), on($features.$feature.$name)),)*]
    };
}

/// Format usage descriptor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FormatType {
    Linear,
    Optimal,
    Buffer,
}

/// Subgroup size of the guest emulated hardware (Nvidia has 32 threads per subgroup).
pub const GUEST_WARP_SIZE: u32 = 32;

/// The most push descriptors the upstream reference puts in one set on MoltenVK.
///
/// MoltenVK reports maxPushDescriptors as maxPerStageResources (287 on Apple GPUs: 31 buffers and 256 textures), but it binds a
/// push descriptor set one Metal slot per descriptor, and a stage has 31 buffer slots. MoltenVK takes slot 0 for push constants,
/// and slots from the top for itself: 4 implicit buffers in compute (27 to 30); in graphics, vertex buffers from slot 30 down and
/// up to 8 implicit buffers below them. A set within the reported limit can then need slots that do not exist, and its pipeline
/// fails ("goes above the limit 31", KhronosGroup/MoltenVK#2908).
///
/// The limit counts every descriptor and only buffers take buffer slots, so 16 holds a push set to 16 buffer slots: a compute
/// stage keeps 10 slots spare, and a graphics stage fits 6 vertex buffers with all 8 implicit buffers in use (1 + 16 + 6 + 8 =
/// 31). One limit covers both kinds of pipeline, and a larger one would fit compute but take the slots graphics needs for vertex
/// buffers. Older patched MoltenVK builds reported the same 16 (a MoltenVK patch, lost in later versions).
pub const MOLTEN_VK_MAX_PUSH_DESCRIPTORS: u32 = 16;

/// The maxPushDescriptors the upstream reference uses for a driver that reports `reported`.
pub fn usable_max_push_descriptors(driver_id: vk::DriverId, reported: u32) -> u32 {
    if driver_id == vk::DriverId::MOLTENVK && reported > MOLTEN_VK_MAX_PUSH_DESCRIPTORS {
        return MOLTEN_VK_MAX_PUSH_DESCRIPTORS;
    }
    reported
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum NvidiaArchitecture {
    KeplerOrOlder,
    Maxwell,
    Pascal,
    Volta,
    Turing,
    AmpereOrNewer,
}

/// Matches Mesa's boolean parsing of its environment options.
fn env_flag_set(name: &str) -> bool {
    std::env::var(name).is_ok_and(|value| {
        ["1", "true", "t", "yes", "y"].iter().any(|truthy| value.eq_ignore_ascii_case(truthy))
    })
}

fn get_format_alternatives(format: vk::Format) -> Option<&'static [vk::Format]> {
    use vk::Format as F;
    Some(match format {
        F::S8_UINT => &[F::D16_UNORM_S8_UINT, F::D24_UNORM_S8_UINT, F::D32_SFLOAT_S8_UINT],
        F::D24_UNORM_S8_UINT => &[F::D32_SFLOAT_S8_UINT, F::D16_UNORM_S8_UINT],
        F::X8_D24_UNORM_PACK32 => &[F::D32_SFLOAT, F::D16_UNORM],
        F::D16_UNORM_S8_UINT => &[F::D24_UNORM_S8_UINT, F::D32_SFLOAT_S8_UINT],
        F::B5G6R5_UNORM_PACK16 => &[F::R5G6B5_UNORM_PACK16],
        F::R4G4_UNORM_PACK8 => &[F::R8_UNORM],
        F::R16G16B16_SFLOAT => &[F::R16G16B16A16_SFLOAT],
        F::R16G16B16_SSCALED => &[F::R16G16B16A16_SSCALED],
        F::R8G8B8_SSCALED => &[F::R8G8B8A8_SSCALED],
        F::R32G32B32_SFLOAT => &[F::R32G32B32A32_SFLOAT],
        F::A4B4G4R4_UNORM_PACK16 => &[F::R4G4B4A4_UNORM_PACK16],
        F::B10G11R11_UFLOAT_PACK32 => &[F::R16G16B16A16_SFLOAT, F::A8B8G8R8_SRGB_PACK32],
        _ => return None,
    })
}

fn get_format_features(
    properties: &vk::FormatProperties,
    format_type: FormatType,
) -> vk::FormatFeatureFlags {
    match format_type {
        FormatType::Linear => properties.linear_tiling_features,
        FormatType::Optimal => properties.optimal_tiling_features,
        FormatType::Buffer => properties.buffer_features,
    }
}

const FORMATS: [vk::Format; 149] = [
    vk::Format::A1R5G5B5_UNORM_PACK16,
    vk::Format::A2B10G10R10_SINT_PACK32,
    vk::Format::A2B10G10R10_SNORM_PACK32,
    vk::Format::A2B10G10R10_SSCALED_PACK32,
    vk::Format::A2B10G10R10_UINT_PACK32,
    vk::Format::A2B10G10R10_UNORM_PACK32,
    vk::Format::A2B10G10R10_USCALED_PACK32,
    vk::Format::A2R10G10B10_UNORM_PACK32,
    vk::Format::A8B8G8R8_SINT_PACK32,
    vk::Format::A8B8G8R8_SNORM_PACK32,
    vk::Format::A8B8G8R8_SRGB_PACK32,
    vk::Format::A8B8G8R8_UINT_PACK32,
    vk::Format::A8B8G8R8_UNORM_PACK32,
    vk::Format::ASTC_10X10_SRGB_BLOCK,
    vk::Format::ASTC_10X10_UNORM_BLOCK,
    vk::Format::ASTC_10X5_SRGB_BLOCK,
    vk::Format::ASTC_10X5_UNORM_BLOCK,
    vk::Format::ASTC_10X6_SRGB_BLOCK,
    vk::Format::ASTC_10X6_UNORM_BLOCK,
    vk::Format::ASTC_10X8_SRGB_BLOCK,
    vk::Format::ASTC_10X8_UNORM_BLOCK,
    vk::Format::ASTC_12X10_SRGB_BLOCK,
    vk::Format::ASTC_12X10_UNORM_BLOCK,
    vk::Format::ASTC_12X12_SRGB_BLOCK,
    vk::Format::ASTC_12X12_UNORM_BLOCK,
    vk::Format::ASTC_4X4_SRGB_BLOCK,
    vk::Format::ASTC_4X4_UNORM_BLOCK,
    vk::Format::ASTC_5X4_SRGB_BLOCK,
    vk::Format::ASTC_5X4_UNORM_BLOCK,
    vk::Format::ASTC_5X5_SRGB_BLOCK,
    vk::Format::ASTC_5X5_UNORM_BLOCK,
    vk::Format::ASTC_6X5_SRGB_BLOCK,
    vk::Format::ASTC_6X5_UNORM_BLOCK,
    vk::Format::ASTC_6X6_SRGB_BLOCK,
    vk::Format::ASTC_6X6_UNORM_BLOCK,
    vk::Format::ASTC_8X5_SRGB_BLOCK,
    vk::Format::ASTC_8X5_UNORM_BLOCK,
    vk::Format::ASTC_8X6_SRGB_BLOCK,
    vk::Format::ASTC_8X6_UNORM_BLOCK,
    vk::Format::ASTC_8X8_SRGB_BLOCK,
    vk::Format::ASTC_8X8_UNORM_BLOCK,
    vk::Format::B10G11R11_UFLOAT_PACK32,
    vk::Format::B4G4R4A4_UNORM_PACK16,
    vk::Format::B5G5R5A1_UNORM_PACK16,
    vk::Format::B5G6R5_UNORM_PACK16,
    vk::Format::B8G8R8A8_SRGB,
    vk::Format::B8G8R8A8_UNORM,
    vk::Format::BC1_RGBA_SRGB_BLOCK,
    vk::Format::BC1_RGBA_UNORM_BLOCK,
    vk::Format::BC2_SRGB_BLOCK,
    vk::Format::BC2_UNORM_BLOCK,
    vk::Format::BC3_SRGB_BLOCK,
    vk::Format::BC3_UNORM_BLOCK,
    vk::Format::BC4_SNORM_BLOCK,
    vk::Format::BC4_UNORM_BLOCK,
    vk::Format::BC5_SNORM_BLOCK,
    vk::Format::BC5_UNORM_BLOCK,
    vk::Format::BC6H_SFLOAT_BLOCK,
    vk::Format::BC6H_UFLOAT_BLOCK,
    vk::Format::BC7_SRGB_BLOCK,
    vk::Format::BC7_UNORM_BLOCK,
    vk::Format::D16_UNORM,
    vk::Format::D16_UNORM_S8_UINT,
    vk::Format::X8_D24_UNORM_PACK32,
    vk::Format::D24_UNORM_S8_UINT,
    vk::Format::D32_SFLOAT,
    vk::Format::D32_SFLOAT_S8_UINT,
    vk::Format::E5B9G9R9_UFLOAT_PACK32,
    vk::Format::R16G16B16A16_SFLOAT,
    vk::Format::R16G16B16A16_SINT,
    vk::Format::R16G16B16A16_SNORM,
    vk::Format::R16G16B16A16_SSCALED,
    vk::Format::R16G16B16A16_UINT,
    vk::Format::R16G16B16A16_UNORM,
    vk::Format::R16G16B16A16_USCALED,
    vk::Format::R16G16B16_SFLOAT,
    vk::Format::R16G16B16_SINT,
    vk::Format::R16G16B16_SNORM,
    vk::Format::R16G16B16_SSCALED,
    vk::Format::R16G16B16_UINT,
    vk::Format::R16G16B16_UNORM,
    vk::Format::R16G16B16_USCALED,
    vk::Format::R16G16_SFLOAT,
    vk::Format::R16G16_SINT,
    vk::Format::R16G16_SNORM,
    vk::Format::R16G16_SSCALED,
    vk::Format::R16G16_UINT,
    vk::Format::R16G16_UNORM,
    vk::Format::R16G16_USCALED,
    vk::Format::R16_SFLOAT,
    vk::Format::R16_SINT,
    vk::Format::R16_SNORM,
    vk::Format::R16_SSCALED,
    vk::Format::R16_UINT,
    vk::Format::R16_UNORM,
    vk::Format::R16_USCALED,
    vk::Format::R32G32B32A32_SFLOAT,
    vk::Format::R32G32B32A32_SINT,
    vk::Format::R32G32B32A32_UINT,
    vk::Format::R32G32B32_SFLOAT,
    vk::Format::R32G32B32_SINT,
    vk::Format::R32G32B32_UINT,
    vk::Format::R32G32_SFLOAT,
    vk::Format::R32G32_SINT,
    vk::Format::R32G32_UINT,
    vk::Format::R32_SFLOAT,
    vk::Format::R32_SINT,
    vk::Format::R32_UINT,
    vk::Format::R4G4B4A4_UNORM_PACK16,
    vk::Format::A4B4G4R4_UNORM_PACK16,
    vk::Format::R4G4_UNORM_PACK8,
    vk::Format::R5G5B5A1_UNORM_PACK16,
    vk::Format::R5G6B5_UNORM_PACK16,
    vk::Format::R8G8B8A8_SINT,
    vk::Format::R8G8B8A8_SNORM,
    vk::Format::R8G8B8A8_SRGB,
    vk::Format::R8G8B8A8_SSCALED,
    vk::Format::R8G8B8A8_UINT,
    vk::Format::R8G8B8A8_UNORM,
    vk::Format::R8G8B8A8_USCALED,
    vk::Format::R8G8B8_SINT,
    vk::Format::R8G8B8_SNORM,
    vk::Format::R8G8B8_SSCALED,
    vk::Format::R8G8B8_UINT,
    vk::Format::R8G8B8_UNORM,
    vk::Format::R8G8B8_USCALED,
    vk::Format::R8G8_SINT,
    vk::Format::R8G8_SNORM,
    vk::Format::R8G8_SSCALED,
    vk::Format::R8G8_UINT,
    vk::Format::R8G8_UNORM,
    vk::Format::R8G8_USCALED,
    vk::Format::R8_SINT,
    vk::Format::R8_SNORM,
    vk::Format::R8_SSCALED,
    vk::Format::R8_UINT,
    vk::Format::R8_UNORM,
    vk::Format::R8_USCALED,
    vk::Format::S8_UINT,
    vk::Format::ETC2_R8G8B8_UNORM_BLOCK,
    vk::Format::ETC2_R8G8B8A8_UNORM_BLOCK,
    vk::Format::ETC2_R8G8B8A1_UNORM_BLOCK,
    vk::Format::ETC2_R8G8B8_SRGB_BLOCK,
    vk::Format::ETC2_R8G8B8A8_SRGB_BLOCK,
    vk::Format::ETC2_R8G8B8A1_SRGB_BLOCK,
    vk::Format::EAC_R11_UNORM_BLOCK,
    vk::Format::EAC_R11_SNORM_BLOCK,
    vk::Format::EAC_R11G11_UNORM_BLOCK,
    vk::Format::EAC_R11G11_SNORM_BLOCK,
];

fn get_format_properties(
    physical: PhysicalDevice,
) -> crate::renderer_vulkan::FastHashMap<vk::Format, vk::FormatProperties> {
    FORMATS.iter().map(|&format| (format, physical.get_format_properties(format))).collect()
}

fn get_nvidia_architecture(
    physical: PhysicalDevice,
    exts: &BTreeSet<CString>,
) -> NvidiaArchitecture {
    if exts.contains(vk::KHR_FRAGMENT_SHADING_RATE_NAME) {
        let mut shading_rate_props = vk::PhysicalDeviceFragmentShadingRatePropertiesKHR::default();
        physical.get_properties2(
            &mut vk::PhysicalDeviceProperties2::default().push_next(&mut shading_rate_props),
        );
        if on(shading_rate_props.primitive_fragment_shading_rate_with_multiple_viewports) {
            return NvidiaArchitecture::AmpereOrNewer;
        }
        return NvidiaArchitecture::Turing;
    }

    if exts.contains(vk::EXT_BLEND_OPERATION_ADVANCED_NAME) {
        let mut advanced_blending_props =
            vk::PhysicalDeviceBlendOperationAdvancedPropertiesEXT::default();
        physical.get_properties2(
            &mut vk::PhysicalDeviceProperties2::default().push_next(&mut advanced_blending_props),
        );
        if advanced_blending_props.advanced_blend_max_color_attachments == 1 {
            return NvidiaArchitecture::Maxwell;
        }

        if exts.contains(vk::EXT_CONSERVATIVE_RASTERIZATION_NAME) {
            let mut conservative_raster_props =
                vk::PhysicalDeviceConservativeRasterizationPropertiesEXT::default();
            physical.get_properties2(
                &mut vk::PhysicalDeviceProperties2::default()
                    .push_next(&mut conservative_raster_props),
            );
            if on(conservative_raster_props.degenerate_lines_rasterized) {
                return NvidiaArchitecture::Volta;
            }
            return NvidiaArchitecture::Pascal;
        }
    }

    NvidiaArchitecture::KeplerOrOlder
}

const fn nvidia_driver_version(major: u32, minor: u32, secondary: u32) -> u32 {
    (major << 22) | (minor << 14) | (secondary << 6)
}

const STATIC_CACHE_MAGIC_NUMBER: [u8; 8] = *b"edenstpc";
const STATIC_CACHE_VERSION: u32 = 1;

fn static_pipeline_cache_filename() -> Option<PathBuf> {
    let shader_dir = SHADER_DIR.get()?;
    std::fs::create_dir_all(shader_dir).ok()?;
    Some(shader_dir.join("vulkan_static_pipelines.bin"))
}

/// What a heap's allocations use. The driver also counts the space in VMA's blocks no allocation uses, but freeing an image gives
/// its share back only once its whole block is empty: the caches, collecting until the usage dropped, evicted thousands of
/// textures in a row without lowering it (title 1).
fn allocated_usage(driver_usage: vk::DeviceSize, vma_budget: &vma::Budget) -> u64 {
    let statistics = &vma_budget.statistics;
    let unused = statistics.block_bytes - statistics.allocation_bytes;
    driver_usage - driver_usage.min(unused)
}

/// `Common::HostRam`: `installed` is whether it is the amount fitted in the machine, and not only what the system manages.
#[derive(Clone, Copy, Debug, Default)]
pub struct HostRam {
    pub bytes: u64,
    pub installed: bool,
}

/// `Common::GetHostRam`, for Linux. Nothing is known of another host's RAM here, which gives the smaller cap.
pub fn get_host_ram() -> HostRam {
    let managed = std::fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|info| {
            let line = info.lines().find_map(|line| line.strip_prefix("MemTotal:"))?;
            line.split_whitespace().next()?.parse::<u64>().ok()
        })
        .map_or(0, |kilobytes| kilobytes * 1024);
    // udev keeps the firmware's memory devices (SMBIOS type 17) readable without root. This counts memory the GPU reserves, e.g.
    // the Steam Deck's 16 GiB, of which Linux manages 11.5.
    if let Ok(data) = std::fs::read("/run/udev/data/+dmi:id") {
        let installed = installed_ram_from_udev(&String::from_utf8_lossy(&data));
        // Installed RAM is never less than what the OS manages. A smaller total is a partial one: udev has no size entry for a
        // device whose size the firmware reports as unknown.
        if installed != 0 && installed >= managed {
            return HostRam { bytes: installed, installed: true };
        }
    }
    HostRam { bytes: managed, installed: false }
}

/// `Common::InstalledRamFromUdev`: the sum of the `MEMORY_DEVICE_<n>_SIZE` entries.
fn installed_ram_from_udev(data: &str) -> u64 {
    data.lines()
        .filter_map(|line| {
            let line = line.strip_prefix("E:MEMORY_DEVICE_")?;
            let digits = line.find(|c: char| !c.is_ascii_digit())?;
            if digits == 0 {
                return None;
            }
            let size = line[digits..].strip_prefix("_SIZE=")?;
            if size.is_empty() || !size.bytes().all(|c| c.is_ascii_digit()) {
                return None;
            }
            size.parse::<u64>().ok()
        })
        .sum()
}

fn remove_extension(
    loaded_extensions: &mut BTreeSet<&'static CStr>,
    extension: &mut bool,
    extension_name: &CStr,
) {
    *extension = false;
    loaded_extensions.remove(extension_name);
}

fn remove_extension_if_unsuitable(
    loaded_extensions: &mut BTreeSet<&'static CStr>,
    is_suitable: bool,
    extension_name: &CStr,
) {
    if loaded_extensions.contains(extension_name) && !is_suitable {
        log_warning!("Removing unsuitable extension {}", extension_name.to_string_lossy());
        remove_extension(loaded_extensions, &mut { is_suitable }, extension_name);
    }
}

fn remove_extension_feature<T: vk::TaggedStructure + Default>(
    loaded_extensions: &mut BTreeSet<&'static CStr>,
    extension: &mut bool,
    feature: &mut T,
    extension_name: &CStr,
) {
    // Unload extension.
    remove_extension(loaded_extensions, extension, extension_name);

    // Clear feature struct, and keep whether it is in the chain.
    let s_type = base(feature).s_type;
    *feature = T::default();
    base(feature).s_type = s_type;
}

fn remove_extension_feature_if_unsuitable<T: vk::TaggedStructure + Default>(
    loaded_extensions: &mut BTreeSet<&'static CStr>,
    is_suitable: bool,
    feature: &mut T,
    extension_name: &CStr,
) {
    if loaded_extensions.contains(extension_name) && !is_suitable {
        log_warning!(
            "Removing features for unsuitable extension {}",
            extension_name.to_string_lossy()
        );
        remove_extension_feature(loaded_extensions, &mut { is_suitable }, feature, extension_name);
    }
}

/// `Device::Properties`
#[derive(Clone, Default)]
pub struct Properties {
    pub driver: vk::PhysicalDeviceDriverProperties<'static>,
    pub subgroup_properties: vk::PhysicalDeviceSubgroupProperties<'static>,
    pub float_controls: vk::PhysicalDeviceFloatControlsProperties<'static>,
    pub push_descriptor: vk::PhysicalDevicePushDescriptorPropertiesKHR<'static>,
    pub descriptor_indexing: vk::PhysicalDeviceDescriptorIndexingProperties<'static>,
    pub descriptor_buffer: vk::PhysicalDeviceDescriptorBufferPropertiesEXT<'static>,
    pub graphics_pipeline_library: vk::PhysicalDeviceGraphicsPipelineLibraryPropertiesEXT<'static>,
    pub subgroup_size_control: vk::PhysicalDeviceSubgroupSizeControlProperties<'static>,
    pub texel_buffer_alignment: vk::PhysicalDeviceTexelBufferAlignmentProperties<'static>,
    /// C++ looks whether `texel_buffer_alignment` has its type.
    pub has_texel_buffer_alignment: bool,
    pub transform_feedback: vk::PhysicalDeviceTransformFeedbackPropertiesEXT<'static>,
    pub maintenance5: vk::PhysicalDeviceMaintenance5PropertiesKHR<'static>,
    pub maintenance3: vk::PhysicalDeviceMaintenance3Properties<'static>,
    pub pipeline_binary: PhysicalDevicePipelineBinaryPropertiesKHR,
    pub depth_stencil_resolve: vk::PhysicalDeviceDepthStencilResolveProperties<'static>,
    pub custom_border_color: vk::PhysicalDeviceCustomBorderColorPropertiesEXT<'static>,
    pub integer_dot_product: vk::PhysicalDeviceShaderIntegerDotProductProperties<'static>,
    pub cooperative_matrix: vk::PhysicalDeviceCooperativeMatrixPropertiesKHR<'static>,

    pub properties: vk::PhysicalDeviceProperties,
}

/// Allocations kept out of the default blocks, which then hold images only: churned buffers and long-lived sparse pages left
/// holes the texture cache's collector couldn't drain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SeparatePool {
    SparsePages,
    DeviceBuffers,
}

pub const SEPARATE_POOL_BLOCK_SIZE: vk::DeviceSize = DEFAULT_SEPARATE_POOL_BLOCK_SIZE;

/// The part of `Device` that is known of a physical device before the logical one is made. C++ has it in the same class, and
/// fills it in the constructor; `Device` derefs to it.
pub struct DeviceInfo {
    instance: vk::Instance,
    instance_dld: &'static InstanceDispatch,
    /// Physical device.
    physical: PhysicalDevice,
    /// Vulkan instance version.
    instance_version: u32,
    /// Main graphics queue family index.
    graphics_family: u32,
    /// Main present queue family index.
    present_family: u32,
    graphics_family_sparse_binding: bool,

    extensions: Extensions,
    features: Features,
    properties: Properties,

    // Misc features
    /// Support for all guest ASTC formats.
    is_optimal_astc_supported: bool,
    /// Support for blitting from and to D24S8.
    is_blit_depth24_stencil8_supported: bool,
    /// Support for blitting from and to D32S8.
    is_blit_depth32_stencil8_supported: bool,
    /// Host warp size can be bigger than guest.
    is_warp_potentially_bigger: bool,
    /// Shaders may do float16 arithmetic.
    float16_math: bool,
    /// Is GPU an iGPU.
    is_integrated: bool,
    /// Is GPU a virtual GPU.
    is_virtual: bool,
    /// Is SoftwareRasterizer, FPGA, non-GPU device.
    is_non_gpu: bool,
    /// Compute shaders can cause crashes
    has_broken_compute: bool,
    /// Has broken cube compatibility bit
    has_broken_cube_compatibility: bool,
    /// shaderFloat16 for host-only shaders
    host_float16_supported: bool,
    /// Miscompiles descriptors aliased on one binding
    has_broken_descriptor_aliasing: bool,
    /// Has broken parallel shader compiling.
    has_broken_parallel_compiling: bool,
    /// AMD GCN4 or older on an AMD driver.
    is_amd_legacy_gcn: bool,
    /// Has RenderDoc attached
    has_renderdoc: bool,
    /// Has Nsight Graphics attached
    has_nsight_graphics: bool,
    /// Has Radeon GPU Profiler attached.
    has_radeon_gpu_profiler: bool,
    /// RADV_DEBUG=hang is set.
    radv_hang_report: bool,
    /// Supports D24 depth buffers.
    supports_d24_depth: bool,
    /// Requires scaled vertex format emulation
    must_emulate_scaled_formats: bool,
    /// Has blending features of dynamic_state3.
    dynamic_state3_blending: bool,
    /// Has at least one enable feature of dynamic_state3.
    dynamic_state3_enables: bool,
    dynamic_state3_depth_clamp_enable: bool,
    dynamic_state3_logic_op_enable: bool,
    dynamic_state3_line_raster_mode: bool,
    dynamic_state3_conservative_raster_mode: bool,
    dynamic_state3_line_stipple_enable: bool,
    dynamic_state3_alpha_to_coverage: bool,
    dynamic_state3_alpha_to_one: bool,
    /// Allows barriers in conditional control flow.
    supports_conditional_barriers: bool,
    custom_border_color_samplers_used: AtomicUsize,
    /// Total size of device local memory in bytes.
    device_access_memory: u64,
    /// Sets per Description Pool
    sets_per_pool: u32,
    nvidia_arch: NvidiaArchitecture,
    cooperative_hmma_16x8x16: bool,

    // Telemetry parameters
    /// Reported Vulkan extensions.
    supported_extensions: BTreeSet<CString>,
    /// Loaded Vulkan extensions.
    loaded_extensions: BTreeSet<&'static CStr>,
    /// Heaps used.
    valid_heap_memory: Vec<usize>,
    /// Largest device-local heap, where images live.
    main_heap: usize,
    /// NX2EMU_VRAM_LIMIT_MIB for device-local heaps, 0 if unset.
    heap_size_limit: u64,
    /// Size of main_heap, with heap_size_limit applied.
    main_heap_size: u64,
    device_buffer_pool_block_size: vk::DeviceSize,

    /// Format properties dictionary.
    format_properties: crate::renderer_vulkan::FastHashMap<vk::Format, vk::FormatProperties>,
}

/// Handles data specific to a physical device.
pub struct Device {
    info: DeviceInfo,
    /// VMA allocator.
    allocator: Arc<vma::Allocator>,
    separate_pools: Mutex<[[Option<vma::Pool>; vk::MAX_MEMORY_TYPES]; 2]>,
    /// Main graphics queue.
    graphics_queue: Queue,
    /// Main present queue.
    present_queue: Queue,
    owns_static_pipeline_cache: bool,
    // The cache goes before the device that it is of: fields are dropped in this order.
    static_pipeline_cache: vkw::PipelineCache,
    /// Logical device.
    logical: vkw::Device,
}

impl Deref for Device {
    type Target = DeviceInfo;

    fn deref(&self) -> &DeviceInfo {
        &self.info
    }
}

/// The first thread to report a lost or unresponsive device ends the process; the others park.
fn claim_device_report() {
    static REPORTED: AtomicBool = AtomicBool::new(false);
    if REPORTED.swap(true, Ordering::AcqRel) {
        loop {
            std::thread::sleep(Duration::from_secs(3600));
        }
    }
}

/// `std::_Exit(EXIT_FAILURE)`: nothing is torn down, as the driver's own teardown would run on a lost device.
fn exit_now() -> ! {
    unsafe extern "C" {
        safe fn _Exit(status: c_int) -> !;
    }
    let _ = std::io::stderr().flush();
    _Exit(1)
}

impl Device {
    pub fn new(
        instance: vk::Instance,
        physical: PhysicalDevice,
        surface: vk::SurfaceKHR,
        dld: &'static InstanceDispatch,
    ) -> VkResult<Self> {
        let mut info = DeviceInfo::new(instance, physical, dld);
        let first_next = info.configure(surface)?;

        let families = BTreeSet::from([info.graphics_family, info.present_family]);
        const QUEUE_PRIORITY: [f32; 1] = [1.0];
        // `GetDeviceQueueCreateInfos`
        let queue_cis: Vec<_> = families
            .into_iter()
            .map(|queue_family| {
                vk::DeviceQueueCreateInfo::default()
                    .queue_family_index(queue_family)
                    .queue_priorities(&QUEUE_PRIORITY)
            })
            .collect();

        // GetSuitability has already said which features are in the linked list. Reuse it here.
        let mut next: *const c_void = info.features.link().cast_const().cast();
        // AMD's driver fails device-local allocations once the heap is full unless overallocation is allowed, which lets them
        // fall back to system memory.
        let mut overallocation_amd = vk::DeviceMemoryOverallocationCreateInfoAMD::default()
            .overallocation_behavior(vk::MemoryOverallocationBehaviorAMD::ALLOWED);
        if first_next == FirstNext::OverallocationAmd {
            overallocation_amd.p_next = next;
            next = (&raw const overallocation_amd).cast();
        }
        let extensions: Vec<&CStr> = info.loaded_extensions.iter().copied().collect();
        // SAFETY: the chain is made of fields of `info`, which stays where it is until after the call.
        let logical =
            unsafe { vkw::Device::create(*physical, &queue_cis, &extensions, next, dld) }?;

        let graphics_queue = logical.get_queue(info.graphics_family);
        let present_queue = logical.get_queue(info.present_family);

        // NX2EMU_VRAM_LIMIT_MIB: VMA fails allocations past the limit, like a smaller card.
        let mut heap_size_limits = [vk::WHOLE_SIZE; vk::MAX_MEMORY_HEAPS];
        if info.heap_size_limit != 0 {
            let memory_properties = physical.get_memory_properties();
            for (heap, properties) in memory_properties.memory_heaps_as_slice().iter().enumerate() {
                if properties.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL) {
                    heap_size_limits[heap] = info.heap_size_limit;
                }
            }
        }
        let allocator = Arc::new(vma::Allocator::new(&vma::AllocatorCreateInfo {
            memory_budget: info.extensions.memory_budget,
            buffer_device_address: on(info.features.buffer_device_address.buffer_device_address),
            // 16 MiB blocks on discrete GPUs too: with 256 MiB ones, Switch 2 titles' mix of texture sizes left ~38% of the image
            // blocks empty (2 GB of an 8 GB card in title 1), which the texture cache counted as used and kept evicting textures
            // for. With 64 MiB ones textures created and deleted by the thousand still left ~1.7 GB of holes after ten minutes,
            // with 32 MiB ones ~0.5 GB: a block drains only once all of its images are gone, and fewer per block drain sooner.
            // VMA gives allocations over half a block (8 MiB) their own memory, which goes back to the driver when they are
            // freed.
            preferred_large_heap_block_size: 16 * 1024 * 1024,
            heap_size_limits,
            physical_device: *physical,
            dld: logical.dispatch(),
        }));

        let mut device = Self {
            info,
            allocator,
            separate_pools: Mutex::new([[None; vk::MAX_MEMORY_TYPES]; 2]),
            graphics_queue,
            present_queue,
            owns_static_pipeline_cache: surface != vk::SurfaceKHR::null(),
            static_pipeline_cache: vkw::PipelineCache::default(),
            logical,
        };
        device.load_static_pipeline_cache()?;
        Ok(device)
    }

    fn load_static_pipeline_cache(&mut self) -> VkResult<()> {
        let data = self.read_static_pipeline_cache();
        let create = |data: &[u8]| {
            self.logical
                .create_pipeline_cache(&vk::PipelineCacheCreateInfo::default().initial_data(data))
        };
        self.static_pipeline_cache = match create(&data) {
            Err(error) if !data.is_empty() => {
                log_error!("Driver rejected the static pipeline cache ({error}), starting empty");
                create(&[])?
            }
            cache => cache?,
        };
        Ok(())
    }

    /// What the file of the static pipeline cache holds, empty when there is none to use.
    fn read_static_pipeline_cache(&self) -> Vec<u8> {
        if !self.owns_static_pipeline_cache {
            return Vec::new();
        }
        let Some(mut data) =
            static_pipeline_cache_filename().and_then(|filename| std::fs::read(filename).ok())
        else {
            return Vec::new();
        };
        let header = STATIC_CACHE_MAGIC_NUMBER.len() + size_of::<u32>();
        if data.len() < header
            || data[..STATIC_CACHE_MAGIC_NUMBER.len()] != STATIC_CACHE_MAGIC_NUMBER
            || data[STATIC_CACHE_MAGIC_NUMBER.len()..header] != STATIC_CACHE_VERSION.to_le_bytes()
        {
            return Vec::new();
        }
        data.split_off(header)
    }

    fn save_static_pipeline_cache(&self) {
        if !self.owns_static_pipeline_cache || self.static_pipeline_cache.is_null() {
            return;
        }
        let Some(filename) = static_pipeline_cache_filename() else {
            return;
        };
        let Ok(data) = self.static_pipeline_cache.read() else {
            return;
        };
        if data.is_empty() {
            return;
        }
        // Written beside the cache and renamed over it, so an exit mid-write keeps the old one.
        let temporary = filename.with_extension("bin.tmp");
        let mut contents = STATIC_CACHE_MAGIC_NUMBER.to_vec();
        contents.extend_from_slice(&STATIC_CACHE_VERSION.to_le_bytes());
        contents.extend_from_slice(&data);
        if std::fs::write(&temporary, contents).is_err() {
            let _ = std::fs::remove_file(&temporary);
            return;
        }
        if let Err(error) = std::fs::rename(&temporary, &filename) {
            log_error!("Couldn't replace the static pipeline cache: {error}");
            let _ = std::fs::remove_file(&temporary);
        }
    }

    /// The pool of that kind for a memory type, created on first use. None when it can't be made.
    pub fn get_separate_pool(&self, kind: SeparatePool, memory_type: u32) -> Option<vma::Pool> {
        let mut pools = self.separate_pools.lock().unwrap_or_else(PoisonError::into_inner);
        let pool = &mut pools[kind as usize][memory_type as usize];
        if pool.is_none() {
            let block_size = match kind {
                SeparatePool::DeviceBuffers => self.info.device_buffer_pool_block_size,
                SeparatePool::SparsePages => SEPARATE_POOL_BLOCK_SIZE,
            };
            *pool = self.allocator.create_pool(memory_type, block_size).ok();
        }
        *pool
    }

    /// Ends the process when submitted GPU work stopped making progress without the driver reporting a loss
    /// (NX2EMU_GPU_WATCHDOG). Makes no Vulkan calls.
    pub fn report_unresponsive(&self) -> ! {
        claim_device_report();
        log_error!("Closing: the GPU stopped making progress (NX2EMU_GPU_WATCHDOG)");
        exit_now()
    }

    /// Logs a device loss and what the driver knows about it, then ends the process. Nothing can run on a lost device, and the
    /// vk::Exception a caller would throw ends it anyway, as an unhandled exception on whichever thread saw the loss (#1934).
    #[track_caller]
    pub fn report_loss(&self) -> ! {
        let location = std::panic::Location::caller();
        claim_device_report();
        log_error!(
            "Device loss occurred! First seen at {}:{} on thread {:?}",
            location.file(),
            location.line(),
            std::thread::current().id()
        );
        self.report_device_fault();
        if self.info.radv_hang_report {
            // RADV writes the report on the thread whose submit hung, then aborts. Another thread that sees the loss first would
            // end the process before the report is written.
            log_error!("Waiting for RADV's GPU hang report in $HOME/radv_dumps_*");
            std::thread::sleep(Duration::from_secs(60));
        }
        log_error!("Closing: the GPU driver lost the Vulkan device");
        exit_now()
    }

    /// Logs what VK_EXT_device_fault reports about a device loss.
    pub fn report_device_fault(&self) {
        const MAX_FAULT_RECORDS: usize = 256;
        let dld = self.logical.dispatch();
        let Some(get_device_fault_info) = dld
            .vk_get_device_fault_info_ext
            .filter(|_| on(self.info.features.device_fault_features.device_fault))
        else {
            log_error!("Device fault info: not supported by the driver");
            return;
        };
        let mut counts = vk::DeviceFaultCountsEXT::default();
        // SAFETY: the device has the feature, and a null pointer asks for the counts only.
        let result = unsafe {
            get_device_fault_info(dld.device.handle(), &mut counts, std::ptr::null_mut())
        };
        if result != vk::Result::SUCCESS {
            log_error!("Device fault info: query failed ({})", result.as_raw());
            return;
        }
        let address_count = (counts.address_info_count as usize).min(MAX_FAULT_RECORDS);
        let vendor_count = (counts.vendor_info_count as usize).min(MAX_FAULT_RECORDS);
        counts.address_info_count = address_count as u32;
        counts.vendor_info_count = vendor_count as u32;
        counts.vendor_binary_size = 0;
        let mut addresses = vec![vk::DeviceFaultAddressInfoEXT::default(); address_count];
        let mut vendor_infos = vec![vk::DeviceFaultVendorInfoEXT::default(); vendor_count];
        // Pass explicit null pointers when a list is empty: Rust's `Vec::new().as_mut_ptr()` is
        // a non-null dangling pointer (`0x8`), which crashes NVIDIA's `libnvidia-glcore.so` when
        // `vkGetDeviceFaultInfoEXT` inspects non-null array pointers.
        let mut info = vk::DeviceFaultInfoEXT {
            p_address_infos: if addresses.is_empty() {
                std::ptr::null_mut()
            } else {
                addresses.as_mut_ptr()
            },
            p_vendor_infos: if vendor_infos.is_empty() {
                std::ptr::null_mut()
            } else {
                vendor_infos.as_mut_ptr()
            },
            p_vendor_binary_data: std::ptr::null_mut(),
            ..Default::default()
        };
        // SAFETY: `counts` matches the allocated buffer lengths (or 0 with null pointers).
        let result = unsafe { get_device_fault_info(dld.device.handle(), &mut counts, &mut info) };
        if result != vk::Result::SUCCESS && result != vk::Result::INCOMPLETE {
            log_error!("Device fault info: query failed ({})", result.as_raw());
            return;
        }
        let reported_addresses = (counts.address_info_count as usize).min(addresses.len());
        let reported_vendors = (counts.vendor_info_count as usize).min(vendor_infos.len());
        log_error!(
            "Device fault: {} ({} addresses, {} vendor records)",
            info.description_as_c_str().unwrap_or_default().to_string_lossy(),
            reported_addresses,
            reported_vendors
        );
        for (i, address) in addresses.iter().take(reported_addresses).enumerate() {
            type Type = vk::DeviceFaultAddressTypeEXT;
            let kind = match address.address_type {
                Type::NONE => "none",
                Type::READ_INVALID => "invalid read",
                Type::WRITE_INVALID => "invalid write",
                Type::EXECUTE_INVALID => "invalid execute",
                Type::INSTRUCTION_POINTER_UNKNOWN => "instruction pointer (unknown)",
                Type::INSTRUCTION_POINTER_INVALID => "instruction pointer (invalid)",
                Type::INSTRUCTION_POINTER_FAULT => "instruction pointer (fault)",
                _ => "unknown",
            };
            let precision = address.address_precision.max(1);
            let lower = address.reported_address & !(precision - 1);
            log_error!(
                "Device fault address {i}: {kind} at {:#x} (range [{lower:#x}, {:#x}))",
                address.reported_address,
                lower + precision
            );
        }
        for (i, vendor) in vendor_infos.iter().take(reported_vendors).enumerate() {
            log_error!(
                "Device fault vendor record {i}: {} (code {:#x}, data {:#x})",
                vendor.description_as_c_str().unwrap_or_default().to_string_lossy(),
                vendor.vendor_fault_code,
                vendor.vendor_fault_data
            );
        }
    }

    /// Returns the dispatch loader with direct function pointers of the device.
    pub fn get_dispatch_loader(&self) -> &'static DeviceDispatch {
        self.logical.dispatch()
    }

    /// Returns the VMA allocator.
    pub fn get_allocator(&self) -> Arc<vma::Allocator> {
        self.allocator.clone()
    }

    /// Returns the logical device.
    pub fn get_logical(&self) -> &vkw::Device {
        &self.logical
    }

    pub fn static_pipeline_cache(&self) -> vk::PipelineCache {
        *self.static_pipeline_cache
    }

    /// Returns the main graphics queue.
    pub fn get_graphics_queue(&self) -> Queue {
        self.graphics_queue
    }

    /// Returns the main present queue.
    pub fn get_present_queue(&self) -> Queue {
        self.present_queue
    }

    pub fn get_device_memory_usage(&self) -> u64 {
        let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let _ = self.info.physical.get_memory_properties_budget(&mut budget);
        let heap_budgets = self.allocator.get_heap_budgets();
        self.info
            .valid_heap_memory
            .iter()
            .map(|&heap| allocated_usage(budget.heap_usage[heap], &heap_budgets[heap]))
            .sum()
    }

    /// Memory the allocator holds from the driver in the main device-local heap but has no allocation in (the unused part of its
    /// blocks). GetDeviceMemoryUsage() does not count it, yet the driver does: with the heap at its budget it is not available to
    /// new images.
    pub fn get_device_memory_slack(&self) -> u64 {
        let statistics = self.allocator.get_heap_budgets()[self.info.main_heap].statistics;
        statistics.block_bytes.saturating_sub(statistics.allocation_bytes)
    }

    /// The driver's current memory budget for this process (VK_EXT_memory_budget), in GetDeviceMemoryUsage() terms: the usage at
    /// which the main device-local heap reaches its budget. 0 without the extension. The unused part of the allocator's blocks is
    /// not subtracted: see GetDeviceMemorySlack().
    pub fn get_device_memory_budget(&self) -> u64 {
        let mut result = self.get_device_heap_memory_budget();
        if self.info.caps_device_memory_budget() {
            // An integrated GPU's device-local heap is system memory (a Radeon 780M reported a 21 GB budget): following it let the
            // texture cache fill that much RAM before collecting, and kept ASTC uncompressed. Its budget is at most the share
            // CollectPhysicalMemoryInfo gives it (4 GiB, 6 GiB with aggressive VRAM use).
            result = result.min(self.info.device_access_memory);
        }
        result
    }

    /// GetDeviceMemoryBudget() before the cap an integrated GPU gets: the heap's own budget.
    pub fn get_device_heap_memory_budget(&self) -> u64 {
        if !self.info.extensions.memory_budget {
            return 0;
        }
        let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let _ = self.info.physical.get_memory_properties_budget(&mut budget);
        let heap_budgets = self.allocator.get_heap_budgets();
        // Only the main heap's budget: summing every heap's counted VRAM twice on AMD (an 8 GB card reported 8.5 GB) and kept the
        // collector's thresholds above the heap the images fill. What the other heaps use is added the way GetDeviceMemoryUsage()
        // counts it, so the usage reaches this when the main heap's does its budget.
        let mut result = budget.heap_budget[self.info.main_heap];
        if self.info.heap_size_limit != 0 {
            result = result.min(self.info.heap_size_limit);
        }
        for &heap in &self.info.valid_heap_memory {
            if heap != self.info.main_heap {
                result += allocated_usage(budget.heap_usage[heap], &heap_budgets[heap]);
            }
        }
        result
    }
}

impl Drop for Device {
    fn drop(&mut self) {
        self.save_static_pipeline_cache();
        self.allocator.destroy();
    }
}

/// What stands in the device's chain before the features (`first_next`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FirstNext {
    Features2,
    OverallocationAmd,
}

impl DeviceInfo {
    fn new(
        instance: vk::Instance,
        physical: PhysicalDevice,
        instance_dld: &'static InstanceDispatch,
    ) -> Self {
        Self {
            instance,
            instance_dld,
            physical,
            instance_version: 0,
            graphics_family: 0,
            present_family: 0,
            graphics_family_sparse_binding: false,
            extensions: Extensions::default(),
            features: Features::new(),
            properties: Properties::default(),
            is_optimal_astc_supported: false,
            is_blit_depth24_stencil8_supported: false,
            is_blit_depth32_stencil8_supported: false,
            is_warp_potentially_bigger: false,
            float16_math: false,
            is_integrated: false,
            is_virtual: false,
            is_non_gpu: false,
            has_broken_compute: false,
            has_broken_cube_compatibility: false,
            host_float16_supported: false,
            has_broken_descriptor_aliasing: false,
            has_broken_parallel_compiling: false,
            is_amd_legacy_gcn: false,
            has_renderdoc: false,
            has_nsight_graphics: false,
            has_radeon_gpu_profiler: false,
            radv_hang_report: false,
            supports_d24_depth: false,
            must_emulate_scaled_formats: false,
            dynamic_state3_blending: false,
            dynamic_state3_enables: false,
            dynamic_state3_depth_clamp_enable: false,
            dynamic_state3_logic_op_enable: false,
            dynamic_state3_line_raster_mode: false,
            dynamic_state3_conservative_raster_mode: false,
            dynamic_state3_line_stipple_enable: false,
            dynamic_state3_alpha_to_coverage: false,
            dynamic_state3_alpha_to_one: false,
            supports_conditional_barriers: false,
            custom_border_color_samplers_used: AtomicUsize::new(0),
            device_access_memory: 0,
            sets_per_pool: 0,
            nvidia_arch: NvidiaArchitecture::AmpereOrNewer,
            cooperative_hmma_16x8x16: false,
            supported_extensions: BTreeSet::new(),
            loaded_extensions: BTreeSet::new(),
            valid_heap_memory: Vec::new(),
            main_heap: 0,
            heap_size_limit: 0,
            main_heap_size: 0,
            device_buffer_pool_block_size: SEPARATE_POOL_BLOCK_SIZE,
            format_properties: get_format_properties(physical),
        }
    }

    /// The constructor of `Device` up to where it makes the logical device.
    fn configure(&mut self, surface: vk::SurfaceKHR) -> VkResult<FirstNext> {
        // Get suitability and device properties.
        let is_suitable = self.get_suitability(surface != vk::SurfaceKHR::null());

        let driver_id = self.properties.driver.driver_id;

        let is_radv = driver_id == vk::DriverId::MESA_RADV;
        let is_amd_driver = driver_id == vk::DriverId::AMD_PROPRIETARY
            || driver_id == vk::DriverId::AMD_OPEN_SOURCE;
        let is_amd = is_amd_driver || is_radv;

        let is_intel_windows = driver_id == vk::DriverId::INTEL_PROPRIETARY_WINDOWS;

        let is_nvidia = driver_id == vk::DriverId::NVIDIA_PROPRIETARY;
        let is_mvk = driver_id == vk::DriverId::MOLTENVK;
        let is_qualcomm = driver_id == vk::DriverId::QUALCOMM_PROPRIETARY;
        let is_turnip = driver_id == vk::DriverId::MESA_TURNIP;

        if !is_suitable {
            log_warning!("Unsuitable driver - continuing anyways");
        }

        if is_radv {
            // Mesa splits debug options on commas and spaces.
            self.radv_hang_report = std::env::var("RADV_DEBUG")
                .is_ok_and(|options| options.split([',', ' ']).any(|option| option == "hang"));
            if self.radv_hang_report {
                log_info!(
                    "RADV_DEBUG=hang: shaders carry their program hash, and a device loss waits for RADV's GPU hang report"
                );
            }
        }

        if is_nvidia {
            self.nvidia_arch = get_nvidia_architecture(self.physical, &self.supported_extensions);
        }

        self.setup_families(surface)?;

        let mut first_next = FirstNext::Features2;

        // AMD's driver fails device-local allocations once the heap is full unless overallocation is allowed, which lets them
        // fall back to system memory.
        if is_amd_driver
            && self.supported_extensions.contains(vk::AMD_MEMORY_OVERALLOCATION_BEHAVIOR_NAME)
        {
            self.loaded_extensions.insert(vk::AMD_MEMORY_OVERALLOCATION_BEHAVIOR_NAME);
            first_next = FirstNext::OverallocationAmd;
            log_info!(
                "VK_AMD_memory_overallocation_behavior enabled: device memory may overflow into system memory"
            );
        }

        if driver_id == vk::DriverId::AMD_PROPRIETARY {
            // AMD hardware has no 24-bit depth (GPUOpen AMD-Gfx-Drivers#64). The D24 formats this driver can report don't round
            // two passes' depths to the same value as the guest does, so store Z24 as D32 and round shader-written depth instead.
            for format in [vk::Format::D24_UNORM_S8_UINT, vk::Format::X8_D24_UNORM_PACK32] {
                self.format_properties.insert(format, vk::FormatProperties::default());
            }
        }

        self.is_blit_depth24_stencil8_supported =
            self.test_depth_stencil_blits(vk::Format::D24_UNORM_S8_UINT);
        self.is_blit_depth32_stencil8_supported =
            self.test_depth_stencil_blits(vk::Format::D32_SFLOAT_S8_UINT);
        self.is_optimal_astc_supported = self.compute_is_optimal_astc_supported();
        self.is_warp_potentially_bigger = !self.extensions.subgroup_size_control
            || self.properties.subgroup_size_control.max_subgroup_size > GUEST_WARP_SIZE;

        let device_type = self.properties.properties.device_type;
        self.is_integrated = device_type == vk::PhysicalDeviceType::INTEGRATED_GPU;
        self.is_virtual = device_type == vk::PhysicalDeviceType::VIRTUAL_GPU;
        self.is_non_gpu = device_type == vk::PhysicalDeviceType::OTHER
            || device_type == vk::PhysicalDeviceType::CPU;

        self.supports_d24_depth = self.is_format_supported(
            vk::Format::D24_UNORM_S8_UINT,
            vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT,
            FormatType::Optimal,
        );
        if !self.supports_d24_depth {
            log_info!("No D24S8 depth attachments: Z24 depth is stored as a float");
        }

        self.supports_conditional_barriers =
            !is_intel_windows && driver_id != vk::DriverId::INTEL_OPEN_SOURCE_MESA;

        self.collect_physical_memory_info();
        self.collect_tooling_info();

        if is_qualcomm {
            self.must_emulate_scaled_formats = true;
            log_warning!("Qualcomm drivers require scaled vertex format emulation.");
            self.has_broken_descriptor_aliasing = true;
            log_warning!("Qualcomm drivers have broken descriptor aliasing.");
            log_warning!("Qualcomm drivers have broken color write enable.");
            remove_extension_feature(
                &mut self.loaded_extensions,
                &mut self.extensions.color_write_enable,
                &mut self.features.color_write_enable,
                vk::EXT_COLOR_WRITE_ENABLE_NAME,
            );
            log_warning!("Qualcomm drivers have broken shader atomic int64.");
            remove_extension_feature(
                &mut self.loaded_extensions,
                &mut self.extensions.shader_atomic_int64,
                &mut self.features.shader_atomic_int64,
                vk::KHR_SHADER_ATOMIC_INT64_NAME,
            );
            self.features.shader_atomic_int64.shader_buffer_int64_atomics = vk::FALSE;
            self.features.shader_atomic_int64.shader_shared_int64_atomics = vk::FALSE;
            self.features.features.shader_int64 = vk::FALSE;
            log_warning!("Qualcomm drivers have broken workgroup memory explicit layout.");
            remove_extension_feature(
                &mut self.loaded_extensions,
                &mut self.extensions.workgroup_memory_explicit_layout,
                &mut self.features.workgroup_memory_explicit_layout,
                vk::KHR_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_NAME,
            );
        }

        if self.extensions.push_descriptor
            && should_disable_push_descriptors(driver_id, self.properties.properties.driver_version)
        {
            if driver_id == vk::DriverId::QUALCOMM_PROPRIETARY {
                log_warning!(
                    "Disabling push descriptors on Qualcomm 512.676.53 to avoid heap corruption"
                );
            } else if driver_id == vk::DriverId::INTEL_OPEN_SOURCE_MESA {
                log_warning!(
                    "Disabling push descriptors on Mesa ANV to avoid severe performance loss (#3618)"
                );
            } else {
                log_warning!("Disabling push descriptors on this driver");
            }
            remove_extension(
                &mut self.loaded_extensions,
                &mut self.extensions.push_descriptor,
                vk::KHR_PUSH_DESCRIPTOR_NAME,
            );
        }

        if is_nvidia {
            if self.nvidia_arch >= NvidiaArchitecture::AmpereOrNewer {
                log_warning!("Ampere and newer have broken float16 math");
                self.host_float16_supported = on(self.features.shader_float16_int8.shader_float16);
                self.features.shader_float16_int8.shader_float16 = vk::FALSE;
            }

            // Use hardware depth/stencil blits instead when available
            if !self.extensions.shader_stencil_export {
                log_info!(
                    "NVIDIA: VK_EXT_shader_stencil_export not supported, using hardware blits for depth/stencil operations"
                );
                log_info!(
                    "  D24S8 hardware blit support: {}",
                    self.is_blit_depth24_stencil8_supported
                );
                log_info!(
                    "  D32S8 hardware blit support: {}",
                    self.is_blit_depth32_stencil8_supported
                );

                if !self.is_blit_depth24_stencil8_supported
                    && !self.is_blit_depth32_stencil8_supported
                {
                    log_warning!(
                        "NVIDIA: Neither shader export nor hardware blits available for depth/stencil. Performance may be \
                         degraded."
                    );
                }
            }
        }

        self.sets_per_pool = 64;
        // AMD GCN4 and older are told apart by their lack of float16, read before float16 is turned off for newer AMD drivers
        // below: checked after that, every AMD GPU looked like GCN4 and lost VK_EXT_sampler_filter_minmax (an RDNA3 Radeon 780M
        // logged it).
        let amd_gcn4_or_older = is_amd && !on(self.features.shader_float16_int8.shader_float16);
        // CheezyEmu 132cc46c9e: Polaris by device ID, since newer AMD drivers report shaderFloat16 on Polaris and the float16
        // test above misses them. Polaris 10/11/20/21/30 (RX 470-590), Polaris 12 (RX 540/550) and the RX 580 2048SP. Only limits
        // pipeline build threads.
        {
            let device_id = self.properties.properties.device_id;
            let is_polaris = self.properties.properties.vendor_id == 0x1002
                && ((0x67C0..=0x67FF).contains(&device_id)
                    || (0x6980..=0x699F).contains(&device_id)
                    || device_id == 0x6FDF);
            self.is_amd_legacy_gcn = is_amd_driver && (is_polaris || amd_gcn4_or_older);
        }
        if is_amd_driver {
            // AMD drivers need a higher amount of Sets per Pool in certain circumstances like in XC2.
            self.sets_per_pool = 96;

            // Disable VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT on AMD GCN4 and lower as it is broken.
            if amd_gcn4_or_older {
                log_warning!(
                    "AMD GCN4 and earlier have broken VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT"
                );
                self.has_broken_cube_compatibility = true;
            }

            // AMD drivers (2026+) have broken float16 math on DKCR
            if on(self.features.shader_float16_int8.shader_float16) {
                log_warning!("AMD drivers (2026+) have broken float16 math");
                self.features.shader_float16_int8.shader_float16 = vk::FALSE;
            }
        }

        if self.extensions.sampler_filter_minmax && is_amd {
            // Disable ext_sampler_filter_minmax on AMD GCN4 and lower as it is broken.
            if amd_gcn4_or_older {
                log_warning!("AMD GCN4 and earlier have broken VK_EXT_sampler_filter_minmax");
                remove_extension(
                    &mut self.loaded_extensions,
                    &mut self.extensions.sampler_filter_minmax,
                    vk::EXT_SAMPLER_FILTER_MINMAX_NAME,
                );
            }
        }

        if on(self.features.shader_float16_int8.shader_float16) && is_intel_windows {
            // Intel's compiler crashes when using fp16 on Astral Chain, disable it for the time being.
            log_warning!("Intel has broken float16 math");
            self.features.shader_float16_int8.shader_float16 = vk::FALSE;
        }

        self.has_broken_compute = Self::check_broken_compute(
            self.properties.driver.driver_id,
            self.properties.properties.driver_version,
        ) && !settings::ENABLE_COMPUTE_PIPELINES;

        let limits = &mut self.properties.properties.limits;
        if is_mvk {
            log_warning!("MVK driver breaks when using more than 16 vertex attributes/bindings");
            limits.max_vertex_input_attributes = limits.max_vertex_input_attributes.min(16);
            limits.max_vertex_input_bindings = limits.max_vertex_input_bindings.min(16);
        }

        if is_turnip || is_qualcomm {
            log_warning!("Driver requires higher-than-reported binding limits");
            limits.max_vertex_input_bindings = 32;
        }

        let dyna_state = settings::DYNA_STATE;
        if dyna_state == ExtendedDynamicState::Disabled {
            // Level 0: Disable all extended dynamic state extensions
            remove_extension_feature(
                &mut self.loaded_extensions,
                &mut self.extensions.extended_dynamic_state,
                &mut self.features.extended_dynamic_state,
                vk::EXT_EXTENDED_DYNAMIC_STATE_NAME,
            );
        }
        if matches!(dyna_state, ExtendedDynamicState::Disabled | ExtendedDynamicState::Eds1) {
            // Level 1: Enable EDS1, disable EDS2 and EDS3
            remove_extension_feature(
                &mut self.loaded_extensions,
                &mut self.extensions.extended_dynamic_state2,
                &mut self.features.extended_dynamic_state2,
                vk::EXT_EXTENDED_DYNAMIC_STATE2_NAME,
            );
        }
        if dyna_state != ExtendedDynamicState::Eds3 {
            // Level 2: Enable EDS1 + EDS2, disable EDS3
            remove_extension_feature(
                &mut self.loaded_extensions,
                &mut self.extensions.extended_dynamic_state3,
                &mut self.features.extended_dynamic_state3,
                vk::EXT_EXTENDED_DYNAMIC_STATE3_NAME,
            );
            self.dynamic_state3_blending = false;
            self.dynamic_state3_enables = false;
        }

        // VK_EXT_vertex_input_dynamic_state
        if !settings::VERTEX_INPUT_DYNAMIC_STATE {
            remove_extension_feature(
                &mut self.loaded_extensions,
                &mut self.extensions.vertex_input_dynamic_state,
                &mut self.features.vertex_input_dynamic_state,
                vk::EXT_VERTEX_INPUT_DYNAMIC_STATE_NAME,
            );
        }

        // Descriptors feature list
        {
            let descriptor_indexing = &mut self.features.descriptor_indexing;
            descriptor_indexing.shader_input_attachment_array_dynamic_indexing = vk::FALSE;
            descriptor_indexing.shader_uniform_texel_buffer_array_dynamic_indexing = vk::FALSE;
            descriptor_indexing.shader_storage_texel_buffer_array_dynamic_indexing = vk::FALSE;
            descriptor_indexing.shader_uniform_buffer_array_non_uniform_indexing = vk::FALSE;
            descriptor_indexing.shader_storage_buffer_array_non_uniform_indexing = vk::FALSE;
            descriptor_indexing.shader_input_attachment_array_non_uniform_indexing = vk::FALSE;
            descriptor_indexing.descriptor_binding_uniform_buffer_update_after_bind = vk::FALSE;
            descriptor_indexing.descriptor_binding_storage_buffer_update_after_bind = vk::FALSE;
            descriptor_indexing.descriptor_binding_uniform_texel_buffer_update_after_bind =
                vk::FALSE;
            descriptor_indexing.descriptor_binding_storage_texel_buffer_update_after_bind =
                vk::FALSE;
            descriptor_indexing.descriptor_binding_variable_descriptor_count = vk::FALSE;
        }

        // VK_EXT_descriptor_buffer requires VK_KHR_buffer_device_address
        if self.extensions.descriptor_buffer
            && !on(self.features.buffer_device_address.buffer_device_address)
        {
            log_warning!("Descriptor buffer needs buffer device address, disabling.");
            remove_extension_feature(
                &mut self.loaded_extensions,
                &mut self.extensions.descriptor_buffer,
                &mut self.features.descriptor_buffer,
                vk::EXT_DESCRIPTOR_BUFFER_NAME,
            );
        }
        // Keep VK_KHR_buffer_device_address enabled whenever supported so the BDA + global
        // bindless path can use PhysicalStorageBuffer addresses without VK_EXT_descriptor_buffer.
        if !on(self.features.buffer_device_address.buffer_device_address) {
            remove_extension_feature(
                &mut self.loaded_extensions,
                &mut self.extensions.buffer_device_address,
                &mut self.features.buffer_device_address,
                vk::KHR_BUFFER_DEVICE_ADDRESS_NAME,
            );
        }

        // The float16 workarounds above keep shaders from doing float16 arithmetic.
        self.float16_math = on(self.features.shader_float16_int8.shader_float16);

        // The Ampere workaround above only concerns guest shaders: enable float16 on the device so host-only shaders (frame
        // generation) may use it. The AMD and Intel workarounds turn it off for every shader, host ones included.
        self.host_float16_supported |= self.float16_math;
        if self.host_float16_supported {
            self.features.shader_float16_int8.shader_float16 = vk::TRUE;
        } else if self.cooperative_hmma_16x8x16 {
            self.cooperative_hmma_16x8x16 = false;
            remove_extension_feature(
                &mut self.loaded_extensions,
                &mut self.extensions.cooperative_matrix,
                &mut self.features.cooperative_matrix,
                vk::KHR_COOPERATIVE_MATRIX_NAME,
            );
        }
        Ok(first_next)
    }

    /// Checks if the physical device is suitable and configures the object state with all necessary info about its properties.
    fn get_suitability(&mut self, requires_swapchain: bool) -> bool {
        // Assume we will be suitable.
        let mut suitable = true;

        // Configure properties.
        self.properties.properties = self.physical.get_properties();

        // Set instance version.
        self.instance_version = self.properties.properties.api_version;

        // Minimum of API version 1.1 is required. (This is well-supported.)
        assert!(self.instance_version >= vk::API_VERSION_1_1);

        // Get the set of supported extensions.
        self.supported_extensions = self
            .physical
            .enumerate_device_extension_properties()
            .iter()
            .filter_map(|property| property.extension_name_as_c_str().ok().map(CStr::to_owned))
            .collect();

        // Generate list of extensions to load.
        self.loaded_extensions.clear();

        let (supported, loaded) = (&self.supported_extensions, &mut self.loaded_extensions);
        if self.instance_version < vk::API_VERSION_1_2 {
            self.extensions.feature_1_2(supported, loaded);
        }
        if self.instance_version < vk::API_VERSION_1_3 {
            self.extensions.feature_1_3(supported, loaded);
        }
        self.extensions.feature_ext(supported, loaded);
        self.extensions.others(supported, loaded);

        // The spec requires enabling VK_KHR_portability_subset on devices that expose it.
        if supported.contains(vk::KHR_PORTABILITY_SUBSET_NAME) {
            loaded.insert(vk::KHR_PORTABILITY_SUBSET_NAME);
        }

        self.extensions.depth_stencil_resolve = self.extensions.depth_stencil_resolve
            && (self.instance_version >= vk::API_VERSION_1_2 || self.extensions.create_renderpass2);
        remove_extension_if_unsuitable(
            loaded,
            self.extensions.depth_stencil_resolve,
            vk::KHR_DEPTH_STENCIL_RESOLVE_NAME,
        );

        if supported.contains(KHR_ROBUSTNESS_2_NAME) {
            loaded.remove(vk::EXT_ROBUSTNESS2_NAME);
            loaded.insert(KHR_ROBUSTNESS_2_NAME);
            self.extensions.robustness_2 = true;
        } else if supported.contains(vk::EXT_ROBUSTNESS2_NAME) {
            loaded.insert(vk::EXT_ROBUSTNESS2_NAME);
            self.extensions.robustness_2 = true;
        } else {
            self.extensions.robustness_2 = false;
        }

        // Some extensions are mandatory. Check those.
        for name in RECOMMENDED_EXTENSIONS {
            if !loaded.contains(name) {
                log_info!("Device doesn't support extension {}", name.to_string_lossy());
            }
        }
        let mut mandatory = MANDATORY_EXTENSIONS.to_vec();
        if requires_swapchain {
            mandatory.push(vk::KHR_SWAPCHAIN_NAME);
        }
        if self.instance_version < vk::API_VERSION_1_2 {
            mandatory.push(vk::EXT_DESCRIPTOR_INDEXING_NAME);
        }
        for name in mandatory {
            if !loaded.contains(name) {
                log_error!("Missing required extension {}", name.to_string_lossy());
                suitable = false;
            }
        }

        // Generate the linked list of features to test.
        // Test all features we know about. If the feature is not available in core at our current API version, and was not enabled
        // by an extension, skip testing the feature.
        let extensions = &self.extensions;
        self.features.feature_1_1(None);
        self.features.feature_ext(Some(extensions));
        self.features
            .feature_1_2((self.instance_version < vk::API_VERSION_1_2).then_some(extensions));
        self.features
            .feature_1_3((self.instance_version < vk::API_VERSION_1_3).then_some(extensions));

        // VK_EXT_device_fault: what the driver knows about a device loss (ReportLoss).
        let has_device_fault_extension = supported.contains(vk::EXT_DEVICE_FAULT_NAME);
        if has_device_fault_extension {
            self.features.device_fault_features.s_type =
                vk::StructureType::PHYSICAL_DEVICE_FAULT_FEATURES_EXT;
        }

        // VK_KHR_present_id + VK_KHR_present_wait: the presenter learns when the display shows a present. The pair is asked for on
        // its own and chained for device creation only when its extensions are enabled. Only host vsync uses them.
        let wants_present_wait = requires_swapchain && loaded.contains(vk::KHR_SWAPCHAIN_NAME);
        if wants_present_wait
            && supported.contains(vk::KHR_PRESENT_ID_NAME)
            && supported.contains(vk::KHR_PRESENT_WAIT_NAME)
        {
            let mut id_features = vk::PhysicalDevicePresentIdFeaturesKHR::default();
            let mut wait_features = vk::PhysicalDevicePresentWaitFeaturesKHR::default();
            self.physical.get_features2(
                &mut vk::PhysicalDeviceFeatures2::default()
                    .push_next(&mut id_features)
                    .push_next(&mut wait_features),
            );
            let enabled = on(id_features.present_id) && on(wait_features.present_wait);
            if enabled {
                loaded.insert(vk::KHR_PRESENT_ID_NAME);
                loaded.insert(vk::KHR_PRESENT_WAIT_NAME);
                self.features.present_id_features.s_type = id_features.s_type;
                self.features.present_id_features.present_id = vk::TRUE;
                self.features.present_wait_features.s_type = wait_features.s_type;
                self.features.present_wait_features.present_wait = vk::TRUE;
            }
            log_info!(
                "VK_KHR_present_id/VK_KHR_present_wait: {}",
                if enabled { "enabled" } else { "not supported by the device" }
            );
        }

        // The features the driver reports are enabled through the same chain at device creation.
        if loaded.contains(vk::KHR_PORTABILITY_SUBSET_NAME) {
            self.features.portability_subset_features.s_type =
                vk::StructureType::PHYSICAL_DEVICE_PORTABILITY_SUBSET_FEATURES_KHR;
        }

        // Perform the feature test.
        let chain = self.features.link();
        // SAFETY: the chain is made of fields of `self.features`, which nothing else touches during the call.
        self.physical.get_features2(unsafe { &mut *chain });

        if has_device_fault_extension {
            loaded.insert(vk::EXT_DEVICE_FAULT_NAME);
            self.features.device_fault_features.device_fault_vendor_binary = vk::FALSE;
        }

        // Base Vulkan 1.0 features are always valid regardless of instance version.
        self.features.features = self.features.features2.features;

        // Features where the absence of the feature may result in a degraded experience. (`FOR_EACH_VK_RECOMMENDED_FEATURE`)
        let recommended = feature_names! { self.features;
            bit16_storage.storage_buffer16_bit_access,
            bit8_storage.storage_buffer8_bit_access,
            custom_border_color.custom_border_colors,
            depth_bias_control.depth_bias_control,
            depth_bias_control.least_representable_value_force_unorm_representation,
            depth_bias_control.depth_bias_exact,
            descriptor_indexing.descriptor_binding_partially_bound,
            descriptor_indexing.shader_sampled_image_array_non_uniform_indexing,
            extended_dynamic_state.extended_dynamic_state,
            format_a4b4g4r4.format_a4b4g4r4,
            robust_image_access.robust_image_access,
            index_type_uint8.index_type_uint8,
            primitive_topology_list_restart.primitive_topology_list_restart,
            provoking_vertex.provoking_vertex_last,
            robustness2.null_descriptor,
            shader_float16_int8.shader_float16,
            shader_float16_int8.shader_int8,
            synchronization2.synchronization2,
            timeline_semaphore.timeline_semaphore,
            transform_feedback.transform_feedback,
            uniform_buffer_standard_layout.uniform_buffer_standard_layout,
            vertex_input_dynamic_state.vertex_input_dynamic_state,
        };
        for (name, supported) in recommended {
            if !supported {
                log_info!("Device doesn't support feature {name}");
            }
        }

        // Some features are mandatory. Check those. (`FOR_EACH_VK_MANDATORY_FEATURE`)
        // C++ asks here for MoltenVK before the driver's properties are read, so on it too each of them is required.
        let mandatory = feature_names! { self.features;
            features.depth_bias_clamp,
            features.depth_clamp,
            features.draw_indirect_first_instance,
            features.dual_src_blend,
            features.fill_mode_non_solid,
            features.fragment_stores_and_atomics,
            features.geometry_shader,
            features.image_cube_array,
            features.independent_blend,
            features.large_points,
            features.logic_op,
            features.multi_draw_indirect,
            features.multi_viewport,
            features.occlusion_query_precise,
            features.robust_buffer_access,
            features.sampler_anisotropy,
            features.sample_rate_shading,
            features.shader_clip_distance,
            features.shader_cull_distance,
            features.shader_image_gather_extended,
            features.shader_storage_image_write_without_format,
            features.tessellation_shader,
            features.vertex_pipeline_stores_and_atomics,
            features.wide_lines,
            host_query_reset.host_query_reset,
            shader_demote_to_helper_invocation.shader_demote_to_helper_invocation,
            shader_draw_parameters.shader_draw_parameters,
            variable_pointer.variable_pointers,
            variable_pointer.variable_pointers_storage_buffer,
        };
        for (name, supported) in mandatory {
            if supported {
                continue;
            }
            if self.is_molten_vk()
                && ["geometry_shader", "logic_op", "shader_cull_distance", "wide_lines"]
                    .contains(&name)
            {
                log_info!("MoltenVK missing feature {name} - using fallback");
            } else {
                log_error!("Missing required feature {name}");
                suitable = false;
            }
        }

        self.get_all_properties();

        if self.extensions.push_descriptor {
            let reported = self.properties.push_descriptor.max_push_descriptors;
            let usable = usable_max_push_descriptors(self.properties.driver.driver_id, reported);
            self.properties.push_descriptor.max_push_descriptors = usable;
            if usable != reported {
                log_info!(
                    "Push descriptor sets limited to {usable} descriptors (the driver reports {reported})"
                );
            }
        }

        // Unload extensions if feature support is insufficient.
        self.remove_unsuitable_extensions();

        // Check limits.
        let limits = &self.properties.properties.limits;
        let limits_report = [
            (65536, limits.max_uniform_buffer_range, "maxUniformBufferRange"),
            (16, limits.max_viewports, "maxViewports"),
            (8, limits.max_color_attachments, "maxColorAttachments"),
            (8, limits.max_clip_distances, "maxClipDistances"),
        ];
        for (min, value, name) in limits_report {
            if value < min {
                log_error!("{name} has to be {min} or greater but it is {value}");
                suitable = false;
            }
        }

        // VK_DYNAMIC_STATE

        // Driver detection variables for workarounds in GetSuitability
        let driver_id = self.properties.driver.driver_id;

        // Samsung: Broken extendedDynamicState3ColorBlendEquation
        // Disable blend equation dynamic state, force static pipeline state
        if self.extensions.extended_dynamic_state3 && driver_id == vk::DriverId::SAMSUNG_PROPRIETARY
        {
            log_warning!("Samsung: Disabling broken extendedDynamicState3ColorBlendEquation");
            let state3 = &mut self.features.extended_dynamic_state3;
            state3.extended_dynamic_state3_color_blend_enable = vk::FALSE;
            state3.extended_dynamic_state3_color_blend_equation = vk::FALSE;
        }

        // Intel Windows < 27.20.100.0: Broken VertexInputDynamicState
        // Same for NVIDIA Proprietary < 580.119.02, unknown when VIDS was first NOT broken
        // Disable VertexInputDynamicState on old Intel Windows drivers
        if self.extensions.vertex_input_dynamic_state {
            let driver_version = self.properties.properties.driver_version;
            let version = (driver_version << 3) >> 3;
            if (driver_id == vk::DriverId::INTEL_PROPRIETARY_WINDOWS
                && version < vk::make_api_version(27, 20, 100, 0))
                || (driver_id == vk::DriverId::NVIDIA_PROPRIETARY
                    && driver_version < nvidia_driver_version(580, 119, 2))
            {
                log_warning!("Disabling broken VK_EXT_vertex_input_dynamic_state");
                remove_extension_feature(
                    &mut self.loaded_extensions,
                    &mut self.extensions.vertex_input_dynamic_state,
                    &mut self.features.vertex_input_dynamic_state,
                    vk::EXT_VERTEX_INPUT_DYNAMIC_STATE_NAME,
                );
            }
        }

        if settings::DYNA_STATE == ExtendedDynamicState::Disabled {
            log_info!("Extended Dynamic State disabled by user setting, clearing all EDS features");
            self.features.extended_dynamic_state.extended_dynamic_state = vk::FALSE;
            self.features.extended_dynamic_state2.extended_dynamic_state2 = vk::FALSE;
            let state3 = &mut self.features.extended_dynamic_state3;
            state3.extended_dynamic_state3_color_blend_enable = vk::FALSE;
            state3.extended_dynamic_state3_color_blend_equation = vk::FALSE;
            state3.extended_dynamic_state3_color_write_mask = vk::FALSE;
            state3.extended_dynamic_state3_depth_clamp_enable = vk::FALSE;
            state3.extended_dynamic_state3_logic_op_enable = vk::FALSE;
        }

        // Return whether we were suitable.
        suitable
    }

    /// The part of `GetSuitability` that reads the properties.
    fn get_all_properties(&mut self) {
        let is_1_2 = self.instance_version >= vk::API_VERSION_1_2;
        let is_1_3 = self.instance_version >= vk::API_VERSION_1_3;
        let (extensions, features) = (&self.extensions, &self.features);
        let properties = &mut self.properties;
        properties.has_texel_buffer_alignment =
            is_1_3 || on(features.texel_buffer_alignment.texel_buffer_alignment);

        // Generate linked list of properties: driver info, the largest single allocation (for a dense image the backing limits
        // would otherwise refuse), and subgroup properties.
        let mut properties2 = vk::PhysicalDeviceProperties2::default()
            .push_next(&mut properties.driver)
            .push_next(&mut properties.maintenance3)
            .push_next(&mut properties.subgroup_properties);

        // Retrieve relevant extension properties.
        if extensions.shader_float_controls {
            properties2 = properties2.push_next(&mut properties.float_controls);
        }
        if extensions.push_descriptor {
            properties2 = properties2.push_next(&mut properties.push_descriptor);
        }
        if extensions.descriptor_indexing || is_1_2 {
            properties2 = properties2.push_next(&mut properties.descriptor_indexing);
        }
        if extensions.depth_stencil_resolve || is_1_2 {
            properties2 = properties2.push_next(&mut properties.depth_stencil_resolve);
        }
        if extensions.descriptor_buffer {
            properties2 = properties2.push_next(&mut properties.descriptor_buffer);
        }
        if extensions.graphics_pipeline_library {
            properties2 = properties2.push_next(&mut properties.graphics_pipeline_library);
        }
        if extensions.subgroup_size_control
            || on(features.subgroup_size_control.subgroup_size_control)
        {
            properties2 = properties2.push_next(&mut properties.subgroup_size_control);
        }
        if properties.has_texel_buffer_alignment {
            properties2 = properties2.push_next(&mut properties.texel_buffer_alignment);
        }
        if extensions.transform_feedback {
            properties2 = properties2.push_next(&mut properties.transform_feedback);
        }
        if extensions.maintenance5 {
            properties2 = properties2.push_next(&mut properties.maintenance5);
        }
        if extensions.pipeline_binary {
            properties2 = properties2.push_next(&mut properties.pipeline_binary);
        }
        if extensions.custom_border_color {
            properties2 = properties2.push_next(&mut properties.custom_border_color);
        }
        if self.supported_extensions.contains(vk::KHR_SHADER_INTEGER_DOT_PRODUCT_NAME) {
            properties2 = properties2.push_next(&mut properties.integer_dot_product);
        }
        if extensions.cooperative_matrix {
            properties2 = properties2.push_next(&mut properties.cooperative_matrix);
        }

        // Perform the property fetch.
        self.physical.get_properties2(&mut properties2);

        // Store base properties
        properties.properties = properties2.properties;
    }

    /// Remove extensions which have incomplete feature support.
    fn remove_unsuitable_extensions(&mut self) {
        let driver_id = self.properties.driver.driver_id;
        let driver_caches_pipelines = self.driver_caches_pipelines();
        let (loaded, extensions, features, properties) = (
            &mut self.loaded_extensions,
            &mut self.extensions,
            &mut self.features,
            &self.properties,
        );

        // VK_EXT_image_compression_control: only to create colour images without DCC on RADV before GFX10 (wave64 only). There DCC
        // is never compressed in the GENERAL layout the upstream reference keeps its images in, and each copy's TRANSFER_SRC/DST -> GENERAL
        // transition decompresses the whole image. RADV_DEBUG=nodcc: 9.5 -> 21 fps in Ocarina of Time's Kokiri Forest on an RX
        // 580.
        extensions.image_compression_control =
            on(features.image_compression_control.image_compression_control)
                && driver_id == vk::DriverId::MESA_RADV
                && properties.subgroup_size_control.min_subgroup_size == 64;
        remove_extension_feature_if_unsuitable(
            loaded,
            extensions.image_compression_control,
            &mut features.image_compression_control,
            vk::EXT_IMAGE_COMPRESSION_CONTROL_NAME,
        );

        // VK_EXT_color_write_enable
        extensions.color_write_enable = on(features.color_write_enable.color_write_enable);
        remove_extension_feature_if_unsuitable(
            loaded,
            extensions.color_write_enable,
            &mut features.color_write_enable,
            vk::EXT_COLOR_WRITE_ENABLE_NAME,
        );

        // VK_EXT_custom_border_color
        if extensions.custom_border_color {
            extensions.custom_border_color = on(features.custom_border_color.custom_border_colors)
                && on(features.custom_border_color.custom_border_color_without_format);
        }
        remove_extension_feature_if_unsuitable(
            loaded,
            extensions.custom_border_color,
            &mut features.custom_border_color,
            vk::EXT_CUSTOM_BORDER_COLOR_NAME,
        );

        // VK_EXT_border_color_swizzle
        if extensions.border_color_swizzle {
            extensions.border_color_swizzle = extensions.custom_border_color
                && on(features.border_color_swizzle.border_color_swizzle);
        }
        remove_extension_feature_if_unsuitable(
            loaded,
            extensions.border_color_swizzle,
            &mut features.border_color_swizzle,
            vk::EXT_BORDER_COLOR_SWIZZLE_NAME,
        );

        // VK_EXT_depth_bias_control
        extensions.depth_bias_control = on(features.depth_bias_control.depth_bias_control)
            && on(features.depth_bias_control.least_representable_value_force_unorm_representation);
        remove_extension_feature_if_unsuitable(
            loaded,
            extensions.depth_bias_control,
            &mut features.depth_bias_control,
            vk::EXT_DEPTH_BIAS_CONTROL_NAME,
        );

        // VK_EXT_depth_clip_control
        extensions.depth_clip_control = on(features.depth_clip_control.depth_clip_control);
        remove_extension_feature_if_unsuitable(
            loaded,
            extensions.depth_clip_control,
            &mut features.depth_clip_control,
            vk::EXT_DEPTH_CLIP_CONTROL_NAME,
        );

        // VK_EXT_descriptor_buffer
        extensions.descriptor_buffer = on(features.descriptor_buffer.descriptor_buffer);
        remove_extension_feature_if_unsuitable(
            loaded,
            extensions.descriptor_buffer,
            &mut features.descriptor_buffer,
            vk::EXT_DESCRIPTOR_BUFFER_NAME,
        );

        // VK_EXT_extended_dynamic_state
        extensions.extended_dynamic_state =
            on(features.extended_dynamic_state.extended_dynamic_state);
        remove_extension_feature_if_unsuitable(
            loaded,
            extensions.extended_dynamic_state,
            &mut features.extended_dynamic_state,
            vk::EXT_EXTENDED_DYNAMIC_STATE_NAME,
        );

        // VK_EXT_extended_dynamic_state2
        extensions.extended_dynamic_state2 =
            on(features.extended_dynamic_state2.extended_dynamic_state2);
        remove_extension_feature_if_unsuitable(
            loaded,
            extensions.extended_dynamic_state2,
            &mut features.extended_dynamic_state2,
            vk::EXT_EXTENDED_DYNAMIC_STATE2_NAME,
        );

        // VK_EXT_extended_dynamic_state3
        let state3 = &features.extended_dynamic_state3;
        self.dynamic_state3_blending = on(state3.extended_dynamic_state3_color_blend_enable)
            && on(state3.extended_dynamic_state3_color_blend_equation)
            && on(state3.extended_dynamic_state3_color_write_mask);

        self.dynamic_state3_depth_clamp_enable =
            on(state3.extended_dynamic_state3_depth_clamp_enable);
        self.dynamic_state3_logic_op_enable = on(state3.extended_dynamic_state3_logic_op_enable);
        self.dynamic_state3_line_raster_mode =
            on(state3.extended_dynamic_state3_line_rasterization_mode)
                && extensions.line_rasterization
                && on(features.line_rasterization.rectangular_lines);
        self.dynamic_state3_conservative_raster_mode =
            on(state3.extended_dynamic_state3_conservative_rasterization_mode)
                && extensions.conservative_rasterization;
        self.dynamic_state3_line_stipple_enable =
            on(state3.extended_dynamic_state3_line_stipple_enable)
                && extensions.line_rasterization
                && on(features.line_rasterization.stippled_rectangular_lines);
        self.dynamic_state3_alpha_to_coverage =
            on(state3.extended_dynamic_state3_alpha_to_coverage_enable);
        self.dynamic_state3_alpha_to_one = on(state3.extended_dynamic_state3_alpha_to_one_enable)
            && on(features.features.alpha_to_one);

        self.dynamic_state3_enables = self.dynamic_state3_depth_clamp_enable
            || self.dynamic_state3_logic_op_enable
            || self.dynamic_state3_line_raster_mode
            || self.dynamic_state3_conservative_raster_mode
            || self.dynamic_state3_line_stipple_enable
            || self.dynamic_state3_alpha_to_coverage
            || self.dynamic_state3_alpha_to_one;

        // Without any of them all are false already, which C++ writes out once more.
        extensions.extended_dynamic_state3 =
            self.dynamic_state3_blending || self.dynamic_state3_enables;
        remove_extension_feature_if_unsuitable(
            loaded,
            extensions.extended_dynamic_state3,
            &mut features.extended_dynamic_state3,
            vk::EXT_EXTENDED_DYNAMIC_STATE3_NAME,
        );

        // VK_EXT_robustness2
        features.robustness2.robust_buffer_access2 = vk::FALSE;
        features.robustness2.robust_image_access2 = vk::FALSE;
        extensions.robustness_2 = on(features.robustness2.null_descriptor);

        let robustness2_extension_name = if loaded.contains(KHR_ROBUSTNESS_2_NAME) {
            KHR_ROBUSTNESS_2_NAME
        } else {
            vk::EXT_ROBUSTNESS2_NAME
        };
        remove_extension_feature_if_unsuitable(
            loaded,
            extensions.robustness_2,
            &mut features.robustness2,
            robustness2_extension_name,
        );

        // Image robustness
        extensions.robust_image_access = on(features.robust_image_access.robust_image_access);
        remove_extension_feature_if_unsuitable(
            loaded,
            extensions.robust_image_access,
            &mut features.robust_image_access,
            vk::EXT_IMAGE_ROBUSTNESS_NAME,
        );

        // VK_KHR_shader_atomic_int64
        extensions.shader_atomic_int64 =
            on(features.shader_atomic_int64.shader_buffer_int64_atomics)
                && on(features.shader_atomic_int64.shader_shared_int64_atomics);
        remove_extension_feature_if_unsuitable(
            loaded,
            extensions.shader_atomic_int64,
            &mut features.shader_atomic_int64,
            vk::KHR_SHADER_ATOMIC_INT64_NAME,
        );

        // VK_EXT_shader_demote_to_helper_invocation
        extensions.shader_demote_to_helper_invocation =
            on(features.shader_demote_to_helper_invocation.shader_demote_to_helper_invocation);
        remove_extension_feature_if_unsuitable(
            loaded,
            extensions.shader_demote_to_helper_invocation,
            &mut features.shader_demote_to_helper_invocation,
            vk::EXT_SHADER_DEMOTE_TO_HELPER_INVOCATION_NAME,
        );

        // VK_EXT_subgroup_size_control
        extensions.subgroup_size_control = on(features.subgroup_size_control.subgroup_size_control)
            && properties.subgroup_size_control.min_subgroup_size <= GUEST_WARP_SIZE
            && properties.subgroup_size_control.max_subgroup_size >= GUEST_WARP_SIZE;
        remove_extension_feature_if_unsuitable(
            loaded,
            extensions.subgroup_size_control,
            &mut features.subgroup_size_control,
            vk::EXT_SUBGROUP_SIZE_CONTROL_NAME,
        );

        // VK_KHR_cooperative_matrix (16x8x16 FP16 subgroup matrices for guest HMMA.16816.F16)
        {
            let coop_enabled_env = std::env::var("NX2EMU_COOPERATIVE_MATRIX").as_deref() != Ok("0");
            let driver_id = properties.driver.driver_id;
            let emulated_amd = (driver_id == vk::DriverId::AMD_PROPRIETARY
                || driver_id == vk::DriverId::AMD_OPEN_SOURCE)
                && !on(properties
                    .integer_dot_product
                    .integer_dot_product4x8_bit_packed_mixed_signedness_accelerated);
            let turing_nvidia = extensions.cooperative_matrix
                && driver_id == vk::DriverId::NVIDIA_PROPRIETARY
                && get_nvidia_architecture(self.physical, &self.supported_extensions)
                    == NvidiaArchitecture::Turing;
            let usable = coop_enabled_env
                && extensions.cooperative_matrix
                && !emulated_amd
                && !turing_nvidia
                && on(features.cooperative_matrix.cooperative_matrix)
                && properties
                    .cooperative_matrix
                    .cooperative_matrix_supported_stages
                    .contains(vk::ShaderStageFlags::COMPUTE)
                && on(features.shader_float16_int8.shader_float16)
                && on(features.vulkan_memory_model.vulkan_memory_model)
                && on(features.vulkan_memory_model.vulkan_memory_model_device_scope)
                && extensions.subgroup_size_control
                && on(features.subgroup_size_control.compute_full_subgroups)
                && properties
                    .subgroup_properties
                    .supported_stages
                    .contains(vk::ShaderStageFlags::COMPUTE)
                && properties.subgroup_properties.subgroup_size == GUEST_WARP_SIZE
                && properties.subgroup_size_control.min_subgroup_size == GUEST_WARP_SIZE
                && properties.subgroup_size_control.max_subgroup_size == GUEST_WARP_SIZE;
            let has_16x8x16_fp16 = if usable {
                let dld = self.physical.dispatch();
                let coop = ash::khr::cooperative_matrix::Instance::new(&dld.entry, &dld.instance);
                // SAFETY: `self.physical` belongs to `dld.instance` and advertises
                // `VK_KHR_cooperative_matrix`.
                unsafe { coop.get_physical_device_cooperative_matrix_properties(*self.physical) }
                    .unwrap_or_default()
                    .iter()
                    .any(|shape| {
                        shape.m_size == 16
                            && shape.n_size == 8
                            && shape.k_size == 16
                            && shape.a_type == vk::ComponentTypeKHR::FLOAT16
                            && shape.b_type == vk::ComponentTypeKHR::FLOAT16
                            && shape.c_type == vk::ComponentTypeKHR::FLOAT16
                            && shape.result_type == vk::ComponentTypeKHR::FLOAT16
                            && shape.saturating_accumulation == vk::FALSE
                            && shape.scope == vk::ScopeKHR::SUBGROUP
                    })
            } else {
                false
            };
            self.cooperative_hmma_16x8x16 = has_16x8x16_fp16;
            extensions.cooperative_matrix = has_16x8x16_fp16;
            features.cooperative_matrix.cooperative_matrix_robust_buffer_access = vk::FALSE;
            remove_extension_feature_if_unsuitable(
                loaded,
                extensions.cooperative_matrix,
                &mut features.cooperative_matrix,
                vk::KHR_COOPERATIVE_MATRIX_NAME,
            );
            if has_16x8x16_fp16 {
                log_info!(
                    "VK_KHR_cooperative_matrix enabled for guest tensor operations (16x8x16 FP16)"
                );
            }
        }

        // VK_EXT_transform_feedback
        extensions.transform_feedback = on(features.transform_feedback.transform_feedback)
            && properties.transform_feedback.max_transform_feedback_buffers > 0;
        remove_extension_feature_if_unsuitable(
            loaded,
            extensions.transform_feedback,
            &mut features.transform_feedback,
            vk::EXT_TRANSFORM_FEEDBACK_NAME,
        );

        // VK_EXT_vertex_input_dynamic_state
        extensions.vertex_input_dynamic_state =
            on(features.vertex_input_dynamic_state.vertex_input_dynamic_state);
        remove_extension_feature_if_unsuitable(
            loaded,
            extensions.vertex_input_dynamic_state,
            &mut features.vertex_input_dynamic_state,
            vk::EXT_VERTEX_INPUT_DYNAMIC_STATE_NAME,
        );

        // VK_KHR_pipeline_executable_properties
        if settings::RENDERER_SHADER_FEEDBACK {
            extensions.pipeline_executable_properties =
                on(features.pipeline_executable_properties.pipeline_executable_info);
            remove_extension_feature_if_unsuitable(
                loaded,
                extensions.pipeline_executable_properties,
                &mut features.pipeline_executable_properties,
                vk::KHR_PIPELINE_EXECUTABLE_PROPERTIES_NAME,
            );
        } else {
            remove_extension_feature(
                loaded,
                &mut extensions.pipeline_executable_properties,
                &mut features.pipeline_executable_properties,
                vk::KHR_PIPELINE_EXECUTABLE_PROPERTIES_NAME,
            );
        }

        let library = &properties.graphics_pipeline_library;
        if !can_use_fast_linked_graphics_pipeline_library(
            extensions.graphics_pipeline_library,
            extensions.pipeline_library,
            on(features.graphics_pipeline_library.graphics_pipeline_library),
            on(library.graphics_pipeline_library_fast_linking),
            on(library.graphics_pipeline_library_independent_interpolation_decoration),
            driver_id,
        ) || !settings::USE_GRAPHICS_PIPELINE_LIBRARY
        {
            remove_extension_feature(
                loaded,
                &mut extensions.graphics_pipeline_library,
                &mut features.graphics_pipeline_library,
                vk::EXT_GRAPHICS_PIPELINE_LIBRARY_NAME,
            );
            remove_extension(
                loaded,
                &mut extensions.pipeline_library,
                vk::KHR_PIPELINE_LIBRARY_NAME,
            );
        }

        // VK_EXT_mesh_shader: Switch 2 titles draw some geometry with task and mesh programs. Only the two stages are used; the
        // multiview, shading rate and query features need more.
        features.mesh_shader.multiview_mesh_shader = vk::FALSE;
        features.mesh_shader.primitive_fragment_shading_rate_mesh_shader = vk::FALSE;
        features.mesh_shader.mesh_shader_queries = vk::FALSE;
        extensions.mesh_shader =
            on(features.mesh_shader.task_shader) && on(features.mesh_shader.mesh_shader);
        // NX2EMU_FORCE_MESH_FALLBACK=1: leave VK_EXT_mesh_shader disabled, so task/mesh draws take the compute fallback a device
        // without it uses.
        if extensions.mesh_shader && std::env::var_os("NX2EMU_FORCE_MESH_FALLBACK").is_some() {
            log_warning!("NX2EMU_FORCE_MESH_FALLBACK: VK_EXT_mesh_shader disabled");
            extensions.mesh_shader = false;
        }
        // Native task/mesh draws hang RDNA2 GPUs, while the compute fallback runs there. RADV faults the TCP at one fixed address
        // per machine, then times out a ring, often with a MODE1 reset (#489, #1275, #1699). AMD's own driver loses the device
        // (#871; in #1934 an RX 6800 XT lost it after 6 minutes and ran 32 on the fallback). RADV exposes mesh shaders from
        // GFX10.3 on and reports accelerated 16-bit dot products only before GFX11. AMD's driver exposes them from RDNA2 on and
        // reports accelerated mixed-signedness dot4 from RDNA3 on. The Mesh Shaders setting picks Native or Compute instead (from
        // community PR #814).
        let dot_product = &properties.integer_dot_product;
        let rdna2_mesh = (driver_id == vk::DriverId::MESA_RADV
            && on(dot_product.integer_dot_product16_bit_unsigned_accelerated))
            || ((driver_id == vk::DriverId::AMD_PROPRIETARY
                || driver_id == vk::DriverId::AMD_OPEN_SOURCE)
                && !on(dot_product.integer_dot_product4x8_bit_packed_mixed_signedness_accelerated));
        let mesh_mode = settings::MESH_SHADERS;
        if extensions.mesh_shader && mesh_mode == MeshShaderMode::Compute {
            log_info!("Mesh Shaders setting: task/mesh draws use the compute fallback");
            extensions.mesh_shader = false;
        } else if extensions.mesh_shader && rdna2_mesh {
            if mesh_mode == MeshShaderMode::Native {
                log_info!("Mesh Shaders setting: native task/mesh draws on AMD RDNA2");
            } else {
                log_info!(
                    "AMD RDNA2: task/mesh draws use the compute fallback, because native mesh draws hang the GPU there"
                );
                extensions.mesh_shader = false;
            }
        }
        remove_extension_feature_if_unsuitable(
            loaded,
            extensions.mesh_shader,
            &mut features.mesh_shader,
            vk::EXT_MESH_SHADER_NAME,
        );

        // VK_EXT_external_memory_dma_buf depends on VK_KHR_external_memory_fd.
        if extensions.external_memory_dma_buf && !extensions.external_memory_fd {
            remove_extension(
                loaded,
                &mut extensions.external_memory_dma_buf,
                vk::EXT_EXTERNAL_MEMORY_DMA_BUF_NAME,
            );
        }

        // VK_KHR_shader_quad_control
        // Quad control depends on maximal reconvergence; advertise neither unless the dependency is enabled on the logical device
        // too.
        extensions.shader_maximal_reconvergence =
            on(features.shader_maximal_reconvergence.shader_maximal_reconvergence);
        remove_extension_feature_if_unsuitable(
            loaded,
            extensions.shader_maximal_reconvergence,
            &mut features.shader_maximal_reconvergence,
            vk::KHR_SHADER_MAXIMAL_RECONVERGENCE_NAME,
        );
        extensions.shader_quad_control = on(features.shader_quad_control.shader_quad_control)
            && extensions.shader_maximal_reconvergence;
        remove_extension_feature_if_unsuitable(
            loaded,
            extensions.shader_quad_control,
            &mut features.shader_quad_control,
            vk::KHR_SHADER_QUAD_CONTROL_NAME,
        );

        // VK_KHR_workgroup_memory_explicit_layout
        let explicit_layout = &features.workgroup_memory_explicit_layout;
        extensions.workgroup_memory_explicit_layout =
            on(explicit_layout.workgroup_memory_explicit_layout)
                && on(explicit_layout.workgroup_memory_explicit_layout_scalar_block_layout);
        remove_extension_feature_if_unsuitable(
            loaded,
            extensions.workgroup_memory_explicit_layout,
            &mut features.workgroup_memory_explicit_layout,
            vk::KHR_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_NAME,
        );

        // VK_KHR_maintenance1 to VK_KHR_maintenance3
        extensions.maintenance1 = loaded.contains(vk::KHR_MAINTENANCE1_NAME);
        extensions.maintenance2 = loaded.contains(vk::KHR_MAINTENANCE2_NAME);
        extensions.maintenance3 = loaded.contains(vk::KHR_MAINTENANCE3_NAME);

        // VK_KHR_maintenance4
        extensions.maintenance4 = on(features.maintenance4.maintenance4);
        remove_extension_feature_if_unsuitable(
            loaded,
            extensions.maintenance4,
            &mut features.maintenance4,
            vk::KHR_MAINTENANCE4_NAME,
        );

        // VK_KHR_maintenance5
        extensions.maintenance5 = on(features.maintenance5.maintenance5);
        remove_extension_feature_if_unsuitable(
            loaded,
            extensions.maintenance5,
            &mut features.maintenance5,
            vk::KHR_MAINTENANCE5_NAME,
        );

        // VK_KHR_pipeline_binary (needs maintenance5 for the capture flag), kept to drivers without a disk cache of their own
        // (DriverCachesPipelines) that don't prefer their internal cache: the store would only duplicate it there
        // (PipelineBinaries). NVIDIA 610.88 also gave ~7.8 MB of blobs a pipeline: one Ocarina of Time session stored 2.3 GB.
        // AMD's proprietary driver is the exception: its disk cache never keeps graphics pipelines with
        // VK_DYNAMIC_STATE_VERTEX_INPUT_EXT (#770), so an RX 6650 XT rebuilt ~5,800 boot pipelines at ~120 ms each (12-15 min to
        // the first frame) at every boot, and turning dynamic vertex input off lost the device on the first pipeline. The store
        // keeps them instead.
        let amd_binaries = driver_id == vk::DriverId::AMD_PROPRIETARY;
        let binary = &properties.pipeline_binary;
        if extensions.pipeline_binary {
            log_info!(
                "VK_KHR_pipeline_binary: pipelineBinaries {}, internal cache {}, prefers internal cache {}, compressed data {}",
                on(features.pipeline_binary.pipeline_binaries),
                on(binary.pipeline_binary_internal_cache),
                on(binary.pipeline_binary_prefers_internal_cache),
                on(binary.pipeline_binary_compressed_data)
            );
        }
        extensions.pipeline_binary = on(features.pipeline_binary.pipeline_binaries)
            && extensions.maintenance5
            && !on(binary.pipeline_binary_prefers_internal_cache)
            && (!driver_caches_pipelines || amd_binaries);
        remove_extension_feature_if_unsuitable(
            loaded,
            extensions.pipeline_binary,
            &mut features.pipeline_binary,
            KHR_PIPELINE_BINARY_NAME,
        );

        // VK_KHR_maintenance6
        extensions.maintenance6 = on(features.maintenance6.maintenance6);
        remove_extension_feature_if_unsuitable(
            loaded,
            extensions.maintenance6,
            &mut features.maintenance6,
            vk::KHR_MAINTENANCE6_NAME,
        );

        // VK_KHR_maintenance7 and VK_KHR_maintenance8
        extensions.maintenance7 = loaded.contains(KHR_MAINTENANCE7_NAME);
        extensions.maintenance8 = loaded.contains(KHR_MAINTENANCE8_NAME);

        // VK_KHR_synchronization2
        extensions.synchronization2 = on(features.synchronization2.synchronization2);
        remove_extension_feature_if_unsuitable(
            loaded,
            extensions.synchronization2,
            &mut features.synchronization2,
            vk::KHR_SYNCHRONIZATION2_NAME,
        );
    }

    /// Sets up queue families.
    fn setup_families(&mut self, surface: vk::SurfaceKHR) -> VkResult<()> {
        let has_surface = surface != vk::SurfaceKHR::null();
        let queue_family_properties = self.physical.get_queue_family_properties();
        let mut graphics = None;
        let mut present = None;
        for (index, queue_family) in queue_family_properties.iter().enumerate() {
            if graphics.is_some() && (present.is_some() || !has_surface) {
                break;
            }
            if queue_family.queue_count == 0 {
                continue;
            }
            if queue_family.queue_flags.contains(vk::QueueFlags::GRAPHICS) {
                graphics = Some(index as u32);
            }
            if has_surface && self.physical.get_surface_support_khr(index as u32, surface)? {
                present = Some(index as u32);
            }
        }
        let Some(graphics) = graphics else {
            log_error!("Device lacks a graphics queue");
            return Err(vk::Result::ERROR_FEATURE_NOT_PRESENT);
        };
        if has_surface && present.is_none() {
            log_error!("Device lacks a present queue");
            return Err(vk::Result::ERROR_FEATURE_NOT_PRESENT);
        }
        self.graphics_family = graphics;
        self.graphics_family_sparse_binding = queue_family_properties[graphics as usize]
            .queue_flags
            .contains(vk::QueueFlags::SPARSE_BINDING);
        if let Some(present) = present {
            self.present_family = present;
        }
        Ok(())
    }

    /// Collects information about the device's local memory.
    fn collect_physical_memory_info(&mut self) {
        // Calculate limits using memory budget
        let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mem_properties = if self.extensions.memory_budget {
            self.physical.get_memory_properties_budget(&mut budget)
        } else {
            self.physical.get_memory_properties()
        };
        self.device_access_memory = 0;
        let mut device_initial_usage = 0;
        let mut local_memory = 0;
        // NX2EMU_VRAM_LIMIT_MIB=<n>: treat every device-local heap as n MiB (small card tests).
        if let Ok(value) = std::env::var("NX2EMU_VRAM_LIMIT_MIB") {
            self.heap_size_limit = value.parse::<u64>().unwrap_or(0) << 20;
            if self.heap_size_limit != 0 {
                log_info!(
                    "NX2EMU_VRAM_LIMIT_MIB: device-local heaps limited to {} MiB",
                    self.heap_size_limit >> 20
                );
            } else {
                log_warning!("NX2EMU_VRAM_LIMIT_MIB={value} is not a size in MiB, ignored");
            }
        }
        let heap_size_limit = self.heap_size_limit;
        let limit = |size: u64| if heap_size_limit != 0 { size.min(heap_size_limit) } else { size };
        let is_local =
            |heap: &vk::MemoryHeap| heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL);
        for (element, heap) in mem_properties.memory_heaps_as_slice().iter().enumerate() {
            let is_heap_local = is_local(heap);
            if !self.is_integrated && !is_heap_local {
                continue;
            }
            self.valid_heap_memory.push(element);
            let main = &mem_properties.memory_heaps[self.main_heap];
            let mut heap_size = heap.size;
            if is_heap_local {
                if !is_local(main) || heap_size > main.size {
                    self.main_heap = element;
                }
                heap_size = limit(heap_size);
                local_memory += heap_size;
            }
            if self.extensions.memory_budget {
                device_initial_usage += budget.heap_usage[element];
                self.device_access_memory += if is_heap_local {
                    limit(budget.heap_budget[element])
                } else {
                    budget.heap_budget[element]
                };
                continue;
            }
            self.device_access_memory += heap_size;
        }
        let main = &mem_properties.memory_heaps[self.main_heap];
        self.main_heap_size = limit(main.size);
        if is_local(main) {
            let main_heap_budget = limit(budget.heap_budget[self.main_heap]);
            self.device_buffer_pool_block_size = select_device_buffer_pool_block_size(
                self.properties.properties.device_type == vk::PhysicalDeviceType::DISCRETE_GPU,
                self.main_heap_size,
                main_heap_budget,
            );
            if self.device_buffer_pool_block_size != SEPARATE_POOL_BLOCK_SIZE {
                log_info!(
                    "Device buffer pool: {} MiB blocks (heap {} MiB, budget {} MiB)",
                    self.device_buffer_pool_block_size >> 20,
                    self.main_heap_size >> 20,
                    main_heap_budget >> 20
                );
            }
        }
        let aggressive = common_settings::values.vram_usage_mode == VramUsageMode::Aggressive;
        if self.is_integrated {
            let available_memory =
                self.device_access_memory.wrapping_sub(device_initial_usage) as i64;
            let host_ram = get_host_ram();
            let memory_size = select_integrated_vram_cap(
                settings::CURRENT_PROGRAM_IS_SWITCH2,
                aggressive,
                host_ram.bytes,
                host_ram.installed,
                available_memory,
            ) as i64;
            self.device_access_memory = (available_memory - (8 * GIB) as i64)
                .min(memory_size)
                .max((local_memory as i64).min(memory_size))
                as u64;
        } else {
            let reserve_memory = (self.device_access_memory / 8).min(GIB);
            self.device_access_memory -= reserve_memory;
            if !aggressive {
                // Account for resolution scaling in memory limits. Switch 2 titles have a 9 GiB
                // unified game memory budget, so capping discrete GPUs at Switch 1's 6 GiB base
                // forces continuous TextureCache GC writeback stalls (`runtime.finish()`) on 12+
                // GiB cards while gigabytes of VRAM sit idle.
                let normal_memory =
                    if settings::CURRENT_PROGRAM_IS_SWITCH2 { 10 * GIB } else { 6 * GIB };
                let scaler_memory =
                    GIB * u64::from(common_settings::values.resolution_info.scale_up(1));
                self.device_access_memory =
                    self.device_access_memory.min(normal_memory + scaler_memory);
            }
        }
    }

    /// Collects information about attached tools.
    fn collect_tooling_info(&mut self) {
        if !self.extensions.tooling_info {
            return;
        }
        for tool in self.physical.get_physical_device_tool_properties() {
            let name = tool.name_as_c_str().unwrap_or_default().to_string_lossy().into_owned();
            log_info!("Attached debugging tool: {name}");
            self.has_renderdoc |= name == "RenderDoc";
            self.has_nsight_graphics |= name == "NVIDIA Nsight Graphics";
            self.has_radeon_gpu_profiler |= name == "Radeon GPU Profiler";
        }
    }

    /// Returns true if ASTC textures are natively supported.
    fn compute_is_optimal_astc_supported(&self) -> bool {
        const ASTC_FORMATS: [vk::Format; 28] = [
            vk::Format::ASTC_4X4_UNORM_BLOCK,
            vk::Format::ASTC_4X4_SRGB_BLOCK,
            vk::Format::ASTC_5X4_UNORM_BLOCK,
            vk::Format::ASTC_5X4_SRGB_BLOCK,
            vk::Format::ASTC_5X5_UNORM_BLOCK,
            vk::Format::ASTC_5X5_SRGB_BLOCK,
            vk::Format::ASTC_6X5_UNORM_BLOCK,
            vk::Format::ASTC_6X5_SRGB_BLOCK,
            vk::Format::ASTC_6X6_UNORM_BLOCK,
            vk::Format::ASTC_6X6_SRGB_BLOCK,
            vk::Format::ASTC_8X5_UNORM_BLOCK,
            vk::Format::ASTC_8X5_SRGB_BLOCK,
            vk::Format::ASTC_8X6_UNORM_BLOCK,
            vk::Format::ASTC_8X6_SRGB_BLOCK,
            vk::Format::ASTC_8X8_UNORM_BLOCK,
            vk::Format::ASTC_8X8_SRGB_BLOCK,
            vk::Format::ASTC_10X5_UNORM_BLOCK,
            vk::Format::ASTC_10X5_SRGB_BLOCK,
            vk::Format::ASTC_10X6_UNORM_BLOCK,
            vk::Format::ASTC_10X6_SRGB_BLOCK,
            vk::Format::ASTC_10X8_UNORM_BLOCK,
            vk::Format::ASTC_10X8_SRGB_BLOCK,
            vk::Format::ASTC_10X10_UNORM_BLOCK,
            vk::Format::ASTC_10X10_SRGB_BLOCK,
            vk::Format::ASTC_12X10_UNORM_BLOCK,
            vk::Format::ASTC_12X10_SRGB_BLOCK,
            vk::Format::ASTC_12X12_UNORM_BLOCK,
            vk::Format::ASTC_12X12_SRGB_BLOCK,
        ];
        if !on(self.features.features.texture_compression_astc_ldr) {
            return false;
        }
        let format_feature_usage = vk::FormatFeatureFlags::SAMPLED_IMAGE
            | vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR
            | vk::FormatFeatureFlags::TRANSFER_SRC
            | vk::FormatFeatureFlags::TRANSFER_DST;
        ASTC_FORMATS.iter().all(|&format| {
            self.physical
                .get_format_properties(format)
                .optimal_tiling_features
                .contains(format_feature_usage)
        })
    }

    /// Returns true if the device natively supports blitting depth stencil images.
    fn test_depth_stencil_blits(&self, format: vk::Format) -> bool {
        self.format_properties[&format]
            .optimal_tiling_features
            .contains(vk::FormatFeatureFlags::BLIT_SRC | vk::FormatFeatureFlags::BLIT_DST)
    }

    /// Returns a format supported by the device for the passed requirements.
    /// `wanted_format`: The ideal format to be returned. It may not be the returned format.
    /// `wanted_usage`: The usage that must be fulfilled even if the format is not supported.
    /// `format_type`: Format type usage.
    pub fn get_supported_format(
        &self,
        wanted_format: vk::Format,
        wanted_usage: vk::FormatFeatureFlags,
        format_type: FormatType,
    ) -> vk::Format {
        if self.is_format_supported(wanted_format, wanted_usage, format_type) {
            return wanted_format;
        }
        // The wanted format is not supported by hardware, search for alternatives
        let Some(alternatives) = get_format_alternatives(wanted_format) else {
            log_error!(
                "Format={wanted_format:?} with usage={wanted_usage:?} and type={format_type:?} has no defined alternatives and \
                 host hardware does not support it"
            );
            return wanted_format;
        };
        if let Some(&alternative) = alternatives
            .iter()
            .find(|&&format| self.is_format_supported(format, wanted_usage, format_type))
        {
            return alternative;
        }

        // No alternatives found, panic
        log_error!(
            "Format={wanted_format:?} with usage={wanted_usage:?} and type={format_type:?} is not supported by the host hardware \
             and doesn't support any of the alternatives"
        );
        wanted_format
    }

    /// Returns true if a format is supported.
    pub fn is_format_supported(
        &self,
        wanted_format: vk::Format,
        wanted_usage: vk::FormatFeatureFlags,
        format_type: FormatType,
    ) -> bool {
        let Some(properties) = self.format_properties.get(&wanted_format) else {
            log_error!("Unimplemented format query={wanted_format:?}");
            return true;
        };
        get_format_features(properties, format_type).contains(wanted_usage)
    }

    /// Returns the name of the VkDriverId reported from Vulkan.
    pub fn get_driver_name(&self) -> String {
        vkw::get_driver_name(&self.properties.driver)
    }

    pub fn get_device_buffer_pool_block_size(&self) -> vk::DeviceSize {
        self.device_buffer_pool_block_size
    }

    /// Returns the physical device.
    pub fn get_physical(&self) -> PhysicalDevice {
        self.physical
    }

    /// Returns the instance the device was created from.
    pub fn get_instance(&self) -> vk::Instance {
        self.instance
    }

    /// The functions of that instance (`dld` in C++ has them with those of the device).
    pub fn get_instance_dispatch(&self) -> &'static InstanceDispatch {
        self.instance_dld
    }

    /// Returns main graphics queue family index.
    pub fn get_graphics_family(&self) -> u32 {
        self.graphics_family
    }

    /// Returns main present queue family index.
    pub fn get_present_family(&self) -> u32 {
        self.present_family
    }

    /// Returns the current Vulkan API version provided in Vulkan-formatted version numbers.
    pub fn api_version(&self) -> u32 {
        self.properties.properties.api_version
    }

    /// Returns the current driver version provided in Vulkan-formatted version numbers.
    pub fn get_driver_version(&self) -> u32 {
        self.properties.properties.driver_version
    }

    /// Returns the PCI device ID of the physical device.
    pub fn get_device_id(&self) -> u32 {
        self.properties.properties.device_id
    }

    /// Returns the PCI vendor ID of the physical device.
    pub fn get_vendor_id(&self) -> u32 {
        self.properties.properties.vendor_id
    }

    /// Returns the UUID the driver's pipeline cache data is valid for.
    pub fn get_pipeline_cache_uuid(&self) -> &[u8; vk::UUID_SIZE] {
        &self.properties.properties.pipeline_cache_uuid
    }

    /// Returns the device name.
    pub fn get_model_name(&self) -> &str {
        self.properties
            .properties
            .device_name_as_c_str()
            .ok()
            .and_then(|name| name.to_str().ok())
            .unwrap_or_default()
    }

    /// Returns the driver ID.
    pub fn get_driver_id(&self) -> vk::DriverId {
        self.properties.driver.driver_id
    }

    pub fn is_sparse_binding_supported(&self) -> bool {
        on(self.features.features.sparse_binding) && self.graphics_family_sparse_binding
    }

    /// 2D images whose memory can be bound in parts, on the graphics queue.
    pub fn is_sparse_residency_image_2d_supported(&self) -> bool {
        self.is_sparse_binding_supported() && on(self.features.features.sparse_residency_image2_d)
    }

    /// Whether a sparse image may bind the same memory to several of its blocks.
    pub fn is_sparse_residency_aliased_supported(&self) -> bool {
        self.is_sparse_residency_image_2d_supported()
            && on(self.features.features.sparse_residency_aliased)
    }

    /// Whether images with no memory bound may be sampled and used as attachments. AMD's drivers fault on it (the GPU hangs
    /// shortly after the first such draw), so large images there are backed normally. RADV is counted in until someone shows it
    /// doesn't need it. NX2EMU_SPARSE_UNBACKED=1 allows unbound images on any driver, =0 on none.
    pub fn can_use_unbacked_sparse_images(&self) -> bool {
        static FORCED: OnceLock<Option<bool>> = OnceLock::new();
        let forced = FORCED.get_or_init(|| {
            match std::env::var("NX2EMU_SPARSE_UNBACKED").ok()?.as_bytes().first()? {
                b'0' => Some(false),
                b'1' => Some(true),
                _ => None,
            }
        });
        if let Some(forced) = forced {
            return *forced;
        }
        !matches!(
            self.get_driver_id(),
            vk::DriverId::AMD_PROPRIETARY | vk::DriverId::AMD_OPEN_SOURCE | vk::DriverId::MESA_RADV
        )
    }

    /// Whether a pipeline cache can be read while pipelines build into it, as Vulkan allows. Intel's Windows driver crashes in
    /// vkGetPipelineCacheData when a build is running.
    pub fn can_read_pipeline_cache_during_builds(&self) -> bool {
        self.get_driver_id() != vk::DriverId::INTEL_PROPRIETARY_WINDOWS
    }

    /// Returns true for tile-based deferred renderers.
    pub fn is_tiler(&self) -> bool {
        matches!(
            self.get_driver_id(),
            vk::DriverId::QUALCOMM_PROPRIETARY
                | vk::DriverId::ARM_PROPRIETARY
                | vk::DriverId::SAMSUNG_PROPRIETARY
                | vk::DriverId::MESA_TURNIP
        )
    }

    pub fn should_boost_clocks(&self) -> bool {
        let vendor_id = self.properties.properties.vendor_id;
        let device_id = self.properties.properties.device_id;

        let validated_driver = matches!(
            self.get_driver_id(),
            vk::DriverId::AMD_PROPRIETARY
                | vk::DriverId::AMD_OPEN_SOURCE
                | vk::DriverId::MESA_RADV
                | vk::DriverId::NVIDIA_PROPRIETARY
                | vk::DriverId::INTEL_PROPRIETARY_WINDOWS
                | vk::DriverId::INTEL_OPEN_SOURCE_MESA
                | vk::DriverId::QUALCOMM_PROPRIETARY
                | vk::DriverId::MESA_TURNIP
                | vk::DriverId::SAMSUNG_PROPRIETARY
        );

        let is_steam_deck = vendor_id == 0x1002 && (device_id == 0x163F || device_id == 0x1435);

        let is_debugging = self.has_debugging_tool_attached();

        validated_driver && !is_steam_deck && !is_debugging
    }

    /// Returns uniform buffer alignment requirement.
    pub fn get_uniform_buffer_alignment(&self) -> vk::DeviceSize {
        self.properties.properties.limits.min_uniform_buffer_offset_alignment
    }

    /// Returns storage alignment requirement.
    pub fn get_storage_buffer_alignment(&self) -> vk::DeviceSize {
        self.properties.properties.limits.min_storage_buffer_offset_alignment
    }

    /// Returns the maximum range for storage buffers.
    pub fn get_max_storage_buffer_range(&self) -> vk::DeviceSize {
        self.properties.properties.limits.max_storage_buffer_range.into()
    }

    pub fn get_max_texel_buffer_elements(&self) -> u32 {
        self.properties.properties.limits.max_texel_buffer_elements
    }

    pub fn get_texel_buffer_offset_alignment(
        &self,
        texel_alignment: vk::DeviceSize,
    ) -> vk::DeviceSize {
        if !self.properties.has_texel_buffer_alignment {
            return self.properties.properties.limits.min_texel_buffer_offset_alignment;
        }
        let limits = &self.properties.texel_buffer_alignment;
        let effective = |alignment: vk::DeviceSize, single_texel: vk::Bool32| {
            if on(single_texel) { alignment.min(texel_alignment) } else { alignment }
        };
        effective(
            limits.uniform_texel_buffer_offset_alignment_bytes,
            limits.uniform_texel_buffer_offset_single_texel_alignment,
        )
        .max(effective(
            limits.storage_texel_buffer_offset_alignment_bytes,
            limits.storage_texel_buffer_offset_single_texel_alignment,
        ))
    }

    pub fn get_max_compute_work_group_count(&self) -> [u32; 3] {
        self.properties.properties.limits.max_compute_work_group_count
    }

    pub fn get_max_compute_work_group_invocations(&self) -> u32 {
        self.properties.properties.limits.max_compute_work_group_invocations
    }

    pub fn get_max_compute_work_group_size(&self) -> [u32; 3] {
        self.properties.properties.limits.max_compute_work_group_size
    }

    /// Returns the maximum size for push constants.
    pub fn get_max_push_constants_size(&self) -> vk::DeviceSize {
        self.properties.properties.limits.max_push_constants_size.into()
    }

    /// Returns float control properties of the device.
    pub fn float_control_properties(&self) -> &vk::PhysicalDeviceFloatControlsProperties<'static> {
        &self.properties.float_controls
    }

    pub fn is_optimal_astc_supported(&self) -> bool {
        self.is_optimal_astc_supported
    }

    /// Returns true if descriptor aliasing is natively supported.
    pub fn is_descriptor_aliasing_supported(&self) -> bool {
        !self.has_broken_descriptor_aliasing
    }

    /// Returns true if storage buffer pointers can be chosen per invocation and decorated NonUniform.
    pub fn is_non_uniform_storage_buffer_pointer_supported(&self) -> bool {
        on(self.features.variable_pointer.variable_pointers_storage_buffer)
            && (self.instance_version >= vk::API_VERSION_1_2 || self.extensions.descriptor_indexing)
    }

    /// Returns true if the device supports float16 natively.
    pub fn is_float16_supported(&self) -> bool {
        self.float16_math
    }

    /// Whether host-only shaders (frame generation) may use float16. Unlike IsFloat16Supported, it stays on under the NVIDIA Ampere
    /// workaround, which concerns guest shaders only.
    pub fn is_host_float16_supported(&self) -> bool {
        self.host_float16_supported
    }

    /// Returns true if the device warp size can potentially be bigger than guest's warp size.
    pub fn is_warp_size_potentially_bigger_than_guest(&self) -> bool {
        self.is_warp_potentially_bigger
    }

    /// Returns true if the device can be forced to use the guest warp size. Lavapipe's subgroups are 8 wide and can't be forced to
    /// 32.
    pub fn is_guest_warp_size_supported(&self, stage: vk::ShaderStageFlags) -> bool {
        let control = &self.properties.subgroup_size_control;
        control.required_subgroup_size_stages.intersects(stage)
            && control.min_subgroup_size <= GUEST_WARP_SIZE
            && GUEST_WARP_SIZE <= control.max_subgroup_size
    }

    /// Returns true if the device supports the provided subgroup feature.
    pub fn is_subgroup_feature_supported(&self, feature: vk::SubgroupFeatureFlags) -> bool {
        self.properties.subgroup_properties.supported_operations.intersects(feature)
    }

    pub fn get_subgroup_supported_stages(&self) -> vk::ShaderStageFlags {
        self.properties.subgroup_properties.supported_stages
    }

    pub fn get_max_subgroup_size(&self) -> u32 {
        self.properties
            .subgroup_properties
            .subgroup_size
            .max(self.properties.subgroup_size_control.max_subgroup_size)
    }

    /// Returns the maximum number of push descriptors.
    pub fn max_push_descriptors(&self) -> u32 {
        self.properties.push_descriptor.max_push_descriptors
    }

    pub fn core_sampled_limits(&self) -> SampledDescriptorLimits {
        core_sampled_descriptor_limits(&self.properties.properties.limits)
    }

    /// Returns the sampled descriptor limits of sets from update-after-bind pools, when they are larger than the core limits.
    pub fn update_after_bind_sampled_limits(&self) -> Option<SampledDescriptorLimits> {
        update_after_bind_sampled_descriptor_limits(
            &self.properties.properties.limits,
            &self.properties.descriptor_indexing,
        )
    }

    /// Returns the descriptor buffer properties of the device.
    pub fn descriptor_indexing_properties(
        &self,
    ) -> &vk::PhysicalDeviceDescriptorIndexingProperties<'static> {
        &self.properties.descriptor_indexing
    }

    /// The upstream reference runs its native `VK_EXT_descriptor_buffer` + Set 1 separate arrays + `Bindings`
    /// Vulkan binding ABI rather than the custom `NX2_BINDLESS_BDA` detour.
    #[must_use]
    pub const fn is_bindless_bda_supported(&self) -> bool {
        false
    }

    pub fn descriptor_buffer_properties(
        &self,
    ) -> &vk::PhysicalDeviceDescriptorBufferPropertiesEXT<'static> {
        &self.properties.descriptor_buffer
    }

    /// Returns true if formatless image load is supported. NX2EMU_NO_FORMATLESS_READS=1 turns it off, so the path of devices
    /// without it (Kepler) runs anywhere, lavapipe included.
    pub fn is_formatless_image_load_supported(&self) -> bool {
        static DISABLED: OnceLock<bool> = OnceLock::new();
        let disabled =
            *DISABLED.get_or_init(|| std::env::var_os("NX2EMU_NO_FORMATLESS_READS").is_some());
        on(self.features.features.shader_storage_image_read_without_format) && !disabled
    }

    /// Returns true when blitting from and to D24S8 images is supported.
    pub fn is_blit_depth24_stencil8_supported(&self) -> bool {
        self.is_blit_depth24_stencil8_supported
    }

    /// Returns true when blitting from and to D32S8 images is supported.
    pub fn is_blit_depth32_stencil8_supported(&self) -> bool {
        self.is_blit_depth32_stencil8_supported
    }

    /// Returns true if presents can carry an id and be waited for, through either version of the extensions. A swapchain may still
    /// have neither (Swapchain::HasPresentIds).
    pub fn is_present_wait_enabled(&self) -> bool {
        self.is_khr_present_wait_enabled() || self.is_khr_present_wait2_enabled()
    }

    /// Returns true if VK_KHR_present_id and VK_KHR_present_wait are enabled.
    pub fn is_khr_present_wait_enabled(&self) -> bool {
        on(self.features.present_id_features.present_id)
            && on(self.features.present_wait_features.present_wait)
    }

    /// Returns true if VK_KHR_present_id2 and VK_KHR_present_wait2 are enabled: never here, as `ash` 0.38 does not have them.
    pub fn is_khr_present_wait2_enabled(&self) -> bool {
        false
    }

    pub fn is_workgroup_memory_explicit_layout_8bit_access_supported(&self) -> bool {
        self.extensions.workgroup_memory_explicit_layout
            && on(self
                .features
                .workgroup_memory_explicit_layout
                .workgroup_memory_explicit_layout8_bit_access)
            && on(self.features.shader_float16_int8.shader_int8)
    }

    pub fn is_workgroup_memory_explicit_layout_16bit_access_supported(&self) -> bool {
        self.extensions.workgroup_memory_explicit_layout
            && on(self
                .features
                .workgroup_memory_explicit_layout
                .workgroup_memory_explicit_layout16_bit_access)
            && on(self.features.features.shader_int16)
    }

    /// The four ways to run the guest's HMMA on the host's cooperative matrices are left out, so the shaders emulate it.
    pub fn is_cooperative_hmma_supported(&self) -> bool {
        false
    }

    pub fn is_cooperative_hmma_16x16x16_supported(&self) -> bool {
        false
    }

    pub fn is_cooperative_hmma_8x8x8_supported(&self) -> bool {
        false
    }

    pub fn is_cooperative_hmma_8x16x16_supported(&self) -> bool {
        false
    }

    /// Returns true if the device supports VK_KHR_shader_maximal_reconvergence.
    pub fn is_khr_shader_maximal_reconvergence_supported(&self) -> bool {
        self.extensions.shader_maximal_reconvergence
            && on(self.features.shader_maximal_reconvergence.shader_maximal_reconvergence)
    }

    /// Returns true if the device supports VK_KHR_shader_quad_control.
    pub fn is_khr_shader_quad_control_supported(&self) -> bool {
        self.extensions.shader_quad_control
            && on(self.features.shader_quad_control.shader_quad_control)
    }

    /// Returns the largest patch size (control points, and TCS output vertices) a pipeline allows.
    pub fn get_max_tessellation_patch_size(&self) -> u32 {
        self.properties.properties.limits.max_tessellation_patch_size
    }

    /// Returns true if the device supports task and mesh shaders (VK_EXT_mesh_shader).
    pub fn is_ext_mesh_shader_supported(&self) -> bool {
        self.extensions.mesh_shader
            && on(self.features.mesh_shader.task_shader)
            && on(self.features.mesh_shader.mesh_shader)
    }

    /// Returns true if the device loaded `VK_KHR_external_memory_fd` and
    /// `VK_EXT_external_memory_dma_buf` for zero-copy Linux DRM PRIME DMA-BUF export.
    pub fn is_ext_external_memory_dma_buf_supported(&self) -> bool {
        self.extensions.external_memory_fd && self.extensions.external_memory_dma_buf
    }

    /// Returns true if the device supports VK_KHR_image_format_list.
    pub fn is_khr_image_format_list_supported(&self) -> bool {
        self.extensions.image_format_list || self.instance_version >= vk::API_VERSION_1_2
    }

    /// Returns true if the device supports VK_KHR_create_renderpass2.
    pub fn is_khr_create_render_pass2_supported(&self) -> bool {
        self.extensions.create_renderpass2 || self.instance_version >= vk::API_VERSION_1_2
    }

    /// Returns true if the device supports VK_KHR_depth_stencil_resolve.
    pub fn is_khr_depth_stencil_resolve_supported(&self) -> bool {
        (self.extensions.depth_stencil_resolve || self.instance_version >= vk::API_VERSION_1_2)
            && self.is_khr_create_render_pass2_supported()
    }

    /// Returns the supported resolve modes for the depth aspect.
    pub fn get_depth_resolve_modes(&self) -> vk::ResolveModeFlags {
        self.properties.depth_stencil_resolve.supported_depth_resolve_modes
    }

    /// Returns the supported resolve modes for the stencil aspect.
    pub fn get_stencil_resolve_modes(&self) -> vk::ResolveModeFlags {
        self.properties.depth_stencil_resolve.supported_stencil_resolve_modes
    }

    /// Returns true if only one of the depth and stencil aspects may be resolved.
    pub fn supports_independent_resolve_none(&self) -> bool {
        on(self.properties.depth_stencil_resolve.independent_resolve_none)
    }

    /// Returns true if depth/stencil operations can be performed efficiently. Either through shader export or hardware blits.
    pub fn can_perform_depth_stencil_operations(&self) -> bool {
        self.extensions.shader_stencil_export
            || self.is_blit_depth24_stencil8_supported
            || self.is_blit_depth32_stencil8_supported
    }

    /// Returns true if transform feedback draw commands are supported.
    pub fn is_transform_feedback_draw_supported(&self) -> bool {
        self.extensions.transform_feedback
            && on(self.properties.transform_feedback.transform_feedback_draw)
    }

    /// Returns true if transform feedback query types are supported.
    pub fn is_transform_feedback_queries_supported(&self) -> bool {
        self.extensions.transform_feedback
            && on(self.properties.transform_feedback.transform_feedback_queries)
    }

    /// Returns true if custom border colors can be created without a format.
    pub fn is_custom_border_color_usable(&self) -> bool {
        self.extensions.custom_border_color
            && on(self.features.custom_border_color.custom_border_colors)
            && on(self.features.custom_border_color.custom_border_color_without_format)
    }

    /// Takes budget for samplers carrying a custom border color, false when exhausted.
    pub fn try_reserve_custom_border_color_samplers(&self, count: usize) -> bool {
        let limit = self.properties.custom_border_color.max_custom_border_color_samplers as usize;
        if limit == 0 {
            return true;
        }
        self.custom_border_color_samplers_used
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |used| {
                (used + count <= limit).then_some(used + count)
            })
            .is_ok()
    }

    /// Gives back budget taken by TryReserveCustomBorderColorSamplers.
    pub fn release_custom_border_color_samplers(&self, count: usize) {
        if count == 0 {
            return;
        }
        self.custom_border_color_samplers_used.fetch_sub(count, Ordering::Relaxed);
    }

    /// Returns true if colour images are created without delta colour compression (RADV before GFX10: images in the GENERAL layout
    /// are never DCC compressed there, and every transfer layout round trip decompresses them in full).
    pub fn disables_color_compression(&self) -> bool {
        self.extensions.image_compression_control
    }

    /// Returns true if samplers must be carried with border color swizzle mapping.
    pub fn needs_border_color_swizzle_mapping(&self) -> bool {
        self.extensions.border_color_swizzle
            && !on(self.features.border_color_swizzle.border_color_swizzle_from_image)
    }

    /// Returns true if first vertex provoking mode can be used.
    pub fn supports_provoking_vertex_first_mode(&self) -> bool {
        self.extensions.provoking_vertex
    }

    /// Returns true if last vertex provoking mode can be used.
    pub fn supports_provoking_vertex_last_mode(&self) -> bool {
        self.extensions.provoking_vertex && on(self.features.provoking_vertex.provoking_vertex_last)
    }

    /// Returns true if transform feedback preserves provoking vertex mode semantics.
    pub fn supports_transform_feedback_provoking_vertex_preservation(&self) -> bool {
        self.extensions.provoking_vertex
            && on(self.features.provoking_vertex.transform_feedback_preserves_provoking_vertex)
    }

    pub fn is_shared_int64_atomics_supported(&self) -> bool {
        self.extensions.shader_atomic_int64
            && on(self.features.shader_atomic_int64.shader_shared_int64_atomics)
    }

    pub fn has_timeline_semaphore(&self) -> bool {
        if self.get_driver_id() == vk::DriverId::MESA_TURNIP {
            return false;
        }
        on(self.features.timeline_semaphore.timeline_semaphore)
    }

    /// Returns the minimum supported version of SPIR-V.
    pub fn supported_spirv_version(&self) -> u32 {
        if self.instance_version >= vk::API_VERSION_1_3 {
            return 0x0001_0600;
        }
        if self.extensions.spirv_1_4 {
            return 0x0001_0400;
        }
        0x0001_0300
    }

    /// Returns true for an integrated GPU (its device-local memory is system memory).
    pub fn is_integrated(&self) -> bool {
        self.is_integrated
    }

    /// Returns true when a known debugging tool is attached.
    pub fn has_debugging_tool_attached(&self) -> bool {
        self.has_renderdoc || self.has_nsight_graphics || self.has_radeon_gpu_profiler
    }

    /// Whether resources get debug names: for an attached tool.
    pub fn names_objects(&self) -> bool {
        self.has_debugging_tool_attached()
    }

    /// Returns true when RADV saves a GPU hang report (RADV_DEBUG=hang), which keeps the SPIR-V of the pipelines bound at the hang.
    pub fn has_radv_hang_report(&self) -> bool {
        self.radv_hang_report
    }

    /// True if compute pipelines can cause crashing.
    pub fn has_broken_compute(&self) -> bool {
        self.has_broken_compute
    }

    /// Returns true when the device does not properly support cube compatibility.
    pub fn has_broken_cube_image_compatibility(&self) -> bool {
        self.has_broken_cube_compatibility
    }

    /// Returns true for AMD GCN4 and older (Polaris and earlier, found by device ID or by the lack of float16) on AMD's own
    /// drivers (CheezyEmu 132cc46c9e). Their driver uses a lot of RAM per compile of a large Switch 2 shader, so pipelines build
    /// on fewer threads there.
    pub fn is_amd_legacy_gcn(&self) -> bool {
        self.is_amd_legacy_gcn
    }

    /// Returns true if parallel shader compiling has issues with the current driver.
    pub fn has_broken_parallel_shader_compiling(&self) -> bool {
        self.has_broken_parallel_compiling
    }

    /// Returns the vendor name reported from Vulkan.
    pub fn get_vendor_name(&self) -> &str {
        self.properties
            .driver
            .driver_name_as_c_str()
            .ok()
            .and_then(|name| name.to_str().ok())
            .unwrap_or_default()
    }

    /// Returns the list of available extensions.
    pub fn get_available_extensions(&self) -> &BTreeSet<CString> {
        &self.supported_extensions
    }

    pub fn get_device_local_memory(&self) -> u64 {
        self.device_access_memory
    }

    /// Size of the largest device-local heap (with NX2EMU_VRAM_LIMIT_MIB applied). Unlike GetDeviceLocalMemory() this is the
    /// card's memory, not a budget with a reserve taken off.
    pub fn get_device_local_heap_size(&self) -> u64 {
        self.main_heap_size
    }

    /// The largest single allocation the device accepts, 0 when it does not report one.
    pub fn get_max_memory_allocation_size(&self) -> u64 {
        self.properties.maintenance3.max_memory_allocation_size
    }

    pub fn can_report_memory_usage(&self) -> bool {
        self.extensions.memory_budget
    }

    /// Whether GetDeviceMemoryBudget() caps the heap's budget to the share an integrated GPU gets. Elsewhere the two are the same
    /// figure, though two reads of it may differ.
    pub fn caps_device_memory_budget(&self) -> bool {
        self.is_integrated && !self.is_molten_vk()
    }

    pub fn get_sets_per_pool(&self) -> u32 {
        self.sets_per_pool
    }

    pub fn supports_d24_depth_buffer(&self) -> bool {
        self.supports_d24_depth
    }

    pub fn must_emulate_scaled_formats(&self) -> bool {
        self.must_emulate_scaled_formats
    }

    pub fn must_emulate_bgr565(&self) -> bool {
        settings::EMULATE_BGR565
    }

    pub fn get_max_user_clip_distances(&self) -> u32 {
        self.properties.properties.limits.max_clip_distances
    }

    pub fn supports_conditional_barriers(&self) -> bool {
        self.supports_conditional_barriers
    }

    pub fn supports_multi_viewport(&self) -> bool {
        on(self.features.features2.features.multi_viewport)
    }

    pub fn is_ext_graphics_pipeline_library_enabled(&self) -> bool {
        self.extensions.graphics_pipeline_library
    }

    /// Returns true if polygon mode POINT supports gl_PointSize.
    pub fn supports_polygon_mode_point_size(&self) -> bool {
        self.extensions.maintenance5 && on(self.properties.maintenance5.polygon_mode_point_size)
    }

    /// Returns true if depth/stencil swizzle ONE is supported.
    pub fn supports_depth_stencil_swizzle_one(&self) -> bool {
        self.extensions.maintenance5
            && on(self.properties.maintenance5.depth_stencil_swizzle_one_support)
    }

    /// Returns true if early fragment tests optimizations are available.
    pub fn supports_early_fragment_tests(&self) -> bool {
        let properties = &self.properties.maintenance5;
        self.extensions.maintenance5
            && on(properties.early_fragment_multisample_coverage_after_sample_counting)
            && on(properties.early_fragment_sample_mask_test_before_sample_counting)
    }

    /// Returns true if the device supports UINT8 index buffer conversion via compute shader.
    pub fn supports_uint8_indices(&self) -> bool {
        on(self.features.bit8_storage.storage_buffer8_bit_access)
            && on(self.features.bit16_storage.storage_buffer16_bit_access)
    }

    pub fn check_broken_compute(driver_id: vk::DriverId, driver_version: u32) -> bool {
        if driver_id == vk::DriverId::INTEL_PROPRIETARY_WINDOWS {
            let major = vk::api_version_major(driver_version);
            let minor = vk::api_version_minor(driver_version);
            let patch = vk::api_version_patch(driver_version);
            if major == 0 && minor == 405 && patch < 286 {
                log_warning!(
                    "Intel proprietary drivers 0.405.0 until 0.405.286 have broken compute"
                );
                return true;
            }
        }
        false
    }

    pub fn is_nvidia(&self) -> bool {
        self.properties.driver.driver_id == vk::DriverId::NVIDIA_PROPRIETARY
    }

    /// NVIDIA's and AMD's drivers keep a disk cache of built pipelines of their own, so the emulator keeps none on top: a
    /// VkPipelineCache only kept every pipeline the title ever built in host memory (title 1: a 245 MB file, ~0.35 GB of RAM for
    /// the session) and copied it whole at each save, which stalled frames, and pipelines built no slower without it. RADV keeps
    /// one too through Mesa's shader cache, unless it is disabled. On MoltenVK, Metal's own shader cache keeps what its compiler
    /// built, and a VkPipelineCache costs far more than it saves.
    pub fn driver_caches_pipelines(&self) -> bool {
        match self.properties.driver.driver_id {
            vk::DriverId::NVIDIA_PROPRIETARY | vk::DriverId::AMD_PROPRIETARY => true,
            // RADV uses Mesa's on-disk shader cache unless the user turns it off.
            vk::DriverId::MESA_RADV => {
                !env_flag_set("MESA_SHADER_CACHE_DISABLE")
                    && !env_flag_set("MESA_GLSL_CACHE_DISABLE")
            }
            // MoltenVK's VkPipelineCache holds MSL, not Metal binaries. Reading one compiles every library in it, one after the
            // other, before vkCreatePipelineCache returns: with Metal's shader cache cold, Ocarina of Time's 160 MB took 90 s on an
            // M4 Pro, whatever the session went on to use. While pipelines build, the cache's one lock is held through each SPIR-V
            // to MSL conversion and Metal compile, so a shared cache builds one pipeline at a time. Without it, each build converts
            // its shaders again (a few ms) and Metal's shader cache serves the compile.
            vk::DriverId::MOLTENVK => true,
            _ => false,
        }
    }

    /// Apple's PCI vendor ID, which its own GPUs report (not Intel or AMD GPUs in a Mac).
    pub const VENDOR_APPLE: u32 = 0x106B;

    /// Whether the GPU pays for a render pass's area even where nothing is drawn: Apple's GPUs through MoltenVK. Narrower than
    /// IsTiler on purpose: only measured there (a 1x1 draw in a 32768x32768 pass, 2.7 ms on an M6), and the other tilers' drivers
    /// may bound the area themselves.
    pub fn has_render_area_cost(&self) -> bool {
        self.is_molten_vk() && self.get_vendor_id() == Self::VENDOR_APPLE
    }

    pub fn is_molten_vk(&self) -> bool {
        self.properties.driver.driver_id == vk::DriverId::MOLTENVK
    }

    /// Samplers may use a nonzero mipLodBias (false on portability subset devices without it).
    pub fn supports_sampler_mip_lod_bias(&self) -> bool {
        !self.loaded_extensions.contains(vk::KHR_PORTABILITY_SUBSET_NAME)
            || on(self.features.portability_subset_features.sampler_mip_lod_bias)
    }

    /// The multiple vertex input binding strides must be. Metal needs 4 bytes, which MoltenVK reports as
    /// minVertexInputBindingStrideAlignment through VK_KHR_portability_subset.
    pub fn get_min_vertex_input_binding_stride_alignment(&self) -> u32 {
        if self.is_molten_vk() { 4 } else { 1 }
    }

    pub fn get_nvidia_arch(&self) -> NvidiaArchitecture {
        self.nvidia_arch
    }

    #[must_use]
    pub const fn is_cooperative_hmma_16x8x16_supported(&self) -> bool {
        self.cooperative_hmma_16x8x16
    }
}

/// Accessors that give a limit of the device as it is (`FN_MAX_LIMIT_LIST` and those like it).
macro_rules! limits {
    ($($name:ident => $limit:ident;)*) => {
        impl DeviceInfo {
            $(pub fn $name(&self) -> u32 {
                self.properties.properties.limits.$limit
            })*
        }
    };
}

limits! {
    get_max_compute_shared_memory_size => max_compute_shared_memory_size;
    get_max_per_stage_descriptor_sampled_images => max_per_stage_descriptor_sampled_images;
    get_max_per_stage_descriptor_storage_buffers => max_per_stage_descriptor_storage_buffers;
    get_max_per_stage_resources => max_per_stage_resources;
    get_max_per_stage_descriptor_samplers => max_per_stage_descriptor_samplers;
    get_max_sampler_allocation_count => max_sampler_allocation_count;
    get_max_descriptor_set_samplers => max_descriptor_set_samplers;
    get_max_descriptor_set_uniform_buffers => max_descriptor_set_uniform_buffers;
    get_max_descriptor_set_uniform_buffers_dynamic => max_descriptor_set_uniform_buffers_dynamic;
    get_max_descriptor_set_storage_buffers => max_descriptor_set_storage_buffers;
    get_max_descriptor_set_storage_buffers_dynamic => max_descriptor_set_storage_buffers_dynamic;
    get_max_descriptor_set_sampled_images => max_descriptor_set_sampled_images;
    get_max_descriptor_set_storage_images => max_descriptor_set_storage_images;
    get_max_descriptor_set_input_attachments => max_descriptor_set_input_attachments;
    get_max_image_dimension_2d => max_image_dimension2_d;
    get_max_framebuffer_width => max_framebuffer_width;
    get_max_framebuffer_height => max_framebuffer_height;
    get_max_framebuffer_layers => max_framebuffer_layers;
    get_max_vertex_input_attributes => max_vertex_input_attributes;
    get_max_vertex_input_bindings => max_vertex_input_bindings;
    get_max_viewports => max_viewports;
}

/// Accessors that give one feature.
macro_rules! feature_accessors {
    ($($name:ident => $feature:ident.$field:ident;)*) => {
        impl DeviceInfo {
            $(pub fn $name(&self) -> bool {
                on(self.features.$feature.$field)
            })*
        }
    };
}

feature_accessors! {
    is_geometry_shader_supported => features.geometry_shader;
    is_optimal_bcn_supported => features.texture_compression_bc;
    is_optimal_etc2_supported => features.texture_compression_etc2;
    is_sampled_image_array_non_uniform_indexing_supported => descriptor_indexing.shader_sampled_image_array_non_uniform_indexing;
    is_storage_image_array_non_uniform_indexing_supported => descriptor_indexing.shader_storage_image_array_non_uniform_indexing;
    is_uniform_texel_buffer_array_non_uniform_indexing_supported => descriptor_indexing.shader_uniform_texel_buffer_array_non_uniform_indexing;
    is_storage_texel_buffer_array_non_uniform_indexing_supported => descriptor_indexing.shader_storage_texel_buffer_array_non_uniform_indexing;
    is_float64_supported => features.shader_float64;
    is_vulkan_memory_model_supported => vulkan_memory_model.vulkan_memory_model;
    is_int8_supported => shader_float16_int8.shader_int8;
    is_uniform_and_storage_buffer_8bit_access_supported => bit8_storage.uniform_and_storage_buffer8_bit_access;
    is_uniform_and_storage_buffer_16bit_access_supported => bit16_storage.uniform_and_storage_buffer16_bit_access;
    is_storage_buffer_8bit_access_supported => bit8_storage.storage_buffer8_bit_access;
    is_storage_buffer_16bit_access_supported => bit16_storage.storage_buffer16_bit_access;
    is_storage_image_multisample_supported => features.shader_storage_image_multisample;
    is_robust_buffer_access_enabled => features.robust_buffer_access;
    is_storage_image_extended_formats_supported => features.shader_storage_image_extended_formats;
    is_shader_int64_supported => features.shader_int64;
    is_shader_int16_supported => features.shader_int16;
    is_depth_bounds_supported => features.depth_bounds;
    is_tessellation_supported => features.tessellation_shader;
    is_topology_list_primitive_restart_supported => primitive_topology_list_restart.primitive_topology_list_restart;
    is_patch_list_primitive_restart_supported => primitive_topology_list_restart.primitive_topology_patch_list_restart;
    is_host_query_reset_supported => host_query_reset.host_query_reset;
    are_transform_feedback_geometry_streams_supported => transform_feedback.geometry_streams;
    is_border_color_swizzle_from_image_supported => border_color_swizzle.border_color_swizzle_from_image;
    is_ext_extended_dynamic_state2_extras_supported => extended_dynamic_state2.extended_dynamic_state2_logic_op;
    is_ext_4444_formats_supported => format_a4b4g4r4.format_a4b4g4r4;
    supports_rectangular_lines => line_rasterization.rectangular_lines;
    supports_smooth_lines => line_rasterization.smooth_lines;
    supports_stippled_rectangular_lines => line_rasterization.stippled_rectangular_lines;
    supports_alpha_to_one => features.alpha_to_one;
    is_descriptor_binding_partially_bound_supported => descriptor_indexing.descriptor_binding_partially_bound;
    is_buffer_device_address_supported => buffer_device_address.buffer_device_address;
    has_null_descriptor => robustness2.null_descriptor;
    has_exact_depth_bias_control => depth_bias_control.depth_bias_exact;
}

/// Accessors that say whether one extension is enabled.
macro_rules! extension_accessors {
    ($($name:ident => $extension:ident;)*) => {
        impl DeviceInfo {
            $(pub fn $name(&self) -> bool {
                self.extensions.$extension
            })*
        }
    };
}

extension_accessors! {
    is_ext_descriptor_buffer_supported => descriptor_buffer;
    is_nv_viewport_swizzle_supported => viewport_swizzle;
    is_nv_viewport_array2_supported => viewport_array2;
    is_nv_geometry_shader_passthrough_supported => geometry_shader_passthrough;
    is_khr_uniform_buffer_standard_layout_supported => uniform_buffer_standard_layout;
    is_khr_push_descriptor_supported => push_descriptor;
    is_khr_pipeline_executable_properties_enabled => pipeline_executable_properties;
    is_khr_swapchain_mutable_format_enabled => swapchain_mutable_format;
    is_ext_hdr_metadata_enabled => hdr_metadata;
    is_khr_shader_float_controls_supported => shader_float_controls;
    is_khr_workgroup_memory_explicit_layout_supported => workgroup_memory_explicit_layout;
    is_ext_index_type_uint8_supported => index_type_uint8;
    is_ext_sampler_filter_minmax_supported => sampler_filter_minmax;
    is_ext_shader_stencil_export_supported => shader_stencil_export;
    is_ext_depth_range_unrestricted_supported => depth_range_unrestricted;
    is_ext_depth_clip_control_supported => depth_clip_control;
    is_ext_depth_bias_control_supported => depth_bias_control;
    is_ext_shader_viewport_index_layer_supported => shader_viewport_index_layer;
    is_ext_subgroup_size_control_supported => subgroup_size_control;
    is_ext_transform_feedback_supported => transform_feedback;
    is_ext_color_write_enable_supported => color_write_enable;
    is_ext_border_color_swizzle_supported => border_color_swizzle;
    is_ext_extended_dynamic_state_supported => extended_dynamic_state;
    is_ext_extended_dynamic_state2_supported => extended_dynamic_state2;
    is_ext_extended_dynamic_state3_supported => extended_dynamic_state3;
    is_ext_filter_cubic_supported => filter_cubic;
    is_qcom_filter_cubic_weights_supported => filter_cubic_weights;
    is_ext_line_rasterization_supported => line_rasterization;
    is_ext_vertex_input_dynamic_state_supported => vertex_input_dynamic_state;
    is_ext_shader_demote_to_helper_invocation_supported => shader_demote_to_helper_invocation;
    is_ext_conservative_rasterization_supported => conservative_rasterization;
    is_ext_provoking_vertex_supported => provoking_vertex;
    is_ext_shader_atomic_int64_supported => shader_atomic_int64;
    is_ext_conditional_rendering => conditional_rendering;
    is_ext_astc_decode_mode_supported => astc_decode_mode;
    has_synchronization2 => synchronization2;
    is_khr_maintenance1_supported => maintenance1;
    is_khr_maintenance2_supported => maintenance2;
    is_khr_maintenance3_supported => maintenance3;
    is_khr_maintenance4_supported => maintenance4;
    is_khr_pipeline_binary_supported => pipeline_binary;
    is_khr_maintenance5_supported => maintenance5;
    is_khr_maintenance6_supported => maintenance6;
    is_khr_maintenance7_supported => maintenance7;
    is_khr_maintenance8_supported => maintenance8;
}

/// Accessors of `VK_EXT_extended_dynamic_state3`'s parts.
macro_rules! dynamic_state3_accessors {
    ($($name:ident => $field:ident;)*) => {
        impl DeviceInfo {
            $(pub fn $name(&self) -> bool {
                self.$field
            })*
        }
    };
}

dynamic_state3_accessors! {
    is_ext_extended_dynamic_state3_blending_supported => dynamic_state3_blending;
    is_ext_extended_dynamic_state3_enables_supported => dynamic_state3_enables;
    supports_dynamic_state3_depth_clamp_enable => dynamic_state3_depth_clamp_enable;
    supports_dynamic_state3_logic_op_enable => dynamic_state3_logic_op_enable;
    supports_dynamic_state3_line_rasterization_mode => dynamic_state3_line_raster_mode;
    supports_dynamic_state3_conservative_rasterization_mode => dynamic_state3_conservative_raster_mode;
    supports_dynamic_state3_line_stipple_enable => dynamic_state3_line_stipple_enable;
    supports_dynamic_state3_alpha_to_coverage_enable => dynamic_state3_alpha_to_coverage;
    supports_dynamic_state3_alpha_to_one_enable => dynamic_state3_alpha_to_one;
}

/// The upstream reference: `video_core/vulkan_common/descriptor_limits.h`
pub mod descriptor_limits {
    use ash::vk;

    /// The limits a texture (a sampler and a sampled image) and a texel buffer (a sampled image) count against, in a stage and in a
    /// descriptor set
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct SampledDescriptorLimits {
        pub per_stage_samplers: u32,
        pub per_stage_sampled_images: u32,
        pub per_stage_resources: u32,
        pub set_samplers: u32,
        pub set_sampled_images: u32,
    }

    pub fn core_sampled_descriptor_limits(
        limits: &vk::PhysicalDeviceLimits,
    ) -> SampledDescriptorLimits {
        SampledDescriptorLimits {
            per_stage_samplers: limits.max_per_stage_descriptor_samplers,
            per_stage_sampled_images: limits.max_per_stage_descriptor_sampled_images,
            per_stage_resources: limits.max_per_stage_resources,
            set_samplers: limits.max_descriptor_set_samplers,
            set_sampled_images: limits.max_descriptor_set_sampled_images,
        }
    }

    /// Descriptor pools grow without a bound (DescriptorPool keeps every pool), so update-after-bind pools are taken only where
    /// their total budget is no tighter than memory. MoltenVK reports 2^30, its value for an undefined limit.
    pub const UNBOUNDED_UPDATE_AFTER_BIND_DESCRIPTORS: u32 = 1 << 30;

    /// The limits of descriptor sets from update-after-bind pools, when they allow more samplers a stage than the core limits and
    /// at least as many descriptors of each type the pipelines bind. MoltenVK, which puts such sets in Metal argument buffers,
    /// raises only these over Metal's 16 samplers a stage.
    pub fn update_after_bind_sampled_descriptor_limits(
        core: &vk::PhysicalDeviceLimits,
        uab: &vk::PhysicalDeviceDescriptorIndexingProperties<'_>,
    ) -> Option<SampledDescriptorLimits> {
        let limits = [
            (
                uab.max_per_stage_descriptor_update_after_bind_samplers,
                core.max_per_stage_descriptor_samplers,
            ),
            (
                uab.max_per_stage_descriptor_update_after_bind_uniform_buffers,
                core.max_per_stage_descriptor_uniform_buffers,
            ),
            (
                uab.max_per_stage_descriptor_update_after_bind_storage_buffers,
                core.max_per_stage_descriptor_storage_buffers,
            ),
            (
                uab.max_per_stage_descriptor_update_after_bind_sampled_images,
                core.max_per_stage_descriptor_sampled_images,
            ),
            (
                uab.max_per_stage_descriptor_update_after_bind_storage_images,
                core.max_per_stage_descriptor_storage_images,
            ),
            (uab.max_per_stage_update_after_bind_resources, core.max_per_stage_resources),
            (uab.max_descriptor_set_update_after_bind_samplers, core.max_descriptor_set_samplers),
            (
                uab.max_descriptor_set_update_after_bind_uniform_buffers,
                core.max_descriptor_set_uniform_buffers,
            ),
            (
                uab.max_descriptor_set_update_after_bind_storage_buffers,
                core.max_descriptor_set_storage_buffers,
            ),
            (
                uab.max_descriptor_set_update_after_bind_sampled_images,
                core.max_descriptor_set_sampled_images,
            ),
            (
                uab.max_descriptor_set_update_after_bind_storage_images,
                core.max_descriptor_set_storage_images,
            ),
        ];
        if uab.max_per_stage_descriptor_update_after_bind_samplers
            <= core.max_per_stage_descriptor_samplers
            || uab.max_update_after_bind_descriptors_in_all_pools
                < UNBOUNDED_UPDATE_AFTER_BIND_DESCRIPTORS
            || !limits.iter().all(|(update_after_bind, core)| update_after_bind >= core)
        {
            return None;
        }
        Some(SampledDescriptorLimits {
            per_stage_samplers: uab.max_per_stage_descriptor_update_after_bind_samplers,
            per_stage_sampled_images: uab.max_per_stage_descriptor_update_after_bind_sampled_images,
            per_stage_resources: uab.max_per_stage_update_after_bind_resources,
            set_samplers: uab.max_descriptor_set_update_after_bind_samplers,
            set_sampled_images: uab.max_descriptor_set_update_after_bind_sampled_images,
        })
    }

    /// Whether the bindings of a descriptor set layout exceed the limits in one of their stages or in the set
    pub fn exceeds_sampled_descriptor_limits(
        bindings: &[vk::DescriptorSetLayoutBinding<'_>],
        limits: &SampledDescriptorLimits,
    ) -> bool {
        #[derive(Clone, Copy, Default)]
        struct Counts {
            samplers: u32,
            sampled_images: u32,
            resources: u32,
        }
        let mut stages = [Counts::default(); 32];
        let mut set = Counts::default();
        for binding in bindings {
            type Type = vk::DescriptorType;
            let kind = binding.descriptor_type;
            let count = binding.descriptor_count;
            let sampler = kind == Type::SAMPLER || kind == Type::COMBINED_IMAGE_SAMPLER;
            let sampled_image = kind == Type::COMBINED_IMAGE_SAMPLER
                || kind == Type::SAMPLED_IMAGE
                || kind == Type::UNIFORM_TEXEL_BUFFER;
            let add = |counts: &mut Counts| {
                counts.samplers += if sampler { count } else { 0 };
                counts.sampled_images += if sampled_image { count } else { 0 };
                counts.resources += if kind != Type::SAMPLER { count } else { 0 };
            };
            add(&mut set);
            for (stage, counts) in stages.iter_mut().enumerate() {
                if (binding.stage_flags.as_raw() >> stage) & 1 != 0 {
                    add(counts);
                }
            }
        }
        set.samplers > limits.set_samplers
            || set.sampled_images > limits.set_sampled_images
            || stages.iter().any(|counts| {
                counts.samplers > limits.per_stage_samplers
                    || counts.sampled_images > limits.per_stage_sampled_images
                    || counts.resources > limits.per_stage_resources
            })
    }
}

/// The upstream reference: `video_core/vulkan_common/device_buffer_pool.h`
pub mod device_buffer_pool {
    pub const DEFAULT_SEPARATE_POOL_BLOCK_SIZE: u64 = 16 << 20;
    pub const SMALL_DEVICE_BUFFER_POOL_BLOCK_SIZE: u64 = 4 << 20;

    pub const fn select_device_buffer_pool_block_size(
        discrete: bool,
        heap_size: u64,
        heap_budget: u64,
    ) -> u64 {
        const SMALL_HEAP: u64 = 9 << 30;
        const SMALL_BUDGET: u64 = 7680 << 20;
        let use_small_blocks = discrete
            && heap_size != 0
            && (heap_size < SMALL_HEAP || (heap_budget != 0 && heap_budget < SMALL_BUDGET));
        if use_small_blocks {
            SMALL_DEVICE_BUFFER_POOL_BLOCK_SIZE
        } else {
            DEFAULT_SEPARATE_POOL_BLOCK_SIZE
        }
    }

    pub const fn fits_device_buffer_pool(size: u64, min_alignment: u64, block_size: u64) -> bool {
        min_alignment <= 1 && size <= block_size / 2
    }
}

/// The upstream reference: `video_core/vulkan_common/graphics_pipeline_library_policy.h`
pub mod graphics_pipeline_library_policy {
    use ash::vk;

    /// Whether fast-linked graphics pipeline libraries (`VK_EXT_graphics_pipeline_library` with cached `PRE_RASTERIZATION` and
    /// `FRAGMENT_SHADER` libraries) are enabled on this driver. Restricted to drivers with reliable fast linking without
    /// link-time-optimization fringes (NVIDIA proprietary, Mesa RADV, Intel ANV).
    pub fn can_use_fast_linked_graphics_pipeline_library(
        gpl_ext: bool,
        pl_ext: bool,
        feature: bool,
        fast_linking: bool,
        independent_interpolation: bool,
        driver_id: vk::DriverId,
    ) -> bool {
        if !gpl_ext || !pl_ext || !feature || !fast_linking || !independent_interpolation {
            return false;
        }
        driver_id == vk::DriverId::NVIDIA_PROPRIETARY
            || driver_id == vk::DriverId::MESA_RADV
            || driver_id == vk::DriverId::INTEL_OPEN_SOURCE_MESA
    }
}

/// The upstream reference: `video_core/vulkan_common/push_descriptor_policy.h`
pub mod push_descriptor_policy {
    use ash::vk;

    use crate::shader_environment::cityhash::city_hash64;

    /// Whether `VK_KHR_push_descriptor` should be disabled on this driver.
    /// - Qualcomm proprietary 512.676.53 corrupts freed heap storage in `vkCmdPushDescriptorSetWithTemplate` (#3638).
    /// - Mesa ANV suffers a large performance loss when push descriptors are used (#3618).
    pub fn should_disable_push_descriptors(driver_id: vk::DriverId, driver_version: u32) -> bool {
        if driver_id == vk::DriverId::QUALCOMM_PROPRIETARY
            && driver_version == vk::make_api_version(0, 512, 676, 53)
        {
            return true;
        }
        driver_id == vk::DriverId::INTEL_OPEN_SOURCE_MESA
    }

    #[derive(Clone, Copy, Debug, Default)]
    pub struct PrecacheWarmVariantInput {
        pub emission_stamp: u64,
        pub resolution_active: bool,
        pub resolution_up_scale: u32,
        pub resolution_down_shift: u32,
        pub disable_shader_loop_safety_checks: bool,
        pub fix_bloom_effects: bool,
        pub renderer_debug: bool,
        pub persisted: bool,
        pub push_descriptor_supported: bool,
        pub descriptor_buffer_supported: bool,
    }

    /// Computes the shader precache `.warm` marker variant hash, incorporating effective `VK_KHR_push_descriptor` and
    /// `VK_EXT_descriptor_buffer` support so driver policy changes invalidate stale `"already done"` markers when compute pipeline
    /// descriptor layouts change.
    pub fn compute_precache_warm_variant(input: &PrecacheWarmVariantInput) -> u64 {
        let inputs: [u64; 10] = [
            input.emission_stamp,
            input.resolution_active.into(),
            input.resolution_up_scale.into(),
            input.resolution_down_shift.into(),
            input.disable_shader_loop_safety_checks.into(),
            input.fix_bloom_effects.into(),
            input.renderer_debug.into(),
            input.persisted.into(),
            input.push_descriptor_supported.into(),
            input.descriptor_buffer_supported.into(),
        ];
        let bytes: Vec<u8> = inputs.iter().flat_map(|input| input.to_le_bytes()).collect();
        city_hash64(&bytes)
    }
}

/// The upstream reference: `video_core/vulkan_common/integrated_vram_cap.h`
pub mod integrated_vram_cap {
    /// Integrated GPUs share system RAM. Switch 2 titles (12 GiB guest layout) regularly exceed 3.2 GiB of texture + buffer usage
    /// even at 1080p, which keeps the texture cache past expected_memory under the 4 GiB Switch 1 cap and triggers synchronous GC
    /// write-back finishes every frame. Raise the cap for Switch 2 titles on hosts with >= 24 GiB RAM (20 GiB managed to allow
    /// firmware/iGPU carveout) and enough Vulkan heap budget headroom.
    pub const fn select_integrated_vram_cap(
        is_switch2: bool,
        aggressive: bool,
        host_ram_bytes: u64,
        host_ram_installed: bool,
        available_memory: i64,
    ) -> u64 {
        const GIB: u64 = 1 << 30;
        let min_ram = if host_ram_installed { 24 * GIB } else { 20 * GIB };
        if is_switch2 && host_ram_bytes >= min_ram && available_memory >= (10 * GIB) as i64 {
            return if aggressive { 8 * GIB } else { 6 * GIB };
        }
        if aggressive { 6 * GIB } else { 4 * GIB }
    }
}
