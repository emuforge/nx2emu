//! `video_core/renderer_vulkan/vk_pipeline_cache` (.h and.cpp) (upstream reference).
//!
//! The C++ class derives from `VideoCommon::ShaderCache`; here it holds one and derefs to it. What the jobs of the workers
//! read of the class lies in [`Shared`], as Rust gives a job no reference to the cache. The caches that C++ keeps references
//! to come with each call in [`LookupCaches`]. `ShaderPools` is not here: nx2-shader keeps what it makes itself.
//!
//! Left out:
//! - The precache of game files (2601-2844, `WarmVariant`, `PrecacheShaders`, 1646-1651, 1666-1674) with
//!   `QueueVulkanPipelineCacheSave` (2876-2909), which nothing else calls. The setting is off.
//! - `CurrentDepthFeedback` (3229-3257), the shaders of one title: every pipeline has `DepthFeedback::None`.
//! - `MaskLegendsZAPadding` (5044) and the two shader hashes of pipeline_shader_emission.h, which are for one game each.
//! - The cooperative matrix tests and profile fields (876-905), which are for upscalers.
//! - `UnlentComputePipeline` (1527-1572), `LendRender` (3487-3494) and the calls of `GpuSplit`: only NX2EMU_SPLIT uses them.
//! - `SaveShader`, `GPU::Logging`, NX2EMU_SHADER_DUMP, NX2EMU_MESH_EMULATION_DUMP and `dump_guest_shaders`, the shader
//!   dumps; `StutterTrace`, `Nx2Profile` and `Nx2Activity`, the traces; the reference emission of `Nx2Perf::Verify`.
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-License-Identifier: GPL-2.0-or-later

pub mod async_draw_policy;
pub mod evicted_pointer_slots;
pub mod mesh_vertex_input;
pub mod pipeline_eviction_policy;
pub mod vk_pipeline_cache_data;
pub mod vk_pipeline_cache_prebuild;
pub mod vk_pipeline_cache_records;

use crate::shader_environment::log::log_critical;
use std::cmp::Reverse;
use std::collections::hash_map::Entry as MapEntry;
use std::collections::{HashMap, HashSet, VecDeque};
use std::fs::File;
use std::hash::{BuildHasher, Hash, Hasher, RandomState};
use std::io;
use std::num::NonZeroUsize;
use std::ops::{Deref, DerefMut, Range};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, LazyLock, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant, SystemTime};

use ash::vk;
use nx2_gpu::engines::kepler_compute::{self, KeplerCompute};
use nx2_gpu::engines::maxwell_3d::Maxwell3D;
use nx2_gpu::engines::maxwell_3d::regs::{
    ComparisonOp, MAX_CONST_BUFFER_SIZE, MAX_SHADER_PROGRAM, MAX_SHADER_STAGE, NUM_VERTEX_ARRAYS,
    NUM_VERTEX_ATTRIBUTES, PrimitiveTopology, tessellation, vertex_attribute,
};
use nx2_gpu::formats::{DepthFormat, RenderTargetFormat};

use self::async_draw_policy::{
    MAX_SINGLE_PIPELINE_WAIT_US, NativeDrawAction, NativePendingMode, can_discard_pending_draw,
    color_writes_have_history, decide_native_pending, native_mesh_allows_skip,
    wait_within_capped_budget,
};
use self::evicted_pointer_slots::EvictedPointerSlots;
use self::mesh_vertex_input::{MeshVertexInputs, can_seed_mesh_vertex_input};
use self::pipeline_eviction_policy::{
    MAX_UNUSED_PREBUILT_PIPELINES, kept_pipelines_for_memory, pipelines_to_evict, prebuild_limit,
    prebuild_starts_with_boot_builds,
};
use self::vk_pipeline_cache_data::{
    try_read_vulkan_pipeline_cache_data, usable_vulkan_pipeline_cache_data,
    write_vulkan_pipeline_cache_file,
};
use self::vk_pipeline_cache_prebuild::{
    DriverBuildTimes, Prebuilt, ScheduledPrebuild, newest_first,
};
use self::vk_pipeline_cache_records::{
    CachedComputeLoad, CachedComputeResult, CachedComputeScope, CachedComputeTranslation,
    PipelineKey, add_incomplete_graphics, failure, pipeline_key, read_cached_compute_translation,
    remove_incomplete_prebuild, restore_cached_compute_layouts,
};
use crate::buffer_cache::buffer_cache_base::BufferCache;
use crate::buffer_cache::device_memory_manager::MaxwellDeviceMemoryManager;
use crate::buffer_cache::nx2_fast_draw::{
    DynamicStateBit, G_DYNAMIC_STATE_MASK, G_DYNAMIC_VERTEX_INPUT, G_DYNAMIC_VERTEX_STREAMS,
};
use crate::cache_types::GPUVAddr;
use crate::common::thread_worker::ThreadWorker;
use crate::memory_manager::{BoundMemoryManager, MemoryManager};
use crate::rasterizer_interface::LoadCallbackStage;
use crate::renderer_vulkan::FastHashMap;
use crate::renderer_vulkan::fast_graphics_pipeline::vk_pipeline_library::GraphicsPipelineLibraryCache;
use crate::renderer_vulkan::fixed_pipeline_state::disabled_color_aliases::can_keep_draw_color_formats;
use crate::renderer_vulkan::fixed_pipeline_state::{
    DynamicFeatures, FixedPipelineState, VertexAttribute,
};
use crate::renderer_vulkan::pipeline_helper::pipeline_build::{PipelineBuildQueue, QueuedIrBudget};
use crate::renderer_vulkan::pipeline_helper::pipeline_statistics::PipelineStatistics;
use crate::renderer_vulkan::pipeline_helper::uses_separate_texture_arrays;
use crate::renderer_vulkan::pipeline_helper::vk_descriptor_buffer::DescriptorBufferLimits;
use crate::renderer_vulkan::vk_bindless::BindlessShared;
use crate::renderer_vulkan::vk_buffer_cache::static_vertex_repack_enabled;
use crate::renderer_vulkan::vk_compute_pipeline::{ComputeBackSpec, ComputePipeline, EmitModule};
use crate::renderer_vulkan::vk_descriptor_pool::{DescriptorPool, PipelineLayoutCache};
use crate::renderer_vulkan::vk_graphics_pipeline::{
    BackHalfCaches, EmitStages, GraphicsBackSpec, GraphicsPipeline, GraphicsPipelineCacheKey,
    KeptGraphicsStages, MeshEmulationSetup,
};
use crate::renderer_vulkan::vk_pipeline_binaries::PipelineBinaries;
use crate::renderer_vulkan::vk_rasterizer::LookupCaches;
use crate::renderer_vulkan::vk_render_pass_cache::RenderPassCache;
use crate::renderer_vulkan::vk_scheduler::Scheduler;
use crate::renderer_vulkan::vk_shader_cache_v2::{
    compute_record_key, graphics_record_key, migrate_legacy_pipeline_cache, pipeline_record_key,
    relink_pipeline_records, relink_used_pipelines, revalidate_program_records,
    used_compute_pipelines_from_log, used_pipelines_from_log,
};
use crate::renderer_vulkan::vk_shader_util::build_guest_shader;
use crate::renderer_vulkan::vk_state_tracker::Dirty;
use crate::renderer_vulkan::vk_update_descriptor::{DescriptorBufferRing, GuestDescriptorQueue};
use crate::shader_cache::bounded_store::BoundedStore;
use crate::shader_cache::shader_cache_v2::cache::Cache;
use crate::shader_cache::shader_cache_v2::cache_file::{
    CompactLimit, LogFile, read_log_file, read_record_payload,
};
use crate::shader_cache::shader_cache_v2::cache_format::{
    LogAppend, LogRecord, ParsedLog, RECORD_HEADER_SIZE, RecordKind, tombstone_payload,
};
use crate::shader_cache::shader_cache_v2::cache_writer::WriterOptions;
use crate::shader_cache::shader_cache_v2::records::{
    ProgramRecord, UsedRecord, decode_program, encode_used, lowering_stamp, program_key_of,
    program_stamp,
};
use crate::shader_cache::shader_jobs::{
    ShaderJob, ShaderJobConfig, ShaderJobHandle, ShaderJobPriority, ShaderJobScheduler,
    ShaderJobStatus, default_shader_job_budget, parallel_for, total_physical_memory,
};
use crate::shader_cache::shader_notify::ShaderNotify;
use crate::shader_cache::shader_stage_translation::{
    StageTranslation, can_flush_texture_pool, texture_pool_bytes, texture_pool_last_address,
    translate_stages,
};
use crate::shader_cache::stage_cache::{
    Emitted, Read, Recorder, StageCache, Translation as StageTranslationEntry,
};
use crate::shader_cache::transform_feedback::make_transform_feedback_varyings;
use crate::shader_cache::{
    AsyncRange, AsyncTranslationActivity, GraphicsEnvironments, ShaderCache, ShaderInfo,
    nx2_compute_writes, shader_cache_v2,
};
use crate::shader_environment::cityhash::city_hash64;
use crate::shader_environment::log::{log_debug, log_error, log_info, log_warning};
use crate::shader_environment::pipeline_cache_files::{
    COMPATIBLE_VULKAN_PIPELINE_CACHE_VERSIONS, FileLock, VULKAN_DRIVER_PIPELINE_CACHE_MAGIC,
    VULKAN_PIPELINE_CACHE_VERSION, carry_over_pipeline_cache, versioned_pipeline_cache_path,
    with_suffix,
};
use crate::shader_environment::shader_info::spirv::mesh_emulation_block_words;
use crate::shader_environment::shader_info::{
    Attribute, AttributeType, Bindings, CompareFunction, HostTranslateInfo, Info, InputTopology,
    Interpolation, Profile, RuntimeInfo, Stage, TessPrimitive, TessSpacing, num_descriptors,
};
use crate::shader_environment::translate::{
    Program, convert_legacy_to_generic, emit_mesh_emulation_distribution,
    emit_mesh_emulation_vertex, emit_spirv_mut, generate_geometry_passthrough, has_broken_pattern,
    has_local_memory_accesses, limit_pipeline_sampled_texture_arrays,
    limit_shared_stage_sampled_texture_arrays, merge_dual_vertex_programs,
    shared_memory_bounds_pass, translate_program, trim_geometry_passthrough,
};
use crate::shader_environment::{
    ComputeEnvironment, Environment, FileEnvironment, GenericEnvironment, OutputTopology,
    PipelineRecord, ShaderError, ShaderResult, StopToken, check_compute_handle_banks,
    check_graphics_record, read_pipeline_payload, retry_compute_handle_bank_refusal,
    retryable_compute_handle_bank, runtime_error, serialize_pipeline_payload,
};
use crate::surface::{
    is_pixel_format_integer, is_pixel_format_signed_integer, pixel_format_from_render_target_format,
};
use crate::texture_cache::texture_cache_base::{DepthFeedback, TextureCache};
use crate::vulkan_common::vulkan_device::{
    Device, NvidiaArchitecture, SHADER_DIR, settings as device_settings,
};
use crate::vulkan_common::vulkan_wrapper::{self as vkw, VkResult};

/// `Settings::values`, as the upstream reference has them by default. Those that a player can change are in `common::settings`.
mod settings {
    pub const USE_VULKAN_DRIVER_PIPELINE_CACHE: bool = true;
    pub const BUILD_ALL_CACHED_SHADERS: bool = false;
    /// `native_async_draws`
    pub const NATIVE_ASYNC_DRAWS: super::NativePendingMode = super::NativePendingMode::Bounded;
    pub const NATIVE_PIPELINE_WAIT_MS: i64 = 8;
    pub const SKIP_UNBUILT_MESH_DRAWS: bool = false;
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ComputePipelineCacheKey {
    pub unique_hash: u64,
    pub shared_memory_size: u32,
    pub workgroup_size: [u32; 3],
}
const _: () = assert!(size_of::<ComputePipelineCacheKey>() == 24);
pipeline_key!(ComputePipelineCacheKey);

impl ComputePipelineCacheKey {
    /// `Hash`
    #[must_use]
    pub fn hash_value(&self) -> u64 {
        city_hash64(self.as_bytes())
    }
}

impl Hash for ComputePipelineCacheKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        state.write_u64(self.hash_value());
    }
}

/// The layout of a compute pipeline whose translation does not depend on local memory.
pub const ANY_LOCAL_MEMORY: u32 = !0;

/// A compute pipeline in memory: the recorded key and the local memory its translation addresses,
/// the total and native compute's high allocation (see local_memory_high_size), or ANY_LOCAL_MEMORY
/// for both. Records hold only the key, so their layout stays as it is.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ComputePipelineLookupKey {
    pub key: ComputePipelineCacheKey,
    pub local_memory_size: u32,
    pub local_memory_high_size: u32,
}
const _: () = assert!(size_of::<ComputePipelineLookupKey>() == 32);

impl ComputePipelineLookupKey {
    /// `Hash`
    #[must_use]
    pub fn hash_value(&self) -> u64 {
        let mut bytes = self.key.as_bytes().to_vec();
        bytes.extend(self.local_memory_size.to_le_bytes());
        bytes.extend(self.local_memory_high_size.to_le_bytes());
        city_hash64(&bytes)
    }

    /// The driver binary slot for this translated key, keeping legacy slots for shared layouts.
    #[must_use]
    pub fn driver_binary_key(&self) -> u64 {
        if self.local_memory_size == ANY_LOCAL_MEMORY {
            self.key.hash_value()
        } else {
            self.hash_value()
        }
    }
}

impl Hash for ComputePipelineLookupKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        state.write_u64(self.hash_value());
    }
}

#[must_use]
pub const fn any_layout_key(key: &ComputePipelineCacheKey) -> ComputePipelineLookupKey {
    ComputePipelineLookupKey {
        key: *key,
        local_memory_size: ANY_LOCAL_MEMORY,
        local_memory_high_size: ANY_LOCAL_MEMORY,
    }
}

#[must_use]
pub const fn translated_compute_key(
    lookup: &ComputePipelineLookupKey,
    depends_on_local_memory_layout: bool,
) -> ComputePipelineLookupKey {
    if depends_on_local_memory_layout { *lookup } else { any_layout_key(&lookup.key) }
}

/// The layout recorded with a pipeline. Older records can lack the native high allocation.
#[must_use]
pub fn record_lookup_key(
    key: &ComputePipelineCacheKey,
    env: &FileEnvironment,
) -> ComputePipelineLookupKey {
    ComputePipelineLookupKey {
        key: *key,
        local_memory_size: env.local_memory_size(),
        local_memory_high_size: env.recorded_local_memory_high_size().unwrap_or(0),
    }
}

pub type ComputeCache = HashMap<ComputePipelineLookupKey, ComputePipelineCacheEntry>;

/// The key of the pipeline translated for this layout, else of one that serves every layout.
#[must_use]
pub fn find_compute_pipeline(
    cache: &ComputeCache,
    lookup: &ComputePipelineLookupKey,
) -> Option<ComputePipelineLookupKey> {
    [*lookup, any_layout_key(&lookup.key)].into_iter().find(|key| cache.contains_key(key))
}

/// Whether a pipeline stored under `stored` serves a dispatch looking up `lookup`.
#[must_use]
pub fn serves_lookup(stored: &ComputePipelineLookupKey, lookup: &ComputePipelineLookupKey) -> bool {
    stored == lookup || *stored == any_layout_key(&lookup.key)
}

/// Replaces the entry at `at` with its rebuild and returns where the rebuild is now. A rebuild
/// that depends on a layout uses the layout it was translated for, which need not be the layout
/// of the dispatch that finds it built. `retire` takes the pipelines replaced.
pub fn publish_compute_rebuild(
    cache: &mut ComputeCache,
    at: &ComputePipelineLookupKey,
    mut rebuilt: ComputePipelineCacheEntry,
    mut retire: impl FnMut(Box<ComputePipeline>),
) -> ComputePipelineLookupKey {
    let mut at = *at;
    let entry = cache.get_mut(&at).expect("the entry that is replaced");
    if let Some(pipeline) = entry.pipeline.take() {
        retire(pipeline);
    }
    rebuilt.rebuilds = entry.rebuilds + 1;
    if rebuilt.depends_on_local_memory_layout && at == any_layout_key(&at.key) {
        let layout = rebuilt.dispatch_key;
        cache.remove(&at);
        at = layout;
        if let Some(pipeline) = cache.get_mut(&at).and_then(|entry| entry.pipeline.take()) {
            retire(pipeline);
        }
    }
    cache.insert(at, rebuilt);
    at
}

/// Caches a boot-built compute entry only when the driver accepted its pipeline, leaving a
/// rejected layout uncached so a live dispatch can translate from live state.
pub fn cache_built_compute_pipeline(
    cache: &mut ComputeCache,
    lookup: &ComputePipelineLookupKey,
    entry: ComputePipelineCacheEntry,
) -> bool {
    if !entry.pipeline.as_ref().is_some_and(|pipeline| pipeline.is_bound()) {
        return false;
    }
    match cache.entry(*lookup) {
        MapEntry::Occupied(_) => false,
        MapEntry::Vacant(slot) => {
            slot.insert(entry);
            true
        }
    }
}

#[derive(Default)]
pub struct ComputePipelineCacheEntry {
    pub pipeline: Option<Box<ComputePipeline>>,
    pub failure: String,
    /// The bound-buffer register a check_compute_handle_banks refusal of that register's bank was
    /// translated with (retryable_compute_handle_bank): the lookup key leaves it out, so a dispatch
    /// that sets a usable one translates again
    pub refused_bound_buffer: Option<u32>,
    /// Those translations so far, apart from the rebuilds (MAX_COMPUTE_REBUILDS)
    pub handle_bank_retries: u32,
    /// Constant buffer slots that were null pointers at translation (see null_storage_pointer_slots)
    pub null_pointer_slots: Vec<(u32, u32)>,
    /// Constant buffer slots bound as storage buffer pointers (see mapped_storage_pointer_keys)
    pub mapped_pointers: Vec<u64>,
    pub depends_on_local_memory_layout: bool,
    /// The layout of the dispatch it was translated for, when translated from the game
    pub dispatch_key: ComputePipelineLookupKey,
    pub rebuilds: u32,
    /// Last Nx2ComputeWrites generation/address published for this entry's native shader.
    pub write_schema_generation: u64,
    pub write_schema_addr: u64,
    pub write_schema_as: u64,
    /// A rebuild whose driver compile runs on a worker; this entry's pipeline is used until it is
    /// built (a compile waited on by the dispatch stalled every GPU channel for 2-3 s)
    pub pending_rebuild: Option<Box<ComputePipelineCacheEntry>>,
}

#[derive(Default)]
pub struct ComputePrebuildBatch {
    pub entries: Vec<(ComputePipelineLookupKey, ComputePipelineCacheEntry)>,
}

impl Prebuilt for ComputePrebuildBatch {
    fn build(&self) {
        for (_, entry) in &self.entries {
            if let Some(pipeline) = &entry.pipeline {
                pipeline.build();
            }
        }
    }

    fn failed(&self) -> bool {
        !self
            .entries
            .iter()
            .any(|(_, entry)| entry.pipeline.as_ref().is_some_and(|pipeline| pipeline.is_bound()))
    }
}

/// `Shader::IR::NUM_GENERICS`
const NUM_GENERICS: usize = 32;

const CACHE_VERSION: u32 = VULKAN_PIPELINE_CACHE_VERSION;

fn vulkan_cache_flush_pipelines() -> usize {
    static PIPELINES: LazyLock<usize> = LazyLock::new(|| {
        let value = std::env::var("NX2EMU_VULKAN_CACHE_FLUSH").ok();
        value.and_then(|text| text.parse().ok()).filter(|value| *value > 0).unwrap_or(128)
    });
    *PIPELINES
}
const VULKAN_CACHE_FLUSH_MIN_SECONDS: u64 = 30;
const VULKAN_CACHE_MAGIC_NUMBER: [u8; 8] = VULKAN_DRIVER_PIPELINE_CACHE_MAGIC;

fn maxwell_to_output_topology(topology: PrimitiveTopology) -> OutputTopology {
    match topology {
        PrimitiveTopology::Points => OutputTopology::PointList,
        PrimitiveTopology::LineStrip => OutputTopology::LineStrip,
        _ => OutputTopology::TriangleStrip,
    }
}

fn maxwell_to_compare_function(comparison: ComparisonOp) -> CompareFunction {
    match comparison {
        ComparisonOp::Never_D3D | ComparisonOp::Never_GL => CompareFunction::Never,
        ComparisonOp::Less_D3D | ComparisonOp::Less_GL => CompareFunction::Less,
        ComparisonOp::Equal_D3D | ComparisonOp::Equal_GL => CompareFunction::Equal,
        ComparisonOp::LessEqual_D3D | ComparisonOp::LessEqual_GL => CompareFunction::LessThanEqual,
        ComparisonOp::Greater_D3D | ComparisonOp::Greater_GL => CompareFunction::Greater,
        ComparisonOp::NotEqual_D3D | ComparisonOp::NotEqual_GL => CompareFunction::NotEqual,
        ComparisonOp::GreaterEqual_D3D | ComparisonOp::GreaterEqual_GL => {
            CompareFunction::GreaterThanEqual
        }
        ComparisonOp::Always_D3D | ComparisonOp::Always_GL => CompareFunction::Always,
        _ => {
            log_critical!("Unimplemented comparison op={comparison:?}");
            CompareFunction::Never
        }
    }
}

fn cast_attribute_type(attr: &VertexAttribute) -> AttributeType {
    use vertex_attribute::Type;
    if attr.enabled() == 0 {
        return AttributeType::Disabled;
    }
    match attr.type_() {
        Type::UnusedEnumDoNotUseBecauseItWillGoAway => {
            log_critical!("Invalid vertex attribute type!");
            AttributeType::Disabled
        }
        Type::SInt => AttributeType::SignedInt,
        Type::UInt => AttributeType::UnsignedInt,
        Type::UScaled => AttributeType::UnsignedScaled,
        Type::SScaled => AttributeType::SignedScaled,
        // SNorm, UNorm and Float
        _ => AttributeType::Float,
    }
}

fn attribute_type(state: &FixedPipelineState, index: usize) -> AttributeType {
    match state.dynamic_attribute_type(index) {
        1 => AttributeType::Float,
        2 => AttributeType::SignedInt,
        3 => AttributeType::UnsignedInt,
        _ => AttributeType::Disabled,
    }
}

/// Switch 2 geometry shaders may write all 32 generic outputs next to Position and Layer: 133
/// components where Vulkan devices allow 128 (maxGeometryOutputComponents). AMD's Windows driver
/// closed the emulator compiling such a shader at the Mario Tennis Fever match start. Drop the
/// outputs the fragment shader never reads; skipped where it can't tell (legacy, indexed, XFB) and
/// for passthrough shaders the host runs natively (no IR writes the outputs there).
fn prune_unread_geometry_outputs(
    geometry: &mut Program,
    fragment: &Program,
    key: &GraphicsPipelineCacheKey,
    native_passthrough: bool,
) {
    let fs = &fragment.info;
    let stores = &mut geometry.info.stores;
    if fragment.stage != Stage::Fragment
        || key.state.xfb_enabled() != 0
        || (geometry.is_geometry_passthrough && native_passthrough)
        || fs.loads_indexed_attributes
        || fs.loads.legacy()
        || stores.legacy()
    {
        return;
    }
    for index in 0..NUM_GENERICS {
        if !fs.loads.generic(index) {
            for element in 0..4 {
                stores.set(Attribute::Generic0X.plus(index * 4 + element), false);
            }
        }
    }
}

fn set_xfb_varyings(info: &mut RuntimeInfo, key: &GraphicsPipelineCacheKey, device: &Device) {
    if key.state.xfb_enabled() == 0 {
        return;
    }
    if device.is_ext_transform_feedback_supported() {
        (info.xfb_varyings, info.xfb_count) =
            make_transform_feedback_varyings(&key.state.xfb_state);
    } else {
        log_warning!(
            "XFB requested in pipeline key but device lacks VK_EXT_transform_feedback; ignoring \
             XFB decorations"
        );
    }
}

fn make_runtime_info(
    programs: &[Program],
    key: &GraphicsPipelineCacheKey,
    program: &Program,
    previous_program: Option<&Program>,
    device: &Device,
) -> RuntimeInfo {
    let mut info = RuntimeInfo::default();
    if let Some(previous) = previous_program {
        info.previous_stage_stores = previous.info.stores.clone();
        info.previous_stage_legacy_stores_mapping = previous.info.legacy_stores_mapping.clone();
        if previous.is_geometry_passthrough {
            let stores = &mut info.previous_stage_stores.mask;
            for (stores, passthrough) in stores.iter_mut().zip(&previous.info.passthrough.mask) {
                *stores |= passthrough;
            }
        }
    } else {
        info.previous_stage_stores.mask.fill(!0);
    }
    if let Some(previous) = previous_program.filter(|previous| previous.stage == Stage::Mesh) {
        for line in &previous.mesh.primitive_lines {
            let attribute = Attribute(u64::from(*line));
            if attribute.is_generic() {
                info.per_primitive_generics |= 1 << ((attribute.0 - Attribute::Generic0X.0) / 4);
            }
        }
    }
    let stage = program.stage;
    let has_geometry = key.unique_hashes[4] != 0 && !programs[4].is_geometry_passthrough;
    let gl_ndc = key.state.ndc_minus_one_to_one() != 0;
    let point_size = f32::from_bits(key.state.point_size);
    let topology = key.state.topology();
    match stage {
        Stage::VertexB => {
            if !has_geometry {
                if topology == PrimitiveTopology::Points {
                    info.fixed_state_point_size = Some(point_size);
                }
                set_xfb_varyings(&mut info, key, device);
                info.convert_depth_mode = gl_ndc;
            }
            if key.state.dynamic_vertex_input() != 0 {
                for (index, type_) in info.generic_input_types.iter_mut().enumerate() {
                    *type_ = attribute_type(&key.state, index);
                }
            } else {
                let types = info.generic_input_types.iter_mut();
                for (type_, attribute) in types.zip(&key.state.attributes) {
                    *type_ = cast_attribute_type(attribute);
                }
            }
        }
        Stage::TessellationEval => {
            info.tess_clockwise = key.state.tessellation_clockwise() != 0;
            info.tess_primitive = match tessellation::DomainType(key.state.tessellation_primitive())
            {
                tessellation::DomainType::Isolines => TessPrimitive::Isolines,
                tessellation::DomainType::Triangles => TessPrimitive::Triangles,
                tessellation::DomainType::Quads => TessPrimitive::Quads,
                other => {
                    log_critical!("Invalid tessellation domain {other:?}");
                    TessPrimitive::Triangles
                }
            };
            info.tess_spacing = match tessellation::Spacing(key.state.tessellation_spacing()) {
                tessellation::Spacing::Integer => TessSpacing::Equal,
                tessellation::Spacing::FractionalOdd => TessSpacing::FractionalOdd,
                tessellation::Spacing::FractionalEven => TessSpacing::FractionalEven,
                other => {
                    log_critical!("Invalid tessellation spacing {other:?}");
                    TessSpacing::Equal
                }
            };
        }
        Stage::Mesh => {
            info.convert_depth_mode = gl_ndc;
            if program.mesh.topology == 0 {
                info.fixed_state_point_size = Some(point_size);
            }
        }
        Stage::Geometry => {
            if program.output_topology == OutputTopology::PointList {
                info.fixed_state_point_size = Some(point_size);
            }
            set_xfb_varyings(&mut info, key, device);
            info.convert_depth_mode = gl_ndc;
        }
        Stage::Fragment => {
            info.alpha_test_func = Some(maxwell_to_compare_function(
                FixedPipelineState::unpack_comparison_op(key.state.alpha_test_func()),
            ));
            info.alpha_test_reference = f32::from_bits(key.state.alpha_test_ref);

            info.dual_source_blend = key.state.attachment0_dual_source_blend() != 0;

            let zeta_format = DepthFormat(key.state.depth_format());
            info.quantize_frag_depth_d24 = key.state.depth_enabled() != 0
                && !device.supports_d24_depth_buffer()
                && matches!(
                    zeta_format,
                    DepthFormat::Z24_UNORM_S8_UINT
                        | DepthFormat::X8Z24_UNORM
                        | DepthFormat::S8Z24_UNORM
                        | DepthFormat::V8Z24_UNORM
                );

            if device.is_molten_vk() {
                let types = info.color_output_types.iter_mut();
                for (type_, format) in types.zip(&key.state.color_formats) {
                    let format = RenderTargetFormat(u32::from(*format));
                    if format == RenderTargetFormat::NONE {
                        *type_ = AttributeType::Float;
                        continue;
                    }
                    let pixel_format = pixel_format_from_render_target_format(format);
                    *type_ = if !is_pixel_format_integer(pixel_format) {
                        AttributeType::Float
                    } else if is_pixel_format_signed_integer(pixel_format) {
                        AttributeType::SignedInt
                    } else {
                        AttributeType::UnsignedInt
                    };
                }
            }
        }
        _ => {}
    }
    match topology {
        PrimitiveTopology::Points => info.input_topology = InputTopology::Points,
        PrimitiveTopology::Lines | PrimitiveTopology::LineLoop | PrimitiveTopology::LineStrip => {
            info.input_topology = InputTopology::Lines;
        }
        PrimitiveTopology::Triangles
        | PrimitiveTopology::TriangleStrip
        | PrimitiveTopology::TriangleFan
        | PrimitiveTopology::Quads
        | PrimitiveTopology::QuadStrip
        | PrimitiveTopology::Polygon
        | PrimitiveTopology::Patches => info.input_topology = InputTopology::Triangles,
        PrimitiveTopology::LinesAdjacency | PrimitiveTopology::LineStripAdjacency => {
            info.input_topology = InputTopology::LinesAdjacency;
        }
        PrimitiveTopology::TrianglesAdjacency | PrimitiveTopology::TriangleStripAdjacency => {
            info.input_topology = InputTopology::TrianglesAdjacency;
        }
        _ => {}
    }
    info.force_early_z = key.state.early_z() != 0;
    info.y_negate = key.state.y_negate() != 0;
    // Transform feedback would capture the scaled values, a passthrough geometry shader doesn't
    // scale the outputs it writes itself, and indexed attribute reads in the fragment stage don't
    // undo the scaling, so all three keep native noperspective interpolation.
    let geometry_passthrough = key.unique_hashes[4] != 0 && programs[4].is_geometry_passthrough;
    if key.unique_hashes[5] != 0
        && !geometry_passthrough
        && key.state.xfb_enabled() == 0
        && !programs[5].info.loads_indexed_attributes
    {
        let has_tess = key.unique_hashes[3] != 0;
        let last_pre_raster = (stage == Stage::VertexB && !has_tess && !has_geometry)
            || (stage == Stage::TessellationEval && !has_geometry)
            || (stage == Stage::Geometry && has_geometry);
        if stage == Stage::Fragment {
            info.scaled_noperspective_inputs = previous_program.is_some_and(|previous| {
                matches!(previous.stage, Stage::VertexB | Stage::TessellationEval | Stage::Geometry)
            });
        }
        if last_pre_raster {
            for (index, interpolation) in programs[5].info.interpolation.iter().enumerate() {
                if *interpolation == Interpolation::NoPerspective {
                    info.noperspective_outputs |= 1 << index;
                }
            }
        }
    }
    info
}

/// SPIR-V emission of run-time pipelines: graphics on the GPU thread, graphics on workers and
/// compute on workers (shader cache v2)
static RUNTIME_SPIRV_NS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

fn add_runtime_spirv_time(thread: usize, begin: Instant) {
    RUNTIME_SPIRV_NS[thread].fetch_add(begin.elapsed().as_nanos() as u64, Ordering::Relaxed);
}

// pipeline_shader_emission.h

/// `EmitPipelineShader`, without the reference that Nx2Perf's check of the workers gives.
/// Mutates `program.body` in place when uniquely owned to avoid deep-cloning the IR arena.
fn emit_pipeline_shader(
    profile: &Profile,
    runtime_info: &RuntimeInfo,
    program: &mut Program,
    binding: &mut Bindings,
) -> ShaderResult<Vec<u32>> {
    if profile.select_global_memory_buffer && program.stage == Stage::Compute {
        let routed_profile = Profile { route_single_candidates: true, ..profile.clone() };
        return emit_spirv_mut(&routed_profile, runtime_info, program, binding);
    }
    emit_spirv_mut(profile, runtime_info, program, binding)
}

/// `EmitComputeShader`. Updates `program.info.uses_cooperative_matrix` 1:1 with the upstream reference.
fn emit_compute_shader(profile: &Profile, program: &mut Program) -> ShaderResult<Vec<u32>> {
    let mut binding = Bindings::default();
    if profile.select_global_memory_buffer && program.stage == Stage::Compute {
        let routed_profile = Profile { route_single_candidates: true, ..profile.clone() };
        return emit_spirv_mut(&routed_profile, &RuntimeInfo::default(), program, &mut binding);
    }
    emit_spirv_mut(profile, &RuntimeInfo::default(), program, &mut binding)
}

/// `FitsStorageBufferSetLimit` (mesh_fallback_limits.h)
const fn fits_storage_buffer_set_limit(
    guest_buffers: usize,
    auxiliary_buffers: usize,
    set_limit: usize,
) -> bool {
    set_limit == 0 || (guest_buffers <= set_limit && auxiliary_buffers <= set_limit - guest_buffers)
}

fn spirv_bytes(code: &[u32]) -> Vec<u8> {
    code.iter().flat_map(|word| word.to_le_bytes()).collect()
}

/// Also keeps the SPIR-V, for frame dumps.
fn make_compute_module(
    device: &Device,
    code: &[u32],
    shader_hash: u64,
    kept_spirv: &mut Vec<u8>,
) -> VkResult<vkw::ShaderModule> {
    let mut module_code = code.to_vec();
    nx2_shader_recompiler::backend::spirv::mark_shared_functions_dont_inline(
        &mut module_code,
        32,
        2,
    );
    *kept_spirv = spirv_bytes(&module_code);
    Ok(build_guest_shader(device, &module_code, shader_hash))
}

fn emit_compute_module(
    device: &Device,
    profile: &Profile,
    program: &mut Program,
    shader_hash: u64,
    kept_spirv: &mut Vec<u8>,
) -> ShaderResult<vkw::ShaderModule> {
    let code = emit_compute_shader(profile, program)?;
    Ok(make_compute_module(device, &code, shader_hash, kept_spirv)?)
}

fn pipeline_textures_fit(stages: &[&Program], host_info: &HostTranslateInfo) -> bool {
    let (mut arrays, mut samplers, mut texel_buffers) = (0, 0, 0);
    for program in stages {
        for desc in &program.info.texture_descriptors {
            samplers += desc.count;
            if desc.count > 1 {
                arrays += 1;
            }
        }
        texel_buffers += num_descriptors(&program.info.texture_buffer_descriptors);
    }
    let sampled_images = samplers + texel_buffers;
    arrays == 0
        || (samplers <= host_info.max_descriptor_set_samplers
            && sampled_images <= host_info.max_descriptor_set_sampled_images)
}

/// `std::thread::hardware_concurrency`
fn hardware_concurrency() -> usize {
    std::thread::available_parallelism().map_or(0, NonZeroUsize::get)
}

fn get_total_pipeline_workers() -> usize {
    hardware_concurrency().max(2) - 1
}

// Pipelines the last two sessions used are built at boot. Each holds ~0.45 MB of driver memory:
// title 1 built 4,800 from eight sessions, 1.5 GB more than building them on first use (but that
// stalled frames 4x as often), while one session of its title screen uses ~1,500.
// MoltenVK keeps the previous eight sessions: a pipeline built while playing goes through
// SPIR-V -> MSL -> Metal, far more than the 2-3 ms the shorter window assumes, so each one
// built at boot is a stutter avoided.
// Ocarina still built pipelines for 1-2 s of every 10 s early in play with two sessions kept:
// keep sixteen (#161).
const USED_PIPELINES_MAX_AGE: u8 = 16;
const USED_PIPELINES_MAX_AGE_MOLTEN_VK: u8 = 8;

// Loading Shaders always waits for the pipelines the last two sessions used. Those of older
// sessions go first in the background prebuild, and the load waits for them only while it has
// run less than OLDER_USED_PIPELINES_WAIT: where the driver's cache misses
// (AMD's Windows driver after a new build or driver changed the SPIR-V: ~70 ms a pipeline, an
// Ocarina used list of 14,687 took ~18 min) the game starts and they keep building.
const AWAITED_USED_SESSIONS: u8 = 2;
const OLDER_USED_PIPELINES_WAIT: Duration = Duration::from_secs(60);

fn max_used_pipeline_age(device: &Device) -> u8 {
    if device.is_molten_vk() { USED_PIPELINES_MAX_AGE_MOLTEN_VK } else { USED_PIPELINES_MAX_AGE }
}

// Without a list of the pipelines recent sessions used (the first boot with this cache, or a session
// that ended before saving it), this many cached graphics pipelines at most are built at boot and the
// rest when first needed. A cache that grew over many builds held 48k pipelines, ~21 GB of driver
// memory built before the game started; the list is only saved at exit or after two minutes, so a
// boot that ran out of memory never saved one and the next boot did the same.
const MAX_PIPELINES_WITHOUT_USED_LIST: usize = 3000;
// Without a compute used list (first boot on an older cache), build at most the newest 512
// compute pipelines synchronously at boot and move the rest to background prebuild.
const MAX_COMPUTE_WITHOUT_USED_LIST: usize = 512;

// Shader cache v2: bytes a job's stage is taken to hold for the scheduler's budget. EGLA-80
// measured ~100 MiB of commit per driver compile in flight (24 at once held ~2.5 GB more than
// idle). A translation's IR pools grow with the program; calibrated so large caches saturate
// multi-core CPUs without exceeding the scheduler memory budget.
const DRIVER_COMPILE_BYTES: u64 = 96 << 20;

fn translation_bytes(record_bytes: u64) -> u64 {
    (record_bytes * 64).clamp(4 << 20, 128 << 20)
}

/// What the programs hold for a deferred emission: their recorded answers, where C++ has IR
fn ir_bytes(programs: &[Program]) -> u64 {
    programs.iter().map(Program::ir_bytes).sum()
}

// A graphics pipeline unused for this many frames (~2.5 min at 60 FPS) may be destroyed.
const EVICT_AFTER_FRAMES: u64 = 9000;

/// Built graphics pipelines kept before unused ones are destroyed (kept_pipelines_for_memory).
fn kept_pipelines() -> usize {
    static KEPT: LazyLock<usize> =
        LazyLock::new(|| kept_pipelines_for_memory(total_physical_memory()));
    *KEPT
}

/// Why a draw or dispatch built its pipeline at run time
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RuntimeBuild {
    /// Graphics, recorded on disk but not built at boot: translated from live state
    Recorded,
    /// Graphics, in no record
    New,
    /// Graphics, translated again after eviction
    Evicted,
    Compute,
    /// Graphics, rebuilt from the SPIR-V kept at eviction, compiled on workers
    Kept,
    /// Graphics, from the background prebuild while queued (built here) or building
    Prebuild,
}

/// What the pipelines' builds and the jobs of the workers read. C++ gives them the cache itself.
struct Shared {
    device: Arc<Device>,
    /// The descriptor pool has one too, which the pipelines of its other users share. Only the pipelines made here are
    /// made on workers, so theirs lies here. It outlives them, as the pool does in C++.
    layouts: PipelineLayoutCache,
    descriptor_buffer_ring: DescriptorBufferLimits,
    bindless: Option<Arc<BindlessShared>>,
    render_pass_cache: RenderPassCache,
    /// Of the frontend in C++. No frontend reads it here.
    shader_notify: Arc<ShaderNotify>,
    fragment_library_workers: Option<Arc<ThreadWorker>>,
    /// Cached per-stage shader libraries shared across fast-linked graphics pipelines.
    graphics_libraries: Arc<GraphicsPipelineLibraryCache>,
    /// The pipelines' builds, the prebuild and the precache.
    shader_jobs: Arc<ShaderJobScheduler>,
    /// IR of the pipelines whose job emits their SPIR-V
    queued_ir: QueuedIrBudget,

    profile: Profile,
    host_info: HostTranslateInfo,
    stage_cache: StageCache,

    /// Key hashes of disk records the background prebuild found lacking a value the translator
    /// reads: the pipeline built when first needed is recorded again and supersedes the record.
    incomplete_prebuilds: Mutex<HashSet<u64>>,

    /// Set by load_disk_resources
    driver_caches: Mutex<DriverCaches>,
    last_cache_size: AtomicUsize,
    flush_in_flight: AtomicBool,
}

#[derive(Clone, Default)]
struct DriverCaches {
    vulkan_pipeline_cache: Arc<vkw::PipelineCache>,
    /// The driver layer of cache_v2, where the device has VK_KHR_pipeline_binary
    pipeline_binaries: Option<Arc<PipelineBinaries>>,
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Shared {
    fn driver_caches(&self) -> DriverCaches {
        lock(&self.driver_caches).clone()
    }

    /// Where create_graphics_pipeline and create_compute_pipeline build; `cpu_bytes` estimates the
    /// IR a deferred emission holds
    fn build_queue(&self, build_in_parallel: bool, cpu_bytes: u64) -> PipelineBuildQueue {
        if !build_in_parallel {
            return PipelineBuildQueue { owner_builds: true, ..PipelineBuildQueue::default() };
        }
        PipelineBuildQueue {
            jobs: Some(Arc::clone(&self.shader_jobs)),
            cpu_bytes,
            driver_bytes: DRIVER_COMPILE_BYTES,
            owner_builds: false,
        }
    }
}

/// In-flight asynchronous runtime graphics pipeline translation submitted from the GPU thread
/// when the current draw may be skipped or timed-wait while unbuilt.
struct AsyncRuntimeBuild {
    key: GraphicsPipelineCacheKey,
    activity: Arc<AsyncTranslationActivity>,
    job: ShaderJobHandle,
    gpu_setup_us: Duration,
    translate_wait: Duration,
    keep_pointers: evicted_pointer_slots::Slots,
    snapshot_bytes: usize,
    evicted: bool,
    wait_timed_out: bool,
    /// What the job has and leaves. In C++ it writes into the entry.
    result: Arc<Mutex<AsyncResult>>,
}

#[derive(Default)]
struct AsyncResult {
    environments: Option<GraphicsEnvironments>,
    pipeline: Option<Box<GraphicsPipeline>>,
    stage_translate_worker_us: Duration,
    requires_synchronous_retry: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AsyncSubmitResult {
    Submitted,
    DeferredQueueFull,
    Unsupported,
}

/// Shader cache v2, run-time misses: the stages translated at once on shader_jobs' CPU workers
/// while the GPU thread waited (translate_stages)
#[derive(Clone, Copy, Debug, Default)]
struct ParallelTranslation {
    /// On the GPU thread
    wait: Duration,
    /// The stages' translations together
    stages: Duration,
    count: usize,
}

pub struct PipelineCache {
    /// `VideoCommon::ShaderCache`, the base class
    base: ShaderCache,

    use_asynchronous_shaders: bool,
    use_vulkan_pipeline_cache: bool,
    /// Whether this boot's Vulkan pipeline cache started from the saved file, not empty
    vulkan_pipeline_cache_restored: bool,
    scheduled_prebuild: Option<ScheduledPrebuild<GraphicsPipelineCacheKey, GraphicsPipeline>>,
    scheduled_compute_prebuild:
        Option<ScheduledPrebuild<ComputePipelineCacheKey, ComputePrebuildBatch>>,
    /// When the boot load that started the background prebuild began, until the prebuild is done
    prebuild_load_begin: Option<Instant>,

    graphics_key: GraphicsPipelineCacheKey,
    /// Into graphics_cache
    current_pipeline: Option<*mut GraphicsPipeline>,
    /// Native mesh draws' vertex input, lent by the first key of each pipeline
    mesh_vertex_inputs: MeshVertexInputs,
    /// mesh_vertex_inputs holds the mesh pipelines the boot load built
    mesh_vertex_inputs_seeded: bool,
    /// graphics_key holds vertex input another key lent it instead of the registers'
    vertex_input_lent: bool,

    frame_count: u64,
    graphics_lookups: u64,
    /// Wait budget of native draws for unbuilt pipelines left in this frame, in microseconds
    /// (native_async_draws = Bounded). Only touched on the GPU thread; reset in tick_frame.
    native_wait_budget_us: i64,
    /// Budget spent since the last 10 s log line.
    native_wait_used_us: i64,
    /// `window` of log_bounded_waits
    bounded_waits_window: Option<Instant>,
    /// (tick, pipeline)
    evicted_pipelines: VecDeque<(u64, Option<Box<GraphicsPipeline>>)>,
    /// Key hashes of pipelines used this session, evicted since
    used_and_evicted: HashSet<u64>,
    /// Key hashes of evicted pipelines not created again
    evicted_hashes: HashSet<u64>,
    synchronous_runtime_retries: HashSet<u64>,
    evicted_pointer_slots: EvictedPointerSlots,
    /// The SPIR-V and stage infos of evicted pipelines, which build them again when used again
    kept_stages: BoundedStore<GraphicsPipelineCacheKey, KeptGraphicsStages>,
    /// Since the last eviction
    rebuilt_from_kept: u64,
    /// Evicted pipelines translated again since the last eviction
    translated_again: u64,

    compute_cache: ComputeCache,
    /// Zero-aliasing unlent side tables read by `GPUBack` while `GPURender` owns `&mut Pipeline`.
    unlent_graphics_by_key:
        FastHashMap<GraphicsPipelineCacheKey, (*mut GraphicsPipeline, Arc<GraphicsBackSpec>)>,
    unlent_graphics_specs: FastHashMap<usize, (Arc<GraphicsBackSpec>, u64)>,
    unlent_graphics_caches: FastHashMap<usize, Box<BackHalfCaches>>,
    /// Single-entry cache for the active unlent graphics pipeline to skip per-draw HashMap
    /// lookups in `try_unlent_graphics_pipeline`.
    last_unlent_graphics: Option<(*mut GraphicsPipeline, Arc<GraphicsBackSpec>, u64)>,
    last_unlent_key: Option<GraphicsPipelineCacheKey>,
    unlent_compute_by_key:
        FastHashMap<ComputePipelineLookupKey, (*mut ComputePipeline, Arc<ComputeBackSpec>)>,
    /// Replaced compute pipelines, destroyed once the GPU and their queued build are done with
    /// them (tick, pipeline)
    retired_compute_pipelines: VecDeque<(u64, Box<ComputePipeline>)>,
    graphics_cache: HashMap<GraphicsPipelineCacheKey, Option<Box<GraphicsPipeline>>>,
    async_runtime_builds: HashMap<GraphicsPipelineCacheKey, AsyncRuntimeBuild>,
    pending_async_snapshot_bytes: usize,

    pipeline_cache_filename: PathBuf,

    /// Key hashes of the graphics pipelines in the disk cache. Only those a recent session used
    /// (used_pipelines) are built at boot; the rest are built when first needed, and not stored
    /// again. Each built pipeline holds driver memory (title 1: 6.5k cached, a quarter used).
    disk_pipelines: HashSet<u64>,
    /// Key hash -> sessions since it was last used
    used_pipelines: HashMap<u64, u8>,
    /// Compute key hash -> sessions since used
    used_compute_pipelines: HashMap<u64, u8>,
    used_this_session: HashSet<*const GraphicsPipeline>,
    used_compute_this_session: HashSet<u64>,
    used_pipelines_saved: Instant,

    used_session_key: u64,
    used_session_time: u64,

    vulkan_pipeline_cache_filename: PathBuf,
    pipelines_since_flush: usize,
    last_flush: Option<Instant>,

    dynamic_features: DynamicFeatures,
    /// `serialization_stop` is not here: in C++ only the destructor requests it, before the thread ends.
    serialization_thread: ThreadWorker,
    /// Last, as it outlives every pipeline
    shared: Arc<Shared>,
}

// SAFETY: the raw pointers lead to the pipelines that the cache itself owns, and go with it.
unsafe impl Send for PipelineCache {}

impl Deref for PipelineCache {
    type Target = ShaderCache;

    fn deref(&self) -> &ShaderCache {
        &self.base
    }
}

impl DerefMut for PipelineCache {
    fn deref_mut(&mut self) -> &mut ShaderCache {
        &mut self.base
    }
}

/// The address space of a channel as the shader cache and the environments read it: what they
/// read is written back first by the caches that hold it. The environments made with it keep a
/// pointer to it, so it stays until they are read for the last time.
macro_rules! bound_memory {
    ($caches:expr, $gpu_memory:expr) => {
        BoundMemoryManager {
            memory: $gpu_memory,
            rasterizer: &mut |addr, size, which| $caches.flush_region(addr, size, which),
        }
    };
}

/// `Shader::Profile` of the device, and whether translation may use its half floats
fn make_profile(device: &Device, bindless_bda: bool) -> (Profile, bool) {
    let float_control = device.float_control_properties();
    let driver_id = device.get_driver_id();
    let subgroup_stages = device.get_subgroup_supported_stages();
    let mut supported_subgroup_stages = 0;
    for (flag, stage) in [
        (vk::ShaderStageFlags::VERTEX, Stage::VertexA),
        (vk::ShaderStageFlags::VERTEX, Stage::VertexB),
        (vk::ShaderStageFlags::TESSELLATION_CONTROL, Stage::TessellationControl),
        (vk::ShaderStageFlags::TESSELLATION_EVALUATION, Stage::TessellationEval),
        (vk::ShaderStageFlags::GEOMETRY, Stage::Geometry),
        (vk::ShaderStageFlags::FRAGMENT, Stage::Fragment),
        (vk::ShaderStageFlags::COMPUTE, Stage::Compute),
        (vk::ShaderStageFlags::TASK_EXT, Stage::Task),
        (vk::ShaderStageFlags::MESH_EXT, Stage::Mesh),
    ] {
        if subgroup_stages.intersects(flag) {
            supported_subgroup_stages |= 1 << stage as u32;
        }
    }
    if driver_id == vk::DriverId::MESA_TURNIP {
        supported_subgroup_stages &= !(1 << Stage::Geometry as u32);
    }
    let formatless_reads = device.is_formatless_image_load_supported();
    if !formatless_reads {
        log_info!(
            "No formatless storage image reads: typeless reads declare the format of the image \
             bound at translation"
        );
    }
    let guest_float16 = device.is_float16_supported()
        || (device.is_host_float16_supported()
            && driver_id == vk::DriverId::NVIDIA_PROPRIETARY
            && std::env::var("NX2EMU_NVIDIA_FP16").is_ok_and(|value| value.starts_with('1'))
            && {
                log_info!(
                    "Enabling experimental native shaderFloat16 for Switch 2 on NVIDIA Ampere+ \
                     (NX2EMU_NVIDIA_FP16=1)"
                );
                true
            });
    let denorm = float_control.denorm_behavior_independence;
    let rounding = float_control.rounding_mode_independence;
    let is_nvidia_driver = driver_id == vk::DriverId::NVIDIA_PROPRIETARY;
    let is_qualcomm_driver = driver_id == vk::DriverId::QUALCOMM_PROPRIETARY;
    let profile = Profile {
        supported_spirv: device.supported_spirv_version(),
        unified_descriptor_binding: true,
        separate_texture_arrays: !bindless_bda && uses_separate_texture_arrays(device),
        bindless_bda,
        support_descriptor_aliasing: device.is_descriptor_aliasing_supported(),
        support_int8: device.is_int8_supported(),
        support_uniform_and_storage_buffer_8bit: device
            .is_uniform_and_storage_buffer_8bit_access_supported(),
        support_storage_buffer_8bit: device.is_storage_buffer_8bit_access_supported(),
        support_int16: device.is_shader_int16_supported(),
        support_uniform_and_storage_buffer_16bit: device
            .is_uniform_and_storage_buffer_16bit_access_supported(),
        support_storage_buffer_16bit: device.is_storage_buffer_16bit_access_supported(),
        support_int64: device.is_shader_int64_supported(),
        support_vertex_instance_id: false,
        support_float_controls: device.is_khr_shader_float_controls_supported(),
        support_separate_denorm_behavior: denorm == vk::ShaderFloatControlsIndependence::ALL,
        support_separate_rounding_mode: rounding == vk::ShaderFloatControlsIndependence::ALL,
        support_fp16_denorm_preserve: float_control.shader_denorm_preserve_float16 != vk::FALSE,
        support_fp16_rounding_rte: guest_float16
            && float_control.shader_rounding_mode_rte_float16 != vk::FALSE,
        fp16_float_controls_shared_with_fp64: denorm
            == vk::ShaderFloatControlsIndependence::TYPE_32_ONLY
            || rounding == vk::ShaderFloatControlsIndependence::TYPE_32_ONLY,
        fp16_float_controls_independent_of_fp32: denorm
            != vk::ShaderFloatControlsIndependence::NONE
            && rounding != vk::ShaderFloatControlsIndependence::NONE,
        support_fp64_rounding_rte: float_control.shader_rounding_mode_rte_float64 != vk::FALSE,
        support_fp64_denorm_preserve: float_control.shader_denorm_preserve_float64 != vk::FALSE,
        support_fp32_denorm_preserve: float_control.shader_denorm_preserve_float32 != vk::FALSE,
        support_fp16_denorm_flush: float_control.shader_denorm_flush_to_zero_float16 != vk::FALSE,
        support_fp32_denorm_flush: float_control.shader_denorm_flush_to_zero_float32 != vk::FALSE,
        support_fp16_signed_zero_nan_preserve: float_control
            .shader_signed_zero_inf_nan_preserve_float16
            != vk::FALSE,
        support_fp32_signed_zero_nan_preserve: float_control
            .shader_signed_zero_inf_nan_preserve_float32
            != vk::FALSE,
        support_fp64_signed_zero_nan_preserve: float_control
            .shader_signed_zero_inf_nan_preserve_float64
            != vk::FALSE,
        support_explicit_workgroup_layout: device
            .is_khr_workgroup_memory_explicit_layout_supported(),
        support_workgroup_layout_8bit_access: device
            .is_workgroup_memory_explicit_layout_8bit_access_supported(),
        support_workgroup_layout_16bit_access: device
            .is_workgroup_memory_explicit_layout_16bit_access_supported(),
        support_shader_quad_control: device.is_khr_shader_quad_control_supported(),
        support_maximal_reconvergence: device.is_khr_shader_maximal_reconvergence_supported(),
        support_quad_shuffles: device.is_subgroup_feature_supported(vk::SubgroupFeatureFlags::QUAD),
        support_vote: device.is_subgroup_feature_supported(vk::SubgroupFeatureFlags::VOTE),
        support_shuffle_relative: device
            .is_subgroup_feature_supported(vk::SubgroupFeatureFlags::SHUFFLE_RELATIVE),
        supported_subgroup_stages,
        support_viewport_index_layer_non_geometry: device
            .is_ext_shader_viewport_index_layer_supported(),
        support_viewport_mask: device.is_nv_viewport_array2_supported(),
        support_typeless_image_loads: formatless_reads,
        support_demote_to_helper_invocation: device
            .is_ext_shader_demote_to_helper_invocation_supported(),
        support_int64_atomics: device.is_ext_shader_atomic_int64_supported(),
        support_shared_int64_atomics: device.is_shared_int64_atomics_supported(),
        support_derivative_control: true,
        support_geometry_shader_passthrough: device.is_nv_geometry_shader_passthrough_supported(),
        support_native_ndc: device.is_ext_depth_clip_control_supported(),
        support_scaled_attributes: !device.must_emulate_scaled_formats(),
        support_multi_viewport: device.supports_multi_viewport(),
        support_geometry_streams: device.are_transform_feedback_geometry_streams_supported(),
        support_sampled_image_array_nonuniform_indexing: device
            .is_sampled_image_array_non_uniform_indexing_supported(),
        support_storage_image_array_nonuniform_indexing: device
            .is_storage_image_array_non_uniform_indexing_supported(),
        support_uniform_texel_buffer_array_nonuniform_indexing: device
            .is_uniform_texel_buffer_array_non_uniform_indexing_supported(),
        support_storage_texel_buffer_array_nonuniform_indexing: device
            .is_storage_texel_buffer_array_non_uniform_indexing_supported(),
        select_global_memory_buffer: is_nvidia_driver
            && device.is_non_uniform_storage_buffer_pointer_supported(),

        warp_size_potentially_larger_than_guest: device
            .is_warp_size_potentially_bigger_than_guest(),

        lower_left_origin_mode: false,
        need_declared_frag_colors: false,
        need_gather_subpixel_offset: matches!(
            driver_id,
            vk::DriverId::AMD_PROPRIETARY
                | vk::DriverId::AMD_OPEN_SOURCE
                | vk::DriverId::MESA_RADV
                | vk::DriverId::INTEL_PROPRIETARY_WINDOWS
                | vk::DriverId::INTEL_OPEN_SOURCE_MESA
                | vk::DriverId::QUALCOMM_PROPRIETARY
                | vk::DriverId::MESA_TURNIP
        ),

        has_broken_spirv_clamp: driver_id == vk::DriverId::INTEL_PROPRIETARY_WINDOWS,
        has_broken_spirv_position_input: is_qualcomm_driver,
        has_broken_unsigned_image_offsets: false,
        has_broken_signed_operations: false,
        has_broken_fp16_float_controls: is_nvidia_driver,
        max_compute_shared_memory_size: device.get_max_compute_shared_memory_size(),
        has_broken_fp32_denorm_flush: is_qualcomm_driver,
        ignore_nan_fp_comparisons: false,
        has_broken_spirv_subgroup_mask_vector_extract_dynamic: is_qualcomm_driver
            && device.get_driver_version() < vk::make_api_version(0, 512, 672, 0),
        has_broken_spirv_subgroup_shuffle: is_qualcomm_driver,
        has_broken_spirv_fragment_shuffle: driver_id == vk::DriverId::AMD_PROPRIETARY,
        max_subgroup_size: device.get_max_subgroup_size(),
        has_broken_robust: device.is_nvidia()
            && device.get_nvidia_arch() <= NvidiaArchitecture::Pascal,
        has_broken_global_memory_search_call: is_nvidia_driver
            && device.get_nvidia_arch() <= NvidiaArchitecture::Pascal,
        // Mesa MR 45092 ("radv: Clear stale vertex user SGPR state when binding mesh shaders"),
        // in 26.2.5. Only GFX11+ is affected, but the workaround costs one SGPR read anywhere.
        has_broken_mesh_user_sgprs: driver_id == vk::DriverId::MESA_RADV
            && device.get_driver_version() < vk::make_api_version(0, 26, 2, 5),
        min_ssbo_alignment: device.get_storage_buffer_alignment(),
        max_user_clip_distances: device.get_max_user_clip_distances(),
        support_cooperative_hmma: device.is_cooperative_hmma_16x8x16_supported(),
        ..Profile::default()
    };
    if profile.has_broken_mesh_user_sgprs {
        log_info!(
            "RADV before 26.2.5: native mesh shaders read the grid size to avoid the stale mesh \
             user SGPR hang"
        );
    }
    if profile.select_global_memory_buffer {
        log_info!(
            "NVIDIA {:?}: global memory accesses search the bound buffers {}",
            device.get_nvidia_arch(),
            if profile.has_broken_global_memory_search_call {
                "inline in every stage"
            } else {
                "through one non-inlined function outside task and mesh programs"
            }
        );
    }
    (profile, guest_float16)
}

fn make_host_info(device: &Device, profile: &Profile, guest_float16: bool) -> HostTranslateInfo {
    let driver_id = device.get_driver_id();
    let mut host_info = HostTranslateInfo {
        min_ssbo_alignment: device.get_storage_buffer_alignment(),
        max_per_stage_descriptor_sampled_images: device
            .get_max_per_stage_descriptor_sampled_images(),
        max_per_stage_resources: device.get_max_per_stage_resources(),
        max_per_stage_descriptor_storage_buffers: device
            .get_max_per_stage_descriptor_storage_buffers(),
        max_per_stage_descriptor_samplers: device.get_max_per_stage_descriptor_samplers(),
        max_descriptor_set_samplers: device.get_max_descriptor_set_samplers(),
        max_descriptor_set_uniform_buffers: device.get_max_descriptor_set_uniform_buffers(),
        max_descriptor_set_uniform_buffers_dynamic: device
            .get_max_descriptor_set_uniform_buffers_dynamic(),
        max_descriptor_set_storage_buffers: device.get_max_descriptor_set_storage_buffers(),
        max_descriptor_set_storage_buffers_dynamic: device
            .get_max_descriptor_set_storage_buffers_dynamic(),
        max_descriptor_set_sampled_images: device.get_max_descriptor_set_sampled_images(),
        max_descriptor_set_storage_images: device.get_max_descriptor_set_storage_images(),
        max_descriptor_set_input_attachements: device.get_max_descriptor_set_input_attachments(),
        max_compute_shared_memory_size: device.get_max_compute_shared_memory_size(),
        support_float64: device.is_float64_supported(),
        support_float16: guest_float16,
        support_int64: device.is_shader_int64_supported(),
        needs_demote_reorder: matches!(
            driver_id,
            vk::DriverId::AMD_PROPRIETARY
                | vk::DriverId::AMD_OPEN_SOURCE
                | vk::DriverId::SAMSUNG_PROPRIETARY
        ),
        support_snorm_render_buffer: true,
        support_viewport_index_layer: device.is_ext_shader_viewport_index_layer_supported(),
        support_viewport_mask: device.is_nv_viewport_array2_supported(),
        support_geometry_shader_passthrough: device.is_nv_geometry_shader_passthrough_supported(),
        support_conditional_barrier: device.supports_conditional_barriers(),
        single_lane_geometry_subgroups: !profile.supports_subgroup_stage(Stage::Geometry),
        support_byte_addressed_r16: true,
        // The arrays are indexed per invocation, which needs nonuniform indexing to be defined.
        support_handle_table_arrays: device.is_sampled_image_array_non_uniform_indexing_supported(),
        needs_lrz_disable: driver_id == vk::DriverId::QUALCOMM_PROPRIETARY,
        needs_typeless_read_formats: !profile.support_typeless_image_loads,
        support_storage_image_extended_formats: device
            .is_storage_image_extended_formats_supported(),
    };
    // MoltenVK allows 16 samplers a stage, but more in sets from update-after-bind pools, which
    // it puts in Metal argument buffers. Layouts over the core limits take such a pool
    // (DescriptorLayoutBuilder).
    if let Some(limits) = device.update_after_bind_sampled_limits() {
        host_info.max_per_stage_descriptor_samplers = limits.per_stage_samplers;
        host_info.max_per_stage_descriptor_sampled_images = limits.per_stage_sampled_images;
        host_info.max_per_stage_resources = limits.per_stage_resources;
        host_info.max_descriptor_set_samplers = limits.set_samplers;
        host_info.max_descriptor_set_sampled_images = limits.set_sampled_images;
        log_info!(
            "Descriptor sets over the core limits ({} samplers a stage) use update-after-bind \
             pools: up to {} samplers and {} sampled images a stage",
            device.get_max_per_stage_descriptor_samplers(),
            limits.per_stage_samplers,
            limits.per_stage_sampled_images
        );
    }
    host_info.apply_descriptor_limit_policy();

    log_info!(
        "Bindless handle tables: sampled image arrays indexed per invocation {}, up to {} sampled \
         images per stage",
        if device.is_sampled_image_array_non_uniform_indexing_supported() {
            "supported"
        } else {
            "unsupported"
        },
        host_info.max_per_stage_descriptor_sampled_images
    );
    host_info
}

fn make_dynamic_features(device: &Device) -> DynamicFeatures {
    // User granularity enforced in vulkan_device.cpp switch statement:
    //   Level 0: Core Dynamic States only
    //   Level 1: Core + EDS1
    //   Level 2: Core + EDS1 + EDS2 (accumulative)
    //   Level 3: Core + EDS1 + EDS2 + EDS3 (accumulative)
    // Here we only verify if extensions were successfully loaded by the device
    let has_extended_dynamic_state = device.is_ext_extended_dynamic_state_supported();
    let has_enables = device.is_ext_extended_dynamic_state3_enables_supported();
    // VIDS: Independent toggle (not affected by dyna_state levels)
    let has_dynamic_vertex_input = device.is_ext_vertex_input_dynamic_state_supported()
        && device_settings::VERTEX_INPUT_DYNAMIC_STATE;
    let features = DynamicFeatures {
        // Keys without the driver, so that a driver update keeps the recorded pipelines
        driver_id: 0,
        driver_version: 0,
        has_extended_dynamic_state,
        has_extended_dynamic_state_2: device.is_ext_extended_dynamic_state2_supported(),
        has_extended_dynamic_state_2_logic_op: device
            .is_ext_extended_dynamic_state2_extras_supported(),
        has_extended_dynamic_state_2_patch_control_points: false,
        has_extended_dynamic_state_3_blend: device
            .is_ext_extended_dynamic_state3_blending_supported(),
        has_extended_dynamic_state_3_enables: has_enables,
        has_dynamic_state3_depth_clamp_enable: has_enables
            && device.supports_dynamic_state3_depth_clamp_enable(),
        has_dynamic_state3_logic_op_enable: has_enables
            && device.supports_dynamic_state3_logic_op_enable(),
        has_dynamic_state3_line_stipple_enable: has_enables
            && device.supports_dynamic_state3_line_stipple_enable(),
        has_dynamic_vertex_input,
        has_static_vertex_repack: static_vertex_repack_enabled(
            device.get_min_vertex_input_binding_stride_alignment(),
        ),
        has_color_write_enable: device.is_ext_color_write_enable_supported(),
        has_provoking_vertex: device.is_ext_provoking_vertex_supported(),
        has_provoking_vertex_first_mode: device.supports_provoking_vertex_first_mode(),
        has_provoking_vertex_last_mode: device.supports_provoking_vertex_last_mode(),
        has_provoking_vertex_tf_preserve: device
            .supports_transform_feedback_provoking_vertex_preservation(),
    };
    G_DYNAMIC_VERTEX_INPUT.store(has_dynamic_vertex_input, Ordering::Relaxed);
    G_DYNAMIC_VERTEX_STREAMS
        .store(has_dynamic_vertex_input && has_extended_dynamic_state, Ordering::Relaxed);
    let mut dynamic_mask = DynamicStateBit::CORE;
    if features.has_extended_dynamic_state {
        dynamic_mask |= DynamicStateBit::EXT1;
    }
    if features.has_extended_dynamic_state_2 {
        dynamic_mask |= DynamicStateBit::EXT2;
    }
    if features.has_extended_dynamic_state_3_blend {
        dynamic_mask |= DynamicStateBit::EXT3_BLEND;
    }
    G_DYNAMIC_STATE_MASK.store(dynamic_mask, Ordering::Relaxed);
    features
}

impl PipelineCache {
    pub fn new(
        device_memory: &Arc<MaxwellDeviceMemoryManager>,
        device: &Arc<Device>,
        _scheduler: &mut Scheduler,
        _descriptor_pool: &mut DescriptorPool,
        _guest_descriptor_queue: &mut GuestDescriptorQueue,
        descriptor_buffer_ring: &mut DescriptorBufferRing,
        bindless: Option<Arc<BindlessShared>>,
        render_pass_cache: &mut RenderPassCache,
        _buffer_cache: &mut BufferCache,
        _texture_cache: &mut TextureCache,
    ) -> Self {
        let use_vulkan_pipeline_cache =
            settings::USE_VULKAN_DRIVER_PIPELINE_CACHE && !device.driver_caches_pipelines();
        // A sixty-fourth of the RAM (16 GB: 256 MB), about 25 KB per evicted pipeline
        let ram = total_physical_memory();
        let kept_stages = BoundedStore::new(if ram != 0 { ram / 64 } else { 256 << 20 });
        if settings::USE_VULKAN_DRIVER_PIPELINE_CACHE && !use_vulkan_pipeline_cache {
            log_info!("Driver keeps its own pipeline cache, not saving a Vulkan one");
        }
        if cfg!(all(unix, not(target_vendor = "apple"), not(target_os = "android")))
            && device.get_driver_id() == vk::DriverId::NVIDIA_PROPRIETARY
        {
            // The driver's disk cache is the only one kept on NVIDIA (driver_caches_pipelines).
            let variable = |name| std::env::var(name).unwrap_or_else(|_| "unset".to_owned());
            log_info!(
                "NVIDIA shader disk cache: __GL_SHADER_DISK_CACHE_PATH={}, \
                 __GL_SHADER_DISK_CACHE_SIZE={}",
                variable("__GL_SHADER_DISK_CACHE_PATH"),
                variable("__GL_SHADER_DISK_CACHE_SIZE")
            );
        }
        let (profile, guest_float16) = make_profile(device, bindless.is_some());
        let host_info = make_host_info(device, &profile, guest_float16);

        if (device.get_max_vertex_input_attributes() as usize) < NUM_VERTEX_ATTRIBUTES {
            log_warning!(
                "maxVertexInputAttributes is too low: {} < {NUM_VERTEX_ATTRIBUTES}",
                device.get_max_vertex_input_attributes()
            );
        }
        if (device.get_max_vertex_input_bindings() as usize) < NUM_VERTEX_ARRAYS {
            log_warning!(
                "maxVertexInputBindings is too low: {} < {NUM_VERTEX_ARRAYS}",
                device.get_max_vertex_input_bindings()
            );
        }
        log_info!("DynamicState setting value: {}", device_settings::DYNA_STATE as u32);
        let dynamic_features = make_dynamic_features(device);

        let cpu_threads = get_total_pipeline_workers();
        let driver_threads = if device.has_broken_parallel_shader_compiling() {
            1
        } else {
            cpu_threads.min((hardware_concurrency() / 2).max(2))
        };
        let fragment_library_workers = (device.is_ext_graphics_pipeline_library_enabled()
            && !device.has_broken_parallel_shader_compiling()
            && !device.is_khr_pipeline_executable_properties_enabled())
        .then(|| {
            log_info!("Fast-linked graphics pipeline libraries enabled");
            Arc::new(ThreadWorker::new(driver_threads, "VkFragmentBuilder"))
        });
        let shader_jobs = Arc::new(ShaderJobScheduler::new(&ShaderJobConfig {
            cpu_threads,
            driver_threads: if device.is_amd_legacy_gcn() {
                driver_threads.min(2)
            } else {
                driver_threads
            },
            name: "VkShader".to_owned(),
            ..ShaderJobConfig::default()
        }));
        let shared = Arc::new(Shared {
            device: Arc::clone(device),
            layouts: PipelineLayoutCache::default(),
            descriptor_buffer_ring: DescriptorBufferLimits::new(device, descriptor_buffer_ring),
            bindless,
            render_pass_cache: render_pass_cache.clone(),
            shader_notify: Arc::default(),
            fragment_library_workers,
            graphics_libraries: Arc::default(),
            shader_jobs,
            queued_ir: QueuedIrBudget::new(default_shader_job_budget()),
            profile,
            host_info,
            stage_cache: StageCache::default(),
            incomplete_prebuilds: Mutex::default(),
            driver_caches: Mutex::default(),
            last_cache_size: AtomicUsize::new(0),
            flush_in_flight: AtomicBool::new(false),
        });
        Self {
            base: ShaderCache::new(Arc::clone(device_memory)),
            use_asynchronous_shaders: crate::common::settings::values.use_asynchronous_shaders,
            use_vulkan_pipeline_cache,
            vulkan_pipeline_cache_restored: false,
            scheduled_prebuild: None,
            scheduled_compute_prebuild: None,
            prebuild_load_begin: None,
            graphics_key: GraphicsPipelineCacheKey::default(),
            current_pipeline: None,
            mesh_vertex_inputs: MeshVertexInputs::default(),
            mesh_vertex_inputs_seeded: false,
            vertex_input_lent: false,
            frame_count: 0,
            graphics_lookups: 0,
            native_wait_budget_us: 8000,
            native_wait_used_us: 0,
            bounded_waits_window: None,
            evicted_pipelines: VecDeque::new(),
            used_and_evicted: HashSet::new(),
            evicted_hashes: HashSet::new(),
            synchronous_runtime_retries: HashSet::new(),
            evicted_pointer_slots: EvictedPointerSlots::default(),
            kept_stages,
            rebuilt_from_kept: 0,
            translated_again: 0,
            compute_cache: HashMap::new(),
            unlent_graphics_by_key: FastHashMap::default(),
            unlent_graphics_specs: FastHashMap::default(),
            unlent_graphics_caches: FastHashMap::default(),
            last_unlent_graphics: None,
            last_unlent_key: None,
            unlent_compute_by_key: FastHashMap::default(),
            retired_compute_pipelines: VecDeque::new(),
            graphics_cache: HashMap::new(),
            async_runtime_builds: HashMap::new(),
            pending_async_snapshot_bytes: 0,
            pipeline_cache_filename: PathBuf::new(),
            disk_pipelines: HashSet::new(),
            used_pipelines: HashMap::new(),
            used_compute_pipelines: HashMap::new(),
            used_this_session: HashSet::new(),
            used_compute_this_session: HashSet::new(),
            used_pipelines_saved: Instant::now(),
            used_session_key: 0,
            used_session_time: 0,
            vulkan_pipeline_cache_filename: PathBuf::new(),
            pipelines_since_flush: 0,
            last_flush: None,
            dynamic_features,
            serialization_thread: ThreadWorker::new(1, "VkPipelineSerialization"),
            shared,
        }
    }

    #[must_use]
    pub const fn features(&self) -> &DynamicFeatures {
        &self.dynamic_features
    }

    /// `VideoCommon::ChannelSetupCaches`. A channel's engines and address space come with each lookup, so the cache keeps
    /// nothing of a channel: what the last lookup saw is compared by the ID of the address space (`stages_clean`).
    pub const fn create_channel(&mut self, _id: i32) {}
    pub const fn bind_to_channel(&mut self, _id: i32) {}
    pub const fn erase_channel(&mut self, _id: i32) {}
}

impl Drop for PipelineCache {
    fn drop(&mut self) {
        self.stop_background_jobs();
        // The pipelines' builds end before the driver pipeline cache they build into goes.
        self.shared.shader_jobs.shutdown();
        self.serialization_thread.wait_for_requests();
        self.save_used_pipelines();
        if self.use_vulkan_pipeline_cache
            && !self.vulkan_pipeline_cache_filename.as_os_str().is_empty()
        {
            self.shared.serialize_vulkan_pipeline_cache(
                &self.vulkan_pipeline_cache_filename,
                CACHE_VERSION,
            );
        }
        log_runtime_pipeline_totals();
        // After the records the serialization thread queued: its writer drains on destruction
        self.base.shader_cache_v2 = None;
        self.current_pipeline = None;
        self.graphics_cache.clear();
        self.evicted_pipelines.clear();
        let binaries = lock(&self.shared.driver_caches).pipeline_binaries.take();
        if let Some(binaries) = binaries {
            binaries.log_counts("at the end of the session");
        }
    }
}

const MAX_COMPUTE_REBUILDS: u32 = 4;
const SAVE_USED_INTERVAL: Duration = Duration::from_secs(15);

/// The catch of `KeplerCompute`'s native launch: each error is logged once.
fn log_rejected_compute(error: String) {
    static LOGGED: LazyLock<Mutex<HashSet<String>>> = LazyLock::new(Mutex::default);
    let mut logged = lock(&LOGGED);
    if !logged.contains(&error) {
        log_error!("Native compute shader rejected: {error}");
        logged.insert(error);
    }
}

impl ComputePipelineCacheEntry {
    /// C++ throws the error of a native program without a pipeline, which the compute engine catches and logs. Here it is
    /// logged, and the dispatch gets no pipeline.
    fn get(
        &mut self,
        native: bool,
        address: GPUVAddr,
        key: &ComputePipelineCacheKey,
    ) -> Option<*mut ComputePipeline> {
        if self.pipeline.is_none() && native {
            log_rejected_compute(format!(
                "Native compute pipeline unavailable: address={address:#x} shader={:#016x} \
                 pipeline={:#016x}: {}",
                key.unique_hash,
                key.hash_value(),
                if self.failure.is_empty() {
                    "No compiler diagnostic was recorded"
                } else {
                    &self.failure
                }
            ));
        }
        self.pipeline.as_mut().map(|pipeline| std::ptr::from_mut(&mut **pipeline))
    }
}

fn stale_null_pointer_slot(
    kepler_compute: &KeplerCompute,
    gpu_memory: &MemoryManager,
    entry: &ComputePipelineCacheEntry,
) -> bool {
    let qmd = &kepler_compute.launch_description;
    for &(index, offset) in &entry.null_pointer_slots {
        if index as usize >= qmd.const_buffer_config.len()
            || (qmd.const_buffer_enable_mask() >> index) & 1 == 0
        {
            continue;
        }
        let cbuf = &qmd.const_buffer_config[index as usize];
        if offset + 8 > cbuf.size() {
            continue; // The translator reads past the bound size as zero, too
        }
        let slot = cbuf.address() + u64::from(offset);
        if !gpu_memory.is_fully_mapped_range(slot, 8) {
            continue;
        }
        let address = gpu_memory.read_u64(slot);
        if address != 0
            && gpu_memory.is_within_gpu_address_range(address)
            && gpu_memory.is_fully_mapped_range(address, 1)
        {
            log_info!(
                "Rebuilding compute program {:#x}: c{index}[{offset:#x}] was null at translation \
                 and now points to {address:#x}",
                kepler_compute.regs.code_loc.address() + u64::from(qmd.program_start())
            );
            return true;
        }
    }
    false
}

/// The lookup key of the current dispatch's pipeline.
fn dispatch_lookup_key(
    kepler_compute: &KeplerCompute,
    key: &ComputePipelineCacheKey,
) -> ComputePipelineLookupKey {
    let qmd = &kepler_compute.launch_description;
    let high = if kepler_compute.is_native_mode() { qmd.local_crs_alloc() } else { 0 };
    ComputePipelineLookupKey {
        key: *key,
        local_memory_size: qmd.local_pos_alloc() + qmd.local_crs_alloc(),
        local_memory_high_size: high,
    }
}

impl PipelineCache {
    fn save_used_pipelines(&mut self) {
        self.used_pipelines_saved = Instant::now();
        // A session too short to say what the game uses (a boot to the menu) keeps the old list.
        const MINIMUM_USED: usize = 64;
        const MINIMUM_USED_COMPUTE: usize = 16;
        let Some(cache_v2) = &self.base.shader_cache_v2 else {
            return;
        };
        if self.used_this_session.len() + self.used_and_evicted.len() < MINIMUM_USED
            && self.used_compute_this_session.len() < MINIMUM_USED_COMPUTE
        {
            return;
        }
        // This session's record, written by the cache's thread; older sessions keep theirs.
        let mut record =
            UsedRecord { session_time: self.used_session_time, ..UsedRecord::default() };
        for (key, pipeline) in &self.graphics_cache {
            if let Some(pipeline) = pipeline
                && self.used_this_session.contains(&std::ptr::from_ref(&**pipeline))
            {
                record.pipelines.push(key.hash_value());
            }
        }
        record.pipelines.extend(&self.used_and_evicted);
        record.pipelines.sort_unstable();
        record.pipelines.dedup();
        record.compute_pipelines.extend(&self.used_compute_this_session);
        record.compute_pipelines.sort_unstable();
        cache_v2.writer().append(RecordKind::Used, self.used_session_key, &encode_used(&record));
    }

    /// `current_pipeline`
    fn current(&mut self) -> Option<&mut GraphicsPipeline> {
        // SAFETY: the pipeline lies in a box of graphics_cache, which only eviction and a harvest take it from. An eviction
        // passes the current one over, and a harvest replaces only keys that no lookup has found.
        self.current_pipeline.map(|pipeline| unsafe { &mut *pipeline })
    }

    /// The pipeline of the last draw, for `replay --steps`.
    #[must_use]
    pub fn bound_graphics_pipeline(&self) -> Option<&GraphicsPipeline> {
        // SAFETY: as in `current`.
        self.current_pipeline.map(|pipeline| unsafe { &*pipeline })
    }

    #[must_use]
    pub const fn graphics_lookups(&self) -> u64 {
        self.graphics_lookups
    }

    /// Returns the `GPUBack`-exclusive `BackHalfCaches` for an unlent graphics pipeline.
    pub fn back_half_cache_mut(&mut self, ptr: *mut GraphicsPipeline) -> &mut BackHalfCaches {
        self.unlent_graphics_caches.entry(ptr as usize).or_default()
    }

    /// Registers `current_pipeline` in the unlent side tables if it is now built and unlendable.
    pub fn register_unlent_current(&mut self) {
        if let Some(ptr) = self.current_pipeline {
            self.register_unlent_graphics(self.graphics_key, ptr);
        }
    }

    fn register_unlent_graphics(
        &mut self,
        key: GraphicsPipelineCacheKey,
        ptr: *mut GraphicsPipeline,
    ) {
        // SAFETY: `ptr` lives in a heap-boxed `GraphicsPipeline` owned by `graphics_cache`,
        // and this is called on `GPUBack` while `GPURender` is drained.
        let pipeline = unsafe { &*ptr };
        if pipeline.is_built() && pipeline.can_unlend() {
            let spec = pipeline.back_spec();
            let frame_count = self.frame_count;
            self.unlent_graphics_specs.insert(ptr as usize, (Arc::clone(&spec), frame_count));
            self.unlent_graphics_by_key.insert(key, (ptr, spec));
        }
    }

    /// Marks the current pipeline used. Gives it when it is built, or what built_pipeline gives.
    fn use_current(
        &mut self,
        caches: &mut LookupCaches<'_>,
        maxwell3d: &Maxwell3D,
    ) -> Option<*mut GraphicsPipeline> {
        let frame_count = self.frame_count;
        let ptr = self.current_pipeline?;
        let graphics_key = self.graphics_key;
        let pipeline = self.current()?;
        pipeline.mark_used(frame_count);
        if pipeline.is_built() {
            self.register_unlent_graphics(graphics_key, ptr);
            return self.current_pipeline;
        }
        self.built_pipeline(caches, maxwell3d, ptr)
    }

    /// key_unchanged: no register the key reads changed since this cache's last lookup, which
    /// the caller made (NX2EMU_RENDER_UNLEND_FAST_DELTA).
    ///
    /// The pipeline lies in a box of the cache until tick_frame evicts it.
    pub fn current_graphics_pipeline(
        &mut self,
        caches: &mut LookupCaches<'_>,
        maxwell3d: &mut Maxwell3D,
        gpu_memory: &MemoryManager,
        key_unchanged: bool,
    ) -> Option<*mut GraphicsPipeline> {
        self.graphics_lookups += 1;
        // `native_turing` of the macro engine is always set: every program is a Switch 2 one.
        let mesh_draw = maxwell3d.regs.is_mesh_enabled();
        if key_unchanged
            && self.current_pipeline.is_some()
            && !self.vertex_input_lent
            && !mesh_draw
            && can_keep_draw_color_formats(&maxwell3d.regs, &self.graphics_key.state.color_formats)
            && self.base.stages_clean(maxwell3d, &bound_memory!(caches, gpu_memory))
        {
            return self.use_current(caches, maxwell3d);
        }
        let hashes = self.graphics_key.unique_hashes;
        if !self.base.refresh_stages(
            maxwell3d,
            &mut bound_memory!(caches, gpu_memory),
            &mut self.graphics_key.unique_hashes,
        ) {
            self.current_pipeline = None;
            return None;
        }
        // Refresh would rebuild the key current_pipeline was found with: same registers, programs and
        // topology (its parts kept behind dirty flags come from the same registers). Color aliases
        // also depend on dynamic masks and RT addresses not tracked by the register key mask.
        if key_unchanged
            && self.current_pipeline.is_some()
            && !mesh_draw
            && !self.vertex_input_lent
            && hashes == self.graphics_key.unique_hashes
            && can_keep_draw_color_formats(&maxwell3d.regs, &self.graphics_key.state.color_formats)
        {
            return self.use_current(caches, maxwell3d);
        }
        if self.vertex_input_lent && !mesh_draw {
            // Refresh keeps the key's vertex input until the registers change it.
            self.vertex_input_lent = false;
            maxwell3d.dirty.flags.set(Dirty::VertexInput as usize);
        }
        self.graphics_key.state.refresh(maxwell3d, &self.dynamic_features);
        if mesh_draw {
            // Before the transitions, which hold the lender's key
            if !self.mesh_vertex_inputs_seeded {
                self.mesh_vertex_inputs_seeded = true;
                for (key, pipeline) in &self.graphics_cache {
                    if can_seed_mesh_vertex_input(pipeline.as_deref()) {
                        self.mesh_vertex_inputs.add(key);
                    }
                }
            }
            self.vertex_input_lent |= self.mesh_vertex_inputs.lend(&mut self.graphics_key);
        }

        let key = self.graphics_key;
        if let Some(next) = self.current().and_then(|pipeline| pipeline.next(&key)) {
            self.current_pipeline = Some(next);
            return self.use_current(caches, maxwell3d);
        }
        self.current_graphics_pipeline_slow_path(caches, maxwell3d, gpu_memory)
    }

    /// Fast read-only cache lookup for `GPUBack::try_unlend_draw`: never touches `Scheduler`,
    /// `TextureCache`, or `&GraphicsPipeline` (uses the zero-aliasing `unlent_*` side tables),
    /// returning `Some((ptr, back_spec))` only on a built, unlendable cache hit.
    pub fn try_unlent_graphics_pipeline(
        &mut self,
        maxwell3d: &mut Maxwell3D,
        gpu_memory: &MemoryManager,
        key_unchanged: bool,
        unlend_mesh: bool,
    ) -> Option<(*mut GraphicsPipeline, Arc<GraphicsBackSpec>)> {
        self.graphics_lookups += 1;
        let mesh_draw = maxwell3d.regs.is_mesh_enabled();
        if mesh_draw && (!unlend_mesh || !self.mesh_vertex_inputs_seeded) {
            return None;
        }
        let frame_count = self.frame_count;
        let mut flushed = false;
        if key_unchanged
            && let Some(ptr) = self.current_pipeline
            && !mesh_draw
            && !self.vertex_input_lent
            && can_keep_draw_color_formats(&maxwell3d.regs, &self.graphics_key.state.color_formats)
        {
            let bound = BoundMemoryManager {
                memory: gpu_memory,
                rasterizer: &mut |_, _, _| {
                    flushed = true;
                },
            };
            let clean = self.base.stages_clean(maxwell3d, &bound);
            if flushed {
                return None;
            }
            if clean {
                if let Some((cached_ptr, spec, cached_frame)) = &self.last_unlent_graphics
                    && *cached_ptr == ptr
                    && *cached_frame == frame_count
                    && spec.is_mesh_pipeline == mesh_draw
                {
                    return Some((ptr, Arc::clone(spec)));
                }
                if let Some((spec, last_used)) = self.unlent_graphics_specs.get_mut(&(ptr as usize))
                    && spec.is_mesh_pipeline == mesh_draw
                {
                    *last_used = frame_count;
                    let spec = Arc::clone(spec);
                    self.last_unlent_graphics = Some((ptr, Arc::clone(&spec), frame_count));
                    return Some((ptr, spec));
                }
            }
            // Fall through when shader stages changed (or current pipeline was not yet unlent)
            // so already-built pipelines in `unlent_graphics_by_key` hit without lending.
        }
        let hashes = self.graphics_key.unique_hashes;
        let refreshed = {
            let mut bound = BoundMemoryManager {
                memory: gpu_memory,
                rasterizer: &mut |_, _, _| {
                    flushed = true;
                },
            };
            self.base.refresh_stages(maxwell3d, &mut bound, &mut self.graphics_key.unique_hashes)
        };
        if !refreshed || flushed {
            return None;
        }
        if key_unchanged
            && let Some(ptr) = self.current_pipeline
            && !mesh_draw
            && !self.vertex_input_lent
            && hashes == self.graphics_key.unique_hashes
            && can_keep_draw_color_formats(&maxwell3d.regs, &self.graphics_key.state.color_formats)
        {
            if let Some((cached_ptr, spec, cached_frame)) = &self.last_unlent_graphics
                && *cached_ptr == ptr
                && *cached_frame == frame_count
                && spec.is_mesh_pipeline == mesh_draw
            {
                return Some((ptr, Arc::clone(spec)));
            }
            if let Some((spec, last_used)) = self.unlent_graphics_specs.get_mut(&(ptr as usize))
                && spec.is_mesh_pipeline == mesh_draw
            {
                *last_used = frame_count;
                let spec = Arc::clone(spec);
                self.last_unlent_graphics = Some((ptr, Arc::clone(&spec), frame_count));
                return Some((ptr, spec));
            }
        }
        if self.vertex_input_lent && !mesh_draw {
            self.vertex_input_lent = false;
            maxwell3d.dirty.flags.set(Dirty::VertexInput as usize);
        }
        self.graphics_key.state.refresh(maxwell3d, &self.dynamic_features);
        if mesh_draw {
            self.vertex_input_lent |= self.mesh_vertex_inputs.lend(&mut self.graphics_key);
        }
        let key = self.graphics_key;
        if self.last_unlent_key == Some(key)
            && let Some((cached_ptr, spec, cached_frame)) = &self.last_unlent_graphics
            && *cached_frame == frame_count
            && spec.is_mesh_pipeline == mesh_draw
        {
            self.current_pipeline = Some(*cached_ptr);
            return Some((*cached_ptr, Arc::clone(spec)));
        }
        let (ptr, spec) = self.unlent_graphics_by_key.get(&key)?;
        if spec.is_mesh_pipeline != mesh_draw {
            return None;
        }
        let ptr = *ptr;
        let spec = Arc::clone(spec);
        self.current_pipeline = Some(ptr);
        if let Some((_, last_used)) = self.unlent_graphics_specs.get_mut(&(ptr as usize)) {
            *last_used = frame_count;
        }
        self.last_unlent_graphics = Some((ptr, Arc::clone(&spec), frame_count));
        self.last_unlent_key = Some(key);
        Some((ptr, spec))
    }

    /// `PipelineCache::UnlentComputePipeline` (`vk_pipeline_cache.cpp:1527-1572`): read-only
    /// lookup for `GPUBack::try_unlend_dispatch` returning `Some((ptr, back_spec))` without
    /// touching `Scheduler`, `TextureCache`, or `&ComputePipeline`.
    pub fn unlent_compute_pipeline(
        &mut self,
        kepler_compute: &mut KeplerCompute,
        gpu_memory: &MemoryManager,
    ) -> Option<(*mut ComputePipeline, Arc<ComputeBackSpec>)> {
        let mut flushed = false;
        let shader = {
            let mut bound = BoundMemoryManager {
                memory: gpu_memory,
                rasterizer: &mut |_, _, _| {
                    flushed = true;
                },
            };
            self.base.compute_shader(kepler_compute, &mut bound).ok().flatten()?
        };
        if flushed {
            return None;
        }
        let qmd = &kepler_compute.launch_description;
        let key = ComputePipelineCacheKey {
            unique_hash: shader.unique_hash,
            shared_memory_size: qmd.shared_alloc(),
            workgroup_size: [qmd.block_dim_x(), qmd.block_dim_y(), qmd.block_dim_z()],
        };
        let lookup = dispatch_lookup_key(kepler_compute, &key);
        let at = find_compute_pipeline(&self.compute_cache, &lookup)?;
        let entry = self.compute_cache.get_mut(&at)?;
        if entry.pending_rebuild.is_some()
            || (!entry.null_pointer_slots.is_empty()
                && entry.rebuilds < MAX_COMPUTE_REBUILDS
                && stale_null_pointer_slot(kepler_compute, gpu_memory, entry))
        {
            return None;
        }
        if kepler_compute.is_native_mode() {
            let schema_gen = nx2_compute_writes::generation();
            let program_address =
                kepler_compute.regs.code_loc.address() + u64::from(qmd.program_start());
            let as_id = gpu_memory.get_id() as u64;
            if entry.write_schema_generation != schema_gen
                || entry.write_schema_addr != program_address
                || entry.write_schema_as != as_id
            {
                if let Some(pipeline) = &entry.pipeline {
                    nx2_compute_writes::publish(
                        as_id,
                        program_address,
                        pipeline.shader_info(),
                        &entry.null_pointer_slots,
                    );
                }
                entry.write_schema_generation = schema_gen;
                entry.write_schema_addr = program_address;
                entry.write_schema_as = as_id;
            }
        }
        let (ptr, spec) = self.unlent_compute_by_key.get(&at)?;
        Some((*ptr, Arc::clone(spec)))
    }

    /// The pipeline lies in a box of the cache until it is retired, and then until its work is done.
    pub fn current_compute_pipeline(
        &mut self,
        caches: &mut LookupCaches<'_>,
        kepler_compute: &mut KeplerCompute,
        gpu_memory: &MemoryManager,
        native_key: &mut u64,
    ) -> Option<*mut ComputePipeline> {
        let shader = self
            .base
            .compute_shader(kepler_compute, &mut bound_memory!(caches, gpu_memory))
            .unwrap_or_else(|error| {
                // C++ throws it to the compute engine, which logs it and drops the dispatch.
                log_rejected_compute(error.to_string());
                None
            })?;
        *native_key =
            shader.lowered_native.as_ref().map_or(0, |lowered| lowered.native_program_key);
        let qmd = &kepler_compute.launch_description;
        let program_address =
            kepler_compute.regs.code_loc.address() + u64::from(qmd.program_start());
        let key = ComputePipelineCacheKey {
            unique_hash: shader.unique_hash,
            shared_memory_size: qmd.shared_alloc(),
            workgroup_size: [qmd.block_dim_x(), qmd.block_dim_y(), qmd.block_dim_z()],
        };
        let lookup = dispatch_lookup_key(kepler_compute, &key);
        let mut found = find_compute_pipeline(&self.compute_cache, &lookup);
        if found.is_none() && self.scheduled_compute_prebuild.is_some() {
            let nonblocking_async =
                self.use_asynchronous_shaders && Self::native_mode() != NativePendingMode::Wait;
            let mut waited = None;
            let prebuilt = self.scheduled_compute_prebuild.as_ref().and_then(|prebuild| {
                if nonblocking_async {
                    prebuild.take_if_ready_or_cancel(&key)
                } else {
                    prebuild.take(&key, Some(&mut waited))
                }
            });
            if let Some(prebuilt) = prebuilt {
                if let Some(waited) = waited {
                    report_runtime_pipeline(RuntimeBuild::Prebuild, waited, "", None);
                }
                for (stored_lookup, stored_entry) in prebuilt.entries {
                    let cached = cache_built_compute_pipeline(
                        &mut self.compute_cache,
                        &stored_lookup,
                        stored_entry,
                    );
                    if cached
                        && let Some(stored) = self.compute_cache.get_mut(&stored_lookup)
                        && let Some(pipeline) = stored.pipeline.as_deref_mut()
                        && pipeline.can_unlend()
                        && pipeline.is_built()
                    {
                        let ptr = std::ptr::from_mut(pipeline);
                        let spec = pipeline.back_spec();
                        self.unlent_compute_by_key.insert(stored_lookup, (ptr, spec));
                    }
                }
                found = find_compute_pipeline(&self.compute_cache, &lookup);
            }
        }
        let is_new = found.is_none();
        let mut at = match found {
            Some(at) => at,
            None => {
                let created = self.create_current_compute_pipeline(
                    caches,
                    kepler_compute,
                    gpu_memory,
                    &key,
                    &shader,
                    &[],
                );
                let stored_key = if created.pipeline.is_some() {
                    translated_compute_key(&lookup, created.depends_on_local_memory_layout)
                } else {
                    lookup
                };
                self.compute_cache.insert(stored_key, created);
                stored_key
            }
        };
        let tick = caches.scheduler.current_tick();
        let entry = self.compute_cache.get_mut(&at).expect("the entry found");
        if is_new {
            // Built above
        } else if let Some(pending) = &entry.pending_rebuild {
            if pending.pipeline.as_ref().is_none_or(|pipeline| pipeline.is_built()) {
                let rebuilt = *entry.pending_rebuild.take().expect("the rebuild looked at");
                if rebuilt.pipeline.as_ref().is_some_and(|pipeline| pipeline.is_bound()) {
                    at = self.replace_compute_pipeline(&at, rebuilt, tick);
                } else {
                    log_warning!(
                        "Keeping compute shader {:016x}: rebuild failed to compile",
                        key.unique_hash
                    );
                    entry.rebuilds = MAX_COMPUTE_REBUILDS;
                    let pipeline = rebuilt.pipeline.map(|pipeline| (tick, pipeline));
                    self.retired_compute_pipelines.extend(pipeline);
                }
            }
        } else if entry.pipeline.is_none()
            && entry.refused_bound_buffer.is_some_and(|refused| {
                retry_compute_handle_bank_refusal(
                    refused,
                    kepler_compute.regs.tex_cb_index,
                    entry.handle_bank_retries,
                )
            })
        {
            // Refused for the bank the bound-buffer register named, which the lookup key leaves out:
            // the guest set a usable one, so translate again for it. The retry has its own count,
            // apart from the rebuilds publish_compute_rebuild counts.
            let rebuilds = entry.rebuilds;
            let retries = entry.handle_bank_retries + 1;
            let rebuilt = self.create_current_compute_pipeline(
                caches,
                kepler_compute,
                gpu_memory,
                &key,
                &shader,
                &[],
            );
            at = self.replace_compute_pipeline(&at, rebuilt, tick);
            let entry = self.compute_cache.get_mut(&at).expect("the entry replaced");
            entry.rebuilds = rebuilds;
            entry.handle_bank_retries = retries;
        } else if !entry.null_pointer_slots.is_empty()
            && entry.rebuilds < MAX_COMPUTE_REBUILDS
            && stale_null_pointer_slot(kepler_compute, gpu_memory, entry)
        {
            // The translation dropped accesses through a pointer that was null back then. Which slots
            // the game fills depends on the area, so the new one keeps binding every pointer this one
            // binds, null now or not: a null pointer binds nothing.
            let mapped_pointers = entry.mapped_pointers.clone();
            let rebuilt = self.create_current_compute_pipeline(
                caches,
                kepler_compute,
                gpu_memory,
                &key,
                &shader,
                &mapped_pointers,
            );
            let entry = self.compute_cache.get_mut(&at).expect("the entry found");
            let has_pipeline = entry.pipeline.is_some();
            // The current translation keeps running until the new one's driver compile is done.
            match &rebuilt.pipeline {
                Some(pipeline) if has_pipeline && !pipeline.is_built() => {
                    entry.pending_rebuild = Some(Box::new(rebuilt));
                }
                Some(pipeline) if !has_pipeline || pipeline.is_bound() => {
                    at = self.replace_compute_pipeline(&at, rebuilt, tick);
                }
                pipeline => {
                    // Keep the working translation when the new one cannot be built (for example a
                    // narrow access that now stays global across two buffers) or its driver compile
                    // already failed, and stop retrying.
                    log_warning!(
                        "Keeping compute shader {:016x}: rebuild failed: {}",
                        key.unique_hash,
                        if pipeline.is_some() { "driver compile failed" } else { &rebuilt.failure }
                    );
                    entry.rebuilds = MAX_COMPUTE_REBUILDS;
                    let pipeline = rebuilt.pipeline.map(|pipeline| (tick, pipeline));
                    self.retired_compute_pipelines.extend(pipeline);
                }
            }
        }
        if !serves_lookup(&at, &lookup) {
            // A rebuild for another dispatch's layout finished: this one needs its own.
            return self.current_compute_pipeline(caches, kepler_compute, gpu_memory, native_key);
        }
        let native = kepler_compute.is_native_mode();
        let entry = self.compute_cache.get_mut(&at).expect("the entry that serves the dispatch");
        let result = entry.get(native, program_address, &key)?;
        if native {
            let schema_gen = nx2_compute_writes::generation();
            let as_id = gpu_memory.get_id() as u64;
            if entry.write_schema_generation != schema_gen
                || entry.write_schema_addr != program_address
                || entry.write_schema_as != as_id
            {
                if let Some(pipeline) = &entry.pipeline {
                    nx2_compute_writes::publish(
                        as_id,
                        program_address,
                        pipeline.shader_info(),
                        &entry.null_pointer_slots,
                    );
                }
                entry.write_schema_generation = schema_gen;
                entry.write_schema_addr = program_address;
                entry.write_schema_as = as_id;
            }
        }
        let unlent_spec = if entry.pending_rebuild.is_none() {
            entry
                .pipeline
                .as_deref()
                .filter(|pipeline| pipeline.can_unlend() && pipeline.is_built())
                .map(ComputePipeline::back_spec)
        } else {
            None
        };
        if let Some(spec) = unlent_spec {
            self.unlent_compute_by_key.insert(at, (result, spec));
        } else {
            self.unlent_compute_by_key.remove(&at);
        }
        if self.used_compute_this_session.insert(key.hash_value())
            && self.used_pipelines_saved.elapsed() > SAVE_USED_INTERVAL
        {
            self.save_used_pipelines();
        }
        Some(result)
    }

    /// `replace` of CurrentComputePipeline
    fn replace_compute_pipeline(
        &mut self,
        at: &ComputePipelineLookupKey,
        rebuilt: ComputePipelineCacheEntry,
        tick: u64,
    ) -> ComputePipelineLookupKey {
        let retired = &mut self.retired_compute_pipelines;
        let unlent = &mut self.unlent_compute_by_key;
        publish_compute_rebuild(&mut self.compute_cache, at, rebuilt, |pipeline| {
            let old_ptr = std::ptr::from_ref(&*pipeline).cast_mut();
            unlent.retain(|_, (ptr, _)| *ptr != old_ptr);
            retired.push_back((tick, pipeline));
        })
    }

    /// Returns the shared shader build counter used for startup and runtime shader progress.
    #[must_use]
    pub fn shader_notify(&self) -> Arc<ShaderNotify> {
        Arc::clone(&self.shared.shader_notify)
    }

    pub fn load_disk_resources(
        &mut self,
        title_id: u64,
        stop_loading: &AtomicBool,
        callback: &mut dyn FnMut(LoadCallbackStage, usize, usize),
    ) {
        let no_title = title_id == 0; // agnostic: 0 is no title, which keeps nothing on the disk
        if no_title {
            return;
        }
        if !self.pipeline_cache_filename.as_os_str().is_empty() {
            self.stop_background_jobs();
            self.serialization_thread.wait_for_requests();
            if self.use_vulkan_pipeline_cache
                && !self.vulkan_pipeline_cache_filename.as_os_str().is_empty()
            {
                self.shared.serialize_vulkan_pipeline_cache(
                    &self.vulkan_pipeline_cache_filename,
                    CACHE_VERSION,
                );
            }
            self.base.shader_cache_v2 = None;
            lock(&self.shared.driver_caches).pipeline_binaries = None;
        }

        let load_begin = Instant::now();
        let base_dir =
            SHADER_DIR.get().map(|shader_dir| shader_dir.join(format!("{title_id:016x}")));
        let Some(base_dir) = base_dir.filter(|dir| std::fs::create_dir_all(dir).is_ok()) else {
            log_error!("Failed to create pipeline cache directories");
            return;
        };
        callback(LoadCallbackStage::Prepare, 0, 0);
        self.pipeline_cache_filename = base_dir.join(shader_cache_v2::cache::FILE_NAME);
        // Left by a boot load that never finished (a driver crash, abort or hang): this boot builds
        // nothing from the cache. The lock is held for as long as the marker may be there, so while
        // another emulator holds it, its load is running (or its crash dump is being written).
        let boot_marker = with_suffix(&self.pipeline_cache_filename, ".booting");
        let boot_lock = FileLock::new(&with_suffix(&boot_marker, ".lock"), Duration::ZERO, None);
        let build_at_boot =
            if boot_lock.held() { !boot_marker.exists() } else { !boot_lock.busy() };
        if boot_lock.busy() {
            log_warning!(
                "Shader cache v2: another emulator is loading this title's cache; building none at \
                 boot this time"
            );
        } else if !build_at_boot {
            log_warning!(
                "Shader cache v2: the last boot ended while building cached pipelines; building \
                 none at boot this time"
            );
        }
        let max_age = max_used_pipeline_age(&self.shared.device);
        let migration =
            migrate_legacy_pipeline_cache(&base_dir, &self.pipeline_cache_filename, max_age);
        if let Some(version) = migration.version {
            let started_from = if migration.sources > 1 {
                format!("{} older caches (newest version {version})", migration.sources)
            } else {
                format!("the version {version} cache")
            };
            log_info!(
                "Shader cache v2 started from {started_from}: {} graphics and {} compute pipelines \
                 ({} records collapsed), {} used-list entries",
                migration.graphics,
                migration.compute,
                migration.collapsed,
                migration.used
            );
        } else if migration.failed {
            log_warning!("Couldn't start shader cache v2 from the older cache");
        }
        let cache_v2 =
            Arc::new(Cache::new(self.pipeline_cache_filename.clone(), WriterOptions::default()));
        if !build_at_boot {
            cache_v2.keep_stale_programs();
        }
        self.base.shader_cache_v2 = Some(Arc::clone(&cache_v2));
        lock(&self.shared.driver_caches).pipeline_binaries =
            PipelineBinaries::open(&self.shared.device, &base_dir).map(Arc::new);
        // Without the lock: another emulator's appends are complete records or a cut-off tail.
        // The payload hashes are checked on the shader job workers.
        let log = Arc::new(read_log_file(&self.pipeline_cache_filename));
        let jobs = Arc::clone(&self.shared.shader_jobs);
        let for_each =
            |count: usize, task: &(dyn Fn(usize) + Sync)| parallel_for(&jobs, count, task);
        let parsed = log.parsed(Some(&for_each));
        cache_v2.load_programs(&parsed.live);
        let stats = &parsed.stats;
        log_info!(
            "Shader cache v2: {} bytes, {} live records, {} superseded, {} tombstones, {} damaged \
             headers, {} damaged records, {} bytes skipped, {} bytes cut off",
            stats.file_size,
            stats.live,
            stats.superseded,
            stats.tombstones,
            stats.bad_headers,
            stats.bad_payloads,
            stats.skipped_bytes,
            stats.torn_tail_bytes
        );
        let mut expired_sessions = Vec::new();
        self.used_pipelines = used_pipelines_from_log(&parsed.live, max_age, &mut expired_sessions);
        self.used_compute_pipelines = used_compute_pipelines_from_log(&parsed.live, max_age);
        for session in expired_sessions {
            cache_v2.writer().append(
                RecordKind::Tombstone,
                session,
                &tombstone_payload(RecordKind::Used),
            );
        }
        self.used_session_time = SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .map_or(0, |time| time.as_nanos() as u64);
        // `std::random_device`: the keys of a new hasher are random.
        let random = RandomState::new().build_hasher().finish() as u32;
        self.used_session_key = self.used_session_time ^ u64::from(random);
        self.used_pipelines_saved = Instant::now();

        if self.use_vulkan_pipeline_cache {
            self.vulkan_pipeline_cache_filename =
                versioned_pipeline_cache_path(&base_dir, "vulkan_pipelines", CACHE_VERSION);
            if carry_over_pipeline_cache(
                &base_dir,
                "vulkan_pipelines",
                &VULKAN_CACHE_MAGIC_NUMBER,
                &COMPATIBLE_VULKAN_PIPELINE_CACHE_VERSIONS,
                CACHE_VERSION,
            )
            .failed
            {
                log_warning!(
                    "Couldn't copy the older driver pipeline cache; this one starts empty"
                );
            }
            let filename = self.vulkan_pipeline_cache_filename.clone();
            let pipeline_cache =
                Arc::new(self.load_vulkan_pipeline_cache(&filename, CACHE_VERSION));
            lock(&self.shared.driver_caches).vulkan_pipeline_cache = pipeline_cache;
        }
        if boot_lock.held() && File::create(&boot_marker).is_err() {
            log_warning!("Couldn't create {}", boot_marker.display());
        }
        self.load_pipelines_v2(
            &cache_v2,
            &log,
            &parsed,
            stop_loading,
            callback,
            load_begin,
            build_at_boot,
        );
        if boot_lock.held() {
            // Not there when it couldn't be created
            let _ = std::fs::remove_file(&boot_marker);
        }
        callback(LoadCallbackStage::Complete, 0, 0);
    }

    /// Whether the device can build a cached graphics pipeline of this key: its dynamic state
    /// and provoking vertex must match the device's
    fn key_fits_device(&self, key: &GraphicsPipelineCacheKey) -> bool {
        let (state, features) = (&key.state, &self.dynamic_features);
        if (state.extended_dynamic_state() != 0) != features.has_extended_dynamic_state
            || (state.extended_dynamic_state_2() != 0) != features.has_extended_dynamic_state_2
            || (state.extended_dynamic_state_2_logic_op() != 0)
                != features.has_extended_dynamic_state_2_logic_op
            || (state.extended_dynamic_state_3_blend() != 0)
                != features.has_extended_dynamic_state_3_blend
            || (state.extended_dynamic_state_3_enables() != 0)
                != features.has_extended_dynamic_state_3_enables
            || (state.color_write_enable_dynamic() != 0) != features.has_color_write_enable
            || (state.dynamic_vertex_input() != 0) != features.has_dynamic_vertex_input
        {
            return false;
        }
        let key_requests_provoking_last = state.provoking_vertex_last() != 0;
        if key_requests_provoking_last && !features.has_provoking_vertex_last_mode {
            return false;
        }
        let key_uses_transform_feedback = state.xfb_enabled() != 0;
        !key_uses_transform_feedback
            || !key_requests_provoking_last
            || features.has_provoking_vertex_tf_preserve
    }

    /// Cancels the v2 prebuild and waits for its running stages
    fn stop_background_jobs(&mut self) {
        self.scheduled_prebuild = None;
        self.scheduled_compute_prebuild = None;
        self.drain_async_runtime_builds();
    }
}

impl Shared {
    /// Reads a v2 graphics record and translates its pipeline, left for build(). None when it
    /// doesn't translate, `incomplete` when the record lacks a value the translation reads.
    /// An error for a record it can't read.
    fn translate_cached_graphics(
        self: &Arc<Self>,
        payload: &[u8],
        key: &GraphicsPipelineCacheKey,
        statistics: Option<&Arc<PipelineStatistics>>,
        incomplete: &mut bool,
    ) -> io::Result<Option<Box<GraphicsPipeline>>> {
        let mut envs = Vec::new();
        read_pipeline_payload(
            payload,
            &mut |_, _| Err(failure("Compute pipeline in another kind of record")),
            &mut |file, read| {
                let read_key = GraphicsPipelineCacheKey::read(file)?;
                check_graphics_record(&read_key.unique_hashes, read.len())?;
                envs = read;
                Ok(())
            },
        )?;
        // Whether create_graphics_pipeline dropped the record: it binds a pointer word its capture saw
        // unmapped (Info::binds_unmapped_pointer_word)
        let mut dropped = false;
        let mut env_refs: Vec<&mut (dyn Environment + Send)> =
            envs.iter_mut().map(|env| env as &mut (dyn Environment + Send)).collect();
        let pipeline = self.create_graphics_pipeline(
            key,
            &mut env_refs,
            statistics,
            GraphicsBuild {
                dropped_unmapped_pointer_word: Some(&mut dropped),
                ..GraphicsBuild::default()
            },
        );
        if dropped {
            // The record froze a storage pointer the capture saw null (graphics translations aren't
            // rebuilt when it fills, compute ones are): captured again when the game draws it.
            log_info!(
                "Pipeline record {:016x} binds a pointer as a texture handle; capturing it again",
                key.hash_value()
            );
            *incomplete = true;
            return Ok(None);
        }
        let read_properties = self.host_info.environment_read_properties();
        *incomplete = envs.iter().any(|env| env.lacks_recorded_value(read_properties));
        if *incomplete {
            return Ok(None);
        }
        // Only a detached environment asks for a retry, and these are read from a file.
        Ok(pipeline.unwrap_or_else(|error| {
            log_error!("Pipeline record {:016x}: {error}", key.hash_value());
            None
        }))
    }
}

/// The payload of a record that a boot job reads: in the log, or of a record this boot wrote again
enum Payload {
    Log(Arc<LogFile>, Range<usize>),
    Own(Vec<u8>),
}

/// A graphics or compute record of the plan of a boot load. C++ keeps pointers into the parsed log, which here only
/// borrows its bytes.
struct PlannedRecord {
    kind: RecordKind,
    key: u64,
    /// Where the record begins in the file, 0 for one that isn't there yet
    offset: u64,
    payload: Payload,
}

impl PlannedRecord {
    fn payload(&self) -> &[u8] {
        match &self.payload {
            Payload::Log(log, range) => &log.bytes[range.clone()],
            Payload::Own(bytes) => bytes,
        }
    }

    /// A job of the prebuild reads its record again from the file, except one this boot wrote
    /// again (relinked), which isn't there yet (offset 0).
    fn reference(&self) -> RecordReference {
        RecordReference {
            record_key: self.key,
            offset: self.offset,
            payload_size: self.payload().len() as u64,
            payload: if self.offset == 0 { self.payload().to_vec() } else { Vec::new() },
        }
    }
}

/// The record a `PipelineRecord`'s begin stands for: its index in the plan
fn pipeline_record(records: &[PlannedRecord], index: usize) -> PipelineRecord {
    PipelineRecord {
        begin: index as u64,
        end: index as u64 + 1,
        hash: records[index].key,
        ..PipelineRecord::default()
    }
}

/// Intact, but not a record this build reads: it goes.
fn unreadable(cache_v2: &Cache, record: &PlannedRecord, reason: &dyn std::fmt::Display) {
    log_error!("Shader cache v2 record {:016x}: {reason}", record.key);
    cache_v2.writer().append(RecordKind::Tombstone, record.key, &tombstone_payload(record.kind));
}

struct RecordReference {
    record_key: u64,
    offset: u64,
    payload_size: u64,
    payload: Vec<u8>,
}

impl RecordReference {
    fn take_payload(&mut self, cache_v2: &Cache, kind: RecordKind) -> Option<Vec<u8>> {
        if !self.payload.is_empty() {
            return Some(std::mem::take(&mut self.payload));
        }
        let file = cache_v2.writer().file();
        read_record_payload(file, kind, self.record_key, self.offset, self.payload_size)
    }
}

struct ComputePrebuildEntry {
    key: ComputePipelineCacheKey,
    records: Vec<RecordReference>,
    largest_payload: u64,
    total_payload: u64,
    older_used: bool,
    age: u8,
}

/// What the boot jobs leave
#[derive(Default)]
struct BootState {
    inner: Mutex<BootInner>,
    /// Notified after each build, for the thread that reports the progress
    changed: Condvar,
}

#[derive(Default)]
struct BootInner {
    built: usize,
    compute_layouts: usize,
    graphics_built: usize,
    driver_builds: DriverBuildTimes,
    /// Records the load never chooses, as in the old cache; begin is the index in records
    incomplete: Vec<PipelineRecord>,
    incomplete_graphics: Vec<(u64, PipelineRecord)>,
    copies: Vec<PipelineRecord>,
    /// Built pipelines. In C++ the jobs put them into the caches of the thread that waits here.
    compute: Vec<(ComputePipelineLookupKey, ComputePipelineCacheEntry)>,
    graphics: Vec<(GraphicsPipelineCacheKey, Box<GraphicsPipeline>)>,
}

impl BootState {
    fn inner(&self) -> MutexGuard<'_, BootInner> {
        lock(&self.inner)
    }

    fn built_one(&self, inner: &mut BootInner) {
        inner.built += 1;
        self.changed.notify_all();
    }
}

impl Shared {
    /// The translations of a compute key's records, for the layouts they were made with. `stopped`
    /// ends it between two of them.
    fn restore_compute_layouts(
        self: &Arc<Self>,
        key: &ComputePipelineCacheKey,
        candidates: Vec<CachedComputeTranslation>,
        statistics: Option<&Arc<PipelineStatistics>>,
        stopped: &dyn Fn() -> bool,
    ) -> (CachedComputeLoad, ComputePrebuildBatch) {
        let mut result = ComputePrebuildBatch::default();
        let load = restore_cached_compute_layouts(
            key,
            candidates,
            self.host_info.environment_read_properties(),
            &mut |lookup, env, scope| {
                if stopped() {
                    return CachedComputeResult::Cancelled;
                }
                let probe = scope == CachedComputeScope::AnyLayoutOnly;
                let entry =
                    self.create_compute_pipeline(lookup, env, statistics, false, false, probe);
                if entry.pipeline.is_none() {
                    return if entry.depends_on_local_memory_layout {
                        CachedComputeResult::ExactLayout
                    } else {
                        CachedComputeResult::Failed
                    };
                }
                let layout_dependent = scope == CachedComputeScope::ExactLayoutOnly
                    || entry.depends_on_local_memory_layout;
                result.entries.push((translated_compute_key(lookup, layout_dependent), entry));
                if layout_dependent {
                    CachedComputeResult::ExactLayout
                } else {
                    CachedComputeResult::AnyLayout
                }
            },
        );
        (load, result)
    }
}

/// The boot job of a compute key, of all its records
fn boot_compute_job(
    shared: Arc<Shared>,
    cache_v2: Arc<Cache>,
    state: Arc<BootState>,
    records: Arc<Vec<PlannedRecord>>,
    statistics: Option<Arc<PipelineStatistics>>,
    stop: StopToken,
    key: ComputePipelineCacheKey,
    indices: Vec<usize>,
) -> ShaderJob {
    let payload_sizes = indices.iter().map(|index| records[*index].payload().len() as u64);
    let largest_payload = payload_sizes.clone().max().unwrap_or(0);
    let payload_bytes: u64 = payload_sizes.sum();
    ShaderJob {
        priority: ShaderJobPriority::Soon,
        cpu_bytes: translation_bytes(largest_payload) + payload_bytes,
        driver_bytes: DRIVER_COMPILE_BYTES,
        cpu: Some(Box::new(move |context| {
            let mut candidates = Vec::with_capacity(indices.len());
            for index in indices {
                let record = &records[index];
                let source = pipeline_record(&records, index);
                match read_cached_compute_translation(record.payload(), source, &key) {
                    Ok(candidate) => candidates.push(candidate),
                    Err(error) => unreadable(&cache_v2, record, &error),
                }
            }
            let (load, batch) =
                shared.restore_compute_layouts(&key, candidates, statistics.as_ref(), &|| {
                    context.stop_requested()
                });
            let mut inner = state.inner();
            inner.compute_layouts += load.layouts.max(1);
            inner.incomplete.extend(load.incomplete);
            inner.copies.extend(load.copies);
            if batch.entries.is_empty() {
                state.built_one(&mut inner);
                return Ok(None);
            }
            drop(inner);
            Ok(Some(Box::new(move || {
                for (lookup, entry) in batch.entries {
                    if stop.stop_requested() {
                        break;
                    }
                    let begin = Instant::now();
                    if let Some(pipeline) = &entry.pipeline {
                        pipeline.build();
                    }
                    let elapsed = begin.elapsed();
                    let mut inner = state.inner();
                    inner.driver_builds.add(elapsed);
                    inner.compute.push((lookup, entry));
                }
                state.built_one(&mut state.inner());
                Ok(())
            })))
        })),
        ..ShaderJob::default()
    }
}

/// The boot job of a graphics record
fn boot_graphics_job(
    shared: Arc<Shared>,
    cache_v2: Arc<Cache>,
    state: Arc<BootState>,
    records: Arc<Vec<PlannedRecord>>,
    statistics: Option<Arc<PipelineStatistics>>,
    index: usize,
    key: GraphicsPipelineCacheKey,
) -> ShaderJob {
    ShaderJob {
        priority: ShaderJobPriority::Soon,
        cpu_bytes: translation_bytes(records[index].payload().len() as u64),
        driver_bytes: DRIVER_COMPILE_BYTES,
        cpu: Some(Box::new(move |context| {
            let record = &records[index];
            let mut incomplete = false;
            let mut pipeline = None;
            if !context.stop_requested() {
                pipeline = shared
                    .translate_cached_graphics(
                        record.payload(),
                        &key,
                        statistics.as_ref(),
                        &mut incomplete,
                    )
                    .unwrap_or_else(|error| {
                        unreadable(&cache_v2, record, &error);
                        None
                    });
            }
            let Some(pipeline) = pipeline else {
                let mut inner = state.inner();
                if incomplete {
                    let source = pipeline_record(&records, index);
                    inner.incomplete_graphics.push((key.hash_value(), source));
                }
                state.built_one(&mut inner);
                return Ok(None);
            };
            Ok(Some(Box::new(move || {
                let begin = Instant::now();
                pipeline.build();
                let elapsed = begin.elapsed();
                let mut inner = state.inner();
                inner.driver_builds.add(elapsed);
                inner.graphics_built += usize::from(!pipeline.failed());
                inner.graphics.push((key, pipeline));
                state.built_one(&mut inner);
                Ok(())
            })))
        })),
        ..ShaderJob::default()
    }
}

impl PipelineCache {
    fn add_to_prebuild(
        &self,
        cache_v2: &Arc<Cache>,
        key: GraphicsPipelineCacheKey,
        mut record: RecordReference,
    ) -> Option<ShaderJobHandle> {
        let cpu_bytes = translation_bytes(record.payload_size);
        let (shared, cache_v2) = (Arc::clone(&self.shared), Arc::clone(cache_v2));
        let translate = Box::new(move || {
            let payload = record.take_payload(&cache_v2, RecordKind::Graphics)?;
            let mut incomplete = false;
            let pipeline =
                shared.translate_cached_graphics(&payload, &key, None, &mut incomplete).ok()?;
            if incomplete {
                remove_incomplete_prebuild(
                    cache_v2.writer(),
                    record.record_key,
                    key.hash_value(),
                    &mut lock(&shared.incomplete_prebuilds),
                );
            }
            pipeline
        });
        self.scheduled_prebuild.as_ref()?.add(key, cpu_bytes, DRIVER_COMPILE_BYTES, translate)
    }

    fn add_compute_to_prebuild(
        &self,
        cache_v2: &Arc<Cache>,
        entry: ComputePrebuildEntry,
    ) -> Option<ShaderJobHandle> {
        let key = entry.key;
        let cpu_bytes = translation_bytes(entry.largest_payload) + entry.total_payload;
        let (shared, cache_v2) = (Arc::clone(&self.shared), Arc::clone(cache_v2));
        let translate = Box::new(move || {
            let mut candidates = Vec::with_capacity(entry.records.len());
            for (index, mut record) in entry.records.into_iter().enumerate() {
                let Some(payload) = record.take_payload(&cache_v2, RecordKind::Compute) else {
                    continue;
                };
                let source = PipelineRecord {
                    begin: index as u64,
                    end: index as u64 + 1,
                    hash: record.record_key,
                    ..PipelineRecord::default()
                };
                candidates.extend(read_cached_compute_translation(&payload, source, &key).ok());
            }
            if candidates.is_empty() {
                return None;
            }
            let (_, batch) = shared.restore_compute_layouts(&key, candidates, None, &|| false);
            (!batch.entries.is_empty()).then(|| Box::new(batch))
        });
        let prebuild = self.scheduled_compute_prebuild.as_ref()?;
        prebuild.add(key, cpu_bytes, DRIVER_COMPILE_BYTES, translate)
    }

    /// Programs another build recorded are lowered again before any of their pipelines is built:
    /// the records of those whose code or texture bound buffer changed move to this build's code
    /// (a pipeline key holds the code's hash alone, so one built from the old record would be hit
    /// with the new texture bound buffer). Their own records follow last, so that a load cut short
    /// does this again at the next boot. Gives the records of pipelines and tombstones added.
    fn relower_stale_programs(
        &mut self,
        cache_v2: &Cache,
        live: &[LogRecord<'_>],
        stale_programs: &[ProgramRecord],
        stop_loading: &AtomicBool,
    ) -> Vec<LogAppend> {
        let stopped = || stop_loading.load(Ordering::Relaxed);
        let jobs = &self.shared.shader_jobs;
        let for_each =
            |count: usize, task: &(dyn Fn(usize) + Sync)| parallel_for(jobs, count, task);
        let revalidated = revalidate_program_records(stale_programs, Some(&for_each));
        let appends = relink_pipeline_records(live, &revalidated.relinked, Some(&stopped));
        if stopped() {
            return Vec::new();
        }
        for append in &appends {
            cache_v2.writer().append(append.kind, append.key, &append.payload);
        }
        for append in relink_used_pipelines(
            live,
            &appends,
            max_used_pipeline_age(&self.shared.device),
            &mut self.used_pipelines,
            Some(&mut self.used_compute_pipelines),
        ) {
            cache_v2.writer().append(append.kind, append.key, &append.payload);
        }
        for program in &revalidated.unchanged {
            cache_v2.record_program(program);
        }
        for relinked in revalidated.relinked.values() {
            cache_v2.record_program(&relinked.program);
        }
        for key in &revalidated.superseded_program_keys {
            cache_v2.writer().append(
                RecordKind::Tombstone,
                *key,
                &tombstone_payload(RecordKind::Program),
            );
        }
        log_info!(
            "Shader cache v2: {} programs of another build lowered again, {} to other code or \
             texture bound buffer, {} pipeline records moved to it",
            stale_programs.len(),
            revalidated.relinked.len(),
            appends.iter().filter(|append| append.kind != RecordKind::Tombstone).count()
        );
        appends
    }

    /// The boot load of the v2 cache (load_disk_resources): `log` read, its records built as jobs
    /// of shader_jobs. Without `build_at_boot` it builds, prebuilds and lowers again nothing.
    ///
    /// `callback` is only called on this thread, which waits for the boot jobs: C++ calls it on the workers.
    fn load_pipelines_v2(
        &mut self,
        cache_v2: &Arc<Cache>,
        log: &Arc<LogFile>,
        parsed: &ParsedLog<'_>,
        stop_loading: &AtomicBool,
        callback: &mut dyn FnMut(LoadCallbackStage, usize, usize),
        load_begin: Instant,
        build_at_boot: bool,
    ) {
        let shared = Arc::clone(&self.shared);
        let device = &shared.device;
        let jobs = &shared.shader_jobs;
        let stopped = || stop_loading.load(Ordering::Relaxed);

        // The boot builds (Soon), which Loading Shaders waits for, and the background prebuild. A
        // stopped load cancels both; the workers stay for the game.
        let boot = jobs.create_batch();
        let scheduled_prebuild = ScheduledPrebuild::new(jobs);
        let scheduled_compute_prebuild = ScheduledPrebuild::new(jobs);
        let batches = [
            boot.clone(),
            scheduled_prebuild.batch().clone(),
            scheduled_compute_prebuild.batch().clone(),
        ];
        self.scheduled_prebuild = Some(scheduled_prebuild);
        self.scheduled_compute_prebuild = Some(scheduled_compute_prebuild);
        self.prebuild_load_begin = None;
        // What the stop callback of C++ does, on this thread as soon as it sees the stop
        let stop = StopToken::default();
        let cancel_load = || {
            if stopped() && !stop.stop_requested() {
                stop.request_stop();
                batches.iter().for_each(|batch| jobs.cancel_batch(batch));
            }
        };

        let state = Arc::new(BootState::default());
        let mut total = 0;
        let statistics = device
            .is_khr_pipeline_executable_properties_enabled()
            .then(|| Arc::new(PipelineStatistics::new(device)));

        // One pass over the records without reading them, which the jobs do in parallel: all
        // translations of a compute key go to one job, which selects candidates by layout.
        let mut stale_programs = Vec::new();
        for record in parsed.live.iter().filter(|record| record.kind == RecordKind::Program) {
            let Some(stamp) = program_stamp(record.payload) else {
                continue;
            };
            cache_v2.add_program(record.key, stamp);
            if stamp != lowering_stamp()
                && let Some(program) = decode_program(record.payload)
                && program_key_of(&program) == record.key
            {
                stale_programs.push(program);
            }
        }
        let mut relinked_appends = Vec::new();
        if build_at_boot && !stale_programs.is_empty() && !stopped() {
            callback(LoadCallbackStage::Prepare, 0, stale_programs.len());
            relinked_appends =
                self.relower_stale_programs(cache_v2, &parsed.live, &stale_programs, stop_loading);
            if !stopped() {
                callback(LoadCallbackStage::Prepare, stale_programs.len(), stale_programs.len());
            }
        }
        let replaced_records: HashSet<u64> =
            relinked_appends.iter().map(|append| append.key).collect();
        let mut plan = Vec::with_capacity(parsed.live.len() + relinked_appends.len());
        for record in &parsed.live {
            let is_pipeline =
                record.kind == RecordKind::Graphics || record.kind == RecordKind::Compute;
            if is_pipeline && !replaced_records.contains(&record.key) {
                let begin = record.offset as usize + RECORD_HEADER_SIZE as usize;
                plan.push(PlannedRecord {
                    kind: record.kind,
                    key: record.key,
                    offset: record.offset,
                    payload: Payload::Log(Arc::clone(log), begin..begin + record.payload.len()),
                });
            }
        }
        for append in relinked_appends {
            if append.kind == RecordKind::Graphics || append.kind == RecordKind::Compute {
                plan.push(PlannedRecord {
                    kind: append.kind,
                    key: append.key,
                    offset: 0,
                    payload: Payload::Own(append.payload),
                });
            }
        }

        // The graphics and compute records read, by the index a PipelineRecord's begin stands for
        let mut records: Vec<PlannedRecord> = Vec::with_capacity(plan.len());
        // In the order of the keys' first records, where C++ has the order of its hash map
        let mut compute_keys: Vec<(ComputePipelineCacheKey, Vec<usize>)> = Vec::new();
        let mut compute_key_indices: HashMap<ComputePipelineCacheKey, usize> = HashMap::new();
        let mut boot_graphics: Vec<(usize, GraphicsPipelineCacheKey)> = Vec::new();
        let mut skipped_graphics: Vec<(usize, GraphicsPipelineCacheKey)> = Vec::new();
        let mut older_used: Vec<(usize, GraphicsPipelineCacheKey, u8)> = Vec::new();

        let mut skipped_pipelines = 0;
        let mut queued_graphics = 0;
        // build_all_cached_shaders: the rest too, in the room the recent sessions' pipelines leave
        // under the pipelines kept built. (`WarmRequested` belongs to the precache.)
        let build_all = settings::BUILD_ALL_CACHED_SHADERS;
        let kept_pipelines = kept_pipelines();
        let boot_used = if self.used_pipelines.is_empty() {
            MAX_PIPELINES_WITHOUT_USED_LIST
        } else {
            self.used_pipelines.len()
        };
        let spare_pipelines =
            if kept_pipelines == 0 { usize::MAX } else { kept_pipelines.saturating_sub(boot_used) };
        let mut queued_spare = 0;
        for record in plan {
            if stopped() {
                break;
            }
            let index = records.len();
            if record.kind == RecordKind::Compute {
                let Some(key) = pipeline_record_key::<ComputePipelineCacheKey>(record.payload())
                else {
                    unreadable(cache_v2, &record, &"Compute pipeline record without a key");
                    continue;
                };
                if !build_at_boot {
                    continue;
                }
                let of_key = *compute_key_indices.entry(key).or_insert_with(|| {
                    compute_keys.push((key, Vec::new()));
                    compute_keys.len() - 1
                });
                compute_keys[of_key].1.push(index);
                records.push(record);
                continue;
            }
            let Some(key) = pipeline_record_key::<GraphicsPipelineCacheKey>(record.payload())
            else {
                unreadable(cache_v2, &record, &"Graphics pipeline record without a key");
                continue;
            };
            records.push(record);
            if !self.key_fits_device(&key) {
                continue;
            }
            let hash = key.hash_value();
            if !self.disk_pipelines.insert(hash) {
                continue;
            }
            if !build_at_boot {
                skipped_pipelines += 1;
                continue;
            }
            let used_age = self.used_pipelines.get(&hash).copied();
            if let Some(age) = used_age.filter(|age| !build_all && *age >= AWAITED_USED_SESSIONS) {
                older_used.push((index, key, age));
                continue;
            }
            let used = if self.used_pipelines.is_empty() {
                queued_graphics < MAX_PIPELINES_WITHOUT_USED_LIST
            } else {
                used_age.is_some()
            };
            let spare = !used && build_all && queued_spare < spare_pipelines;
            if used || spare {
                queued_spare += usize::from(spare);
                queued_graphics += 1;
                boot_graphics.push((index, key));
                continue;
            }
            skipped_pipelines += 1;
            skipped_graphics.push((index, key));
        }
        let records = Arc::new(records);

        // Older sessions' used pipelines and the skipped records go to the background prebuild, which
        // holds each built until a draw takes it: as many as the kept limit leaves past the boot
        // builds, the used ones first (most recent session first), the rest left for their first draw.
        older_used.reverse();
        older_used.sort_by_key(|(_, _, age)| *age);
        let prebuild_limit = prebuild_limit(kept_pipelines, queued_graphics);
        let older_admitted = older_used.len().min(prebuild_limit);
        let older_left = older_used.len() - older_admitted;
        let mut prebuild: Vec<(GraphicsPipelineCacheKey, RecordReference)> = Vec::new();
        for (index, key, _) in older_used.into_iter().take(older_admitted) {
            prebuild.push((key, records[index].reference()));
        }
        for (index, key) in newest_first(skipped_graphics, prebuild_limit - older_admitted) {
            prebuild.push((key, records[index].reference()));
        }

        let make_compute_prebuild =
            |key: ComputePipelineCacheKey, indices: &[usize], older_used: bool, age: u8| {
                let references: Vec<_> =
                    indices.iter().map(|index| records[*index].reference()).collect();
                let sizes = references.iter().map(|record| record.payload_size);
                ComputePrebuildEntry {
                    key,
                    largest_payload: sizes.clone().max().unwrap_or(0),
                    total_payload: sizes.sum(),
                    records: references,
                    older_used,
                    age,
                }
            };
        let mut boot_compute: Vec<(ComputePipelineCacheKey, Vec<usize>)> = Vec::new();
        let mut deferred_compute: Vec<ComputePrebuildEntry> = Vec::new();
        if build_all {
            boot_compute = compute_keys;
        } else if self.used_compute_pipelines.is_empty() {
            // Without a compute used list (first boot on an existing cache), boot the newest compute
            // keys synchronously and move older ones to background prebuild.
            compute_keys.sort_by_key(|(_, indices)| Reverse(indices.last().copied()));
            for (position, (key, indices)) in compute_keys.into_iter().enumerate() {
                if position < MAX_COMPUTE_WITHOUT_USED_LIST {
                    boot_compute.push((key, indices));
                } else {
                    deferred_compute.push(make_compute_prebuild(key, &indices, false, 0));
                }
            }
        } else {
            let mut unused_compute = Vec::new();
            for (key, indices) in compute_keys {
                match self.used_compute_pipelines.get(&key.hash_value()) {
                    Some(age) if *age < AWAITED_USED_SESSIONS => boot_compute.push((key, indices)),
                    Some(age) => {
                        deferred_compute.push(make_compute_prebuild(key, &indices, true, *age));
                    }
                    None => unused_compute.push(make_compute_prebuild(key, &indices, false, 0)),
                }
            }
            deferred_compute.sort_by_key(|entry| entry.age);
            deferred_compute.extend(unused_compute);
        }
        let deferred_compute_count = deferred_compute.len();

        for (key, indices) in boot_compute {
            total += 1;
            let job = boot_compute_job(
                Arc::clone(&shared),
                Arc::clone(cache_v2),
                Arc::clone(&state),
                Arc::clone(&records),
                statistics.clone(),
                stop.clone(),
                key,
                indices,
            );
            jobs.submit(job, Some(&boot));
        }
        for (index, key) in boot_graphics {
            total += 1;
            let job = boot_graphics_job(
                Arc::clone(&shared),
                Arc::clone(cache_v2),
                Arc::clone(&state),
                Arc::clone(&records),
                statistics.clone(),
                index,
                key,
            );
            jobs.submit(job, Some(&boot));
        }

        // See prebuild_starts_with_boot_builds. The older sessions' pipelines come first.
        let prebuild_with_boot = prebuild_starts_with_boot_builds(
            false,
            self.use_vulkan_pipeline_cache && !device.can_read_pipeline_cache_during_builds(),
        );
        let deferred_pipelines = prebuild.len();
        let mut start_prebuild = Some(|this: &mut Self| {
            let mut older_jobs = Vec::new();
            for (index, (key, record)) in prebuild.into_iter().enumerate() {
                let job = this.add_to_prebuild(cache_v2, key, record);
                older_jobs.extend(job.filter(|_| index < older_admitted));
            }
            for entry in deferred_compute {
                let is_older = entry.older_used;
                let job = this.add_compute_to_prebuild(cache_v2, entry);
                older_jobs.extend(job.filter(|_| is_older));
            }
            if deferred_pipelines != 0 || deferred_compute_count != 0 {
                this.prebuild_load_begin = Some(load_begin);
            }
            older_jobs
        });
        // Loading Shaders goes on while the older sessions' pipelines build, until the load has run
        // OLDER_USED_PIPELINES_WAIT.
        let await_older =
            |older_jobs: &[ShaderJobHandle],
             callback: &mut dyn FnMut(LoadCallbackStage, usize, usize)| {
                if older_jobs.is_empty() {
                    return;
                }
                let mut older_built = 0;
                while !stopped() {
                    older_built = older_jobs.iter().filter(|job| job.ready()).count();
                    let built = state.inner().built;
                    callback(
                        LoadCallbackStage::Build,
                        built + older_built,
                        total + older_jobs.len(),
                    );
                    if older_built == older_jobs.len()
                        || load_begin.elapsed() >= OLDER_USED_PIPELINES_WAIT
                    {
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(100));
                }
                cancel_load();
                log_info!(
                    "Shader cache v2: {older_built} of the {} pipelines only older sessions used built \
                 before the game started, {:.1} s into the load; the rest keep building in the \
                 background",
                    older_jobs.len(),
                    load_begin.elapsed().as_secs_f64()
                );
            };
        let mut older_jobs = Vec::new();
        if prebuild_with_boot && let Some(start) = start_prebuild.take() {
            older_jobs = start(self);
        }

        log_info!("Total Pipeline Count: {total}");
        if kept_pipelines != 0 {
            log_info!(
                "Unused graphics pipelines are destroyed only past {kept_pipelines} built{}",
                if build_all { "; all cached ones are built at boot up to that" } else { "" }
            );
        }
        // Reports the builds and waits for the last one
        let mut reported = None;
        loop {
            cancel_load();
            let done = boot.idle();
            let built = state.inner().built;
            let older_built = older_jobs.iter().filter(|job| job.ready()).count();
            let progress = built + older_built;
            if reported != Some(progress) {
                reported = Some(progress);
                callback(LoadCallbackStage::Build, progress, total + older_jobs.len());
            }
            if done {
                break;
            }
            let inner = state.inner();
            if inner.built == built {
                let waited = state.changed.wait_timeout(inner, Duration::from_millis(100));
                drop(waited.unwrap_or_else(PoisonError::into_inner));
            }
        }
        boot.wait();
        let mut compute_built = 0;
        {
            let mut inner = state.inner();
            for (lookup, entry) in inner.compute.drain(..) {
                let cached = cache_built_compute_pipeline(&mut self.compute_cache, &lookup, entry);
                if cached
                    && let Some(stored) = self.compute_cache.get_mut(&lookup)
                    && let Some(pipeline) = stored.pipeline.as_deref_mut()
                    && pipeline.can_unlend()
                    && pipeline.is_built()
                {
                    let ptr = std::ptr::from_mut(pipeline);
                    let spec = pipeline.back_spec();
                    self.unlent_compute_by_key.insert(lookup, (ptr, spec));
                }
                compute_built += usize::from(cached);
            }
            for (key, pipeline) in inner.graphics.drain(..) {
                let ptr = self
                    .graphics_cache
                    .entry(key)
                    .or_insert(Some(pipeline))
                    .as_deref_mut()
                    .map(std::ptr::from_mut);
                if let Some(ptr) = ptr {
                    self.register_unlent_graphics(key, ptr);
                }
            }
        }
        if prebuild_with_boot {
            await_older(&older_jobs, callback);
        }
        let mut inner = std::mem::take(&mut *state.inner());
        {
            let used_sessions = parsed
                .live
                .iter()
                .filter(|record| record.kind == RecordKind::Used)
                .count()
                .min(usize::from(max_used_pipeline_age(device)));
            let chosen = if self.used_pipelines.is_empty() {
                format!(
                    "no used list: the first {MAX_PIPELINES_WITHOUT_USED_LIST} graphics records"
                )
            } else {
                format!(
                    "the used list of {} pipelines from {used_sessions} sessions",
                    self.used_pipelines.len()
                )
            };
            log_info!(
                "Shader cache v2 boot load{}: {:.1} s, {compute_built} of {} compute \
                 ({deferred_compute_count} deferred to background) and {} of {queued_graphics} \
                 graphics pipelines built ({chosen}{}), {} only older sessions used and \
                 {skipped_pipelines} more cached graphics pipelines skipped at boot, \
                 {deferred_pipelines} admitted for background prebuild (older sessions' first, then \
                 newest first), {} left for their first draw (prebuild limit {prebuild_limit}); \
                 driver build times: {}",
                if stopped() { " stopped" } else { "" },
                load_begin.elapsed().as_secs_f64(),
                inner.compute_layouts,
                inner.graphics_built,
                if build_all {
                    format!(", {queued_spare} more by build_all_cached_shaders")
                } else {
                    String::new()
                },
                older_admitted + older_left,
                older_left + skipped_pipelines - (deferred_pipelines - older_admitted),
                inner.driver_builds.summary()
            );
        }

        add_incomplete_graphics(
            &inner.incomplete_graphics,
            &mut Vec::new(),
            &mut self.disk_pipelines,
            &mut inner.incomplete,
        );
        // The records the load never chooses go by tombstones, and the log is compacted once a
        // quarter of it is records no load reads: once the prebuild read its records by offset.
        let mut compact = false;
        if !stopped() {
            for removed in inner.incomplete.iter().chain(&inner.copies) {
                let read = &records[removed.begin as usize];
                cache_v2.writer().append(
                    RecordKind::Tombstone,
                    read.key,
                    &tombstone_payload(read.kind),
                );
            }
            if !inner.incomplete.is_empty() {
                log_info!(
                    "Shader cache v2: {} incomplete pipeline records removed; their pipelines are \
                     translated when the game uses them",
                    inner.incomplete.len()
                );
            }
            let stats = &parsed.stats;
            compact = stats.dead_bytes != 0 && stats.dead_bytes >= stats.file_size / 4;
        }
        drop(records);

        // The boot builds have all ended (boot.wait), and where reading the driver cache during a
        // build crashes the prebuild has not started yet (see prebuild_starts_with_boot_builds).
        if self.use_vulkan_pipeline_cache {
            shared.serialize_vulkan_pipeline_cache(
                &self.vulkan_pipeline_cache_filename,
                CACHE_VERSION,
            );
            shared.update_last_cache_size();
            self.last_flush = Some(Instant::now());
        }
        if let Some(statistics) = &statistics {
            statistics.report();
        }
        cancel_load();
        if stopped() {
            self.scheduled_prebuild = None;
            self.scheduled_compute_prebuild = None;
            return;
        }
        if let Some(start) = start_prebuild.take() {
            older_jobs = start(self);
            await_older(&older_jobs, callback);
        }
        if compact {
            let remaining = Arc::new(AtomicU32::new(2));
            let on_done = || {
                let (remaining, cache_v2) = (Arc::clone(&remaining), Arc::clone(cache_v2));
                Box::new(move || {
                    if remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
                        cache_v2.writer().compact(CompactLimit::default());
                    }
                })
            };
            if let Some(prebuild) = &self.scheduled_prebuild {
                prebuild.after_translations(on_done());
            }
            if let Some(prebuild) = &self.scheduled_compute_prebuild {
                prebuild.after_translations(on_done());
            }
        }
    }
}

impl Shared {
    /// `vk::PipelineCache::Read`: the size, or as many bytes as `data` holds
    fn read_pipeline_cache(
        &self,
        pipeline_cache: &vkw::PipelineCache,
        size: &mut usize,
        data: Option<&mut [u8]>,
    ) -> vk::Result {
        let device = &self.device.get_dispatch_loader().device;
        let data = data.map_or(std::ptr::null_mut(), |data| {
            *size = (*size).min(data.len());
            data.as_mut_ptr().cast()
        });
        // SAFETY: the cache is alive, and `data` is null or has `size` bytes.
        unsafe {
            (device.fp_v1_0().get_pipeline_cache_data)(
                device.handle(),
                **pipeline_cache,
                size,
                data,
            )
        }
    }

    /// Keeps the size of the driver's cache, which the time between two flushes goes by
    fn update_last_cache_size(&self) {
        let mut size = 0;
        let _ =
            self.read_pipeline_cache(&self.driver_caches().vulkan_pipeline_cache, &mut size, None);
        self.last_cache_size.store(size, Ordering::Relaxed);
    }
}

impl PipelineCache {
    fn queue_vulkan_pipeline_cache_flush(&mut self) {
        if !self.use_vulkan_pipeline_cache
            || self.vulkan_pipeline_cache_filename.as_os_str().is_empty()
            || !self.shared.device.can_read_pipeline_cache_during_builds()
        {
            return;
        }
        self.pipelines_since_flush += 1;
        if self.pipelines_since_flush < vulkan_cache_flush_pipelines() {
            return;
        }
        let now = Instant::now();
        let megabytes = self.shared.last_cache_size.load(Ordering::Relaxed) / (1024 * 1024);
        let interval = Duration::from_secs(VULKAN_CACHE_FLUSH_MIN_SECONDS.max(megabytes as u64));
        if self.last_flush.is_some_and(|last_flush| now - last_flush < interval) {
            return;
        }
        if self.shared.flush_in_flight.swap(true, Ordering::AcqRel) {
            return;
        }
        self.pipelines_since_flush = 0;
        self.last_flush = Some(now);
        let shared = Arc::clone(&self.shared);
        let filename = self.vulkan_pipeline_cache_filename.clone();
        self.serialization_thread.queue_work(move |&mut ()| {
            shared.serialize_vulkan_pipeline_cache(&filename, CACHE_VERSION);
            shared.update_last_cache_size();
            shared.flush_in_flight.store(false, Ordering::Release);
        });
    }
}

/// NX2EMU_PIPELINE_DIFF: logs what differs in the state of a new pipeline whose shaders another
/// one had
fn report_new_pipeline_key(key: &GraphicsPipelineCacheKey) {
    static ENABLED: LazyLock<bool> =
        LazyLock::new(|| std::env::var_os("NX2EMU_PIPELINE_DIFF").is_some());
    static LAST_BY_SHADERS: LazyLock<Mutex<(HashMap<u64, GraphicsPipelineCacheKey>, u32)>> =
        LazyLock::new(Mutex::default);
    if !*ENABLED {
        return;
    }
    let mut guard = lock(&LAST_BY_SHADERS);
    let (last_by_shaders, logged) = &mut *guard;
    let hashes: Vec<u8> = key.unique_hashes.iter().flat_map(|hash| hash.to_le_bytes()).collect();
    let shaders = city_hash64(&hashes);
    let Some(before) = last_by_shaders.insert(shaders, *key) else {
        return;
    };
    let (now, before) = (&key.state, &before.state);
    let hex =
        |formats: &[u8]| formats.iter().map(|format| format!("{format:02x}")).collect::<String>();
    let mut diffs = String::new();
    if now.raw1 != before.raw1 {
        diffs += &format!(" raw1^{:#x}", now.raw1 ^ before.raw1);
    }
    if now.raw2 != before.raw2 {
        diffs += &format!(" raw2^{:#x}", now.raw2 ^ before.raw2);
    }
    if now.color_formats != before.color_formats {
        diffs += &format!(
            " color_formats {} -> {}",
            hex(&before.color_formats),
            hex(&now.color_formats)
        );
    }
    if now.alpha_test_ref != before.alpha_test_ref {
        diffs += &format!(
            " alpha_test_ref {:#x} -> {:#x} (func {})",
            before.alpha_test_ref,
            now.alpha_test_ref,
            now.alpha_test_func()
        );
    }
    if now.point_size != before.point_size {
        diffs += &format!(" point_size {:#x} -> {:#x}", before.point_size, now.point_size);
    }
    if now.viewport_swizzles != before.viewport_swizzles {
        diffs += " viewport_swizzles";
    }
    if now.attribute_types != before.attribute_types {
        diffs += &format!(" attribute_types^{:#x}", now.attribute_types ^ before.attribute_types);
    }
    if now.dynamic_state != before.dynamic_state {
        diffs += " dynamic_state";
    }
    if now.driver_id != before.driver_id || now.driver_version != before.driver_version {
        diffs += " driver";
    }
    let size = now.size();
    if diffs.is_empty() && size > std::mem::offset_of!(FixedPipelineState, attachments) {
        diffs = format!(" past attachments (key size {size})");
    }
    if *logged < 400 {
        log_info!(
            "New pipeline for known shaders {shaders:016x} differs in:{}",
            if diffs.is_empty() { " nothing in the key prefix" } else { &diffs }
        );
    }
    *logged += 1;
}

/// Without VK_EXT_mesh_shader: logs, once per shader set, what a skipped task/mesh pipeline would
/// need from an emulation (task stage, per-primitive outputs, topology, output sizes).
fn report_unsupported_mesh_pipeline(key: &GraphicsPipelineCacheKey, programs: &[Program]) {
    #[derive(Default)]
    struct Survey {
        seen: HashSet<u64>,
        with_task: u32,
        per_primitive: u32,
        non_triangle: u32,
        total: u32,
    }
    static SURVEY: LazyLock<Mutex<Survey>> = LazyLock::new(Mutex::default);
    let shaders = key
        .unique_hashes
        .iter()
        .fold(0u64, |shaders, hash| shaders.wrapping_mul(31).wrapping_add(*hash));
    let mut survey = lock(&SURVEY);
    if !survey.seen.insert(shaders) {
        return;
    }
    let (mut task, mut mesh, mut has_pixel) = (None, None, false);
    for (program, hash) in programs.iter().zip(&key.unique_hashes) {
        if *hash == 0 {
            continue;
        }
        match program.stage {
            Stage::Task => task = Some(program),
            Stage::Mesh => mesh = Some(program),
            Stage::Fragment => has_pixel = true,
            _ => {}
        }
    }
    survey.total += 1;
    let Some(mesh) = mesh else {
        log_warning!("Mesh emulation survey: pipeline {shaders:016x} without a mesh stage");
        return;
    };
    let info = &mesh.mesh;
    let (mut position, mut generic, mut other) = (0, 0, 0);
    let mut others = String::new();
    for line in &info.vertex_lines {
        let attribute = Attribute(u64::from(*line));
        if attribute >= Attribute::PositionX && attribute <= Attribute::PositionW {
            position += 1;
        } else if attribute.is_generic() {
            generic += 1;
        } else {
            other += 1;
            others += &format!(" {line}");
        }
    }
    let primitive_attributes: String =
        info.primitive_lines.iter().map(|line| format!(" {line}")).collect();
    survey.with_task += u32::from(task.is_some());
    survey.per_primitive += u32::from(!info.primitive_lines.is_empty());
    survey.non_triangle += u32::from(info.topology != 4);
    let [task_x, task_y, task_z] = task.map_or([0; 3], |task| task.workgroup_size);
    let [mesh_x, mesh_y, mesh_z] = mesh.workgroup_size;
    log_warning!(
        "Mesh emulation survey #{}: task={} (payload {} words, wg {task_x}x{task_y}x{task_z}) mesh \
         wg {mesh_x}x{mesh_y}x{mesh_z} max_vertices={} max_primitives={} topology={} \
         vertex_lines={} (position {position} generic {generic} other {other}:{others}) \
         primitive_lines={}:{primitive_attributes} pixel={has_pixel} | totals: task {} \
         per-primitive {} non-triangle {}",
        survey.total,
        task.is_some(),
        info.payload_words,
        info.max_vertices,
        info.max_primitives,
        info.topology,
        info.vertex_lines.len(),
        info.primitive_lines.len(),
        survey.with_task,
        survey.per_primitive,
        survey.non_triangle
    );
}

fn log_skipped_pipeline_lookup(mesh: bool) {
    static MESH_SKIPPED: AtomicU64 = AtomicU64::new(0);
    static SKIPPED: AtomicU64 = AtomicU64::new(0);
    if mesh && MESH_SKIPPED.fetch_add(1, Ordering::Relaxed) & 255 == 0 {
        log_info!(
            "Async shaders: {} mesh pipeline lookups skipped",
            MESH_SKIPPED.load(Ordering::Relaxed)
        );
    }
    if SKIPPED.fetch_add(1, Ordering::Relaxed) & 255 == 0 {
        // Counts lookups, not draws: a draw state can look its pipeline up more than once.
        log_info!(
            "Async shaders: {} pipeline lookups skipped for unbuilt pipelines",
            SKIPPED.load(Ordering::Relaxed)
        );
    }
}

impl PipelineCache {
    /// `bind_pipeline` of CurrentGraphicsPipelineSlowPath
    fn bind_pipeline(
        &mut self,
        caches: &mut LookupCaches<'_>,
        maxwell3d: &Maxwell3D,
        pipeline: Option<*mut GraphicsPipeline>,
    ) -> Option<*mut GraphicsPipeline> {
        let pipeline = pipeline?;
        if self.used_this_session.insert(pipeline.cast_const())
            && self.used_pipelines_saved.elapsed() > SAVE_USED_INTERVAL
        {
            self.save_used_pipelines();
        }
        if let Some(current) = self.current() {
            current.add_transition(pipeline);
        }
        self.current_pipeline = Some(pipeline);
        let frame_count = self.frame_count;
        let current = self.current()?;
        if !current.was_used() {
            use crate::shader_environment::shader_info::TextureType as ShaderTextureType;
            let has_2d_frag_texture =
                current.stage_infos()[4].texture_descriptors.iter().any(|d| {
                    matches!(
                        d.type_,
                        ShaderTextureType::Color2D
                            | ShaderTextureType::ColorArray2D
                            | ShaderTextureType::Color2DRect
                    )
                });
            current.set_depth_feedback(if has_2d_frag_texture {
                DepthFeedback::Capture
            } else {
                DepthFeedback::None
            });
        }
        current.mark_used(frame_count);
        self.built_pipeline(caches, maxwell3d, pipeline)
    }

    /// `take_async_entry` of CurrentGraphicsPipelineSlowPath
    fn take_async_entry(&mut self, key: &GraphicsPipelineCacheKey) -> Option<AsyncRuntimeBuild> {
        let entry = self.async_runtime_builds.remove(key)?;
        self.pending_async_snapshot_bytes -= entry.snapshot_bytes;
        Some(entry)
    }

    fn current_graphics_pipeline_slow_path(
        &mut self,
        caches: &mut LookupCaches<'_>,
        maxwell3d: &mut Maxwell3D,
        gpu_memory: &MemoryManager,
    ) -> Option<*mut GraphicsPipeline> {
        let key = self.graphics_key;
        if let Some(cached) = self.graphics_cache.get_mut(&key) {
            let pipeline = cached.as_deref_mut().map(std::ptr::from_mut);
            return self.bind_pipeline(caches, maxwell3d, pipeline);
        }

        let jobs = Arc::clone(&self.shared.shader_jobs);
        let mesh_draw = maxwell3d.regs.is_mesh_enabled();
        let mut synchronous_retry = self.synchronous_runtime_retries.remove(&key.hash_value());
        if let Some((job, already_timed_out)) = self
            .async_runtime_builds
            .get(&key)
            .map(|entry| (entry.job.clone(), entry.wait_timed_out))
        {
            if !job.ready() {
                let action = self.evaluate_pending_draw_action(caches, maxwell3d, None);
                let mut ready = false;
                if action != NativeDrawAction::Skip
                    && !(action == NativeDrawAction::WaitTimed && already_timed_out)
                {
                    let begin = Instant::now();
                    ready = true;
                    if action == NativeDrawAction::WaitTimed {
                        ready = wait_within_capped_budget(
                            &mut self.native_wait_budget_us,
                            &mut self.native_wait_used_us,
                            MAX_SINGLE_PIPELINE_WAIT_US,
                            |timeout| jobs.wait_for(&job, timeout),
                        );
                        self.log_bounded_waits();
                        if !ready && let Some(entry) = self.async_runtime_builds.get_mut(&key) {
                            entry.wait_timed_out = true;
                        }
                    } else {
                        jobs.run_or_wait(&job);
                    }
                    if let Some(entry) = self.async_runtime_builds.get_mut(&key) {
                        entry.translate_wait += begin.elapsed();
                    }
                }
                if !ready {
                    log_skipped_pipeline_lookup(mesh_draw);
                    return None;
                }
            }
            let entry = self.take_async_entry(&key).expect("the entry looked at");
            let invalidated = entry.activity.is_invalidated();
            let failed =
                lock(&entry.result).requires_synchronous_retry || entry.job.exception().is_some();
            synchronous_retry |= failed || invalidated;
            let tick = caches.scheduler.current_tick();
            let pipeline = self.harvest_async_runtime_build(entry, tick);
            self.synchronous_runtime_retries.remove(&key.hash_value());
            if !invalidated && !failed {
                return self.bind_pipeline(caches, maxwell3d, pipeline);
            }
            if invalidated && !self.refresh_invalidated_stages(caches, maxwell3d, gpu_memory) {
                return None;
            }
        }

        let skip_mesh = self.scheduled_prebuild.is_some() && self.skip_pending_mesh_draw(maxwell3d);
        let mut built = None;
        if skip_mesh && let Some(prebuild) = &self.scheduled_prebuild {
            let Some(prebuilt) = prebuild.try_take_ready(&self.graphics_key) else {
                log_skipped_pipeline_lookup(true);
                return None;
            };
            built = prebuilt;
        }
        report_new_pipeline_key(&self.graphics_key);
        if !skip_mesh && let Some(prebuild) = &self.scheduled_prebuild {
            let mut waited = None;
            built = prebuild.take(&self.graphics_key, Some(&mut waited));
            if let Some(waited) = waited {
                report_runtime_pipeline(RuntimeBuild::Prebuild, waited, "", None);
            }
        }
        // Refreshing the stages of an invalidated translation may have changed the key.
        let key = self.graphics_key;
        let hash = key.hash_value();
        if built.is_none() {
            let keep = self.evicted_pointer_slots.take(hash);
            let evicted = self.evicted_hashes.remove(&hash);
            if let Some(kept) = self.kept_stages.take(&key) {
                let begin = Instant::now();
                built = Some(self.rebuild_graphics_pipeline(kept));
                report_runtime_pipeline(RuntimeBuild::Kept, begin.elapsed(), "", None);
                self.rebuilt_from_kept += 1;
            } else {
                let pending_action = if synchronous_retry {
                    NativeDrawAction::Wait
                } else {
                    self.evaluate_pending_draw_action(caches, maxwell3d, None)
                };
                let async_result = if pending_action == NativeDrawAction::Wait {
                    AsyncSubmitResult::Unsupported
                } else {
                    self.start_async_graphics_pipeline(
                        caches,
                        maxwell3d,
                        gpu_memory,
                        keep.as_ref(),
                        evicted,
                    )
                };
                if async_result == AsyncSubmitResult::DeferredQueueFull
                    && matches!(
                        pending_action,
                        NativeDrawAction::Skip | NativeDrawAction::WaitTimed
                    )
                {
                    // Async queue is saturated on a skippable draw: defer without stalling the GPU
                    // thread, preserving eviction/pointer metadata for the retry.
                    if let Some(keep) = &keep {
                        self.evicted_pointer_slots.remember(hash, keep);
                    }
                    if evicted {
                        self.evicted_hashes.insert(hash);
                    }
                    log_skipped_pipeline_lookup(mesh_draw);
                    return None;
                }
                self.translated_again += u64::from(evicted);
                if async_result == AsyncSubmitResult::Submitted {
                    if pending_action == NativeDrawAction::Skip {
                        log_skipped_pipeline_lookup(mesh_draw);
                        return None;
                    }
                    let job = self.async_runtime_builds[&key].job.clone();
                    let begin = Instant::now();
                    let ready = wait_within_capped_budget(
                        &mut self.native_wait_budget_us,
                        &mut self.native_wait_used_us,
                        MAX_SINGLE_PIPELINE_WAIT_US,
                        |timeout| jobs.wait_for(&job, timeout),
                    );
                    self.log_bounded_waits();
                    if let Some(entry) = self.async_runtime_builds.get_mut(&key) {
                        entry.translate_wait += begin.elapsed();
                        if !ready {
                            entry.wait_timed_out = true;
                        }
                    }
                    if !ready {
                        log_skipped_pipeline_lookup(mesh_draw);
                        return None;
                    }
                    let entry = self.take_async_entry(&key).expect("the entry submitted");
                    let invalidated = entry.activity.is_invalidated();
                    let failed = lock(&entry.result).requires_synchronous_retry
                        || entry.job.exception().is_some();
                    let tick = caches.scheduler.current_tick();
                    let pipeline = self.harvest_async_runtime_build(entry, tick);
                    self.synchronous_runtime_retries.remove(&hash);
                    if !invalidated && !failed {
                        return self.bind_pipeline(caches, maxwell3d, pipeline);
                    }
                    if invalidated
                        && !self.refresh_invalidated_stages(caches, maxwell3d, gpu_memory)
                    {
                        return None;
                    }
                    let hash = self.graphics_key.hash_value();
                    let retry_keep = self.evicted_pointer_slots.take(hash);
                    let retry_evicted = self.evicted_hashes.remove(&hash);
                    built = self.create_current_graphics_pipeline(
                        caches,
                        maxwell3d,
                        gpu_memory,
                        retry_keep.as_ref(),
                        retry_evicted,
                    );
                } else {
                    built = self.create_current_graphics_pipeline(
                        caches,
                        maxwell3d,
                        gpu_memory,
                        keep.as_ref(),
                        evicted,
                    );
                }
            }
        }
        let pipeline = self.cache_graphics_pipeline(&self.graphics_key.clone(), built);
        self.bind_pipeline(caches, maxwell3d, pipeline)
    }

    /// `graphics_cache.insert_or_assign`
    fn cache_graphics_pipeline(
        &mut self,
        key: &GraphicsPipelineCacheKey,
        mut pipeline: Option<Box<GraphicsPipeline>>,
    ) -> Option<*mut GraphicsPipeline> {
        // The box does not move with the entry.
        let pointer = pipeline.as_deref_mut().map(std::ptr::from_mut);
        self.graphics_cache.insert(*key, pipeline);
        pointer
    }

    /// Refreshes the stages after the guest wrote a program that was being translated. False when
    /// the draw has no stages.
    fn refresh_invalidated_stages(
        &mut self,
        caches: &mut LookupCaches<'_>,
        maxwell3d: &mut Maxwell3D,
        gpu_memory: &MemoryManager,
    ) -> bool {
        let refreshed = self.base.refresh_stages(
            maxwell3d,
            &mut bound_memory!(caches, gpu_memory),
            &mut self.graphics_key.unique_hashes,
        );
        if !refreshed {
            self.current_pipeline = None;
        }
        refreshed
    }

    /// Call once per presented frame. Moves graphics pipelines unused for a while out of the cache and
    /// destroys the ones moved out before once the GPU is done with them. allow_evict is false for
    /// frames presented by GPURender while the GPU thread may use this cache.
    pub fn tick_frame(&mut self, scheduler: &Scheduler, allow_evict: bool) {
        self.frame_count += 1;
        self.native_wait_budget_us = settings::NATIVE_PIPELINE_WAIT_MS * 1000;
        if self.shared.fragment_library_workers.is_some() {
            self.shared.graphics_libraries.report();
        }
        self.harvest_ready_async_graphics_builds(scheduler.current_tick());
        while let Some((tick, pipeline)) = self.evicted_pipelines.front()
            && scheduler.is_free(*tick)
            && pipeline.as_ref().is_none_or(|pipeline| pipeline.is_built())
        {
            self.evicted_pipelines.pop_front();
        }
        while let Some((tick, pipeline)) = self.retired_compute_pipelines.front()
            && scheduler.is_free(*tick)
            && pipeline.is_build_task_done()
        {
            self.retired_compute_pipelines.pop_front();
        }
        const EVICT_CHECK_FRAMES: u64 = 600;
        if allow_evict && self.frame_count.is_multiple_of(EVICT_CHECK_FRAMES) {
            self.evict_unused_pipelines(scheduler.current_tick());
            if self.shared.fragment_library_workers.is_some() {
                self.shared.graphics_libraries.prune_unused();
            }
        }
        const PREBUILD_CHECK_FRAMES: u64 = 60;
        if let Some(load_begin) = self.prebuild_load_begin
            && let Some(prebuild) = &self.scheduled_prebuild
            && self.frame_count.is_multiple_of(PREBUILD_CHECK_FRAMES)
        {
            let graphics_outcome = prebuild.finished();
            let compute_outcome =
                self.scheduled_compute_prebuild.as_ref().and_then(ScheduledPrebuild::finished);
            if let Some(graphics) = graphics_outcome
                && (self.scheduled_compute_prebuild.is_none() || compute_outcome.is_some())
            {
                let has_compute = compute_outcome.is_some();
                let compute = compute_outcome.unwrap_or_default();
                log_info!(
                    "Background prebuild done {:.1} s after the boot load began: graphics {} built, \
                     {} failed, {} taken unfinished, {} unclaimed (driver: {}); compute {} built, \
                     {} failed, {} taken unfinished, {} unclaimed (driver: {})",
                    load_begin.elapsed().as_secs_f64(),
                    graphics.built,
                    graphics.failed,
                    graphics.taken_unfinished,
                    graphics.unclaimed,
                    graphics.driver_builds.summary(),
                    compute.built,
                    compute.failed,
                    compute.taken_unfinished,
                    compute.unclaimed,
                    if has_compute { compute.driver_builds.summary() } else { "none".to_owned() }
                );
                self.prebuild_load_begin = None;
            }
        }
    }

    fn evict_unused_pipelines(&mut self, tick: u64) {
        // Building a pipeline again on MoltenVK means a Metal compile mid-game, far dearer than the
        // rebuild cost below, so none are evicted there.
        if self.shared.device.is_molten_vk() || self.frame_count <= EVICT_AFTER_FRAMES {
            return;
        }
        // An evicted pipeline used again is translated again on the GPU thread (~8.5 ms) and built
        // from the driver's pipeline cache (2-3 ms on NVIDIA, a full compile on some AMD drivers), and
        // a place visited again after a few minutes needs hundreds of them at once (OoT: 8,158
        // rebuilt in 80 min, multi-second freezes). So they go only past the kept limit, least
        // recently used first; a prebuilt one no draw has used counts as used at boot.
        let cutoff = self.frame_count - EVICT_AFTER_FRAMES;
        let current = self.current_pipeline.map(<*mut GraphicsPipeline>::cast_const);
        let unlent_specs = &self.unlent_graphics_specs;
        let last_use_of = |pipeline: &GraphicsPipeline| -> u64 {
            let unlent_use =
                unlent_specs.get(&(std::ptr::from_ref(pipeline) as usize)).map_or(0, |&(_, f)| f);
            pipeline.last_use().max(unlent_use)
        };
        let unused = |pipeline: &GraphicsPipeline| {
            Some(std::ptr::from_ref(pipeline)) != current
                && pipeline.is_built()
                && last_use_of(pipeline) < cutoff
        };
        let mut evict = Vec::new();
        let kept = kept_pipelines();
        if kept != 0 {
            let built = self
                .graphics_cache
                .values()
                .filter(|pipeline| pipeline.as_ref().is_some_and(|pipeline| pipeline.is_built()))
                .count();
            if built <= kept {
                return;
            }
            let mut keys = Vec::new();
            let mut last_uses = Vec::new();
            for (key, pipeline) in &self.graphics_cache {
                if let Some(pipeline) = pipeline
                    && unused(pipeline)
                {
                    keys.push(*key);
                    let last_use = last_use_of(pipeline);
                    last_uses.push(if pipeline.was_used() || last_use != 0 { last_use } else { 0 });
                }
            }
            for index in pipelines_to_evict(&last_uses, built, kept) {
                evict.push(keys[index]);
            }
        } else if !settings::BUILD_ALL_CACHED_SHADERS {
            let mut kept_prebuilt = 0;
            for (key, pipeline) in &self.graphics_cache {
                let Some(pipeline) = pipeline.as_ref().filter(|pipeline| unused(pipeline)) else {
                    continue;
                };
                if !pipeline.was_used()
                    && last_use_of(pipeline) == 0
                    && kept_prebuilt < MAX_UNUSED_PREBUILT_PIPELINES
                {
                    kept_prebuilt += 1;
                    continue;
                }
                evict.push(*key);
            }
        }
        if evict.is_empty() {
            return;
        }
        for key in &evict {
            let Some(Some(mut pipeline)) = self.graphics_cache.remove(key) else {
                continue;
            };
            self.unlent_graphics_by_key.remove(key);
            let ptr_key = std::ptr::from_ref(&*pipeline) as usize;
            self.unlent_graphics_specs.remove(&ptr_key);
            self.unlent_graphics_caches.remove(&ptr_key);
            if self.last_unlent_graphics.as_ref().is_some_and(|(p, _, _)| (*p as usize) == ptr_key)
            {
                self.last_unlent_graphics = None;
                self.last_unlent_key = None;
            }
            let hash = key.hash_value();
            if self.used_this_session.remove(&std::ptr::from_ref(&*pipeline)) {
                self.used_and_evicted.insert(hash);
            }
            self.evicted_hashes.insert(hash);
            self.evicted_pointer_slots.remember(hash, pipeline.mapped_pointers());
            let kept = pipeline.take_kept_stages();
            let bytes = kept.bytes();
            self.kept_stages.add(*key, kept, bytes);
            self.evicted_pipelines.push_back((tick, Some(pipeline)));
        }
        for pipeline in self.graphics_cache.values_mut().flatten() {
            pipeline.clear_transitions();
        }
        log_info!(
            "Evicted {} graphics pipelines unused for {EVICT_AFTER_FRAMES} frames, {} left; {} \
             evicted ones kept for a rebuild ({} KiB), {} rebuilt from them and {} translated again \
             since the last",
            evict.len(),
            self.graphics_cache.len(),
            self.kept_stages.size(),
            self.kept_stages.bytes() >> 10,
            self.rebuilt_from_kept,
            self.translated_again
        );
        self.rebuilt_from_kept = 0;
        self.translated_again = 0;
    }

    fn native_mode() -> NativePendingMode {
        // NX2EMU_ASYNC_DISCARD=1: skip native work whose pipeline is still building instead of
        // waiting for it (experimental; the draw may be missing for a frame or more).
        // Reads it once and logs when it is on.
        static DISCARD_NATIVE: LazyLock<bool> = LazyLock::new(|| {
            let enabled =
                std::env::var("NX2EMU_ASYNC_DISCARD").is_ok_and(|value| value.starts_with('1'));
            if enabled {
                log_info!("NX2EMU_ASYNC_DISCARD: native draws skip unbuilt pipelines");
            }
            enabled
        });
        // The environment variable wins over the setting.
        if *DISCARD_NATIVE { NativePendingMode::Skip } else { settings::NATIVE_ASYNC_DRAWS }
    }

    fn log_bounded_waits(&mut self) {
        let window = *self.bounded_waits_window.get_or_insert_with(Instant::now);
        if window.elapsed() <= Duration::from_secs(10) {
            return;
        }
        log_info!(
            "Bounded pipeline wait: {:.1} ms spent in the last 10 s (budget {} ms per frame)",
            self.native_wait_used_us as f64 / 1000.0,
            settings::NATIVE_PIPELINE_WAIT_MS
        );
        self.native_wait_used_us = 0;
        self.bounded_waits_window = Some(Instant::now());
    }

    /// Whether a mesh draw whose pipeline is not built is skipped (skip_unbuilt_mesh_draws)
    fn skip_pending_mesh_draw(&self, maxwell3d: &Maxwell3D) -> bool {
        self.use_asynchronous_shaders
            && settings::SKIP_UNBUILT_MESH_DRAWS
            && maxwell3d.regs.is_mesh_enabled()
    }

    /// What the current draw does while its pipeline is not built, or not translated (`None`)
    fn evaluate_pending_draw_action(
        &self,
        caches: &mut LookupCaches<'_>,
        maxwell3d: &Maxwell3D,
        pipeline: Option<&GraphicsPipeline>,
    ) -> NativeDrawAction {
        if !self.use_asynchronous_shaders {
            return NativeDrawAction::Wait;
        }
        if self.skip_pending_mesh_draw(maxwell3d) {
            return NativeDrawAction::Skip;
        }
        let mode = Self::native_mode();
        let regs = &maxwell3d.regs;
        let writes_color = |rt_index: u32| {
            let color_mask = if regs.color_mask_common != 0 { 0 } else { rt_index as usize };
            regs.rt.get(rt_index as usize).is_some_and(|rt| {
                rt.format != RenderTargetFormat::NONE && regs.color_mask[color_mask].raw != 0
            })
        };
        let rt_count = regs.rt_control.count().min(regs.rt.len() as u32);
        let writes_any_color = (0..rt_count).any(|i| writes_color(regs.rt_control.map(i as usize)));
        if regs.is_mesh_enabled() && mode != NativePendingMode::Wait {
            match pipeline {
                None => {
                    if !self.shared.device.is_ext_mesh_shader_supported() {
                        return NativeDrawAction::Wait;
                    }
                }
                Some(pipeline) => {
                    let emulated_mesh = pipeline.is_emulated_mesh();
                    let writes_storage = pipeline.writes_storage();
                    // Visible scene meshes and depth-writing shadow/prepass meshes follow the
                    // same skip policy as vertex draws; pure occlusion probes write neither color
                    // nor depth and continue waiting.
                    let counts_samples = regs.zpass_pixel_count_enable != 0
                        && !writes_any_color
                        && regs.depth_write_enabled == 0;
                    if !native_mesh_allows_skip(emulated_mesh, writes_storage, counts_samples) {
                        static LOGGED: AtomicU32 = AtomicU32::new(0);
                        if !emulated_mesh && LOGGED.fetch_add(1, Ordering::Relaxed) < 16 {
                            log_info!(
                                "Mesh pipeline {:016x} is still building and {}: its draw waits",
                                pipeline.key().hash_value(),
                                if writes_storage {
                                    "writes storage"
                                } else {
                                    "the Z-pass counter is on"
                                }
                            );
                        }
                        return NativeDrawAction::Wait;
                    }
                }
            }
        }
        // A native draw counts as depth-tested only when every render target it writes color into
        // (or its depth target for a depth-only shadow/prepass draw) was first written in an
        // earlier frame, which the title redraws every frame.
        let has_target_history = if writes_any_color {
            color_writes_have_history(
                rt_count,
                |index| regs.rt_control.map(index as usize),
                writes_color,
                |rt_index| caches.color_target_written_before_this_frame(maxwell3d, rt_index),
            )
        } else {
            regs.depth_write_enabled != 0
                && caches.depth_target_written_before_this_frame(maxwell3d)
        };
        let depth_tested = mode != NativePendingMode::Wait
            && regs.zeta_enable != 0
            && regs.depth_test_enable != 0
            && has_target_history;
        // Native draws are judged by the heuristic only when a mode other than Wait is chosen.
        let element_count = maxwell3d.draw_manager.draw_state.draw_element_count;
        let can_discard = can_discard_pending_draw(
            true,
            depth_tested,
            element_count,
            element_count,
            mode != NativePendingMode::Wait,
        );
        decide_native_pending(mode, can_discard, self.native_wait_budget_us)
    }

    /// Returns `pipeline` when it is built or the current draw must wait for it, and None when the
    /// draw may be skipped while it builds. Each None returned for an unbuilt pipeline is counted
    /// for the log.
    fn built_pipeline(
        &mut self,
        caches: &mut LookupCaches<'_>,
        maxwell3d: &Maxwell3D,
        pointer: *mut GraphicsPipeline,
    ) -> Option<*mut GraphicsPipeline> {
        let key = self.graphics_key;
        // SAFETY: a pipeline in a box of graphics_cache, which nothing here takes out
        let pipeline = unsafe { &*pointer };
        if pipeline.is_built() || !self.use_asynchronous_shaders {
            self.register_unlent_graphics(key, pointer);
            return Some(pointer);
        }
        match self.evaluate_pending_draw_action(caches, maxwell3d, Some(pipeline)) {
            NativeDrawAction::Wait => {
                self.register_unlent_graphics(key, pointer);
                return Some(pointer);
            }
            NativeDrawAction::Skip => {}
            NativeDrawAction::WaitTimed => {
                if !pipeline.wait_timed_out() {
                    let built = wait_within_capped_budget(
                        &mut self.native_wait_budget_us,
                        &mut self.native_wait_used_us,
                        MAX_SINGLE_PIPELINE_WAIT_US,
                        |timeout| pipeline.wait_built(timeout),
                    );
                    self.log_bounded_waits();
                    if built {
                        self.register_unlent_graphics(key, pointer);
                        return Some(pointer);
                    }
                    pipeline.mark_wait_timed_out();
                }
            }
        }
        log_skipped_pipeline_lookup(maxwell3d.regs.is_mesh_enabled());
        None
    }

    /// Whether the dispatch of a pipeline that isn't built yet is skipped instead of waiting for it:
    /// as native_async_draws decides for draws, when `outputs_hold_gpu_data`: every output holds
    /// data an earlier dispatch wrote.
    pub fn skip_unbuilt_dispatch(
        &mut self,
        pipeline: &mut ComputePipeline,
        outputs_hold_gpu_data: bool,
    ) -> bool {
        if !self.use_asynchronous_shaders {
            return false;
        }
        let mode = Self::native_mode();
        match decide_native_pending(mode, outputs_hold_gpu_data, self.native_wait_budget_us) {
            NativeDrawAction::Wait => {
                if mode != NativePendingMode::Wait && pipeline.first_wait_for_build() {
                    log_info!(
                        "Compute pipeline {:016x} is still building: its dispatch waits, its \
                         outputs hold no earlier shader results",
                        pipeline.shader_hash()
                    );
                }
                return false;
            }
            NativeDrawAction::WaitTimed => {
                if !pipeline.wait_timed_out() {
                    let built = wait_within_capped_budget(
                        &mut self.native_wait_budget_us,
                        &mut self.native_wait_used_us,
                        MAX_SINGLE_PIPELINE_WAIT_US,
                        |timeout| pipeline.wait_built(timeout),
                    );
                    self.log_bounded_waits();
                    if built {
                        return false;
                    }
                    pipeline.mark_wait_timed_out();
                }
            }
            NativeDrawAction::Skip => {}
        }
        static SKIPPED: AtomicU64 = AtomicU64::new(0);
        if SKIPPED.fetch_add(1, Ordering::Relaxed) & 255 == 0 {
            log_info!(
                "Async shaders: {} compute dispatches skipped for unbuilt pipelines",
                SKIPPED.load(Ordering::Relaxed)
            );
        }
        true
    }

    /// Builds the current key's pipeline from the stages kept when it was evicted
    fn rebuild_graphics_pipeline(&self, kept: KeptGraphicsStages) -> Box<GraphicsPipeline> {
        let bytes = kept.bytes();
        let KeptGraphicsStages { spirv, infos, mesh_emulation, mapped_pointers } = kept;
        let info_refs = std::array::from_fn(|stage| infos[stage].as_deref());
        let emit: EmitStages = Box::new(move || {
            Ok(spirv.map(|bytes| {
                let words = bytes.chunks_exact(4);
                words.map(|word| u32::from_le_bytes([word[0], word[1], word[2], word[3]])).collect()
            }))
        });
        let shared = &self.shared;
        let caches = shared.driver_caches();
        let libraries =
            shared.fragment_library_workers.is_some().then_some(&shared.graphics_libraries);
        let mut pipeline = GraphicsPipeline::new(
            &shared.device,
            &caches.vulkan_pipeline_cache,
            caches.pipeline_binaries.as_ref(),
            Some(&shared.shader_notify),
            &shared.layouts,
            shared.descriptor_buffer_ring,
            shared.bindless.as_ref(),
            &shared.build_queue(true, bytes),
            shared.fragment_library_workers.as_ref(),
            libraries,
            None,
            &shared.render_pass_cache,
            &self.graphics_key,
            Default::default(),
            &info_refs,
            Some(emit),
            mesh_emulation,
        )
        .expect("a graphics pipeline from kept stages");
        pipeline.set_mapped_pointers(mapped_pointers);
        Box::new(pipeline)
    }
}

/// Program slots of the key
const GEOMETRY_PROGRAM: usize = 4;
const PIXEL_PROGRAM: usize = 5;

/// How create_graphics_pipeline runs, C++'s parameters after the statistics
#[derive(Default)]
struct GraphicsBuild<'a> {
    build_in_parallel: bool,
    /// Whether the pipeline's job may emit the SPIR-V. C++ gives pools for it.
    emit_on_worker: bool,
    /// Has the stages translated at once on workers, and their times
    parallel: Option<&'a mut ParallelTranslation>,
    /// Set instead of reporting a shader that doesn't translate
    retryable_failure: Option<&'a mut bool>,
    /// `t_dropped_unmapped_pointer_word`, a variable of the thread in C++
    dropped_unmapped_pointer_word: Option<&'a mut bool>,
}

/// Translates a stage, with what it read when that is kept for the stage cache
fn translate_stage_direct(
    env: &mut (dyn Environment + Send),
    record: bool,
    host_info: &HostTranslateInfo,
) -> ShaderResult<(Program, Option<Vec<Read>>)> {
    if !record {
        return Ok((translate_program(env, host_info)?, None));
    }
    let mut recorder = Recorder::new(env);
    let program = translate_program(&mut recorder, host_info)?;
    Ok((program, Some(recorder.take_reads())))
}

/// The environment of a stage that translates on a worker, recorded or not
enum StageSource<'a> {
    Direct(&'a mut (dyn Environment + Send)),
    Recorded(Recorder<'a>),
}

impl StageSource<'_> {
    fn env(&mut self) -> &mut (dyn Environment + Send) {
        match self {
            Self::Direct(env) => &mut **env,
            Self::Recorded(recorder) => recorder,
        }
    }
}

impl Shared {
    /// None when the pipeline can't be made, which is in the log or, with `retryable_failure`, in
    /// that flag. The errors are those that the C++ function throws: a detached environment asks for the
    /// GPU thread, or the driver failed.
    fn create_graphics_pipeline(
        self: &Arc<Self>,
        key: &GraphicsPipelineCacheKey,
        envs: &mut [&mut (dyn Environment + Send)],
        statistics: Option<&Arc<PipelineStatistics>>,
        mut how: GraphicsBuild<'_>,
    ) -> ShaderResult<Option<Box<GraphicsPipeline>>> {
        let retryable_failure = how.retryable_failure.take();
        let error = match self.build_graphics_pipeline(key, envs, statistics, how) {
            Err(error) if error.is_shader_exception() => error,
            result => return result,
        };
        if matches!(error, ShaderError::MissingRecordedValue { .. }) {
            // A cache record's missing value, not a program to dump. An incomplete record is removed by
            // the load (translate_cached_graphics); one made where translation reads other values stays
            // for that host and fails again at each boot here, so it is reported.
            if error.conclusive_for(self.host_info.environment_read_properties()) {
                log_debug!("Pipeline record {:016x}: {error}", key.hash_value());
            } else {
                log_warning!(
                    "Pipeline record {:016x}, made where translation reads other values, lacks one \
                     this host reads ({error}); kept, and translated when the game draws it",
                    key.hash_value()
                );
            }
            return Ok(None);
        }
        if let Some(retryable_failure) = retryable_failure {
            *retryable_failure = true;
            return Ok(None);
        }
        log_error!("{error}");
        Ok(None)
    }

    /// The `try` block of CreateGraphicsPipeline
    fn build_graphics_pipeline(
        self: &Arc<Self>,
        key: &GraphicsPipelineCacheKey,
        envs: &mut [&mut (dyn Environment + Send)],
        statistics: Option<&Arc<PipelineStatistics>>,
        how: GraphicsBuild<'_>,
    ) -> ShaderResult<Option<Box<GraphicsPipeline>>> {
        let GraphicsBuild {
            build_in_parallel,
            emit_on_worker,
            parallel,
            retryable_failure: _,
            mut dropped_unmapped_pointer_word,
        } = how;
        let (device, host_info, stage_cache) = (&self.device, &self.host_info, &self.stage_cache);
        let hash = key.hash_value();
        log_debug!("{hash:#016x}");
        let checks_broken_patterns = device.get_driver_id() != vk::DriverId::NVIDIA_PROPRIETARY;
        let is_broken = |program: &Program, index: usize| {
            let broken = checks_broken_patterns && has_broken_pattern(program);
            if broken {
                log_warning!(
                    "0x{:016x}: Skipping shader with known issues",
                    key.unique_hashes[index]
                );
            }
            broken
        };
        // Native stages translated and emitted before for other pipelines (StageCache):
        // when every stage hits, the pipeline is built without translating or emitting; when only some
        // stages hit (e.g. a heavy fragment shader paired with a new vertex shader), cached stages
        // skip translation and reuse SPIR-V whenever their runtime info and incoming bindings match.
        let uses_vertex_a = key.unique_hashes[0] != 0;
        let uses_vertex_b = key.unique_hashes[1] != 0;
        let first_program = usize::from(uses_vertex_a && uses_vertex_b);
        let mut programs: [Program; MAX_SHADER_PROGRAM] = Default::default();
        // `stage_envs`, as places in `envs`
        let mut stage_envs = [usize::MAX; MAX_SHADER_PROGRAM];
        let mut signatures: [Vec<u8>; MAX_SHADER_PROGRAM] = Default::default();
        let mut found: [Option<Arc<StageTranslationEntry>>; MAX_SHADER_PROGRAM] =
            Default::default();
        let mut all_found = !uses_vertex_a;
        let mut stage_env = 0;
        for index in 0..MAX_SHADER_PROGRAM {
            if key.unique_hashes[index] == 0 {
                continue;
            }
            stage_envs[index] = stage_env;
            let env = &mut *envs[stage_env];
            stage_env += 1;
            if uses_vertex_a {
                continue;
            }
            let mesh_stage = matches!(env.shader_stage(), Stage::Task | Stage::Mesh);
            if !env.is_native_program()
                || index == GEOMETRY_PROGRAM
                || (mesh_stage && !device.is_ext_mesh_shader_supported())
            {
                all_found = false;
                continue;
            }
            signatures[index] = StageCache::signature(env, key.unique_hashes[index], index)?;
            // A layer emulation source is needed with its IR (generate_geometry_passthrough).
            found[index] = stage_cache
                .find(&signatures[index], env)
                .filter(|found| !found.program.info.requires_layer_emulation);
            if found[index].is_none() {
                all_found = false;
            }
        }
        // Check full-pipeline reuse when every active stage has a cached translation.
        let mut reused: [Option<Arc<Emitted>>; MAX_SHADER_PROGRAM] = Default::default();
        let mut reuse_all = all_found;
        if reuse_all {
            for (program, found) in programs.iter_mut().zip(&found) {
                if let Some(found) = found {
                    *program = found.program.clone();
                }
            }
            let found_stages: Vec<&Program> =
                found.iter().flatten().map(|found| &found.program).collect();
            let found_has_texel_buffers = self.profile.bindless_bda
                && found_stages.iter().any(|program| {
                    !program.info.texture_buffer_descriptors.is_empty()
                        || !program.info.image_buffer_descriptors.is_empty()
                });
            reuse_all = !found_has_texel_buffers && pipeline_textures_fit(&found_stages, host_info);
            let mut previous: Option<usize> = None;
            let mut bindings = Bindings::default();
            for index in 0..MAX_SHADER_PROGRAM {
                let Some(found) = found[index].as_ref().filter(|_| reuse_all) else {
                    continue;
                };
                let runtime_info = make_runtime_info(
                    &programs,
                    key,
                    &programs[index],
                    previous.map(|previous| &programs[previous]),
                    device,
                );
                reused[index] = stage_cache.find_emitted(found, &runtime_info, &bindings, false);
                reuse_all = reused[index].is_some();
                if let Some(emitted) = &reused[index] {
                    programs[index] = emitted.program.clone();
                    bindings = emitted.bindings_out;
                    previous = Some(index);
                }
            }
            if !reuse_all {
                reused = Default::default();
            }
        }
        let from_cache = reuse_all;
        let mut recorded: [Option<Arc<StageTranslationEntry>>; MAX_SHADER_PROGRAM] =
            Default::default();
        // Which stages a recorder listens to. The recorder itself lives only while its stage translates.
        let records: [bool; MAX_SHADER_PROGRAM] = std::array::from_fn(|index| {
            !from_cache && !signatures[index].is_empty() && found[index].is_none()
        });
        let record_translation = |index: usize, reads: Vec<Read>, program: &Program| {
            Arc::new(StageTranslationEntry {
                signature: signatures[index].clone(),
                reads,
                program: StageCache::summary(program),
                ..StageTranslationEntry::default()
            })
        };

        let mut translated: [Option<ShaderResult<(Program, Option<Vec<Read>>)>>;
            MAX_SHADER_PROGRAM] = Default::default();
        if let Some(parallel) = parallel
            && !from_cache
        {
            let mut sources: Vec<(usize, StageSource<'_>)> = Vec::with_capacity(envs.len());
            for (position, env) in envs.iter_mut().enumerate() {
                let index = stage_envs.iter().position(|at| *at == position);
                let index = index.expect("an environment for each program of the key");
                if found[index].is_some() {
                    continue;
                }
                if index == GEOMETRY_PROGRAM
                    && !device.is_geometry_shader_supported()
                    && env.is_native_program()
                {
                    continue; // The pipeline is skipped below before this stage is needed
                }
                let env: &mut (dyn Environment + Send) = &mut **env;
                let source = if records[index] {
                    StageSource::Recorded(Recorder::new(env))
                } else {
                    StageSource::Direct(env)
                };
                sources.push((index, source));
            }
            if sources.len() >= 2 {
                let begin = Instant::now();
                let mut translations: Vec<_> = sources
                    .iter_mut()
                    .map(|(_, source)| StageTranslation::new(source.env()))
                    .collect();
                translate_stages(&self.shader_jobs, &mut translations, host_info);
                parallel.wait += begin.elapsed();
                parallel.stages += translations.iter().map(|stage| stage.time).sum::<Duration>();
                parallel.count = translations.len();
                let results: Vec<_> = translations.iter_mut().map(StageTranslation::take).collect();
                drop(translations);
                for ((index, mut source), result) in sources.into_iter().zip(results) {
                    let reads = match &mut source {
                        StageSource::Direct(_) => None,
                        StageSource::Recorded(recorder) => Some(recorder.take_reads()),
                    };
                    translated[index] = Some(result.map(|program| (program, reads)));
                }
            }
        }

        // Layer passthrough generation for devices without VK_EXT_shader_viewport_index_layer
        let mut layer_source_program: Option<usize> = None;
        let mut mesh_unsupported = false;

        for index in 0..MAX_SHADER_PROGRAM {
            if key.unique_hashes[index] == 0 {
                if index == GEOMETRY_PROGRAM
                    && let Some(source) = layer_source_program
                {
                    let topology = maxwell_to_output_topology(key.state.topology());
                    programs[index] =
                        generate_geometry_passthrough(host_info, &programs[source], topology)?;
                }
                continue;
            }
            let env = &mut *envs[stage_envs[index]];
            if index == GEOMETRY_PROGRAM
                && !device.is_geometry_shader_supported()
                && env.is_native_program()
            {
                // A native (Switch 2) geometry program on a device without geometry shaders: the
                // pipeline cannot run it, so its draws are skipped.
                static LOGGED: AtomicBool = AtomicBool::new(false);
                if !LOGGED.swap(true, Ordering::Relaxed) {
                    log_warning!(
                        "Skipping native geometry shader pipelines: the device has no geometry \
                         shaders"
                    );
                }
                return Ok(None);
            }
            // Without VK_EXT_mesh_shader the driver cannot build a task/mesh pipeline; the draw is
            // skipped (see the pipeline check in the rasterizer). The stages are still translated
            // so the skipped pipeline's needs can be reported below.
            if matches!(env.shader_stage(), Stage::Task | Stage::Mesh)
                && !device.is_ext_mesh_shader_supported()
            {
                static LOGGED: AtomicBool = AtomicBool::new(false);
                if !LOGGED.swap(true, Ordering::Relaxed) {
                    log_warning!(
                        "{} has no VK_EXT_mesh_shader: pipelines with task/mesh shaders are \
                         skipped, so the geometry they draw (such as foliage and props) will be \
                         missing",
                        device.get_model_name()
                    );
                }
                mesh_unsupported = true;
            }

            if from_cache {
                // programs[index] is already the stage's emitted summary
            } else if let Some(found) = &found[index] {
                programs[index] = found.program.clone();
            } else {
                let (mut program, reads) = match translated[index].take() {
                    Some(result) => result?,
                    None => translate_stage_direct(env, records[index], host_info)?,
                };
                programs[index] = if uses_vertex_a && index == 1 {
                    // VertexB path when VertexA is present.
                    merge_dual_vertex_programs(&mut programs[0], &mut program, env, host_info)?
                } else {
                    program
                };
                if let Some(reads) = reads {
                    recorded[index] = Some(record_translation(index, reads, &programs[index]));
                }
            }

            if is_broken(&programs[index], index) {
                return Ok(None);
            }
            if programs[index].info.requires_layer_emulation {
                layer_source_program = Some(index);
            }
        }
        let is_stage = |index: usize| {
            key.unique_hashes[index] != 0
                || (index == GEOMETRY_PROGRAM && layer_source_program.is_some())
        };
        if !from_cache {
            // Fit the set before mesh fallback chooses its auxiliary buffer bindings: cutting arrays
            // can merge descriptors, so both their element counts and their binding counts can change.
            let stages =
                |programs: &[Program; MAX_SHADER_PROGRAM],
                 limit: &dyn Fn(&[&Program]) -> ShaderResult<bool>| {
                    let stages: Vec<&Program> = (first_program..MAX_SHADER_PROGRAM)
                        .filter(|index| is_stage(*index))
                        .map(|index| &programs[index])
                        .collect();
                    limit(&stages)
                };
            let textures_fit =
                stages(&programs, &|stages| Ok(pipeline_textures_fit(stages, host_info)))?;
            let has_texel_buffers = self.profile.bindless_bda
                && (first_program..MAX_SHADER_PROGRAM).any(|index| {
                    is_stage(index)
                        && (!programs[index].info.texture_buffer_descriptors.is_empty()
                            || !programs[index].info.image_buffer_descriptors.is_empty())
                });
            if !textures_fit
                || layer_source_program.is_some()
                || mesh_unsupported
                || has_texel_buffers
            {
                // Translate any stage skipped via StageCache so array capping / emulation /
                // non-bindless fallback has full IR, and avoid polluting StageCache with
                // pipeline-specifically capped or non-bindless stages.
                for index in 0..MAX_SHADER_PROGRAM {
                    if found[index].take().is_some() {
                        let env = &mut *envs[stage_envs[index]];
                        programs[index] = translate_stage_direct(env, false, host_info)?.0;
                        if is_broken(&programs[index], index) {
                            return Ok(None);
                        }
                    }
                    recorded[index] = None;
                }
            }
            if !textures_fit {
                let mut active: Vec<&mut Program> = programs
                    .iter_mut()
                    .enumerate()
                    .filter(|&(index, _)| index >= first_program && is_stage(index))
                    .map(|(_, prog)| prog)
                    .collect();
                limit_pipeline_sampled_texture_arrays(&mut active, host_info)?;
            }
        }
        // Mesh emulation without VK_EXT_mesh_shader (prototype): a mesh program, after an optional
        // task program, before a pixel program only.
        let mut mesh_emulation = None;
        if mesh_unsupported {
            report_unsupported_mesh_pipeline(key, &programs);
            mesh_emulation = self.set_up_mesh_emulation(
                key,
                hash,
                &mut programs,
                layer_source_program.is_some(),
            )?;
            if mesh_emulation.is_none() {
                return Ok(None);
            }
        }
        let has_texel_buffers = (first_program..MAX_SHADER_PROGRAM).any(|index| {
            is_stage(index)
                && (!programs[index].info.texture_buffer_descriptors.is_empty()
                    || !programs[index].info.image_buffer_descriptors.is_empty())
        });
        let legacy_fallback =
            self.profile.bindless_bda && (mesh_emulation.is_some() || has_texel_buffers);
        let pipeline_profile =
            if legacy_fallback { self.legacy_profile(device) } else { self.profile.clone() };
        if !self.tessellation_fits_device(key, &programs) {
            return Ok(None);
        }
        // Each stage stays within the limit on its own; together they share one descriptor set.
        let set_limit = host_info.max_descriptor_set_storage_buffers as usize;
        if set_limit != 0 {
            let storage_buffers: usize = (first_program..MAX_SHADER_PROGRAM)
                .filter(|index| key.unique_hashes[*index] != 0)
                .map(|index| {
                    num_descriptors(&programs[index].info.storage_buffers_descriptors) as usize
                })
                .sum();
            // The fallback binds its output buffer (and, for task draws, payload,
            // offsets and indirect arguments) into the same descriptor set.
            let auxiliary_buffers =
                mesh_emulation.as_ref().map_or(0, |mesh| if mesh.has_task { 4 } else { 1 });
            if !fits_storage_buffer_set_limit(storage_buffers, auxiliary_buffers, set_limit) {
                return Err(ShaderError::NotImplemented(format!(
                    "Binding {} storage buffers ({auxiliary_buffers} for mesh fallback) to a \
                     descriptor set limited to {set_limit}",
                    storage_buffers + auxiliary_buffers
                )));
            }
        }
        let has_partial_found = !from_cache && found.iter().any(Option::is_some);
        let mut deferred_ir_bytes = 0;
        let mut ir_reservation = None;
        if emit_on_worker && !from_cache && !has_partial_found {
            deferred_ir_bytes = ir_bytes(&programs);
            ir_reservation = self.queued_ir.try_reserve(deferred_ir_bytes);
        }
        let defer_emission = ir_reservation.is_some();
        let mut stage_spirv: [Vec<u32>; MAX_SHADER_STAGE] = Default::default();
        let mut deferred_runtime_infos: [Option<RuntimeInfo>; MAX_SHADER_STAGE] =
            Default::default();
        let mut deferred_translations: [Option<Arc<StageTranslationEntry>>; MAX_SHADER_STAGE] =
            Default::default();
        let mut partial_reused_stages = 0;

        let mut previous_stage: Option<usize> = None;
        let mut binding = Bindings::default();
        for index in first_program..MAX_SHADER_PROGRAM {
            if !is_stage(index) {
                continue;
            }
            // `UNIMPLEMENTED_IF(index == 0)`: a VertexA program alone has no stage of the pipeline.
            let Some(stage_index) = index.checked_sub(1) else {
                return Err(ShaderError::NotImplemented("A VertexA program alone".to_owned()));
            };
            if let Some(dropped) = dropped_unmapped_pointer_word.as_deref_mut()
                && programs[index].info.binds_unmapped_pointer_word
            {
                *dropped = true;
                return Ok(None);
            }
            if let Some(emitted) = &reused[index] {
                binding = emitted.bindings_out;
                stage_spirv[stage_index] = emitted.spirv.clone();
                previous_stage = Some(index);
                continue;
            }

            if programs[index].is_geometry_passthrough
                && let Some(prev) = previous_stage
                && !host_info.support_geometry_shader_passthrough
            {
                // Emulated passthrough: only the previous stage's outputs can pass through. Copying all
                // 32 generics exceeds AMD's 128 output components, and amdvlk fail-fasts instead of
                // returning an error. The previous stage's legacy outputs are generics by now, so the
                // ones they were mapped to are kept.
                let prev_stores = programs[prev].info.stores.clone();
                trim_geometry_passthrough(&mut programs[index], &prev_stores)?;
            }
            let mut runtime_info = make_runtime_info(
                &programs,
                key,
                &programs[index],
                previous_stage.map(|previous| &programs[previous]),
                device,
            );
            if let Some(found) = &found[index] {
                if let Some(cached) =
                    stage_cache.find_emitted(found, &runtime_info, &binding, false)
                {
                    programs[index] = cached.program.clone();
                    binding = cached.bindings_out;
                    stage_spirv[stage_index] = cached.spirv.clone();
                    partial_reused_stages += 1;
                    previous_stage = Some(index);
                    continue;
                }
                // Cached translation had no emitted SPIR-V for this (runtime_info, binding): translate
                // this stage on demand so its IR can be emitted and recorded for future pipelines.
                let env = &mut *envs[stage_envs[index]];
                let (program, reads) = translate_stage_direct(env, true, host_info)?;
                recorded[index] =
                    Some(record_translation(index, reads.unwrap_or_default(), &program));
                programs[index] = program;
                if let Some(dropped) = dropped_unmapped_pointer_word.as_deref_mut()
                    && programs[index].info.binds_unmapped_pointer_word
                {
                    *dropped = true;
                    return Ok(None);
                }
                if is_broken(&programs[index], index) {
                    return Ok(None);
                }
            }
            let stage = programs[index].stage;
            if let Some(mesh) = &mut mesh_emulation {
                if matches!(stage, Stage::Mesh | Stage::Task) {
                    runtime_info.mesh_as_compute = true;
                    runtime_info.mesh_output_binding = mesh.output_binding;
                    if mesh.has_task {
                        runtime_info.mesh_task_payload_binding = mesh.payload_binding;
                        runtime_info.mesh_task_offsets_binding = mesh.offsets_binding;
                        runtime_info.mesh_task_args_binding = mesh.args_binding;
                        runtime_info.mesh_task_payload_stride = mesh.payload_stride;
                    }
                    if stage == Stage::Mesh {
                        mesh.vertex_spirv = emit_mesh_emulation_vertex(
                            &pipeline_profile,
                            &programs[index].mesh,
                            mesh.output_binding,
                            if mesh.has_task { mesh.args_binding } else { !0 },
                            runtime_info.convert_depth_mode && !pipeline_profile.support_native_ndc,
                            runtime_info.fixed_state_point_size.unwrap_or(1.0),
                            mesh.primitive_id_location,
                        )?;
                    }
                }
                if stage == Stage::Fragment {
                    runtime_info.per_primitive_flat = true;
                    runtime_info.primitive_id_location = mesh.primitive_id_location;
                    runtime_info.mesh_primitive_id_base = mesh.primitive_id_base;
                }
            }
            convert_legacy_to_generic(&mut programs[index], &runtime_info);
            if index == GEOMETRY_PROGRAM {
                let (before, pixel) = programs.split_at_mut(PIXEL_PROGRAM);
                prune_unread_geometry_outputs(
                    &mut before[index],
                    &pixel[0],
                    key,
                    device.is_nv_geometry_shader_passthrough_supported(),
                );
            }
            if defer_emission {
                deferred_runtime_infos[stage_index] = Some(runtime_info);
                deferred_translations[stage_index] = recorded[index].take();
            } else {
                let begin = Instant::now();
                stage_spirv[stage_index] = self.emit_stage(
                    &pipeline_profile,
                    runtime_info,
                    &mut programs[index],
                    &mut binding,
                    if legacy_fallback { None } else { recorded[index].as_ref() },
                )?;
                if build_in_parallel {
                    add_runtime_spirv_time(0, begin);
                }
            }
            previous_stage = Some(index);
        }
        if from_cache {
            stage_cache.count_reused_pipeline(reused.iter().flatten().count());
        } else if partial_reused_stages > 0 {
            stage_cache.count_reused_stages(partial_reused_stages);
        }
        // Move each deferred stage's IR body directly into the worker closure so `emit_spirv_mut`
        // mutates uniquely owned IR in place without cloning, while `programs` keeps summary infos.
        let emit_stages = ir_reservation.map(|reservation| {
            let mut deferred_programs: [Option<Program>; MAX_SHADER_STAGE] =
                std::array::from_fn(|stage| {
                    deferred_runtime_infos[stage].is_some().then(|| {
                        let body = programs[stage + 1].body.take();
                        Program { body, ..StageCache::summary(&programs[stage + 1]) }
                    })
                });
            let shared = Arc::clone(self);
            let emit: EmitStages = Box::new(move || {
                let _reservation = reservation;
                let begin = Instant::now();
                let mut spirv: [Vec<u32>; MAX_SHADER_STAGE] = Default::default();
                let mut stage_binding = Bindings::default();
                let stages = deferred_runtime_infos.into_iter().zip(deferred_translations);
                for (stage, (runtime_info, translation)) in stages.enumerate() {
                    if let (Some(runtime_info), Some(program)) =
                        (runtime_info, deferred_programs[stage].as_mut())
                    {
                        spirv[stage] = shared.emit_stage(
                            &pipeline_profile,
                            runtime_info,
                            program,
                            &mut stage_binding,
                            if legacy_fallback { None } else { translation.as_ref() },
                        )?;
                    }
                }
                drop(deferred_programs);
                add_runtime_spirv_time(1, begin);
                Ok(spirv)
            });
            emit
        });
        let infos: [Option<&Info>; MAX_SHADER_STAGE] =
            std::array::from_fn(|stage| is_stage(stage + 1).then(|| &programs[stage + 1].info));
        let mapped_pointers: evicted_pointer_slots::Slots = std::array::from_fn(|index| {
            envs.get(stage_envs[index])
                .map_or_else(Vec::new, |env| env.mapped_storage_pointer_keys())
        });
        let caches = self.driver_caches();
        let mut pipeline = GraphicsPipeline::new(
            device,
            &caches.vulkan_pipeline_cache,
            caches.pipeline_binaries.as_ref(),
            Some(&self.shader_notify),
            &self.layouts,
            self.descriptor_buffer_ring,
            self.bindless.as_ref(),
            &self
                .build_queue(build_in_parallel, if defer_emission { deferred_ir_bytes } else { 0 }),
            self.fragment_library_workers.as_ref(),
            self.fragment_library_workers.is_some().then_some(&self.graphics_libraries),
            statistics,
            &self.render_pass_cache,
            key,
            stage_spirv,
            &infos,
            emit_stages,
            mesh_emulation,
        )?;
        pipeline.set_mapped_pointers(mapped_pointers);
        Ok(Some(Box::new(pipeline)))
    }

    /// Non-bindless profile used when a pipeline falls back to the legacy descriptor layout
    /// (texel buffers or mesh emulation) on a bindless-BDA device so SPIR-V and VkPipelineLayout
    /// always match.
    fn legacy_profile(&self, device: &Device) -> Profile {
        Profile {
            bindless_bda: false,
            separate_texture_arrays: uses_separate_texture_arrays(device),
            ..self.profile.clone()
        }
    }

    /// `EmitStageSpirv`, and the stage cache's record of what it gave
    fn emit_stage(
        &self,
        profile: &Profile,
        runtime_info: RuntimeInfo,
        program: &mut Program,
        binding: &mut Bindings,
        translation: Option<&Arc<StageTranslationEntry>>,
    ) -> ShaderResult<Vec<u32>> {
        let bindings_in = *binding;
        let mut spirv = emit_pipeline_shader(profile, &runtime_info, program, binding)?;
        // Avoid DontInline on Task/Mesh on NVIDIA proprietary drivers where non-inlined helper
        // calls in mesh/task stages can miscompile consecutive global loads.
        let skip_nvidia_mesh_inline_control = self.device.get_driver_id()
            == vk::DriverId::NVIDIA_PROPRIETARY
            && matches!(program.stage, Stage::Task | Stage::Mesh);
        if !skip_nvidia_mesh_inline_control {
            nx2_shader_recompiler::backend::spirv::mark_shared_functions_dont_inline(
                &mut spirv, 32, 2,
            );
        }
        if let Some(translation) = translation {
            let emitted = Emitted {
                runtime_info,
                bindings_in,
                spirv: spirv.clone(),
                program: StageCache::summary(program),
                bindings_out: *binding,
                separate_stage_bindings: false,
            };
            self.stage_cache.add(translation, Arc::new(emitted));
        }
        Ok(spirv)
    }

    /// The mesh emulation of a pipeline on a device without VK_EXT_mesh_shader. None when it can't
    /// be emulated: its draws are skipped.
    fn set_up_mesh_emulation(
        &self,
        key: &GraphicsPipelineCacheKey,
        hash: u64,
        programs: &mut [Program; MAX_SHADER_PROGRAM],
        has_layer_source: bool,
    ) -> ShaderResult<Option<MeshEmulationSetup>> {
        let host_info = &self.host_info;
        let has_task = key.unique_hashes[1] != 0 && programs[1].stage == Stage::Task;
        let mesh_index = (1..MAX_SHADER_PROGRAM)
            .find(|index| key.unique_hashes[*index] != 0 && programs[*index].stage == Stage::Mesh)
            .unwrap_or(0);
        let mesh = &programs[mesh_index].mesh;
        let is_emulated = |index: usize| index == mesh_index || (has_task && index == 1);
        // Points (0), lines (1) and triangles (4).
        let eligible = mesh_index != 0
            && (mesh_index == 1 || has_task)
            && !has_layer_source
            && matches!(mesh.topology, 0 | 1 | 4)
            && !mesh.vertex_lines.is_empty()
            && mesh.max_vertices != 0
            && mesh.max_primitives != 0
            && (1..MAX_SHADER_PROGRAM).all(|index| {
                is_emulated(index)
                    || key.unique_hashes[index] == 0
                    || programs[index].stage == Stage::Fragment
            });
        if !eligible {
            return Ok(None);
        }
        // Per-primitive outputs reach the pixel program flat through the vertex shader. A vertex
        // shader writes Layer and ViewportIndex only with VK_EXT_shader_viewport_index_layer, and
        // PrimitiveId goes through a generic location nothing else uses.
        let generic_bit =
            |attribute: Attribute| 1u32 << ((attribute.0 - Attribute::Generic0X.0) / 4);
        let mut vertex_generics = 0;
        for line in &mesh.vertex_lines {
            let attribute = Attribute(u64::from(*line));
            if attribute.is_generic() {
                vertex_generics |= generic_bit(attribute);
            }
        }
        let mut primitive_generics = 0;
        let mut writes_primitive_id = false;
        let mut primitive_reason = None;
        for line in &mesh.primitive_lines {
            let attribute = Attribute(u64::from(*line));
            if attribute.is_generic() {
                primitive_generics |= generic_bit(attribute);
            } else if attribute == Attribute::PrimitiveId {
                writes_primitive_id = true;
            } else if (attribute == Attribute::Layer || attribute == Attribute::ViewportIndex)
                && !self.profile.support_viewport_index_layer_non_geometry
            {
                primitive_reason =
                    Some("Layer or ViewportIndex without VK_EXT_shader_viewport_index_layer");
            }
        }
        if vertex_generics & primitive_generics != 0 {
            primitive_reason = Some("a generic written both per vertex and per primitive");
        }
        let reads_primitive_id = key.unique_hashes[PIXEL_PROGRAM] != 0
            && programs[PIXEL_PROGRAM].info.loads.get(Attribute::PrimitiveId);
        let mut primitive_id_location = !0;
        if writes_primitive_id && reads_primitive_id {
            let pixel = &programs[PIXEL_PROGRAM].info;
            let used = vertex_generics | primitive_generics;
            let free = (0..NUM_GENERICS).find(|index| {
                !pixel.loads.legacy() && used >> index & 1 == 0 && !pixel.loads.generic(*index)
            });
            match free {
                Some(index) => primitive_id_location = index as u32,
                None => primitive_reason = Some("no free generic location for PrimitiveId"),
            }
        }
        if let Some(reason) = primitive_reason {
            log_warning!("Mesh emulation skipped for pipeline {hash:016x}: {reason}");
            return Ok(None);
        }
        // Task and mesh share the compute stage, including the fallback's storage buffers.
        // Shrink their arrays before counting resources and assigning auxiliary bindings.
        let auxiliary_buffers = if has_task { 4 } else { 1 };
        if has_task {
            let (left, right) = programs.split_at_mut(mesh_index);
            let mut compute_programs = [&mut right[0], &mut left[1]];
            limit_shared_stage_sampled_texture_arrays(
                &mut compute_programs,
                host_info,
                auxiliary_buffers,
            )?;
        } else {
            let mut compute_programs = [&mut programs[mesh_index]];
            limit_shared_stage_sampled_texture_arrays(
                &mut compute_programs,
                host_info,
                auxiliary_buffers,
            )?;
        }
        // Descriptor arrays occupy one binding, just as in DefineTextures and the layout builder.
        let mut output_binding = 0;
        let mut compute_storage_buffers = auxiliary_buffers;
        let mut compute_sampled_images = 0;
        let mut compute_samplers = 0;
        let mut compute_resources = compute_storage_buffers;
        for index in 1..MAX_SHADER_PROGRAM {
            if key.unique_hashes[index] == 0 {
                continue;
            }
            let info = &programs[index].info;
            output_binding += info.constant_buffer_descriptors.len()
                + info.storage_buffers_descriptors.len()
                + info.texture_buffer_descriptors.len()
                + info.image_buffer_descriptors.len()
                + info.texture_descriptors.len()
                + info.image_descriptors.len();
            if is_emulated(index) {
                let storage_buffers = num_descriptors(&info.storage_buffers_descriptors);
                let textures = num_descriptors(&info.texture_descriptors);
                let sampled_images = num_descriptors(&info.texture_buffer_descriptors) + textures;
                compute_storage_buffers += storage_buffers;
                compute_sampled_images += sampled_images;
                compute_samplers += textures;
                compute_resources += num_descriptors(&info.constant_buffer_descriptors)
                    + storage_buffers
                    + sampled_images
                    + num_descriptors(&info.image_buffer_descriptors)
                    + num_descriptors(&info.image_descriptors);
            }
        }
        if compute_storage_buffers > self.device.get_max_per_stage_descriptor_storage_buffers()
            || compute_sampled_images > host_info.max_per_stage_descriptor_sampled_images
            || compute_samplers > host_info.max_per_stage_descriptor_samplers
            || compute_resources > host_info.max_per_stage_resources
        {
            log_warning!(
                "Mesh emulation skipped: {compute_storage_buffers} storage buffers, \
                 {compute_sampled_images} sampled images, {compute_samplers} samplers and \
                 {compute_resources} resources exceed the compute stage limits"
            );
            return Ok(None);
        }
        let mesh = &programs[mesh_index].mesh;
        let output_binding = output_binding as u32;
        let mut setup = MeshEmulationSetup {
            output_binding,
            primitive_id_location,
            primitive_id_base: !has_task && !writes_primitive_id && reads_primitive_id,
            block_words: mesh_emulation_block_words(mesh),
            max_primitives: mesh.max_primitives,
            primitive_vertices: mesh.primitive_vertices(),
            max_vertices: mesh.max_vertices,
            vertex_lines: mesh.vertex_lines.len() as u32,
            ..MeshEmulationSetup::default()
        };
        if has_task {
            // After the output: the task payload, offset and argument buffers.
            setup.has_task = true;
            setup.mesh_stage = mesh_index as u32 - 1;
            setup.payload_stride = programs[1].mesh.payload_words.max(2);
            setup.payload_binding = output_binding + 1;
            setup.offsets_binding = output_binding + 2;
            setup.args_binding = output_binding + 3;
            let distribution_profile = if self.profile.bindless_bda {
                self.legacy_profile(&self.device)
            } else {
                self.profile.clone()
            };
            setup.distribution_spirv = emit_mesh_emulation_distribution(&distribution_profile)?;
        }
        let position_x = Attribute::PositionX.0 as u32;
        for (line, attribute) in programs[mesh_index].mesh.vertex_lines.iter().enumerate() {
            if (position_x..position_x + 4).contains(attribute) {
                setup.position_lines[(attribute - position_x) as usize] = line as u32;
            }
        }
        static EMULATED: AtomicU32 = AtomicU32::new(0);
        let count = EMULATED.fetch_add(1, Ordering::Relaxed) + 1;
        if count <= 64 {
            let mesh = &programs[mesh_index].mesh;
            // The addresses that the mesh program reads of its input are not here: they need its IR.
            log_info!(
                "Mesh emulation #{count}: pipeline {hash:016x}, {} vertices x {} lines, {} \
                 triangles per workgroup, output binding {output_binding}, task {has_task} \
                 (payload {} words)",
                mesh.max_vertices,
                mesh.vertex_lines.len(),
                mesh.max_primitives,
                setup.payload_stride
            );
        }
        Ok(Some(setup))
    }

    /// A tessellation pipeline the driver would refuse is skipped like a missing mesh pipeline:
    /// the draw is dropped (see the pipeline check in the rasterizer) instead of failing the build.
    fn tessellation_fits_device(
        &self,
        key: &GraphicsPipelineCacheKey,
        programs: &[Program; MAX_SHADER_PROGRAM],
    ) -> bool {
        let of_stage = |stage: Stage| {
            (0..MAX_SHADER_PROGRAM)
                .rfind(|index| key.unique_hashes[*index] != 0 && programs[*index].stage == stage)
                .map(|index| &programs[index])
        };
        let control = of_stage(Stage::TessellationControl);
        let evaluation = of_stage(Stage::TessellationEval);
        if control.is_none() && evaluation.is_none() {
            return true;
        }
        let max_patch_size = self.device.get_max_tessellation_patch_size();
        let invocations = control.map_or(0, |control| control.invocations);
        let reason = if !self.device.is_tessellation_supported() {
            "the device has no tessellation shaders"
        } else if control.is_none() || evaluation.is_none() {
            "it has only one of the control and evaluation stages"
        } else if invocations == 0 || invocations > max_patch_size {
            "the control shader's output vertex count is out of range"
        } else {
            return true;
        };
        log_warning!(
            "Skipping tessellation pipeline: {reason} (tcs={} tes={}, tcs output vertices \
             {invocations}, patch control points {}, device max patch size {max_patch_size})",
            control.is_some(),
            evaluation.is_some(),
            key.state.patch_control_points_minus_one() + 1
        );
        false
    }
}

fn format_graphics_pipeline_shaders(key: &GraphicsPipelineCacheKey) -> String {
    let mut shaders = format!("pipeline={:016x}", key.hash_value());
    for (stage, hash) in key.unique_hashes.iter().enumerate() {
        if *hash != 0 {
            shaders += &format!(" s{stage}:{hash:016x}");
        }
    }
    shaders
}

/// By RuntimeBuild
const RUNTIME_BUILD_NAMES: [&str; 6] = [
    "recorded but not built at boot",
    "new",
    "translated again after eviction",
    "compute",
    "rebuilt from kept SPIR-V",
    "draws took a prebuild entry still queued or building",
];
/// The classes before it are translated on the GPU thread
const TRANSLATED_BUILDS: usize = RuntimeBuild::Kept as usize;

#[derive(Clone, Copy, Default)]
struct RuntimeBuildCounts {
    count: [u32; RUNTIME_BUILD_NAMES.len()],
    time: [Duration; RUNTIME_BUILD_NAMES.len()],
}

struct RuntimeBuilds {
    window: RuntimeBuildCounts,
    session: RuntimeBuildCounts,
    translation_wait: Duration,
    stage_translation: Duration,
    window_begin: Instant,
    logged: u32,
    /// Over 100 ms this session
    slow: u32,
    longest: Duration,
}

impl RuntimeBuilds {
    fn new() -> Self {
        Self {
            window: RuntimeBuildCounts::default(),
            session: RuntimeBuildCounts::default(),
            translation_wait: Duration::ZERO,
            stage_translation: Duration::ZERO,
            window_begin: Instant::now(),
            logged: 0,
            slow: 0,
            longest: Duration::ZERO,
        }
    }
}

static RUNTIME_BUILDS: LazyLock<Mutex<RuntimeBuilds>> =
    LazyLock::new(|| Mutex::new(RuntimeBuilds::new()));

fn ms(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1000.0
}

fn format_runtime_builds(counts: &RuntimeBuildCounts) -> String {
    let classes = RUNTIME_BUILD_NAMES.iter().zip(counts.count.iter().zip(&counts.time));
    let classes =
        classes.map(|(name, (count, time))| format!("{count} {name} ({:.1} ms)", ms(*time)));
    classes.collect::<Vec<_>>().join(", ")
}

/// What draws and dispatches waited for on the GPU thread at run time: shader translation and the
/// SPIR-V unless a worker emits it (the driver compile is on workers), a rebuild from kept SPIR-V,
/// and a prebuild entry still queued (built here) or building. The first 400 translations over 2 ms
/// and every one over 100 ms are logged, and the totals by class every 10 s and for the session, to
/// tell what still builds mid-game and why. `translation` is the wait for the stages' translation
/// on workers and the time they took together.
fn report_runtime_pipeline(
    kind: RuntimeBuild,
    elapsed: Duration,
    shaders: &str,
    translation: Option<(Duration, Duration)>,
) {
    let mut guard = lock(&RUNTIME_BUILDS);
    let builds = &mut *guard;
    let index = kind as usize;
    for counts in [&mut builds.window, &mut builds.session] {
        counts.count[index] += 1;
        counts.time[index] += elapsed;
    }
    let slow = elapsed > Duration::from_millis(100);
    builds.slow += u32::from(slow);
    builds.longest = builds.longest.max(elapsed);
    let (translation_wait, stage_translation) = translation.unwrap_or_default();
    builds.translation_wait += translation_wait;
    builds.stage_translation += stage_translation;
    // Slow builds are always logged with their shaders, to find the programs that are slow to
    // translate.
    if !shaders.is_empty() && (slow || (elapsed > Duration::from_millis(2) && builds.logged < 400))
    {
        builds.logged += 1;
        log_info!(
            "{} pipeline built on the GPU thread in {:.1} ms: {shaders}",
            if kind == RuntimeBuild::Compute { "Compute" } else { "Graphics" },
            ms(elapsed)
        );
    }
    let now = Instant::now();
    if now - builds.window_begin <= Duration::from_secs(10) {
        return;
    }
    let count: u32 = builds.window.count[..TRANSLATED_BUILDS].iter().sum();
    let total: Duration = builds.window.time[..TRANSLATED_BUILDS].iter().sum();
    let take = |counter: usize| {
        ms(Duration::from_nanos(RUNTIME_SPIRV_NS[counter].swap(0, Ordering::Relaxed)))
    };
    // Shader cache v2: the GPU thread's wait for graphics stages translated at once on
    // workers, the translation time they took together, and compute SPIR-V on workers
    log_info!(
        "Runtime pipelines in the last 10 s: {count} built, {:.1} ms on the GPU thread ({:.1} ms of \
         it graphics SPIR-V), {:.1} ms graphics SPIR-V on workers, {:.1} ms of draws held for \
         unbuilt pipelines, {:.1} ms on the GPU thread waiting for {:.1} ms of graphics stage \
         translation on workers, {:.1} ms compute SPIR-V on workers; by class: {}",
        ms(total),
        take(0),
        take(1),
        ms(GraphicsPipeline::take_hold_time()),
        ms(builds.translation_wait),
        ms(builds.stage_translation),
        take(2),
        format_runtime_builds(&builds.window)
    );
    builds.window = RuntimeBuildCounts::default();
    builds.translation_wait = Duration::ZERO;
    builds.stage_translation = Duration::ZERO;
    builds.window_begin = now;
}

fn log_runtime_pipeline_totals() {
    let mut builds = lock(&RUNTIME_BUILDS);
    let count: u32 = builds.session.count.iter().sum();
    let total: Duration = builds.session.time.iter().sum();
    if count != 0 {
        log_info!(
            "Runtime pipelines this session: {count} on the GPU thread for {:.1} ms, {} over 100 \
             ms, the longest {:.1} ms; by class: {}",
            ms(total),
            builds.slow,
            ms(builds.longest),
            format_runtime_builds(&builds.session)
        );
    }
    *builds = RuntimeBuilds::new();
}

/// `GraphicsEnvironments::Span`
fn env_span(environments: &mut GraphicsEnvironments) -> Vec<&mut (dyn Environment + Send)> {
    let envs = environments.envs.iter_mut().flatten();
    envs.map(|env| &mut **env as &mut (dyn Environment + Send)).collect()
}

/// `AsyncCpuGuard`: the activity's translation is done once this is dropped, run or not
struct AsyncCpuGuard(Arc<AsyncTranslationActivity>);

impl Drop for AsyncCpuGuard {
    fn drop(&mut self) {
        self.0.mark_cpu_done();
    }
}

impl PipelineCache {
    fn warn_kept_pointer(
        &self,
        maxwell3d: &Maxwell3D,
        gpu_memory: &MemoryManager,
        program: usize,
        slot: u64,
    ) {
        if slot >> 63 != 0 {
            return;
        }
        let (index, offset) = ((slot >> 32) as usize, slot as u32);
        let stage = program.saturating_sub(1);
        let mut value = 0;
        let cbuf = maxwell3d.state.shader_stages[stage].const_buffers.get(index).filter(|cbuf| {
            cbuf.enabled
                && u64::from(offset) + 8 <= u64::from(cbuf.size)
                && gpu_memory.is_fully_mapped_range(cbuf.address + u64::from(offset), 8)
        });
        let reason = if let Some(cbuf) = cbuf {
            value = gpu_memory.read_u64(cbuf.address + u64::from(offset));
            if value == 0 {
                "null"
            } else if !gpu_memory.is_within_gpu_address_range(value) {
                "outside the GPU address range"
            } else if !gpu_memory.is_fully_mapped_range(value, 1) {
                "unmapped"
            } else {
                return;
            }
        } else {
            "constant buffer not bound"
        };
        static KEPT: AtomicU64 = AtomicU64::new(0);
        let count = KEPT.fetch_add(1, Ordering::Relaxed) + 1;
        if count <= 32 || count.is_multiple_of(1000) {
            log_warning!(
                "Graphics pipeline {:016x} translated again after eviction: \
                 s{program}:c{index}[{offset:#x}] holds {value:#x} ({reason}), kept as the storage \
                 buffer pointer it was ({count} so far)",
                self.graphics_key.hash_value()
            );
        }
    }

    fn apply_keep_pointers(
        &self,
        maxwell3d: &Maxwell3D,
        gpu_memory: &MemoryManager,
        environments: &mut GraphicsEnvironments,
        keep_pointers: Option<&evicted_pointer_slots::Slots>,
    ) {
        let Some(keep_pointers) = keep_pointers else {
            return;
        };
        for (index, (env, slots)) in environments.envs.iter_mut().zip(keep_pointers).enumerate() {
            let Some(env) = env else {
                continue;
            };
            env.generic.keep_storage_pointers(slots);
            for slot in slots {
                self.warn_kept_pointer(maxwell3d, gpu_memory, index, *slot);
            }
        }
    }

    /// Flushes the texture descriptor pool, so that workers can read it. None when it is too large
    /// or runs past the address space. With `snapshot`, gives a copy of it.
    fn try_flush_texture_pool_for_workers(
        maxwell3d: &Maxwell3D,
        gpu_memory: &mut BoundMemoryManager<'_>,
        environments: &mut GraphicsEnvironments,
        snapshot: bool,
    ) -> Option<Option<Arc<Vec<u8>>>> {
        let tex_header = &maxwell3d.regs.tex_header;
        let pool_bytes = texture_pool_bytes(tex_header.limit) as usize;
        if !can_flush_texture_pool(tex_header.limit) {
            static LOGGED: AtomicBool = AtomicBool::new(false);
            if !LOGGED.swap(true, Ordering::Relaxed) {
                log_info!(
                    "Texture descriptor pool of {pool_bytes} bytes: pipelines that use it translate \
                     on the GPU thread"
                );
            }
            return None;
        }
        let pool_last = texture_pool_last_address(tex_header.address(), tex_header.limit)?;
        if !gpu_memory.is_within_gpu_address_range(pool_last) {
            return None;
        }
        gpu_memory.flush_region(tex_header.address(), pool_bytes);
        let snapshot = snapshot.then(|| {
            let mut bytes = vec![0; pool_bytes];
            gpu_memory.read_block_unsafe(tex_header.address(), &mut bytes);
            Arc::new(bytes)
        });
        for env in environments.envs.iter_mut().flatten() {
            env.generic.set_texture_pool_flushed();
        }
        Some(snapshot)
    }

    /// Records a new pipeline in the disk cache
    fn finalize_graphics_serialization(
        &mut self,
        key: &GraphicsPipelineCacheKey,
        has_pipeline: bool,
        environments: GraphicsEnvironments,
    ) {
        if !has_pipeline || self.pipeline_cache_filename.as_os_str().is_empty() {
            return;
        }
        let hash = key.hash_value();
        let incomplete_record = lock(&self.shared.incomplete_prebuilds).remove(&hash);
        if self.disk_pipelines.contains(&hash) && !incomplete_record {
            // In the disk cache already, only not built at boot.
            self.queue_vulkan_pipeline_cache_flush();
            return;
        }
        self.disk_pipelines.insert(hash);
        if let Some(cache_v2) = self.base.shader_cache_v2.clone() {
            let read_properties = self.shared.host_info.environment_read_properties();
            let key = *key;
            self.serialization_thread.queue_work(move |&mut ()| {
                let envs: Vec<&GenericEnvironment> =
                    environments.envs.iter().flatten().map(|env| &env.generic).collect();
                let payload = serialize_pipeline_payload(key.as_bytes(), &envs, read_properties);
                if !payload.is_empty() {
                    let record_key = graphics_record_key(&key);
                    cache_v2.writer().append(RecordKind::Graphics, record_key, &payload);
                }
            });
        }
        self.queue_vulkan_pipeline_cache_flush();
    }

    /// Submits the current key's translation to the workers
    fn start_async_graphics_pipeline(
        &mut self,
        caches: &mut LookupCaches<'_>,
        maxwell3d: &mut Maxwell3D,
        gpu_memory: &MemoryManager,
        keep_pointers: Option<&evicted_pointer_slots::Slots>,
        evicted: bool,
    ) -> AsyncSubmitResult {
        // Bound queued snapshots as well as running jobs, before allocating environments or pools.
        const MAX_PENDING_BUILDS: usize = 32;
        const MAX_PENDING_SNAPSHOT_BYTES: usize = 32 << 20;
        self.harvest_ready_async_graphics_builds(caches.scheduler.current_tick());
        if self.async_runtime_builds.len() >= MAX_PENDING_BUILDS
            || self.pending_async_snapshot_bytes >= MAX_PENDING_SNAPSHOT_BYTES
        {
            return AsyncSubmitResult::DeferredQueueFull;
        }
        let key = self.graphics_key;
        let tex_header = &maxwell3d.regs.tex_header;
        let pool_last = texture_pool_last_address(tex_header.address(), tex_header.limit);
        if !can_flush_texture_pool(tex_header.limit)
            || !pool_last.is_some_and(|last| gpu_memory.is_within_gpu_address_range(last))
        {
            return AsyncSubmitResult::Unsupported;
        }
        let mut incoming_snapshot_bytes = texture_pool_bytes(tex_header.limit) as usize;
        for index in 0..MAX_SHADER_PROGRAM {
            if key.unique_hashes[index] == 0 {
                continue;
            }
            for cbuf in &maxwell3d.state.shader_stages[index.saturating_sub(1)].const_buffers {
                if !cbuf.enabled || cbuf.size == 0 {
                    continue;
                }
                if cbuf.size as usize > MAX_CONST_BUFFER_SIZE as usize {
                    return AsyncSubmitResult::Unsupported;
                }
                incoming_snapshot_bytes += cbuf.size as usize;
            }
        }
        if incoming_snapshot_bytes > MAX_PENDING_SNAPSHOT_BYTES
            || self.pending_async_snapshot_bytes
                > MAX_PENDING_SNAPSHOT_BYTES - incoming_snapshot_bytes
        {
            return AsyncSubmitResult::DeferredQueueFull;
        }
        let setup_begin = Instant::now();
        // The environments read it until they are detached below.
        let mut memory = bound_memory!(caches, gpu_memory);
        let environments =
            self.base.get_graphics_environments(maxwell3d, &mut memory, &key.unique_hashes);
        let mut environments = match environments {
            Ok(environments) => environments,
            Err(error) => {
                log_error!("Graphics environments unavailable: {error}");
                return AsyncSubmitResult::Unsupported;
            }
        };
        self.apply_keep_pointers(maxwell3d, gpu_memory, &mut environments, keep_pointers);
        let Some(tex_pool_snapshot) = Self::try_flush_texture_pool_for_workers(
            maxwell3d,
            &mut memory,
            &mut environments,
            true,
        ) else {
            return AsyncSubmitResult::Unsupported;
        };
        let mut snapshot_bytes = tex_pool_snapshot.as_ref().map_or(0, |snapshot| snapshot.len());
        let mut tracked_ranges = Vec::new();
        // An environment has its whole program, and refuses an address past it: none has the
        // unbound instructions that C++ also looks for.
        let mut unbounded_reads = false;
        let mut code_bytes = 0;
        for env in environments.envs.iter_mut().flatten() {
            if !env.detach_from_live_state(tex_pool_snapshot.clone()) {
                return AsyncSubmitResult::Unsupported;
            }
            snapshot_bytes += env.detached_cbuf_bytes();
            code_bytes += env.generic.cached_size_bytes() as u64;
            let (code_addr, code_size) = env.generic.code_guest_range();
            let spans = if code_size == 0 {
                Vec::new()
            } else {
                gpu_memory.get_submapped_device_range(code_addr, code_size)
            };
            unbounded_reads |= spans.is_empty();
            tracked_ranges.extend(spans.into_iter().map(|(addr, size)| AsyncRange { addr, size }));
        }
        let activity = self.base.register_async_translation(tracked_ranges, unbounded_reads);
        let result = Arc::new(Mutex::new(AsyncResult {
            environments: Some(environments),
            ..AsyncResult::default()
        }));
        let cpu_guard = AsyncCpuGuard(Arc::clone(&activity));
        let gpu_setup_us = setup_begin.elapsed();
        let shared = Arc::clone(&self.shared);
        let job_result = Arc::clone(&result);
        let job = self.shared.shader_jobs.submit(
            ShaderJob {
                priority: ShaderJobPriority::Soon,
                cpu_bytes: translation_bytes(code_bytes),
                cpu: Some(Box::new(move |context| {
                    let cpu_guard = cpu_guard;
                    if context.stop_requested() || cpu_guard.0.is_invalidated() {
                        return Ok(None);
                    }
                    let translate_begin = Instant::now();
                    let mut environments =
                        lock(&job_result).environments.take().expect("the job runs once");
                    let mut retry = false;
                    let pipeline = shared.create_graphics_pipeline(
                        &key,
                        &mut env_span(&mut environments),
                        None,
                        GraphicsBuild {
                            build_in_parallel: true,
                            emit_on_worker: true,
                            retryable_failure: Some(&mut retry),
                            ..GraphicsBuild::default()
                        },
                    );
                    let mut result = lock(&job_result);
                    result.environments = Some(environments);
                    result.requires_synchronous_retry = retry;
                    match pipeline {
                        Ok(pipeline) => result.pipeline = pipeline,
                        // Discard this attempt. The next draw requesting the key translates on the
                        // GPU thread, where its storage classifications and guest mappings are ordered.
                        Err(ShaderError::DetachedShaderStateRequired) => {
                            result.requires_synchronous_retry = true;
                        }
                        Err(error) => return Err(error),
                    }
                    result.stage_translate_worker_us = translate_begin.elapsed();
                    Ok(None)
                })),
                ..ShaderJob::default()
            },
            None,
        );
        let (jobs, job_handle) = (Arc::clone(&self.shared.shader_jobs), job.clone());
        activity.set_cancel_callback(Box::new(move || {
            jobs.cancel(&job_handle);
        }));
        self.pending_async_snapshot_bytes += snapshot_bytes;
        self.async_runtime_builds.insert(
            key,
            AsyncRuntimeBuild {
                key,
                activity,
                job,
                gpu_setup_us,
                translate_wait: Duration::ZERO,
                keep_pointers: keep_pointers.cloned().unwrap_or_default(),
                snapshot_bytes,
                evicted,
                wait_timed_out: false,
                result,
            },
        );
        AsyncSubmitResult::Submitted
    }

    /// Takes over what a finished translation made. `tick` is the scheduler's, for a pipeline that
    /// is thrown away.
    fn harvest_async_runtime_build(
        &mut self,
        entry: AsyncRuntimeBuild,
        tick: u64,
    ) -> Option<*mut GraphicsPipeline> {
        let hash = entry.key.hash_value();
        let result = std::mem::take(&mut *lock(&entry.result));
        let shaders = format!(
            "{} translate_wait_ms={:.1} stage_translate_ms={:.1} async=1",
            format_graphics_pipeline_shaders(&entry.key),
            ms(entry.translate_wait),
            ms(result.stage_translate_worker_us)
        );
        report_runtime_pipeline(
            self.graphics_build_kind(hash, entry.evicted),
            entry.gpu_setup_us + entry.translate_wait,
            &shaders,
            Some((entry.translate_wait, result.stage_translate_worker_us)),
        );
        let failed = result.requires_synchronous_retry || entry.job.exception().is_some();
        if failed || entry.activity.is_invalidated() {
            if let Some(pipeline) = result.pipeline {
                self.evicted_pipelines.push_back((tick, Some(pipeline)));
            }
            self.evicted_pointer_slots.remember(hash, &entry.keep_pointers);
            if entry.evicted {
                self.evicted_hashes.insert(hash);
            }
            if failed {
                const MAX_RETRY_KEYS: usize = 8192;
                if self.synchronous_runtime_retries.len() >= MAX_RETRY_KEYS
                    && let Some(any) = self.synchronous_runtime_retries.iter().next().copied()
                {
                    self.synchronous_runtime_retries.remove(&any);
                }
                self.synchronous_runtime_retries.insert(hash);
            }
            return None;
        }
        let pipeline = result.pipeline;
        let built = self.cache_graphics_pipeline(&entry.key, pipeline);
        if let Some(mut environments) = result.environments {
            for env in environments.envs.iter_mut().flatten() {
                env.release_detached_snapshots();
            }
            self.finalize_graphics_serialization(&entry.key, built.is_some(), environments);
        }
        built
    }

    fn graphics_build_kind(&self, hash: u64, evicted: bool) -> RuntimeBuild {
        if evicted {
            RuntimeBuild::Evicted
        } else if self.disk_pipelines.contains(&hash) {
            RuntimeBuild::Recorded
        } else {
            RuntimeBuild::New
        }
    }

    fn harvest_ready_async_graphics_builds(&mut self, tick: u64) {
        let ready_keys: Vec<GraphicsPipelineCacheKey> = self
            .async_runtime_builds
            .values()
            .filter(|entry| entry.job.ready())
            .map(|entry| entry.key)
            .collect();
        for key in ready_keys {
            if let Some(entry) = self.take_async_entry(&key) {
                self.harvest_async_runtime_build(entry, tick);
            }
        }
    }

    fn drain_async_runtime_builds(&mut self) {
        self.base.clear_async_translation_callbacks();
        let entries = std::mem::take(&mut self.async_runtime_builds);
        // Cancel queued stages before waiting so shutdown does not compile unstarted shaders.
        for entry in entries.values() {
            self.shared.shader_jobs.cancel(&entry.job);
        }
        for (_, entry) in entries {
            entry.job.wait();
            if entry.job.status() == ShaderJobStatus::Done {
                // No command buffer has a pipeline that is thrown away here, so it is free at any tick.
                self.harvest_async_runtime_build(entry, 0);
            } else if let Some(mut environments) = lock(&entry.result).environments.take() {
                for env in environments.envs.iter_mut().flatten() {
                    env.release_detached_snapshots();
                }
            }
        }
        self.pending_async_snapshot_bytes = 0;
    }

    /// `CreateGraphicsPipeline` of the current key, translated from the guest's state on this thread
    fn create_current_graphics_pipeline(
        &mut self,
        caches: &mut LookupCaches<'_>,
        maxwell3d: &mut Maxwell3D,
        gpu_memory: &MemoryManager,
        keep_pointers: Option<&evicted_pointer_slots::Slots>,
        evicted: bool,
    ) -> Option<Box<GraphicsPipeline>> {
        let begin = Instant::now();
        let key = self.graphics_key;
        let kind = self.graphics_build_kind(key.hash_value(), evicted);
        // The environments read it until the pipeline is made.
        let mut memory = bound_memory!(caches, gpu_memory);
        let environments =
            self.base.get_graphics_environments(maxwell3d, &mut memory, &key.unique_hashes);
        let mut environments = match environments {
            Ok(environments) => environments,
            Err(error) => {
                log_error!("Graphics environments unavailable: {error}");
                return None;
            }
        };
        self.apply_keep_pointers(maxwell3d, gpu_memory, &mut environments, keep_pointers);

        // Shader cache v2: two or more stages translate at once on the shader jobs' CPU workers while
        // this thread waits. Only this thread may flush guest memory, as reading a texture descriptor
        // does, so the descriptor pool is flushed here first; with this thread waiting nothing can
        // make it dirty again. A pool too large to flush on every miss translates here as before
        // (MAX_FLUSHED_TEXTURE_POOL_BYTES), as does one running past the GPU address space,
        // which flush_region would skip whole.
        let mut parallel = None;
        if key.unique_hashes.iter().filter(|hash| **hash != 0).count() >= 2
            && Self::try_flush_texture_pool_for_workers(
                maxwell3d,
                &mut memory,
                &mut environments,
                false,
            )
            .is_some()
        {
            parallel = Some(ParallelTranslation::default());
        }

        // Native programs emit their SPIR-V in the pipeline's job instead of here
        let pipeline = self
            .shared
            .create_graphics_pipeline(
                &key,
                &mut env_span(&mut environments),
                None,
                GraphicsBuild {
                    build_in_parallel: true,
                    emit_on_worker: true,
                    parallel: parallel.as_mut(),
                    ..GraphicsBuild::default()
                },
            )
            .expect("a graphics pipeline from live state");
        self.finalize_graphics_serialization(&key, pipeline.is_some(), environments);

        let mut shaders = format_graphics_pipeline_shaders(&key);
        if let Some(parallel) = &parallel {
            shaders += &format!(
                " translate_wait_ms={:.1} stage_translate_ms={:.1} stages={}",
                ms(parallel.wait),
                ms(parallel.stages),
                parallel.count
            );
        }
        let translation = parallel.map(|parallel| (parallel.wait, parallel.stages));
        report_runtime_pipeline(kind, begin.elapsed(), &shaders, translation);
        pipeline
    }

    /// `CreateComputePipeline` of the current dispatch, translated from the guest's state on this thread
    fn create_current_compute_pipeline(
        &mut self,
        caches: &mut LookupCaches<'_>,
        kepler_compute: &mut KeplerCompute,
        gpu_memory: &MemoryManager,
        key: &ComputePipelineCacheKey,
        shader: &ShaderInfo,
        keep_pointers: &[u64],
    ) -> ComputePipelineCacheEntry {
        let begin = Instant::now();
        let program_base = kepler_compute.regs.code_loc.address();
        let program_start = kepler_compute.launch_description.program_start();
        let lookup = dispatch_lookup_key(kepler_compute, key);
        // The environment reads it until the pipeline is made.
        let mut memory = bound_memory!(caches, gpu_memory);
        let env = ComputeEnvironment::new(
            kepler_compute,
            &mut memory,
            program_base,
            program_start,
            shader.lowered_native.clone(),
            self.base.shader_cache_v2.as_deref(),
        );
        let env = env.and_then(|mut env| {
            env.generic.set_cached_size(shader.size_bytes)?;
            env.generic.keep_storage_pointers(keep_pointers);
            Ok(env)
        });
        let mut entry = match env {
            // The SPIR-V is emitted by the pipeline's job instead of here
            Ok(mut env) => {
                let entry =
                    self.shared.create_compute_pipeline(&lookup, &mut env, None, true, true, false);
                if entry.pipeline.is_some()
                    && !self.pipeline_cache_filename.as_os_str().is_empty()
                    && let Some(cache_v2) = self.base.shader_cache_v2.clone()
                {
                    let read_properties = self.shared.host_info.environment_read_properties();
                    let key = *key;
                    self.serialization_thread.queue_work(move |&mut ()| {
                        let payload = serialize_pipeline_payload(
                            key.as_bytes(),
                            &[&env.generic],
                            read_properties,
                        );
                        if !payload.is_empty() {
                            let record_key = compute_record_key(&payload);
                            cache_v2.writer().append(RecordKind::Compute, record_key, &payload);
                        }
                    });
                    self.queue_vulkan_pipeline_cache_flush();
                }
                entry
            }
            // C++ throws it to the compute engine, which logs it and drops the dispatch.
            Err(error) => ComputePipelineCacheEntry {
                failure: error.to_string(),
                ..ComputePipelineCacheEntry::default()
            },
        };
        entry.dispatch_key = lookup;
        let shaders = format!(
            "pipeline={:016x} s6:{:016x} address={:#x}",
            key.hash_value(),
            key.unique_hash,
            program_base + u64::from(program_start)
        );
        report_runtime_pipeline(RuntimeBuild::Compute, begin.elapsed(), &shaders, None);
        entry
    }
}

impl Shared {
    /// An entry without a pipeline has the reason in `failure`. With `defer_local_memory`, a program
    /// that uses local memory is not translated: its layout is not known.
    fn create_compute_pipeline(
        self: &Arc<Self>,
        lookup: &ComputePipelineLookupKey,
        env: &mut dyn Environment,
        statistics: Option<&Arc<PipelineStatistics>>,
        build_in_parallel: bool,
        emit_on_worker: bool,
        defer_local_memory: bool,
    ) -> ComputePipelineCacheEntry {
        let error = match self.build_compute_pipeline(
            lookup,
            env,
            statistics,
            build_in_parallel,
            emit_on_worker,
            defer_local_memory,
        ) {
            Ok(entry) => return entry,
            Err(error) => error,
        };
        let (shader, pipeline) = (lookup.key.unique_hash, lookup.key.hash_value());
        let mut entry = ComputePipelineCacheEntry {
            failure: error.to_string(),
            ..ComputePipelineCacheEntry::default()
        };
        match error {
            ShaderError::MissingLocalMemoryLayout => {
                log_info!(
                    "Compute pipeline record shader={shader:#016x} pipeline={pipeline:#016x} has no \
                     native local memory layout; the program is translated when the game dispatches \
                     it"
                );
            }
            ShaderError::MissingRecordedValue { .. } => {
                // A load can try a record more than once (restore_cached_compute_layouts): one it keeps
                // although it lacks a value is reported once, by restore_cached_compute_layouts.
                log_debug!(
                    "Compute pipeline record shader={shader:#016x} pipeline={pipeline:#016x}: {}",
                    entry.failure
                );
            }
            ShaderError::Vulkan(result) => {
                panic!("compute pipeline {pipeline:#016x} of shader {shader:#016x}: {result}")
            }
            _ => {
                log_error!(
                    "Compute pipeline compilation failed shader={shader:#016x} \
                     pipeline={pipeline:#016x}: {}",
                    entry.failure
                );
                if let ShaderError::ComputeHandleBank(bank) = error {
                    entry.refused_bound_buffer = retryable_compute_handle_bank(env, bank);
                }
            }
        }
        entry
    }

    /// The `try` block of CreateComputePipeline
    fn build_compute_pipeline(
        self: &Arc<Self>,
        lookup: &ComputePipelineLookupKey,
        env: &mut dyn Environment,
        statistics: Option<&Arc<PipelineStatistics>>,
        build_in_parallel: bool,
        emit_on_worker: bool,
        defer_local_memory: bool,
    ) -> ShaderResult<ComputePipelineCacheEntry> {
        let device = &self.device;
        let shader_hash = lookup.key.unique_hash;
        let hash = lookup.key.hash_value();
        if device.has_broken_compute() {
            log_error!("Skipping {hash:#016x}");
            return Ok(ComputePipelineCacheEntry {
                failure: "Device reports broken compute support".to_owned(),
                ..ComputePipelineCacheEntry::default()
            });
        }

        log_debug!("{hash:#016x}");

        let depends_on_local_memory_layout = has_local_memory_accesses(env)?;
        if defer_local_memory && depends_on_local_memory_layout {
            return Ok(ComputePipelineCacheEntry {
                depends_on_local_memory_layout: true,
                ..ComputePipelineCacheEntry::default()
            });
        }
        let binary_key =
            translated_compute_key(lookup, depends_on_local_memory_layout).driver_binary_key();

        let mut program = translate_program(env, &self.host_info)?;
        // Compute has eight constant buffers. The Ampere lowering reads NVN2's root tables (banks
        // 24-31) from bank 17, which only the 3D engine provides.
        if program.info.constant_buffer_mask >> kepler_compute::NUM_CONST_BUFFERS != 0 {
            return Err(runtime_error!(
                "Compute program reads constant buffer mask {:#x}",
                program.info.constant_buffer_mask
            ));
        }
        check_compute_handle_banks(&program.info)?;
        // VK_DRIVER_ID_AURORA_BOREALIS (Vulkan-Docs #2841), not yet in a tagged Vulkan-Headers.
        const AURORA_BOREALIS: vk::DriverId = vk::DriverId::from_raw(35);
        // VK_DRIVER_ID_MESA_HONEYKRISP and VK_DRIVER_ID_MESA_KOSMICKRISP, newer than ash's headers
        const MESA_HONEYKRISP: vk::DriverId = vk::DriverId::from_raw(26);
        const MESA_KOSMICKRISP: vk::DriverId = vk::DriverId::from_raw(28);
        // The Apple GPU drivers have the same 32 KiB limit as MoltenVK on the same hardware.
        let needs_shared_mem_clamp = [
            vk::DriverId::QUALCOMM_PROPRIETARY,
            vk::DriverId::ARM_PROPRIETARY,
            vk::DriverId::MOLTENVK,
            MESA_HONEYKRISP,
            MESA_KOSMICKRISP,
            AURORA_BOREALIS,
        ]
        .contains(&device.get_driver_id());
        let max_shared_memory = device.get_max_compute_shared_memory_size();
        if needs_shared_mem_clamp && program.shared_memory_size > max_shared_memory {
            log_warning!(
                "Compute shader {shader_hash:#016x} requests {}KB shared memory but device max is \
                 {}KB - clamping",
                program.shared_memory_size / 1024,
                max_shared_memory / 1024
            );
            shared_memory_bounds_pass(&mut program, max_shared_memory)?;
            program.shared_memory_size = max_shared_memory;
        }
        let caches = self.driver_caches();
        let new_pipeline = |build_queue: &PipelineBuildQueue, info, module, kept_spirv, emit| {
            ComputePipeline::new(
                device,
                &caches.vulkan_pipeline_cache,
                caches.pipeline_binaries.as_ref(),
                binary_key,
                &self.layouts,
                self.descriptor_buffer_ring,
                self.bindless.as_ref(),
                build_queue,
                statistics,
                Some(&self.shader_notify),
                info,
                module,
                shader_hash,
                kept_spirv,
                emit,
            )
        };
        let has_texel_buffers = !program.info.texture_buffer_descriptors.is_empty()
            || !program.info.image_buffer_descriptors.is_empty();
        let compute_profile = if self.profile.bindless_bda && has_texel_buffers {
            self.legacy_profile(device)
        } else {
            self.profile.clone()
        };
        let ir_bytes = if emit_on_worker { program.ir_bytes() } else { 0 };
        let ir_reservation = emit_on_worker.then(|| self.queued_ir.try_reserve(ir_bytes)).flatten();
        let pipeline = if let Some(reservation) = ir_reservation {
            let info = program.info.clone();
            let shared = Arc::clone(self);
            let emit: EmitModule = Box::new(move |kept_spirv, uses_cooperative_matrix| {
                let _reservation = reservation;
                let begin = Instant::now();
                let module = emit_compute_module(
                    &shared.device,
                    &compute_profile,
                    &mut program,
                    shader_hash,
                    kept_spirv,
                )?;
                *uses_cooperative_matrix = program.info.uses_cooperative_matrix;
                drop(program);
                add_runtime_spirv_time(2, begin);
                Ok(module)
            });
            new_pipeline(
                &self.build_queue(build_in_parallel, ir_bytes),
                info,
                vkw::ShaderModule::default(),
                Vec::new(),
                Some(emit),
            )?
        } else {
            let mut kept_spirv = Vec::new();
            let module = emit_compute_module(
                device,
                &compute_profile,
                &mut program,
                shader_hash,
                &mut kept_spirv,
            )?;
            // The driver may compile on this thread, and the program goes before that.
            let Program { info, body, .. } = program;
            drop(body);
            new_pipeline(&self.build_queue(build_in_parallel, 0), info, module, kept_spirv, None)?
        };
        let native = env.is_native_program();
        Ok(ComputePipelineCacheEntry {
            pipeline: Some(Box::new(pipeline)),
            null_pointer_slots: if native { env.null_storage_pointer_slots() } else { Vec::new() },
            mapped_pointers: if native { env.mapped_storage_pointer_keys() } else { Vec::new() },
            depends_on_local_memory_layout,
            ..ComputePipelineCacheEntry::default()
        })
    }

    /// Saves the driver's pipeline cache. True when the file has been replaced.
    fn serialize_vulkan_pipeline_cache(&self, filename: &Path, cache_version: u32) -> bool {
        // Read before the file is opened: a cache read that failed, or that gave less than a cache
        // header, leaves the file as it was instead of replacing it with a cache no driver can use.
        let pipeline_cache = self.driver_caches().vulkan_pipeline_cache;
        if !pipeline_cache.is_some() {
            // No cache to read: writing the file's header alone would replace a good one.
            return false;
        }
        let mut cache_size = 0;
        let mut cache_data = Vec::new();
        let result = try_read_vulkan_pipeline_cache_data(
            |size, data| self.read_pipeline_cache(&pipeline_cache, size, data),
            &mut cache_size,
            &mut cache_data,
        );
        if !usable_vulkan_pipeline_cache_data(result, cache_size) {
            // A driver that keeps giving less than a header would say so at every timed flush: once a
            // process is enough.
            static WARNED_SHORT: AtomicBool = AtomicBool::new(false);
            let short_read = matches!(result, vk::Result::SUCCESS | vk::Result::INCOMPLETE);
            if !short_read || !WARNED_SHORT.swap(true, Ordering::Relaxed) {
                log_warning!(
                    "Vulkan driver pipeline cache not saved ({result:?}, {cache_size} bytes{}); {} \
                     is kept as it was",
                    if result == vk::Result::ERROR_OUT_OF_HOST_MEMORY { " asked for" } else { "" },
                    filename.display()
                );
            }
            return false;
        }
        if result == vk::Result::INCOMPLETE {
            log_info!(
                "Saving part of the Vulkan driver pipeline cache ({cache_size} bytes): pipelines \
                 were built into it while it was read"
            );
        }
        // Written beside the cache and renamed over it: the emulator stopped mid-write left the cache
        // empty, and every later boot failed to read it.
        let temporary = with_suffix(filename, ".tmp");
        let mut file = match File::create(&temporary) {
            Ok(file) => file,
            Err(error) => {
                log_error!(
                    "Failed to open Vulkan driver pipeline cache file {}: {error}",
                    temporary.display()
                );
                return false;
            }
        };
        // In pieces: a cache of tens of thousands of pipelines is gigabytes.
        let written = write_vulkan_pipeline_cache_file(
            &mut file,
            &VULKAN_CACHE_MAGIC_NUMBER,
            cache_version,
            &cache_data[..cache_size],
            64 << 20,
            || {},
        );
        drop(file);
        let replaced = written.and_then(|()| std::fs::rename(&temporary, filename));
        if let Err(error) = replaced {
            // The cache stays as it was: only the file being written goes.
            log_error!(
                "Failed to replace Vulkan driver pipeline cache file {}: {error}",
                filename.display()
            );
            let _ = std::fs::remove_file(&temporary);
            return false;
        }

        log_info!("Vulkan driver pipelines cached at: {}", filename.display());
        true
    }

    fn create_vulkan_pipeline_cache(&self, data: &[u8]) -> VkResult<vkw::PipelineCache> {
        let create_info = vk::PipelineCacheCreateInfo::default().initial_data(data);
        self.device.get_logical().create_pipeline_cache(&create_info)
    }
}

impl PipelineCache {
    fn load_vulkan_pipeline_cache(
        &mut self,
        filename: &Path,
        expected_cache_version: u32,
    ) -> vkw::PipelineCache {
        self.vulkan_pipeline_cache_restored = false;
        let shared = Arc::clone(&self.shared);
        let empty_cache =
            || shared.create_vulkan_pipeline_cache(&[]).expect("an empty Vulkan pipeline cache");
        let remove_file = || {
            if let Err(error) = std::fs::remove_file(filename) {
                log_error!(
                    "Failed to delete Vulkan driver pipeline cache file {}: {error}",
                    filename.display()
                );
            }
        };
        if !filename.exists() {
            return empty_cache();
        }
        let bytes = match std::fs::read(filename) {
            Ok(bytes) => bytes,
            Err(error) => {
                log_error!("{}: {error}", filename.display());
                remove_file();
                return empty_cache();
            }
        };
        // A file can be cut short (the emulator stopped while writing it).
        let Some((magic_number, rest)) = bytes.split_first_chunk::<8>() else {
            log_error!("Truncated Vulkan driver pipeline cache file, deleting it");
            remove_file();
            return empty_cache();
        };
        let Some((cache_version, cache_data)) = rest.split_first_chunk::<4>() else {
            log_error!("Truncated Vulkan driver pipeline cache file, deleting it");
            remove_file();
            return empty_cache();
        };
        let cache_version = u32::from_le_bytes(*cache_version);
        if *magic_number != VULKAN_CACHE_MAGIC_NUMBER || cache_version != expected_cache_version {
            if *magic_number != VULKAN_CACHE_MAGIC_NUMBER {
                log_error!("Invalid Vulkan driver pipeline cache file");
            }
            if cache_version != expected_cache_version {
                log_info!("Deleting old Vulkan driver pipeline cache");
            }
            remove_file();
            return empty_cache();
        }

        log_info!("Loaded Vulkan driver pipeline cache: {}", filename.display());

        match shared.create_vulkan_pipeline_cache(cache_data) {
            Ok(restored) => {
                self.vulkan_pipeline_cache_restored = true;
                restored
            }
            Err(error) => {
                // The blob came from another driver or driver version (e.g. switching between
                // MoltenVK and KosmicKrisp on macOS): the driver rejects it. Start empty instead of
                // aborting, and drop the stale file so the next run doesn't retry it.
                log_error!(
                    "Driver rejected the Vulkan pipeline cache file ({error}), starting with an \
                     empty cache and deleting it"
                );
                remove_file();
                empty_cache()
            }
        }
    }
}
