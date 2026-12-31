//! `video_core/renderer_vulkan/vk_graphics_pipeline` (.h and.cpp) (upstream reference).
//!
//! What the build job or a recorded command uses of the pipeline lies in [`Shared`], as they may outlive the call that made
//! them. `Configure` gets what the C++ class refers to with each call, and the engines with it. The descriptor allocators are
//! made at the first draw that needs them: they belong to the recording thread's descriptor pool, and a pipeline may be made
//! on another thread. C++ makes a function per spec from a template; here a spec is a value that the one function reads.
//!
//! Left out:
//! - `ConfigureBack`, `ConfigureRender`, `CanUnlend`, `BackHalf` and their caches and masks (vk_graphics_pipeline.cpp:736-873
//!   in part, 1206-2246), and the deferred bindings (`RecordPreparedBinding`, 3863-3890 in part, 3894-3896):
//!   only the recorders of NX2EMU_SPLIT use them.
//! - `OcarinaFsrLodBias` (3253), one game's setting.
//! - `HandleTableNotes` (2639-2648), the shader dumps.
//! - The zones of `Nx2Profile` with the counts that only they report (2556, 2700-2715, 2791), `BufferArena::SideScope`,
//!   `Nx2Activity` and `GPU::Logging`.
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-License-Identifier: GPL-2.0-or-later

use std::cell::{Cell, RefCell};
use std::collections::hash_map::Entry as MapEntry;
use std::ffi::{c_int, c_void};
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::{Duration, Instant};

use ash::vk;
use nx2_gpu::engines::const_buffer_info::ConstBufferInfo;
use nx2_gpu::engines::maxwell_3d::Maxwell3D;
use nx2_gpu::engines::maxwell_3d::regs::{
    MAX_CONST_BUFFERS, MAX_SHADER_STAGE, NUM_RENDER_TARGETS, NUM_VERTEX_ARRAYS,
    NUM_VERTEX_ATTRIBUTES, NUM_VIEWPORTS, SamplerBinding, ViewportSwizzle,
};
use nx2_gpu::formats::{DepthFormat, RenderTargetFormat};

use crate::buffer_cache::buffer_cache_base::{BufferCache, UniformBufferSizes};
use crate::buffer_cache::command_arena::CommandArena;
use crate::buffer_cache::device_memory_manager::MaxwellDeviceMemoryManager;
use crate::buffer_cache::nx2::nx2_may_be_gpu_written;
use crate::buffer_cache::uniform_stream_reuse::DeferredStreamUniform;
use crate::cache_types::{DAddr, DEVICE_PAGEMASK, DEVICE_PAGESIZE, GPUVAddr};
use crate::common::settings as common_settings;
use crate::common::thread_worker::ThreadWorker;
use crate::memory_manager::MemoryManager;
use crate::renderer_vulkan::FastHashMap;
use crate::renderer_vulkan::blit_image::BlitImageHelper;
use crate::renderer_vulkan::fast_graphics_pipeline::build_fast_linked_graphics_pipeline;
use crate::renderer_vulkan::fast_graphics_pipeline::vk_pipeline_library::{
    GplLibrary, GraphicsPipelineLibraryCache,
};
use crate::renderer_vulkan::fixed_pipeline_state::{DynamicState, FixedPipelineState, StencilFace};
use crate::renderer_vulkan::maxwell_to_vk;
use crate::renderer_vulkan::pipeline_helper::pipeline_build::{
    BuildTask, PipelineBuild, PipelineBuildQueue,
};
use crate::renderer_vulkan::pipeline_helper::pipeline_build_failure::report_pipeline_build_failure;
use crate::renderer_vulkan::pipeline_helper::pipeline_build_trace::trace_pipeline_build;
use crate::renderer_vulkan::pipeline_helper::pipeline_statistics::PipelineStatistics;
use crate::renderer_vulkan::pipeline_helper::vk_descriptor_buffer::{
    BindingInfo, DescriptorBufferLimits, DescriptorBufferRing,
};
use crate::renderer_vulkan::pipeline_helper::{
    ConfigureContext, DescriptorBufferLayout, DescriptorData, DescriptorLayoutBuilder,
    RenderAreaPushConstant, RescalingPushConstant, SeparateArray, SeparateArrayRefs,
    buffer_runtime, buffers, num_descriptor_entries, pixel_format_from_image_format,
    push_constants_at, push_image_descriptors, push_image_descriptors_bindless,
    stage_separates_texture_arrays, textures, uses_separate_texture_arrays,
    write_descriptor_buffer,
};
use crate::renderer_vulkan::vk_bindless::{
    BINDLESS_DRAW_TABLE_BDA_OFFSET, BINDLESS_RENDER_AREA_OFFSET, BindlessHeap, BindlessShared,
};
use crate::renderer_vulkan::vk_buffer_arena::VertexReads;
use crate::renderer_vulkan::vk_buffer_arena::vertex_bind_tracker::vertex_buffers_read;
use crate::renderer_vulkan::vk_buffer_cache::{BufferCacheRuntime, RenderUniformResolver};
use crate::renderer_vulkan::vk_descriptor_pool::{
    DescriptorAllocator, DescriptorBankInfo, DescriptorPool, PipelineLayoutCache,
};
use crate::renderer_vulkan::vk_frame_dump::recording_sampled_textures;
use crate::renderer_vulkan::vk_pipeline_binaries::PipelineBinaries;
use crate::renderer_vulkan::vk_pipeline_cache::evicted_pointer_slots;
use crate::renderer_vulkan::vk_pipeline_cache::vk_pipeline_cache_prebuild::Prebuilt;
use crate::renderer_vulkan::vk_pipeline_cache::vk_pipeline_cache_records::pipeline_key;
use crate::renderer_vulkan::vk_rasterizer::ChannelInfo;
use crate::renderer_vulkan::vk_render_pass_cache::{RenderPassCache, RenderPassKey};
use crate::renderer_vulkan::vk_scheduler::Scheduler;
use crate::renderer_vulkan::vk_shader_cache_v2::graphics_record_key;
use crate::renderer_vulkan::vk_shader_util::{build_guest_shader, build_shader};
use crate::renderer_vulkan::vk_staging_buffer_pool::StagingBufferPool;
use crate::renderer_vulkan::vk_state_tracker::StateTracker;
use crate::renderer_vulkan::vk_texture_cache::{Framebuffer, ImageView, TextureCacheRuntime};
use crate::renderer_vulkan::vk_update_descriptor::{
    ComputePassDescriptorQueue, DescriptorUpdateEntry, GuestDescriptorQueue,
};
use crate::shader_cache::shader_notify::ShaderNotify;
use crate::shader_environment::cityhash::{city_hash64, city_hash128};
use crate::shader_environment::log::{log_critical, log_debug, log_error, log_info, log_warning};
use crate::shader_environment::shader_info::spirv::{
    MESH_EMULATION_BASE_OFFSET, MESH_EMULATION_DRAW_ARGS_OFFSET, MESH_EMULATION_RENDER_AREA_OFFSET,
    MeshEmulationDistributionConstants, NUM_TEXTURE_AND_IMAGE_SCALING_WORDS,
    RENDERAREA_LAYOUT_OFFSET, RESCALING_LAYOUT_DOWN_FACTOR_OFFSET, RESCALING_LAYOUT_WORDS_OFFSET,
};
use crate::shader_environment::shader_info::{
    Attribute, CbufBinding, Descriptor, Info, NULL_TEXTURE_HANDLE, StorageBufferDescriptor,
    TextureDescriptor, TextureType, evaluate_texture_handle_cached,
    evaluate_texture_handles_cached, for_each_handle_program_cbuf, for_each_handle_program_storage,
    handle_is_storage_pointer, is_separate_texture_array, num_descriptors, stage_from_index,
    storage_buffer_base,
};
use crate::shader_environment::{ShaderError, ShaderResult};
use crate::surface::{
    PixelFormat, SurfaceType, get_format_type, is_pixel_format_integer,
    pixel_format_from_depth_format, pixel_format_from_render_target_format,
    try_pixel_format_from_render_target_format,
};
use crate::texture_cache::texture_cache_base::TextureCache;
use crate::texture_cache::texture_cache_base::{
    DepthFeedback, ImageSnapshot, ImageViewInOut, SampledTextureMemo, SamplerSnapshot,
    TextureHandleRead,
};
use crate::texture_cache::types::{FramebufferId, ImageId, ImageViewId, SamplerId};
use crate::textures::texture::texture_pair;
use crate::vulkan_common::vulkan_device::{Device, GUEST_WARP_SIZE, settings};
use crate::vulkan_common::vulkan_memory_allocator::MemoryAllocator;
use crate::vulkan_common::vulkan_wrapper::{
    self as vkw, CommandBuffer, PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER, VkResult,
};

pub const NUM_STAGES: usize = MAX_SHADER_STAGE;

/// `Settings::values.sample_shading`, in percent
const SAMPLE_SHADING: u32 = 0;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct GraphicsPipelineCacheKey {
    pub unique_hashes: [u64; 6],
    pub state: FixedPipelineState,
}
const _: () = assert!(
    size_of::<GraphicsPipelineCacheKey>()
        == size_of::<[u64; 6]>() + size_of::<FixedPipelineState>()
);
pipeline_key!(GraphicsPipelineCacheKey);

impl GraphicsPipelineCacheKey {
    /// `Hash`
    #[must_use]
    pub fn hash_value(&self) -> u64 {
        city_hash64(self.bytes(self.size()))
    }

    /// `Size`
    #[must_use]
    pub const fn size(&self) -> usize {
        size_of::<[u64; 6]>() + self.state.size()
    }

    fn bytes(&self, size: usize) -> &[u8] {
        assert!(size <= size_of::<Self>());
        // SAFETY: the structure is `repr(C)` and has no padding, as asserted above, and `size` is not more than it has.
        unsafe { std::slice::from_raw_parts(std::ptr::from_ref(self).cast(), size) }
    }
}

impl PartialEq for GraphicsPipelineCacheKey {
    fn eq(&self, other: &Self) -> bool {
        let size = self.size();
        self.bytes(size) == other.bytes(size)
    }
}
impl Eq for GraphicsPipelineCacheKey {}

impl Hash for GraphicsPipelineCacheKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        state.write_u64(self.hash_value());
    }
}

/// NX2EMU_DRAW_REUSE_PROBE=1: how many draws repeat the previous frame's slowly changing state,
/// and what preparing them costs (`RasterizerVulkan::note_draw_reuse`).
#[must_use]
pub fn draw_reuse_probe_enabled() -> bool {
    static ENABLED: LazyLock<bool> = LazyLock::new(|| starts_with_1("NX2EMU_DRAW_REUSE_PROBE"));
    *ENABLED
}

fn starts_with_1(name: &str) -> bool {
    std::env::var(name).is_ok_and(|value| value.starts_with('1'))
}

/// Mesh emulation on a device without VK_EXT_mesh_shader: the mesh program (stage 0) is built as
/// a compute shader that writes its output to a storage buffer, and this vertex shader draws it
/// (see `Shader::Backend::SPIRV::EmitMeshEmulationVertex`).
#[derive(Clone, Debug)]
pub struct MeshEmulationSetup {
    pub vertex_spirv: Vec<u32>,
    pub output_binding: u32,
    /// output words per mesh workgroup
    pub block_words: u32,
    /// primitives per mesh workgroup
    pub max_primitives: u32,
    /// vertices per primitive: 1 points, 2 lines, 3 triangles
    pub primitive_vertices: u32,
    /// Generic location carrying the mesh program's PrimitiveId to the pixel program, ~0 if none
    pub primitive_id_location: u32,
    pub primitive_id_base: bool,
    // With a task program (stage 0, the mesh program at mesh_stage): its payload buffer and the
    // distribution pass's offsets and arguments (Shader::RuntimeInfo), and that pass's shader.
    pub has_task: bool,
    pub mesh_stage: u32,
    pub payload_stride: u32,
    pub payload_binding: u32,
    pub offsets_binding: u32,
    pub args_binding: u32,
    pub distribution_spirv: Vec<u32>,
    // Output layout, for the readback diagnostics.
    pub max_vertices: u32,
    pub vertex_lines: u32,
    /// line of PositionX..W
    pub position_lines: [u32; 4],
}

impl Default for MeshEmulationSetup {
    fn default() -> Self {
        Self {
            vertex_spirv: Vec::new(),
            output_binding: 0,
            block_words: 0,
            max_primitives: 0,
            primitive_vertices: 3,
            primitive_id_location: !0,
            primitive_id_base: false,
            has_task: false,
            mesh_stage: 0,
            payload_stride: 0,
            payload_binding: 0,
            offsets_binding: 0,
            args_binding: 0,
            distribution_spirv: Vec::new(),
            max_vertices: 0,
            vertex_lines: 0,
            position_lines: [!0; 4],
        }
    }
}

impl MeshEmulationSetup {
    /// Vertices of the emulation's point, line or triangle list for one mesh workgroup.
    const fn vertices_per_group(&self) -> u32 {
        self.max_primitives * self.primitive_vertices
    }
}

/// What an evicted graphics pipeline needs to be built again without translating its shaders
#[derive(Default)]
pub struct KeptGraphicsStages {
    /// SPIR-V words, empty for absent stages. C++ compresses them with zstd, which nothing else here needs.
    pub spirv: [Vec<u8>; NUM_STAGES],
    pub infos: [Option<Box<Info>>; NUM_STAGES],
    pub mesh_emulation: Option<MeshEmulationSetup>,
    pub mapped_pointers: evicted_pointer_slots::Slots,
}

impl KeptGraphicsStages {
    /// Memory it holds, roughly
    #[must_use]
    pub fn bytes(&self) -> u64 {
        let mut bytes = size_of::<Self>();
        for (spirv, info) in self.spirv.iter().zip(&self.infos) {
            bytes += spirv.len() + if info.is_some() { size_of::<Info>() } else { 0 };
        }
        if let Some(mesh_emulation) = &self.mesh_emulation {
            bytes += (mesh_emulation.vertex_spirv.len() + mesh_emulation.distribution_spirv.len())
                * size_of::<u32>();
        }
        bytes as u64
    }
}

pub struct SeparateArraySet {
    handle: vk::DescriptorSet,
    pool: usize,
    tick: AtomicU64,
    images: Vec<vk::DescriptorImageInfo>,
}

impl SeparateArraySet {
    /// `Use`
    fn use_at(&self, next: u64) {
        self.tick.fetch_max(next, Ordering::Relaxed);
    }
}

/// Large texture handle arrays in constant buffers (Kirby Air Riders binds four 1,024-entry tables
/// of the whole texture set to every draw). Resolving each element costs a guest memory read and a
/// sampler lookup, ~30 us a draw; the tables rarely change between draws. Keyed by what decides
/// the result: the handle bytes, the sampler word, the sampler table and the binding mode.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct HandleArrayKey {
    base: GPUVAddr,
    count: u32,
    size_shift: u32,
    shift_left: u32,
    secondary_shift_left: u32,
    has_secondary: bool,
}

#[derive(Default)]
struct HandleArrayEntry {
    raw: Vec<u8>,
    views: Vec<ImageViewInOut>,
    samplers: Vec<SamplerId>,
    sampler_descriptors: SamplerSnapshot,
    /// The address of the memory manager
    memory: usize,
    sampler_table: usize,
    sampler_changes: u64,
    /// Changes whenever the resolved handles do
    serial: u64,
    secondary: u32,
    via_header_index: bool,
    valid: bool,
}

const HANDLE_ARRAY_MIN_COUNT: u32 = 64;
static HANDLE_ARRAY_SERIAL: AtomicU64 = AtomicU64::new(0);

/// The `thread_local`s of `cached_handle_array`
#[derive(Default)]
struct HandleArrayCache {
    cache: FastHashMap<HandleArrayKey, HandleArrayEntry>,
    scratch: Vec<u8>,
    sampler_indices: Vec<u32>,
}

thread_local! {
    static HANDLE_ARRAYS: RefCell<HandleArrayCache> = RefCell::default();
}

struct SeparateSetEntry {
    set: Arc<SeparateArraySet>,
    layout: vk::DescriptorSetLayout,
    serials: Vec<u64>,
}

/// Set 1 of the graphics pipelines (their large texture arrays), by layout and by the serials of
/// the arrays' kept entries: written once, then bound by every draw with the same arrays. A set
/// is freed only once the GPU has passed the last tick that bound it.
#[derive(Default)]
struct SeparateSetCache {
    sets: FastHashMap<u64, SeparateSetEntry>,
    retired: Vec<Arc<SeparateArraySet>>,
    pools: Vec<vkw::DescriptorPool>,
    scratch: Vec<vk::DescriptorImageInfo>,
    writes_made: u64,
}

impl SeparateSetCache {
    fn get(
        &mut self,
        device: &Device,
        scheduler: &Scheduler,
        layout: vk::DescriptorSetLayout,
        bindings: &[SeparateArray],
        refs: &SeparateArrayRefs,
    ) -> Option<Arc<SeparateArraySet>> {
        if refs.arrays.len() != bindings.len() {
            log_error!("Set 1 has {} arrays, the draw gave {}", bindings.len(), refs.arrays.len());
            return None;
        }
        let mut hash = vk::Handle::as_raw(layout).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        for array in &refs.arrays {
            hash = (hash ^ array.serial).wrapping_mul(0x100_0000_01B3);
        }
        if let MapEntry::Occupied(found) = self.sets.entry(hash) {
            let entry = found.get();
            if entry.layout == layout
                && entry.serials.iter().copied().eq(refs.arrays.iter().map(|array| array.serial))
            {
                return Some(Arc::clone(&entry.set));
            }
            self.retired.push(found.remove().set);
        }
        let mut descriptors = 0;
        for (binding, array) in bindings.iter().zip(&refs.arrays) {
            if array.entries.len() != binding.count as usize {
                log_error!(
                    "Set 1 binding {} holds {}, the draw gave {}",
                    binding.binding,
                    binding.count,
                    array.entries.len()
                );
                return None;
            }
            descriptors += binding.count;
        }
        self.collect(scheduler);
        let (handle, pool) = self.allocate(device, layout, descriptors)?;
        let mut images = Vec::with_capacity(descriptors as usize);
        for array in &refs.arrays {
            // SAFETY: the entries of a texture array are images.
            images.extend(array.entries.iter().map(|element| unsafe { element.image }));
        }
        Self::write(device, handle, bindings, &images);
        let set = Arc::new(SeparateArraySet { handle, pool, tick: AtomicU64::new(0), images });
        self.sets.insert(
            hash,
            SeparateSetEntry {
                set: Arc::clone(&set),
                layout,
                serials: refs.arrays.iter().map(|array| array.serial).collect(),
            },
        );
        self.writes_made += 1;
        Some(set)
    }

    fn with_feedback(
        &mut self,
        device: &Device,
        scheduler: &Scheduler,
        layout: vk::DescriptorSetLayout,
        bindings: &[SeparateArray],
        base: &SeparateArraySet,
        feedback: &[(usize, vk::ImageView)],
    ) -> Option<Arc<SeparateArraySet>> {
        self.collect(scheduler);
        let (handle, pool) = self.allocate(device, layout, base.images.len() as u32)?;
        self.scratch.clone_from(&base.images);
        for &(index, view) in feedback {
            self.scratch[index].image_view = view;
        }
        Self::write(device, handle, bindings, &self.scratch);
        let set = Arc::new(SeparateArraySet {
            handle,
            pool,
            tick: AtomicU64::new(0),
            images: Vec::new(),
        });
        self.retired.push(Arc::clone(&set));
        self.writes_made += 1;
        Some(set)
    }

    fn write(
        device: &Device,
        set: vk::DescriptorSet,
        bindings: &[SeparateArray],
        infos: &[vk::DescriptorImageInfo],
    ) {
        let mut offset = 0;
        let writes: Vec<_> = bindings
            .iter()
            .map(|binding| {
                let begin = offset;
                offset += binding.count as usize;
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(binding.binding)
                    .dst_array_element(0)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(&infos[begin..offset])
            })
            .collect();
        device.get_logical().update_descriptor_sets(&writes, &[]);
    }

    /// A set and the index of its pool
    fn allocate(
        &mut self,
        device: &Device,
        layout: vk::DescriptorSetLayout,
        descriptors: u32,
    ) -> Option<(vk::DescriptorSet, usize)> {
        const SETS_PER_POOL: u32 = 64;
        let layouts = [layout];
        let try_allocate = |pools: &[vkw::DescriptorPool], index: usize| {
            let ai = vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(*pools[index])
                .set_layouts(&layouts);
            // Nobody catches what C++ throws for another failure.
            let sets = pools[index].allocate(&ai).expect("vkAllocateDescriptorSets")?;
            Some((sets[0], index))
        };
        for index in (0..self.pools.len()).rev() {
            if let Some(set) = try_allocate(&self.pools, index) {
                return Some(set);
            }
        }
        let sizes = [vk::DescriptorPoolSize {
            ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
            descriptor_count: SETS_PER_POOL * descriptors.max(4096),
        }];
        self.pools.push(
            device
                .get_logical()
                .create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .flags(vk::DescriptorPoolCreateFlags::FREE_DESCRIPTOR_SET)
                        .max_sets(SETS_PER_POOL)
                        .pool_sizes(&sizes),
                )
                .expect("vkCreateDescriptorPool"),
        );
        if let Some(set) = try_allocate(&self.pools, self.pools.len() - 1) {
            return Some(set);
        }
        self.pools.pop();
        log_error!("Couldn't allocate a set 1 of {descriptors} descriptors");
        None
    }

    /// Frees sets the GPU is done with once there are many.
    fn collect(&mut self, scheduler: &Scheduler) {
        let pools = &self.pools;
        let free = |set: &Arc<SeparateArraySet>| {
            if Arc::strong_count(set) != 1 || !scheduler.is_free(set.tick.load(Ordering::Relaxed)) {
                return false;
            }
            pools[set.pool].free(set.handle).expect("vkFreeDescriptorSets");
            true
        };
        let mut i = 0;
        while i < self.retired.len() {
            if free(&self.retired[i]) {
                self.retired.swap_remove(i);
            } else {
                i += 1;
            }
        }
        if self.sets.len() < 256 {
            return;
        }
        let now = scheduler.current_tick();
        self.sets.retain(|_, item| {
            !(item.set.tick.load(Ordering::Relaxed) + 8 < now && free(&item.set))
        });
    }
}

/// `GetSeparateSetCache`: calls `f` with the pool's cache
fn with_separate_set_cache<R>(
    pool: &DescriptorPool,
    f: impl FnOnce(&mut SeparateSetCache) -> R,
) -> R {
    let mut storage = pool.separate_sets();
    let cache = storage.get_or_insert_with(|| Box::new(SeparateSetCache::default()));
    f(cache.downcast_mut().expect("the graphics pipelines' cache of set 1"))
}

fn next_separate_draw() -> u64 {
    static DRAW: AtomicU64 = AtomicU64::new(0);
    DRAW.fetch_add(1, Ordering::Relaxed) + 1
}

/// The stage of a program: task and mesh programs sit in the vertex and tessellation slots.
const fn stage_flag(info: &Info, slot_stage: vk::ShaderStageFlags) -> vk::ShaderStageFlags {
    if info.is_task {
        vk::ShaderStageFlags::TASK_EXT
    } else if info.is_mesh {
        vk::ShaderStageFlags::MESH_EXT
    } else {
        slot_stage
    }
}

/// The stage flags `make_builder` gives the program in slot `index`.
fn make_builder_stage_flag(
    info: &Info,
    index: usize,
    mesh_emulation: bool,
) -> vk::ShaderStageFlags {
    const STAGES: [vk::ShaderStageFlags; NUM_STAGES] = [
        vk::ShaderStageFlags::VERTEX,
        vk::ShaderStageFlags::TESSELLATION_CONTROL,
        vk::ShaderStageFlags::TESSELLATION_EVALUATION,
        vk::ShaderStageFlags::GEOMETRY,
        vk::ShaderStageFlags::FRAGMENT,
    ];
    // Mesh emulation: the mesh program's resources are read by its compute shader.
    if mesh_emulation && (info.is_mesh || info.is_task) {
        vk::ShaderStageFlags::COMPUTE
    } else {
        stage_flag(info, STAGES[index])
    }
}

fn make_builder(
    device: &Arc<Device>,
    infos: &[Info; NUM_STAGES],
    mesh_emulation: Option<&MeshEmulationSetup>,
) -> DescriptorLayoutBuilder {
    let mut builder = DescriptorLayoutBuilder::new(device);
    if mesh_emulation.is_some() {
        builder.enable_mesh_emulation();
    }
    for (index, info) in infos.iter().enumerate() {
        builder.add(info, make_builder_stage_flag(info, index, mesh_emulation.is_some()));
    }
    if let Some(mesh_emulation) = mesh_emulation {
        builder.add_mesh_emulation_output(mesh_emulation.output_binding);
        if mesh_emulation.has_task {
            builder.add_mesh_emulation_output(mesh_emulation.payload_binding);
            builder.add_mesh_emulation_output(mesh_emulation.offsets_binding);
            builder.add_mesh_emulation_output(mesh_emulation.args_binding);
        }
    }
    builder
}

fn get_stencil_face_state(face: StencilFace) -> vk::StencilOpState {
    vk::StencilOpState {
        fail_op: maxwell_to_vk::stencil_op(face.action_stencil_fail()),
        pass_op: maxwell_to_vk::stencil_op(face.action_depth_pass()),
        depth_fail_op: maxwell_to_vk::stencil_op(face.action_depth_fail()),
        compare_op: maxwell_to_vk::comparison_op(face.test_func()),
        compare_mask: 0,
        write_mask: 0,
        reference: 0,
    }
}

fn supports_primitive_restart(topology: vk::PrimitiveTopology) -> bool {
    !matches!(
        topology,
        vk::PrimitiveTopology::POINT_LIST
            | vk::PrimitiveTopology::LINE_LIST
            | vk::PrimitiveTopology::TRIANGLE_LIST
            | vk::PrimitiveTopology::LINE_LIST_WITH_ADJACENCY
            | vk::PrimitiveTopology::TRIANGLE_LIST_WITH_ADJACENCY
            | vk::PrimitiveTopology::PATCH_LIST
    )
}

fn is_line(topology: vk::PrimitiveTopology) -> bool {
    matches!(topology, vk::PrimitiveTopology::LINE_LIST | vk::PrimitiveTopology::LINE_STRIP)
}

fn unpack_viewport_swizzle(swizzle: u16) -> vk::ViewportSwizzleNV {
    let unpacked =
        |bit: u32| maxwell_to_vk::viewport_swizzle(ViewportSwizzle(u32::from(swizzle) >> bit & 7));
    vk::ViewportSwizzleNV { x: unpacked(0), y: unpacked(4), z: unpacked(8), w: unpacked(12) }
}

fn decode_format(encoded_format: u8) -> PixelFormat {
    let format = RenderTargetFormat(u32::from(encoded_format));
    if format == RenderTargetFormat::NONE {
        return PixelFormat::Invalid;
    }
    pixel_format_from_render_target_format(format)
}

fn make_render_pass_key(state: &FixedPipelineState, device: &Device) -> RenderPassKey {
    let color_formats = state.color_formats.map(decode_format);
    let depth_format = if state.depth_enabled() != 0 {
        pixel_format_from_depth_format(DepthFormat(state.depth_format()))
    } else {
        PixelFormat::Invalid
    };
    let samples = maxwell_to_vk::msaa_mode(state.msaa_mode());
    let has_color = color_formats.iter().any(|format| *format != PixelFormat::Invalid);
    RenderPassKey {
        color_formats,
        depth_format,
        samples,
        resolve_color: samples != vk::SampleCountFlags::TYPE_1 && has_color && device.is_tiler(),
        resolve_depth_stencil: false,
        color_clear_mask: 0,
        depth_stencil_clear: false,
        color_discard_mask: 0,
        depth_stencil_discard: false,
    }
}

fn num_attachments(state: &FixedPipelineState) -> usize {
    state
        .color_formats
        .iter()
        .rposition(|&format| RenderTargetFormat(u32::from(format)) != RenderTargetFormat::NONE)
        .map_or(0, |index| index + 1)
}

/// The stages and kinds of descriptors that a pipeline's draws have.
#[derive(Clone, Copy)]
struct Spec {
    enabled_stages: [bool; NUM_STAGES],
    has_storage_buffers: bool,
    has_texture_buffers: bool,
    has_image_buffers: bool,
    has_images: bool,
}

impl Spec {
    /// Builds the exact per-pipeline capability mask from present stages and their shader infos
    /// (avoiding a coarse fallback that spuriously sets `has_texture_buffers` / `has_image_buffers`
    /// on multi-stage or task+mesh pipelines).
    fn find(stages: &[bool; NUM_STAGES], infos: &[Info; NUM_STAGES]) -> Self {
        let mut spec = Self {
            enabled_stages: *stages,
            has_storage_buffers: false,
            has_texture_buffers: false,
            has_image_buffers: false,
            has_images: false,
        };
        for (stage, info) in infos.iter().enumerate() {
            if !stages[stage] {
                continue;
            }
            spec.has_storage_buffers |= !info.storage_buffers_descriptors.is_empty();
            spec.has_texture_buffers |= !info.texture_buffer_descriptors.is_empty();
            spec.has_image_buffers |= !info.image_buffer_descriptors.is_empty();
            spec.has_images |= !info.image_descriptors.is_empty();
        }
        spec
    }

    fn stages(&self) -> impl Iterator<Item = usize> + use<> {
        let enabled_stages = self.enabled_stages;
        (0..NUM_STAGES).filter(move |&stage| enabled_stages[stage])
    }
}

static HOLD_TIME_NS: AtomicU64 = AtomicU64::new(0);

/// NX2EMU_TEXTURE_MEMO_VERIFY=1, read once: draws resolved from a memo are also resolved in full
/// and compared.
fn texture_memo_verify() -> bool {
    static VERIFY: LazyLock<bool> = LazyLock::new(|| starts_with_1("NX2EMU_TEXTURE_MEMO_VERIFY"));
    *VERIFY
}

/// NX2EMU_DELTA_DESCRIPTORS_VERIFY=1: delta draws resolve their image descriptors as before and
/// compare them with the kept ones.
fn delta_descriptors_verify() -> bool {
    static VERIFY: LazyLock<bool> =
        LazyLock::new(|| starts_with_1("NX2EMU_DELTA_DESCRIPTORS_VERIFY"));
    *VERIFY
}

/// Delta draws on the drawing thread, logged every 10 s with the verify env.
#[derive(Clone, Copy, Default)]
struct DeltaDescriptorStats {
    replayed: u64,
    pushed: u64,
    verified: u64,
    mismatches: u64,
    next_report: Option<Instant>,
}

thread_local! {
    static DELTA_DESCRIPTOR_STATS: Cell<DeltaDescriptorStats> = Cell::default();
}

fn note_delta_descriptors(note: impl FnOnce(&mut DeltaDescriptorStats)) {
    let mut stats = DELTA_DESCRIPTOR_STATS.get();
    note(&mut stats);
    DELTA_DESCRIPTOR_STATS.set(stats);
}

fn report_delta_descriptors() {
    let stats = DELTA_DESCRIPTOR_STATS.get();
    if ((stats.replayed + stats.pushed) & 1023) != 0 || !delta_descriptors_verify() {
        return;
    }
    let now = Instant::now();
    if stats.next_report.is_some_and(|next_report| now < next_report) {
        return;
    }
    if stats.next_report.is_some() {
        log_info!(
            "Delta descriptors in 10 s: {} replayed, {} pushed, {} verified, {} verify mismatches",
            stats.replayed,
            stats.pushed,
            stats.verified,
            stats.mismatches
        );
    }
    DELTA_DESCRIPTOR_STATS.set(DeltaDescriptorStats {
        next_report: Some(now + Duration::from_secs(10)),
        ..Default::default()
    });
}

// Texture memo counts, logged every 10 s with the verify env.
static MEMO_HITS: AtomicU64 = AtomicU64::new(0);
static MEMO_MISSES: AtomicU64 = AtomicU64::new(0);
static MEMO_MISMATCHES: AtomicU64 = AtomicU64::new(0);

/// Counters the drawing thread writes: a plain load and store, not a locked add.
fn count(counter: &AtomicU64) {
    counter.store(counter.load(Ordering::Relaxed) + 1, Ordering::Relaxed);
}

fn report_texture_memo() {
    static NEXT_REPORT: Mutex<Option<Instant>> = Mutex::new(None);
    if !texture_memo_verify() {
        return;
    }
    let mut next_report = NEXT_REPORT.lock().unwrap_or_else(PoisonError::into_inner);
    let now = Instant::now();
    if next_report.is_some_and(|next_report| now < next_report) {
        return;
    }
    let first = next_report.is_none();
    *next_report = Some(now + Duration::from_secs(10));
    let hits = MEMO_HITS.swap(0, Ordering::Relaxed);
    let misses = MEMO_MISSES.swap(0, Ordering::Relaxed);
    if !first && (hits != 0 || misses != 0) {
        log_info!(
            "Texture memo: {hits} draws resolved from the memo, {misses} in full in 10 s; {} \
             verify mismatches in total",
            MEMO_MISMATCHES.load(Ordering::Relaxed)
        );
    }
}

fn uses_ordered_warp_ops(info: &Info) -> bool {
    info.orders_warp_shared_memory
        || info.uses_subgroup_vote
        || info.uses_subgroup_invocation_id
        || info.uses_subgroup_shuffles
        || info.uses_subgroup_mask
}

/// What a chunk of an emulated mesh draw writes and reads
#[derive(Clone, Copy, Default)]
pub struct MeshEmulationChunk {
    pub output: vk::DescriptorBufferInfo,
    pub task_buffers: [vk::DescriptorBufferInfo; 4],
    pub first_group: u32,
    pub groups: u32,
}

pub type MeshEmulationChunks = Vec<MeshEmulationChunk>;

#[derive(Clone, Copy)]
struct MeshEmulationDraw {
    descriptor_set: vk::DescriptorSet,
    args: vk::DescriptorBufferInfo,
    vertices: u32,
    primitive_base: u32,
}
type MeshEmulationDraws = Vec<MeshEmulationDraw>;

/// Emits the stages' SPIR-V, on a worker
pub type EmitStages = Box<dyn FnOnce() -> ShaderResult<[Vec<u32>; NUM_STAGES]> + Send>;

/// What the build has and changes
#[derive(Default)]
struct BuildState {
    /// Until the build makes its modules
    spirv: [Vec<u32>; NUM_STAGES],
    spv_modules: [vkw::ShaderModule; NUM_STAGES],
    /// After the build
    kept_spirv: [Vec<u8>; NUM_STAGES],
    spirv_hashes: [[u64; 2]; NUM_STAGES],
}

/// What the build made, set once
#[derive(Default)]
struct BuiltPipelines {
    /// Cached libraries linked into `pipeline`: `[VertexInput, PreRasterization, Fragment, FragmentOutput]`.
    _gpl_libraries: [Option<Arc<GplLibrary>>; 4],
    pipeline: vkw::Pipeline,
    // Mesh emulation (MeshEmulationSetup).
    _mesh_vertex_module: vkw::ShaderModule,
    mesh_compute_pipeline: vkw::Pipeline,
    task_compute_pipeline: vkw::Pipeline,
    _distribution_module: vkw::ShaderModule,
    distribution_pipeline: vkw::Pipeline,
}

/// The parts of `GraphicsPipeline` that the build and recorded commands use
struct Shared {
    key: GraphicsPipelineCacheKey,
    device: Arc<Device>,
    pipeline_cache: Arc<vkw::PipelineCache>,
    /// Shader cache v2's driver layer, else None
    binaries: Option<Arc<PipelineBinaries>>,
    library_cache: Option<Arc<GraphicsPipelineLibraryCache>>,

    stage_infos: [Info; NUM_STAGES],
    num_descriptor_entries: usize,
    num_image_elements: usize,
    fragment_has_color0_output: bool,
    on_far_plane: bool,
    color_output_mask: u32,

    /// Owned by the PipelineLayoutCache
    descriptor_set_layout: vk::DescriptorSetLayout,
    /// Owned by the PipelineLayoutCache
    pipeline_layout: vk::PipelineLayout,
    descriptor_update_template: vkw::DescriptorUpdateTemplate,
    descriptor_allocator: Mutex<Option<DescriptorAllocator>>,
    worker_only_build: bool,
    uses_push_descriptor: bool,
    uses_descriptor_buffer: bool,
    bindless: Option<Arc<BindlessShared>>,

    mesh_emulation: Option<MeshEmulationSetup>,
    distribution_set_layout: vkw::DescriptorSetLayout,
    distribution_layout: vkw::PipelineLayout,
    distribution_allocator: Mutex<Option<DescriptorAllocator>>,

    state: Mutex<BuildState>,
    built: OnceLock<BuiltPipelines>,
    wait_timed_out: AtomicBool,
}

/// The build counts as complete once its task is released, run or not: one dropped before it
/// ran (a failed emission, a queued build cancelled with its pipeline) is balanced too.
struct CompleteOnRelease(Arc<ShaderNotify>);

impl Drop for CompleteOnRelease {
    fn drop(&mut self) {
        self.0.mark_shader_complete();
    }
}

fn commit(allocator: &Mutex<Option<DescriptorAllocator>>) -> vk::DescriptorSet {
    allocator
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .as_mut()
        .expect("the allocator made before the draw was recorded")
        .commit()
}

impl Shared {
    fn state(&self) -> MutexGuard<'_, BuildState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// `*pipeline`, null while it is not built or when its build failed
    fn pipeline(&self) -> vk::Pipeline {
        self.built.get().map_or(vk::Pipeline::null(), |built| *built.pipeline)
    }

    /// Switch 2 task/mesh pipeline: drawn with vkCmdDrawMeshTasksEXT.
    const fn is_mesh_pipeline(&self) -> bool {
        self.stage_infos[0].is_task || self.stage_infos[0].is_mesh
    }

    /// Color components of a render target the fragment shader writes, as VkColorComponentFlags
    const fn color_output_mask(&self, render_target: usize) -> vk::ColorComponentFlags {
        vk::ColorComponentFlags::from_raw((self.color_output_mask >> (render_target * 4)) & 0xF)
    }

    /// The deferred emission
    fn emit(&self, emit_stages: EmitStages) -> ShaderResult<()> {
        self.state().spirv = emit_stages()?;
        Ok(())
    }

    /// The build's task
    fn build_task(
        &self,
        emit_stages: Option<EmitStages>,
        render_pass_cache: &RenderPassCache,
        pipeline_statistics: Option<&PipelineStatistics>,
        fragment_workers: Option<&ThreadWorker>,
    ) -> ShaderResult<()> {
        let begin = Instant::now();
        let key = &self.key;
        if let Err(error) = self.build_pipeline(emit_stages, render_pass_cache, fragment_workers) {
            if let ShaderError::Vulkan(result) = error {
                let state = self.state();
                let has = |stage: usize| i32::from(state.spv_modules[stage].is_some());
                log_critical!(
                    "Graphics pipeline build failed: {result} (stages: tcs={} tes={} geom={}, patch \
                     control points {}, device max patch size {})",
                    has(1),
                    has(2),
                    has(3),
                    key.state.patch_control_points_minus_one() + 1,
                    self.device.get_max_tessellation_patch_size()
                );
                report_pipeline_build_failure(result);
            } else {
                log_error!("Graphics pipeline {:016x}: {error}", key.hash_value());
            }
            return Err(error);
        }
        if let Some(pipeline_statistics) = pipeline_statistics {
            pipeline_statistics.collect(&self.device, self.pipeline());
        }
        // Nothing reads the shader modules once the pipeline exists, and the driver keeps a copy
        // of each one's SPIR-V while it lives (title 1: ~1,500 pipelines, 2-5 modules each).
        // Its SPIR-V is kept, so that an evicted pipeline is built again without translating its shaders.
        let mut state = self.state();
        let BuildState { spirv, spv_modules, kept_spirv, .. } = &mut *state;
        for ((spirv, module), kept) in spirv.iter_mut().zip(spv_modules).zip(kept_spirv) {
            module.reset();
            if !spirv.is_empty() {
                *kept = std::mem::take(spirv).iter().flat_map(|word| word.to_le_bytes()).collect();
            }
        }
        drop(state);
        if self.worker_only_build {
            static LOGGED: AtomicU32 = AtomicU32::new(0);
            let elapsed = begin.elapsed();
            if elapsed > Duration::from_millis(100)
                || (elapsed > Duration::from_millis(2)
                    && LOGGED.fetch_add(1, Ordering::SeqCst) < 400)
            {
                log_info!(
                    "Nx2Perf async_pipelines: {:016x} worker emission and driver build {:.1} ms",
                    key.hash_value(),
                    elapsed.as_secs_f64() * 1e3
                );
            }
        }
        Ok(())
    }

    /// What the build's task does in its `try`
    fn build_pipeline(
        &self,
        emit_stages: Option<EmitStages>,
        render_pass_cache: &RenderPassCache,
        fragment_workers: Option<&ThreadWorker>,
    ) -> ShaderResult<()> {
        if let Some(emit_stages) = emit_stages {
            self.emit(emit_stages)?;
        }
        {
            let mut state = self.state();
            let BuildState { spirv, spv_modules, spirv_hashes, .. } = &mut *state;
            for (stage, spirv) in spirv.iter().enumerate() {
                if spirv.is_empty() {
                    continue;
                }
                if self.library_cache.is_some() {
                    // SAFETY: the bytes of the words.
                    let bytes = unsafe {
                        std::slice::from_raw_parts(spirv.as_ptr().cast(), size_of_val(&**spirv))
                    };
                    spirv_hashes[stage] = city_hash128(bytes);
                }
                spv_modules[stage] =
                    build_guest_shader(&self.device, spirv, self.key.unique_hashes[stage + 1]);
            }
        }
        let render_pass =
            render_pass_cache.get(&make_render_pass_key(&self.key.state, &self.device));
        self.validate();
        self.make_pipeline(render_pass, fragment_workers)?;
        Ok(())
    }

    fn validate(&self) {
        let num_images: u32 = self
            .stage_infos
            .iter()
            .map(|info| {
                num_descriptors(&info.texture_buffer_descriptors)
                    + num_descriptors(&info.image_buffer_descriptors)
                    + num_descriptors(&info.texture_descriptors)
                    + num_descriptors(&info.image_descriptors)
            })
            .sum();
        debug_assert!(num_images as usize == self.num_image_elements);
    }
}

impl Shared {
    /// `make_compute` of `MakePipeline`. Their binaries are stored under the graphics key, one key per program.
    fn make_compute(
        &self,
        module: vk::ShaderModule,
        layout: vk::PipelineLayout,
        info: Option<&Info>,
        program: u64,
    ) -> VkResult<vkw::Pipeline> {
        let device = &self.device;
        // The mesh program (stage 0, or mesh_stage after a task program in stage 0) is built as
        // a compute shader, and so is the task program; the draw uses the vertex shader that
        // reads the mesh program's output.
        // Votes, ballots and shuffles span the guest's 32-thread warp, which a driver may split
        // in compute shaders too (RDNA runs them wave64).
        let mut compute_subgroup_size_ci =
            vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
                .required_subgroup_size(GUEST_WARP_SIZE);
        let uses_warp_ops = info.is_some_and(|info| {
            uses_ordered_warp_ops(info) || info.uses_quad_shuffles || info.uses_fswzadd
        });
        let mut stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(c"main");
        if uses_warp_ops
            && device.is_ext_subgroup_size_control_supported()
            && device.is_guest_warp_size_supported(vk::ShaderStageFlags::COMPUTE)
        {
            stage = stage.push_next(&mut compute_subgroup_size_ci);
        }
        let compute_ci = vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout);
        let cache = **self.pipeline_cache;
        match &self.binaries {
            Some(binaries) => binaries.create_compute_pipeline(
                &compute_ci,
                cache,
                graphics_record_key(&self.key) ^ program.wrapping_mul(0x9e37_79b9_7f4a_7c15),
            ),
            None => device.get_logical().create_compute_pipeline(&compute_ci, cache),
        }
    }

    /// The dynamic states of the pipeline
    fn dynamic_states(&self) -> Vec<vk::DynamicState> {
        let (state, device) = (&self.key.state, &self.device);
        let mut dynamic_states = vec![
            vk::DynamicState::VIEWPORT,
            vk::DynamicState::SCISSOR,
            vk::DynamicState::DEPTH_BIAS,
            vk::DynamicState::BLEND_CONSTANTS,
            vk::DynamicState::DEPTH_BOUNDS,
            vk::DynamicState::STENCIL_COMPARE_MASK,
            vk::DynamicState::STENCIL_WRITE_MASK,
            vk::DynamicState::STENCIL_REFERENCE,
            vk::DynamicState::LINE_WIDTH,
        ];
        if state.extended_dynamic_state() != 0 {
            dynamic_states.extend([
                vk::DynamicState::CULL_MODE,
                vk::DynamicState::FRONT_FACE,
                vk::DynamicState::DEPTH_TEST_ENABLE,
                vk::DynamicState::DEPTH_WRITE_ENABLE,
                vk::DynamicState::DEPTH_COMPARE_OP,
                vk::DynamicState::DEPTH_BOUNDS_TEST_ENABLE,
                vk::DynamicState::STENCIL_TEST_ENABLE,
                vk::DynamicState::STENCIL_OP,
                vk::DynamicState::PRIMITIVE_TOPOLOGY,
            ]);

            // VK_DYNAMIC_STATE_VERTEX_INPUT_BINDING_STRIDE_EXT
            if state.dynamic_vertex_input() == 0 {
                dynamic_states.push(vk::DynamicState::VERTEX_INPUT_BINDING_STRIDE);
            }
        }

        // VK_DYNAMIC_STATE_VERTEX_INPUT_EXT
        if state.dynamic_vertex_input() != 0 {
            dynamic_states.push(vk::DynamicState::VERTEX_INPUT_EXT);
        }

        // EDS2 - Core (3 states)
        if state.extended_dynamic_state_2() != 0 {
            dynamic_states.extend([
                vk::DynamicState::DEPTH_BIAS_ENABLE,
                vk::DynamicState::PRIMITIVE_RESTART_ENABLE,
                vk::DynamicState::RASTERIZER_DISCARD_ENABLE,
            ]);
        }

        // EDS2 - LogicOp (granular)
        if state.extended_dynamic_state_2_logic_op() != 0 {
            dynamic_states.push(vk::DynamicState::LOGIC_OP_EXT);
        }

        // EDS3 - Blending (composite: 3 states)
        if state.extended_dynamic_state_3_blend() != 0 {
            dynamic_states.extend([
                vk::DynamicState::COLOR_BLEND_ENABLE_EXT,
                vk::DynamicState::COLOR_BLEND_EQUATION_EXT,
                vk::DynamicState::COLOR_WRITE_MASK_EXT,
            ]);
        }

        // VK_EXT_color_write_enable fallback for fully on/off render targets when EDS3 blending is not available.
        if state.extended_dynamic_state_3_blend() == 0 && state.color_write_enable_dynamic() != 0 {
            dynamic_states.push(vk::DynamicState::COLOR_WRITE_ENABLE_EXT);
        }

        // EDS3 - Enables (composite: per-feature)
        if state.extended_dynamic_state_3_enables() != 0 {
            let enables = [
                (
                    device.supports_dynamic_state3_depth_clamp_enable(),
                    vk::DynamicState::DEPTH_CLAMP_ENABLE_EXT,
                ),
                (
                    device.supports_dynamic_state3_logic_op_enable(),
                    vk::DynamicState::LOGIC_OP_ENABLE_EXT,
                ),
                (
                    device.supports_dynamic_state3_line_rasterization_mode(),
                    vk::DynamicState::LINE_RASTERIZATION_MODE_EXT,
                ),
                (
                    device.supports_dynamic_state3_conservative_rasterization_mode(),
                    vk::DynamicState::CONSERVATIVE_RASTERIZATION_MODE_EXT,
                ),
                (
                    device.supports_dynamic_state3_line_stipple_enable(),
                    vk::DynamicState::LINE_STIPPLE_ENABLE_EXT,
                ),
                (
                    device.supports_dynamic_state3_alpha_to_coverage_enable(),
                    vk::DynamicState::ALPHA_TO_COVERAGE_ENABLE_EXT,
                ),
                (
                    device.supports_dynamic_state3_alpha_to_one_enable(),
                    vk::DynamicState::ALPHA_TO_ONE_ENABLE_EXT,
                ),
            ];
            dynamic_states.extend(
                enables.into_iter().filter_map(|(supported, state)| supported.then_some(state)),
            );
        }

        if self.is_mesh_pipeline() {
            // Mesh pipelines have no vertex input or input assembly.
            dynamic_states.retain(|&state| {
                state != vk::DynamicState::PRIMITIVE_TOPOLOGY
                    && state != vk::DynamicState::PRIMITIVE_RESTART_ENABLE
                    && state != vk::DynamicState::VERTEX_INPUT_EXT
                    && state != vk::DynamicState::VERTEX_INPUT_BINDING_STRIDE
                    && state != vk::DynamicState::PATCH_CONTROL_POINTS_EXT
            });
        }
        dynamic_states
    }

    fn color_blend_attachments(&self) -> Vec<vk::PipelineColorBlendAttachmentState> {
        const MASK_TABLE: [vk::ColorComponentFlags; 4] = [
            vk::ColorComponentFlags::R,
            vk::ColorComponentFlags::G,
            vk::ColorComponentFlags::B,
            vk::ColorComponentFlags::A,
        ];
        let state = &self.key.state;
        (0..num_attachments(state))
            .map(|index| {
                let blend = &state.attachments[index];
                let mut write_mask = vk::ColorComponentFlags::empty();
                for (enabled, component) in blend.mask().into_iter().zip(MASK_TABLE) {
                    if enabled {
                        write_mask |= component;
                    }
                }
                write_mask &= self.color_output_mask(index);
                // Blending is never applied to an integer target: Vulkan ignores the state there, and Metal
                // rejects the pipeline outright for it. Mask it off so every driver builds the same state.
                let format = try_pixel_format_from_render_target_format(RenderTargetFormat(
                    u32::from(state.color_formats[index]),
                ));
                let blend_enabled =
                    blend.enable() != 0 && !format.is_some_and(is_pixel_format_integer);
                vk::PipelineColorBlendAttachmentState::default()
                    .blend_enable(blend_enabled)
                    .src_color_blend_factor(maxwell_to_vk::blend_factor(blend.source_rgb_factor()))
                    .dst_color_blend_factor(maxwell_to_vk::blend_factor(blend.dest_rgb_factor()))
                    .color_blend_op(maxwell_to_vk::blend_equation(blend.equation_rgb()))
                    .src_alpha_blend_factor(maxwell_to_vk::blend_factor(
                        blend.source_alpha_factor(),
                    ))
                    .dst_alpha_blend_factor(maxwell_to_vk::blend_factor(blend.dest_alpha_factor()))
                    .alpha_blend_op(maxwell_to_vk::blend_equation(blend.equation_alpha()))
                    .color_write_mask(write_mask)
            })
            .collect()
    }

    /// Creates the Vulkan pipeline for `render_pass`. A mesh pipeline without VK_EXT_mesh_shader is
    /// built from the mesh emulation's vertex shader as a point, line or triangle list.
    fn make_pipeline(
        &self,
        render_pass: vk::RenderPass,
        fragment_workers: Option<&ThreadWorker>,
    ) -> VkResult<()> {
        let (key, device) = (&self.key, &self.device);
        let state = &key.state;
        let mesh_emulation = self.mesh_emulation.as_ref();
        if self.is_mesh_pipeline()
            && !device.is_ext_mesh_shader_supported()
            && mesh_emulation.is_none()
        {
            return Ok(());
        }
        let build_state = self.state();
        let spv_modules = &build_state.spv_modules;
        let mut built = BuiltPipelines::default();
        if let Some(mesh_emulation) = mesh_emulation {
            let mesh_stage = mesh_emulation.mesh_stage as usize;
            built._mesh_vertex_module = build_shader(device, &mesh_emulation.vertex_spirv);
            built.mesh_compute_pipeline = self.make_compute(
                *spv_modules[mesh_stage],
                self.pipeline_layout,
                Some(&self.stage_infos[mesh_stage]),
                1,
            )?;
            if mesh_emulation.has_task {
                built.task_compute_pipeline = self.make_compute(
                    *spv_modules[0],
                    self.pipeline_layout,
                    Some(&self.stage_infos[0]),
                    2,
                )?;
                built._distribution_module =
                    build_shader(device, &mesh_emulation.distribution_spirv);
                built.distribution_pipeline = self.make_compute(
                    *built._distribution_module,
                    *self.distribution_layout,
                    None,
                    3,
                )?;
            }
        }
        let dynamic = if state.extended_dynamic_state() == 0 {
            state.dynamic_state
        } else {
            DynamicState { raw1: state.dynamic_state.raw1, raw2: 0 }
        };
        let mut vertex_bindings: Vec<vk::VertexInputBindingDescription> = Vec::new();
        let mut vertex_binding_divisors: Vec<vk::VertexInputBindingDivisorDescriptionEXT> =
            Vec::new();
        let mut vertex_attributes: Vec<vk::VertexInputAttributeDescription> = Vec::new();
        if state.dynamic_vertex_input() == 0 {
            let num_vertex_arrays =
                NUM_VERTEX_ARRAYS.min(device.get_max_vertex_input_bindings() as usize);
            for index in 0..num_vertex_arrays {
                let instanced = state.binding_divisors[index] != 0;
                vertex_bindings.push(vk::VertexInputBindingDescription {
                    binding: index as u32,
                    stride: u32::from(state.vertex_strides[index]),
                    input_rate: if instanced {
                        vk::VertexInputRate::INSTANCE
                    } else {
                        vk::VertexInputRate::VERTEX
                    },
                });
                if instanced {
                    vertex_binding_divisors.push(vk::VertexInputBindingDivisorDescriptionEXT {
                        binding: index as u32,
                        divisor: state.binding_divisors[index],
                    });
                }
            }
            for (index, attribute) in state.attributes.iter().enumerate() {
                if attribute.enabled() == 0 || !self.stage_infos[0].loads.generic(index) {
                    continue;
                }
                vertex_attributes.push(vk::VertexInputAttributeDescription {
                    location: index as u32,
                    binding: attribute.buffer(),
                    format: maxwell_to_vk::vertex_format(
                        device,
                        attribute.type_(),
                        attribute.size(),
                    ),
                    offset: attribute.offset(),
                });
            }
        }
        debug_assert!(vertex_attributes.len() <= device.get_max_vertex_input_attributes() as usize);

        let mut input_divisor_ci = vk::PipelineVertexInputDivisorStateCreateInfoEXT::default()
            .vertex_binding_divisors(&vertex_binding_divisors);
        let mut vertex_input_ci = vk::PipelineVertexInputStateCreateInfo::default()
            .vertex_binding_descriptions(&vertex_bindings)
            .vertex_attribute_descriptions(&vertex_attributes);
        if !vertex_binding_divisors.is_empty() {
            vertex_input_ci = vertex_input_ci.push_next(&mut input_divisor_ci);
        }
        let is_mesh = self.is_mesh_pipeline();
        let has_tess_stages = !is_mesh
            && mesh_emulation.is_none()
            && (spv_modules[1].is_some() || spv_modules[2].is_some());
        let mut input_assembly_topology =
            maxwell_to_vk::primitive_topology(device, state.topology());
        if input_assembly_topology == vk::PrimitiveTopology::PATCH_LIST {
            if !has_tess_stages {
                log_warning!("Patch topology used without tessellation, using points");
                input_assembly_topology = vk::PrimitiveTopology::POINT_LIST;
            }
        } else if has_tess_stages {
            // The Vulkan spec requires patch list IA topology be used with tessellation
            // shader stages. Forcing it fixes a crash on some drivers
            log_warning!("Patch topology not used with tessellation, using patch list");
            input_assembly_topology = vk::PrimitiveTopology::PATCH_LIST;
        }
        let is_patch_list = input_assembly_topology == vk::PrimitiveTopology::PATCH_LIST;
        // MoltenVK/Metal always has primitive restart enabled and cannot disable it
        let primitive_restart = device.is_molten_vk()
            || (dynamic.primitive_restart_enable() != 0
                && ((!is_patch_list && device.is_topology_list_primitive_restart_supported())
                    || supports_primitive_restart(input_assembly_topology)
                    || (is_patch_list && device.is_patch_list_primitive_restart_supported())));
        let input_assembly_ci = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(input_assembly_topology)
            .primitive_restart_enable(primitive_restart);
        let tessellation_ci = vk::PipelineTessellationStateCreateInfo::default()
            .patch_control_points(
                (state.patch_control_points_minus_one() + 1)
                    .min(device.get_max_tessellation_patch_size()),
            );
        let swizzles = state.viewport_swizzles.map(unpack_viewport_swizzle);
        let mut swizzle_ci =
            vk::PipelineViewportSwizzleStateCreateInfoNV::default().viewport_swizzles(&swizzles);
        let mut ndc_info = vk::PipelineViewportDepthClipControlCreateInfoEXT::default()
            .negative_one_to_one(state.ndc_minus_one_to_one() != 0);
        let num_viewports = device.get_max_viewports().min(NUM_VIEWPORTS as u32);
        let mut viewport_ci = vk::PipelineViewportStateCreateInfo::default()
            .viewport_count(num_viewports)
            .scissor_count(num_viewports);
        if device.is_nv_viewport_swizzle_supported() {
            viewport_ci = viewport_ci.push_next(&mut swizzle_ci);
        }
        if device.is_ext_depth_clip_control_supported() {
            viewport_ci = viewport_ci.push_next(&mut ndc_info);
        }
        let mut rasterization_ci = vk::PipelineRasterizationStateCreateInfo::default()
            .depth_clamp_enable(self.on_far_plane || dynamic.depth_clamp_disabled() == 0)
            .rasterizer_discard_enable(dynamic.rasterize_enable() == 0)
            .polygon_mode(maxwell_to_vk::polygon_mode(FixedPipelineState::unpack_polygon_mode(
                state.polygon_mode(),
            )))
            .cull_mode(if dynamic.cull_enable() != 0 {
                maxwell_to_vk::cull_face(dynamic.cull_face())
            } else {
                vk::CullModeFlags::NONE
            })
            .front_face(maxwell_to_vk::front_face(dynamic.front_face()))
            .depth_bias_enable(dynamic.depth_bias_enable() != 0)
            .line_width(1.0);
        let smooth_lines_supported =
            device.is_ext_line_rasterization_supported() && device.supports_smooth_lines();
        let stippled_lines_supported = device.is_ext_line_rasterization_supported()
            && device.supports_stippled_rectangular_lines();
        let mut line_state = vk::PipelineRasterizationLineStateCreateInfoEXT::default()
            .line_rasterization_mode(if state.smooth_lines() != 0 && smooth_lines_supported {
                vk::LineRasterizationModeEXT::RECTANGULAR_SMOOTH
            } else {
                vk::LineRasterizationModeEXT::RECTANGULAR
            })
            .stippled_line_enable(dynamic.line_stipple_enable() != 0 && stippled_lines_supported)
            .line_stipple_factor(state.line_stipple_factor)
            .line_stipple_pattern(state.line_stipple_pattern as u16);
        let mut conservative_raster =
            vk::PipelineRasterizationConservativeStateCreateInfoEXT::default()
                .conservative_rasterization_mode(if state.conservative_raster_enable() != 0 {
                    vk::ConservativeRasterizationModeEXT::OVERESTIMATE
                } else {
                    vk::ConservativeRasterizationModeEXT::DISABLED
                })
                .extra_primitive_overestimation_size(0.0);
        let provoking_vertex_mode = if state.provoking_vertex_last() != 0 {
            if device.supports_provoking_vertex_last_mode() {
                vk::ProvokingVertexModeEXT::LAST_VERTEX
            } else {
                vk::ProvokingVertexModeEXT::FIRST_VERTEX
            }
        } else if device.supports_provoking_vertex_first_mode() {
            vk::ProvokingVertexModeEXT::FIRST_VERTEX
        } else {
            vk::ProvokingVertexModeEXT::LAST_VERTEX
        };
        let mut provoking_vertex =
            vk::PipelineRasterizationProvokingVertexStateCreateInfoEXT::default()
                .provoking_vertex_mode(provoking_vertex_mode);

        if is_line(input_assembly_topology) && device.is_ext_line_rasterization_supported() {
            rasterization_ci = rasterization_ci.push_next(&mut line_state);
        }
        if device.is_ext_conservative_rasterization_supported() {
            rasterization_ci = rasterization_ci.push_next(&mut conservative_raster);
        }
        if device.is_ext_provoking_vertex_supported() {
            rasterization_ci = rasterization_ci.push_next(&mut provoking_vertex);
        }

        let supports_alpha_output = self.fragment_has_color0_output;
        let alpha_to_one_supported = device.supports_alpha_to_one();
        let multisample_ci = vk::PipelineMultisampleStateCreateInfo::default()
            .rasterization_samples(maxwell_to_vk::msaa_mode(state.msaa_mode()))
            .sample_shading_enable(SAMPLE_SHADING > 0)
            .min_sample_shading(SAMPLE_SHADING as f32 / 100.0)
            .alpha_to_coverage_enable(
                supports_alpha_output && state.alpha_to_coverage_enabled() != 0,
            )
            .alpha_to_one_enable(
                supports_alpha_output
                    && alpha_to_one_supported
                    && state.alpha_to_one_enabled() != 0,
            );
        let depth_stencil_ci = vk::PipelineDepthStencilStateCreateInfo::default()
            .depth_test_enable(dynamic.depth_test_enable() != 0)
            .depth_write_enable(dynamic.depth_write_enable() != 0)
            .depth_compare_op(if dynamic.depth_test_enable() != 0 {
                maxwell_to_vk::comparison_op(dynamic.depth_test_func())
            } else {
                vk::CompareOp::ALWAYS
            })
            .depth_bounds_test_enable(
                dynamic.depth_bounds_enable() != 0 && device.is_depth_bounds_supported(),
            )
            .stencil_test_enable(dynamic.stencil_enable() != 0)
            .front(get_stencil_face_state(dynamic.front()))
            .back(get_stencil_face_state(dynamic.back()))
            .min_depth_bounds(state.depth_bounds_min as f32)
            .max_depth_bounds(state.depth_bounds_max as f32);
        if dynamic.depth_bounds_enable() != 0 && !device.is_depth_bounds_supported() {
            log_warning!("Depth bounds is enabled but not supported");
        }
        let cb_attachments = self.color_blend_attachments();
        let color_blend_ci = vk::PipelineColorBlendStateCreateInfo::default()
            .logic_op_enable(dynamic.logic_op_enable() != 0)
            .logic_op(vk::LogicOp::from_raw(dynamic.logic_op().cast_signed()))
            .attachments(&cb_attachments);
        let dynamic_states = self.dynamic_states();
        let dynamic_state_ci =
            vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic_states);
        let subgroup_size_ci = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
            .required_subgroup_size(GUEST_WARP_SIZE);
        let mut shader_stages: Vec<vk::PipelineShaderStageCreateInfo<'_>> = Vec::new();
        let mut stage_spirv_hashes: Vec<[u64; 2]> = Vec::new();
        let mut stage_shader_names: Vec<u64> = Vec::new();
        for (stage, info) in self.stage_infos.iter().enumerate() {
            if spv_modules[stage].is_null() {
                continue;
            }
            if mesh_emulation.is_some_and(|mesh_emulation| {
                mesh_emulation.has_task && stage == mesh_emulation.mesh_stage as usize
            }) {
                continue; // the mesh program runs as a compute shader
            }
            // Mesh emulation: stage 0 is the vertex shader reading the compute pass's output.
            let emulated_vertex = mesh_emulation.is_some() && stage == 0;
            let stage_flag = if emulated_vertex {
                vk::ShaderStageFlags::VERTEX
            } else {
                stage_flag(info, maxwell_to_vk::shader_stage(stage_from_index(stage)))
            };
            // Votes, ballots and shuffles span the guest's 32-thread warp. A driver free to pick a
            // narrower subgroup (Intel runs mesh shaders SIMD16) splits the warp and breaks them.
            let uses_warp_ops = info.demoted_conditional_barrier || uses_ordered_warp_ops(info);
            let force_warp_size = !emulated_vertex
                && uses_warp_ops
                && device.is_ext_subgroup_size_control_supported()
                && device.is_guest_warp_size_supported(stage_flag);
            let mut shader_stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(stage_flag)
                .module(if emulated_vertex {
                    *built._mesh_vertex_module
                } else {
                    *spv_modules[stage]
                })
                .name(c"main");
            if force_warp_size {
                // Stages share the structure, which ends the chain.
                shader_stage.p_next = (&raw const subgroup_size_ci).cast();
            }
            shader_stages.push(shader_stage);
            stage_spirv_hashes.push(build_state.spirv_hashes[stage]);
            stage_shader_names.push(key.unique_hashes[stage + 1]);
        }
        // Mesh emulation draws a plain point, line or triangle list without vertex attributes.
        let emulation_vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
        let emulation_corners =
            mesh_emulation.map_or(3, |mesh_emulation| mesh_emulation.primitive_vertices);
        let emulation_input_assembly = vk::PipelineInputAssemblyStateCreateInfo::default()
            .topology(match emulation_corners {
                1 => vk::PrimitiveTopology::POINT_LIST,
                2 => vk::PrimitiveTopology::LINE_LIST,
                _ => vk::PrimitiveTopology::TRIANGLE_LIST,
            })
            .primitive_restart_enable(false);
        let mut flags = vk::PipelineCreateFlags::empty();
        if device.is_khr_pipeline_executable_properties_enabled() && settings::RENDERER_DEBUG {
            flags |= vk::PipelineCreateFlags::CAPTURE_STATISTICS_KHR;
        }
        if self.uses_descriptor_buffer {
            flags |= vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT;
        }

        let unoptimized = flags.contains(vk::PipelineCreateFlags::DISABLE_OPTIMIZATION);
        let trace_begin = Instant::now();
        let key_hash = key.hash_value();
        trace_pipeline_build("BEGIN", "graphics", key_hash, &key.unique_hashes, unoptimized, None);
        let mut pipeline_ci = vk::GraphicsPipelineCreateInfo::default()
            .flags(flags)
            .stages(&shader_stages)
            .viewport_state(&viewport_ci)
            .rasterization_state(&rasterization_ci)
            .multisample_state(&multisample_ci)
            .depth_stencil_state(&depth_stencil_ci)
            .color_blend_state(&color_blend_ci)
            .dynamic_state(&dynamic_state_ci)
            .layout(self.pipeline_layout)
            .render_pass(render_pass)
            .subpass(0);
        if mesh_emulation.is_some() {
            pipeline_ci = pipeline_ci
                .vertex_input_state(&emulation_vertex_input)
                .input_assembly_state(&emulation_input_assembly);
        } else if !is_mesh {
            pipeline_ci = pipeline_ci
                .vertex_input_state(&vertex_input_ci)
                .input_assembly_state(&input_assembly_ci);
        }
        if !is_mesh {
            pipeline_ci = pipeline_ci.tessellation_state(&tessellation_ci);
        }
        let logical = device.get_logical();
        let cache = **self.pipeline_cache;
        let gpl_vertex_fragment = !is_mesh
            && matches!(
                &*shader_stages,
                [vertex, fragment]
                    if vertex.stage == vk::ShaderStageFlags::VERTEX
                        && fragment.stage == vk::ShaderStageFlags::FRAGMENT
            );
        let gpl_mesh_fragment = is_mesh
            && mesh_emulation.is_none()
            && (matches!(
                &*shader_stages,
                [mesh, fragment]
                    if mesh.stage == vk::ShaderStageFlags::MESH_EXT
                        && fragment.stage == vk::ShaderStageFlags::FRAGMENT
            ) || matches!(
                &*shader_stages,
                [task, mesh, fragment]
                    if task.stage == vk::ShaderStageFlags::TASK_EXT
                        && mesh.stage == vk::ShaderStageFlags::MESH_EXT
                        && fragment.stage == vk::ShaderStageFlags::FRAGMENT
            ));
        if let Some(fragment_workers) = fragment_workers
            && self.binaries.is_none()
            && mesh_emulation.is_none()
            && state.xfb_enabled() == 0
            && (rasterization_ci.rasterizer_discard_enable == vk::FALSE
                || state.extended_dynamic_state_2() != 0)
            && (gpl_vertex_fragment || gpl_mesh_fragment)
        {
            // SAFETY: what the info points to lives in this function, with matching stage slices.
            let linked = unsafe {
                build_fast_linked_graphics_pipeline(
                    logical,
                    cache,
                    &pipeline_ci,
                    fragment_workers,
                    self.library_cache.as_deref(),
                    &stage_spirv_hashes,
                    &stage_shader_names,
                    is_mesh,
                )
            };
            match linked {
                Ok(linked) => {
                    built._gpl_libraries = linked.libraries;
                    built.pipeline = linked.pipeline;
                }
                Err(vk::Result::ERROR_DEVICE_LOST) => return Err(vk::Result::ERROR_DEVICE_LOST),
                Err(result) => {
                    if let Some(library_cache) = &self.library_cache {
                        library_cache.record_fallback();
                    }
                    log_warning!(
                        "Fast-linking graphics pipeline {key_hash:016x} failed ({result}); building \
                         it whole"
                    );
                }
            }
        }
        if built.pipeline.is_null() {
            built.pipeline = match &self.binaries {
                Some(binaries) => binaries.create_graphics_pipeline(
                    &pipeline_ci,
                    cache,
                    graphics_record_key(key),
                )?,
                None => logical.create_graphics_pipeline(&pipeline_ci, cache)?,
            };
        }
        trace_pipeline_build(
            "END",
            "graphics",
            key_hash,
            &key.unique_hashes,
            unoptimized,
            Some(trace_begin.elapsed().as_secs_f64() * 1e3),
        );
        drop(build_state);
        let _ = self.built.set(built);
        Ok(())
    }
}

#[derive(Clone, Copy, Debug)]
pub struct SampledImage {
    pub stage: u32,
    pub tic: u32,
    pub id: ImageViewId,
    pub sampler: SamplerId,
}

/// Why `takes_delta_draws` is false (diagnostics).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum DeltaBlocker {
    #[default]
    None,
    WritesImages,
    Mesh,
    NotConfigured,
    Count,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ComputedHandleKind {
    TextureBuffer,
    ImageBuffer,
    Texture,
    Image,
}

/// A descriptor whose handles the captured Configure computed at draw time: the descriptor
/// (stage, kind, index in its list) and its elements' values, count of
/// them from `delta_computed_values[first_value]`.
#[derive(Clone, Copy)]
struct ComputedHandle {
    stage: u8,
    kind: ComputedHandleKind,
    descriptor: u16,
    count: u32,
    first_value: u32,
}

#[derive(Default)]
struct ComputedHandles {
    handles: Vec<ComputedHandle>,
    values: Vec<u32>,
}

/// One constant-buffer slice snapshotted into `RenderInlineRing` on `GPUBack` for deferred handle
/// reading on `GPURender` (`BackHalf::InlineCbufSlice` in the upstream reference).
#[derive(Clone, Copy, Debug, Default)]
pub struct InlineCbufSlice {
    pub gpu_begin: GPUVAddr,
    pub size: u32,
    pub ring_offset: u32,
}

/// `GraphicsPipeline::BackHalf`: GPUBack-prepared graphics draw packet played by `GPURender`.
#[derive(Default)]
pub struct GraphicsBackHalf {
    pub commands: CommandArena,
    pub stamp: u64,
    pub ensure_vertex_mask: u32,
    pub channel_id: usize,
    pub inline_ring_end: u64,
    pub handles_deferred: bool,
    pub inline_cbuf_count: u8,
    pub inline_cbuf_slices: [InlineCbufSlice; 8],
    pub handles: Vec<u32>,
    pub entries: Vec<DescriptorUpdateEntry>,
    pub stream_uniforms: Vec<DeferredStreamUniform>,
    pub stage_entries: [(u32, u32); NUM_STAGES],
}

impl GraphicsBackHalf {
    pub fn clear(&mut self) {
        self.commands.clear();
        self.stamp = 0;
        self.ensure_vertex_mask = 0;
        self.channel_id = 0;
        self.inline_ring_end = 0;
        self.handles_deferred = false;
        self.inline_cbuf_count = 0;
        self.handles.clear();
        self.entries.clear();
        self.stream_uniforms.clear();
        self.stage_entries = [(0, 0); NUM_STAGES];
    }
}

/// One constant-buffer span watched by `BackHalfCaches` (`vk_graphics_pipeline.h:BackCacheCbuf`).
#[derive(Clone, Copy)]
struct BackCacheCbuf {
    stage: u8,
    slot: u8,
    single_page: bool,
    gpu_addr: GPUVAddr,
    dev_addr: DAddr,
    size: u32,
    watch_size: u32,
}

#[derive(Default)]
struct BackCbufSnapshot {
    valid: bool,
    engine: usize,
    memory_id: usize,
    channel_id: usize,
    host_serial: u64,
    map_serial: u64,
    deletions: u64,
    ext_cpu_serial: u64,
    tracked_write_serial: u64,
    gpu_serial: u64,
    sync_serial: u64,
    root_tables_serial: u64,
    draw_generation: u64,
    cb_write_serial: u64,
    cbufs: Vec<BackCacheCbuf>,
}

#[derive(Default)]
struct DirectHandleMemo {
    valid: bool,
    root_tables_loaded: bool,
    engine: usize,
    memory_id: usize,
    channel_id: usize,
    map_serial: u64,
    direct_clear_serial: u64,
    gpu_written_gen: u64,
    engine_written_gen: u64,
    uncached_serial: u64,
    count: u8,
    slots: [(u8, u8, bool, GPUVAddr, u32); 4],
    root_stage_mask: u8,
    root_range_count: u8,
    root_ranges: [(u32, u32); 4],
}

/// Per-pipeline `GPUBack`-exclusive caches (`ssbo_back_cache` + `back_cache` handles,
/// `vk_graphics_pipeline.cpp:1220-1735`), stored in `PipelineCache` so `GPUBack` mutates them
/// without aliasing `GPURender`'s `&mut GraphicsPipeline`.
#[derive(Default)]
pub struct BackHalfCaches {
    ssbo: BackCbufSnapshot,
    ssbo_bindings: Vec<(u8, u8, bool, crate::buffer_cache::buffer_cache_base::Binding)>,
    ssbo_bindings_valid: bool,
    handles_snap: BackCbufSnapshot,
    direct_handles: DirectHandleMemo,
    handles: Vec<u32>,
}

/// Immutable graphics pipeline metadata read by `GPUBack::configure_back` without borrowing
/// `GPURender`'s `&mut GraphicsPipeline`.
pub struct GraphicsBackSpec {
    shared: Arc<Shared>,
    spec: Spec,
    pipeline_id: usize,
    enabled_uniform_buffer_masks: [u32; NUM_STAGES],
    uniform_buffer_sizes: Arc<UniformBufferSizes>,
    texture_is_storage_ptr: Vec<bool>,
    stage_texture_ptr_base: [usize; NUM_STAGES],
    any_texture_is_storage_ptr: bool,
    has_any_ssbo: bool,
    ssbo_has_indirect: bool,
    back_has_indirect_reads: bool,
    ssbo_stages_mask: u8,
    ssbo_only_cbufs: [u32; NUM_STAGES],
    ssbo_only_cbuf_ranges: SlotRanges,
    handle_cbuf_stages_mask: u8,
    handle_only_cbufs: [u32; NUM_STAGES],
    handle_only_cbuf_ranges: SlotRanges,
    handle_ssbo_mask: [u64; NUM_STAGES],
    handle_cache_eligible: bool,
    pub has_dynamic_vertex_input: bool,
    pub is_mesh_pipeline: bool,
    pub handle_constant_buffers: [u32; NUM_STAGES],
    pub handle_ranges: SlotRanges,
}

/// Synthetic GPU VA base used in `InlineCbufSlice` when snapshotting `Maxwell3D::root_tables`
/// (bank 17) into `RenderInlineRing` for deferred handle evaluation on `GPURender`.
const ROOT_TABLE_INLINE_BASE: GPUVAddr = 0xFFFF_0000_0000_0000;

impl GraphicsBackSpec {
    #[expect(clippy::too_many_arguments)]
    fn cbufs_unchanged(
        saved_cbufs: &[BackCacheCbuf],
        maxwell3d: &Maxwell3D,
        buffer_cache: &BufferCache,
        buffer_runtime: &mut crate::renderer_vulkan::vk_buffer_cache::Runtime<'_>,
        has_owed: bool,
        saved_gpu: u64,
        saved_tracked: u64,
        saved_cb: u64,
        saved_draw_gen: u64,
        gpu_serial: u64,
        ext_cpu_serial: u64,
        tracked_write_serial: u64,
        cb_write_serial: u64,
        draw_gen: u64,
        delta: Option<&nx2_gpu::nx2_fast_draw::Delta>,
    ) -> bool {
        let gpu_changed = saved_gpu != gpu_serial;
        let no_cb_writes = saved_cb == cb_write_serial;
        let no_tracked_writes = saved_tracked == tracked_write_serial;
        let check_writes = !no_cb_writes || !no_tracked_writes;
        let consecutive_delta =
            saved_draw_gen + 1 == draw_gen && delta.is_some_and(|d| !d.no_uniform_keeps);
        let device_memory = buffer_cache.device_memory();
        for snap in saved_cbufs {
            let cbuf = &maxwell3d.state.shader_stages[snap.stage as usize].const_buffers
                [snap.slot as usize];
            let cur_size = if cbuf.enabled { cbuf.size } else { 0 };
            let cur_addr = if cbuf.enabled { cbuf.address } else { 0 };
            if cur_size != snap.size || cur_addr != snap.gpu_addr {
                return false;
            }
            if cur_size != 0 && snap.watch_size != 0 {
                if !snap.single_page
                    || !device_memory.is_range_cached(snap.dev_addr, snap.watch_size as usize)
                    || (has_owed
                        && buffer_runtime.nx2_owes(snap.dev_addr, u64::from(snap.watch_size)))
                {
                    return false;
                }
                if check_writes || gpu_changed {
                    let c_begin = snap.dev_addr;
                    let c_end = c_begin + u64::from(snap.watch_size);
                    if gpu_changed
                        && crate::buffer_cache::nx2::nx2_may_be_gpu_written(
                            c_begin,
                            u64::from(snap.watch_size),
                        )
                    {
                        return false;
                    }
                    if !no_tracked_writes
                        && !buffer_cache.clean_since(
                            ext_cpu_serial,
                            saved_tracked,
                            c_begin,
                            u64::from(snap.watch_size),
                        )
                    {
                        return false;
                    }
                    if !no_cb_writes {
                        if consecutive_delta {
                            let d = delta.expect("checked above");
                            for w in 0..d.num_device_writes as usize {
                                if d.device_begin[w] < c_end && c_begin < d.device_end[w] {
                                    return false;
                                }
                            }
                        } else if !nx2_gpu::nx2_fast_draw::device_writes_clean_since(
                            saved_cb, c_begin, c_end,
                        ) {
                            return false;
                        }
                    }
                }
            }
        }
        true
    }

    /// Captures cbuf snapshots for `cbufs_unchanged`. Returns `true` when every non-empty
    /// single-page cbuf was already write-watched before the caller read its bytes; otherwise arms
    /// watches for the uncached pages and returns `false` so the next draw caches after the
    /// `SeqCst` watch fence.
    fn capture_cbuf_snapshots(
        stages_mask: u8,
        cbufs_masks: &[u32; NUM_STAGES],
        cbuf_ranges: &SlotRanges,
        maxwell3d: &Maxwell3D,
        gpu_memory: &MemoryManager,
        buffer_cache: &mut BufferCache,
        map_serial: u64,
        out: &mut Vec<BackCacheCbuf>,
    ) -> bool {
        const PAGE_SIZE: u64 = 0x1000;
        const PAGE_MASK: u64 = PAGE_SIZE - 1;
        out.clear();
        let mut all_watched = true;
        let mut sm = stages_mask;
        while sm != 0 {
            let stage = sm.trailing_zeros() as usize;
            sm &= sm - 1;
            let mask = cbufs_masks[stage] & ((1u32 << MAX_CONST_BUFFERS) - 1);
            let cbufs = &maxwell3d.state.shader_stages[stage].const_buffers;
            let mut bits = mask;
            while bits != 0 {
                let slot = bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let cbuf = &cbufs[slot];
                let csize = if cbuf.enabled { cbuf.size } else { 0 };
                let caddr = if cbuf.enabled { cbuf.address } else { 0 };
                let mut single_page = false;
                let mut dev_addr = 0;
                let mut watch_size = csize;
                if csize != 0 {
                    let (r_begin, r_end) = cbuf_ranges[stage][slot];
                    let w_begin = if r_begin < r_end && r_begin < csize { r_begin } else { 0 };
                    let w_end = if r_begin < r_end { r_end.min(csize) } else { csize };
                    watch_size = w_end.saturating_sub(w_begin);
                    let w_addr = caddr + u64::from(w_begin);
                    if watch_size == 0 {
                        single_page = true;
                    } else if u64::from(watch_size) <= PAGE_SIZE - (w_addr & PAGE_MASK)
                        && let Some(dev_page) = buffer_cache.lookup_gpu_page_device_fast(
                            gpu_memory,
                            w_addr & !PAGE_MASK,
                            map_serial,
                        )
                    {
                        single_page = true;
                        dev_addr = dev_page + (w_addr & PAGE_MASK);
                        if !buffer_cache
                            .device_memory()
                            .is_range_cached(dev_addr, watch_size as usize)
                        {
                            buffer_cache.watch_cbuf_snapshot_page(dev_addr);
                            all_watched = false;
                        }
                    }
                }
                out.push(BackCacheCbuf {
                    stage: stage as u8,
                    slot: slot as u8,
                    single_page,
                    gpu_addr: caddr,
                    dev_addr,
                    size: csize,
                    watch_size,
                });
            }
        }
        all_watched
    }

    /// `GraphicsPipeline::ConfigureBack` (`vk_graphics_pipeline.cpp:1206-1775`): binds buffers,
    /// reads texture/image handles (with `ssbo_back_cache` + `back_cache` reuse and fast GPU-page
    /// TLB lookups), and captures per-stage descriptor entries + `BufferArena` commands on
    /// `GPUBack` without touching `Scheduler` or `TextureCache`.
    #[expect(clippy::too_many_arguments)]
    pub fn configure_back(
        &self,
        maxwell3d: &mut Maxwell3D,
        gpu_memory: &MemoryManager,
        buffer_cache: &mut BufferCache,
        buffer_runtime: &mut crate::renderer_vulkan::vk_buffer_cache::Runtime<'_>,
        caches: &mut BackHalfCaches,
        delta: Option<&nx2_gpu::nx2_fast_draw::Delta>,
        is_indexed: bool,
        half: &mut GraphicsBackHalf,
    ) {
        half.handles.clear();
        half.entries.clear();
        half.stream_uniforms.clear();
        half.stage_entries = [(0, 0); NUM_STAGES];
        half.handles_deferred = false;
        half.inline_cbuf_count = 0;
        half.inline_ring_end = 0;
        let inline_ring_start = buffer_runtime.inline_ring_write_pos();
        buffer_cache.set_uniform_buffers_state(
            &self.enabled_uniform_buffer_masks,
            &self.uniform_buffer_sizes,
        );

        let channel_id = buffer_cache.current_channel_id();
        half.channel_id = channel_id;
        let same_ssbo_pipeline =
            buffer_cache.last_graphics_storage_pipeline() == Some(self.pipeline_id);
        let num_image_elements = self.shared.num_image_elements;
        let mut skip_storage_update = false;
        let mut capture_ssbo_bindings = false;
        let mut deletions = u64::MAX;
        if num_image_elements == 0 && !self.has_any_ssbo && same_ssbo_pipeline {
            skip_storage_update = true;
        } else {
            let engine = std::ptr::from_ref::<Maxwell3D>(maxwell3d) as usize;
            let memory_id = gpu_memory.get_id();
            let host_serial = gpu_memory.host_pointer_serial();
            let map_serial = gpu_memory.map_serial();
            deletions = buffer_cache.buffer_deletions();
            let ext_cpu_serial = buffer_cache.external_cpu_dirty_serial();
            let tracked_write_serial = buffer_cache.tracked_write_serial();
            let gpu_serial = buffer_cache.gpu_dirty_serial();
            let sync_serial = nx2_gpu::nx2_fast_draw::sync_serial();
            let draw_gen = buffer_cache.draw_generation();
            let cb_write_serial = nx2_gpu::nx2_fast_draw::device_write_serial();
            let root_tables_serial = maxwell3d.root_tables.serial;
            let has_owed = buffer_cache.nx2_has_owed(buffer_runtime);

            if !self.has_any_ssbo {
                if same_ssbo_pipeline {
                    skip_storage_update = true;
                }
            } else if same_ssbo_pipeline || (!self.ssbo_has_indirect && caches.ssbo_bindings_valid)
            {
                let snap = &mut caches.ssbo;
                if snap.valid
                    && snap.engine == engine
                    && snap.memory_id == memory_id
                    && snap.channel_id == channel_id
                    && snap.host_serial == host_serial
                    && snap.map_serial == map_serial
                    && snap.deletions == deletions
                    && snap.ext_cpu_serial == ext_cpu_serial
                    && snap.sync_serial == sync_serial
                    && snap.root_tables_serial == root_tables_serial
                {
                    let gpu_changed = snap.gpu_serial != gpu_serial;
                    if (!self.ssbo_has_indirect || !gpu_changed)
                        && Self::cbufs_unchanged(
                            &snap.cbufs,
                            maxwell3d,
                            buffer_cache,
                            buffer_runtime,
                            has_owed,
                            snap.gpu_serial,
                            snap.tracked_write_serial,
                            snap.cb_write_serial,
                            snap.draw_generation,
                            gpu_serial,
                            ext_cpu_serial,
                            tracked_write_serial,
                            cb_write_serial,
                            draw_gen,
                            delta,
                        )
                        && (!self.ssbo_has_indirect
                            || buffer_cache.all_graphics_storage_clean_since(
                                buffer_runtime,
                                has_owed,
                                ext_cpu_serial,
                                snap.tracked_write_serial,
                                snap.cb_write_serial,
                            ))
                    {
                        if !same_ssbo_pipeline {
                            buffer_cache.restore_graphics_storage_buffers(
                                buffer_runtime,
                                &caches.ssbo_bindings,
                            );
                        }
                        skip_storage_update = true;
                        snap.gpu_serial = gpu_serial;
                        snap.draw_generation = draw_gen;
                        snap.tracked_write_serial = tracked_write_serial;
                        snap.cb_write_serial = cb_write_serial;
                    }
                }
            }
            if !skip_storage_update {
                for stage in self.spec.stages() {
                    buffer_cache.unbind_graphics_storage_buffers(buffer_runtime, stage);
                    let info = &self.shared.stage_infos[stage];
                    if self.spec.has_storage_buffers {
                        for (ssbo_index, desc) in
                            info.storage_buffers_descriptors.iter().enumerate()
                        {
                            debug_assert!(desc.count == 1);
                            buffer_cache.bind_graphics_storage_buffer(
                                buffer_runtime,
                                maxwell3d,
                                gpu_memory,
                                stage,
                                ssbo_index,
                                desc.cbuf_index,
                                desc.cbuf_offset,
                                desc.is_written,
                                desc.indirect_offset,
                                desc.is_bindless_cbuf,
                            );
                        }
                    }
                }
                if self.has_any_ssbo {
                    let snap = &mut caches.ssbo;
                    let all_watched = Self::capture_cbuf_snapshots(
                        self.ssbo_stages_mask,
                        &self.ssbo_only_cbufs,
                        &self.ssbo_only_cbuf_ranges,
                        maxwell3d,
                        gpu_memory,
                        buffer_cache,
                        map_serial,
                        &mut snap.cbufs,
                    );
                    snap.engine = engine;
                    snap.memory_id = memory_id;
                    snap.channel_id = channel_id;
                    snap.host_serial = host_serial;
                    snap.map_serial = map_serial;
                    snap.deletions = deletions;
                    snap.ext_cpu_serial = ext_cpu_serial;
                    snap.tracked_write_serial = tracked_write_serial;
                    snap.gpu_serial = gpu_serial;
                    snap.sync_serial = sync_serial;
                    snap.draw_generation = draw_gen;
                    snap.cb_write_serial = cb_write_serial;
                    snap.root_tables_serial = root_tables_serial;
                    snap.valid = all_watched;
                    caches.ssbo_bindings_valid = false;
                    capture_ssbo_bindings = all_watched && !self.ssbo_has_indirect;
                }
            }

            let mut cache_hit = false;
            if num_image_elements != 0 && self.handle_cache_eligible {
                let snap = &mut caches.handles_snap;
                if snap.valid
                    && snap.engine == engine
                    && snap.memory_id == memory_id
                    && snap.channel_id == channel_id
                    && snap.host_serial == host_serial
                    && snap.map_serial == map_serial
                    && snap.deletions == deletions
                    && snap.ext_cpu_serial == ext_cpu_serial
                    && snap.sync_serial == sync_serial
                    && snap.root_tables_serial == root_tables_serial
                {
                    let gpu_changed = snap.gpu_serial != gpu_serial;
                    let can_check_indirect =
                        !self.back_has_indirect_reads || (!gpu_changed && same_ssbo_pipeline);
                    if can_check_indirect
                        && Self::cbufs_unchanged(
                            &snap.cbufs,
                            maxwell3d,
                            buffer_cache,
                            buffer_runtime,
                            has_owed,
                            snap.gpu_serial,
                            snap.tracked_write_serial,
                            snap.cb_write_serial,
                            snap.draw_generation,
                            gpu_serial,
                            ext_cpu_serial,
                            tracked_write_serial,
                            cb_write_serial,
                            draw_gen,
                            delta,
                        )
                        && (!self.back_has_indirect_reads
                            || buffer_cache.all_graphics_storage_clean_since(
                                buffer_runtime,
                                has_owed,
                                ext_cpu_serial,
                                snap.tracked_write_serial,
                                snap.cb_write_serial,
                            ))
                    {
                        cache_hit = true;
                        snap.gpu_serial = gpu_serial;
                        snap.draw_generation = draw_gen;
                        snap.tracked_write_serial = tracked_write_serial;
                        snap.cb_write_serial = cb_write_serial;
                    }
                }
            }

            if cache_hit {
                half.handles.extend_from_slice(&caches.handles);
            } else if num_image_elements != 0 {
                const MAX_INLINE_HANDLE_CBUF_BYTES: u32 = 16384;
                let mut can_defer_handles = buffer_runtime.has_render_inline();
                if can_defer_handles
                    && self.back_has_indirect_reads
                    && (self.ssbo_has_indirect
                        || !buffer_cache.can_defer_indirect_handles(
                            buffer_runtime,
                            has_owed,
                            &self.handle_ssbo_mask,
                        ))
                {
                    can_defer_handles = false;
                }
                if can_defer_handles {
                    let direct_clear_serial = buffer_cache.deferred_direct_pages.clear_serial();
                    let gpu_written_gen = crate::buffer_cache::nx2::nx2_gpu_written_generation();
                    let engine_written_gen = buffer_cache.engine_written_pages.generation();
                    let uncached_serial = buffer_cache.device_memory().uncached_serial();
                    let dm = &caches.direct_handles;
                    let direct_memo_hit = dm.valid
                        && !has_owed
                        && dm.root_tables_loaded == maxwell3d.root_tables.loaded
                        && dm.engine == engine
                        && dm.memory_id == memory_id
                        && dm.channel_id == channel_id
                        && dm.map_serial == map_serial
                        && dm.direct_clear_serial == direct_clear_serial
                        && dm.gpu_written_gen == gpu_written_gen
                        && dm.engine_written_gen == engine_written_gen
                        && dm.uncached_serial == uncached_serial
                        && (dm.root_stage_mask == 0 || {
                            let mut rmask = dm.root_stage_mask;
                            let mut ok = true;
                            while rmask != 0 {
                                let st = rmask.trailing_zeros() as usize;
                                rmask &= rmask - 1;
                                if maxwell3d.state.shader_stages[st].const_buffers[17].enabled {
                                    ok = false;
                                    break;
                                }
                            }
                            ok
                        })
                        && dm.slots[..dm.count as usize].iter().all(|&(st, sl, en, addr, sz)| {
                            let cbuf = &maxwell3d.state.shader_stages[st as usize].const_buffers
                                [sl as usize];
                            cbuf.enabled == en && cbuf.address == addr && cbuf.size == sz
                        });
                    if direct_memo_hit {
                        if dm.root_range_count != 0 {
                            let tables = &maxwell3d.root_tables.tables;
                            let total_bytes = size_of_val(tables) as u32;
                            // SAFETY: `tables` is POD `[u32; 64]` x 8 and recorded ranges satisfy
                            // `w_begin + watch_size <= total_bytes`.
                            let src_bytes = unsafe {
                                std::slice::from_raw_parts(
                                    std::ptr::from_ref(tables).cast::<u8>(),
                                    total_bytes as usize,
                                )
                            };
                            for &(w_begin, watch_size) in
                                &dm.root_ranges[..dm.root_range_count as usize]
                            {
                                if (half.inline_cbuf_count as usize)
                                    >= half.inline_cbuf_slices.len()
                                {
                                    can_defer_handles = false;
                                    break;
                                }
                                let Some((dst, ring_offset)) =
                                    buffer_runtime.alloc_render_inline(watch_size)
                                else {
                                    can_defer_handles = false;
                                    break;
                                };
                                dst.copy_from_slice(
                                    &src_bytes[w_begin as usize..(w_begin + watch_size) as usize],
                                );
                                let idx = half.inline_cbuf_count as usize;
                                half.inline_cbuf_slices[idx] = InlineCbufSlice {
                                    gpu_begin: ROOT_TABLE_INLINE_BASE + u64::from(w_begin),
                                    size: watch_size,
                                    ring_offset,
                                };
                                half.inline_cbuf_count += 1;
                            }
                        }
                    } else {
                        let mut memo_slots = [(0u8, 0u8, false, 0u64, 0u32); 4];
                        let mut memo_count = 0usize;
                        let mut root_stage_mask = 0u8;
                        let mut root_ranges = [(0u32, 0u32); 4];
                        let mut root_range_count = 0usize;
                        let mut non_root_inlined = false;
                        let mut memo_eligible = !has_owed;
                        let mut stages = self.handle_cbuf_stages_mask;
                        'defer_handles: while stages != 0 {
                            let stage = stages.trailing_zeros() as usize;
                            stages &= stages - 1;
                            let mut mask =
                                self.handle_only_cbufs[stage] & ((1u32 << MAX_CONST_BUFFERS) - 1);
                            let cbufs = &maxwell3d.state.shader_stages[stage].const_buffers;
                            while mask != 0 {
                                let slot = mask.trailing_zeros() as usize;
                                mask &= mask - 1;
                                let cbuf = &cbufs[slot];
                                if slot == 17 && !cbuf.enabled && maxwell3d.root_tables.loaded {
                                    root_stage_mask |= 1u8 << stage;
                                    let tables = &maxwell3d.root_tables.tables;
                                    let total_bytes = size_of_val(tables) as u32;
                                    let (r_begin, r_end) =
                                        self.handle_only_cbuf_ranges[stage][slot];
                                    let w_begin = if r_begin < r_end && r_begin < total_bytes {
                                        r_begin
                                    } else {
                                        0
                                    };
                                    let w_end = if r_begin < r_end {
                                        r_end.min(total_bytes)
                                    } else {
                                        total_bytes
                                    };
                                    let watch_size = w_end.saturating_sub(w_begin);
                                    if watch_size == 0 {
                                        continue;
                                    }
                                    if (half.inline_cbuf_count as usize)
                                        >= half.inline_cbuf_slices.len()
                                    {
                                        can_defer_handles = false;
                                        break 'defer_handles;
                                    }
                                    let slice_begin = ROOT_TABLE_INLINE_BASE + u64::from(w_begin);
                                    let slice_end = slice_begin + u64::from(watch_size);
                                    let already_inlined = half.inline_cbuf_slices
                                        [..half.inline_cbuf_count as usize]
                                        .iter()
                                        .any(|s| {
                                            slice_begin >= s.gpu_begin
                                                && slice_end <= s.gpu_begin + u64::from(s.size)
                                        });
                                    if already_inlined {
                                        continue;
                                    }
                                    let Some((dst, ring_offset)) =
                                        buffer_runtime.alloc_render_inline(watch_size)
                                    else {
                                        can_defer_handles = false;
                                        break 'defer_handles;
                                    };
                                    // SAFETY: `tables` is POD `[u32; 64]` x 8 and `w_begin + watch_size <= total_bytes`.
                                    let src_bytes = unsafe {
                                        std::slice::from_raw_parts(
                                            std::ptr::from_ref(tables).cast::<u8>(),
                                            total_bytes as usize,
                                        )
                                    };
                                    dst.copy_from_slice(
                                        &src_bytes
                                            [w_begin as usize..(w_begin + watch_size) as usize],
                                    );
                                    let idx = half.inline_cbuf_count as usize;
                                    half.inline_cbuf_slices[idx] = InlineCbufSlice {
                                        gpu_begin: slice_begin,
                                        size: watch_size,
                                        ring_offset,
                                    };
                                    half.inline_cbuf_count += 1;
                                    if memo_eligible && root_range_count < root_ranges.len() {
                                        root_ranges[root_range_count] = (w_begin, watch_size);
                                        root_range_count += 1;
                                    } else {
                                        memo_eligible = false;
                                    }
                                    continue;
                                }
                                if !cbuf.enabled || cbuf.size == 0 {
                                    if memo_eligible && memo_count < memo_slots.len() {
                                        memo_slots[memo_count] = (
                                            stage as u8,
                                            slot as u8,
                                            cbuf.enabled,
                                            cbuf.address,
                                            cbuf.size,
                                        );
                                        memo_count += 1;
                                    } else {
                                        memo_eligible = false;
                                    }
                                    continue;
                                }
                                if memo_eligible && memo_count < memo_slots.len() {
                                    memo_slots[memo_count] = (
                                        stage as u8,
                                        slot as u8,
                                        cbuf.enabled,
                                        cbuf.address,
                                        cbuf.size,
                                    );
                                    memo_count += 1;
                                } else {
                                    memo_eligible = false;
                                }
                                let (r_begin, r_end) = self.handle_only_cbuf_ranges[stage][slot];
                                let w_begin = if r_begin < r_end && r_begin < cbuf.size {
                                    r_begin
                                } else {
                                    0
                                };
                                let w_end =
                                    if r_begin < r_end { r_end.min(cbuf.size) } else { cbuf.size };
                                let watch_size = w_end.saturating_sub(w_begin);
                                if watch_size == 0 {
                                    continue;
                                }
                                let slice_begin = cbuf.address + u64::from(w_begin);
                                let slice_end = slice_begin + u64::from(watch_size);
                                let already_inlined = half.inline_cbuf_slices
                                    [..half.inline_cbuf_count as usize]
                                    .iter()
                                    .any(|s| {
                                        slice_begin >= s.gpu_begin
                                            && slice_end <= s.gpu_begin + u64::from(s.size)
                                    });
                                if already_inlined {
                                    continue;
                                }
                                let first_page_off = slice_begin & DEVICE_PAGEMASK;
                                if u64::from(watch_size) <= DEVICE_PAGESIZE - first_page_off {
                                    let Some(dev_page) = buffer_cache.lookup_gpu_page_device_fast(
                                        gpu_memory,
                                        slice_begin & !DEVICE_PAGEMASK,
                                        map_serial,
                                    ) else {
                                        can_defer_handles = false;
                                        break 'defer_handles;
                                    };
                                    let dev_addr = dev_page + first_page_off;
                                    if nx2_may_be_gpu_written(dev_addr, u64::from(watch_size))
                                        || (has_owed
                                            && buffer_runtime
                                                .nx2_owes(dev_addr, u64::from(watch_size)))
                                    {
                                        can_defer_handles = false;
                                        break 'defer_handles;
                                    }
                                    if !buffer_cache
                                        .engine_written_pages
                                        .any(dev_addr, u64::from(watch_size))
                                    {
                                        if buffer_cache
                                            .device_memory()
                                            .is_range_cached(dev_addr, watch_size as usize)
                                        {
                                            if buffer_cache
                                                .deferred_direct_pages
                                                .mark_added(dev_addr, u64::from(watch_size))
                                            {
                                                let page_start = dev_addr & !DEVICE_PAGEMASK;
                                                let page_end = dev_addr
                                                    .saturating_add(u64::from(watch_size))
                                                    .saturating_add(DEVICE_PAGEMASK)
                                                    & !DEVICE_PAGEMASK;
                                                nx2_gpu::nx2_fast_draw::note_deferred_direct(
                                                    page_start,
                                                    page_end - page_start,
                                                );
                                            }
                                            continue;
                                        }
                                        buffer_cache.watch_cbuf_snapshot_page(dev_addr);
                                    }
                                    if watch_size > MAX_INLINE_HANDLE_CBUF_BYTES
                                        || (half.inline_cbuf_count as usize)
                                            >= half.inline_cbuf_slices.len()
                                    {
                                        can_defer_handles = false;
                                        break 'defer_handles;
                                    }
                                    let device_memory = buffer_cache.device_memory();
                                    if let Some(src) =
                                        device_memory.get_direct_ptr(dev_addr, watch_size as usize)
                                    {
                                        let Some((dst, ring_offset)) =
                                            buffer_runtime.alloc_render_inline(watch_size)
                                        else {
                                            can_defer_handles = false;
                                            break 'defer_handles;
                                        };
                                        // SAFETY: `src` is valid for `watch_size` bytes in guest RAM and
                                        // `dst` is `watch_size` bytes inside `RenderInlineRing` (disjoint).
                                        unsafe {
                                            std::ptr::copy_nonoverlapping(
                                                src,
                                                dst.as_mut_ptr(),
                                                watch_size as usize,
                                            );
                                        }
                                        let idx = half.inline_cbuf_count as usize;
                                        half.inline_cbuf_slices[idx] = InlineCbufSlice {
                                            gpu_begin: slice_begin,
                                            size: watch_size,
                                            ring_offset,
                                        };
                                        half.inline_cbuf_count += 1;
                                        non_root_inlined = true;
                                        continue;
                                    }
                                    let Some(paddr) = device_memory.get_pointer(dev_addr) else {
                                        can_defer_handles = false;
                                        break 'defer_handles;
                                    };
                                    if !device_memory
                                        .physical()
                                        .contains(paddr, u64::from(watch_size))
                                    {
                                        can_defer_handles = false;
                                        break 'defer_handles;
                                    }
                                    let Some((dst, ring_offset)) =
                                        buffer_runtime.alloc_render_inline(watch_size)
                                    else {
                                        can_defer_handles = false;
                                        break 'defer_handles;
                                    };
                                    device_memory.physical().copy_out(paddr, dst);
                                    let idx = half.inline_cbuf_count as usize;
                                    half.inline_cbuf_slices[idx] = InlineCbufSlice {
                                        gpu_begin: slice_begin,
                                        size: watch_size,
                                        ring_offset,
                                    };
                                    half.inline_cbuf_count += 1;
                                    non_root_inlined = true;
                                    continue;
                                }
                                let mut chunks =
                                    [(0u64, std::ptr::null::<u8>(), nx2_types::PAddr(0), 0usize);
                                        5];
                                let mut chunk_count = 0usize;
                                let mut all_direct = true;
                                let mut cur = slice_begin;
                                let mut rem = watch_size as usize;
                                while rem > 0 {
                                    if chunk_count >= chunks.len() {
                                        can_defer_handles = false;
                                        break 'defer_handles;
                                    }
                                    let page_off = cur & DEVICE_PAGEMASK;
                                    let chunk = rem.min((DEVICE_PAGESIZE - page_off) as usize);
                                    let Some(dev_page) = buffer_cache.lookup_gpu_page_device_fast(
                                        gpu_memory,
                                        cur & !DEVICE_PAGEMASK,
                                        map_serial,
                                    ) else {
                                        can_defer_handles = false;
                                        break 'defer_handles;
                                    };
                                    let dev_addr = dev_page + page_off;
                                    if nx2_may_be_gpu_written(dev_addr, chunk as u64)
                                        || (has_owed
                                            && buffer_runtime.nx2_owes(dev_addr, chunk as u64))
                                    {
                                        can_defer_handles = false;
                                        break 'defer_handles;
                                    }
                                    if all_direct
                                        && (buffer_cache
                                            .engine_written_pages
                                            .any(dev_addr, chunk as u64)
                                            || !buffer_cache
                                                .device_memory()
                                                .is_range_cached(dev_addr, chunk))
                                    {
                                        all_direct = false;
                                    }
                                    let device_memory = buffer_cache.device_memory();
                                    if let Some(src) = device_memory.get_direct_ptr(dev_addr, chunk)
                                    {
                                        chunks[chunk_count] =
                                            (dev_addr, src, nx2_types::PAddr(0), chunk);
                                    } else {
                                        let Some(paddr) = device_memory.get_pointer(dev_addr)
                                        else {
                                            can_defer_handles = false;
                                            break 'defer_handles;
                                        };
                                        if !device_memory.physical().contains(paddr, chunk as u64) {
                                            can_defer_handles = false;
                                            break 'defer_handles;
                                        }
                                        chunks[chunk_count] =
                                            (dev_addr, std::ptr::null(), paddr, chunk);
                                    }
                                    chunk_count += 1;
                                    cur += chunk as u64;
                                    rem -= chunk;
                                }
                                if all_direct {
                                    for &(dev_addr, _, _, chunk) in &chunks[..chunk_count] {
                                        let len = chunk as u64;
                                        if buffer_cache
                                            .deferred_direct_pages
                                            .mark_added(dev_addr, len)
                                        {
                                            let page_start = dev_addr & !DEVICE_PAGEMASK;
                                            let page_end = dev_addr
                                                .saturating_add(len)
                                                .saturating_add(DEVICE_PAGEMASK)
                                                & !DEVICE_PAGEMASK;
                                            nx2_gpu::nx2_fast_draw::note_deferred_direct(
                                                page_start,
                                                page_end - page_start,
                                            );
                                        }
                                    }
                                    continue;
                                }
                                if watch_size > MAX_INLINE_HANDLE_CBUF_BYTES
                                    || (half.inline_cbuf_count as usize)
                                        >= half.inline_cbuf_slices.len()
                                {
                                    can_defer_handles = false;
                                    break 'defer_handles;
                                }
                                let Some((dst, ring_offset)) =
                                    buffer_runtime.alloc_render_inline(watch_size)
                                else {
                                    can_defer_handles = false;
                                    break 'defer_handles;
                                };
                                let device_memory = buffer_cache.device_memory();
                                let mut dst_off = 0usize;
                                for &(_, src, paddr, chunk) in &chunks[..chunk_count] {
                                    if !src.is_null() {
                                        // SAFETY: `src` is valid for `chunk` bytes in guest RAM and
                                        // `dst[dst_off..dst_off + chunk]` is inside `RenderInlineRing`.
                                        unsafe {
                                            std::ptr::copy_nonoverlapping(
                                                src,
                                                dst.as_mut_ptr().add(dst_off),
                                                chunk,
                                            );
                                        }
                                    } else {
                                        device_memory
                                            .physical()
                                            .copy_out(paddr, &mut dst[dst_off..dst_off + chunk]);
                                    }
                                    dst_off += chunk;
                                }
                                let idx = half.inline_cbuf_count as usize;
                                half.inline_cbuf_slices[idx] = InlineCbufSlice {
                                    gpu_begin: slice_begin,
                                    size: watch_size,
                                    ring_offset,
                                };
                                half.inline_cbuf_count += 1;
                                non_root_inlined = true;
                            }
                        }
                        if can_defer_handles && memo_eligible && !non_root_inlined {
                            caches.direct_handles = DirectHandleMemo {
                                valid: true,
                                root_tables_loaded: maxwell3d.root_tables.loaded,
                                engine,
                                memory_id,
                                channel_id,
                                map_serial,
                                direct_clear_serial,
                                gpu_written_gen,
                                engine_written_gen,
                                uncached_serial,
                                count: memo_count as u8,
                                slots: memo_slots,
                                root_stage_mask,
                                root_range_count: root_range_count as u8,
                                root_ranges,
                            };
                        }
                    }
                }
                if can_defer_handles {
                    half.handles_deferred = true;
                } else {
                    half.inline_cbuf_count = 0;
                    half.handles.reserve(num_image_elements);
                    let storage_alignment = self.shared.device.get_storage_buffer_alignment();
                    let read_u32_fast = |bc: &mut BufferCache, addr: GPUVAddr| -> u32 {
                        bc.read_u32_fast(gpu_memory, addr, map_serial)
                    };

                    for stage in self.spec.stages() {
                        let info = &self.shared.stage_infos[stage];
                        let cbufs = &maxwell3d.state.shader_stages[stage].const_buffers;
                        let root_tables = &maxwell3d.root_tables;
                        let read_cbuf_word =
                            |bc: &mut BufferCache, cbuf_index: u32, offset: u32| -> u32 {
                                let cbuf = &cbufs[cbuf_index as usize];
                                if cbuf_index == 17 && !cbuf.enabled {
                                    let tables = &root_tables.tables;
                                    if root_tables.loaded
                                        && offset % 4 == 0
                                        && (offset as usize) < size_of_val(tables)
                                    {
                                        return tables[offset as usize / 256]
                                            [(offset as usize % 256) / 4];
                                    }
                                    return 0;
                                }
                                read_u32_fast(bc, cbuf.address + u64::from(offset))
                            };
                        let reader_bc = RefCell::new(&mut *buffer_cache);
                        let mut reader: Option<BackHandleReader<'_, '_>> = None;
                        let mut ptr_elem = self.stage_texture_ptr_base[stage];
                        for desc in &info.texture_descriptors {
                            if desc.count > 1 && desc.handle_program != !0 {
                                let r = reader.get_or_insert_with(|| {
                                    BackHandleReader::new(
                                        info,
                                        maxwell3d,
                                        stage,
                                        gpu_memory,
                                        &reader_bc,
                                        map_serial,
                                        storage_alignment,
                                    )
                                });
                                r.evaluate_all_into(
                                    desc.handle_program,
                                    desc.count,
                                    &mut half.handles,
                                );
                                ptr_elem += desc.count as usize;
                                continue;
                            }
                            for index in 0..desc.count {
                                let element = ptr_elem + index as usize;
                                let raw = if self.any_texture_is_storage_ptr
                                    && self.texture_is_storage_ptr[element]
                                {
                                    0
                                } else if desc.handle_program != !0 {
                                    let r = reader.get_or_insert_with(|| {
                                        BackHandleReader::new(
                                            info,
                                            maxwell3d,
                                            stage,
                                            gpu_memory,
                                            &reader_bc,
                                            map_serial,
                                            storage_alignment,
                                        )
                                    });
                                    r.evaluate(desc.handle_program, index)
                                } else {
                                    let offset = desc.cbuf_offset + (index << desc.size_shift);
                                    let mut bc = reader_bc.borrow_mut();
                                    let word = read_cbuf_word(&mut bc, desc.cbuf_index, offset);
                                    if desc.has_secondary {
                                        let sec = read_cbuf_word(
                                            &mut bc,
                                            desc.secondary_cbuf_index,
                                            desc.secondary_cbuf_offset,
                                        );
                                        (word << desc.shift_left)
                                            | (sec << desc.secondary_shift_left)
                                    } else {
                                        word
                                    }
                                };
                                half.handles.push(raw);
                            }
                            ptr_elem += desc.count as usize;
                        }
                        for desc in &info.image_descriptors {
                            for index in 0..desc.count {
                                let raw = if desc.handle_program != !0 {
                                    let r = reader.get_or_insert_with(|| {
                                        BackHandleReader::new(
                                            info,
                                            maxwell3d,
                                            stage,
                                            gpu_memory,
                                            &reader_bc,
                                            map_serial,
                                            storage_alignment,
                                        )
                                    });
                                    r.evaluate(desc.handle_program, index)
                                } else {
                                    let offset = desc.cbuf_offset + (index << desc.size_shift);
                                    let mut bc = reader_bc.borrow_mut();
                                    read_cbuf_word(&mut bc, desc.cbuf_index, offset)
                                };
                                half.handles.push(raw);
                            }
                        }
                    }
                    if self.handle_cache_eligible {
                        let snap = &mut caches.handles_snap;
                        let all_watched = Self::capture_cbuf_snapshots(
                            self.handle_cbuf_stages_mask,
                            &self.handle_only_cbufs,
                            &self.handle_only_cbuf_ranges,
                            maxwell3d,
                            gpu_memory,
                            buffer_cache,
                            map_serial,
                            &mut snap.cbufs,
                        );
                        caches.handles.clear();
                        caches.handles.extend_from_slice(&half.handles);
                        snap.engine = engine;
                        snap.memory_id = memory_id;
                        snap.channel_id = channel_id;
                        snap.host_serial = host_serial;
                        snap.map_serial = map_serial;
                        snap.deletions = deletions;
                        snap.ext_cpu_serial = ext_cpu_serial;
                        snap.tracked_write_serial = tracked_write_serial;
                        snap.gpu_serial = gpu_serial;
                        snap.sync_serial = sync_serial;
                        snap.draw_generation = draw_gen;
                        snap.cb_write_serial = cb_write_serial;
                        snap.root_tables_serial = root_tables_serial;
                        snap.valid = all_watched;
                    }
                }
            }
        }

        if buffer_cache.has_any_graphics_texture_buffers() {
            for stage in self.spec.stages() {
                buffer_cache.unbind_graphics_texture_buffers(stage);
            }
        }

        buffer_cache.update_graphics_buffers(
            buffer_runtime,
            maxwell3d,
            gpu_memory,
            is_indexed,
            skip_storage_update,
        );
        if capture_ssbo_bindings {
            caches.ssbo_bindings_valid =
                buffer_cache.capture_graphics_storage_buffers(&mut caches.ssbo_bindings);
        }
        buffer_cache.bind_host_geometry_buffers(buffer_runtime, maxwell3d, is_indexed);
        buffer_cache.set_last_graphics_storage_pipeline(Some(self.pipeline_id));
        if deletions != u64::MAX {
            let cur_del = buffer_cache.buffer_deletions();
            if cur_del != deletions {
                caches.ssbo.deletions = cur_del;
                caches.handles_snap.deletions = cur_del;
            }
        }
        half.ensure_vertex_mask = buffer_cache.enabled_vertex_buffers_mask();

        let defer_uniforms = buffer_runtime.has_render_inline();
        buffer_runtime
            .guest_descriptor_queue
            .begin_capture(self.shared.uses_descriptor_buffer, self.shared.bindless.is_some());
        for stage in self.spec.stages() {
            let first = buffer_runtime.guest_descriptor_queue.update_count() as u32;
            buffer_cache.bind_host_stage_buffers_deferred(
                buffer_runtime,
                maxwell3d,
                gpu_memory,
                stage,
                defer_uniforms.then_some(&mut half.stream_uniforms),
            );
            let count = (buffer_runtime.guest_descriptor_queue.update_count() as u32) - first;
            half.stage_entries[stage] = (first, count);
        }
        let captured = buffer_runtime.guest_descriptor_queue.captured_entries();
        if !captured.is_empty() {
            half.entries.extend_from_slice(captured);
        }
        let inline_ring_now = buffer_runtime.inline_ring_write_pos();
        if inline_ring_now != inline_ring_start {
            half.inline_ring_end = inline_ring_now;
        }
        if buffer_cache.any_buffer_uploaded {
            buffer_runtime.post_copy_barrier();
            buffer_cache.any_buffer_uploaded = false;
        }
    }
}

/// What a draw binds
pub struct PreparedBinding {
    rescaling: [u32; NUM_TEXTURE_AND_IMAGE_SCALING_WORDS],
    render_area: RenderAreaPushConstant,
    descriptor_buffer_offset: vk::DeviceSize,
    descriptor_buffer_chunk: u32,
    bindless_bda: vk::DeviceAddress,
    bindless_bind_set: bool,
    bindless_push_bda: bool,
    is_rescaling: bool,
    /// Set 1: the large texture arrays
    separate_set: Option<Arc<SeparateArraySet>>,
}

type SlotRanges = [[(u32, u32); MAX_CONST_BUFFERS]; NUM_STAGES];

const RENDER_IMAGE_CACHE_BUCKETS: usize = 128;
const RENDER_IMAGE_CACHE_WAYS: usize = 2;

#[derive(Default)]
struct RenderImageCacheEntry {
    valid: bool,
    via_header_index: bool,
    has_a2b10g10r10_view: bool,
    samples_depth_rt: bool,
    samples_any_rt: bool,
    hash: u64,
    use_tick: u64,
    frame_tick: u64,
    removal_serial: u64,
    scale_epoch: u64,
    sampling_serial: u64,
    feedback_rt_serial: u64,
    image_table: usize,
    image_changes: u64,
    sampler_table: usize,
    sampler_changes: u64,
    gpu_memory: usize,
    handles: Vec<u32>,
    image_snapshot: ImageSnapshot,
    sampler_snapshot: SamplerSnapshot,
    views: Vec<ImageViewInOut>,
    entries: Vec<DescriptorUpdateEntry>,
    stage_ranges: [(u16, u16); NUM_STAGES],
    rescaling: [u32; NUM_TEXTURE_AND_IMAGE_SCALING_WORDS],
}

struct RenderImageCache {
    buckets: Box<[[RenderImageCacheEntry; RENDER_IMAGE_CACHE_WAYS]]>,
    tick: u64,
    misses: u32,
}

impl Default for RenderImageCache {
    fn default() -> Self {
        let mut buckets = Vec::with_capacity(RENDER_IMAGE_CACHE_BUCKETS);
        buckets.resize_with(RENDER_IMAGE_CACHE_BUCKETS, Default::default);
        Self { buckets: buckets.into_boxed_slice(), tick: 0, misses: 0 }
    }
}

/// Sentinel `DeferredInlineRead::slice_idx` marking a direct GPU-memory read (`addr_or_rel` is an
/// absolute `GPUVAddr`) rather than an inline-ring slice read.
const DEFERRED_READ_CBUF_BASE: u8 = 128;
const DEFERRED_READ_GPU_MEM: u8 = u8::MAX;

/// One recorded `u32` or `u64` read from an inline constant-buffer slice or GPU memory during
/// deferred texture-handle evaluation. `slice_idx` is `0..8` for an inline slice,
/// `DEFERRED_READ_CBUF_BASE + i` for a GPU-memory read relative to `cbufs[i].address`, or
/// `DEFERRED_READ_GPU_MEM` for an absolute GPU address.
#[derive(Clone, Copy, Default)]
struct DeferredInlineRead {
    slice_idx: u8,
    is_u64: bool,
    addr_or_rel: u64,
    value: u64,
}

/// Constant-buffer binding check recorded in [`DeferredHandleCacheEntry`].
#[derive(Clone, Copy, Default)]
struct DeferredCbufCheck {
    stage: u8,
    slot: u8,
    enabled: bool,
    /// Inline slice index (`>= 0`) when relative inline-slice matching is valid for this cbuf,
    /// `-2` when relative GPU-memory matching (`ci.address` may vary) is valid, or `-1` when exact
    /// `ci.address` matching is required.
    slice_idx: i8,
    size: u32,
    /// When `slice_idx >= 0`, holds `slice.gpu_begin.wrapping_sub(cbuf_base)`.
    /// Otherwise holds the exact `ci.address`.
    addr_or_slice_off: u64,
}

const DEFERRED_HANDLE_CACHE_SLOTS: usize = 4;
const DEFERRED_HANDLE_CACHE_MAX_READS: usize = 32;

#[derive(Default)]
struct DeferredHandleCacheEntry {
    valid: bool,
    relative_slices: bool,
    has_gpu_reads: bool,
    slice_count: u8,
    slices: [(u64, u32); 8],
    cbuf_count: u8,
    cbufs: [DeferredCbufCheck; 8],
    read_count: u8,
    reads: [DeferredInlineRead; DEFERRED_HANDLE_CACHE_MAX_READS],
    handles_hash_unlinked: u64,
    handles_hash_linked: u64,
    handles: Vec<u32>,
}

/// Per-pipeline 4-slot MRU memoization for deferred texture-handle evaluation when all reads come
/// exclusively from `half.inline_cbuf_slices` (e.g. root tables / inline CBs). Uses an indirection
/// order array so MRU promotion rotates 4 bytes instead of moving entries, validates only the
/// specific inline offsets actually read by `eval_deferred_handles_with`, and supports ring-buffer
/// address shifts when every enabled cbuf maps uniquely to a disjoint inline slice.
struct DeferredHandleCache {
    order: [u8; DEFERRED_HANDLE_CACHE_SLOTS],
    slots: [DeferredHandleCacheEntry; DEFERRED_HANDLE_CACHE_SLOTS],
}

impl Default for DeferredHandleCache {
    fn default() -> Self {
        let mut order = [0u8; DEFERRED_HANDLE_CACHE_SLOTS];
        for (i, slot) in order.iter_mut().enumerate() {
            *slot = i as u8;
        }
        Self { order, slots: std::array::from_fn(|_| DeferredHandleCacheEntry::default()) }
    }
}

impl DeferredHandleCache {
    #[inline]
    fn mru(&self) -> &DeferredHandleCacheEntry {
        &self.slots[self.order[0] as usize]
    }
}

pub struct GraphicsPipeline {
    shared: Arc<Shared>,
    back_spec: Arc<GraphicsBackSpec>,
    color_slots: u8,
    spec: Spec,

    transition_hashes: Vec<u64>,
    transition_keys: Vec<GraphicsPipelineCacheKey>,
    transitions: Vec<*mut GraphicsPipeline>,
    mapped_pointers: evicted_pointer_slots::Slots,
    last_use_frame: u64,
    used: bool,

    depth_feedback: DepthFeedback,
    enabled_uniform_buffer_masks: [u32; NUM_STAGES],
    uniform_buffer_sizes: Arc<UniformBufferSizes>,
    /// Set 1 (`is_separate_texture_array`): its layout and bindings, which stages keep their
    /// large texture arrays there, and the set the draw being configured binds (and the one the
    /// delta draws keep).
    separate_set_layout: vk::DescriptorSetLayout,
    separate_arrays: Vec<SeparateArray>,
    stage_separates: [bool; NUM_STAGES],
    current_separate_set: Option<Arc<SeparateArraySet>>,
    delta_separate_set: std::sync::Weak<SeparateArraySet>,
    sampled_images: Vec<SampledImage>,
    num_textures: usize,
    /// The guest scissors that can bound a draw: those a pass without attachments is cut to where
    /// the texture cache cuts them (CutsAttachmentlessRenderArea).
    bounding_scissors: u32,
    /// Generic attributes the vertex stage loads, and with static vertex input the vertex
    /// buffers they read.
    vertex_generic_loads: u32,
    static_vertex_reads: u32,
    writes_storage: bool,
    /// Every texture is sampled with a handle read from a constant buffer: `configure` can
    /// resolve them from texture_memo.
    texture_memo_eligible: bool,
    texture_memo: SampledTextureMemo,
    writes_images: bool,

    delta_blocker: DeltaBlocker,
    delta_views_valid: bool,
    capture_delta: bool,
    verify_delta: bool,
    delta_mismatch: bool,
    configured_stages: [bool; NUM_STAGES],
    handle_constant_buffers: [u32; NUM_STAGES],
    handle_ranges: SlotRanges,
    handle_words: Vec<(u32, u32)>,
    handle_word_index: [[(u16, u16); MAX_CONST_BUFFERS]; NUM_STAGES],
    delta_views: Vec<ImageViewInOut>,
    delta_samplers: Vec<SamplerId>,
    delta_computed: ComputedHandles,
    /// Delta draws: the image descriptor entries (first entry and count per
    /// stage) and rescaling words pushed for delta_views, which delta draws push again while no
    /// image changed its scale (`TextureCache::scale_epoch`).
    kept_image_entries: Vec<DescriptorUpdateEntry>,
    kept_image_ranges: [(u32, u32); NUM_STAGES],
    kept_rescaling: [u32; NUM_TEXTURE_AND_IMAGE_SCALING_WORDS],
    kept_scale_epoch: u64,
    kept_images_valid: bool,

    /// Whether the descriptor allocator's pools are for update-after-bind layouts, when the pipeline has an allocator
    allocator_update_after_bind: Option<bool>,
    descriptor_buffer_layout: DescriptorBufferLayout,
    last_descriptor_payload: Vec<DescriptorUpdateEntry>,
    last_descriptor_buffer_offset: vk::DeviceSize,
    last_descriptor_buffer_chunk: u32,
    last_descriptor_buffer_generation: u64,
    last_bindless_rows: Vec<[u32; 4]>,
    last_bindless_bda: vk::DeviceAddress,
    last_bindless_generation: u64,

    mesh_chunks: MeshEmulationChunks,
    /// The draws a dispatch commits for its draw command where dispatches are not hoisted
    /// (`configure_draw`).
    mesh_draws: Arc<Mutex<MeshEmulationDraws>>,
    /// Where they are hoisted, the cell `configure_draw` made for this draw's dispatch, which
    /// `record_mesh_emulation_draw` takes (recording thread only).
    pending_mesh_draws: Option<Arc<Mutex<MeshEmulationDraws>>>,
    /// Precomputed handle_is_storage_pointer per texture descriptor element (built once in new).
    texture_is_storage_ptr: Vec<bool>,
    stage_texture_ptr_base: [usize; NUM_STAGES],
    any_texture_is_storage_ptr: bool,
    any_uses_render_area: bool,
    /// The framebuffer that the last `configure` gave a draw
    draw_framebuffer: Option<FramebufferId>,
    built_cached: AtomicBool,
    /// Per-pipeline 128x2 LRU cache of resolved image views/samplers/entries on `GPURender`.
    render_image_cache: Option<Box<RenderImageCache>>,
    /// Per-pipeline 4-slot MRU memoization of self-contained inline deferred handle evaluation.
    deferred_handle_cache: Option<Box<DeferredHandleCache>>,
    /// Profile-only hash of the previous draw's deferred texture handles on this pipeline.
    last_deferred_handles_hash: u64,
    /// Reusable scratch storage for `configure_render_impl` (zero heap allocs per draw).
    render_scratch_images: ResolvedImages,
    render_scratch_separate_refs: SeparateArrayRefs,
    render_scratch_sampler_indices: Vec<u32>,
    render_scratch_entries: Vec<DescriptorUpdateEntry>,

    build: Arc<PipelineBuild>,
}

// SAFETY: a worker makes the pipeline and hands it over. The pointers in it, transitions and descriptor entries, are only
// written and used by the recording thread, which has the pipeline from then on.
unsafe impl Send for GraphicsPipeline {}

impl Prebuilt for GraphicsPipeline {
    fn build(&self) {
        self.build.build();
    }

    fn failed(&self) -> bool {
        self.build.failed()
    }
}

/// `any_written` of the constructor
fn any_written<D>(descriptors: &[D], is_written: impl Fn(&D) -> bool) -> bool {
    descriptors.iter().any(is_written)
}

fn writes_images(info: &Info) -> bool {
    any_written(&info.image_descriptors, |desc| desc.is_written)
        || any_written(&info.image_buffer_descriptors, |desc| desc.is_written)
}

/// The bytes that draws read texture and image handles from
struct HandleRanges {
    constant_buffers: [u32; NUM_STAGES],
    ranges: SlotRanges,
    words: Vec<(u32, u32)>,
    word_index: [[(u16, u16); MAX_CONST_BUFFERS]; NUM_STAGES],
}

impl HandleRanges {
    fn new(stage_infos: &[Info; NUM_STAGES]) -> Self {
        let mut result = Self {
            constant_buffers: [0; NUM_STAGES],
            ranges: [[(0, 0); MAX_CONST_BUFFERS]; NUM_STAGES],
            words: Vec::new(),
            word_index: [[(0, 0); MAX_CONST_BUFFERS]; NUM_STAGES],
        };
        for (stage, info) in stage_infos.iter().enumerate() {
            let mut words: [Vec<(u32, u32)>; MAX_CONST_BUFFERS] = Default::default();
            for desc in &info.texture_buffer_descriptors {
                result.add(stage, &mut words, desc, |_| false);
            }
            for desc in &info.image_buffer_descriptors {
                result.add(stage, &mut words, desc, |_| false);
            }
            for desc in &info.texture_descriptors {
                // Read as a storage buffer address: the texture is the null one (configure_impl).
                result.add(stage, &mut words, desc, |index| {
                    handle_is_storage_pointer(info, desc, index)
                });
            }
            for desc in &info.image_descriptors {
                result.add(stage, &mut words, desc, |_| false);
            }
            for (slot, list) in words.iter_mut().enumerate() {
                list.sort_unstable();
                let first = result.words.len();
                for &range in &*list {
                    if result.words.len() != first
                        && let Some(back) = result.words.last_mut()
                        && range.0 <= back.1
                    {
                        back.1 = back.1.max(range.1);
                    } else {
                        result.words.push(range);
                    }
                }
                result.word_index[stage][slot] =
                    (first as u16, (result.words.len() - first) as u16);
            }
        }
        result
    }

    /// The words read_handle reads. Handles computed at draw time neither block delta draws
    /// nor take part: computed_handles_changed evaluates them again for each delta draw, from
    /// the constant buffers bound and the data in memory then.
    fn add(
        &mut self,
        stage: usize,
        words: &mut [Vec<(u32, u32)>; MAX_CONST_BUFFERS],
        desc: &impl Descriptor,
        is_storage_pointer: impl Fn(u32) -> bool,
    ) {
        if desc.handle_program() != !0 {
            return;
        }
        let mut add_range = |slot: u32, begin: u32, end: u32| {
            self.constant_buffers[stage] |= 1 << slot;
            let range = &mut self.ranges[stage][slot as usize];
            *range = if range.0 == range.1 {
                (begin, end)
            } else {
                (range.0.min(begin), range.1.max(end))
            };
            words[slot as usize].push((begin, end));
        };
        // Each element's word on its own: strided arrays leave words between the handles.
        for index in 0..desc.count() {
            if is_storage_pointer(index) {
                continue;
            }
            let offset = desc.cbuf_offset() + (index << desc.size_shift().unwrap_or(0));
            add_range(desc.cbuf_index(), offset, offset + 4);
        }
        if let Some((secondary_index, secondary_offset, _)) = desc.secondary() {
            add_range(secondary_index, secondary_offset, secondary_offset + 4);
        }
    }
}

impl GraphicsPipeline {
    /// `new` runs on whichever thread made the shaders. `infos` has the programs that the pipeline has.
    #[expect(clippy::too_many_arguments)]
    pub fn new(
        device: &Arc<Device>,
        pipeline_cache: &Arc<vkw::PipelineCache>,
        binaries: Option<&Arc<PipelineBinaries>>,
        shader_notify: Option<&Arc<ShaderNotify>>,
        layouts: &PipelineLayoutCache,
        descriptor_buffer_ring: DescriptorBufferLimits,
        bindless: Option<&Arc<BindlessShared>>,
        build_queue: &PipelineBuildQueue,
        fragment_workers: Option<&Arc<ThreadWorker>>,
        library_cache: Option<&Arc<GraphicsPipelineLibraryCache>>,
        pipeline_statistics: Option<&Arc<PipelineStatistics>>,
        render_pass_cache: &RenderPassCache,
        key: &GraphicsPipelineCacheKey,
        stages: [Vec<u32>; NUM_STAGES],
        infos: &[Option<&Info>; NUM_STAGES],
        mut emit_stages: Option<EmitStages>,
        mesh_emulation: Option<MeshEmulationSetup>,
    ) -> VkResult<Self> {
        let worker_only_build = build_queue.jobs.is_some() && emit_stages.is_some();
        let mut color_slots = 0;
        for (i, &format) in key.state.color_formats.iter().enumerate() {
            if RenderTargetFormat(u32::from(format)) != RenderTargetFormat::NONE {
                color_slots |= 1 << i;
            }
        }
        if let Some(shader_notify) = shader_notify {
            shader_notify.mark_shader_building();
        }
        let mut stage_infos: [Info; NUM_STAGES] = Default::default();
        let mut enabled_uniform_buffer_masks = [0; NUM_STAGES];
        let mut uniform_buffer_sizes = UniformBufferSizes::default();
        let mut num_image_elements = 0;
        let mut num_textures = 0;
        let mut num_descriptor_entries_ = 0;
        for (stage, info) in infos.iter().enumerate() {
            let Some(info) = *info else {
                continue;
            };
            stage_infos[stage] = info.clone();
            enabled_uniform_buffer_masks[stage] = info.constant_buffer_mask;
            let num_sizes = uniform_buffer_sizes[stage].len();
            uniform_buffer_sizes[stage]
                .copy_from_slice(&info.constant_buffer_used_sizes[..num_sizes]);
            num_textures += num_descriptors(&info.texture_descriptors);
            num_image_elements += num_descriptors(&info.texture_buffer_descriptors)
                + num_descriptors(&info.image_buffer_descriptors)
                + num_descriptors(&info.texture_descriptors)
                + num_descriptors(&info.image_descriptors);
            num_descriptor_entries_ += num_descriptor_entries(info);
        }
        let is_mesh_pipeline = stage_infos[0].is_task || stage_infos[0].is_mesh;
        let fragment_has_color0_output = stage_infos[NUM_STAGES - 1].stores_frag_color[0];
        // Without a shader that picks the viewport, only the first one and its scissor apply; with one,
        // every viewport the host binds. A mesh pipeline may pick it from host-made code (the
        // emulation's vertex shader). The texture cache uses this only where it cuts attachment-less
        // passes (CutsAttachmentlessRenderArea).
        let picks_viewport = is_mesh_pipeline
            || mesh_emulation.is_some()
            || stage_infos.iter().any(|info| {
                info.stores.get(Attribute::ViewportIndex)
                    || info.stores.get(Attribute::ViewportMask)
            });
        let bounding_scissors =
            if picks_viewport { device.get_max_viewports().min(NUM_VIEWPORTS as u32) } else { 1 };
        let mut vertex_generic_loads = 0;
        let mut static_vertex_reads = 0;
        if !is_mesh_pipeline && mesh_emulation.is_none() {
            for index in 0..NUM_VERTEX_ATTRIBUTES {
                if !stage_infos[0].loads.generic(index) {
                    continue;
                }
                vertex_generic_loads |= 1 << index;
                let attribute = &key.state.attributes[index];
                if key.state.dynamic_vertex_input() == 0 && attribute.enabled() != 0 {
                    static_vertex_reads |= 1 << attribute.buffer();
                }
            }
        }
        let on_far_plane = infos[0].is_some_and(|info| info.position_on_far_plane)
            && infos[1..4].iter().all(Option::is_none)
            && key.state.extended_dynamic_state_2() != 0;
        // The guest leaves render target components the fragment shader doesn't output untouched,
        // while Vulkan writes undefined values to them (AMD writes garbage), so they are masked out.
        let mut color_output_mask = 0;
        for rt in 0..NUM_RENDER_TARGETS {
            color_output_mask |=
                u32::from(stage_infos[NUM_STAGES - 1].frag_color_components[rt]) << (rt * 4);
        }
        let writes_storage = stage_infos.iter().any(|info| {
            info.stores_global_memory
                || any_written(&info.storage_buffers_descriptors, |desc| desc.is_written)
                || writes_images(info)
        });
        let texture_memo_eligible = stage_infos.iter().all(|info| {
            info.texture_buffer_descriptors.is_empty()
                && info.image_buffer_descriptors.is_empty()
                && info.image_descriptors.is_empty()
                && info
                    .texture_descriptors
                    .iter()
                    .all(|desc| desc.handle_program == !0 && !desc.has_secondary)
        });
        let writes_images = stage_infos.iter().any(writes_images);
        let delta_blocker = if writes_images {
            DeltaBlocker::WritesImages
        } else if is_mesh_pipeline {
            DeltaBlocker::Mesh
        } else {
            DeltaBlocker::None
        };
        let handles = HandleRanges::new(&stage_infos);
        let mut texture_is_storage_ptr = Vec::new();
        let mut stage_texture_ptr_base = [0; NUM_STAGES];
        for (base, info) in stage_texture_ptr_base.iter_mut().zip(&stage_infos) {
            *base = texture_is_storage_ptr.len();
            for desc in &info.texture_descriptors {
                texture_is_storage_ptr.extend(
                    (0..desc.count).map(|index| handle_is_storage_pointer(info, desc, index)),
                );
            }
        }
        let any_texture_is_storage_ptr = texture_is_storage_ptr.contains(&true);

        let has_texel_buffers = stage_infos.iter().any(|info| {
            !info.texture_buffer_descriptors.is_empty() || !info.image_buffer_descriptors.is_empty()
        });
        let bindless_shared =
            bindless.filter(|_| mesh_emulation.is_none() && !has_texel_buffers).cloned();

        let mut separate_arrays = Vec::new();
        let mut stage_separates = [false; NUM_STAGES];
        let mut uses_push_descriptor = false;
        let mut uses_descriptor_buffer = false;
        let mut descriptor_buffer_layout = DescriptorBufferLayout::default();
        let descriptor_set_layout;
        let separate_set_layout;
        let pipeline_layout;
        let mut descriptor_update_template = vkw::DescriptorUpdateTemplate::default();
        let mut allocator_update_after_bind = None;
        let mut distribution_set_layout = vkw::DescriptorSetLayout::default();
        let mut distribution_layout = vkw::PipelineLayout::default();

        if let Some(bindless) = &bindless_shared {
            descriptor_set_layout = vk::DescriptorSetLayout::null();
            separate_set_layout = vk::DescriptorSetLayout::null();
            pipeline_layout = bindless.pipeline_layout();
        } else {
            let builder = make_builder(device, &stage_infos, mesh_emulation.as_ref());
            separate_arrays = builder.separate_arrays().to_vec();
            if !separate_arrays.is_empty() {
                for array in &separate_arrays {
                    num_descriptor_entries_ -= array.count;
                }
                let separates = uses_separate_texture_arrays(device);
                for (index, info) in stage_infos.iter().enumerate() {
                    stage_separates[index] = separates
                        && stage_separates_texture_arrays(make_builder_stage_flag(
                            info,
                            index,
                            mesh_emulation.is_some(),
                        ));
                }
            }
            // Mesh emulation binds one descriptor set to both the compute dispatch and the draw.
            uses_push_descriptor = mesh_emulation.is_none() && builder.can_use_push_descriptor();
            // Descriptor buffers can't be mixed with set 1, a set.
            uses_descriptor_buffer = mesh_emulation.is_none()
                && separate_arrays.is_empty()
                && builder.can_use_descriptor_buffer()
                && descriptor_buffer_ring.is_valid();
            let mut layout =
                builder.get_layouts(layouts, uses_push_descriptor, uses_descriptor_buffer)?;
            if uses_descriptor_buffer {
                descriptor_buffer_layout = builder.make_descriptor_buffer_layout(*layout.set);
                if !descriptor_buffer_ring.can_allocate(descriptor_buffer_layout.size) {
                    log_warning!(
                        "Graphics pipeline {:016X} needs {} descriptor bytes per draw, falling \
                         back to sets",
                        key.hash_value(),
                        descriptor_buffer_layout.size
                    );
                    uses_descriptor_buffer = false;
                    descriptor_buffer_layout = DescriptorBufferLayout::default();
                    layout = builder.get_layouts(layouts, uses_push_descriptor, false)?;
                }
            }
            descriptor_set_layout = *layout.set;
            separate_set_layout = *layout.separate_set;
            pipeline_layout = *layout.pipeline;
            if !uses_descriptor_buffer {
                descriptor_update_template = builder.create_template(
                    descriptor_set_layout,
                    pipeline_layout,
                    uses_push_descriptor,
                )?;
                if !uses_push_descriptor {
                    allocator_update_after_bind = Some(builder.uses_update_after_bind_pool());
                    if mesh_emulation.as_ref().is_some_and(|mesh_emulation| mesh_emulation.has_task)
                    {
                        (distribution_set_layout, distribution_layout) =
                            make_distribution_layouts(device)?;
                    }
                }
            }
        }

        let shared = Arc::new(Shared {
            key: *key,
            device: Arc::clone(device),
            pipeline_cache: Arc::clone(pipeline_cache),
            binaries: binaries.cloned(),
            library_cache: library_cache.cloned(),
            num_descriptor_entries: num_descriptor_entries_ as usize,
            num_image_elements: num_image_elements as usize,
            fragment_has_color0_output,
            on_far_plane,
            color_output_mask,
            descriptor_set_layout,
            pipeline_layout,
            descriptor_update_template,
            descriptor_allocator: Mutex::new(None),
            worker_only_build,
            uses_push_descriptor,
            uses_descriptor_buffer,
            bindless: bindless_shared,
            mesh_emulation,
            distribution_set_layout,
            distribution_layout,
            distribution_allocator: Mutex::new(None),
            state: Mutex::new(BuildState { spirv: stages, ..Default::default() }),
            built: OnceLock::new(),
            wait_timed_out: AtomicBool::new(false),
            stage_infos,
        });

        // Shader cache v2: the emission is the CPU stage of the build's job.
        let mut emit: Option<BuildTask> = None;
        if build_queue.jobs.is_some()
            && let Some(emit_stages) = emit_stages.take()
        {
            let shared = Arc::clone(&shared);
            emit = Some(Box::new(move || {
                shared.emit(emit_stages).inspect_err(|error| {
                    log_error!("Graphics pipeline {:016x}: {error}", shared.key.hash_value());
                })
            }));
        }
        let complete =
            shader_notify.map(|shader_notify| CompleteOnRelease(Arc::clone(shader_notify)));
        let task: BuildTask = {
            let shared = Arc::clone(&shared);
            let render_pass_cache = render_pass_cache.clone();
            let pipeline_statistics = pipeline_statistics.cloned();
            let fragment_workers = fragment_workers.cloned();
            Box::new(move || {
                let _complete = complete;
                shared.build_task(
                    emit_stages,
                    &render_pass_cache,
                    pipeline_statistics.as_deref(),
                    fragment_workers.as_deref(),
                )
            })
        };
        let present_stages = infos.map(|info| info.is_some());
        let spec = Spec::find(&present_stages, &shared.stage_infos);
        let mut has_any_ssbo = false;
        let mut ssbo_has_indirect = false;
        let mut back_has_indirect_reads = false;
        let mut ssbo_stages_mask = 0u8;
        let mut ssbo_only_cbufs = [0u32; NUM_STAGES];
        let mut ssbo_only_cbuf_ranges: SlotRanges = [[(0, 0); MAX_CONST_BUFFERS]; NUM_STAGES];
        let mut handle_cbuf_stages_mask = 0u8;
        let mut handle_only_cbufs = [0u32; NUM_STAGES];
        let mut handle_only_cbuf_ranges: SlotRanges = [[(0, 0); MAX_CONST_BUFFERS]; NUM_STAGES];
        let mut handle_ssbo_mask = [0u64; NUM_STAGES];
        let mut handle_cache_eligible = true;
        let add_range = |mask: &mut u32,
                         ranges: &mut [(u32, u32); MAX_CONST_BUFFERS],
                         idx: u32,
                         begin: u32,
                         end: u32| {
            if (idx as usize) >= MAX_CONST_BUFFERS {
                return;
            }
            *mask |= 1u32 << idx;
            let r = &mut ranges[idx as usize];
            if r.0 == 0 && r.1 == 0 {
                *r = (begin, end);
            } else {
                r.0 = r.0.min(begin);
                r.1 = r.1.max(end);
            }
        };
        for (stage, info) in shared.stage_infos.iter().enumerate() {
            if !present_stages[stage] {
                continue;
            }
            if !info.storage_buffers_descriptors.is_empty() {
                has_any_ssbo = true;
                ssbo_stages_mask |= 1u8 << stage;
            }
            for sd in &info.storage_buffers_descriptors {
                let end_off = sd.cbuf_offset + if sd.is_bindless_cbuf { 8 } else { 16 };
                add_range(
                    &mut ssbo_only_cbufs[stage],
                    &mut ssbo_only_cbuf_ranges[stage],
                    sd.cbuf_index,
                    sd.cbuf_offset,
                    end_off,
                );
                if sd.indirect_offset != !0 {
                    ssbo_has_indirect = true;
                    back_has_indirect_reads = true;
                }
            }
            for desc in &info.texture_descriptors {
                if desc.handle_program != !0 {
                    back_has_indirect_reads = true;
                    if let Some(code) = info.handle_programs.get(desc.handle_program as usize) {
                        for_each_handle_program_cbuf(code, |idx, begin, end| {
                            add_range(
                                &mut handle_only_cbufs[stage],
                                &mut handle_only_cbuf_ranges[stage],
                                idx,
                                begin,
                                end,
                            );
                        });
                        for_each_handle_program_storage(code, |binding| {
                            if (binding as usize) < Info::MAX_SSBOS {
                                handle_ssbo_mask[stage] |= 1u64 << binding;
                            }
                            if let Some(sd) = info.storage_buffers_descriptors.get(binding as usize)
                            {
                                add_range(
                                    &mut handle_only_cbufs[stage],
                                    &mut handle_only_cbuf_ranges[stage],
                                    sd.cbuf_index,
                                    sd.cbuf_offset,
                                    sd.cbuf_offset + 16,
                                );
                            } else {
                                handle_cache_eligible = false;
                            }
                        });
                    } else {
                        handle_cache_eligible = false;
                    }
                    continue;
                }
                if desc.has_secondary {
                    add_range(
                        &mut handle_only_cbufs[stage],
                        &mut handle_only_cbuf_ranges[stage],
                        desc.secondary_cbuf_index,
                        desc.secondary_cbuf_offset,
                        desc.secondary_cbuf_offset + 4,
                    );
                }
                let end_off = desc.cbuf_offset
                    + if desc.count > 0 { ((desc.count - 1) << desc.size_shift) + 4 } else { 4 };
                add_range(
                    &mut handle_only_cbufs[stage],
                    &mut handle_only_cbuf_ranges[stage],
                    desc.cbuf_index,
                    desc.cbuf_offset,
                    end_off,
                );
            }
            for desc in &info.image_descriptors {
                if desc.handle_program != !0 {
                    back_has_indirect_reads = true;
                    if let Some(code) = info.handle_programs.get(desc.handle_program as usize) {
                        for_each_handle_program_cbuf(code, |idx, begin, end| {
                            add_range(
                                &mut handle_only_cbufs[stage],
                                &mut handle_only_cbuf_ranges[stage],
                                idx,
                                begin,
                                end,
                            );
                        });
                        for_each_handle_program_storage(code, |binding| {
                            if (binding as usize) < Info::MAX_SSBOS {
                                handle_ssbo_mask[stage] |= 1u64 << binding;
                            }
                            if let Some(sd) = info.storage_buffers_descriptors.get(binding as usize)
                            {
                                add_range(
                                    &mut handle_only_cbufs[stage],
                                    &mut handle_only_cbuf_ranges[stage],
                                    sd.cbuf_index,
                                    sd.cbuf_offset,
                                    sd.cbuf_offset + 16,
                                );
                            } else {
                                handle_cache_eligible = false;
                            }
                        });
                    } else {
                        handle_cache_eligible = false;
                    }
                    continue;
                }
                let end_off = desc.cbuf_offset
                    + if desc.count > 0 { ((desc.count - 1) << desc.size_shift) + 4 } else { 4 };
                add_range(
                    &mut handle_only_cbufs[stage],
                    &mut handle_only_cbuf_ranges[stage],
                    desc.cbuf_index,
                    desc.cbuf_offset,
                    end_off,
                );
            }
            if (handle_only_cbufs[stage] & ((1u32 << MAX_CONST_BUFFERS) - 1)) != 0 {
                handle_cbuf_stages_mask |= 1u8 << stage;
            }
        }
        let pipeline_id = Arc::as_ptr(&shared) as usize;
        let uniform_buffer_sizes = Arc::new(uniform_buffer_sizes);
        let back_spec = Arc::new(GraphicsBackSpec {
            shared: Arc::clone(&shared),
            spec,
            pipeline_id,
            enabled_uniform_buffer_masks,
            uniform_buffer_sizes: Arc::clone(&uniform_buffer_sizes),
            texture_is_storage_ptr: texture_is_storage_ptr.clone(),
            stage_texture_ptr_base,
            any_texture_is_storage_ptr,
            has_any_ssbo,
            ssbo_has_indirect,
            back_has_indirect_reads,
            ssbo_stages_mask,
            ssbo_only_cbufs,
            ssbo_only_cbuf_ranges,
            handle_cbuf_stages_mask,
            handle_only_cbufs,
            handle_only_cbuf_ranges,
            handle_ssbo_mask,
            handle_cache_eligible,
            has_dynamic_vertex_input: key.state.dynamic_vertex_input() != 0,
            is_mesh_pipeline,
            handle_constant_buffers: handles.constant_buffers,
            handle_ranges: handles.ranges,
        });
        let has_2d_frag_texture = shared.stage_infos[4].texture_descriptors.iter().any(|d| {
            matches!(
                d.type_,
                TextureType::Color2D | TextureType::ColorArray2D | TextureType::Color2DRect
            )
        });
        let depth_feedback =
            if has_2d_frag_texture { DepthFeedback::Capture } else { DepthFeedback::None };
        let any_uses_render_area =
            spec.stages().any(|stage| shared.stage_infos[stage].uses_render_area);
        let build = Arc::new(PipelineBuild::new(build_queue, task, emit));
        Ok(Self {
            shared,
            back_spec,
            color_slots,
            spec,
            transition_hashes: Vec::new(),
            transition_keys: Vec::new(),
            transitions: Vec::new(),
            mapped_pointers: Default::default(),
            last_use_frame: 0,
            used: false,
            depth_feedback,
            enabled_uniform_buffer_masks,
            uniform_buffer_sizes,
            separate_set_layout,
            separate_arrays,
            stage_separates,
            current_separate_set: None,
            delta_separate_set: std::sync::Weak::new(),
            sampled_images: Vec::new(),
            num_textures: num_textures as usize,
            bounding_scissors,
            vertex_generic_loads,
            static_vertex_reads,
            writes_storage,
            texture_memo_eligible,
            texture_memo: SampledTextureMemo::default(),
            writes_images,
            delta_blocker,
            delta_views_valid: false,
            capture_delta: false,
            verify_delta: false,
            delta_mismatch: false,
            configured_stages: [false; NUM_STAGES],
            handle_constant_buffers: handles.constant_buffers,
            handle_ranges: handles.ranges,
            handle_words: handles.words,
            handle_word_index: handles.word_index,
            delta_views: Vec::new(),
            delta_samplers: Vec::new(),
            delta_computed: ComputedHandles::default(),
            kept_image_entries: Vec::new(),
            kept_image_ranges: [(0, 0); NUM_STAGES],
            kept_rescaling: [0; NUM_TEXTURE_AND_IMAGE_SCALING_WORDS],
            kept_scale_epoch: 0,
            kept_images_valid: false,
            allocator_update_after_bind,
            descriptor_buffer_layout,
            last_descriptor_payload: Vec::new(),
            last_descriptor_buffer_offset: 0,
            last_descriptor_buffer_chunk: 0,
            last_descriptor_buffer_generation: 0,
            last_bindless_rows: Vec::new(),
            last_bindless_bda: 0,
            last_bindless_generation: 0,
            mesh_chunks: Vec::new(),
            mesh_draws: Arc::default(),
            pending_mesh_draws: None,
            texture_is_storage_ptr,
            stage_texture_ptr_base,
            any_texture_is_storage_ptr,
            any_uses_render_area,
            draw_framebuffer: None,
            built_cached: AtomicBool::new(false),
            render_image_cache: None,
            deferred_handle_cache: None,
            last_deferred_handles_hash: 0,
            render_scratch_images: ResolvedImages::default(),
            render_scratch_separate_refs: SeparateArrayRefs::default(),
            render_scratch_sampler_indices: Vec::new(),
            render_scratch_entries: Vec::new(),
            build,
        })
    }

    /// `TakeHoldTime`
    #[must_use]
    pub fn take_hold_time() -> Duration {
        Duration::from_nanos(HOLD_TIME_NS.swap(0, Ordering::Relaxed))
    }

    /// Draws resolved from the texture memo and in full since the last call.
    #[must_use]
    pub fn take_texture_memo_counts() -> (u64, u64) {
        (MEMO_HITS.swap(0, Ordering::Relaxed), MEMO_MISSES.swap(0, Ordering::Relaxed))
    }

    #[must_use]
    pub fn has_dynamic_vertex_input(&self) -> bool {
        self.shared.key.state.dynamic_vertex_input() != 0
    }

    /// The framebuffer of the last draw that `configure` took so far, where C++ looks the present one up again
    #[must_use]
    pub fn draw_framebuffer<'a>(&self, texture_cache: &'a TextureCache) -> Option<&'a Framebuffer> {
        self.draw_framebuffer.map(|id| texture_cache.framebuffer(id))
    }

    /// The number of [`Self::draw_framebuffer`].
    #[must_use]
    pub const fn draw_framebuffer_id(&self) -> Option<FramebufferId> {
        self.draw_framebuffer
    }

    #[must_use]
    pub fn dynamic_attribute_types(&self) -> u64 {
        self.shared.key.state.attribute_types
    }

    #[must_use]
    pub fn shader_hashes(&self) -> &[u64; 6] {
        &self.shared.key.unique_hashes
    }

    #[must_use]
    pub fn key(&self) -> &GraphicsPipelineCacheKey {
        &self.shared.key
    }

    /// Each stage's SPIR-V, kept once the pipeline is built; empty for absent stages.
    #[must_use]
    pub fn kept_spirv(&self) -> [Vec<u8>; NUM_STAGES] {
        self.shared.state().kept_spirv.clone()
    }

    /// The programs' infos, defaults for absent stages
    #[must_use]
    pub fn stage_infos(&self) -> &[Info; NUM_STAGES] {
        &self.shared.stage_infos
    }

    /// The sampled textures of the last configured draw, kept while the draw reuse probe runs.
    #[must_use]
    pub fn sampled_images(&self) -> &[SampledImage] {
        &self.sampled_images
    }

    #[must_use]
    pub fn supports_alpha_to_coverage(&self) -> bool {
        self.shared.fragment_has_color0_output
    }

    #[must_use]
    pub fn supports_alpha_to_one(&self) -> bool {
        self.shared.fragment_has_color0_output
    }

    /// The vertex shader is the last pre-rasterization stage and puts every vertex on the far
    /// plane, and depth bias enable is a dynamic state. Without a dynamic depth clamp enable the
    /// pipeline clamps depth.
    #[must_use]
    pub fn on_far_plane(&self) -> bool {
        self.shared.on_far_plane
    }

    /// Color components the fragment shader writes, 4 bits per render target
    #[must_use]
    pub fn color_output_mask(&self) -> u32 {
        self.shared.color_output_mask
    }

    #[must_use]
    pub fn uses_extended_dynamic_state(&self) -> bool {
        self.shared.key.state.extended_dynamic_state() != 0
    }

    /// Switch 2 task/mesh pipeline: drawn with vkCmdDrawMeshTasksEXT.
    #[must_use]
    pub fn is_mesh_pipeline(&self) -> bool {
        self.shared.is_mesh_pipeline()
    }

    /// Mesh pipeline drawn through the compute emulation (MeshEmulationSetup).
    #[must_use]
    pub fn is_emulated_mesh(&self) -> bool {
        self.shared.mesh_emulation.is_some()
    }

    /// Output bytes the emulation needs for one mesh workgroup.
    #[must_use]
    pub fn mesh_emulation_block_bytes(&self) -> u64 {
        self.mesh_emulation().map_or(0, |mesh_emulation| u64::from(mesh_emulation.block_words) * 4)
    }

    /// Vertices of the emulation's point, line or triangle list for one mesh workgroup.
    #[must_use]
    pub fn mesh_emulation_vertices_per_group(&self) -> u32 {
        self.mesh_emulation().map_or(0, MeshEmulationSetup::vertices_per_group)
    }

    /// The emulation's setup (output layout), or None.
    #[must_use]
    pub fn mesh_emulation(&self) -> Option<&MeshEmulationSetup> {
        self.shared.mesh_emulation.as_ref()
    }

    pub fn set_mesh_emulation_chunks(&mut self, chunks: MeshEmulationChunks) {
        self.mesh_chunks = chunks;
    }

    #[must_use]
    pub fn mesh_emulation_has_task(&self) -> bool {
        self.mesh_emulation().is_some_and(|mesh_emulation| mesh_emulation.has_task)
    }

    #[must_use]
    pub fn mesh_emulation_payload_stride(&self) -> u32 {
        self.mesh_emulation().map_or(0, |mesh_emulation| mesh_emulation.payload_stride)
    }

    /// `QuickKeyHash`
    #[must_use]
    pub fn quick_key_hash(k: &GraphicsPipelineCacheKey) -> u64 {
        let s0 = u64::from(k.state.raw1) | u64::from(k.state.raw2) << 32;
        let cf = u64::from_le_bytes(k.state.color_formats);
        let hashes = &k.unique_hashes;
        let mut h = hashes[1] ^ hashes[5].wrapping_mul(0x9e37_79b9_7f4a_7c15);
        h ^= (hashes[0] ^ hashes[2] ^ hashes[3] ^ hashes[4]).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        h ^= (s0 ^ cf.wrapping_mul(0x517c_c1b7_2722_0a95) ^ u64::from(k.state.raw2))
            .wrapping_mul(0x94d0_49bb_1331_11eb);
        h
    }

    pub fn add_transition(&mut self, transition: *mut GraphicsPipeline) {
        // SAFETY: the pipeline cache gives a pipeline that it has, and clears the transitions when it evicts one. It may be
        // this one, whose key is behind an Arc and is not written.
        let key = unsafe { *(*transition).key() };
        self.transition_hashes.push(Self::quick_key_hash(&key));
        self.transition_keys.push(key);
        self.transitions.push(transition);
    }

    /// `Next`
    pub fn next(
        &mut self,
        current_key: &GraphicsPipelineCacheKey,
    ) -> Option<*mut GraphicsPipeline> {
        if self.shared.key == *current_key {
            return Some(self);
        }
        let h = Self::quick_key_hash(current_key);
        let i = (0..self.transition_hashes.len())
            .find(|&i| self.transition_hashes[i] == h && self.transition_keys[i] == *current_key)?;
        self.transition_hashes.swap(0, i);
        self.transition_keys.swap(0, i);
        self.transitions.swap(0, i);
        Some(self.transitions[0])
    }

    /// The frame the pipeline cache last handed this pipeline out (evicts long unused ones).
    pub const fn mark_used(&mut self, frame: u64) {
        self.last_use_frame = frame;
        self.used = true;
    }

    #[must_use]
    pub const fn last_use(&self) -> u64 {
        self.last_use_frame
    }

    /// Whether the cache has handed this pipeline out at all (frame 0 included), as opposed to a
    /// pipeline prebuilt from the disk cache that no draw has used yet.
    #[must_use]
    pub const fn was_used(&self) -> bool {
        self.used
    }

    /// The constant buffer slots each program binds as storage buffer pointers
    #[must_use]
    pub const fn mapped_pointers(&self) -> &evicted_pointer_slots::Slots {
        &self.mapped_pointers
    }

    pub fn set_mapped_pointers(&mut self, slots: evicted_pointer_slots::Slots) {
        self.mapped_pointers = slots;
    }

    pub const fn set_depth_feedback(&mut self, feedback: DepthFeedback) {
        self.depth_feedback = feedback;
    }

    /// Moves out the SPIR-V kept after the build, with the stage infos: for a built pipeline being
    /// evicted
    #[must_use]
    pub fn take_kept_stages(&mut self) -> KeptGraphicsStages {
        let mut kept = KeptGraphicsStages {
            spirv: std::mem::take(&mut self.shared.state().kept_spirv),
            infos: Default::default(),
            mesh_emulation: self.shared.mesh_emulation.clone(),
            mapped_pointers: self.mapped_pointers.clone(),
        };
        for (stage, info) in self.shared.stage_infos.iter().enumerate() {
            if !kept.spirv[stage].is_empty() {
                kept.infos[stage] = Some(Box::new(info.clone()));
            }
        }
        kept
    }

    /// Forgets the transitions, which may point to pipelines the cache evicted.
    pub fn clear_transitions(&mut self) {
        self.transition_hashes.clear();
        self.transition_keys.clear();
        self.transitions.clear();
    }

    #[must_use]
    pub const fn writes_storage(&self) -> bool {
        self.writes_storage
    }

    /// Writes storage images or image buffers (their images are marked modified when resolved).
    #[must_use]
    pub const fn writes_images(&self) -> bool {
        self.writes_images
    }

    #[must_use]
    pub fn is_built(&self) -> bool {
        if self.built_cached.load(Ordering::Relaxed) {
            return true;
        }
        if self.build.is_built() {
            self.built_cached.store(true, Ordering::Relaxed);
            return true;
        }
        false
    }

    /// Builds it on this thread, for a pipeline made with `PipelineBuildQueue::owner_builds`
    pub fn build(&self) {
        self.build.build();
    }

    /// Waits up to `timeout` for the build; true when built.
    #[must_use]
    pub fn wait_built(&self, timeout: Duration) -> bool {
        self.build.wait_for(timeout)
    }

    /// True once a single capped bounded wait has already timed out for this pipeline.
    #[must_use]
    pub fn wait_timed_out(&self) -> bool {
        self.shared.wait_timed_out.load(Ordering::Relaxed)
    }

    /// Marks that a single capped bounded wait timed out for this pipeline so later draws skip
    /// immediately instead of re-burning the frame budget.
    pub fn mark_wait_timed_out(&self) {
        self.shared.wait_timed_out.store(true, Ordering::Relaxed);
    }

    #[must_use]
    pub fn failed(&self) -> bool {
        self.build.failed()
    }

    /// Fast draw (nx2_fast_draw.h): whether draws can keep the image views and samplers the last
    /// captured Configure resolved. Handles computed at draw time are evaluated again for each
    /// delta draw (`computed_handles_changed`).
    #[must_use]
    pub fn takes_delta_draws(&self) -> bool {
        self.delta_blocker == DeltaBlocker::None && self.delta_views_valid
    }

    #[must_use]
    pub fn delta_draw_blocker(&self) -> DeltaBlocker {
        if self.delta_blocker != DeltaBlocker::None || self.delta_views_valid {
            self.delta_blocker
        } else {
            DeltaBlocker::NotConfigured
        }
    }

    /// Constant buffer slots per stage the pipeline reads texture and image handles from.
    #[must_use]
    pub const fn handle_constant_buffers(&self) -> &[u32; NUM_STAGES] {
        &self.handle_constant_buffers
    }

    /// The bytes [first, second) of a handle_constant_buffers slot that handles are read from.
    #[must_use]
    pub const fn handle_range(&self, stage: usize, slot: u32) -> (u32, u32) {
        self.handle_ranges[stage][slot as usize]
    }

    /// The same bytes word by word: sorted, disjoint ranges within handle_range.
    #[must_use]
    pub fn handle_words(&self, stage: usize, slot: u32) -> &[(u32, u32)] {
        let (first, count) = self.handle_word_index[stage][slot as usize];
        &self.handle_words[usize::from(first)..usize::from(first) + usize::from(count)]
    }

    /// The next Configure keeps the views and samplers it resolves for delta draws. With
    /// `verify`, it first compares them with the ones kept before; `delta_mismatch` reports it.
    pub const fn capture_next_delta(&mut self, verify: bool) {
        self.capture_delta = true;
        self.verify_delta = verify;
    }

    #[must_use]
    pub const fn delta_mismatch(&self) -> bool {
        self.delta_mismatch
    }

    /// Whether an image the kept views sample has an upload pending or a newer alias to copy in:
    /// `configure_delta` prepares none, `configure` does.
    #[must_use]
    pub fn delta_images_change(&self, texture_cache: &TextureCache) -> bool {
        texture_cache.sampled_views_change(&self.delta_views)
    }

    /// Whether this pipeline's emulated mesh dispatches may run before the render pass they feed
    /// (`Scheduler::open_hoist_slot`). On MoltenVK, whose GPUs are tile based and pay for every
    /// reopened pass (Apple M6: 35.2 to 36.0 fps in Ocarina of Time); a desktop GPU reopens a pass
    /// for free and gains nothing (RADV), so the dispatches stay in place there.
    fn hoists_mesh_dispatches(&self) -> bool {
        self.shared.mesh_emulation.is_some() && self.shared.device.is_molten_vk()
    }
}

/// The distribution pass: payload, offsets, map and arguments, plus its push
/// constants (`MeshEmulationDistributionConstants`).
fn make_distribution_layouts(
    device: &Device,
) -> VkResult<(vkw::DescriptorSetLayout, vkw::PipelineLayout)> {
    let bindings: [vk::DescriptorSetLayoutBinding<'_>; 4] = std::array::from_fn(|binding| {
        vk::DescriptorSetLayoutBinding::default()
            .binding(binding as u32)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
    });
    let set_layout = device.get_logical().create_descriptor_set_layout(
        &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
    )?;
    let set_layouts = [*set_layout];
    let ranges = [vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::COMPUTE)
        .offset(0)
        .size(size_of::<MeshEmulationDistributionConstants>() as u32)];
    let layout = device.get_logical().create_pipeline_layout(
        &vk::PipelineLayoutCreateInfo::default()
            .set_layouts(&set_layouts)
            .push_constant_ranges(&ranges),
    )?;
    Ok((set_layout, layout))
}

/// Fast handle-program reader for `GraphicsBackSpec::configure_back`: uses a stack-local 4-entry
/// direct-mapped host RAM page cache backed by `BufferCache`'s GPU page TLB, caches resolved
/// storage buffer bases across all descriptors in a stage, and appends directly into `half.handles`.
struct BackHandleReader<'a, 'b> {
    info: &'a Info,
    maxwell3d: &'a Maxwell3D,
    stage: usize,
    gpu_memory: &'a MemoryManager,
    buffer_cache: &'a RefCell<&'b mut BufferCache>,
    map_serial: u64,
    storage_alignment: u64,
    cached_pages: [Cell<u64>; 4],
    cached_ptrs: [Cell<*const u8>; 4],
    storage_bases: [Cell<u64>; Info::MAX_SSBOS],
    known_storage_bases: Cell<u64>,
}

impl<'a, 'b> BackHandleReader<'a, 'b> {
    #[inline]
    fn new(
        info: &'a Info,
        maxwell3d: &'a Maxwell3D,
        stage: usize,
        gpu_memory: &'a MemoryManager,
        buffer_cache: &'a RefCell<&'b mut BufferCache>,
        map_serial: u64,
        storage_alignment: u64,
    ) -> Self {
        Self {
            info,
            maxwell3d,
            stage,
            gpu_memory,
            buffer_cache,
            map_serial,
            storage_alignment,
            cached_pages: [const { Cell::new(!0) }; 4],
            cached_ptrs: [const { Cell::new(std::ptr::null()) }; 4],
            storage_bases: [const { Cell::new(0) }; Info::MAX_SSBOS],
            known_storage_bases: Cell::new(0),
        }
    }

    #[inline(always)]
    fn cbufs(&self) -> &'a [ConstBufferInfo; MAX_CONST_BUFFERS] {
        &self.maxwell3d.state.shader_stages[self.stage].const_buffers
    }

    #[inline(always)]
    fn cbuf_address(&self, cbuf: u32) -> CbufBinding<'a> {
        if let Some(info) = self.cbufs().get(cbuf as usize)
            && info.enabled
        {
            return CbufBinding { address: info.address, size: info.size, inline_data: None };
        }
        if cbuf == 17 && self.maxwell3d.root_tables.loaded {
            let tables = &self.maxwell3d.root_tables.tables;
            // SAFETY: the bytes of the tables' words.
            let bytes = unsafe {
                std::slice::from_raw_parts(std::ptr::from_ref(tables).cast(), size_of_val(tables))
            };
            return CbufBinding { address: 0, size: bytes.len() as u32, inline_data: Some(bytes) };
        }
        CbufBinding::default()
    }

    #[inline(always)]
    fn read_u32(&self, addr: GPUVAddr) -> u32 {
        let off = addr & 0xfff;
        if off <= 0xffc {
            let page = addr & !0xfff;
            let slot = ((page >> 12) & 3) as usize;
            if page == self.cached_pages[slot].get() {
                let ptr = self.cached_ptrs[slot].get();
                if ptr.is_null() {
                    return 0;
                }
                // SAFETY: `ptr` was validated as a 4 KiB direct guest RAM page in `read_u32_miss`.
                return u32::from_le(unsafe {
                    std::ptr::read_unaligned(ptr.add(off as usize).cast::<u32>())
                });
            }
            return self.read_u32_miss(page, off, slot);
        }
        self.gpu_memory.read_u32(addr)
    }

    #[cold]
    fn read_u32_miss(&self, page: GPUVAddr, off: u64, slot: usize) -> u32 {
        let mut bc = self.buffer_cache.borrow_mut();
        match bc.lookup_gpu_page_tlb_fast(self.gpu_memory, page, self.map_serial) {
            crate::buffer_cache::buffer_cache_base::TlbPage::Host(ptr) => {
                self.cached_pages[slot].set(page);
                self.cached_ptrs[slot].set(ptr);
                // SAFETY: `ptr` is a valid 4 KiB direct guest RAM page and `off <= 0xffc`.
                u32::from_le(unsafe {
                    std::ptr::read_unaligned(ptr.add(off as usize).cast::<u32>())
                })
            }
            crate::buffer_cache::buffer_cache_base::TlbPage::Phys(paddr) => {
                bc.device_memory().physical().read::<u32>(nx2_types::PAddr(paddr.0 + off))
            }
            crate::buffer_cache::buffer_cache_base::TlbPage::Unmapped => {
                self.cached_pages[slot].set(page);
                self.cached_ptrs[slot].set(std::ptr::null());
                0
            }
        }
    }

    #[inline(always)]
    fn read_u64(&self, addr: GPUVAddr) -> u64 {
        let off = addr & 0xfff;
        if off <= 0xff8 {
            let page = addr & !0xfff;
            let slot = ((page >> 12) & 3) as usize;
            if page == self.cached_pages[slot].get() {
                let ptr = self.cached_ptrs[slot].get();
                if ptr.is_null() {
                    return 0;
                }
                // SAFETY: `ptr` was validated as a 4 KiB direct guest RAM page in `read_u64_miss`.
                return u64::from_le(unsafe {
                    std::ptr::read_unaligned(ptr.add(off as usize).cast::<u64>())
                });
            }
            return self.read_u64_miss(page, off, slot);
        }
        self.gpu_memory.read_u64(addr)
    }

    #[cold]
    fn read_u64_miss(&self, page: GPUVAddr, off: u64, slot: usize) -> u64 {
        let mut bc = self.buffer_cache.borrow_mut();
        match bc.lookup_gpu_page_tlb_fast(self.gpu_memory, page, self.map_serial) {
            crate::buffer_cache::buffer_cache_base::TlbPage::Host(ptr) => {
                self.cached_pages[slot].set(page);
                self.cached_ptrs[slot].set(ptr);
                // SAFETY: `ptr` is a valid 4 KiB direct guest RAM page and `off <= 0xff8`.
                u64::from_le(unsafe {
                    std::ptr::read_unaligned(ptr.add(off as usize).cast::<u64>())
                })
            }
            crate::buffer_cache::buffer_cache_base::TlbPage::Phys(paddr) => {
                bc.device_memory().physical().read::<u64>(nx2_types::PAddr(paddr.0 + off))
            }
            crate::buffer_cache::buffer_cache_base::TlbPage::Unmapped => {
                self.cached_pages[slot].set(page);
                self.cached_ptrs[slot].set(std::ptr::null());
                0
            }
        }
    }

    #[inline(always)]
    fn storage_base(&self, binding: u32) -> GPUVAddr {
        let idx = binding as usize;
        if idx >= Info::MAX_SSBOS {
            return 0;
        }
        let known = self.known_storage_bases.get();
        if (known >> binding) & 1 != 0 {
            return self.storage_bases[idx].get();
        }
        let base = storage_buffer_base(
            self.info,
            binding,
            |addr| self.read_u64(addr),
            |cbuf| self.cbuf_address(cbuf),
            self.storage_alignment,
        );
        self.storage_bases[idx].set(base);
        self.known_storage_bases.set(known | (1 << binding));
        base
    }

    #[inline]
    fn evaluate(&self, program: u32, element: u32) -> u32 {
        evaluate_texture_handle_cached(
            self.info,
            program,
            |cbuf| self.cbuf_address(cbuf),
            |addr| self.read_u32(addr),
            |binding| self.storage_base(binding),
            element,
        )
    }

    #[inline]
    fn evaluate_all_into(&self, program: u32, count: u32, out: &mut Vec<u32>) {
        evaluate_texture_handles_cached(
            self.info,
            program,
            |cbuf| self.cbuf_address(cbuf),
            |addr| self.read_u32(addr),
            |binding| self.storage_base(binding),
            count,
            |_, raw| out.push(raw),
        );
    }
}

/// Reads of a stage's constant buffers and of memory for texture handles, as the draw sees them
struct HandleReader<'a> {
    info: &'a Info,
    maxwell3d: &'a Maxwell3D,
    stage: usize,
    gpu_memory: &'a MemoryManager,
    storage_alignment: u64,
    via_header_index: bool,
    last_handle_page: Cell<u64>,
    last_handle_page_ptr: Cell<Option<DAddr>>,
}

impl<'a> HandleReader<'a> {
    fn new(
        info: &'a Info,
        maxwell3d: &'a Maxwell3D,
        stage: usize,
        gpu_memory: &'a MemoryManager,
        storage_alignment: u64,
    ) -> Self {
        Self {
            info,
            maxwell3d,
            stage,
            gpu_memory,
            storage_alignment,
            via_header_index: maxwell3d.regs.sampler_binding == SamplerBinding::ViaHeaderBinding,
            last_handle_page: Cell::new(!0),
            last_handle_page_ptr: Cell::new(None),
        }
    }

    fn cbufs(&self) -> &'a [ConstBufferInfo; MAX_CONST_BUFFERS] {
        &self.maxwell3d.state.shader_stages[self.stage].const_buffers
    }

    fn cbuf_address(&self, cbuf: u32) -> CbufBinding<'a> {
        if let Some(info) = self.cbufs().get(cbuf as usize)
            && info.enabled
        {
            return CbufBinding { address: info.address, size: info.size, inline_data: None };
        }
        if cbuf == 17 && self.maxwell3d.root_tables.loaded {
            let tables = &self.maxwell3d.root_tables.tables;
            // SAFETY: the bytes of the tables' words.
            let bytes = unsafe {
                std::slice::from_raw_parts(std::ptr::from_ref(tables).cast(), size_of_val(tables))
            };
            return CbufBinding { address: 0, size: bytes.len() as u32, inline_data: Some(bytes) };
        }
        CbufBinding::default()
    }

    fn read_u32(&self, addr: GPUVAddr) -> u32 {
        let off = addr & 0xFFF;
        if off <= 0xFFC {
            let page = addr >> 12;
            if page != self.last_handle_page.get() {
                self.last_handle_page.set(page);
                self.last_handle_page_ptr.set(self.gpu_memory.get_pointer(page << 12));
            }
            if let Some(ptr) = self.last_handle_page_ptr.get() {
                return self.gpu_memory.memory().read_u32(ptr + off);
            }
        }
        self.gpu_memory.read_u32(addr)
    }

    fn read_cbuf_word(&self, cbuf_index: u32, offset: u32) -> u32 {
        let cbuf = &self.cbufs()[cbuf_index as usize];
        if cbuf_index == 17 && !cbuf.enabled {
            let tables = &self.maxwell3d.root_tables.tables;
            if self.maxwell3d.root_tables.loaded
                && offset % 4 == 0
                && (offset as usize) < size_of_val(tables)
            {
                return tables[offset as usize / 256][(offset as usize % 256) / 4];
            }
            return 0;
        }
        self.read_u32(cbuf.address + u64::from(offset))
    }

    fn read_u64(&self, addr: GPUVAddr) -> u64 {
        let off = addr & 0xFFF;
        if off <= 0xFF8 {
            let page = addr >> 12;
            if page != self.last_handle_page.get() {
                self.last_handle_page.set(page);
                self.last_handle_page_ptr.set(self.gpu_memory.get_pointer(page << 12));
            }
            if let Some(ptr) = self.last_handle_page_ptr.get() {
                return self.gpu_memory.memory().read_u64(ptr + off);
            }
        }
        self.gpu_memory.read_u64(addr)
    }

    /// `storage_base` of `EvaluateTextureHandle`
    fn storage_base(&self, binding: u32) -> GPUVAddr {
        storage_buffer_base(
            self.info,
            binding,
            |addr| self.read_u64(addr),
            |cbuf| self.cbuf_address(cbuf),
            self.storage_alignment,
        )
    }

    /// `EvaluateTextureHandle`
    fn evaluate(&self, program: u32, element: u32) -> u32 {
        evaluate_texture_handle_cached(
            self.info,
            program,
            |cbuf| self.cbuf_address(cbuf),
            |addr| self.read_u32(addr),
            |binding| self.storage_base(binding),
            element,
        )
    }

    /// `EvaluateTextureHandles`: the values that `evaluate` gives, reading the words the elements share once
    fn evaluate_all(&self, program: u32, count: u32) -> Vec<u32> {
        let mut values = Vec::with_capacity(count as usize);
        evaluate_texture_handles_cached(
            self.info,
            program,
            |cbuf| self.cbuf_address(cbuf),
            |addr| self.read_u32(addr),
            |binding| self.storage_base(binding),
            count,
            |_, raw| values.push(raw),
        );
        values
    }

    fn is_bound(&self, cbuf: u32) -> bool {
        self.cbufs()[cbuf as usize].enabled || (cbuf == 17 && self.maxwell3d.root_tables.loaded)
    }

    fn read_raw(&self, desc: &impl Descriptor, index: u32) -> u32 {
        if desc.handle_program() != !0 {
            return self.evaluate(desc.handle_program(), index);
        }
        debug_assert!(self.is_bound(desc.cbuf_index()));
        let offset = desc.cbuf_offset() + (index << desc.size_shift().unwrap_or(0));
        if let Some((secondary_index, secondary_offset, secondary_shift)) = desc.secondary() {
            debug_assert!(self.is_bound(secondary_index));
            let lhs_raw = self.read_cbuf_word(desc.cbuf_index(), offset) << desc.shift_left();
            let rhs_raw = self.read_cbuf_word(secondary_index, secondary_offset) << secondary_shift;
            return lhs_raw | rhs_raw;
        }
        self.read_cbuf_word(desc.cbuf_index(), offset)
    }

    /// `read_handle`. `note_computed` gets the value of a handle that a program computes.
    fn read_handle(
        &self,
        desc: &impl Descriptor,
        index: u32,
        note_computed: &mut dyn FnMut(u32, u32),
    ) -> (u32, u32) {
        if desc.handle_program() != !0 {
            // Read by the shader from a storage buffer: computed for this draw.
            let value = self.evaluate(desc.handle_program(), index);
            note_computed(index, value);
            return texture_pair(value, self.via_header_index);
        }
        debug_assert!(self.is_bound(desc.cbuf_index()));
        let offset = desc.cbuf_offset() + (index << desc.size_shift().unwrap_or(0));
        if let Some((secondary_index, secondary_offset, secondary_shift)) = desc.secondary() {
            debug_assert!(self.is_bound(secondary_index));
            let lhs_raw = self.read_cbuf_word(desc.cbuf_index(), offset) << desc.shift_left();
            let rhs_raw = self.read_cbuf_word(secondary_index, secondary_offset) << secondary_shift;
            return texture_pair(lhs_raw | rhs_raw, self.via_header_index);
        }
        texture_pair(self.read_cbuf_word(desc.cbuf_index(), offset), self.via_header_index)
    }
}

impl ComputedHandles {
    /// Records each handle computed at draw time (`computed_handles_changed` evaluates them again):
    /// one entry per descriptor, and its elements' values in order.
    fn note(
        &mut self,
        stage: usize,
        kind: ComputedHandleKind,
        descriptor: usize,
        element: u32,
        value: u32,
    ) {
        if element == 0 {
            self.handles.push(ComputedHandle {
                stage: stage as u8,
                kind,
                descriptor: descriptor as u16,
                count: 0,
                first_value: self.values.len() as u32,
            });
        }
        self.handles.last_mut().expect("the entry of element 0").count += 1;
        self.values.push(value);
    }
}

/// What a draw resolves for its images
#[derive(Default)]
struct ResolvedImages {
    views: Vec<ImageViewInOut>,
    samplers: Vec<SamplerId>,
    /// Large handle arrays read from the handle cache: where their views start and a key that is
    /// the same exactly when their texture header indices are (`TextureCache::reuse_image_view_range`).
    array_keys: Vec<(u32, u64)>,
    /// Texture arrays of 64 or more elements: the first view and the count
    array_ranges: Vec<(u32, u32)>,
    range_in_set1: Vec<bool>,
    range_fill: Vec<u64>,
    /// The distinct views of each range, for the checks that only ask which images are sampled.
    range_distinct: Vec<Option<Arc<Vec<ImageViewInOut>>>>,
    fragment_range_start: usize,
    sampled_views_scratch: Vec<ImageViewInOut>,
}

impl ResolvedImages {
    fn clear_for_reuse(&mut self) {
        self.views.clear();
        self.samplers.clear();
        self.array_keys.clear();
        self.array_ranges.clear();
        self.range_in_set1.clear();
        self.range_fill.clear();
        self.range_distinct.clear();
        self.fragment_range_start = 0;
        self.sampled_views_scratch.clear();
    }

    fn key_at(&self, first: u32) -> u64 {
        self.array_keys.iter().find(|(offset, _)| *offset == first).map_or(0, |&(_, key)| key)
    }

    /// Which images the draw samples, each array's views once: the same answers for the
    /// checks that ask only that. Reuses `sampled_views_scratch` to avoid per-draw allocation.
    fn build_sampled_views(&mut self) -> bool {
        if self.range_distinct.is_empty() {
            return false;
        }
        self.sampled_views_scratch.clear();
        let mut cursor = 0;
        for (&(first, count), distinct) in self.array_ranges.iter().zip(&self.range_distinct) {
            let Some(distinct) = distinct.as_ref() else {
                return false;
            };
            self.sampled_views_scratch.extend_from_slice(&self.views[cursor..first as usize]);
            self.sampled_views_scratch.extend_from_slice(distinct);
            cursor = (first + count) as usize;
        }
        self.sampled_views_scratch.extend_from_slice(&self.views[cursor..]);
        true
    }
}

const fn image_in_out(index: u32, blacklist: bool, id: ImageViewId) -> ImageViewInOut {
    ImageViewInOut { index, blacklist, id }
}

fn same_view(lhs: &ImageViewInOut, rhs: &ImageViewInOut) -> bool {
    lhs.index == rhs.index && lhs.id == rhs.id
}

fn same_views(lhs: &[ImageViewInOut], rhs: &[ImageViewInOut]) -> bool {
    lhs.len() == rhs.len() && lhs.iter().zip(rhs).all(|(lhs, rhs)| same_view(lhs, rhs))
}

/// Whether the last payload has the bytes of the queue's entries. An entry's unused bytes may differ where its value does
/// not, which only costs writing the descriptors again, as in C++.
///
/// # Safety
/// `entries` has `count` entries.
unsafe fn same_payload(
    last: &[DescriptorUpdateEntry],
    entries: *const DescriptorUpdateEntry,
    count: usize,
) -> bool {
    unsafe extern "C" {
        fn memcmp(lhs: *const c_void, rhs: *const c_void, count: usize) -> c_int;
    }
    // SAFETY: both have as many bytes, if the last one has as many entries. It is C's function, as the unused bytes may never
    // have been written, which a comparison of slices may not read.
    last.len() == count
        && (count == 0
            || unsafe {
                memcmp(
                    last.as_ptr().cast(),
                    entries.cast(),
                    count * size_of::<DescriptorUpdateEntry>(),
                )
            } == 0)
}

impl GraphicsPipeline {
    /// Whether draws using this pipeline can be unlent to `GPURender` (`CanUnlend`).
    #[must_use]
    pub fn can_unlend(&self) -> bool {
        !self.spec.has_texture_buffers
            && !self.spec.has_image_buffers
            && self.shared.mesh_emulation.is_none()
            && !self.failed()
    }

    /// Immutable back-half descriptor/buffer metadata for `GPUBack::configure_back`.
    #[must_use]
    pub fn back_spec(&self) -> Arc<GraphicsBackSpec> {
        Arc::clone(&self.back_spec)
    }

    /// `GraphicsPipeline::ConfigureRender` (`vk_graphics_pipeline.cpp:1925-2246`): replays
    /// `GPUBack`-collected buffer commands and descriptor entries on `GPURender`, resolves
    /// textures/images/render targets, and records the draw binding.
    #[expect(clippy::too_many_arguments)]
    pub fn configure_render(
        &mut self,
        scheduler: &mut Scheduler,
        state_tracker: &mut StateTracker,
        texture_cache: &mut TextureCache,
        texture_cache_runtime: &mut TextureCacheRuntime,
        memory_allocator: &MemoryAllocator,
        staging_pool: &mut StagingBufferPool,
        blit_image: &mut BlitImageHelper,
        descriptor_pool: &mut DescriptorPool,
        guest_descriptor_queue: &mut GuestDescriptorQueue,
        compute_pass_descriptor_queue: &mut ComputePassDescriptorQueue,
        descriptor_buffer_ring: &mut DescriptorBufferRing,
        bindless_heap: Option<&mut BindlessHeap>,
        render_pass_cache: &mut RenderPassCache,
        channel: &mut ChannelInfo<'_>,
        null_buffer_address: vk::DeviceAddress,
        render_uniforms: Option<&mut RenderUniformResolver>,
        device_memory: &MaxwellDeviceMemoryManager,
        half: &mut GraphicsBackHalf,
        is_indexed: bool,
    ) -> bool {
        self.configure_render_impl(
            &mut ConfigureContext {
                scheduler,
                state_tracker,
                buffer_cache: None,
                buffer_cache_runtime: None,
                texture_cache,
                texture_cache_runtime,
                memory_allocator,
                staging_pool,
                blit_image,
                descriptor_pool,
                guest_descriptor_queue,
                compute_pass_descriptor_queue,
                descriptor_buffer_ring,
                bindless_heap,
                render_pass_cache,
                channel,
                null_buffer_address,
            },
            render_uniforms,
            device_memory,
            half,
            is_indexed,
        )
    }

    #[expect(clippy::too_many_arguments)]
    pub fn configure(
        &mut self,
        scheduler: &mut Scheduler,
        state_tracker: &mut StateTracker,
        buffer_cache: &mut BufferCache,
        buffer_cache_runtime: &mut BufferCacheRuntime,
        texture_cache: &mut TextureCache,
        texture_cache_runtime: &mut TextureCacheRuntime,
        memory_allocator: &MemoryAllocator,
        staging_pool: &mut StagingBufferPool,
        blit_image: &mut BlitImageHelper,
        descriptor_pool: &mut DescriptorPool,
        guest_descriptor_queue: &mut GuestDescriptorQueue,
        compute_pass_descriptor_queue: &mut ComputePassDescriptorQueue,
        descriptor_buffer_ring: &mut DescriptorBufferRing,
        bindless_heap: Option<&mut BindlessHeap>,
        render_pass_cache: &mut RenderPassCache,
        channel: &mut ChannelInfo<'_>,
        is_indexed: bool,
    ) -> bool {
        let null_buffer_address = buffer_cache_runtime.null_buffer_address_ro();
        self.configure_impl(
            &mut ConfigureContext {
                scheduler,
                state_tracker,
                buffer_cache: Some(buffer_cache),
                buffer_cache_runtime: Some(buffer_cache_runtime),
                texture_cache,
                texture_cache_runtime,
                memory_allocator,
                staging_pool,
                blit_image,
                descriptor_pool,
                guest_descriptor_queue,
                compute_pass_descriptor_queue,
                descriptor_buffer_ring,
                bindless_heap,
                render_pass_cache,
                channel,
                null_buffer_address,
            },
            is_indexed,
        )
    }

    /// Resolves and binds every buffer as `configure` does (storage buffer addresses are read from
    /// the constant buffers again) and records the draw's descriptors with the image views,
    /// samplers and texture buffers the last captured Configure resolved. False when the draw
    /// can't be recorded, as for `configure`.
    #[expect(clippy::too_many_arguments)]
    pub fn configure_delta(
        &mut self,
        scheduler: &mut Scheduler,
        state_tracker: &mut StateTracker,
        buffer_cache: &mut BufferCache,
        buffer_cache_runtime: &mut BufferCacheRuntime,
        texture_cache: &mut TextureCache,
        texture_cache_runtime: &mut TextureCacheRuntime,
        memory_allocator: &MemoryAllocator,
        staging_pool: &mut StagingBufferPool,
        blit_image: &mut BlitImageHelper,
        descriptor_pool: &mut DescriptorPool,
        guest_descriptor_queue: &mut GuestDescriptorQueue,
        compute_pass_descriptor_queue: &mut ComputePassDescriptorQueue,
        descriptor_buffer_ring: &mut DescriptorBufferRing,
        bindless_heap: Option<&mut BindlessHeap>,
        render_pass_cache: &mut RenderPassCache,
        channel: &mut ChannelInfo<'_>,
        is_indexed: bool,
    ) -> bool {
        let null_buffer_address = buffer_cache_runtime.null_buffer_address_ro();
        self.configure_delta_impl(
            &mut ConfigureContext {
                scheduler,
                state_tracker,
                buffer_cache: Some(buffer_cache),
                buffer_cache_runtime: Some(buffer_cache_runtime),
                texture_cache,
                texture_cache_runtime,
                memory_allocator,
                staging_pool,
                blit_image,
                descriptor_pool,
                guest_descriptor_queue,
                compute_pass_descriptor_queue,
                descriptor_buffer_ring,
                bindless_heap,
                render_pass_cache,
                channel,
                null_buffer_address,
            },
            is_indexed,
        )
    }

    /// Records the draws of the emulated mesh dispatch that `configure` recorded. The arguments are those of every function
    /// that the rasterizer calls so.
    #[expect(clippy::too_many_arguments)]
    pub fn record_mesh_emulation_draw(
        &mut self,
        scheduler: &mut Scheduler,
        _state_tracker: &mut StateTracker,
        _buffer_cache: &mut BufferCache,
        _buffer_cache_runtime: &mut BufferCacheRuntime,
        _texture_cache: &mut TextureCache,
        _texture_cache_runtime: &mut TextureCacheRuntime,
        _memory_allocator: &MemoryAllocator,
        _staging_pool: &mut StagingBufferPool,
        _blit_image: &mut BlitImageHelper,
        _descriptor_pool: &mut DescriptorPool,
        _guest_descriptor_queue: &mut GuestDescriptorQueue,
        _compute_pass_descriptor_queue: &mut ComputePassDescriptorQueue,
        _descriptor_buffer_ring: &mut DescriptorBufferRing,
        _bindless_heap: Option<&mut BindlessHeap>,
        _render_pass_cache: &mut RenderPassCache,
        _channel: &mut ChannelInfo<'_>,
    ) {
        // The cell of the dispatch configure_draw recorded for this draw, if dispatches are hoisted.
        let draws = self.pending_mesh_draws.take().unwrap_or_else(|| Arc::clone(&self.mesh_draws));
        let shared = Arc::clone(&self.shared);
        let worker = scheduler.worker_state();
        scheduler.record(move |cmdbuf| {
            if worker.graphics_pipeline_missing() {
                return;
            }
            let layout = shared.pipeline_layout;
            let primitive_id_base = shared
                .mesh_emulation
                .as_ref()
                .is_some_and(|mesh_emulation| mesh_emulation.primitive_id_base);
            for draw in &*draws.lock().unwrap_or_else(PoisonError::into_inner) {
                cmdbuf.bind_descriptor_sets(
                    vk::PipelineBindPoint::GRAPHICS,
                    layout,
                    0,
                    &[draw.descriptor_set],
                    &[],
                );
                if draw.args.buffer != vk::Buffer::null() {
                    cmdbuf.draw_indirect(
                        draw.args.buffer,
                        draw.args.offset + u64::from(MESH_EMULATION_DRAW_ARGS_OFFSET),
                        1,
                        0,
                    );
                } else {
                    if primitive_id_base {
                        push_constants_at(
                            cmdbuf,
                            layout,
                            vk::ShaderStageFlags::ALL_GRAPHICS | vk::ShaderStageFlags::COMPUTE,
                            MESH_EMULATION_BASE_OFFSET,
                            &draw.primitive_base,
                        );
                    }
                    cmdbuf.draw(draw.vertices, 1, 0, 0);
                }
            }
        });
    }

    /// Sets current_separate_set to set 1 holding `refs` (none without set 1). False when no set
    /// could be made: the draw is skipped.
    fn bind_separate_set(
        &mut self,
        context: &ConfigureContext<'_, '_>,
        refs: &SeparateArrayRefs,
    ) -> bool {
        self.current_separate_set = None;
        if self.separate_set_layout == vk::DescriptorSetLayout::null() {
            return true;
        }
        self.current_separate_set = with_separate_set_cache(context.descriptor_pool, |cache| {
            cache.get(
                &self.shared.device,
                context.scheduler,
                self.separate_set_layout,
                &self.separate_arrays,
                refs,
            )
        });
        self.current_separate_set.is_some()
    }

    /// NX2EMU_VERTEX_BIND_CHECK: has the arena check the vertex buffers this draw reads.
    pub fn check_vertex_reads(
        &self,
        scheduler: &mut Scheduler,
        buffer_cache: &BufferCache,
        buffer_cache_runtime: &mut BufferCacheRuntime,
        maxwell3d: &Maxwell3D,
    ) {
        let (key, device, regs) = (&self.shared.key, &self.shared.device, &maxwell3d.regs);
        let mut reads = self.static_vertex_reads;
        if key.state.dynamic_vertex_input() != 0 {
            let max_attributes = device.get_max_vertex_input_attributes();
            let loads = if max_attributes as usize >= NUM_VERTEX_ATTRIBUTES {
                self.vertex_generic_loads
            } else {
                self.vertex_generic_loads & ((1 << max_attributes) - 1)
            };
            reads = vertex_buffers_read(
                &regs.vertex_attrib_format,
                loads,
                device.get_max_vertex_input_bindings().min(NUM_VERTEX_ARRAYS as u32),
            );
        }
        if reads == 0 {
            return;
        }
        let mut disabled = 0;
        for (index, stream) in regs.vertex_streams.iter().enumerate() {
            disabled |= u32::from(stream.enable() == 0) << index;
        }
        buffer_cache_runtime.arena().check_vertex_reads(
            Some(scheduler),
            &VertexReads {
                pipeline: key.hash_value(),
                vertex: key.unique_hashes[1],
                fragment: key.unique_hashes[5],
                reads,
                enabled: buffer_cache.enabled_vertex_buffers_mask(),
                disabled,
            },
        );
    }

    /// Whether a handle the last captured Configure computed at draw time (a handle program, which
    /// reads constant and storage buffers) evaluates to another value now: a delta draw would keep
    /// views and samplers resolved from the old one.
    #[must_use]
    pub fn computed_handles_changed(
        &self,
        _device_memory: &MaxwellDeviceMemoryManager,
        maxwell3d: &Maxwell3D,
        gpu_memory: &MemoryManager,
    ) -> bool {
        self.delta_computed.handles.iter().any(|handle| {
            let info = &self.shared.stage_infos[usize::from(handle.stage)];
            let descriptor = usize::from(handle.descriptor);
            let program = match handle.kind {
                ComputedHandleKind::TextureBuffer => {
                    info.texture_buffer_descriptors[descriptor].handle_program
                }
                ComputedHandleKind::ImageBuffer => {
                    info.image_buffer_descriptors[descriptor].handle_program
                }
                ComputedHandleKind::Texture => info.texture_descriptors[descriptor].handle_program,
                ComputedHandleKind::Image => info.image_descriptors[descriptor].handle_program,
            };
            // Each element as configure_impl computes it.
            let reader = HandleReader::new(
                info,
                maxwell3d,
                usize::from(handle.stage),
                gpu_memory,
                self.shared.device.get_storage_buffer_alignment(),
            );
            let first = handle.first_value as usize;
            reader.evaluate_all(program, handle.count)
                != self.delta_computed.values[first..first + handle.count as usize]
        })
    }
}

impl GraphicsPipeline {
    fn bind_storage_buffers(
        &self,
        context: &mut ConfigureContext<'_, '_>,
        stage: usize,
        has_storage_buffers: bool,
    ) {
        let gpu_memory = context.gpu_memory();
        buffers!(context, unbind_graphics_storage_buffers(stage));
        if !has_storage_buffers {
            return;
        }
        let descriptors = &self.shared.stage_infos[stage].storage_buffers_descriptors;
        for (ssbo_index, desc) in descriptors.iter().enumerate() {
            debug_assert!(desc.count == 1);
            buffers!(
                context,
                bind_graphics_storage_buffer(
                    &*context.channel.maxwell3d,
                    gpu_memory,
                    stage,
                    ssbo_index,
                    desc.cbuf_index,
                    desc.cbuf_offset,
                    desc.is_written,
                    desc.indirect_offset,
                    desc.is_bindless_cbuf
                )
            );
        }
    }

    /// `collect_addresses` for each stage: where the handles of the textures lie. None when a handle is read from
    /// `Maxwell3D::root_tables`, not guest memory.
    fn collect_handle_addresses(&self, maxwell3d: &Maxwell3D) -> Option<Vec<GPUVAddr>> {
        let mut handle_addresses = Vec::new();
        for stage in self.spec.stages() {
            let cbufs = &maxwell3d.state.shader_stages[stage].const_buffers;
            for desc in &self.shared.stage_infos[stage].texture_descriptors {
                if !cbufs[17].enabled
                    && (desc.cbuf_index == 17
                        || (desc.has_secondary && desc.secondary_cbuf_index == 17))
                {
                    return None;
                }
                let cbuf = &cbufs[desc.cbuf_index as usize];
                debug_assert!(cbuf.enabled);
                handle_addresses.extend((0..desc.count).map(|index| {
                    cbuf.address + u64::from(desc.cbuf_offset) + u64::from(index << desc.size_shift)
                }));
            }
        }
        Some(handle_addresses)
    }

    /// A large array of handles read from a constant buffer: resolved from the per-thread
    /// cache while its bytes, sampler word and sampler table are unchanged (HandleArrayEntry).
    fn cached_handle_array(
        context: &mut ConfigureContext<'_, '_>,
        info: &Info,
        stage: usize,
        desc: &TextureDescriptor,
        images: &mut ResolvedImages,
    ) -> bool {
        let gpu_memory = context.gpu_memory();
        let maxwell3d = &*context.channel.maxwell3d;
        let via_header_index = maxwell3d.regs.sampler_binding == SamplerBinding::ViaHeaderBinding;
        let cbufs = &maxwell3d.state.shader_stages[stage].const_buffers;
        if desc.count < HANDLE_ARRAY_MIN_COUNT
            || desc.handle_program != !0
            || desc.handle_is_pointer_word
            || !cbufs[desc.cbuf_index as usize].enabled
            || (desc.has_secondary && !cbufs[desc.secondary_cbuf_index as usize].enabled)
        {
            return false;
        }
        let bytes = u64::from(desc.count) << desc.size_shift;
        let base = cbufs[desc.cbuf_index as usize].address + u64::from(desc.cbuf_offset);
        if gpu_memory.overlaps_syncpoint_shim(base, bytes as usize) {
            return false;
        }
        if !desc.has_secondary {
            // handle_is_storage_pointer: an element that is a storage buffer's pointer word.
            let first = u64::from(desc.cbuf_offset);
            let is_pointer = |storage: &StorageBufferDescriptor| {
                let offset = u64::from(storage.cbuf_offset);
                storage.cbuf_index == desc.cbuf_index
                    && offset + 8 > first
                    && offset < first + bytes
            };
            if info.storage_buffers_descriptors.iter().any(is_pointer) {
                return false;
            }
        }
        let array_key = HandleArrayKey {
            base,
            count: desc.count,
            size_shift: desc.size_shift,
            shift_left: if desc.has_secondary { desc.shift_left } else { 0 },
            secondary_shift_left: if desc.has_secondary { desc.secondary_shift_left } else { 0 },
            has_secondary: desc.has_secondary,
        };
        let secondary = if desc.has_secondary {
            gpu_memory.read_u32(
                cbufs[desc.secondary_cbuf_index as usize].address
                    + u64::from(desc.secondary_cbuf_offset),
            )
        } else {
            0
        };
        let memory = std::ptr::from_ref(gpu_memory).addr();
        HANDLE_ARRAYS.with_borrow_mut(|HandleArrayCache { cache, scratch, sampler_indices }| {
            // C++ compares them where the guest keeps them when the range is one host mapping.
            scratch.resize(bytes as usize, 0);
            gpu_memory.read_block_unsafe(base, scratch);
            if cache.len() > 512 {
                cache.clear();
            }
            let entry = cache.entry(array_key).or_default();
            if entry.valid
                && entry.memory == memory
                && entry.sampler_table == context.texture_cache.graphics_sampler_table_key()
                && entry.sampler_changes == context.texture_cache.graphics_sampler_table_changes()
                && entry.secondary == secondary
                && entry.via_header_index == via_header_index
                && entry.raw == *scratch
                && context.texture_cache.graphics_samplers_match(&entry.sampler_descriptors)
            {
                images.array_keys.push((images.views.len() as u32, entry.serial << 1));
                images.views.extend_from_slice(&entry.views);
                images.samplers.extend_from_slice(&entry.samplers);
                return true;
            }
            entry.valid = false;
            entry.raw.clone_from(scratch);
            sampler_indices.clear();
            entry.samplers.clear();
            entry.views.clear();
            for index in 0..desc.count as usize {
                let at = index << desc.size_shift;
                let word =
                    u32::from_le_bytes(entry.raw[at..at + 4].try_into().expect("four bytes"));
                let raw = if desc.has_secondary {
                    (word << desc.shift_left) | (secondary << desc.secondary_shift_left)
                } else {
                    word
                };
                let handle = texture_pair(raw, via_header_index);
                sampler_indices.push(handle.1);
                entry.samplers.push(textures!(context, get_sampler_id(handle.1, false)));
                entry.views.push(image_in_out(handle.0, false, ImageViewId::default()));
            }
            context.texture_cache.capture_graphics_samplers(
                sampler_indices,
                &entry.samplers,
                &mut entry.sampler_descriptors,
            );
            entry.serial = HANDLE_ARRAY_SERIAL.fetch_add(1, Ordering::Relaxed) + 1;
            images.array_keys.push((images.views.len() as u32, entry.serial << 1));
            images.views.extend_from_slice(&entry.views);
            images.samplers.extend_from_slice(&entry.samplers);
            entry.memory = memory;
            entry.sampler_table = context.texture_cache.graphics_sampler_table_key();
            entry.sampler_changes = context.texture_cache.graphics_sampler_table_changes();
            entry.secondary = secondary;
            entry.via_header_index = via_header_index;
            entry.valid = true;
            true
        })
    }

    /// The textures of a stage, resolved in full (`config_stage`). `handle_reads` gets what a memo is made from, with the
    /// addresses that `collect_handle_addresses` gave.
    fn resolve_textures(
        &self,
        context: &mut ConfigureContext<'_, '_>,
        stage: usize,
        images: &mut ResolvedImages,
        mut computed: Option<&mut ComputedHandles>,
        mut memo: Option<(&[GPUVAddr], &mut Vec<TextureHandleRead>)>,
    ) {
        let info = &self.shared.stage_infos[stage];
        let gpu_memory = context.gpu_memory();
        let alignment = self.shared.device.get_storage_buffer_alignment();
        let mut ptr_elem = self.stage_texture_ptr_base[stage];
        let mut last_sampler_index: Option<u32> = None;
        let mut last_sampler = SamplerId::default();
        macro_rules! add {
            ($handle:expr) => {{
                let handle: (u32, u32) = $handle;
                images.views.push(image_in_out(handle.0, false, ImageViewId::default()));
                if last_sampler_index != Some(handle.1) {
                    last_sampler = textures!(context, get_sampler_id(handle.1, false));
                    last_sampler_index = Some(handle.1);
                }
                images.samplers.push(last_sampler);
            }};
        }
        macro_rules! reader {
            () => {
                HandleReader::new(info, &*context.channel.maxwell3d, stage, gpu_memory, alignment)
            };
        }
        for (descriptor, desc) in info.texture_descriptors.iter().enumerate() {
            let mut note = |element, value| {
                if let Some(computed) = &mut computed {
                    computed.note(stage, ComputedHandleKind::Texture, descriptor, element, value);
                }
            };
            if desc.count > 1 && desc.handle_program != !0 {
                // A table of handles the shader indexes (one shadow map per light, say), read
                // in one go; elements repeating a sampler share its lookup. A pipeline with
                // handle programs never takes the texture memo (texture_memo_eligible).
                let reader = reader!();
                let via_header_index = reader.via_header_index;
                let values = reader.evaluate_all(desc.handle_program, desc.count);
                for (element, raw) in values.into_iter().enumerate() {
                    note(element as u32, raw);
                    add!(texture_pair(raw, via_header_index));
                }
                ptr_elem += desc.count as usize;
                continue;
            }
            if memo.is_none() && Self::cached_handle_array(context, info, stage, desc, images) {
                ptr_elem += desc.count as usize;
                continue;
            }
            // All of them are read first: finding a sampler needs what the reader refers to, and reads no handles.
            let reader = reader!();
            let via_header_index = reader.via_header_index;
            let handles: Vec<(u32, u32)> = (0..desc.count)
                .map(|index| {
                    let element = ptr_elem + index as usize;
                    if self.any_texture_is_storage_ptr && self.texture_is_storage_ptr[element] {
                        NULL_TEXTURE_HANDLE
                    } else {
                        reader.read_handle(desc, index, &mut note)
                    }
                })
                .collect();
            ptr_elem += desc.count as usize;
            for handle in handles {
                add!(handle);
                if let Some((handle_addresses, handle_reads)) = &mut memo {
                    handle_reads.push(TextureHandleRead {
                        address: handle_addresses[handle_reads.len()],
                        raw: if via_header_index { handle.0 } else { handle.0 | (handle.1 << 20) },
                    });
                }
            }
        }
    }

    /// `add_image` for the descriptors of one kind
    fn add_images<D: Descriptor>(
        &self,
        context: &ConfigureContext<'_, '_>,
        stage: usize,
        kind: ComputedHandleKind,
        descriptors: &[D],
        blacklist: impl Fn(&D) -> bool,
        views: &mut Vec<ImageViewInOut>,
        mut computed: Option<&mut ComputedHandles>,
    ) {
        if descriptors.is_empty() {
            return;
        }
        let reader = HandleReader::new(
            &self.shared.stage_infos[stage],
            &*context.channel.maxwell3d,
            stage,
            context.gpu_memory(),
            self.shared.device.get_storage_buffer_alignment(),
        );
        for (descriptor, desc) in descriptors.iter().enumerate() {
            let mut note = |element, value| {
                if let Some(computed) = &mut computed {
                    computed.note(stage, kind, descriptor, element, value);
                }
            };
            for index in 0..desc.count() {
                let handle = reader.read_handle(desc, index, &mut note);
                views.push(image_in_out(handle.0, blacklist(desc), ImageViewId::default()));
            }
        }
    }

    /// Texture arrays of 64 or more elements (Kirby Air Riders binds four 1,024-element tables
    /// to each draw) take the views resolved for the same indices earlier in the frame
    /// (`TextureCache::reuse_image_view_range`); the rest is resolved as usual.
    fn find_array_ranges(&self, images: &mut ResolvedImages) {
        let mut offset = 0;
        for stage in self.spec.stages() {
            if stage == 4 {
                images.fragment_range_start = images.array_ranges.len();
            }
            let stage_info = &self.shared.stage_infos[stage];
            offset += num_descriptors(&stage_info.texture_buffer_descriptors);
            offset += num_descriptors(&stage_info.image_buffer_descriptors);
            for desc in &stage_info.texture_descriptors {
                if desc.count >= HANDLE_ARRAY_MIN_COUNT {
                    images.array_ranges.push((offset, desc.count));
                    images.range_in_set1.push(
                        is_separate_texture_array(desc)
                            && (self.shared.bindless.is_some()
                                || (self.stage_separates[stage]
                                    && self.separate_set_layout
                                        != vk::DescriptorSetLayout::null())),
                    );
                }
                offset += desc.count;
            }
            offset += num_descriptors(&stage_info.image_descriptors);
        }
        debug_assert!(offset as usize == images.views.len());
    }

    fn fill_with_kept_arrays(
        &self,
        context: &mut ConfigureContext<'_, '_>,
        images: &mut ResolvedImages,
    ) {
        let has_images = self.spec.has_images;
        let removal_before = context.texture_cache.image_view_removal_serial();
        let ranges = images.array_ranges.len();
        let mut reused_stack = [false; 16];
        let mut reused_heap = Vec::new();
        let reused: &mut [bool] = if ranges <= reused_stack.len() {
            &mut reused_stack[..ranges]
        } else {
            reused_heap.resize(ranges, false);
            &mut reused_heap
        };
        images.range_distinct.clear();
        images.range_distinct.resize(ranges, None);
        images.range_fill.clear();
        images.range_fill.resize(ranges, 0);
        let mut cursor = 0;
        for i in 0..ranges {
            let (first, count) = images.array_ranges[i];
            let key = images.key_at(first);
            let (first, end) = (first as usize, (first + count) as usize);
            let Some((distinct, fill)) =
                context.texture_cache.reuse_image_view_range(&mut images.views[first..end], key)
            else {
                continue;
            };
            images.range_distinct[i] = Some(distinct);
            images.range_fill[i] = fill;
            reused[i] = true;
            if cursor < first {
                textures!(
                    context,
                    fill_graphics_image_views(&mut images.views[cursor..first], has_images)
                );
            }
            cursor = end;
        }
        if cursor < images.views.len() {
            textures!(context, fill_graphics_image_views(&mut images.views[cursor..], has_images));
        }
        if context.texture_cache.image_view_removal_serial() != removal_before {
            // A view went away while the pieces resolved: ids taken before may be gone with it.
            textures!(context, fill_graphics_image_views(&mut images.views, has_images));
            reused.fill(false);
        }
        for (i, &is_reused) in reused.iter().enumerate() {
            if is_reused {
                continue;
            }
            let (first, count) = images.array_ranges[i];
            let key = images.key_at(first);
            let (distinct, fill) = context.texture_cache.keep_image_view_range(
                &images.views[first as usize..(first + count) as usize],
                key,
            );
            images.range_distinct[i] = Some(distinct);
            images.range_fill[i] = fill;
        }
    }

    /// Reads the handles of a draw's images and finds the views and samplers, from the memo while it holds, with the storage
    /// buffers bound on the way: the first half of `ConfigureImpl`
    fn resolve_images(
        &mut self,
        context: &mut ConfigureContext<'_, '_>,
        captured_delta: bool,
    ) -> ResolvedImages {
        let spec = self.spec;
        let shared = Arc::clone(&self.shared);
        let gpu_memory = context.gpu_memory();
        let mut images = ResolvedImages {
            views: Vec::with_capacity(shared.num_image_elements),
            samplers: Vec::with_capacity(self.num_textures),
            ..Default::default()
        };
        let mut computed = captured_delta.then(ComputedHandles::default);

        // Root-table handles are read from Maxwell3D::root_tables, not guest memory.
        let handle_addresses = if self.texture_memo_eligible {
            self.collect_handle_addresses(context.channel.maxwell3d)
        } else {
            None
        };
        let use_memo = handle_addresses.is_some();
        let handle_addresses = handle_addresses.unwrap_or_default();
        let verify_memo = use_memo && texture_memo_verify();
        let mut handle_reads = Vec::new();
        let mut memo_views = Vec::new();
        let mut memo_samplers = Vec::new();
        let mut memo_prepared: Vec<ImageId> = Vec::new();
        let mut full_prepared: Vec<ImageId> = Vec::new();
        let mut memo_hit = false;
        if use_memo {
            images.views.resize(shared.num_image_elements, ImageViewInOut::default());
            images.samplers.resize(self.num_textures, SamplerId::default());
            if verify_memo {
                // The full resolve prepares the images: the memo only lists those it would prepare.
                context.texture_cache.log_prepares(Some(Vec::new()), true);
            }
            memo_hit = textures!(
                context,
                resolve_memoized_textures(
                    &*context.channel.maxwell3d,
                    &mut self.texture_memo,
                    &handle_addresses,
                    &mut images.views,
                    &mut images.samplers
                )
            );
            if verify_memo {
                memo_prepared = context.texture_cache.log_prepares(None, false).unwrap_or_default();
            }
            if memo_hit && verify_memo {
                memo_views.clone_from(&images.views);
                memo_samplers.clone_from(&images.samplers);
            }
            if !memo_hit || verify_memo {
                images.views.clear();
                images.samplers.clear();
            }
        }
        let resolve_in_full = !memo_hit || verify_memo;

        for stage in spec.stages() {
            let info = &shared.stage_infos[stage];
            self.bind_storage_buffers(context, stage, spec.has_storage_buffers);
            if spec.has_texture_buffers {
                self.add_images(
                    context,
                    stage,
                    ComputedHandleKind::TextureBuffer,
                    &info.texture_buffer_descriptors,
                    |_| false,
                    &mut images.views,
                    computed.as_mut(),
                );
            }
            if spec.has_image_buffers {
                self.add_images(
                    context,
                    stage,
                    ComputedHandleKind::ImageBuffer,
                    &info.image_buffer_descriptors,
                    |_| false,
                    &mut images.views,
                    computed.as_mut(),
                );
            }
            if resolve_in_full {
                let memo = use_memo.then_some((&*handle_addresses, &mut handle_reads));
                self.resolve_textures(context, stage, &mut images, computed.as_mut(), memo);
            }
            if spec.has_images {
                self.add_images(
                    context,
                    stage,
                    ComputedHandleKind::Image,
                    &info.image_descriptors,
                    |desc| desc.is_written,
                    &mut images.views,
                    computed.as_mut(),
                );
            }
        }
        if let Some(computed) = computed {
            self.delta_computed = computed;
        }
        debug_assert!(images.views.len() == shared.num_image_elements);
        debug_assert!(images.samplers.len() == self.num_textures);
        if resolve_in_full && !use_memo {
            self.find_array_ranges(&mut images);
        }
        if resolve_in_full {
            if memo_hit && verify_memo {
                context.texture_cache.log_prepares(Some(Vec::new()), false);
            }
            if images.array_ranges.is_empty() {
                textures!(context, fill_graphics_image_views(&mut images.views, spec.has_images));
            } else {
                self.fill_with_kept_arrays(context, &mut images);
            }
            if memo_hit && verify_memo {
                full_prepared = context.texture_cache.log_prepares(None, false).unwrap_or_default();
                // The dry memo pass skipped PrepareImage, and guest memory can change while the
                // full resolve runs: drop the memo hit when preparing deleted images or the inputs
                // moved since resolve_memoized_textures.
                if !context.texture_cache.texture_memo_still_holds(
                    context.channel.maxwell3d,
                    &self.texture_memo,
                    &handle_addresses,
                ) {
                    self.texture_memo.valid = false;
                    memo_hit = false;
                }
            }
        }
        if use_memo {
            if memo_hit {
                self.texture_memo.misses = 0;
                count(&MEMO_HITS);
            } else {
                count(&MEMO_MISSES);
                // A pipeline whose draws keep changing textures stops paying for a memo nobody uses.
                self.texture_memo.misses += 1;
                if self.texture_memo.misses <= 8 || (self.texture_memo.misses & 15) == 0 {
                    context.texture_cache.memoize_textures(
                        context.channel.maxwell3d,
                        &mut self.texture_memo,
                        &handle_reads,
                        &images.views,
                        &images.samplers,
                    );
                }
            }
            if memo_hit && verify_memo {
                // Bindings alone miss what the paths do to the images (#904 prepared the null one).
                for prepared in [&mut memo_prepared, &mut full_prepared] {
                    prepared.sort_unstable();
                    prepared.dedup();
                }
                let same = same_views(&images.views, &memo_views)
                    && images.samplers == memo_samplers
                    && memo_prepared == full_prepared;
                if !same {
                    count(&MEMO_MISMATCHES);
                    log_error!(
                        "Texture memo: pipeline {:016x} resolved other views, samplers or prepared \
                         images than its memo",
                        shared.key.hash_value()
                    );
                }
            }
            report_texture_memo();
        }
        images
    }

    /// The probe's list of the textures that the draw samples
    fn note_sampled_images(&mut self, images: &ResolvedImages) {
        self.sampled_images.clear();
        let mut view_index = 0;
        let mut samplers = images.samplers.iter();
        for stage in self.spec.stages() {
            let info = &self.shared.stage_infos[stage];
            view_index += (num_descriptors(&info.texture_buffer_descriptors)
                + num_descriptors(&info.image_buffer_descriptors))
                as usize;
            let textures = num_descriptors(&info.texture_descriptors) as usize;
            for (view, sampler) in
                images.views[view_index..view_index + textures].iter().zip(&mut samplers)
            {
                self.sampled_images.push(SampledImage {
                    stage: stage as u32,
                    tic: view.index,
                    id: view.id,
                    sampler: *sampler,
                });
            }
            view_index += textures + num_descriptors(&info.image_descriptors) as usize;
        }
    }

    /// `bind_stage_info` for each stage
    fn bind_texture_buffers(
        &self,
        context: &mut ConfigureContext<'_, '_>,
        views: &[ImageViewInOut],
    ) {
        let gpu_memory = context.gpu_memory();
        let mut views = views.iter();
        for stage in self.spec.stages() {
            context.buffer_cache().unbind_graphics_texture_buffers(stage);
            if !self.spec.has_texture_buffers && !self.spec.has_image_buffers {
                continue;
            }
            let info = &self.shared.stage_infos[stage];
            let mut index = 0;
            let mut add_buffer = |count: u32, explicit_format, is_written, is_image| {
                for _ in 0..count {
                    let id = views.next().expect("a view for each descriptor").id;
                    let image_view = context.texture_cache.get_image_view(id);
                    let format: Option<PixelFormat> = explicit_format;
                    let gpu_addr = image_view.gpu_addr();
                    let buffer_size = image_view.buffer_size();
                    let view_format = image_view.format;
                    context.buffer_cache().bind_graphics_texture_buffer(
                        gpu_memory,
                        stage,
                        index,
                        gpu_addr,
                        buffer_size,
                        format.unwrap_or(view_format),
                        is_written,
                        is_image,
                    );
                    index += 1;
                }
            };
            for desc in &info.texture_buffer_descriptors {
                add_buffer(desc.count, None, false, false);
            }
            for desc in &info.image_buffer_descriptors {
                let format = pixel_format_from_image_format(desc.format);
                add_buffer(desc.count, format, desc.is_written, true);
            }
            let others = num_descriptors(&info.texture_descriptors)
                + num_descriptors(&info.image_descriptors);
            if others != 0 {
                views.nth(others as usize - 1);
            }
        }
    }

    /// The buffers' update with the index and vertex buffers bound. Gives the tick in which they were.
    fn update_buffers(&self, context: &mut ConfigureContext<'_, '_>, is_indexed: bool) -> u64 {
        let gpu_memory = context.gpu_memory();
        let geometry_tick = context.scheduler.current_tick();
        buffers!(
            context,
            update_graphics_buffers(&mut *context.channel.maxwell3d, gpu_memory, is_indexed, false)
        );
        buffers!(context, bind_host_geometry_buffers(&mut *context.channel.maxwell3d, is_indexed));
        if self.shared.bindless.is_some() {
            context
                .guest_descriptor_queue
                .acquire_bindless_bda(context.scheduler, self.shared.num_descriptor_entries);
        } else {
            context.guest_descriptor_queue.acquire_descriptor_buffer(
                context.scheduler,
                self.shared.num_descriptor_entries,
                self.shared.uses_descriptor_buffer,
            );
        }
        geometry_tick
    }

    fn post_copy_barrier(context: &mut ConfigureContext<'_, '_>) {
        if context.buffer_cache().any_buffer_uploaded {
            buffer_runtime!(context).post_copy_barrier();
            context.buffer_cache().any_buffer_uploaded = false;
        }
    }

    /// The render area of a stage that uses it
    fn set_render_area(
        info: &Info,
        maxwell3d: &Maxwell3D,
        render_area: &mut RenderAreaPushConstant,
    ) {
        if !info.uses_render_area {
            return;
        }
        let regs = &maxwell3d.regs;
        render_area.uses_render_area = true;
        // Switch 2 titles may never program the surface clip; use colour target 0 then.
        let (clip_width, clip_height) = (regs.surface_clip.width(), regs.surface_clip.height());
        let (width, height) = if clip_width != 0 && clip_height != 0 {
            (clip_width as f32, clip_height as f32)
        } else {
            (regs.rt[0].width as f32, regs.rt[0].height as f32)
        };
        render_area.words = [width, height, 0.0, 0.0];
    }

    fn configure_impl(&mut self, context: &mut ConfigureContext<'_, '_>, is_indexed: bool) -> bool {
        let spec = self.spec;
        let shared = Arc::clone(&self.shared);
        let gpu_memory = context.gpu_memory();
        let captured_delta =
            std::mem::take(&mut self.capture_delta) && self.delta_blocker == DeltaBlocker::None;

        context.texture_cache.synchronize_descriptors(
            context.channel.maxwell3d,
            context.channel.kepler_compute,
            false,
        );

        context.buffer_cache().set_uniform_buffers_state(
            &self.enabled_uniform_buffer_masks,
            &self.uniform_buffer_sizes,
        );

        let mut images = self.resolve_images(context, captured_delta);
        let bound_view_serial = context.texture_cache.image_view_removal_serial();
        if draw_reuse_probe_enabled() || recording_sampled_textures() {
            self.note_sampled_images(&images);
        }
        if captured_delta {
            if std::mem::take(&mut self.verify_delta) {
                self.delta_mismatch = !self.delta_views_valid
                    || !same_views(&images.views, &self.delta_views)
                    || images.samplers != self.delta_samplers;
            }
            self.delta_views.clone_from(&images.views);
            self.delta_samplers.clone_from(&images.samplers);
            self.configured_stages = spec.enabled_stages;
            self.delta_views_valid = true;
            self.kept_images_valid = false;
            self.kept_image_entries.clear();
        }

        self.bind_texture_buffers(context, &images.views);

        if context.channel.maxwell3d.regs.transform_feedback_enabled != 0 {
            context.scheduler.request_outside_render_pass_operation_context();
        }

        let geometry_tick = self.update_buffers(context, is_indexed);

        let mut rescaling = RescalingPushConstant::default();
        let mut render_area = RenderAreaPushConstant::default();
        let mut samplers_it = &*images.samplers;
        let mut views_it = &*images.views;
        let mut fragment_entry = 0;
        let mut separate_refs =
            SeparateArrayRefs { draw: next_separate_draw(), ..Default::default() };
        if images.range_fill.len() == images.array_ranges.len() {
            for (i, &(first, _)) in images.array_ranges.iter().enumerate() {
                if images.range_in_set1[i] {
                    // Only arrays from the handle cache: its key covers their samplers too.
                    let is_keyed = images.key_at(first) != 0;
                    separate_refs.keys.push(if is_keyed { images.range_fill[i] } else { 0 });
                }
            }
        }
        for stage in spec.stages() {
            let info = &shared.stage_infos[stage];
            buffers!(
                context,
                bind_host_stage_buffers(&*context.channel.maxwell3d, gpu_memory, stage)
            );
            let first_entry = context.guest_descriptor_queue.update_count();
            if stage == 4 {
                fragment_entry = first_entry;
            }
            if shared.bindless.is_some() {
                let registry =
                    Arc::clone(context.bindless_heap.as_ref().expect("bindless heap").registry());
                push_image_descriptors_bindless(
                    context.texture_cache,
                    context.scheduler,
                    &registry,
                    context.guest_descriptor_queue,
                    info,
                    &mut rescaling,
                    &mut samplers_it,
                    &mut views_it,
                    Some(&mut separate_refs),
                );
            } else {
                push_image_descriptors(
                    context.texture_cache,
                    context.guest_descriptor_queue,
                    info,
                    &mut rescaling,
                    &mut samplers_it,
                    &mut views_it,
                    self.stage_separates[stage].then_some(&mut separate_refs),
                );
            }
            if captured_delta {
                self.keep_image_descriptors(context.guest_descriptor_queue, stage, first_entry);
            }
            Self::set_render_area(info, context.channel.maxwell3d, &mut render_area);
        }
        if !self.bind_separate_set(context, &separate_refs) {
            self.kept_images_valid = false;
            return false;
        }
        if captured_delta {
            self.kept_rescaling = *rescaling.data();
            self.kept_scale_epoch = context.texture_cache.scale_epoch();
            self.kept_images_valid = true;
            self.delta_separate_set =
                self.current_separate_set.as_ref().map(Arc::downgrade).unwrap_or_default();
        }
        Self::post_copy_barrier(context);
        let has_sampled = images.build_sampled_views();
        let sampled_views: &[ImageViewInOut] =
            if has_sampled { &images.sampled_views_scratch } else { &images.views };
        let first_array = images.fragment_range_start.min(images.range_distinct.len());
        let Some(mesh_reads_target) = self.configure_render_targets(
            context,
            &images.views,
            sampled_views,
            &spec.enabled_stages,
            fragment_entry,
            bound_view_serial,
            &images.range_distinct[first_array..],
        ) else {
            return false;
        };
        self.finish_configure(
            context,
            is_indexed,
            geometry_tick,
            &rescaling,
            &render_area,
            mesh_reads_target,
        )
    }

    /// The render targets' update and the checks for draws that sample them. Gives whether the draw samples one of its own
    /// render targets (only asked where `hoists_mesh_dispatches`), or None when the draw is skipped.
    #[expect(clippy::too_many_arguments)]
    fn configure_render_targets(
        &mut self,
        context: &mut ConfigureContext<'_, '_>,
        views: &[ImageViewInOut],
        sampled_views: &[ImageViewInOut],
        stages: &[bool; NUM_STAGES],
        fragment_entry: usize,
        bound_view_serial: u64,
        fragment_arrays: &[Option<Arc<Vec<ImageViewInOut>>>],
    ) -> Option<bool> {
        if nx2_gpu::perf_counters::enabled() {
            nx2_gpu::perf_counters::RENDER_MISC.rt_cfg_calls.inc();
            if context.texture_cache.render_targets_dirty(context.channel.maxwell3d) {
                nx2_gpu::perf_counters::RENDER_MISC.rt_cfg_dirty.inc();
            }
        }
        textures!(
            context,
            update_render_targets(
                &mut *context.channel.maxwell3d,
                false,
                1,
                self.bounding_scissors
            )
        );
        if views.is_empty() && sampled_views.is_empty() {
            context.texture_cache_runtime.end_depth_feedback();
            if context.scheduler.has_fragment_barrier()
                && context.scheduler.render_pass_has_stores()
            {
                context.scheduler.request_outside_render_pass_operation_context();
            }
            return Some(false);
        }
        let mesh_reads_target = self.hoists_mesh_dispatches()
            && context.scheduler.has_hoist_slot()
            && context.texture_cache.samples_render_target(sampled_views);
        let views_retired = bound_view_serial != context.texture_cache.image_view_removal_serial();
        let mut resolved_depth_feedback = false;
        if !self.check_depth_feedback_loop(
            context,
            views,
            stages,
            fragment_entry,
            views_retired,
            &mut resolved_depth_feedback,
            fragment_arrays,
        ) {
            return None;
        }
        textures!(
            context,
            check_feedback_loop(
                &*context.channel.maxwell3d,
                sampled_views,
                bound_view_serial,
                resolved_depth_feedback
            )
        );
        if !self.check_color_feedback_loop(
            context,
            views,
            stages,
            fragment_entry,
            views_retired,
            fragment_arrays,
        ) {
            return None;
        }
        if context.scheduler.has_fragment_barrier()
            && (context.scheduler.render_pass_has_stores()
                || views_retired
                || context.texture_cache.samples_render_target(sampled_views))
        {
            context.scheduler.request_outside_render_pass_operation_context();
        }
        Some(mesh_reads_target)
    }

    /// Fast-path `configure_render_targets` for a `RenderImageCache` hit, memoizing whether the
    /// cached view set aliases the active render targets for `(render_targets_serial, removal_serial)`.
    fn configure_render_targets_cached(
        &mut self,
        context: &mut ConfigureContext<'_, '_>,
        hit: &mut RenderImageCacheEntry,
        stages: &[bool; NUM_STAGES],
        fragment_entry: usize,
        bound_view_serial: u64,
    ) -> Option<bool> {
        if nx2_gpu::perf_counters::enabled() {
            nx2_gpu::perf_counters::RENDER_MISC.rt_cfg_calls.inc();
            if context.texture_cache.render_targets_dirty(context.channel.maxwell3d) {
                nx2_gpu::perf_counters::RENDER_MISC.rt_cfg_dirty.inc();
            }
        }
        textures!(
            context,
            update_render_targets(
                &mut *context.channel.maxwell3d,
                false,
                1,
                self.bounding_scissors
            )
        );
        let views = hit.views.as_slice();
        if views.is_empty() {
            context.texture_cache_runtime.end_depth_feedback();
            if context.scheduler.has_fragment_barrier()
                && context.scheduler.render_pass_has_stores()
            {
                context.scheduler.request_outside_render_pass_operation_context();
            }
            return Some(false);
        }
        let views_retired = bound_view_serial != context.texture_cache.image_view_removal_serial();
        if views_retired {
            return self.configure_render_targets_after_update(
                context,
                views,
                views,
                stages,
                fragment_entry,
                bound_view_serial,
                &[],
            );
        }
        let rt_serial = context.texture_cache.render_targets_serial();
        if hit.feedback_rt_serial != rt_serial {
            let (samples_depth, samples_any) = context.texture_cache.classify_rt_sampling(views);
            hit.samples_depth_rt = samples_depth;
            hit.samples_any_rt = samples_any;
            hit.feedback_rt_serial = rt_serial;
        }
        let mesh_reads_target = self.hoists_mesh_dispatches()
            && context.scheduler.has_hoist_slot()
            && hit.samples_any_rt;
        let mut resolved_depth_feedback = false;
        if self.depth_feedback == DepthFeedback::None {
            context.texture_cache_runtime.end_depth_feedback();
        } else if !self.check_depth_feedback_loop(
            context,
            views,
            stages,
            fragment_entry,
            false,
            &mut resolved_depth_feedback,
            &[],
        ) {
            return None;
        }
        if !hit.samples_depth_rt {
            context.texture_cache.check_feedback_loop_known_no_depth(context.channel.maxwell3d);
        } else {
            textures!(
                context,
                check_feedback_loop(
                    &*context.channel.maxwell3d,
                    views,
                    bound_view_serial,
                    resolved_depth_feedback
                )
            );
        }
        if hit.has_a2b10g10r10_view
            && !self.check_color_feedback_loop(context, views, stages, fragment_entry, false, &[])
        {
            return None;
        }
        if context.scheduler.has_fragment_barrier()
            && (context.scheduler.render_pass_has_stores() || hit.samples_any_rt)
        {
            context.scheduler.request_outside_render_pass_operation_context();
        }
        Some(mesh_reads_target)
    }

    #[expect(clippy::too_many_arguments)]
    fn configure_render_targets_after_update(
        &mut self,
        context: &mut ConfigureContext<'_, '_>,
        views: &[ImageViewInOut],
        sampled_views: &[ImageViewInOut],
        stages: &[bool; NUM_STAGES],
        fragment_entry: usize,
        bound_view_serial: u64,
        fragment_arrays: &[Option<Arc<Vec<ImageViewInOut>>>],
    ) -> Option<bool> {
        let mesh_reads_target = self.hoists_mesh_dispatches()
            && context.scheduler.has_hoist_slot()
            && context.texture_cache.samples_render_target(sampled_views);
        let views_retired = bound_view_serial != context.texture_cache.image_view_removal_serial();
        let mut resolved_depth_feedback = false;
        if !self.check_depth_feedback_loop(
            context,
            views,
            stages,
            fragment_entry,
            views_retired,
            &mut resolved_depth_feedback,
            fragment_arrays,
        ) {
            return None;
        }
        textures!(
            context,
            check_feedback_loop(
                &*context.channel.maxwell3d,
                sampled_views,
                bound_view_serial,
                resolved_depth_feedback
            )
        );
        if !self.check_color_feedback_loop(
            context,
            views,
            stages,
            fragment_entry,
            views_retired,
            fragment_arrays,
        ) {
            return None;
        }
        if context.scheduler.has_fragment_barrier()
            && (context.scheduler.render_pass_has_stores()
                || views_retired
                || context.texture_cache.samples_render_target(sampled_views))
        {
            context.scheduler.request_outside_render_pass_operation_context();
        }
        Some(mesh_reads_target)
    }

    /// Replays an unlent `GraphicsBackHalf` on `GPURender` without touching `BufferCache`.
    fn configure_render_impl(
        &mut self,
        context: &mut ConfigureContext<'_, '_>,
        mut render_uniforms: Option<&mut RenderUniformResolver>,
        device_memory: &MaxwellDeviceMemoryManager,
        half: &mut GraphicsBackHalf,
        is_indexed: bool,
    ) -> bool {
        let spec = self.spec;
        let num_image_elements = self.shared.num_image_elements;
        let num_descriptor_entries = self.shared.num_descriptor_entries;
        let is_bindless = self.shared.bindless.is_some();
        let uses_descriptor_buffer = self.shared.uses_descriptor_buffer;

        // Fast path for pipelines with zero texture/image bindings (~39% of draws): skips
        // descriptor-table sync, sampler/view resolution, scratch-buffer shuffling, and image
        // descriptor pushes completely.
        if num_image_elements == 0
            && !spec.has_images
            && self.separate_set_layout == vk::DescriptorSetLayout::null()
            && !draw_reuse_probe_enabled()
            && !recording_sampled_textures()
        {
            if nx2_gpu::perf_counters::enabled() {
                nx2_gpu::perf_counters::RENDER_IMG.draws.inc();
                nx2_gpu::perf_counters::RENDER_IMG.inelig_zero_tex.inc();
                nx2_gpu::perf_counters::maybe_flush();
            }
            let mut uniform_resolve_tick = 0u64;
            if !half.stream_uniforms.is_empty()
                && let Some(resolver) = render_uniforms.as_deref_mut()
            {
                uniform_resolve_tick = context.scheduler.current_tick();
                resolver.resolve_deferred_uniforms(
                    context.memory_allocator,
                    half.channel_id,
                    &half.stream_uniforms,
                    &mut half.entries,
                    uses_descriptor_buffer,
                    is_bindless,
                    device_memory,
                );
            }
            if is_bindless {
                context
                    .guest_descriptor_queue
                    .acquire_bindless_bda(context.scheduler, num_descriptor_entries);
            } else {
                context.guest_descriptor_queue.acquire_descriptor_buffer(
                    context.scheduler,
                    num_descriptor_entries,
                    uses_descriptor_buffer,
                );
            }
            let rescaling = RescalingPushConstant::default();
            let mut render_area = RenderAreaPushConstant::default();
            for stage in spec.stages() {
                let (first, count) = half.stage_entries[stage];
                if count != 0 {
                    let first = first as usize;
                    let count = count as usize;
                    context.guest_descriptor_queue.add_entries(&half.entries[first..first + count]);
                }
                if self.any_uses_render_area {
                    Self::set_render_area(
                        &self.shared.stage_infos[stage],
                        context.channel.maxwell3d,
                        &mut render_area,
                    );
                }
            }
            context.scheduler.play_collected_arena(
                &half.commands,
                half.stamp,
                half.ensure_vertex_mask,
            );
            let geometry_tick = context.scheduler.current_tick();
            let Some(mesh_reads_target) =
                self.configure_render_targets(context, &[], &[], &spec.enabled_stages, 0, 0, &[])
            else {
                return false;
            };
            if self.is_built() && (self.shared.pipeline() == vk::Pipeline::null() || self.failed())
            {
                return false;
            }
            if context.scheduler.current_tick() != geometry_tick {
                context.scheduler.extend_collected_stamp(half.stamp);
                context.scheduler.rebind_collected_geometry(half.ensure_vertex_mask, is_indexed);
            }
            if !half.stream_uniforms.is_empty()
                && context.scheduler.current_tick() != uniform_resolve_tick
                && let Some(resolver) = render_uniforms.as_deref_mut()
            {
                resolver.extend_tick(uniform_resolve_tick);
            }
            return self.configure_draw(context, &rescaling, &render_area, mesh_reads_target);
        }

        context.texture_cache.synchronize_descriptors(
            context.channel.maxwell3d,
            context.channel.kepler_compute,
            false,
        );

        let mut deferred_cache_hit = false;
        if half.handles_deferred {
            let inline_slices = &half.inline_cbuf_slices[..half.inline_cbuf_count as usize];
            let has_inline = !inline_slices.is_empty();
            if nx2_gpu::perf_counters::enabled() {
                nx2_gpu::perf_counters::RENDER_MISC.def_handles_calls.inc();
                if has_inline {
                    nx2_gpu::perf_counters::RENDER_MISC.def_handles_inline.inc();
                }
            }
            let gpu_mem = context.channel.gpu_memory;
            let mut lookup_page_cache_ready = false;
            if let Some(cache) = self.deferred_handle_cache.as_deref_mut()
                && cache.mru().valid
                && let Some(resolver) = render_uniforms.as_deref_mut()
            {
                let mut hit_pos = None;
                let mut disjoint_checked: Option<bool> = None;
                for pos in 0..DEFERRED_HANDLE_CACHE_SLOTS {
                    let dc = &cache.slots[cache.order[pos] as usize];
                    if !dc.valid || dc.slice_count as usize != inline_slices.len() {
                        continue;
                    }
                    let mut cbuf_addrs = [0u64; 8];
                    let slices_and_cbufs_ok = if dc.relative_slices {
                        let sizes_ok =
                            inline_slices.iter().enumerate().all(|(i, s)| dc.slices[i].1 == s.size);
                        if !sizes_ok {
                            false
                        } else {
                            let is_disjoint = *disjoint_checked.get_or_insert_with(|| {
                                for i in 0..inline_slices.len() {
                                    let a_beg = inline_slices[i].gpu_begin;
                                    let a_end = a_beg + u64::from(inline_slices[i].size);
                                    for s_b in &inline_slices[i + 1..] {
                                        let b_beg = s_b.gpu_begin;
                                        let b_end = b_beg + u64::from(s_b.size);
                                        if a_beg < b_end && b_beg < a_end {
                                            return false;
                                        }
                                    }
                                }
                                true
                            });
                            is_disjoint
                                && dc.cbufs[..dc.cbuf_count as usize].iter().enumerate().all(
                                    |(cidx, c)| {
                                        let ci = &context.channel.maxwell3d.state.shader_stages
                                            [c.stage as usize]
                                            .const_buffers
                                            [c.slot as usize];
                                        if ci.enabled != c.enabled || ci.size != c.size {
                                            return false;
                                        }
                                        if c.slice_idx >= 0 {
                                            let s = &inline_slices[c.slice_idx as usize];
                                            if c.enabled {
                                                ci.address != 0
                                                    && s.gpu_begin.wrapping_sub(ci.address)
                                                        == c.addr_or_slice_off
                                            } else {
                                                s.gpu_begin
                                                    == ROOT_TABLE_INLINE_BASE
                                                        .wrapping_add(c.addr_or_slice_off)
                                            }
                                        } else if c.slice_idx == -2 {
                                            let end = ci.address.saturating_add(u64::from(ci.size));
                                            if ci.address == 0
                                                || inline_slices.iter().any(|s| {
                                                    ci.address < s.gpu_begin + u64::from(s.size)
                                                        && s.gpu_begin < end
                                                })
                                            {
                                                return false;
                                            }
                                            cbuf_addrs[cidx] = ci.address;
                                            true
                                        } else {
                                            ci.address == c.addr_or_slice_off
                                        }
                                    },
                                )
                        }
                    } else {
                        inline_slices
                            .iter()
                            .enumerate()
                            .all(|(i, s)| dc.slices[i] == (s.gpu_begin, s.size))
                            && dc.cbufs[..dc.cbuf_count as usize].iter().all(|c| {
                                let ci = &context.channel.maxwell3d.state.shader_stages
                                    [c.stage as usize]
                                    .const_buffers[c.slot as usize];
                                ci.enabled == c.enabled
                                    && ci.address == c.addr_or_slice_off
                                    && ci.size == c.size
                            })
                    };
                    if slices_and_cbufs_ok {
                        if dc.has_gpu_reads && !lookup_page_cache_ready {
                            resolver.prepare_gpu_page_cache(
                                gpu_mem.get_id(),
                                gpu_mem.map_serial(),
                                device_memory.translation_generation(),
                            );
                            lookup_page_cache_ready = true;
                        }
                        let reads_ok = dc.reads[..dc.read_count as usize].iter().all(|r| {
                            if r.slice_idx >= DEFERRED_READ_CBUF_BASE {
                                let gpu_addr = if r.slice_idx == DEFERRED_READ_GPU_MEM {
                                    r.addr_or_rel
                                } else {
                                    cbuf_addrs[(r.slice_idx - DEFERRED_READ_CBUF_BASE) as usize]
                                        .wrapping_add(r.addr_or_rel)
                                };
                                if r.is_u64 {
                                    resolver.read_gpu_u64_prepared(gpu_mem, device_memory, gpu_addr)
                                        == r.value
                                } else {
                                    u64::from(resolver.read_gpu_u32_prepared(
                                        gpu_mem,
                                        device_memory,
                                        gpu_addr,
                                    )) == r.value
                                }
                            } else {
                                let s = &inline_slices[r.slice_idx as usize];
                                let bytes = resolver.inline_slice(s.ring_offset, s.size);
                                let rel = r.addr_or_rel as usize;
                                if r.is_u64 {
                                    u64::from_le_bytes([
                                        bytes[rel],
                                        bytes[rel + 1],
                                        bytes[rel + 2],
                                        bytes[rel + 3],
                                        bytes[rel + 4],
                                        bytes[rel + 5],
                                        bytes[rel + 6],
                                        bytes[rel + 7],
                                    ]) == r.value
                                } else {
                                    u64::from(u32::from_le_bytes([
                                        bytes[rel],
                                        bytes[rel + 1],
                                        bytes[rel + 2],
                                        bytes[rel + 3],
                                    ])) == r.value
                                }
                            }
                        });
                        if reads_ok {
                            hit_pos = Some(pos);
                            break;
                        }
                    }
                }
                if let Some(pos) = hit_pos {
                    if pos != 0 {
                        cache.order[..=pos].rotate_right(1);
                    }
                    deferred_cache_hit = true;
                    if nx2_gpu::perf_counters::enabled() {
                        nx2_gpu::perf_counters::RENDER_MISC.def_handles_cache_hit.inc();
                    }
                }
            }
            if !deferred_cache_hit {
                let resolver_ptr: *mut RenderUniformResolver =
                    if let Some(resolver) = render_uniforms.as_deref_mut() {
                        std::ptr::from_mut(resolver)
                    } else {
                        std::ptr::null_mut()
                    };
                let storage_alignment = self.shared.device.get_storage_buffer_alignment();
                half.handles.clear();
                half.handles.reserve(num_image_elements);
                let read_gpu_mem = Cell::new(false);
                let page_cache_ready = Cell::new(lookup_page_cache_ready);
                let recorded_reads: [Cell<std::mem::MaybeUninit<DeferredInlineRead>>;
                    DEFERRED_HANDLE_CACHE_MAX_READS] =
                    [const { Cell::new(std::mem::MaybeUninit::uninit()) };
                        DEFERRED_HANDLE_CACHE_MAX_READS];
                let recorded_count = Cell::new(0u8);
                let recorded_overflow = Cell::new(false);
                let inline_min_addr =
                    inline_slices.iter().map(|s| s.gpu_begin).min().unwrap_or(u64::MAX);
                let read_u32 = |addr: GPUVAddr| -> u32 {
                    if !resolver_ptr.is_null() {
                        // SAFETY: `resolver_ptr` borrows `render_uniforms` exclusively on `GPURender`,
                        // and `read_u32` / `read_u64` never invoke each other re-entrantly.
                        let resolver = unsafe { &mut *resolver_ptr };
                        if addr >= inline_min_addr {
                            for (slice_idx, s) in inline_slices.iter().enumerate() {
                                if addr >= s.gpu_begin
                                    && addr + 4 <= s.gpu_begin + u64::from(s.size)
                                {
                                    let rel = (addr - s.gpu_begin) as usize;
                                    let bytes = resolver.inline_slice(s.ring_offset, s.size);
                                    let val = u32::from_le_bytes([
                                        bytes[rel],
                                        bytes[rel + 1],
                                        bytes[rel + 2],
                                        bytes[rel + 3],
                                    ]);
                                    let n = recorded_count.get() as usize;
                                    if n < recorded_reads.len() {
                                        recorded_reads[n].set(std::mem::MaybeUninit::new(
                                            DeferredInlineRead {
                                                slice_idx: slice_idx as u8,
                                                is_u64: false,
                                                addr_or_rel: rel as u64,
                                                value: u64::from(val),
                                            },
                                        ));
                                        recorded_count.set((n + 1) as u8);
                                    } else {
                                        recorded_overflow.set(true);
                                    }
                                    return val;
                                }
                            }
                        }
                        if addr >= ROOT_TABLE_INLINE_BASE {
                            return 0;
                        }
                        read_gpu_mem.set(true);
                        if !page_cache_ready.replace(true) {
                            resolver.prepare_gpu_page_cache(
                                gpu_mem.get_id(),
                                gpu_mem.map_serial(),
                                device_memory.translation_generation(),
                            );
                        }
                        let val = resolver.read_gpu_u32_prepared(gpu_mem, device_memory, addr);
                        let n = recorded_count.get() as usize;
                        if n < recorded_reads.len() {
                            recorded_reads[n].set(std::mem::MaybeUninit::new(DeferredInlineRead {
                                slice_idx: DEFERRED_READ_GPU_MEM,
                                is_u64: false,
                                addr_or_rel: addr,
                                value: u64::from(val),
                            }));
                            recorded_count.set((n + 1) as u8);
                        } else {
                            recorded_overflow.set(true);
                        }
                        return val;
                    }
                    recorded_overflow.set(true);
                    u32::from_le_bytes(gpu_mem.read::<4>(addr))
                };
                let read_u64 = |addr: GPUVAddr| -> u64 {
                    if !resolver_ptr.is_null() {
                        // SAFETY: `resolver_ptr` borrows `render_uniforms` exclusively on `GPURender`,
                        // and `read_u32` / `read_u64` never invoke each other re-entrantly.
                        let resolver = unsafe { &mut *resolver_ptr };
                        if addr >= inline_min_addr {
                            for (slice_idx, s) in inline_slices.iter().enumerate() {
                                if addr >= s.gpu_begin
                                    && addr + 8 <= s.gpu_begin + u64::from(s.size)
                                {
                                    let rel = (addr - s.gpu_begin) as usize;
                                    let bytes = resolver.inline_slice(s.ring_offset, s.size);
                                    let val = u64::from_le_bytes([
                                        bytes[rel],
                                        bytes[rel + 1],
                                        bytes[rel + 2],
                                        bytes[rel + 3],
                                        bytes[rel + 4],
                                        bytes[rel + 5],
                                        bytes[rel + 6],
                                        bytes[rel + 7],
                                    ]);
                                    let n = recorded_count.get() as usize;
                                    if n < recorded_reads.len() {
                                        recorded_reads[n].set(std::mem::MaybeUninit::new(
                                            DeferredInlineRead {
                                                slice_idx: slice_idx as u8,
                                                is_u64: true,
                                                addr_or_rel: rel as u64,
                                                value: val,
                                            },
                                        ));
                                        recorded_count.set((n + 1) as u8);
                                    } else {
                                        recorded_overflow.set(true);
                                    }
                                    return val;
                                }
                            }
                        }
                        if addr >= ROOT_TABLE_INLINE_BASE {
                            return 0;
                        }
                        read_gpu_mem.set(true);
                        if !page_cache_ready.replace(true) {
                            resolver.prepare_gpu_page_cache(
                                gpu_mem.get_id(),
                                gpu_mem.map_serial(),
                                device_memory.translation_generation(),
                            );
                        }
                        let val = resolver.read_gpu_u64_prepared(gpu_mem, device_memory, addr);
                        let n = recorded_count.get() as usize;
                        if n < recorded_reads.len() {
                            recorded_reads[n].set(std::mem::MaybeUninit::new(DeferredInlineRead {
                                slice_idx: DEFERRED_READ_GPU_MEM,
                                is_u64: true,
                                addr_or_rel: addr,
                                value: val,
                            }));
                            recorded_count.set((n + 1) as u8);
                        } else {
                            recorded_overflow.set(true);
                        }
                        return val;
                    }
                    recorded_overflow.set(true);
                    u64::from_le_bytes(gpu_mem.read::<8>(addr))
                };
                self.eval_deferred_handles_with(
                    spec,
                    context.channel.maxwell3d,
                    storage_alignment,
                    &read_u32,
                    &read_u64,
                    &mut half.handles,
                );
                let has_gpu_reads = read_gpu_mem.get();
                if !recorded_overflow.get() && !resolver_ptr.is_null() && inline_slices.len() <= 8 {
                    let mut cbuf_list = [DeferredCbufCheck::default(); 8];
                    let mut cbuf_count = 0usize;
                    let mut fits = true;
                    let mut can_relative = !self.back_spec.back_has_indirect_reads;
                    if can_relative && inline_slices.len() > 1 {
                        'disjoint: for i in 0..inline_slices.len() {
                            let a_beg = inline_slices[i].gpu_begin;
                            let a_end = a_beg + u64::from(inline_slices[i].size);
                            for s_b in &inline_slices[i + 1..] {
                                let b_beg = s_b.gpu_begin;
                                let b_end = b_beg + u64::from(s_b.size);
                                if a_beg < b_end && b_beg < a_end {
                                    can_relative = false;
                                    break 'disjoint;
                                }
                            }
                        }
                    }
                    let root_table_size =
                        size_of_val(&context.channel.maxwell3d.root_tables.tables) as u32;
                    let mut stages = self.back_spec.handle_cbuf_stages_mask;
                    while stages != 0 {
                        let stage = stages.trailing_zeros() as usize;
                        stages &= stages - 1;
                        let mut mask = self.back_spec.handle_only_cbufs[stage]
                            & ((1u32 << MAX_CONST_BUFFERS) - 1);
                        while mask != 0 {
                            let slot = mask.trailing_zeros() as usize;
                            mask &= mask - 1;
                            if cbuf_count >= cbuf_list.len() {
                                fits = false;
                                break;
                            }
                            let ci = &context.channel.maxwell3d.state.shader_stages[stage]
                                .const_buffers[slot];
                            let mut slice_idx = -1i8;
                            let mut addr_or_slice_off = ci.address;
                            if can_relative {
                                let (base_addr, base_size) =
                                    if ci.enabled && ci.address != 0 && ci.size != 0 {
                                        (ci.address, ci.size)
                                    } else if !ci.enabled && slot == 17 {
                                        (ROOT_TABLE_INLINE_BASE, root_table_size)
                                    } else {
                                        (0, 0)
                                    };
                                if base_addr != 0 && base_size != 0 {
                                    let base_end = base_addr.saturating_add(u64::from(base_size));
                                    let mut found: Option<(usize, u64)> = None;
                                    let mut ambiguous = false;
                                    for (si, s) in inline_slices.iter().enumerate() {
                                        let s_end = s.gpu_begin + u64::from(s.size);
                                        if s.gpu_begin < base_end && base_addr < s_end {
                                            if found.is_none()
                                                && s.gpu_begin >= base_addr
                                                && s_end <= base_end
                                            {
                                                found = Some((si, s.gpu_begin - base_addr));
                                            } else {
                                                ambiguous = true;
                                                break;
                                            }
                                        }
                                    }
                                    if !ambiguous && let Some((si, off)) = found {
                                        slice_idx = si as i8;
                                        addr_or_slice_off = off;
                                    } else if !ambiguous && ci.enabled {
                                        // Disjoint from all inline slices: eligible for relative
                                        // GPU-memory validation if non-overlapping with other cbufs.
                                        slice_idx = -2;
                                    } else {
                                        can_relative = false;
                                    }
                                }
                            }
                            cbuf_list[cbuf_count] = DeferredCbufCheck {
                                stage: stage as u8,
                                slot: slot as u8,
                                enabled: ci.enabled,
                                slice_idx,
                                size: ci.size,
                                addr_or_slice_off,
                            };
                            cbuf_count += 1;
                        }
                        if !fits {
                            break;
                        }
                    }
                    if fits {
                        let rc = recorded_count.get() as usize;
                        let mut final_reads =
                            [DeferredInlineRead::default(); DEFERRED_HANDLE_CACHE_MAX_READS];
                        for i in 0..rc {
                            // SAFETY: indices `0..rc` were initialized above when recording reads.
                            final_reads[i] = unsafe { recorded_reads[i].get().assume_init() };
                        }
                        if can_relative && has_gpu_reads {
                            // Ensure every `-2` cbuf is disjoint from every other enabled cbuf so
                            // GPU-memory reads map unambiguously to one cbuf.
                            for i in 0..cbuf_count {
                                if cbuf_list[i].slice_idx != -2 {
                                    continue;
                                }
                                let a_beg = cbuf_list[i].addr_or_slice_off;
                                let a_end = a_beg.saturating_add(u64::from(cbuf_list[i].size));
                                for j in 0..cbuf_count {
                                    if i == j || !cbuf_list[j].enabled || cbuf_list[j].size == 0 {
                                        continue;
                                    }
                                    let b_ci = &context.channel.maxwell3d.state.shader_stages
                                        [cbuf_list[j].stage as usize]
                                        .const_buffers
                                        [cbuf_list[j].slot as usize];
                                    let b_beg = b_ci.address;
                                    let b_end = b_beg.saturating_add(u64::from(b_ci.size));
                                    if a_beg < b_end && b_beg < a_end {
                                        cbuf_list[i].slice_idx = -1;
                                        break;
                                    }
                                }
                            }
                            let mut mapped = final_reads;
                            let mut all_mapped = true;
                            for r in &mut mapped[..rc] {
                                if r.slice_idx != DEFERRED_READ_GPU_MEM {
                                    continue;
                                }
                                let rlen = if r.is_u64 { 8u64 } else { 4u64 };
                                let r_end = r.addr_or_rel.saturating_add(rlen);
                                let mut owner: Option<(usize, u64)> = None;
                                for (cidx, c) in cbuf_list[..cbuf_count].iter().enumerate() {
                                    if c.slice_idx == -2 {
                                        let c_beg = c.addr_or_slice_off;
                                        let c_end = c_beg.saturating_add(u64::from(c.size));
                                        if r.addr_or_rel >= c_beg && r_end <= c_end {
                                            owner = Some((cidx, r.addr_or_rel - c_beg));
                                            break;
                                        }
                                    }
                                }
                                if let Some((cidx, rel)) = owner {
                                    r.slice_idx = DEFERRED_READ_CBUF_BASE + cidx as u8;
                                    r.addr_or_rel = rel;
                                } else {
                                    all_mapped = false;
                                    break;
                                }
                            }
                            if all_mapped {
                                final_reads = mapped;
                            } else {
                                can_relative = false;
                            }
                        }
                        if !can_relative {
                            for c in &mut cbuf_list[..cbuf_count] {
                                let ci = &context.channel.maxwell3d.state.shader_stages
                                    [c.stage as usize]
                                    .const_buffers[c.slot as usize];
                                c.slice_idx = -1;
                                c.addr_or_slice_off = ci.address;
                            }
                        }
                        let mut h_unlinked: u64 = 0x517C_C1B7_2722_0A95;
                        let mut h_linked: u64 = 0x9E37_79B9_7F4A_7C15;
                        for &word in &half.handles {
                            let w = u64::from(word).wrapping_add(0x9E37_79B9_7F4A_7C15);
                            h_unlinked ^=
                                w.wrapping_add(h_unlinked << 6).wrapping_add(h_unlinked >> 2);
                            h_linked ^= w.wrapping_add(h_linked << 6).wrapping_add(h_linked >> 2);
                        }
                        let cache = self
                            .deferred_handle_cache
                            .get_or_insert_with(|| Box::<DeferredHandleCache>::default());
                        cache.order.rotate_right(1);
                        let dc = &mut cache.slots[cache.order[0] as usize];
                        dc.relative_slices = can_relative;
                        dc.has_gpu_reads = has_gpu_reads;
                        dc.slice_count = inline_slices.len() as u8;
                        for (i, s) in inline_slices.iter().enumerate() {
                            dc.slices[i] = (s.gpu_begin, s.size);
                        }
                        dc.cbuf_count = cbuf_count as u8;
                        dc.cbufs[..cbuf_count].copy_from_slice(&cbuf_list[..cbuf_count]);
                        dc.read_count = rc as u8;
                        dc.reads[..rc].copy_from_slice(&final_reads[..rc]);
                        dc.handles_hash_unlinked = h_unlinked;
                        dc.handles_hash_linked = h_linked;
                        dc.handles.clear();
                        dc.handles.extend_from_slice(&half.handles);
                        dc.valid = true;
                    }
                }
            }
        }

        let handles_ref: &[u32] = if deferred_cache_hit {
            &self.deferred_handle_cache.as_deref().expect("deferred cache hit").mru().handles
        } else {
            &half.handles
        };

        let prof = nx2_gpu::perf_counters::enabled();
        if prof {
            nx2_gpu::perf_counters::RENDER_IMG.draws.inc();
            nx2_gpu::perf_counters::maybe_flush();
            if half.handles_deferred {
                let mut dh: u64 = 0x517C_C1B7_2722_0A95 ^ (handles_ref.len() as u64);
                for &word in handles_ref {
                    dh ^= u64::from(word)
                        .wrapping_add(0x9E37_79B9_7F4A_7C15)
                        .wrapping_add(dh << 6)
                        .wrapping_add(dh >> 2);
                }
                if dh == self.last_deferred_handles_hash && !handles_ref.is_empty() {
                    nx2_gpu::perf_counters::RENDER_MISC.def_handles_same_prev.inc();
                }
                self.last_deferred_handles_hash = dh;
            }
        }

        let via_header_index =
            context.channel.maxwell3d.regs.sampler_binding == SamplerBinding::ViaHeaderBinding;
        let can_cache_images = !spec.has_images
            && self.separate_set_layout == vk::DescriptorSetLayout::null()
            && num_image_elements > 0
            && num_image_elements == self.num_textures
            && num_image_elements <= 32
            && handles_ref.len() <= 32
            && !draw_reuse_probe_enabled()
            && !recording_sampled_textures();

        let mut handle_hash = 0u64;
        let mut cache_bucket = 0usize;
        let mut hit_slot: Option<usize> = None;
        if prof && !can_cache_images {
            if spec.has_images {
                nx2_gpu::perf_counters::RENDER_IMG.inelig_has_images.inc();
            } else if self.separate_set_layout != vk::DescriptorSetLayout::null() {
                nx2_gpu::perf_counters::RENDER_IMG.inelig_sep_set.inc();
            } else if num_image_elements == 0 {
                nx2_gpu::perf_counters::RENDER_IMG.inelig_zero_tex.inc();
            } else if num_image_elements != self.num_textures {
                nx2_gpu::perf_counters::RENDER_IMG.inelig_tex_mismatch.inc();
            } else if num_image_elements > 32 {
                nx2_gpu::perf_counters::RENDER_IMG.inelig_over32_elems.inc();
            } else if handles_ref.len() > 32 {
                nx2_gpu::perf_counters::RENDER_IMG.inelig_over32_handles.inc();
            } else {
                nx2_gpu::perf_counters::RENDER_IMG.inelig_other.inc();
            }
        }
        if can_cache_images {
            let h = if deferred_cache_hit {
                let dc = self.deferred_handle_cache.as_deref().expect("deferred cache hit").mru();
                if via_header_index { dc.handles_hash_linked } else { dc.handles_hash_unlinked }
            } else {
                let mut h: u64 =
                    if via_header_index { 0x9E37_79B9_7F4A_7C15 } else { 0x517C_C1B7_2722_0A95 };
                for &word in handles_ref {
                    h ^= u64::from(word)
                        .wrapping_add(0x9E37_79B9_7F4A_7C15)
                        .wrapping_add(h << 6)
                        .wrapping_add(h >> 2);
                }
                h
            };
            handle_hash = h;
            cache_bucket = ((h ^ (h >> 16)) as usize) & (RENDER_IMAGE_CACHE_BUCKETS - 1);
            if let Some(cache) = self.render_image_cache.as_deref_mut() {
                let frame_tick = context.texture_cache.frame_tick();
                let removal_serial = context.texture_cache.image_view_removal_serial();
                let scale_epoch = context.texture_cache.scale_epoch();
                let image_table = context.texture_cache.graphics_image_table_key();
                let image_changes = context.texture_cache.graphics_image_table_changes();
                let sampler_table = context.texture_cache.graphics_sampler_table_key();
                let sampler_changes = context.texture_cache.graphics_sampler_table_changes();
                let gpu_mem = context.texture_cache.gpu_memory_key();
                let mut best_miss: u8 = 0; // 0=empty, 1=hashlen, 2=rem, 3=scale, 4=imgtbl, 5=imgchg, 6=smptbl, 7=smpchg, 8=gpumem, 9=hne, 10=imgmatch, 11=smpmatch, 12=sampser
                for (way, slot) in cache.buckets[cache_bucket].iter_mut().enumerate() {
                    if !slot.valid {
                        continue;
                    }
                    if slot.hash != handle_hash
                        || slot.via_header_index != via_header_index
                        || slot.handles.len() != handles_ref.len()
                    {
                        best_miss = best_miss.max(1);
                        continue;
                    }
                    if slot.removal_serial != removal_serial {
                        best_miss = best_miss.max(2);
                        continue;
                    }
                    if slot.scale_epoch != scale_epoch {
                        best_miss = best_miss.max(3);
                        continue;
                    }
                    if slot.image_table != image_table {
                        best_miss = best_miss.max(4);
                        continue;
                    }
                    if slot.image_changes != image_changes {
                        best_miss = best_miss.max(5);
                        continue;
                    }
                    if slot.sampler_table != sampler_table {
                        best_miss = best_miss.max(6);
                        continue;
                    }
                    if slot.sampler_changes != sampler_changes {
                        best_miss = best_miss.max(7);
                        continue;
                    }
                    if slot.gpu_memory != gpu_mem {
                        best_miss = best_miss.max(8);
                        continue;
                    }
                    if slot.handles.as_slice() != handles_ref {
                        best_miss = best_miss.max(9);
                        continue;
                    }
                    if !context.texture_cache.graphics_images_match(&slot.image_snapshot) {
                        best_miss = best_miss.max(10);
                        continue;
                    }
                    if !context.texture_cache.graphics_samplers_match(&slot.sampler_snapshot) {
                        best_miss = best_miss.max(11);
                        continue;
                    }
                    let sampling_serial = context.texture_cache.sampling_change_serial();
                    if slot.sampling_serial != sampling_serial {
                        if context.texture_cache.sampled_views_change(&slot.views) {
                            best_miss = best_miss.max(12);
                            continue;
                        }
                        slot.sampling_serial = sampling_serial;
                    }
                    if slot.frame_tick != frame_tick {
                        context.texture_cache.touch_cached_views(&slot.views);
                        slot.frame_tick = frame_tick;
                    }
                    cache.tick += 1;
                    slot.use_tick = cache.tick;
                    cache.misses = 0;
                    hit_slot = Some(way);
                    break;
                }
                if prof {
                    if hit_slot.is_some() {
                        nx2_gpu::perf_counters::RENDER_IMG.hit.inc();
                    } else {
                        nx2_gpu::perf_counters::RENDER_IMG.miss.inc();
                        match best_miss {
                            0 => nx2_gpu::perf_counters::RENDER_IMG.miss_empty_bucket.inc(),
                            1 => nx2_gpu::perf_counters::RENDER_IMG.miss_hash_or_len.inc(),
                            2 => nx2_gpu::perf_counters::RENDER_IMG.miss_removal_serial.inc(),
                            3 => nx2_gpu::perf_counters::RENDER_IMG.miss_scale_epoch.inc(),
                            4 => nx2_gpu::perf_counters::RENDER_IMG.miss_image_table.inc(),
                            5 => nx2_gpu::perf_counters::RENDER_IMG.miss_image_changes.inc(),
                            6 => nx2_gpu::perf_counters::RENDER_IMG.miss_sampler_table.inc(),
                            7 => nx2_gpu::perf_counters::RENDER_IMG.miss_sampler_changes.inc(),
                            8 => nx2_gpu::perf_counters::RENDER_IMG.miss_gpu_mem.inc(),
                            9 => nx2_gpu::perf_counters::RENDER_IMG.miss_handles_ne.inc(),
                            10 => nx2_gpu::perf_counters::RENDER_IMG.miss_images_match.inc(),
                            11 => nx2_gpu::perf_counters::RENDER_IMG.miss_samplers_match.inc(),
                            _ => nx2_gpu::perf_counters::RENDER_IMG.miss_sampling_serial.inc(),
                        }
                    }
                }
            } else if prof {
                nx2_gpu::perf_counters::RENDER_IMG.miss.inc();
                nx2_gpu::perf_counters::RENDER_IMG.miss_no_cache.inc();
            }
        }

        let mut rescaling = RescalingPushConstant::default();
        let mut render_area = RenderAreaPushConstant::default();
        let mut fragment_entry = 0usize;

        if let Some(way) = hit_slot {
            let mut uniform_resolve_tick = 0u64;
            if !half.stream_uniforms.is_empty()
                && let Some(resolver) = render_uniforms.as_deref_mut()
            {
                uniform_resolve_tick = context.scheduler.current_tick();
                resolver.resolve_deferred_uniforms(
                    context.memory_allocator,
                    half.channel_id,
                    &half.stream_uniforms,
                    &mut half.entries,
                    uses_descriptor_buffer,
                    is_bindless,
                    device_memory,
                );
            }
            let mut cache = self.render_image_cache.take().expect("cache hit");
            let hit = &mut cache.buckets[cache_bucket][way];
            let bound_view_serial = hit.removal_serial;
            if is_bindless {
                context
                    .guest_descriptor_queue
                    .acquire_bindless_bda(context.scheduler, num_descriptor_entries);
            } else {
                context.guest_descriptor_queue.acquire_descriptor_buffer(
                    context.scheduler,
                    num_descriptor_entries,
                    uses_descriptor_buffer,
                );
            }
            for stage in spec.stages() {
                let (first, count) = half.stage_entries[stage];
                if count != 0 {
                    let first = first as usize;
                    let count = count as usize;
                    context.guest_descriptor_queue.add_entries(&half.entries[first..first + count]);
                }
                if stage == 4 {
                    fragment_entry = context.guest_descriptor_queue.update_count();
                }
                let (img_first, img_count) = hit.stage_ranges[stage];
                if img_count != 0 {
                    let img_first = img_first as usize;
                    let img_count = img_count as usize;
                    context
                        .guest_descriptor_queue
                        .add_entries(&hit.entries[img_first..img_first + img_count]);
                }
                if self.any_uses_render_area {
                    Self::set_render_area(
                        &self.shared.stage_infos[stage],
                        context.channel.maxwell3d,
                        &mut render_area,
                    );
                }
            }
            rescaling.assign(&hit.rescaling);
            context.scheduler.play_collected_arena(
                &half.commands,
                half.stamp,
                half.ensure_vertex_mask,
            );
            let geometry_tick = context.scheduler.current_tick();
            let mesh_reads_target = self.configure_render_targets_cached(
                context,
                hit,
                &spec.enabled_stages,
                fragment_entry,
                bound_view_serial,
            );
            self.render_image_cache = Some(cache);
            let Some(mesh_reads_target) = mesh_reads_target else {
                return false;
            };
            if self.is_built() && (self.shared.pipeline() == vk::Pipeline::null() || self.failed())
            {
                return false;
            }
            if context.scheduler.current_tick() != geometry_tick {
                context.scheduler.extend_collected_stamp(half.stamp);
                context.scheduler.rebind_collected_geometry(half.ensure_vertex_mask, is_indexed);
            }
            if !half.stream_uniforms.is_empty()
                && context.scheduler.current_tick() != uniform_resolve_tick
                && let Some(resolver) = render_uniforms.as_deref_mut()
            {
                resolver.extend_tick(uniform_resolve_tick);
            }
            return self.configure_draw(context, &rescaling, &render_area, mesh_reads_target);
        }

        if deferred_cache_hit {
            half.handles.clear();
            half.handles.extend_from_slice(
                &self.deferred_handle_cache.as_deref().expect("deferred cache hit").mru().handles,
            );
        }

        let should_capture = can_cache_images
            && self.render_image_cache.as_deref().is_none_or(|cache| {
                cache.misses < 16
                    || (cache.misses & 7) == 0
                    || cache.buckets[cache_bucket].iter().any(|e| !e.valid)
            });
        if can_cache_images && let Some(cache) = self.render_image_cache.as_deref_mut() {
            cache.misses = cache.misses.wrapping_add(1);
        }

        let mut images = std::mem::take(&mut self.render_scratch_images);
        images.clear_for_reuse();
        images.views.reserve(num_image_elements);
        images.samplers.reserve(self.num_textures);
        let mut sampler_indices = std::mem::take(&mut self.render_scratch_sampler_indices);
        sampler_indices.clear();
        if should_capture {
            sampler_indices.reserve(self.num_textures);
        }
        context.texture_cache.prepare_graphics_sampler_table();
        let mut tex_runtime = crate::renderer_vulkan::vk_texture_cache::Runtime {
            this: &mut *context.texture_cache_runtime,
            scheduler: &mut *context.scheduler,
            state_tracker: &mut *context.state_tracker,
            memory_allocator: context.memory_allocator,
            staging_pool: &mut *context.staging_pool,
            blit_image: &mut *context.blit_image,
            render_pass_cache: &mut *context.render_pass_cache,
            descriptor_pool: &mut *context.descriptor_pool,
            compute_pass_descriptor_queue: &mut *context.compute_pass_descriptor_queue,
            flush: None,
        };
        let mut handle_it = half.handles.iter().copied();
        for stage in spec.stages() {
            let info = &self.shared.stage_infos[stage];
            let mut ptr_elem = self.stage_texture_ptr_base[stage];
            let mut last_sampler_index: Option<u32> = None;
            let mut last_sampler = SamplerId::default();
            for desc in &info.texture_descriptors {
                let is_table = desc.count > 1 && desc.handle_program != !0;
                for index in 0..desc.count {
                    let raw = handle_it.next().unwrap_or(0);
                    let element = ptr_elem + index as usize;
                    let handle = if !is_table
                        && self.any_texture_is_storage_ptr
                        && self.texture_is_storage_ptr[element]
                    {
                        NULL_TEXTURE_HANDLE
                    } else {
                        texture_pair(raw, via_header_index)
                    };
                    images.views.push(image_in_out(handle.0, false, ImageViewId::default()));
                    if should_capture {
                        sampler_indices.push(handle.1);
                    }
                    if last_sampler_index != Some(handle.1) {
                        last_sampler = context.texture_cache.get_sampler_id_prepared(
                            &mut tex_runtime,
                            handle.1,
                            false,
                        );
                        last_sampler_index = Some(handle.1);
                    }
                    images.samplers.push(last_sampler);
                }
                ptr_elem += desc.count as usize;
            }
            for desc in &info.image_descriptors {
                for _ in 0..desc.count {
                    let raw = handle_it.next().unwrap_or(0);
                    let handle = texture_pair(raw, via_header_index);
                    images.views.push(image_in_out(
                        handle.0,
                        desc.is_written,
                        ImageViewId::default(),
                    ));
                }
            }
        }
        debug_assert!(images.views.len() == num_image_elements);
        debug_assert!(images.samplers.len() == self.num_textures);
        if num_image_elements >= HANDLE_ARRAY_MIN_COUNT as usize {
            self.find_array_ranges(&mut images);
        }
        if images.array_ranges.is_empty() {
            textures!(context, fill_graphics_image_views(&mut images.views, spec.has_images));
        } else {
            self.fill_with_kept_arrays(context, &mut images);
        }
        let bound_view_serial = context.texture_cache.image_view_removal_serial();
        if draw_reuse_probe_enabled() || recording_sampled_textures() {
            self.note_sampled_images(&images);
        }

        let mut uniform_resolve_tick = 0u64;
        if !half.stream_uniforms.is_empty()
            && let Some(resolver) = render_uniforms.as_deref_mut()
        {
            uniform_resolve_tick = context.scheduler.current_tick();
            resolver.resolve_deferred_uniforms(
                context.memory_allocator,
                half.channel_id,
                &half.stream_uniforms,
                &mut half.entries,
                uses_descriptor_buffer,
                is_bindless,
                device_memory,
            );
        }
        if is_bindless {
            context
                .guest_descriptor_queue
                .acquire_bindless_bda(context.scheduler, num_descriptor_entries);
        } else {
            context.guest_descriptor_queue.acquire_descriptor_buffer(
                context.scheduler,
                num_descriptor_entries,
                uses_descriptor_buffer,
            );
        }

        let mut samplers_it = &*images.samplers;
        let mut views_it = &*images.views;
        let mut separate_refs = std::mem::take(&mut self.render_scratch_separate_refs);
        separate_refs.arrays.clear();
        separate_refs.keys.clear();
        separate_refs.next_key = 0;
        separate_refs.draw = next_separate_draw();
        if images.range_fill.len() == images.array_ranges.len() {
            for (i, &(first, _)) in images.array_ranges.iter().enumerate() {
                if images.range_in_set1[i] {
                    let is_keyed = images.key_at(first) != 0;
                    separate_refs.keys.push(if is_keyed { images.range_fill[i] } else { 0 });
                }
            }
        }
        let mut captured_entries = std::mem::take(&mut self.render_scratch_entries);
        captured_entries.clear();
        let mut captured_ranges = [(0u16, 0u16); NUM_STAGES];
        for stage in spec.stages() {
            let info = &self.shared.stage_infos[stage];
            let (first, count) = half.stage_entries[stage];
            if count != 0 {
                let first = first as usize;
                let count = count as usize;
                context.guest_descriptor_queue.add_entries(&half.entries[first..first + count]);
            }
            let first_entry = context.guest_descriptor_queue.update_count();
            if stage == 4 {
                fragment_entry = first_entry;
            }
            if is_bindless {
                let registry = context.bindless_heap.as_ref().expect("bindless heap").registry();
                push_image_descriptors_bindless(
                    context.texture_cache,
                    context.scheduler,
                    registry,
                    context.guest_descriptor_queue,
                    info,
                    &mut rescaling,
                    &mut samplers_it,
                    &mut views_it,
                    Some(&mut separate_refs),
                );
            } else {
                push_image_descriptors(
                    context.texture_cache,
                    context.guest_descriptor_queue,
                    info,
                    &mut rescaling,
                    &mut samplers_it,
                    &mut views_it,
                    self.stage_separates[stage].then_some(&mut separate_refs),
                );
            }
            if should_capture {
                let end_entry = context.guest_descriptor_queue.update_count();
                let img_count = end_entry - first_entry;
                captured_ranges[stage] = (captured_entries.len() as u16, img_count as u16);
                if img_count != 0 {
                    // SAFETY: the queue has `end_entry` valid entries in its active batch.
                    let slice = unsafe {
                        std::slice::from_raw_parts(
                            context.guest_descriptor_queue.update_data().add(first_entry),
                            img_count,
                        )
                    };
                    captured_entries.extend_from_slice(slice);
                }
            }
            Self::set_render_area(info, context.channel.maxwell3d, &mut render_area);
        }

        if should_capture {
            self.capture_render_image_cache(
                context,
                cache_bucket,
                handle_hash,
                via_header_index,
                bound_view_serial,
                &half.handles,
                &images.views,
                &images.samplers,
                &mut sampler_indices,
                &captured_entries,
                captured_ranges,
                *rescaling.data(),
            );
        }
        self.render_scratch_sampler_indices = sampler_indices;
        self.render_scratch_entries = captured_entries;

        context.scheduler.play_collected_arena(&half.commands, half.stamp, half.ensure_vertex_mask);
        let geometry_tick = context.scheduler.current_tick();

        let separate_ok = self.bind_separate_set(context, &separate_refs);
        self.render_scratch_separate_refs = separate_refs;
        if !separate_ok {
            self.render_scratch_images = images;
            return false;
        }
        let has_sampled = images.build_sampled_views();
        let sampled_views: &[ImageViewInOut] =
            if has_sampled { &images.sampled_views_scratch } else { &images.views };
        let first_array = images.fragment_range_start.min(images.range_distinct.len());
        let Some(mesh_reads_target) = self.configure_render_targets(
            context,
            &images.views,
            sampled_views,
            &spec.enabled_stages,
            fragment_entry,
            bound_view_serial,
            &images.range_distinct[first_array..],
        ) else {
            self.render_scratch_images = images;
            return false;
        };
        self.render_scratch_images = images;
        if self.is_built() && (self.shared.pipeline() == vk::Pipeline::null() || self.failed()) {
            return false;
        }
        if context.scheduler.current_tick() != geometry_tick {
            context.scheduler.extend_collected_stamp(half.stamp);
            context.scheduler.rebind_collected_geometry(half.ensure_vertex_mask, is_indexed);
        }
        if !half.stream_uniforms.is_empty()
            && context.scheduler.current_tick() != uniform_resolve_tick
            && let Some(resolver) = render_uniforms.as_deref_mut()
        {
            resolver.extend_tick(uniform_resolve_tick);
        }
        self.configure_draw(context, &rescaling, &render_area, mesh_reads_target)
    }

    #[inline]
    fn eval_deferred_handles_with(
        &self,
        spec: Spec,
        maxwell3d: &Maxwell3D,
        storage_alignment: u64,
        read_u32: &(impl Fn(GPUVAddr) -> u32 + ?Sized),
        read_u64: &(impl Fn(GPUVAddr) -> u64 + ?Sized),
        out_handles: &mut Vec<u32>,
    ) {
        for stage in spec.stages() {
            let info = &self.shared.stage_infos[stage];
            if info.texture_descriptors.is_empty() && info.image_descriptors.is_empty() {
                continue;
            }
            let cbufs = &maxwell3d.state.shader_stages[stage].const_buffers;
            let cbuf_address = |cbuf: u32| -> CbufBinding<'_> {
                if let Some(ci) = cbufs.get(cbuf as usize)
                    && ci.enabled
                {
                    return CbufBinding { address: ci.address, size: ci.size, inline_data: None };
                }
                if cbuf == 17 {
                    return CbufBinding {
                        address: ROOT_TABLE_INLINE_BASE,
                        size: size_of_val(&maxwell3d.root_tables.tables) as u32,
                        inline_data: None,
                    };
                }
                CbufBinding::default()
            };
            let mut storage_bases = [0u64; Info::MAX_SSBOS];
            let mut known_storage_bases = 0u64;
            let mut storage_base = |binding: u32| -> GPUVAddr {
                let idx = binding as usize;
                if idx >= Info::MAX_SSBOS {
                    return 0;
                }
                if (known_storage_bases >> binding) & 1 != 0 {
                    return storage_bases[idx];
                }
                let base =
                    storage_buffer_base(info, binding, read_u64, cbuf_address, storage_alignment);
                storage_bases[idx] = base;
                known_storage_bases |= 1 << binding;
                base
            };
            let mut ptr_elem = self.stage_texture_ptr_base[stage];
            for desc in &info.texture_descriptors {
                if desc.count > 1 && desc.handle_program != !0 {
                    evaluate_texture_handles_cached(
                        info,
                        desc.handle_program,
                        cbuf_address,
                        read_u32,
                        &mut storage_base,
                        desc.count,
                        |_, raw| out_handles.push(raw),
                    );
                    ptr_elem += desc.count as usize;
                    continue;
                }
                for index in 0..desc.count {
                    let element = ptr_elem + index as usize;
                    let raw = if self.any_texture_is_storage_ptr
                        && self.texture_is_storage_ptr[element]
                    {
                        0
                    } else if desc.handle_program != !0 {
                        evaluate_texture_handle_cached(
                            info,
                            desc.handle_program,
                            cbuf_address,
                            read_u32,
                            &mut storage_base,
                            index,
                        )
                    } else {
                        let cbuf = &cbufs[desc.cbuf_index as usize];
                        let offset = desc.cbuf_offset + (index << desc.size_shift);
                        let word = read_u32(cbuf.address + u64::from(offset));
                        if desc.has_secondary {
                            let sec_cbuf = &cbufs[desc.secondary_cbuf_index as usize];
                            let sec =
                                read_u32(sec_cbuf.address + u64::from(desc.secondary_cbuf_offset));
                            (word << desc.shift_left) | (sec << desc.secondary_shift_left)
                        } else {
                            word
                        }
                    };
                    out_handles.push(raw);
                }
                ptr_elem += desc.count as usize;
            }
            for desc in &info.image_descriptors {
                for index in 0..desc.count {
                    let raw = if desc.handle_program != !0 {
                        evaluate_texture_handle_cached(
                            info,
                            desc.handle_program,
                            cbuf_address,
                            read_u32,
                            &mut storage_base,
                            index,
                        )
                    } else {
                        let cbuf = &cbufs[desc.cbuf_index as usize];
                        let offset = desc.cbuf_offset + (index << desc.size_shift);
                        read_u32(cbuf.address + u64::from(offset))
                    };
                    out_handles.push(raw);
                }
            }
        }
    }

    #[cold]
    #[inline(never)]
    #[expect(clippy::too_many_arguments)]
    fn capture_render_image_cache(
        &mut self,
        context: &mut ConfigureContext<'_, '_>,
        cache_bucket: usize,
        handle_hash: u64,
        via_header_index: bool,
        bound_view_serial: u64,
        handles: &[u32],
        views: &[ImageViewInOut],
        samplers: &[SamplerId],
        sampler_indices: &mut [u32],
        captured_entries: &[DescriptorUpdateEntry],
        captured_ranges: [(u16, u16); NUM_STAGES],
        rescaling: [u32; NUM_TEXTURE_AND_IMAGE_SCALING_WORDS],
    ) {
        if bound_view_serial != context.texture_cache.image_view_removal_serial()
            || context.texture_cache.sampled_views_change(views)
        {
            return;
        }
        let cache = self.render_image_cache.get_or_insert_with(|| {
            let mut c = Box::<RenderImageCache>::default();
            c.misses = 1;
            c
        });
        let bucket = &mut cache.buckets[cache_bucket];
        let mut target_way = 0usize;
        let mut oldest_tick = u64::MAX;
        for (way, entry) in bucket.iter().enumerate() {
            if !entry.valid {
                target_way = way;
                break;
            }
            if entry.use_tick < oldest_tick {
                oldest_tick = entry.use_tick;
                target_way = way;
            }
        }
        let target = &mut bucket[target_way];
        target.valid = false;
        if context.texture_cache.capture_graphics_images(views, &mut target.image_snapshot) {
            context.texture_cache.capture_graphics_samplers(
                sampler_indices,
                samplers,
                &mut target.sampler_snapshot,
            );
            if target.sampler_snapshot.valid {
                target.hash = handle_hash;
                target.handles.clear();
                target.handles.extend_from_slice(handles);
                target.via_header_index = via_header_index;
                target.frame_tick = context.texture_cache.frame_tick();
                target.removal_serial = bound_view_serial;
                target.scale_epoch = context.texture_cache.scale_epoch();
                target.sampling_serial = context.texture_cache.sampling_change_serial();
                target.feedback_rt_serial = u64::MAX;
                target.samples_depth_rt = false;
                target.samples_any_rt = false;
                target.has_a2b10g10r10_view = views.iter().any(|v| {
                    v.id.is_valid()
                        && context.texture_cache.get_image_view(v.id).format
                            == PixelFormat::A2B10G10R10_UNORM
                });
                target.image_table = context.texture_cache.graphics_image_table_key();
                target.image_changes = context.texture_cache.graphics_image_table_changes();
                target.sampler_table = context.texture_cache.graphics_sampler_table_key();
                target.sampler_changes = context.texture_cache.graphics_sampler_table_changes();
                target.gpu_memory = context.texture_cache.gpu_memory_key();
                target.views.clear();
                target.views.extend_from_slice(views);
                target.entries.clear();
                target.entries.extend_from_slice(captured_entries);
                target.stage_ranges = captured_ranges;
                target.rescaling = rescaling;
                cache.tick += 1;
                target.use_tick = cache.tick;
                target.valid = true;
            }
        }
    }

    /// The end that `ConfigureImpl` and `ConfigureDelta` share
    fn finish_configure(
        &mut self,
        context: &mut ConfigureContext<'_, '_>,
        is_indexed: bool,
        geometry_tick: u64,
        rescaling: &RescalingPushConstant,
        render_area: &RenderAreaPushConstant,
        mesh_reads_target: bool,
    ) -> bool {
        if self.is_built() && (self.shared.pipeline() == vk::Pipeline::null() || self.failed()) {
            return false;
        }
        if context.scheduler.current_tick() != geometry_tick {
            buffers!(
                context,
                bind_host_geometry_buffers(&mut *context.channel.maxwell3d, is_indexed)
            );
            Self::post_copy_barrier(context);
        }
        self.configure_draw(context, rescaling, render_area, mesh_reads_target)
    }
}

fn same_image(lhs: &vk::DescriptorImageInfo, rhs: &vk::DescriptorImageInfo) -> bool {
    lhs.sampler == rhs.sampler
        && lhs.image_view == rhs.image_view
        && lhs.image_layout == rhs.image_layout
}

fn same_images(lhs: &[vk::DescriptorImageInfo], rhs: &[vk::DescriptorImageInfo]) -> bool {
    lhs.len() == rhs.len() && lhs.iter().zip(rhs).all(|(lhs, rhs)| same_image(lhs, rhs))
}

/// The entries kept before a delta draw resolved its views again (NX2EMU_DELTA_DESCRIPTORS_VERIFY)
struct KeptImages {
    entries: Vec<DescriptorUpdateEntry>,
    ranges: [(u32, u32); NUM_STAGES],
    rescaling: [u32; NUM_TEXTURE_AND_IMAGE_SCALING_WORDS],
    separate: Option<Arc<SeparateArraySet>>,
}

impl GraphicsPipeline {
    /// `configure_impl` without reading handles and resolving image views, samplers and texture
    /// buffers: the buffers are resolved, synchronized and bound as it does.
    fn configure_delta_impl(
        &mut self,
        context: &mut ConfigureContext<'_, '_>,
        is_indexed: bool,
    ) -> bool {
        let shared = Arc::clone(&self.shared);
        let gpu_memory = context.gpu_memory();
        let configured_stages = self.configured_stages;
        let stages = || (0..NUM_STAGES).filter(|&stage| configured_stages[stage]);
        let bound_view_serial = context.texture_cache.image_view_removal_serial();
        context.buffer_cache().set_uniform_buffers_state(
            &self.enabled_uniform_buffer_masks,
            &self.uniform_buffer_sizes,
        );
        for stage in stages() {
            self.bind_storage_buffers(context, stage, true);
        }
        let geometry_tick = self.update_buffers(context, is_indexed);
        let mut rescaling = RescalingPushConstant::default();
        let mut render_area = RenderAreaPushConstant::default();
        // They are given back below: pushing them needs the rest of the pipeline.
        let delta_samplers = std::mem::take(&mut self.delta_samplers);
        let delta_views = std::mem::take(&mut self.delta_views);
        let mut samplers_it = &*delta_samplers;
        let mut views_it = &*delta_views;
        let mut fragment_entry = 0;
        // Push the entries kept for delta_views instead of resolving every view and sampler again;
        // with NX2EMU_DELTA_DESCRIPTORS_VERIFY resolve them and compare.
        let kept_usable =
            self.kept_images_valid && self.kept_scale_epoch == context.texture_cache.scale_epoch();
        self.current_separate_set = self.delta_separate_set.upgrade();
        let replay_images = kept_usable
            && !delta_descriptors_verify()
            && (self.separate_set_layout == vk::DescriptorSetLayout::null()
                || self.current_separate_set.is_some());
        let mut separate_refs =
            SeparateArrayRefs { draw: next_separate_draw(), ..Default::default() };
        let mut verify_kept = None;
        if !replay_images {
            if kept_usable && delta_descriptors_verify() {
                verify_kept = Some(KeptImages {
                    entries: std::mem::take(&mut self.kept_image_entries),
                    ranges: self.kept_image_ranges,
                    rescaling: self.kept_rescaling,
                    separate: self.current_separate_set.clone(),
                });
            }
            self.kept_images_valid = false;
            self.kept_image_entries.clear();
        }
        for stage in stages() {
            let info = &shared.stage_infos[stage];
            buffers!(
                context,
                bind_host_stage_buffers(&*context.channel.maxwell3d, gpu_memory, stage)
            );
            let first_entry = context.guest_descriptor_queue.update_count();
            if stage == 4 {
                fragment_entry = first_entry;
            }
            if replay_images {
                let (first, count) = self.kept_image_ranges[stage];
                let (first, count) = (first as usize, count as usize);
                context
                    .guest_descriptor_queue
                    .add_entries(&self.kept_image_entries[first..first + count]);
            } else {
                if shared.bindless.is_some() {
                    let registry = Arc::clone(
                        context.bindless_heap.as_ref().expect("bindless heap").registry(),
                    );
                    push_image_descriptors_bindless(
                        context.texture_cache,
                        context.scheduler,
                        &registry,
                        context.guest_descriptor_queue,
                        info,
                        &mut rescaling,
                        &mut samplers_it,
                        &mut views_it,
                        None,
                    );
                } else {
                    push_image_descriptors(
                        context.texture_cache,
                        context.guest_descriptor_queue,
                        info,
                        &mut rescaling,
                        &mut samplers_it,
                        &mut views_it,
                        self.stage_separates[stage].then_some(&mut separate_refs),
                    );
                }
                self.keep_image_descriptors(context.guest_descriptor_queue, stage, first_entry);
            }
            Self::set_render_area(info, context.channel.maxwell3d, &mut render_area);
        }
        self.delta_samplers = delta_samplers;
        if replay_images {
            rescaling.assign(&self.kept_rescaling);
            note_delta_descriptors(|stats| stats.replayed += 1);
        } else {
            if !self.bind_separate_set(context, &separate_refs) {
                self.delta_views = delta_views;
                return false;
            }
            self.delta_separate_set =
                self.current_separate_set.as_ref().map(Arc::downgrade).unwrap_or_default();
            self.kept_rescaling = *rescaling.data();
            self.kept_scale_epoch = context.texture_cache.scale_epoch();
            self.kept_images_valid = true;
            note_delta_descriptors(|stats| stats.pushed += 1);
            if let Some(verify_kept) = &verify_kept {
                self.verify_kept_images(verify_kept);
            }
        }
        report_delta_descriptors();
        Self::post_copy_barrier(context);
        let mesh_reads_target = self.configure_render_targets(
            context,
            &delta_views,
            &delta_views,
            &configured_stages,
            fragment_entry,
            bound_view_serial,
            &[],
        );
        self.delta_views = delta_views;
        let Some(mesh_reads_target) = mesh_reads_target else {
            return false;
        };
        self.finish_configure(
            context,
            is_indexed,
            geometry_tick,
            &rescaling,
            &render_area,
            mesh_reads_target,
        )
    }

    /// NX2EMU_DELTA_DESCRIPTORS_VERIFY: whether the draw pushed what the draw before it kept
    fn verify_kept_images(&self, kept: &KeptImages) {
        let separate_matches = kept.separate.as_ref().is_none_or(|separate| {
            self.current_separate_set
                .as_ref()
                .is_some_and(|current| same_images(&separate.images, &current.images))
        });
        let same_entries = kept.entries.len() == self.kept_image_entries.len()
            && kept.entries.iter().zip(&self.kept_image_entries).all(|(lhs, rhs)| {
                // SAFETY: push_image_descriptors adds images only.
                unsafe { same_image(&lhs.image, &rhs.image) }
            });
        let same = kept.ranges == self.kept_image_ranges
            && kept.rescaling == self.kept_rescaling
            && separate_matches
            && same_entries;
        let mut report = false;
        note_delta_descriptors(|stats| {
            stats.verified += 1;
            if !same {
                report = stats.mismatches < 16;
                stats.mismatches += 1;
            }
        });
        if report {
            log_error!(
                "Delta descriptors verify: pipeline {:016x} resolved other image descriptors or \
                 rescaling words than the previous draw",
                self.shared.key.hash_value()
            );
        }
    }

    /// Keeps the image entries a stage just queued, from `first_entry` on.
    fn keep_image_descriptors(
        &mut self,
        guest_descriptor_queue: &GuestDescriptorQueue,
        stage: usize,
        first_entry: usize,
    ) {
        let end_entry = guest_descriptor_queue.update_count();
        let count = end_entry - first_entry;
        self.kept_image_ranges[stage] = (self.kept_image_entries.len() as u32, count as u32);
        if count != 0 {
            // SAFETY: the queue's batch has end_entry entries.
            let entries = unsafe {
                std::slice::from_raw_parts(
                    guest_descriptor_queue.update_data().add(first_entry),
                    count,
                )
            };
            self.kept_image_entries.extend_from_slice(entries);
        }
    }

    /// Where the fragment stage's textures start in the views, and in set 1
    fn fragment_texture_start(&self, stages: &[bool; NUM_STAGES]) -> (usize, usize) {
        let mut view_index = 0;
        let mut separate_entry = 0;
        for stage in (0..4).filter(|&stage| stages[stage]) {
            let info = &self.shared.stage_infos[stage];
            view_index += num_descriptors(&info.texture_buffer_descriptors)
                + num_descriptors(&info.image_buffer_descriptors)
                + num_descriptors(&info.texture_descriptors)
                + num_descriptors(&info.image_descriptors);
            if self.stage_separates[4] && self.stage_separates[stage] {
                separate_entry += info
                    .texture_descriptors
                    .iter()
                    .filter(|desc| is_separate_texture_array(desc))
                    .map(|desc| desc.count)
                    .sum::<u32>();
            }
        }
        let info = &self.shared.stage_infos[4];
        view_index += num_descriptors(&info.texture_buffer_descriptors)
            + num_descriptors(&info.image_buffer_descriptors);
        (view_index as usize, separate_entry as usize)
    }

    /// The view that the draw has queued for a texture, in set 1 or in the queue
    fn queued_view(
        &self,
        guest_descriptor_queue: &GuestDescriptorQueue,
        separate: bool,
        entry: usize,
    ) -> vk::ImageView {
        if separate {
            return self
                .current_separate_set
                .as_ref()
                .expect("set 1 of a pipeline with separate arrays")
                .images[entry]
                .image_view;
        }
        debug_assert!(entry < guest_descriptor_queue.update_count());
        // SAFETY: the entry is one of the batch, and push_image_descriptors added an image there.
        unsafe {
            if self.shared.bindless.is_some() {
                (*guest_descriptor_queue.update_data().add(entry)).bindless.view
            } else {
                (*guest_descriptor_queue.update_data().add(entry)).image.image_view
            }
        }
    }

    /// Set 1 with the snapshots in it. False when no set could be made.
    fn apply_separate_feedback(
        &mut self,
        context: &ConfigureContext<'_, '_>,
        feedback: &[(usize, vk::ImageView)],
    ) -> bool {
        if feedback.is_empty() {
            return true;
        }
        let base = self.current_separate_set.take().expect("the set whose views were replaced");
        self.current_separate_set = with_separate_set_cache(context.descriptor_pool, |cache| {
            cache.with_feedback(
                &self.shared.device,
                context.scheduler,
                self.separate_set_layout,
                &self.separate_arrays,
                &base,
                feedback,
            )
        });
        self.current_separate_set.is_some()
    }

    #[expect(clippy::too_many_arguments)]
    fn check_depth_feedback_loop(
        &mut self,
        context: &mut ConfigureContext<'_, '_>,
        views: &[ImageViewInOut],
        stages: &[bool; NUM_STAGES],
        mut fragment_entry: usize,
        views_retired: bool,
        resolved_depth_feedback: &mut bool,
        fragment_arrays: &[Option<Arc<Vec<ImageViewInOut>>>],
    ) -> bool {
        let texture_cache = &*context.texture_cache;
        let runtime = &mut *context.texture_cache_runtime;
        let depth_id = texture_cache.get_render_targets().depth_buffer_id;
        let depth_feedback = match self.depth_feedback {
            DepthFeedback::None => DepthFeedback::None,
            DepthFeedback::Capture if context.channel.maxwell3d.regs.depth_write_enabled != 0 => {
                DepthFeedback::Capture
            }
            DepthFeedback::Capture | DepthFeedback::Reuse => DepthFeedback::Reuse,
        };
        if depth_feedback == DepthFeedback::None
            || !stages[4]
            || self.shared.mesh_emulation.is_some()
            || !depth_id.is_valid()
        {
            runtime.end_depth_feedback();
            return true;
        }
        let attachment = texture_cache.get_image_view(depth_id);
        if attachment.samples() != vk::SampleCountFlags::TYPE_1
            || get_format_type(attachment.format) != SurfaceType::Depth
            || (depth_feedback == DepthFeedback::Reuse
                && !runtime.matches_active_depth_feedback(attachment))
        {
            runtime.end_depth_feedback();
            return true;
        }
        let matches = |sampled: &ImageView| {
            sampled.format == attachment.format
                && sampled.image_handle() == attachment.image_handle()
                && sampled.range == attachment.range
        };
        let samples_attachment = |view: &ImageViewInOut| {
            view.id.is_valid() && matches(texture_cache.get_image_view(view.id))
        };
        let (mut view_index, mut separate_entry) = self.fragment_texture_start(stages);
        let mut feedback = Vec::new();
        let mut arrays = fragment_arrays.iter();
        for desc in &self.shared.stage_infos[4].texture_descriptors {
            let separate = self.stage_separates[4] && is_separate_texture_array(desc);
            let entry = if separate { &mut separate_entry } else { &mut fragment_entry };
            let distinct = if desc.count >= HANDLE_ARRAY_MIN_COUNT {
                arrays.next().and_then(Option::as_ref)
            } else {
                None
            };
            let is_2d_texture_type = matches!(
                desc.type_,
                TextureType::Color2D | TextureType::ColorArray2D | TextureType::Color2DRect
            );
            if !is_2d_texture_type
                || (!views_retired
                    && distinct.is_some_and(|distinct| !distinct.iter().any(samples_attachment)))
            {
                view_index += desc.count as usize;
                *entry += desc.count as usize;
                continue;
            }
            let first_entry = *entry;
            *entry += desc.count as usize;
            let elements = &views[view_index..view_index + desc.count as usize];
            view_index += desc.count as usize;
            for (view, entry) in elements.iter().zip(first_entry..) {
                let id = view.id;
                if !id.is_valid() || (views_retired && !texture_cache.slot_image_views.contains(id))
                {
                    continue;
                }
                let sampled = texture_cache.get_image_view(id);
                if !matches(sampled) {
                    continue;
                }
                // A reused slot or fallback descriptor can refer to a different Vulkan view.
                let original = self.queued_view(context.guest_descriptor_queue, separate, entry);
                if original == vk::ImageView::null() || original != sampled.handle(desc.type_) {
                    continue;
                }
                let snapshot = runtime.resolve_depth_feedback(
                    context.scheduler,
                    context.memory_allocator,
                    &texture_cache.slot_images,
                    sampled,
                    attachment,
                    desc.type_,
                    depth_feedback,
                );
                if snapshot != vk::ImageView::null() {
                    *resolved_depth_feedback = true;
                    if separate {
                        feedback.push((entry, snapshot));
                    } else if self.shared.bindless.is_some() {
                        let slot = context
                            .bindless_heap
                            .as_ref()
                            .expect("bindless heap")
                            .registry()
                            .get_or_register_sampled_image(context.scheduler, snapshot);
                        context
                            .guest_descriptor_queue
                            .replace_bindless_sampled_image(entry, slot, snapshot);
                    } else {
                        context.guest_descriptor_queue.replace_sampled_image(entry, snapshot);
                    }
                }
            }
        }
        self.apply_separate_feedback(context, &feedback)
    }

    fn check_color_feedback_loop(
        &mut self,
        context: &mut ConfigureContext<'_, '_>,
        views: &[ImageViewInOut],
        stages: &[bool; NUM_STAGES],
        mut fragment_entry: usize,
        views_retired: bool,
        fragment_arrays: &[Option<Arc<Vec<ImageViewInOut>>>],
    ) -> bool {
        const FORMAT: PixelFormat = PixelFormat::A2B10G10R10_UNORM;
        let texture_cache = &*context.texture_cache;
        if !stages[4]
            || self.shared.mesh_emulation.is_some()
            || self.writes_images
            || !texture_cache.has_a2b10g10r10_color_rt()
        {
            return true;
        }
        let mut attachments: [Option<&ImageView>; NUM_RENDER_TARGETS] = [None; NUM_RENDER_TARGETS];
        let mut attachment_count = 0usize;
        for &id in &texture_cache.get_render_targets().color_buffer_ids {
            if !id.is_valid() {
                continue;
            }
            let attachment = texture_cache.get_image_view(id);
            if attachment.format == FORMAT && attachment.samples() == vk::SampleCountFlags::TYPE_1 {
                attachments[attachment_count] = Some(attachment);
                attachment_count += 1;
            }
        }
        if attachment_count == 0 {
            return true;
        }
        let attachments = &attachments[..attachment_count];
        let matches = |sampled: &ImageView, attachment: &ImageView| {
            sampled.format == FORMAT
                && sampled.image_handle() == attachment.image_handle()
                && sampled.range == attachment.range
        };
        let samples_attachment = |view: &ImageViewInOut| {
            view.id.is_valid()
                && attachments
                    .iter()
                    .flatten()
                    .any(|attachment| matches(texture_cache.get_image_view(view.id), attachment))
        };
        let (mut view_index, mut separate_entry) = self.fragment_texture_start(stages);
        let mut feedback = Vec::new();
        let mut snapshots: Vec<(ImageViewId, vk::ImageView)> = Vec::new();
        let mut arrays = fragment_arrays.iter();
        for desc in &self.shared.stage_infos[4].texture_descriptors {
            let separate = self.stage_separates[4] && is_separate_texture_array(desc);
            let entry = if separate { &mut separate_entry } else { &mut fragment_entry };
            let distinct = if desc.count >= HANDLE_ARRAY_MIN_COUNT {
                arrays.next().and_then(Option::as_ref)
            } else {
                None
            };
            if desc.type_ != TextureType::Color2D
                || desc.is_depth
                || (!views_retired
                    && distinct.is_some_and(|distinct| !distinct.iter().any(samples_attachment)))
            {
                view_index += desc.count as usize;
                *entry += desc.count as usize;
                continue;
            }
            let first_entry = *entry;
            *entry += desc.count as usize;
            let elements = &views[view_index..view_index + desc.count as usize];
            view_index += desc.count as usize;
            for (view, entry) in elements.iter().zip(first_entry..) {
                let id = view.id;
                if !id.is_valid() || (views_retired && !texture_cache.slot_image_views.contains(id))
                {
                    continue;
                }
                let sampled = texture_cache.get_image_view(id);
                if sampled.format != FORMAT {
                    continue;
                }
                // A reused slot or fallback descriptor can refer to a different Vulkan view.
                let original = self.queued_view(context.guest_descriptor_queue, separate, entry);
                if original == vk::ImageView::null() || original != sampled.handle(desc.type_) {
                    continue;
                }
                let mut snapshot = vk::ImageView::null();
                if let Some(found) = snapshots.iter().find(|(snapshot_id, _)| *snapshot_id == id) {
                    snapshot = found.1;
                } else {
                    for attachment in attachments.iter().flatten() {
                        if !matches(sampled, attachment) {
                            continue;
                        }
                        snapshot = context.texture_cache_runtime.resolve_color_feedback(
                            context.scheduler,
                            context.memory_allocator,
                            &texture_cache.slot_images,
                            sampled,
                            attachment,
                        );
                        if snapshot != vk::ImageView::null() {
                            snapshots.push((id, snapshot));
                            break;
                        }
                    }
                }
                if snapshot != vk::ImageView::null() {
                    if separate {
                        feedback.push((entry, snapshot));
                    } else if self.shared.bindless.is_some() {
                        let slot = context
                            .bindless_heap
                            .as_ref()
                            .expect("bindless heap")
                            .registry()
                            .get_or_register_sampled_image(context.scheduler, snapshot);
                        context
                            .guest_descriptor_queue
                            .replace_bindless_sampled_image(entry, slot, snapshot);
                    } else {
                        context.guest_descriptor_queue.replace_sampled_image(entry, snapshot);
                    }
                }
            }
        }
        self.apply_separate_feedback(context, &feedback)
    }

    /// The allocators that C++ makes in the constructor
    fn make_allocators(&self, context: &ConfigureContext<'_, '_>) {
        let Some(update_after_bind) = self.allocator_update_after_bind else {
            return;
        };
        let shared = &*self.shared;
        let mut allocator =
            shared.descriptor_allocator.lock().unwrap_or_else(PoisonError::into_inner);
        if allocator.is_some() {
            return;
        }
        let Some(mesh_emulation) = &shared.mesh_emulation else {
            *allocator = Some(context.descriptor_pool.allocator_infos(
                &shared.device,
                context.scheduler,
                shared.descriptor_set_layout,
                &shared.stage_infos,
                update_after_bind,
            ));
            return;
        };
        // The set also holds the emulation's buffers.
        let mut bank_infos = shared.stage_infos.to_vec();
        bank_infos.push(Info {
            storage_buffers_descriptors: vec![StorageBufferDescriptor {
                cbuf_index: 0,
                cbuf_offset: 0,
                count: if mesh_emulation.has_task { 4 } else { 1 },
                is_written: true,
                ..Default::default()
            }],
            ..Default::default()
        });
        *allocator = Some(context.descriptor_pool.allocator_infos(
            &shared.device,
            context.scheduler,
            shared.descriptor_set_layout,
            &bank_infos,
            update_after_bind,
        ));
        if mesh_emulation.has_task {
            *shared.distribution_allocator.lock().unwrap_or_else(PoisonError::into_inner) =
                Some(context.descriptor_pool.allocator_bank_info(
                    &shared.device,
                    context.scheduler,
                    *shared.distribution_set_layout,
                    &DescriptorBankInfo { storage_buffers: 4, score: 4, ..Default::default() },
                ));
        }
    }

    /// Writes the descriptors the stages queued and the push constants, then records the draw's state
    /// and bindings. Returns false, and the draw is skipped, when the queued descriptor count does not
    /// match the pipeline or no descriptor memory can be reserved.
    fn configure_draw(
        &mut self,
        context: &mut ConfigureContext<'_, '_>,
        rescaling: &RescalingPushConstant,
        render_area: &RenderAreaPushConstant,
        mesh_reads_target: bool,
    ) -> bool {
        if context.guest_descriptor_queue.has_rejected_texel_buffer() {
            return false;
        }
        let framebuffer_id = textures!(context, get_framebuffer(self.color_slots));
        self.draw_framebuffer = Some(framebuffer_id);
        if context.texture_cache.framebuffer(framebuffer_id).misses_attachment() {
            return false;
        }
        let num_entries = self.shared.num_descriptor_entries;
        let is_bindless = self.shared.bindless.is_some();
        let has_descriptor_buffer = self.shared.descriptor_set_layout
            != vk::DescriptorSetLayout::null()
            && self.shared.uses_descriptor_buffer;
        let has_mesh_emulation = self.shared.mesh_emulation.is_some();
        let update_count = context.guest_descriptor_queue.update_count();
        if update_count != num_entries {
            log_critical!(
                "Graphics descriptor count mismatch: expected {num_entries}, got {update_count}"
            );
            return false;
        }
        let descriptor_data = DescriptorData(context.guest_descriptor_queue.update_data());
        self.make_allocators(context);

        let mut descriptor_buffer_offset = 0;
        let mut descriptor_buffer_chunk = 0;
        let mut bindless_bda = 0;
        if is_bindless && num_entries != 0 {
            // SAFETY: `update_count == num_entries` was checked above and every entry was written
            // via `add_bindless_row`.
            let entries = unsafe { std::slice::from_raw_parts(descriptor_data.get(), num_entries) };
            let heap = context.bindless_heap.as_deref_mut().expect("bindless heap");
            let draw_args = heap.draw_args();
            let reuse = self.last_bindless_generation == draw_args.current_generation()
                && self.last_bindless_rows.len() == num_entries
                && self
                    .last_bindless_rows
                    .iter()
                    .zip(entries)
                    // SAFETY: all entries in bindless mode are `BindlessEntry`.
                    .all(|(prev, cur)| *prev == unsafe { cur.bindless.row });
            if reuse {
                bindless_bda = self.last_bindless_bda;
                draw_args.touch_frame(context.scheduler);
            } else {
                let null_bda = if context.null_buffer_address != 0 {
                    context.null_buffer_address
                } else {
                    buffer_runtime!(context).null_buffer_address()
                };
                let draw_args =
                    context.bindless_heap.as_deref_mut().expect("bindless heap").draw_args();
                let Some((bda, generation)) = draw_args.write_entries(
                    context.memory_allocator,
                    context.scheduler,
                    context.state_tracker,
                    entries,
                    null_bda,
                ) else {
                    log_debug!("Failed to reserve bindless draw-args memory, skipping draw");
                    return false;
                };
                bindless_bda = bda;
                self.last_bindless_bda = bda;
                self.last_bindless_generation = generation;
                self.last_bindless_rows.clear();
                self.last_bindless_rows.reserve(num_entries);
                for entry in entries {
                    // SAFETY: all entries in bindless mode are `BindlessEntry`.
                    self.last_bindless_rows.push(unsafe { entry.bindless.row });
                }
            }
        } else if has_descriptor_buffer {
            let reuse_allocation = self.last_descriptor_buffer_generation
                == context.descriptor_buffer_ring.current_generation()
                // SAFETY: the queue has num_entries entries, compared above.
                && unsafe {
                    same_payload(&self.last_descriptor_payload, descriptor_data.get(), num_entries)
                };
            if reuse_allocation {
                descriptor_buffer_offset = self.last_descriptor_buffer_offset;
                descriptor_buffer_chunk = self.last_descriptor_buffer_chunk;
                context.descriptor_buffer_ring.touch_frame(context.scheduler);
            } else {
                let alloc = context.descriptor_buffer_ring.allocate(
                    context.memory_allocator,
                    context.scheduler,
                    context.state_tracker,
                    self.descriptor_buffer_layout.size,
                );
                if alloc.host.is_null() {
                    log_debug!("Failed to reserve descriptor memory, skipping draw");
                    return false;
                }
                // SAFETY: the queue has as many entries as the pipeline has descriptors, and the ring gave the layout's size.
                unsafe {
                    write_descriptor_buffer(
                        &self.shared.device,
                        &self.descriptor_buffer_layout,
                        descriptor_data.get(),
                        alloc.host,
                    );
                }
                descriptor_buffer_offset = alloc.offset;
                descriptor_buffer_chunk = alloc.chunk;
                self.last_descriptor_buffer_offset = alloc.offset;
                self.last_descriptor_buffer_chunk = alloc.chunk;
                self.last_descriptor_buffer_generation = alloc.generation;
                self.keep_payload(descriptor_data, num_entries);
            }
        }

        let is_rescaling = context.texture_cache.is_rescaling();
        if has_mesh_emulation {
            self.record_mesh_emulation_dispatch(
                context,
                framebuffer_id,
                descriptor_data,
                *rescaling.data(),
                is_rescaling,
                *render_area,
                mesh_reads_target,
            );
        }
        context.scheduler.request_renderpass(
            context.state_tracker,
            context.texture_cache.framebuffer(framebuffer_id),
        );
        // The render target update above can finish a tick, so the views this draw binds are stamped
        // for the tick it records in.
        if let Some(buffer_cache_runtime) = context.buffer_cache_runtime.as_deref_mut() {
            let stamp = buffer_cache_runtime.arena().now();
            context.guest_descriptor_queue.restamp_texel_views(stamp);
        }
        let binding = PreparedBinding {
            rescaling: *rescaling.data(),
            render_area: *render_area,
            descriptor_buffer_offset,
            descriptor_buffer_chunk,
            bindless_bda,
            bindless_bind_set: false,
            bindless_push_bda: false,
            is_rescaling,
            separate_set: self.current_separate_set.take(),
        };
        self.record_binding(context, binding, descriptor_data);
        true
    }

    /// `last_descriptor_payload.assign`
    fn keep_payload(&mut self, descriptor_data: DescriptorData, count: usize) {
        self.last_descriptor_payload.clear();
        if count != 0 {
            // SAFETY: the queue has `count` entries, which configure_draw compared.
            self.last_descriptor_payload.extend_from_slice(unsafe {
                std::slice::from_raw_parts(descriptor_data.get(), count)
            });
        }
    }

    /// The mesh program runs as a compute dispatch outside the render pass and writes the
    /// triangles the draw then reads; both use the descriptor sets committed here.
    #[expect(clippy::too_many_arguments)]
    fn record_mesh_emulation_dispatch(
        &mut self,
        context: &mut ConfigureContext<'_, '_>,
        framebuffer_id: FramebufferId,
        descriptor_data: DescriptorData,
        rescaling: [u32; NUM_TEXTURE_AND_IMAGE_SCALING_WORDS],
        is_rescaling: bool,
        render_area: RenderAreaPushConstant,
        mesh_reads_target: bool,
    ) {
        // The draws the emulation's dispatch commits (a descriptor set and arguments per chunk), for
        // the draw command it feeds. Where dispatches are hoisted, a later one of this pipeline can
        // run before an earlier draw reads them, so each pair has a cell of its own; elsewhere the
        // pipeline's member does.
        let draws_cell: Option<Arc<Mutex<MeshEmulationDraws>>> =
            self.hoists_mesh_dispatches().then(Arc::default);
        let draws = Arc::clone(draws_cell.as_ref().unwrap_or(&self.mesh_draws));
        let shared = Arc::clone(&self.shared);
        let build = Arc::clone(&self.build);
        let chunks = std::mem::take(&mut self.mesh_chunks);
        let dispatch = move |cmdbuf: CommandBuffer| {
            // The whole wrapper, which may go to another thread
            let descriptor_data = descriptor_data;
            let mut draws = draws.lock().unwrap_or_else(PoisonError::into_inner);
            draws.clear();
            if build.failed() {
                return;
            }
            shared.dispatch_mesh_emulation(
                cmdbuf,
                descriptor_data,
                &chunks,
                &rescaling,
                is_rescaling,
                &render_area,
                &mut draws,
            );
        };
        // Ending the render pass for every dispatch reopens it for every draw, which a tile
        // based GPU pays for with a load and a store of the targets. While the pass the previous
        // emulated mesh draw began is still the active one and this draw continues it, nothing
        // but draws of that pass was recorded since, and the dispatch reads none of what they
        // render, so it runs at the slot left before that pass and the pass stays open
        // (Scheduler::open_hoist_slot). A program that writes buffers or images stays in its
        // place: an earlier draw of the pass could read them.
        let hoists = self.hoists_mesh_dispatches() && !self.writes_storage;
        if hoists
            && self.is_built()
            && !mesh_reads_target
            && context.scheduler.can_hoist(context.texture_cache.framebuffer(framebuffer_id))
        {
            context.scheduler.hoist(dispatch);
        } else {
            context.scheduler.request_outside_render_pass_operation_context();
            if !self.is_built() {
                let build = Arc::clone(&self.build);
                let may_build = !self.shared.worker_only_build;
                context.scheduler.record(move |_cmdbuf| build.wait(may_build));
            }
            context.scheduler.record(dispatch);
            if hoists {
                context.scheduler.open_hoist_slot();
            }
        }
        self.pending_mesh_draws = draws_cell;
    }

    fn record_binding(
        &mut self,
        context: &mut ConfigureContext<'_, '_>,
        mut binding: PreparedBinding,
        descriptor_data: DescriptorData,
    ) {
        let scheduler = &mut *context.scheduler;
        if self.writes_storage {
            scheduler.note_render_pass_stores();
        }
        let is_built = self.is_built();
        if let Some(bindless) = &self.shared.bindless
            && is_built
            && !self.failed()
        {
            let update_rescaling =
                scheduler.update_rescaling(binding.is_rescaling, self.is_mesh_pipeline());
            let bind_pipeline =
                scheduler.update_graphics_pipeline(context.state_tracker, std::ptr::from_ref(self));
            let (bind_set, push_bda) = scheduler.update_bindless_graphics(binding.bindless_bda);
            let push_stages = bindless.push_stages();
            let update_rescaling_words =
                scheduler.update_rescaling_words(push_stages, &binding.rescaling, false);
            let pipeline_handle = self.shared.pipeline();
            let layout = self.shared.pipeline_layout;
            let bindless_set = bindless.descriptor_set();
            let render_area = binding.render_area;
            if pipeline_handle == vk::Pipeline::null() {
                if bind_pipeline {
                    scheduler.record_with_worker(move |_cmdbuf, worker| {
                        worker.set_graphics_pipeline_missing(true);
                    });
                }
                return;
            }
            if !bind_pipeline
                && !update_rescaling_words
                && !update_rescaling
                && !render_area.uses_render_area
                && !bind_set
                && !push_bda
            {
                return;
            }
            let rescaling = binding.rescaling;
            let is_rescaling = binding.is_rescaling;
            let bindless_bda = binding.bindless_bda;
            if bind_pipeline {
                scheduler.record_with_worker(move |cmdbuf, worker| {
                    worker.set_graphics_pipeline_missing(false);
                    cmdbuf.bind_pipeline(vk::PipelineBindPoint::GRAPHICS, pipeline_handle);
                    if update_rescaling_words {
                        push_constants_at(
                            cmdbuf,
                            layout,
                            push_stages,
                            RESCALING_LAYOUT_WORDS_OFFSET,
                            &rescaling,
                        );
                    }
                    if update_rescaling {
                        let config_down_factor =
                            common_settings::values.resolution_info.down_factor;
                        let scale_down_factor: f32 =
                            if is_rescaling { config_down_factor } else { 1.0 };
                        push_constants_at(
                            cmdbuf,
                            layout,
                            push_stages,
                            RESCALING_LAYOUT_DOWN_FACTOR_OFFSET,
                            &scale_down_factor,
                        );
                    }
                    if render_area.uses_render_area {
                        push_constants_at(
                            cmdbuf,
                            layout,
                            push_stages,
                            BINDLESS_RENDER_AREA_OFFSET,
                            &render_area.words,
                        );
                    }
                    if bind_set {
                        cmdbuf.bind_descriptor_sets(
                            vk::PipelineBindPoint::GRAPHICS,
                            layout,
                            0,
                            &[bindless_set],
                            &[],
                        );
                    }
                    if push_bda {
                        push_constants_at(
                            cmdbuf,
                            layout,
                            push_stages,
                            BINDLESS_DRAW_TABLE_BDA_OFFSET,
                            &bindless_bda,
                        );
                    }
                });
            } else {
                scheduler.record(move |cmdbuf| {
                    if update_rescaling_words {
                        push_constants_at(
                            cmdbuf,
                            layout,
                            push_stages,
                            RESCALING_LAYOUT_WORDS_OFFSET,
                            &rescaling,
                        );
                    }
                    if update_rescaling {
                        let config_down_factor =
                            common_settings::values.resolution_info.down_factor;
                        let scale_down_factor: f32 =
                            if is_rescaling { config_down_factor } else { 1.0 };
                        push_constants_at(
                            cmdbuf,
                            layout,
                            push_stages,
                            RESCALING_LAYOUT_DOWN_FACTOR_OFFSET,
                            &scale_down_factor,
                        );
                    }
                    if render_area.uses_render_area {
                        push_constants_at(
                            cmdbuf,
                            layout,
                            push_stages,
                            BINDLESS_RENDER_AREA_OFFSET,
                            &render_area.words,
                        );
                    }
                    if bind_set {
                        cmdbuf.bind_descriptor_sets(
                            vk::PipelineBindPoint::GRAPHICS,
                            layout,
                            0,
                            &[bindless_set],
                            &[],
                        );
                    }
                    if push_bda {
                        push_constants_at(
                            cmdbuf,
                            layout,
                            push_stages,
                            BINDLESS_DRAW_TABLE_BDA_OFFSET,
                            &bindless_bda,
                        );
                    }
                });
            }
            return;
        }

        let shared = Arc::clone(&self.shared);
        if !is_built {
            // Wait for the pipeline to be built
            let build = Arc::clone(&self.build);
            let may_build = !shared.worker_only_build;
            scheduler.record(move |_cmdbuf| {
                let begin = Instant::now();
                build.wait(may_build);
                HOLD_TIME_NS.fetch_add(begin.elapsed().as_nanos() as u64, Ordering::Relaxed);
            });
        }
        let has_set = shared.descriptor_set_layout != vk::DescriptorSetLayout::null();
        let is_mesh_emulation = shared.mesh_emulation.is_some();
        let update_rescaling =
            scheduler.update_rescaling(binding.is_rescaling, self.is_mesh_pipeline());
        let bind_pipeline =
            scheduler.update_graphics_pipeline(context.state_tracker, std::ptr::from_ref(self));
        let bind_descriptor_buffer = has_set
            && shared.uses_descriptor_buffer
            && scheduler.update_descriptor_buffer_chunk(binding.descriptor_buffer_chunk);
        if shared.bindless.is_some() {
            let (bind_set, push_bda) = scheduler.update_bindless_graphics(binding.bindless_bda);
            binding.bindless_bind_set = bind_set;
            binding.bindless_push_bda = push_bda;
            // If this pipeline is not built yet, the worker closure may return early when
            // `missing` is true and skip binding Set 0 / pushing BDA; force the next draw to
            // re-emit both.
            if !self.is_built() || self.failed() {
                scheduler.invalidate_bindless();
            }
        }

        let mut update_descriptors = true;
        if has_set
            && !is_mesh_emulation
            && !shared.uses_push_descriptor
            && !shared.uses_descriptor_buffer
        {
            let count = shared.num_descriptor_entries;
            update_descriptors = bind_pipeline
                // SAFETY: the queue has `count` entries, which configure_draw compared.
                || !unsafe {
                    same_payload(&self.last_descriptor_payload, descriptor_data.get(), count)
                };
            if update_descriptors {
                self.keep_payload(descriptor_data, count);
            }
        }
        let push_stages = if let Some(bindless) = &shared.bindless {
            bindless.push_stages()
        } else if is_mesh_emulation {
            vk::ShaderStageFlags::ALL_GRAPHICS | vk::ShaderStageFlags::COMPUTE
        } else if self.is_mesh_pipeline() {
            vk::ShaderStageFlags::ALL_GRAPHICS
                | vk::ShaderStageFlags::TASK_EXT
                | vk::ShaderStageFlags::MESH_EXT
        } else {
            vk::ShaderStageFlags::ALL_GRAPHICS
        };
        let overwrites_offset_zero = (shared.bindless.is_none()
            && binding.render_area.uses_render_area)
            || is_mesh_emulation
            || !self.is_built()
            || self.failed();
        let scheduler = &mut *context.scheduler;
        let update_rescaling_words = scheduler.update_rescaling_words(
            push_stages,
            &binding.rescaling,
            overwrites_offset_zero,
        );
        if let Some(separate_set) = &binding.separate_set {
            separate_set.use_at(scheduler.current_tick());
        }
        let binding_info = bind_descriptor_buffer.then(|| {
            BindingInfo(
                context.descriptor_buffer_ring.binding_info(binding.descriptor_buffer_chunk),
            )
        });
        if is_built && !self.failed() {
            let pipeline = shared.pipeline();
            if bind_pipeline {
                if pipeline == vk::Pipeline::null() {
                    scheduler.record_with_worker(move |_cmdbuf, worker| {
                        worker.set_graphics_pipeline_missing(true);
                    });
                    return;
                }
                scheduler.record_with_worker(move |cmdbuf, worker| {
                    let descriptor_data = descriptor_data;
                    if let Some(binding_info) = &binding_info {
                        cmdbuf.bind_descriptor_buffers_ext(&[binding_info.0]);
                    }
                    worker.set_graphics_pipeline_missing(false);
                    cmdbuf.bind_pipeline(vk::PipelineBindPoint::GRAPHICS, pipeline);
                    shared.record_bindings(
                        cmdbuf,
                        &binding,
                        descriptor_data,
                        push_stages,
                        update_rescaling_words,
                        update_rescaling,
                        update_descriptors,
                    );
                });
            } else {
                // Fast path for repeated draws on the same built pipeline: zero `Arc::clone` on
                // `self.build` and `worker_state`, and compact command-chunk closures when push
                // constants and set 1 are unchanged.
                let plain_push = has_set
                    && !is_mesh_emulation
                    && shared.bindless.is_none()
                    && shared.num_descriptor_entries != 0
                    && !update_rescaling_words
                    && !update_rescaling
                    && !binding.render_area.uses_render_area
                    && binding.separate_set.is_none();
                if plain_push && shared.uses_push_descriptor {
                    scheduler.record(move |cmdbuf| {
                        let descriptor_data = descriptor_data;
                        // SAFETY: the queue has an entry for each descriptor of the template.
                        unsafe {
                            cmdbuf.push_descriptor_set_with_template_khr(
                                *shared.descriptor_update_template,
                                shared.pipeline_layout,
                                0,
                                descriptor_data.get().cast(),
                            );
                        }
                    });
                } else if plain_push && shared.uses_descriptor_buffer && binding_info.is_none() {
                    let layout = shared.pipeline_layout;
                    let offset = binding.descriptor_buffer_offset;
                    scheduler.record(move |cmdbuf| {
                        cmdbuf.set_descriptor_buffer_offsets_ext(
                            vk::PipelineBindPoint::GRAPHICS,
                            layout,
                            0,
                            &[0],
                            &[offset],
                        );
                    });
                } else {
                    scheduler.record(move |cmdbuf| {
                        let descriptor_data = descriptor_data;
                        if let Some(binding_info) = &binding_info {
                            cmdbuf.bind_descriptor_buffers_ext(&[binding_info.0]);
                        }
                        shared.record_bindings(
                            cmdbuf,
                            &binding,
                            descriptor_data,
                            push_stages,
                            update_rescaling_words,
                            update_rescaling,
                            update_descriptors,
                        );
                    });
                }
            }
            return;
        }
        let build = Arc::clone(&self.build);
        scheduler.record_with_worker(move |cmdbuf, worker| {
            // The whole wrapper, which may go to another thread
            let descriptor_data = descriptor_data;
            if let Some(binding_info) = &binding_info {
                cmdbuf.bind_descriptor_buffers_ext(&[binding_info.0]);
            }
            if bind_pipeline {
                let pipeline = shared.pipeline();
                let missing = pipeline == vk::Pipeline::null() || build.failed();
                worker.set_graphics_pipeline_missing(missing);
                if missing {
                    return;
                }
                cmdbuf.bind_pipeline(vk::PipelineBindPoint::GRAPHICS, pipeline);
            }
            shared.record_bindings(
                cmdbuf,
                &binding,
                descriptor_data,
                push_stages,
                update_rescaling_words,
                update_rescaling,
                update_descriptors,
            );
        });
    }
}

impl Shared {
    /// The push constants and descriptors of a draw: the recorded command of `RecordBinding` after the pipeline's bind
    #[expect(clippy::too_many_arguments)]
    fn record_bindings(
        &self,
        cmdbuf: CommandBuffer,
        binding: &PreparedBinding,
        descriptor_data: DescriptorData,
        push_stages: vk::ShaderStageFlags,
        update_rescaling_words: bool,
        update_rescaling: bool,
        update_descriptors: bool,
    ) {
        let layout = self.pipeline_layout;
        if update_rescaling_words {
            push_constants_at(
                cmdbuf,
                layout,
                push_stages,
                RESCALING_LAYOUT_WORDS_OFFSET,
                &binding.rescaling,
            );
        }
        if update_rescaling || self.mesh_emulation.is_some() {
            let config_down_factor = common_settings::values.resolution_info.down_factor;
            let scale_down_factor: f32 =
                if binding.is_rescaling { config_down_factor } else { 1.0 };
            push_constants_at(
                cmdbuf,
                layout,
                push_stages,
                RESCALING_LAYOUT_DOWN_FACTOR_OFFSET,
                &scale_down_factor,
            );
        }
        if binding.render_area.uses_render_area {
            let primitive_id_base = self
                .mesh_emulation
                .as_ref()
                .is_some_and(|mesh_emulation| mesh_emulation.primitive_id_base);
            let offset = if self.bindless.is_some() {
                BINDLESS_RENDER_AREA_OFFSET
            } else if primitive_id_base {
                MESH_EMULATION_RENDER_AREA_OFFSET
            } else {
                RENDERAREA_LAYOUT_OFFSET
            };
            push_constants_at(cmdbuf, layout, push_stages, offset, &binding.render_area.words);
        }
        if let Some(bindless) = &self.bindless {
            if binding.bindless_bind_set {
                bindless.bind_graphics(cmdbuf);
            }
            if binding.bindless_push_bda {
                push_constants_at(
                    cmdbuf,
                    layout,
                    push_stages,
                    BINDLESS_DRAW_TABLE_BDA_OFFSET,
                    &binding.bindless_bda,
                );
            }
            return;
        }
        if self.descriptor_set_layout == vk::DescriptorSetLayout::null() {
            return;
        }
        if self.mesh_emulation.is_none() && self.num_descriptor_entries != 0 {
            if self.uses_descriptor_buffer {
                cmdbuf.set_descriptor_buffer_offsets_ext(
                    vk::PipelineBindPoint::GRAPHICS,
                    layout,
                    0,
                    &[0],
                    &[binding.descriptor_buffer_offset],
                );
            } else if self.uses_push_descriptor {
                // SAFETY: the queue has an entry for each descriptor of the template.
                unsafe {
                    cmdbuf.push_descriptor_set_with_template_khr(
                        *self.descriptor_update_template,
                        layout,
                        0,
                        descriptor_data.get().cast(),
                    );
                }
            } else if update_descriptors {
                let descriptor_set = commit(&self.descriptor_allocator);
                // SAFETY: the queue has an entry for each descriptor of the template.
                unsafe {
                    self.device.get_logical().update_descriptor_set(
                        descriptor_set,
                        *self.descriptor_update_template,
                        descriptor_data.get().cast(),
                    );
                }
                cmdbuf.bind_descriptor_sets(
                    vk::PipelineBindPoint::GRAPHICS,
                    layout,
                    0,
                    &[descriptor_set],
                    &[],
                );
            }
        }
        if let Some(separate_set) = &binding.separate_set {
            cmdbuf.bind_descriptor_sets(
                vk::PipelineBindPoint::GRAPHICS,
                layout,
                1,
                &[separate_set.handle],
                &[],
            );
        }
    }

    /// The dispatches of an emulated mesh draw: the command that `ConfigureDraw` records for them
    #[expect(clippy::too_many_arguments)]
    fn dispatch_mesh_emulation(
        &self,
        cmdbuf: CommandBuffer,
        descriptor_data: DescriptorData,
        chunks: &[MeshEmulationChunk],
        rescaling: &[u32; NUM_TEXTURE_AND_IMAGE_SCALING_WORDS],
        is_rescaling: bool,
        render_area: &RenderAreaPushConstant,
        draws: &mut MeshEmulationDraws,
    ) {
        const COMPUTE: vk::PipelineBindPoint = vk::PipelineBindPoint::COMPUTE;
        let mesh_emulation = self.mesh_emulation.as_ref().expect("a pipeline with mesh emulation");
        let has_task = mesh_emulation.has_task;
        let (Some(built), [first_chunk, ..]) = (self.built.get(), chunks) else {
            return;
        };
        if built.pipeline.is_null()
            || built.mesh_compute_pipeline.is_null()
            || (has_task
                && (built.task_compute_pipeline.is_null() || built.distribution_pipeline.is_null()))
        {
            return;
        }
        let layout = self.pipeline_layout;
        let bind_program_state = |descriptor_set: vk::DescriptorSet, first_group: u32| {
            let push_stages = vk::ShaderStageFlags::ALL_GRAPHICS | vk::ShaderStageFlags::COMPUTE;
            push_constants_at(
                cmdbuf,
                layout,
                push_stages,
                RESCALING_LAYOUT_WORDS_OFFSET,
                rescaling,
            );
            let config_down_factor = common_settings::values.resolution_info.down_factor;
            let down_factor: f32 = if is_rescaling { config_down_factor } else { 1.0 };
            push_constants_at(
                cmdbuf,
                layout,
                push_stages,
                RESCALING_LAYOUT_DOWN_FACTOR_OFFSET,
                &down_factor,
            );
            if render_area.uses_render_area {
                push_constants_at(
                    cmdbuf,
                    layout,
                    push_stages,
                    MESH_EMULATION_RENDER_AREA_OFFSET,
                    &render_area.words,
                );
            }
            push_constants_at(
                cmdbuf,
                layout,
                push_stages,
                MESH_EMULATION_BASE_OFFSET,
                &first_group,
            );
            cmdbuf.bind_descriptor_sets(COMPUTE, layout, 0, &[descriptor_set], &[]);
        };
        let memory_barrier = |src_access, dst_access, src_stages, dst_stages| {
            let barrier = vk::MemoryBarrier::default()
                .src_access_mask(src_access)
                .dst_access_mask(dst_access);
            cmdbuf.pipeline_barrier_memory(
                src_stages,
                dst_stages,
                vk::DependencyFlags::empty(),
                &barrier,
            );
        };
        // The scheduler orders earlier compute writes only before the next render pass
        // (COMPUTE -> ALL_GRAPHICS); these dispatches run before it, and the programs read
        // what the game's compute passes wrote (foliage instance lists, for one).
        memory_barrier(
            vk::AccessFlags::MEMORY_WRITE,
            vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE,
            PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER,
            vk::PipelineStageFlags::COMPUTE_SHADER,
        );
        let num_entries = self.num_descriptor_entries;
        let mut entries: Vec<DescriptorUpdateEntry> = Vec::with_capacity(num_entries + 4);
        if num_entries != 0 {
            // SAFETY: the queue has num_entries entries, which configure_draw compared.
            entries.extend_from_slice(unsafe {
                std::slice::from_raw_parts(descriptor_data.get(), num_entries)
            });
        }
        let mut sets = Vec::with_capacity(chunks.len());
        cmdbuf.bind_pipeline(
            COMPUTE,
            if has_task { *built.task_compute_pipeline } else { *built.mesh_compute_pipeline },
        );
        for chunk in chunks {
            entries.truncate(num_entries);
            entries.push(DescriptorUpdateEntry { buffer: chunk.output });
            if has_task {
                entries.extend(
                    chunk.task_buffers[..3].iter().map(|&buffer| DescriptorUpdateEntry { buffer }),
                );
            }
            let set = commit(&self.descriptor_allocator);
            // SAFETY: the template has the guest's descriptors and then the emulation's buffers.
            unsafe {
                self.device.get_logical().update_descriptor_set(
                    set,
                    *self.descriptor_update_template,
                    entries.as_ptr().cast(),
                );
            }
            sets.push(set);
            bind_program_state(set, chunk.first_group);
            cmdbuf.dispatch(chunk.groups, 1, 1);
            if !has_task || chunk.first_group == 0 {
                draws.push(MeshEmulationDraw {
                    descriptor_set: set,
                    args: chunk.task_buffers[2],
                    vertices: chunk.groups * mesh_emulation.vertices_per_group(),
                    primitive_base: chunk.first_group * mesh_emulation.max_primitives,
                });
            }
        }
        if has_task {
            memory_barrier(
                vk::AccessFlags::SHADER_WRITE,
                vk::AccessFlags::SHADER_READ,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
            );
            let mut args = first_chunk.task_buffers[2];
            let last_args = chunks[chunks.len() - 1].task_buffers[2];
            args.range = last_args.offset - args.offset + last_args.range;
            cmdbuf.bind_pipeline(COMPUTE, *built.distribution_pipeline);
            let distribution_layout = *self.distribution_layout;
            for chunk in chunks {
                let set = commit(&self.distribution_allocator);
                let mut buffers = chunk.task_buffers;
                buffers[2] = args;
                let writes: [vk::WriteDescriptorSet<'_>; 4] = std::array::from_fn(|binding| {
                    vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(binding as u32)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(std::slice::from_ref(&buffers[binding]))
                });
                self.device.get_logical().update_descriptor_sets(&writes, &[]);
                let constants = MeshEmulationDistributionConstants {
                    tasks: chunk.groups,
                    payload_words: mesh_emulation.payload_stride,
                    capacity_words: (chunk.output.range / 4) as u32,
                    block_words: mesh_emulation.block_words,
                    vertices_per_group: mesh_emulation.vertices_per_group(),
                    max_groups: self.device.get_max_compute_work_group_count()[0],
                    args_base_words: ((chunk.task_buffers[2].offset - args.offset) / 4) as u32,
                };
                cmdbuf.bind_descriptor_sets(COMPUTE, distribution_layout, 0, &[set], &[]);
                push_constants_at(
                    cmdbuf,
                    distribution_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    &constants,
                );
                cmdbuf.dispatch(1, 1, 1);
                memory_barrier(
                    vk::AccessFlags::SHADER_WRITE,
                    vk::AccessFlags::SHADER_READ
                        | vk::AccessFlags::SHADER_WRITE
                        | vk::AccessFlags::INDIRECT_COMMAND_READ
                        | vk::AccessFlags::HOST_READ,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER
                        | vk::PipelineStageFlags::DRAW_INDIRECT
                        | vk::PipelineStageFlags::HOST,
                );
            }
            cmdbuf.bind_pipeline(COMPUTE, *built.mesh_compute_pipeline);
            for (chunk, &set) in chunks.iter().zip(&sets) {
                bind_program_state(set, 0);
                let chunk_args = &chunk.task_buffers[2];
                cmdbuf.dispatch_indirect(chunk_args.buffer, chunk_args.offset);
            }
        }
        memory_barrier(
            vk::AccessFlags::SHADER_WRITE,
            vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::PipelineStageFlags::ALL_GRAPHICS,
        );
    }
}
