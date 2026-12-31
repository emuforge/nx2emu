//! `video_core/renderer_vulkan/vk_compute_pipeline` (.h and.cpp) (upstream reference).
//!
//! What a job or a recorded command uses of the pipeline lies in [`Shared`], as they may outlive the call that made them.
//! `Configure` gets what the C++ class refers to with each call. The descriptor allocator is made at the first dispatch that
//! needs it: it belongs to the recording thread's descriptor pool, and a pipeline may be made on another thread.
//!
//! Left out:
//! - the upscaler trace (vk_compute_pipeline.cpp:72-205, 672-684, `TickUpscalerTrace`) and `CanReplaceOcarinaUpscale`
//!   (480-487), which are for upscalers. `tick_upscaler_trace` does nothing.
//! - `BuildsUnoptimized` (336-338, pipeline_optimization.h), two shaders of one game on AMD's driver.
//! - `HandleTableNotes` (648-655) and `RecordingSampledTextures` (686), diagnostics of the shader dumps and frame dumps.
//! - `ConfigureBack`, `ConfigureRender`, `CanUnlend` and the handle constant buffer ranges (226-281, 830-1044), which only
//!   NX2EMU_SPLIT uses.
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-License-Identifier: GPL-2.0-or-later

use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::{Duration, Instant};

use ash::vk;
use nx2_gpu::engines::kepler_compute::KeplerCompute;

use crate::buffer_cache::buffer_cache_base::{BufferCache, ComputeUniformBufferSizes};
use crate::buffer_cache::command_arena::CommandArena;
use crate::buffer_cache::device_memory_manager::MaxwellDeviceMemoryManager;
use crate::buffer_cache::uniform_stream_reuse::DeferredStreamUniform;
use crate::cache_types::GPUVAddr;
use crate::memory_manager::MemoryManager;
use crate::renderer_vulkan::blit_image::BlitImageHelper;
use crate::renderer_vulkan::pipeline_helper::pipeline_build::PipelineBuildQueue;
use crate::renderer_vulkan::pipeline_helper::pipeline_build_failure::report_pipeline_build_failure;
use crate::renderer_vulkan::pipeline_helper::pipeline_build_trace::trace_pipeline_build;
use crate::renderer_vulkan::pipeline_helper::pipeline_statistics::PipelineStatistics;
use crate::renderer_vulkan::pipeline_helper::vk_descriptor_buffer::{
    BindingInfo, DescriptorBufferLimits, DescriptorBufferRing,
};
use crate::renderer_vulkan::pipeline_helper::{
    ConfigureContext, DescriptorBufferLayout, DescriptorData, DescriptorLayoutBuilder,
    RescalingPushConstant, buffer_runtime, buffers, num_descriptor_entries,
    pixel_format_from_image_format, push_constants_at, push_image_descriptors,
    push_image_descriptors_bindless, textures, write_descriptor_buffer,
};
use crate::renderer_vulkan::vk_bindless::{
    BINDLESS_DRAW_TABLE_BDA_OFFSET, BindlessHeap, BindlessShared,
};
use crate::renderer_vulkan::vk_buffer_cache::{BufferCacheRuntime, RenderUniformResolver};
use crate::renderer_vulkan::vk_descriptor_pool::{
    DescriptorAllocator, DescriptorPool, PipelineLayoutCache,
};
use crate::renderer_vulkan::vk_pipeline_binaries::PipelineBinaries;
use crate::renderer_vulkan::vk_pipeline_cache::PipelineCache;
use crate::renderer_vulkan::vk_rasterizer::ChannelInfo;
use crate::renderer_vulkan::vk_render_pass_cache::RenderPassCache;
use crate::renderer_vulkan::vk_scheduler::Scheduler;
use crate::renderer_vulkan::vk_staging_buffer_pool::StagingBufferPool;
use crate::renderer_vulkan::vk_state_tracker::StateTracker;
use crate::renderer_vulkan::vk_texture_cache::{
    ByteAddressedRange, ByteAddressedShadow, TextureCacheRuntime,
};
use crate::renderer_vulkan::vk_update_descriptor::{
    ComputePassDescriptorQueue, DescriptorUpdateEntry, GuestDescriptorQueue,
};
use crate::shader_cache::shader_jobs::{
    ShaderJob, ShaderJobHandle, ShaderJobPriority, ShaderJobScheduler, ShaderJobStatus,
};
use crate::shader_cache::shader_notify::ShaderNotify;
use crate::shader_environment::log::{log_critical, log_debug, log_error, log_info};
use crate::shader_environment::shader_info::spirv::RESCALING_LAYOUT_WORDS_OFFSET;
use crate::shader_environment::shader_info::{
    CbufBinding, Descriptor, ImageFormat, Info, NULL_TEXTURE_HANDLE, TextureType,
    evaluate_texture_handle_cached, evaluate_texture_handles_cached, handle_is_storage_pointer,
    num_descriptors, storage_buffer_base,
};
use crate::shader_environment::{ShaderError, ShaderResult, runtime_error};
use crate::surface::PixelFormat;
use crate::texture_cache::texture_cache_base::ImageViewInOut;
use crate::texture_cache::texture_cache_base::TextureCache;
use crate::texture_cache::types::{ImageViewId, SamplerId};
use crate::textures::texture::texture_pair;
use crate::vulkan_common::vulkan_device::{Device, GUEST_WARP_SIZE, settings};
use crate::vulkan_common::vulkan_memory_allocator::MemoryAllocator;
use crate::vulkan_common::vulkan_wrapper::{self as vkw, CommandBuffer, VkResult};

/// The stage create flags of a compute pipeline whose SPIR-V uses cooperative matrices, or not:
/// cooperative matrices need full subgroups.
#[must_use]
pub const fn compute_stage_create_flags(
    uses_cooperative_matrix: bool,
) -> vk::PipelineShaderStageCreateFlags {
    if uses_cooperative_matrix {
        vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS
    } else {
        vk::PipelineShaderStageCreateFlags::empty()
    }
}

fn byte_addressed_mapped_ranges(
    memory: &MemoryManager,
    mut address: GPUVAddr,
    mut size: u64,
) -> ShaderResult<Vec<ByteAddressedRange>> {
    // `IsWithinGPUAddressRange`
    const ADDRESS_SPACE_SIZE: u64 = 1 << 40;
    if size == 0 || address > u64::MAX - size || address + size > ADDRESS_SPACE_SIZE {
        return Err(runtime_error!("Unknown packed surface access range {address:#x}+{size:#x}"));
    }
    let mut ranges: Vec<ByteAddressedRange> = Vec::new();
    while size != 0 {
        let count = size.min(0x1000 - (address & 0xfff));
        let mapped =
            memory.gpu_to_cpu_address(address).filter(|mapped| *mapped <= u64::MAX - count);
        let Some(mapped) = mapped else {
            return Err(runtime_error!("Unmapped packed surface access range at {address:#x}"));
        };
        match ranges.last_mut() {
            Some(last) if last.address + last.size == mapped => last.size += count,
            _ => ranges.push(ByteAddressedRange { address: mapped, size: count }),
        }
        address += count;
        size -= count;
    }
    Ok(ranges)
}

/// A bind that runs right before a dispatch, in the dispatch's own command
pub type BindCommand = Box<dyn FnMut(CommandBuffer) + Send>;

/// Emits the SPIR-V in the build job: gives the module and the kept SPIR-V, and whether it uses cooperative matrices.
pub type EmitModule =
    Box<dyn FnOnce(&mut Vec<u8>, &mut bool) -> ShaderResult<vkw::ShaderModule> + Send>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConfigureResult {
    Ready,
    Failed,
    /// The pipeline is still building and the dispatch is skipped
    /// (`PipelineCache::skip_unbuilt_dispatch`); nothing was bound or marked written.
    Skipped,
}

#[derive(Clone, Copy, Debug)]
pub struct SampledImage {
    pub tic: u32,
    pub id: ImageViewId,
    pub sampler: SamplerId,
}

/// What the build has or changes
struct BuildState {
    spv_module: vkw::ShaderModule,
    /// The SPIR-V the pipeline was built from
    kept_spirv: Vec<u8>,
    /// Whether the SPIR-V uses cooperative matrices, for the build only: info's at construction,
    /// then the deferred emission's, set in the job's CPU stage before its driver stage builds.
    uses_cooperative_matrix: bool,
}

/// `ComputePipeline::BackHalf`: GPUBack-prepared compute dispatch packet played by `GPURender`.
#[derive(Default)]
pub struct ComputeBackHalf {
    pub commands: CommandArena,
    pub stamp: u64,
    pub channel_id: usize,
    pub inline_ring_end: u64,
    pub handles: Vec<u32>,
    pub entries: Vec<DescriptorUpdateEntry>,
    pub stream_uniforms: Vec<DeferredStreamUniform>,
}

impl ComputeBackHalf {
    pub fn clear(&mut self) {
        self.commands.clear();
        self.stamp = 0;
        self.channel_id = 0;
        self.inline_ring_end = 0;
        self.handles.clear();
        self.entries.clear();
        self.stream_uniforms.clear();
    }
}

/// Immutable compute pipeline metadata read by `GPUBack::configure_back` without borrowing
/// `GPURender`'s `&mut ComputePipeline`.
pub struct ComputeBackSpec {
    shared: Arc<Shared>,
    uniform_buffer_sizes: ComputeUniformBufferSizes,
    has_texel_buffers: bool,
    has_byte_addressed_r16: bool,
}

impl ComputeBackSpec {
    /// `ComputePipeline::ConfigureBack` (`vk_compute_pipeline.cpp:830-973`): binds storage/uniform
    /// buffers, reads texture/image handles, and captures descriptor entries + `BufferArena`
    /// commands on `GPUBack` without touching `Scheduler` or `TextureCache`.
    pub fn configure_back(
        &self,
        kepler_compute: &nx2_gpu::engines::kepler_compute::KeplerCompute,
        gpu_memory: &MemoryManager,
        buffer_cache: &mut BufferCache,
        buffer_runtime: &mut crate::renderer_vulkan::vk_buffer_cache::Runtime<'_>,
        half: &mut ComputeBackHalf,
    ) {
        let info = &self.shared.info;
        half.handles.clear();
        half.entries.clear();
        half.stream_uniforms.clear();
        half.inline_ring_end = 0;
        half.channel_id = buffer_cache.current_channel_id();
        let inline_ring_start = buffer_runtime.inline_ring_write_pos();
        buffer_cache.set_compute_uniform_buffer_state(
            info.constant_buffer_mask,
            &self.uniform_buffer_sizes,
        );
        buffer_cache.unbind_compute_storage_buffers(buffer_runtime);
        for (ssbo_index, desc) in info.storage_buffers_descriptors.iter().enumerate() {
            debug_assert!(desc.count == 1);
            buffer_cache.bind_compute_storage_buffer(
                buffer_runtime,
                gpu_memory,
                ssbo_index,
                desc.cbuf_index,
                desc.cbuf_offset,
                desc.is_written,
                desc.indirect_offset,
                &desc.write_extent,
                desc.is_bindless_cbuf,
            );
        }

        let storage_alignment = self.shared.device.get_storage_buffer_alignment();
        {
            let reader = HandleReader {
                info,
                kepler_compute,
                gpu_memory,
                buffer_cache: RefCell::new(buffer_cache),
                storage_alignment,
            };
            for desc in &info.texture_descriptors {
                if desc.count > 1 && desc.handle_program != !0 {
                    half.handles.extend(reader.read_raw_handles(desc));
                    continue;
                }
                for index in 0..desc.count {
                    let raw = if handle_is_storage_pointer(info, desc, index) {
                        0
                    } else {
                        reader.read_raw(desc, index)
                    };
                    half.handles.push(raw);
                }
            }
            for desc in &info.image_descriptors {
                for index in 0..desc.count {
                    half.handles.push(reader.read_raw(desc, index));
                }
            }
        }

        buffer_cache.unbind_compute_texture_buffers();
        let defer_uniforms = buffer_runtime.has_render_inline();
        buffer_runtime
            .guest_descriptor_queue
            .begin_capture(self.shared.uses_descriptor_buffer, self.shared.bindless.is_some());
        buffer_cache.update_compute_buffers(buffer_runtime, gpu_memory);
        buffer_cache.bind_host_compute_buffers_deferred(
            buffer_runtime,
            gpu_memory,
            defer_uniforms.then_some(&mut half.stream_uniforms),
        );
        half.entries.extend_from_slice(buffer_runtime.guest_descriptor_queue.captured_entries());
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

/// The parts of `ComputePipeline` that jobs and recorded commands use
struct Shared {
    device: Arc<Device>,
    pipeline_cache: Arc<vkw::PipelineCache>,
    binaries: Option<Arc<PipelineBinaries>>,
    binary_key: u64,
    /// Never written after construction.
    info: Info,
    shader_hash: u64,

    state: Mutex<BuildState>,
    /// Owned by the PipelineLayoutCache
    descriptor_set_layout: vk::DescriptorSetLayout,
    uses_push_descriptor: bool,
    uses_descriptor_buffer: bool,
    bindless: Option<Arc<BindlessShared>>,
    descriptor_allocator: Mutex<Option<DescriptorAllocator>>,
    /// Owned by the PipelineLayoutCache
    pipeline_layout: vk::PipelineLayout,
    descriptor_update_template: vkw::DescriptorUpdateTemplate,
    pipeline: OnceLock<vkw::Pipeline>,

    pipeline_statistics: Option<Arc<PipelineStatistics>>,
    build_claimed: AtomicBool,
    build_notify: Option<Arc<ShaderNotify>>,
    build_notified: AtomicBool,
    build_condvar: Condvar,
    build_mutex: Mutex<()>,
    is_built: AtomicBool,
}

impl Shared {
    fn state(&self) -> MutexGuard<'_, BuildState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Counts the build as done in the "Building: N shader(s)" status, once: when it ran, or
    /// when the pipeline went with its build still queued (cancelled, never run).
    fn notify_built(&self) {
        if let Some(notify) = &self.build_notify
            && !self.build_notified.swap(true, Ordering::SeqCst)
        {
            notify.mark_shader_complete();
        }
    }

    fn mark_built(&self) {
        let _lock = self.build_mutex.lock().unwrap_or_else(PoisonError::into_inner);
        self.is_built.store(true, Ordering::Release);
        self.build_condvar.notify_all();
        self.notify_built();
    }

    /// Builds the pipeline once, on whichever thread gets here first.
    fn run_build(&self) {
        // A draw or dispatch that needs the pipeline builds it on the scheduler thread instead of
        // waiting for the worker queue, which can hold hundreds of builds, to reach it.
        if self.build_claimed.swap(true, Ordering::SeqCst) {
            return;
        }
        self.build_task();
    }

    /// `build_task`
    fn build_task(&self) {
        let (device, info) = (&self.device, &self.info);
        let mut state = self.state();
        let uses_cooperative_matrix = state.uses_cooperative_matrix;
        let mut subgroup_size_ci = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
            .required_subgroup_size(GUEST_WARP_SIZE);
        // Only warp-level ops observe the subgroup size. Forcing 32 on other shaders makes Intel
        // compile SIMD32, which can spill a register-heavy kernel for minutes (Mario Kart World).
        // A shader whose divergent barrier lost its execution barrier relies on a whole warp
        // running in step: at a smaller subgroup size it reads stale shared memory, which shows as
        // banding over the image in Mario Kart World on Intel's Windows driver. So does one that
        // reads shared words other threads of its warp stored with no barrier between.
        let uses_warp_ops = info.demoted_conditional_barrier
            || info.orders_warp_shared_memory
            || info.uses_subgroup_vote
            || info.uses_subgroup_invocation_id
            || info.uses_subgroup_shuffles
            || info.uses_subgroup_mask
            || info.uses_quad_shuffles
            || info.uses_fswzadd
            || uses_cooperative_matrix;
        let mut flags = vk::PipelineCreateFlags::empty();
        if device.is_khr_pipeline_executable_properties_enabled() && settings::RENDERER_DEBUG {
            flags |= vk::PipelineCreateFlags::CAPTURE_STATISTICS_KHR;
        }
        if self.uses_descriptor_buffer {
            flags |= vk::PipelineCreateFlags::DESCRIPTOR_BUFFER_EXT;
        }
        let mut stage = vk::PipelineShaderStageCreateInfo::default()
            .flags(compute_stage_create_flags(uses_cooperative_matrix))
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(*state.spv_module)
            .name(c"main");
        if device.is_ext_subgroup_size_control_supported()
            && uses_warp_ops
            && device.is_guest_warp_size_supported(vk::ShaderStageFlags::COMPUTE)
        {
            stage = stage.push_next(&mut subgroup_size_ci);
        }
        let compute_ci = vk::ComputePipelineCreateInfo::default()
            .flags(flags)
            .stage(stage)
            .layout(self.pipeline_layout);
        let traced = [self.shader_hash];
        let trace_begin = Instant::now();
        trace_pipeline_build("BEGIN", "compute", self.shader_hash, &traced, false, None);
        let cache = **self.pipeline_cache;
        let built = match &self.binaries {
            Some(binaries) => binaries.create_compute_pipeline(&compute_ci, cache, self.binary_key),
            None => device.get_logical().create_compute_pipeline(&compute_ci, cache),
        };
        match built {
            Ok(pipeline) => {
                trace_pipeline_build(
                    "END",
                    "compute",
                    self.shader_hash,
                    &traced,
                    false,
                    Some(trace_begin.elapsed().as_secs_f64() * 1e3),
                );
                if let Some(statistics) = &self.pipeline_statistics {
                    statistics.collect(device, *pipeline);
                }
                let _ = self.pipeline.set(pipeline);
                // Nothing reads the module once the pipeline exists; the driver keeps its SPIR-V while it
                // lives.
                state.spv_module.reset();
            }
            Err(result) => {
                log_critical!("Driver rejected compute shader {:016X}: {result}", self.shader_hash);
                report_pipeline_build_failure(result);
            }
        }
        drop(state);
        self.mark_built();
    }

    /// The bound pipeline's handle, null while it is not built or when its build failed
    fn handle(&self) -> vk::Pipeline {
        self.pipeline.get().map_or(vk::Pipeline::null(), |pipeline| **pipeline)
    }
}

pub struct ComputePipeline {
    shared: Arc<Shared>,
    back_spec: Arc<ComputeBackSpec>,
    num_descriptor_entries: usize,
    written_images: Vec<ImageViewId>,
    wait_logged: bool,
    wait_timed_out: bool,
    sampled_images: Vec<SampledImage>,
    uniform_buffer_sizes: ComputeUniformBufferSizes,
    descriptor_buffer_layout: DescriptorBufferLayout,
    /// Whether the descriptor allocator's pools are for update-after-bind layouts, when the pipeline has an allocator
    allocator_update_after_bind: Option<bool>,
    last_bindless_rows: Vec<[u32; 4]>,
    last_bindless_bda: vk::DeviceAddress,
    last_bindless_generation: u64,
    /// Shader cache v2: the job that builds it (`PipelineBuildQueue::jobs`)
    jobs: Option<Arc<ShaderJobScheduler>>,
    job: ShaderJobHandle,
}

/// Reads of the constant buffers and of memory for texture handles, as the dispatch sees them. The constants that a replaced
/// dispatch brings along (`ReplayConstantU32`) are for upscalers and left out.
struct HandleReader<'a> {
    info: &'a Info,
    kepler_compute: &'a KeplerCompute,
    gpu_memory: &'a MemoryManager,
    buffer_cache: RefCell<&'a mut BufferCache>,
    storage_alignment: u64,
}

impl HandleReader<'_> {
    fn read_u32(&self, addr: GPUVAddr) -> u32 {
        let mut buffer_cache = self.buffer_cache.borrow_mut();
        let offset = addr & 0xfff;
        if offset <= 0xffc
            && let Some(page) = buffer_cache.lookup_gpu_page_device(self.gpu_memory, addr & !0xfff)
        {
            return buffer_cache.device_memory().read_u32(page + offset);
        }
        self.gpu_memory.read_u32(addr)
    }

    fn read_u64(&self, addr: GPUVAddr) -> u64 {
        let mut buffer_cache = self.buffer_cache.borrow_mut();
        let offset = addr & 0xfff;
        if offset <= 0xff8
            && let Some(page) = buffer_cache.lookup_gpu_page_device(self.gpu_memory, addr & !0xfff)
        {
            return buffer_cache.device_memory().read_u64(page + offset);
        }
        self.gpu_memory.read_u64(addr)
    }

    fn is_enabled(&self, cbuf: u32) -> bool {
        (self.kepler_compute.launch_description.const_buffer_enable_mask() >> cbuf) & 1 != 0
    }

    fn cbuf_address(&self, cbuf: u32) -> CbufBinding<'static> {
        let cbufs = &self.kepler_compute.launch_description.const_buffer_config;
        match cbufs.get(cbuf as usize) {
            Some(config) if self.is_enabled(cbuf) => {
                CbufBinding { address: config.address(), size: config.size(), inline_data: None }
            }
            _ => CbufBinding::default(),
        }
    }

    fn config_address(&self, cbuf: u32) -> GPUVAddr {
        self.kepler_compute.launch_description.const_buffer_config[cbuf as usize].address()
    }

    /// `storage_base`
    fn storage_base(&self, binding: u32) -> GPUVAddr {
        storage_buffer_base(
            self.info,
            binding,
            |addr| self.read_u64(addr),
            |cbuf| self.cbuf_address(cbuf),
            self.storage_alignment,
        )
    }

    fn via_header_index(&self) -> bool {
        self.kepler_compute.launch_description.linked_tsc()
    }

    fn read_raw(&self, desc: &impl Descriptor, index: u32) -> u32 {
        if desc.handle_program() != !0 {
            return evaluate_texture_handle_cached(
                self.info,
                desc.handle_program(),
                |cbuf| self.cbuf_address(cbuf),
                |addr| self.read_u32(addr),
                |binding| self.storage_base(binding),
                index,
            );
        }
        debug_assert!(self.is_enabled(desc.cbuf_index()));
        let offset = desc.cbuf_offset() + (index << desc.size_shift().unwrap_or(0));
        let addr = self.config_address(desc.cbuf_index()) + u64::from(offset);
        if let Some((secondary_index, secondary_offset, secondary_shift)) = desc.secondary() {
            debug_assert!(self.is_enabled(secondary_index));
            let separate_addr = self.config_address(secondary_index) + u64::from(secondary_offset);
            let lhs_raw = self.read_u32(addr) << desc.shift_left();
            let rhs_raw = self.read_u32(separate_addr) << secondary_shift;
            return lhs_raw | rhs_raw;
        }
        self.read_u32(addr)
    }

    fn read_raw_handles(&self, desc: &impl Descriptor) -> Vec<u32> {
        let mut handles = Vec::with_capacity(desc.count() as usize);
        evaluate_texture_handles_cached(
            self.info,
            desc.handle_program(),
            |cbuf| self.cbuf_address(cbuf),
            |addr| self.read_u32(addr),
            |binding| self.storage_base(binding),
            desc.count(),
            |_, raw| handles.push(raw),
        );
        handles
    }

    fn read_handle(&self, desc: &impl Descriptor, index: u32) -> (u32, u32) {
        let via_header_index = self.via_header_index();
        if desc.handle_program() != !0 {
            // Read by the shader from a storage buffer: computed for this dispatch.
            let raw = evaluate_texture_handle_cached(
                self.info,
                desc.handle_program(),
                |cbuf| self.cbuf_address(cbuf),
                |addr| self.read_u32(addr),
                |binding| self.storage_base(binding),
                index,
            );
            return texture_pair(raw, via_header_index);
        }
        debug_assert!(self.is_enabled(desc.cbuf_index()));
        let offset = desc.cbuf_offset() + (index << desc.size_shift().unwrap_or(0));
        let addr = self.config_address(desc.cbuf_index()) + u64::from(offset);
        if let Some((secondary_index, secondary_offset, secondary_shift)) = desc.secondary() {
            debug_assert!(self.is_enabled(secondary_index));
            let separate_addr = self.config_address(secondary_index) + u64::from(secondary_offset);
            let lhs_raw = self.read_u32(addr) << desc.shift_left();
            let rhs_raw = self.read_u32(separate_addr) << secondary_shift;
            return texture_pair(lhs_raw | rhs_raw, via_header_index);
        }
        texture_pair(self.read_u32(addr), via_header_index)
    }

    /// The handles of a table that the shader indexes, read in one go
    fn read_handles(&self, desc: &impl Descriptor) -> Vec<(u32, u32)> {
        let via_header_index = self.via_header_index();
        let mut handles = Vec::with_capacity(desc.count() as usize);
        evaluate_texture_handles_cached(
            self.info,
            desc.handle_program(),
            |cbuf| self.cbuf_address(cbuf),
            |addr| self.read_u32(addr),
            |binding| self.storage_base(binding),
            desc.count(),
            |_, raw| handles.push(texture_pair(raw, via_header_index)),
        );
        handles
    }
}

impl ComputePipeline {
    /// `binary_key` is the pipeline's key for shader cache v2's driver layer, `binaries` (or None)
    #[expect(clippy::too_many_arguments)]
    pub fn new(
        device: &Arc<Device>,
        pipeline_cache: &Arc<vkw::PipelineCache>,
        binaries: Option<&Arc<PipelineBinaries>>,
        binary_key: u64,
        layouts: &PipelineLayoutCache,
        descriptor_buffer_ring: DescriptorBufferLimits,
        bindless: Option<&Arc<BindlessShared>>,
        build_queue: &PipelineBuildQueue,
        pipeline_statistics: Option<&Arc<PipelineStatistics>>,
        shader_notify: Option<&Arc<ShaderNotify>>,
        info: Info,
        spv_module: vkw::ShaderModule,
        shader_hash: u64,
        kept_spirv: Vec<u8>,
        emit: Option<EmitModule>,
    ) -> VkResult<Self> {
        if let Some(shader_notify) = shader_notify {
            shader_notify.mark_shader_building();
        }
        let mut uniform_buffer_sizes = ComputeUniformBufferSizes::default();
        let num_sizes = uniform_buffer_sizes.len();
        uniform_buffer_sizes.copy_from_slice(&info.constant_buffer_used_sizes[..num_sizes]);

        let has_texel_buffers = !info.texture_buffer_descriptors.is_empty()
            || !info.image_buffer_descriptors.is_empty();
        let bindless_shared = bindless.filter(|_| !has_texel_buffers).cloned();

        let mut uses_push_descriptor = false;
        let mut uses_descriptor_buffer = false;
        let mut descriptor_buffer_layout = DescriptorBufferLayout::default();
        let descriptor_set_layout;
        let pipeline_layout;
        let mut descriptor_update_template = vkw::DescriptorUpdateTemplate::default();
        let mut allocator_update_after_bind = None;

        if let Some(bindless) = &bindless_shared {
            descriptor_set_layout = vk::DescriptorSetLayout::null();
            pipeline_layout = bindless.pipeline_layout();
        } else {
            let mut builder = DescriptorLayoutBuilder::new(device);
            builder.add(&info, vk::ShaderStageFlags::COMPUTE);

            uses_push_descriptor = builder.can_use_push_descriptor();
            uses_descriptor_buffer =
                builder.can_use_descriptor_buffer() && descriptor_buffer_ring.is_valid();
            let mut layout =
                builder.get_layouts(layouts, uses_push_descriptor, uses_descriptor_buffer)?;
            if uses_descriptor_buffer {
                descriptor_buffer_layout = builder.make_descriptor_buffer_layout(*layout.set);
                if !descriptor_buffer_ring.can_allocate(descriptor_buffer_layout.size) {
                    log_debug!(
                        "Compute shader {shader_hash:016X} needs {} descriptor bytes per dispatch, \
                         falling back to sets",
                        descriptor_buffer_layout.size
                    );
                    uses_descriptor_buffer = false;
                    descriptor_buffer_layout = DescriptorBufferLayout::default();
                    layout = builder.get_layouts(layouts, false, false)?;
                }
            }
            descriptor_set_layout = *layout.set;
            pipeline_layout = *layout.pipeline;
            if !uses_descriptor_buffer {
                descriptor_update_template = builder.create_template(
                    descriptor_set_layout,
                    pipeline_layout,
                    uses_push_descriptor,
                )?;
                if !uses_push_descriptor {
                    allocator_update_after_bind = Some(builder.uses_update_after_bind_pool());
                }
            }
        }
        let num_descriptor_entries = num_descriptor_entries(&info) as usize;
        let uses_cooperative_matrix = info.uses_cooperative_matrix;
        let shared = Arc::new(Shared {
            device: Arc::clone(device),
            pipeline_cache: Arc::clone(pipeline_cache),
            binaries: binaries.cloned(),
            binary_key,
            info,
            shader_hash,
            state: Mutex::new(BuildState { spv_module, kept_spirv, uses_cooperative_matrix }),
            descriptor_set_layout,
            uses_push_descriptor,
            uses_descriptor_buffer,
            bindless: bindless_shared,
            descriptor_allocator: Mutex::new(None),
            pipeline_layout,
            descriptor_update_template,
            pipeline: OnceLock::new(),
            pipeline_statistics: pipeline_statistics.cloned(),
            build_claimed: AtomicBool::new(false),
            build_notify: shader_notify.cloned(),
            build_notified: AtomicBool::new(false),
            build_condvar: Condvar::new(),
            build_mutex: Mutex::new(()),
            is_built: AtomicBool::new(false),
        });
        let mut job = ShaderJobHandle::default();
        if let Some(jobs) = &build_queue.jobs {
            let mut build_job = ShaderJob {
                priority: ShaderJobPriority::Soon,
                cpu_bytes: build_queue.cpu_bytes,
                driver_bytes: build_queue.driver_bytes,
                ..Default::default()
            };
            let shared = Arc::clone(&shared);
            if let Some(emit) = emit {
                // The SPIR-V is emitted first, in the job's CPU stage (shader cache v2)
                build_job.cpu = Some(Box::new(move |_| {
                    let emitted = {
                        let mut state = shared.state();
                        let BuildState { kept_spirv, uses_cooperative_matrix, .. } = &mut *state;
                        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            emit(kept_spirv, uses_cooperative_matrix)
                        }))
                        .unwrap_or_else(|_| Err(runtime_error!("unknown exception")))
                        .map(|module| state.spv_module = module)
                    };
                    // A pipeline that fails here is built without a VkPipeline: its dispatches are
                    // skipped, as for one the driver rejects
                    if let Err(error) = emitted {
                        log_error!(
                            "Compute pipeline compilation failed shader={:#016x}: {error}",
                            shared.shader_hash
                        );
                        shared.mark_built();
                        return Ok(None);
                    }
                    Ok(Some(Box::new(move || -> Result<(), ShaderError> {
                        shared.run_build();
                        Ok(())
                    })))
                }));
            } else {
                build_job.driver = Some(Box::new(move || {
                    shared.run_build();
                    Ok(())
                }));
            }
            job = jobs.submit(build_job, None);
        } else if !build_queue.owner_builds {
            shared.run_build();
        }
        let has_byte_addressed_r16 =
            shared.info.image_descriptors.iter().any(|desc| desc.is_byte_addressed);
        let back_spec = Arc::new(ComputeBackSpec {
            shared: Arc::clone(&shared),
            uniform_buffer_sizes,
            has_texel_buffers,
            has_byte_addressed_r16,
        });
        Ok(Self {
            shared,
            back_spec,
            num_descriptor_entries,
            written_images: Vec::new(),
            wait_logged: false,
            wait_timed_out: false,
            sampled_images: Vec::new(),
            uniform_buffer_sizes,
            descriptor_buffer_layout,
            allocator_update_after_bind,
            last_bindless_rows: Vec::new(),
            last_bindless_bda: 0,
            last_bindless_generation: 0,
            jobs: build_queue.jobs.clone(),
            job,
        })
    }

    /// `ComputePipeline::CanUnlend` (`vk_compute_pipeline.h:112`): true when built, non-failed,
    /// and without texel buffers or packed byte-addressed R16 shadow images.
    #[must_use]
    pub fn can_unlend(&self) -> bool {
        self.is_built()
            && self.is_bound()
            && !self.back_spec.has_texel_buffers
            && !self.back_spec.has_byte_addressed_r16
    }

    /// Immutable back-half descriptor for `GPUBack::configure_back`.
    #[must_use]
    pub fn back_spec(&self) -> Arc<ComputeBackSpec> {
        Arc::clone(&self.back_spec)
    }

    #[must_use]
    pub fn has_storage_images(&self) -> bool {
        !self.shared.info.image_descriptors.is_empty()
    }

    #[must_use]
    pub fn has_written_storage_buffers(&self) -> bool {
        self.shared.info.storage_buffers_descriptors.iter().any(|desc| desc.is_written)
    }

    #[must_use]
    pub fn is_bound(&self) -> bool {
        self.shared.pipeline.get().is_some_and(vkw::Pipeline::is_some)
    }

    #[must_use]
    pub fn shader_hash(&self) -> u64 {
        self.shared.shader_hash
    }

    #[must_use]
    pub fn shader_info(&self) -> &Info {
        &self.shared.info
    }

    /// Whether the driver build has finished (or failed: then `is_bound` is false), so
    /// `kept_spirv` is no longer written
    #[must_use]
    pub fn is_built(&self) -> bool {
        self.shared.is_built.load(Ordering::Acquire)
    }

    /// Raises its build to NeedNow and waits up to `timeout` for it.
    /// Returns true when the pipeline is built.
    pub fn wait_built(&self, timeout: Duration) -> bool {
        if let Some(jobs) = &self.jobs {
            jobs.promote(&self.job, ShaderJobPriority::NeedNow);
        }
        let lock = self.shared.build_mutex.lock().unwrap_or_else(PoisonError::into_inner);
        drop(
            self.shared
                .build_condvar
                .wait_timeout_while(lock, timeout, |()| !self.is_built())
                .unwrap_or_else(PoisonError::into_inner),
        );
        self.is_built()
    }

    /// The SPIR-V the pipeline was built from; read it only once `is_built`.
    #[must_use]
    pub fn kept_spirv(&self) -> Vec<u8> {
        self.shared.state().kept_spirv.clone()
    }

    /// True the first time it is called, so a dispatch's wait for this build is logged once
    pub fn first_wait_for_build(&mut self) -> bool {
        !std::mem::replace(&mut self.wait_logged, true)
    }

    /// True once a capped bounded wait already timed out for this compute pipeline.
    #[must_use]
    pub const fn wait_timed_out(&self) -> bool {
        self.wait_timed_out
    }

    /// Marks that a capped bounded wait timed out for this compute pipeline.
    pub const fn mark_wait_timed_out(&mut self) {
        self.wait_timed_out = true;
    }

    /// Storage images written by the last configured dispatch
    #[must_use]
    pub fn written_images(&self) -> &[ImageViewId] {
        &self.written_images
    }

    /// The textures sampled by the last configured dispatch, kept for one with a deferred bind.
    #[must_use]
    pub fn sampled_images(&self) -> &[SampledImage] {
        &self.sampled_images
    }

    /// Advances the frame window of NX2EMU_UPSCALER_TRACE, which is left out
    pub const fn tick_upscaler_trace() {}

    /// Whether no build of this pipeline is left queued on a worker thread, which holds it
    #[must_use]
    pub fn is_build_task_done(&self) -> bool {
        self.jobs.is_none() || self.job.ready()
    }

    /// Builds it on this thread, for a pipeline made with `PipelineBuildQueue::owner_builds`
    pub fn build(&self) {
        self.shared.run_build();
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
        pipelines: &mut PipelineCache,
        shadow: &mut Option<ByteAddressedShadow>,
        deferred_bind: Option<&mut Option<BindCommand>>,
    ) -> ConfigureResult {
        let null_buffer_address = buffer_cache_runtime.null_buffer_address_ro();
        let mut context = ConfigureContext {
            scheduler,
            state_tracker,
            buffer_cache: Some(buffer_cache),
            buffer_cache_runtime: Some(buffer_cache_runtime),
            null_buffer_address,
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
        };
        // Nobody catches the exceptions that C++ throws from here.
        self.configure_impl(&mut context, pipelines, shadow, deferred_bind)
            .unwrap_or_else(|error| panic!("{error}"))
    }

    /// `ComputePipeline::ConfigureRender` (`vk_compute_pipeline.cpp:975-1044`): runs on
    /// `GPURender` with zero mutable references to `GPUBack`'s `BufferCache`.
    pub fn configure_render(
        &mut self,
        context: &mut ConfigureContext<'_, '_>,
        mut render_uniforms: Option<&mut RenderUniformResolver>,
        device_memory: &MaxwellDeviceMemoryManager,
        half: &mut ComputeBackHalf,
        linked_tsc: bool,
        deferred_bind: Option<&mut Option<BindCommand>>,
    ) -> ConfigureResult {
        let shared = Arc::clone(&self.shared);
        let info = &shared.info;
        context.texture_cache.synchronize_descriptors(
            context.channel.maxwell3d,
            context.channel.kepler_compute,
            true,
        );
        let mut views: Vec<ImageViewInOut> = Vec::with_capacity(half.handles.len());
        let mut samplers: Vec<SamplerId> = Vec::new();
        let mut handle_it = half.handles.iter().copied();
        for desc in &info.texture_descriptors {
            let table = desc.count > 1 && desc.handle_program != !0;
            let mut last_sampler_index: Option<u32> = None;
            let mut sampler = SamplerId::default();
            for index in 0..desc.count {
                let raw = handle_it.next().unwrap_or(0);
                let pair = if !table && handle_is_storage_pointer(info, desc, index) {
                    NULL_TEXTURE_HANDLE
                } else {
                    texture_pair(raw, linked_tsc)
                };
                views.push(ImageViewInOut {
                    index: pair.0,
                    blacklist: false,
                    id: ImageViewId::default(),
                });
                if !table || last_sampler_index != Some(pair.1) {
                    sampler = textures!(context, get_sampler_id(pair.1, true));
                    last_sampler_index = Some(pair.1);
                }
                samplers.push(sampler);
            }
        }
        for desc in &info.image_descriptors {
            for _ in 0..desc.count {
                let raw = handle_it.next().unwrap_or(0);
                views.push(ImageViewInOut {
                    index: texture_pair(raw, linked_tsc).0,
                    blacklist: desc.is_written,
                    id: ImageViewId::default(),
                });
            }
        }
        textures!(context, fill_compute_image_views(&mut views));
        if deferred_bind.is_some() {
            self.sampled_images.clear();
            self.sampled_images.extend(views[..samplers.len()].iter().zip(&samplers).map(
                |(view, sampler)| SampledImage { tic: view.index, id: view.id, sampler: *sampler },
            ));
        }
        self.written_images.clear();
        let mut image_index = samplers.len();
        for desc in &info.image_descriptors {
            for _ in 0..desc.count {
                if desc.is_written {
                    self.written_images.push(views[image_index].id);
                }
                image_index += 1;
            }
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
                shared.uses_descriptor_buffer,
                shared.bindless.is_some(),
                device_memory,
            );
        }
        if shared.bindless.is_some() {
            context
                .guest_descriptor_queue
                .acquire_bindless_bda(context.scheduler, self.num_descriptor_entries);
        } else {
            context.guest_descriptor_queue.acquire_descriptor_buffer(
                context.scheduler,
                self.num_descriptor_entries,
                shared.uses_descriptor_buffer,
            );
        }
        context.guest_descriptor_queue.add_entries(&half.entries);
        context.scheduler.play_collected_arena(&half.commands, half.stamp, 0);
        if !half.stream_uniforms.is_empty()
            && context.scheduler.current_tick() != uniform_resolve_tick
            && let Some(resolver) = render_uniforms.as_deref_mut()
        {
            resolver.extend_tick(uniform_resolve_tick);
        }
        self.finish_configure(context, &views, &samplers, None, None, deferred_bind)
    }

    fn configure_impl(
        &mut self,
        context: &mut ConfigureContext<'_, '_>,
        pipelines: &mut PipelineCache,
        shadow: &mut Option<ByteAddressedShadow>,
        deferred_bind: Option<&mut Option<BindCommand>>,
    ) -> ShaderResult<ConfigureResult> {
        let shared = Arc::clone(&self.shared);
        let info = &shared.info;
        *shadow = None;
        let gpu_memory = context.gpu_memory();
        if shared.bindless.is_some() {
            context
                .guest_descriptor_queue
                .acquire_bindless_bda(context.scheduler, self.num_descriptor_entries);
        } else {
            context.guest_descriptor_queue.acquire_descriptor_buffer(
                context.scheduler,
                self.num_descriptor_entries,
                shared.uses_descriptor_buffer,
            );
        }

        context.buffer_cache().set_compute_uniform_buffer_state(
            info.constant_buffer_mask,
            &self.uniform_buffer_sizes,
        );
        buffers!(context, unbind_compute_storage_buffers());
        for (ssbo_index, desc) in info.storage_buffers_descriptors.iter().enumerate() {
            debug_assert!(desc.count == 1);
            buffers!(
                context,
                bind_compute_storage_buffer(
                    gpu_memory,
                    ssbo_index,
                    desc.cbuf_index,
                    desc.cbuf_offset,
                    desc.is_written,
                    desc.indirect_offset,
                    &desc.write_extent,
                    desc.is_bindless_cbuf,
                )
            );
        }

        context.texture_cache.synchronize_descriptors(
            context.channel.maxwell3d,
            context.channel.kepler_compute,
            true,
        );

        let mut views: Vec<ImageViewInOut> = Vec::new();
        let mut samplers: Vec<SamplerId> = Vec::new();

        let storage_alignment = shared.device.get_storage_buffer_alignment();
        macro_rules! reader {
            () => {
                HandleReader {
                    info,
                    kepler_compute: &*context.channel.kepler_compute,
                    gpu_memory,
                    buffer_cache: RefCell::new(
                        context
                            .buffer_cache
                            .as_deref_mut()
                            .expect("buffer_cache required outside ConfigureRender"),
                    ),
                    storage_alignment,
                }
            };
        }
        macro_rules! get_sampler_id {
            ($index:expr) => {
                textures!(context, get_sampler_id($index, true))
            };
        }
        let image =
            |index, blacklist| ImageViewInOut { index, blacklist, id: ImageViewId::default() };
        {
            let reader = reader!();
            for desc in &info.texture_buffer_descriptors {
                views.extend(
                    (0..desc.count).map(|index| image(reader.read_handle(desc, index).0, false)),
                );
            }
            for desc in &info.image_buffer_descriptors {
                views.extend(
                    (0..desc.count).map(|index| image(reader.read_handle(desc, index).0, false)),
                );
            }
        }
        for desc in &info.texture_descriptors {
            if desc.count > 1 && desc.handle_program != !0 {
                // A table of handles the shader indexes, read in one go; elements repeating a
                // sampler share its lookup.
                let handles = reader!().read_handles(desc);
                let mut last_sampler_index: Option<u32> = None;
                let mut sampler = SamplerId::default();
                for (tic, tsc) in handles {
                    views.push(image(tic, false));
                    if last_sampler_index != Some(tsc) {
                        sampler = get_sampler_id!(tsc);
                        last_sampler_index = Some(tsc);
                    }
                    samplers.push(sampler);
                }
                continue;
            }
            for index in 0..desc.count {
                let handle = if handle_is_storage_pointer(info, desc, index) {
                    NULL_TEXTURE_HANDLE
                } else {
                    reader!().read_handle(desc, index)
                };
                views.push(image(handle.0, false));
                samplers.push(get_sampler_id!(handle.1));
            }
        }
        {
            let reader = reader!();
            for desc in &info.image_descriptors {
                views.extend(
                    (0..desc.count)
                        .map(|index| image(reader.read_handle(desc, index).0, desc.is_written)),
                );
            }
        }
        textures!(context, fill_compute_image_views(&mut views));

        let num_buffers = (num_descriptors(&info.texture_buffer_descriptors)
            + num_descriptors(&info.image_buffer_descriptors)) as usize;
        let num_textures = num_descriptors(&info.texture_descriptors) as usize;
        if deferred_bind.is_some() {
            self.sampled_images.clear();
            self.sampled_images.extend(
                views[num_buffers..num_buffers + num_textures].iter().zip(&samplers).map(
                    |(view, sampler)| SampledImage {
                        tic: view.index,
                        id: view.id,
                        sampler: *sampler,
                    },
                ),
            );
        }

        let first_image = num_buffers + num_textures;
        let is_native_mode = context.channel.kepler_compute.is_native_mode();
        let mut shadow_index = None;
        let mut image_index = first_image;
        self.written_images.clear();
        for desc in &info.image_descriptors {
            for _ in 0..desc.count {
                let index = image_index;
                image_index += 1;
                if desc.is_written {
                    self.written_images.push(views[index].id);
                }
                let view = context.texture_cache.get_image_view(views[index].id);
                if !desc.is_byte_addressed || view.format != PixelFormat::R16_FLOAT {
                    continue;
                }
                if shadow_index.is_some()
                    || !is_native_mode
                    || context.channel.kepler_compute.get_indirect_compute_address().is_some()
                    || desc.count != 1
                    || desc.is_read
                    || !desc.is_written
                    || desc.type_ != TextureType::Color2D
                    || desc.format != ImageFormat::R32_UINT
                    || info.uses_global_memory
                {
                    return Err(runtime_error!(
                        "Unsupported packed R16 surface dispatch or unbounded global access"
                    ));
                }
                shadow_index = Some(index);
            }
        }
        if let Some(shadow_index) = shadow_index {
            *shadow = Some(self.make_shadow(context, info, &views, first_image, shadow_index)?);
        }

        context.buffer_cache().unbind_compute_texture_buffers();
        let mut index = 0;
        let mut add_buffer = |count: u32, format: Option<PixelFormat>, is_written, is_image| {
            for _ in 0..count {
                let image_view = context.texture_cache.get_image_view(views[index].id);
                let (gpu_addr, buffer_size, img_format) =
                    (image_view.gpu_addr, image_view.buffer_size(), image_view.format);
                context.buffer_cache().bind_compute_texture_buffer(
                    gpu_memory,
                    index,
                    gpu_addr,
                    buffer_size,
                    format.unwrap_or(img_format),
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

        // Decided before the bindings below mark the outputs GPU-written.
        if !self.is_built() && is_native_mode {
            let images_hold_shader_writes = self
                .written_images
                .iter()
                .all(|&id| context.texture_cache.storage_view_holds_shader_writes(id));
            let outputs_hold_data =
                images_hold_shader_writes && context.buffer_cache().compute_writes_hold_gpu_data();
            if pipelines.skip_unbuilt_dispatch(self, outputs_hold_data) {
                return Ok(ConfigureResult::Skipped);
            }
        }

        buffers!(context, update_compute_buffers(gpu_memory));
        buffers!(context, bind_host_compute_buffers(gpu_memory));
        if context.buffer_cache().any_buffer_uploaded {
            buffer_runtime!(context).post_copy_barrier();
            context.buffer_cache().any_buffer_uploaded = false;
        }

        if context.guest_descriptor_queue.has_rejected_texel_buffer() {
            return Ok(ConfigureResult::Failed);
        }

        // The dispatch records its bindings now, so the views it binds are stamped for this tick; a
        // batch a later call abandons releases them when the queue is next acquired.
        let now = context.buffer_cache_runtime().arena().now();
        context.guest_descriptor_queue.restamp_texel_views(now);
        Ok(self.finish_configure(
            context,
            &views,
            &samplers,
            shadow.as_ref(),
            shadow_index,
            deferred_bind,
        ))
    }

    /// The part of `Configure` for a packed R16 surface
    fn make_shadow(
        &self,
        context: &mut ConfigureContext<'_, '_>,
        info: &Info,
        views: &[ImageViewInOut],
        first_image: usize,
        shadow_index: usize,
    ) -> ShaderResult<ByteAddressedShadow> {
        let qmd = &context.channel.kepler_compute.launch_description;
        let grid = [qmd.grid_dim_x(), qmd.grid_dim_y(), qmd.grid_dim_z()];
        let max_dim = self.shared.device.get_max_compute_work_group_count();
        if grid.iter().zip(max_dim).any(|(&dim, max)| dim == 0 || dim > max) {
            return Err(runtime_error!("Invalid packed R16 surface dispatch dimensions"));
        }
        let gpu_memory = context.gpu_memory();
        let texture_cache = &mut *context.texture_cache;
        {
            let slot_images = &texture_cache.slot_images;
            let target_view = texture_cache.get_image_view(views[shadow_index].id);
            let Some(target) = target_view.backing_image(slot_images) else {
                return Err(runtime_error!("Unknown packed R16 surface backing"));
            };
            let target_ranges = byte_addressed_mapped_ranges(
                gpu_memory,
                target.gpu_addr,
                u64::from(target.guest_size_bytes),
            )?;
            for (i, peer) in views.iter().enumerate() {
                if i == shadow_index {
                    continue;
                }
                let view = texture_cache.get_image_view(peer.id);
                if view.is_buffer() {
                    continue;
                }
                let Some(image) = view.backing_image(slot_images) else {
                    return Err(runtime_error!(
                        "Unknown packed R16 surface peer image at binding {i}"
                    ));
                };
                for a in &target_ranges {
                    for b in byte_addressed_mapped_ranges(
                        gpu_memory,
                        image.gpu_addr,
                        u64::from(image.guest_size_bytes),
                    )? {
                        if a.overlaps(&b) {
                            return Err(runtime_error!(
                                "Aliased packed R16 surface peer image at binding {i}"
                            ));
                        }
                    }
                }
            }
        }
        let mut image_index = first_image;
        for desc in &info.image_descriptors {
            for _ in 0..desc.count {
                if image_index != shadow_index {
                    let _ = texture_cache.get_image_view_mut(views[image_index].id).storage_view(
                        desc.type_,
                        desc.format,
                        desc.is_byte_addressed,
                        desc.read_format,
                    );
                }
                image_index += 1;
            }
        }
        Ok(context.texture_cache_runtime.create_byte_addressed_shadow(
            context.memory_allocator,
            &texture_cache.slot_images,
            texture_cache.get_image_view(views[shadow_index].id),
        ))
    }

    /// Configure's tail, once the buffer entries are queued: image descriptors, descriptor
    /// memory and the binding.
    fn finish_configure(
        &mut self,
        context: &mut ConfigureContext<'_, '_>,
        views: &[ImageViewInOut],
        samplers: &[SamplerId],
        shadow: Option<&ByteAddressedShadow>,
        shadow_index: Option<usize>,
        deferred_bind: Option<&mut Option<BindCommand>>,
    ) -> ConfigureResult {
        let shared = &self.shared;
        let info = &shared.info;
        let texture_cache = &mut *context.texture_cache;
        let mut rescaling = RescalingPushConstant::default();
        let mut samplers_it = samplers;
        let mut views_it = views;
        if let Some(shadow) = shadow {
            let mut sampled_info = info.clone();
            sampled_info.image_descriptors.clear();
            if shared.bindless.is_some() {
                let registry =
                    Arc::clone(context.bindless_heap.as_ref().expect("bindless heap").registry());
                push_image_descriptors_bindless(
                    texture_cache,
                    context.scheduler,
                    &registry,
                    context.guest_descriptor_queue,
                    &sampled_info,
                    &mut rescaling,
                    &mut samplers_it,
                    &mut views_it,
                    None,
                );
                for desc in &info.image_descriptors {
                    let mut is_rescaled = false;
                    for _ in 0..desc.count {
                        let view_index = views.len() - views_it.len();
                        let id = views_it[0].id;
                        views_it = &views_it[1..];
                        let storage = if Some(view_index) == shadow_index {
                            shadow.view
                        } else {
                            texture_cache.get_image_view_mut(id).storage_view(
                                desc.type_,
                                desc.format,
                                desc.is_byte_addressed,
                                desc.read_format,
                            )
                        };
                        let slot =
                            registry.get_or_register_storage_image(context.scheduler, storage);
                        context.guest_descriptor_queue.add_bindless_row([slot, 0, 0, 0], storage);
                        is_rescaled |=
                            texture_cache.is_rescaling_view(texture_cache.get_image_view(id));
                    }
                    rescaling.push_image(is_rescaled);
                }
            } else {
                push_image_descriptors(
                    texture_cache,
                    context.guest_descriptor_queue,
                    &sampled_info,
                    &mut rescaling,
                    &mut samplers_it,
                    &mut views_it,
                    None,
                );
                for desc in &info.image_descriptors {
                    let mut is_rescaled = false;
                    for _ in 0..desc.count {
                        let view_index = views.len() - views_it.len();
                        let id = views_it[0].id;
                        views_it = &views_it[1..];
                        let storage = if Some(view_index) == shadow_index {
                            shadow.view
                        } else {
                            texture_cache.get_image_view_mut(id).storage_view(
                                desc.type_,
                                desc.format,
                                desc.is_byte_addressed,
                                desc.read_format,
                            )
                        };
                        context.guest_descriptor_queue.add_image(storage);
                        is_rescaled |=
                            texture_cache.is_rescaling_view(texture_cache.get_image_view(id));
                    }
                    rescaling.push_image(is_rescaled);
                }
            }
        } else if shared.bindless.is_some() {
            let registry =
                Arc::clone(context.bindless_heap.as_ref().expect("bindless heap").registry());
            push_image_descriptors_bindless(
                texture_cache,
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
                texture_cache,
                context.guest_descriptor_queue,
                info,
                &mut rescaling,
                &mut samplers_it,
                &mut views_it,
                None,
            );
        }

        let update_count = context.guest_descriptor_queue.update_count();
        if update_count != self.num_descriptor_entries {
            log_critical!(
                "Compute descriptor count mismatch: expected {}, got {update_count}",
                self.num_descriptor_entries
            );
            return ConfigureResult::Failed;
        }

        if !self.is_built() {
            // Wait for the pipeline to be built
            let (shared, jobs, job) = (Arc::clone(shared), self.jobs.clone(), self.job.clone());
            context.scheduler.record(move |_cmdbuf| {
                let begin = Instant::now();
                if let Some(jobs) = &jobs {
                    // Raised to NeedNow, and built here unless a driver worker builds it already
                    jobs.run_or_wait(&job);
                    if job.status() == ShaderJobStatus::Cancelled {
                        return; // The scheduler shut down
                    }
                } else {
                    shared.run_build();
                }
                {
                    let lock = shared.build_mutex.lock().unwrap_or_else(PoisonError::into_inner);
                    drop(
                        shared
                            .build_condvar
                            .wait_while(lock, |()| !shared.is_built.load(Ordering::Relaxed))
                            .unwrap_or_else(PoisonError::into_inner),
                    );
                }
                // Every GPU channel waits with the dispatch, so long waits are freezes.
                let waited = begin.elapsed();
                if waited > Duration::from_millis(50) {
                    log_info!(
                        "Compute dispatch waited {:.1} ms for pipeline {:016x}",
                        waited.as_secs_f64() * 1e3,
                        shared.shader_hash
                    );
                }
            });
        }

        let descriptor_data = DescriptorData(context.guest_descriptor_queue.update_data());
        let mut descriptor_buffer_offset = 0;
        let mut descriptor_buffer_chunk = 0;
        let mut bindless_bda = 0;
        if shared.bindless.is_some() && self.num_descriptor_entries != 0 {
            // SAFETY: `update_count == num_descriptor_entries` was checked above.
            let entries = unsafe {
                std::slice::from_raw_parts(descriptor_data.get(), self.num_descriptor_entries)
            };
            let heap = context.bindless_heap.as_deref_mut().expect("bindless heap");
            let draw_args = heap.draw_args();
            let reuse = self.last_bindless_generation == draw_args.current_generation()
                && self.last_bindless_rows.len() == self.num_descriptor_entries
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
                    log_debug!("Failed to reserve bindless draw-args memory, skipping dispatch");
                    return ConfigureResult::Failed;
                };
                bindless_bda = bda;
                self.last_bindless_bda = bda;
                self.last_bindless_generation = generation;
                self.last_bindless_rows.clear();
                self.last_bindless_rows.reserve(self.num_descriptor_entries);
                for entry in entries {
                    // SAFETY: all entries in bindless mode are `BindlessEntry`.
                    self.last_bindless_rows.push(unsafe { entry.bindless.row });
                }
            }
        } else if shared.uses_descriptor_buffer {
            let alloc = context.descriptor_buffer_ring.allocate(
                context.memory_allocator,
                context.scheduler,
                context.state_tracker,
                self.descriptor_buffer_layout.size,
            );
            if alloc.host.is_null() {
                log_debug!("Failed to reserve descriptor memory, skipping dispatch");
                return ConfigureResult::Failed;
            }
            // SAFETY: the queue has as many entries as the pipeline has descriptors, compared above, and the ring gave the
            // layout's size.
            unsafe {
                write_descriptor_buffer(
                    &shared.device,
                    &self.descriptor_buffer_layout,
                    descriptor_data.get(),
                    alloc.host,
                );
            }
            descriptor_buffer_offset = alloc.offset;
            descriptor_buffer_chunk = alloc.chunk;
        }

        let bind_descriptor_buffer = shared.uses_descriptor_buffer
            && (deferred_bind.is_some()
                || context.scheduler.update_descriptor_buffer_chunk(descriptor_buffer_chunk));
        let binding_info = bind_descriptor_buffer.then(|| {
            BindingInfo(context.descriptor_buffer_ring.binding_info(descriptor_buffer_chunk))
        });

        if shadow.is_some() {
            let mut image_index = (num_descriptors(&info.texture_buffer_descriptors)
                + num_descriptors(&info.image_buffer_descriptors)
                + num_descriptors(&info.texture_descriptors))
                as usize;
            for desc in &info.image_descriptors {
                for _ in 0..desc.count {
                    if desc.is_written {
                        texture_cache.mark_storage_write(views[image_index].id);
                    }
                    image_index += 1;
                }
            }
        }

        if let Some(update_after_bind) = self.allocator_update_after_bind {
            let mut allocator =
                shared.descriptor_allocator.lock().unwrap_or_else(PoisonError::into_inner);
            if allocator.is_none() {
                *allocator = Some(context.descriptor_pool.allocator_info(
                    &shared.device,
                    context.scheduler,
                    shared.descriptor_set_layout,
                    info,
                    update_after_bind,
                ));
            }
        }

        let is_rescaling =
            !info.texture_descriptors.is_empty() || !info.image_descriptors.is_empty();
        let (bindless_bind_set, bindless_push_bda) = if shared.bindless.is_some() {
            if deferred_bind.is_some() {
                // Deferred binds run later after intervening passes may have disturbed state.
                context.scheduler.invalidate_bindless();
                (true, bindless_bda != 0)
            } else {
                let res = context.scheduler.update_bindless_compute(bindless_bda);
                if !self.is_built() {
                    context.scheduler.invalidate_bindless();
                }
                res
            }
        } else {
            (false, false)
        };
        let shared = Arc::clone(shared);
        let rescaling_data = *rescaling.data();
        let bind = move |cmdbuf: CommandBuffer| {
            // The whole wrapper, which may go to another thread
            let descriptor_data = descriptor_data;
            if let Some(binding_info) = &binding_info {
                cmdbuf.bind_descriptor_buffers_ext(&[binding_info.0]);
            }
            let pipeline = shared.handle();
            if pipeline == vk::Pipeline::null() {
                return;
            }
            cmdbuf.bind_pipeline(vk::PipelineBindPoint::COMPUTE, pipeline);
            if let Some(bindless) = &shared.bindless {
                let layout = shared.pipeline_layout;
                let push_stages = bindless.push_stages();
                if bindless_bind_set {
                    bindless.bind_compute(cmdbuf);
                }
                if is_rescaling {
                    push_constants_at(
                        cmdbuf,
                        layout,
                        push_stages,
                        RESCALING_LAYOUT_WORDS_OFFSET,
                        &rescaling_data,
                    );
                }
                if bindless_push_bda {
                    push_constants_at(
                        cmdbuf,
                        layout,
                        push_stages,
                        BINDLESS_DRAW_TABLE_BDA_OFFSET,
                        &bindless_bda,
                    );
                }
                return;
            }
            if shared.descriptor_set_layout == vk::DescriptorSetLayout::null() {
                return;
            }
            let layout = shared.pipeline_layout;
            if is_rescaling {
                push_constants_at(
                    cmdbuf,
                    layout,
                    vk::ShaderStageFlags::COMPUTE,
                    RESCALING_LAYOUT_WORDS_OFFSET,
                    &rescaling_data,
                );
            }
            if shared.uses_descriptor_buffer {
                cmdbuf.set_descriptor_buffer_offsets_ext(
                    vk::PipelineBindPoint::COMPUTE,
                    layout,
                    0,
                    &[0],
                    &[descriptor_buffer_offset],
                );
            } else if shared.uses_push_descriptor {
                // SAFETY: the queue has an entry for each descriptor of the template.
                unsafe {
                    cmdbuf.push_descriptor_set_with_template_khr(
                        *shared.descriptor_update_template,
                        layout,
                        0,
                        descriptor_data.get().cast(),
                    );
                }
            } else {
                let descriptor_set = shared
                    .descriptor_allocator
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .as_mut()
                    .expect("the allocator made before the bind was recorded")
                    .commit();
                // SAFETY: the queue has an entry for each descriptor of the template.
                unsafe {
                    shared.device.get_logical().update_descriptor_set(
                        descriptor_set,
                        *shared.descriptor_update_template,
                        descriptor_data.get().cast(),
                    );
                }
                cmdbuf.bind_descriptor_sets(
                    vk::PipelineBindPoint::COMPUTE,
                    layout,
                    0,
                    &[descriptor_set],
                    &[],
                );
            }
        };
        match deferred_bind {
            Some(deferred_bind) => *deferred_bind = Some(Box::new(bind)),
            None => context.scheduler.record(move |cmdbuf| bind(cmdbuf)),
        }
        ConfigureResult::Ready
    }
}

impl Drop for ComputePipeline {
    fn drop(&mut self) {
        if let Some(jobs) = &self.jobs {
            // Nothing needs a pipeline that goes: a build still queued is dropped.
            jobs.cancel(&self.job);
            self.job.wait();
        }
        // A dropped build never ran, and never counted itself as done.
        self.shared.notify_built();
    }
}
