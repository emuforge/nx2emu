//! `video_core/renderer_vulkan/vk_rasterizer` (.h and.cpp) (upstream reference), with the small headers that only it uses:
//! `submission_policy.h`, `framebuffer_clear_layers.h`, `mesh_fallback.h`, `vertex_input_cache.h` and `inline_write_pieces.h`.
//!
//! `RasterizerVulkan` owns the scheduler, the pools, the runtimes and the caches as fields. What a C++ class reaches through
//! a stored reference is an argument here, in the order of its constructor: the macros below write those lists once.
//! A channel's engines are not kept between commands, so each command gets them as a [`ChannelInfo`].
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-FileCopyrightText: Copyright 2026 Lichii Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-License-Identifier: GPL-2.0-or-later

use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex, PoisonError};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use ash::vk;
use nx2_gpu::engines::draw_manager;
use nx2_gpu::engines::kepler_compute::{DescriptorTable, KeplerCompute, LaunchParams};
use nx2_gpu::engines::maxwell_3d::regs::{self as maxwell, Regs};
use nx2_gpu::engines::maxwell_3d::{
    MAX_CONST_BUFFERS, MAX_SHADER_STAGE, Maxwell3D, NUM_REGS, NUM_RENDER_TARGETS,
    NUM_VERTEX_ARRAYS, NUM_VERTEX_ATTRIBUTES, NUM_VIEWPORTS,
};
use nx2_gpu::memory_manager::CachedWrites;
use nx2_gpu::nx2_render_follower::{self, Entry, Kind, Sender, WakeSignal};
use nx2_gpu::nx2_render_view;
use nx2_gpu::{EngineState, SparseRegions};

use crate::buffer_cache::buffer_cache_base::Binding;
use crate::buffer_cache::buffer_cache_base::BufferCache;
use crate::buffer_cache::buffer_cache_base::{
    Nx2ListRead, Nx2UnlentListCopy, Nx2UnlentReadDownload, ObtainBufferOperation,
    ObtainBufferSynchronize, SharedListPages,
};
use crate::buffer_cache::command_arena::CommandArena;
use crate::buffer_cache::compute_write_grid::ComputeLaunch;
use crate::buffer_cache::device_memory_manager::MaxwellDeviceMemoryManager;
use crate::buffer_cache::indirect_buffer::obtain_indirect_buffer;
use crate::buffer_cache::nx2::{
    G_NX2_HAS_COMMAND_LIST_PAGES, nx2_gpu_written_generation, nx2_is_command_list_page,
    nx2_may_be_gpu_written,
};
use crate::buffer_cache::nx2_fast_draw::{self, DeviceSpans, Reason};
use crate::buffer_cache::nx2_list_indirect::placeholder_word;
use crate::buffer_cache::nx2_owed_words::{OwedReader, land_owed_word};
use crate::cache_types::{CacheType, DAddr, DEVICE_PAGEBITS, DEVICE_PAGESIZE, GPUVAddr};
use crate::common::alignment::u64::{align_down, align_up};
use crate::common::settings;
use crate::dirty_flags::{self as common_dirty, Flags};
use crate::fermi_2d as fermi;
use crate::framebuffer_config::FramebufferConfig;
use crate::maxwell_dma as dma;
use crate::memory_manager::MemoryManager;
use crate::page_filter::PageFilter;
use crate::query_cache::types::{ComparisonMode, QueryPropertiesFlags, QueryType};
use crate::rasterizer_interface::{
    Gpu, GpuWrittenList, LoadCallbackStage, Operation, OperationList, RasterizerDownloadArea,
};
use crate::renderer_vulkan::FastHashMap;
use crate::renderer_vulkan::blit_image::BlitImageHelper;
use crate::renderer_vulkan::fixed_pipeline_state::FixedPipelineState;
use crate::renderer_vulkan::nx2_list_slots::ListSlotHolds;
use crate::renderer_vulkan::vk_bindless::BindlessHeap;
use crate::renderer_vulkan::vk_buffer_cache::{BufferCacheRuntime, RenderUniformResolver};
use crate::renderer_vulkan::vk_compute_pipeline::{
    BindCommand, ComputeBackHalf, ComputePipeline, ConfigureResult,
};
use crate::renderer_vulkan::vk_depth_stencil_download::is_d24s8_dma_layout;
use crate::renderer_vulkan::vk_descriptor_pool::DescriptorPool;
use crate::renderer_vulkan::vk_fence_manager::FenceManager;
use crate::renderer_vulkan::vk_frame_dump::{BufferData, FrameDump, Picture};
use crate::renderer_vulkan::vk_graphics_pipeline::{
    DeltaBlocker, GraphicsBackHalf, GraphicsPipeline, MeshEmulationChunk, MeshEmulationChunks,
};
use crate::renderer_vulkan::vk_pipeline_cache::PipelineCache;
use crate::renderer_vulkan::vk_query_cache::{QueryCache, QueryCacheRuntime, QueryContext};
use crate::renderer_vulkan::vk_render_pass_cache::RenderPassCache;
use crate::renderer_vulkan::vk_scheduler::Scheduler;
use crate::renderer_vulkan::vk_staging_buffer_pool::{StagingBufferPool, StagingBufferRef};
use crate::renderer_vulkan::vk_state_tracker::{Dirty, StateTracker};
use crate::renderer_vulkan::vk_texture_cache::{ByteAddressedShadow, TextureCacheRuntime};
use crate::renderer_vulkan::vk_update_descriptor::{
    ComputePassDescriptorQueue, DescriptorBufferRing, GuestDescriptorQueue,
};
use crate::renderer_vulkan::{maxwell_to_vk, vk_buffer_cache, vk_texture_cache};
use crate::shader_environment::shader_info::{TextureType, spirv};
use crate::shader_environment::{ShaderError, ShaderResult};
use crate::surface;
use crate::texture_cache::attachmentless_render_area::scale_scissor_coordinate;
use crate::texture_cache::clear_targets::{clear_covers_target, render_area_covers_target};
use crate::texture_cache::image_view_base::ImageViewFlagBits;
use crate::texture_cache::texture_cache_base::{RasterizerFlush, TextureCache};
use crate::texture_cache::types::{
    Extent3D, FramebufferId, ImageViewId, NULL_IMAGE_ID, Offset2D, Region2D,
};
use crate::texture_cache::util as texture_util;
use crate::vulkan_common::vulkan_device::Device;
use crate::vulkan_common::vulkan_memory_allocator::{MemoryAllocator, MemoryUsage};
use crate::vulkan_common::vulkan_wrapper::{
    Buffer, CommandBuffer, PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER, log_error, log_info,
    log_warning,
};

/// `VideoCommon::ChannelInfo`: the engines and the address space of the channel that a command belongs to.
pub struct ChannelInfo<'a> {
    pub maxwell3d: &'a mut Maxwell3D,
    pub kepler_compute: &'a mut KeplerCompute,
    pub gpu_memory: &'a MemoryManager,
    /// The front end's side of the memory manager, for what `FlushCaching` takes out of it (`None` on `GPURender`).
    pub front: Option<&'a mut dyn EngineState>,
    /// The query cache, while a pipeline has the channel: what its texture runtime flushes with ([`CachesFlush`]).
    pub queries: Option<QueryFlush<'a>>,
}

/// List words landed while the texture cache or the pipeline cache was in use, for those two to be told of.
#[derive(Default)]
pub struct LandedWords {
    texture_cache: Vec<(DAddr, usize)>,
    pipeline_cache: Vec<(DAddr, usize)>,
}

/// The query cache with what only it reaches, for [`CachesFlush`].
pub struct QueryFlush<'a> {
    pub gpu: &'a Gpu,
    pub device_memory: &'a MaxwellDeviceMemoryManager,
    pub device: &'a Arc<Device>,
    pub query_cache: &'a mut QueryCache,
    pub query_cache_runtime: &'a mut QueryCacheRuntime,
    pub uncommitted_operations: &'a mut OperationList,
    pub landed_words: &'a mut LandedWords,
}

/// `RasterizerVulkan::FlushRegion` for a read of guest memory in the middle of the texture cache's work, which holds the
/// scheduler and the pools and lends them here. The texture cache never asks for its own images.
///
/// C++ first applies the collected writes of the guest's cores (`InvalidateGPUCache`), which the texture cache would have to
/// take. Here they stay pending until the next command, and no download writes over a pending one: see
/// `Gpu::for_each_pending_cpu_write`, `BufferCache::write_downloaded_memory` and `TextureCache::keep_pending_cpu_writes`.
pub struct CachesFlush<'a, 'q> {
    pub buffer_cache: &'a mut BufferCache,
    pub buffer_cache_runtime: &'a mut BufferCacheRuntime,
    pub guest_descriptor_queue: &'a mut GuestDescriptorQueue,
    pub queries: Option<&'a mut QueryFlush<'q>>,
}

impl CachesFlush<'_, '_> {
    fn download_buffers(
        &mut self,
        runtime: &mut vk_texture_cache::Runtime<'_>,
        addr: DAddr,
        size: usize,
    ) {
        self.buffer_cache.download_memory(
            &mut vk_buffer_cache::Runtime {
                this: &mut *self.buffer_cache_runtime,
                memory_allocator: runtime.memory_allocator,
                scheduler: Some(&mut *runtime.scheduler),
                state_tracker: Some(&mut *runtime.state_tracker),
                staging_pool: Some(&mut *runtime.staging_pool),
                guest_descriptor_queue: &mut *self.guest_descriptor_queue,
                compute_pass_descriptor_queue: Some(&mut *runtime.compute_pass_descriptor_queue),
                descriptor_pool: Some(&mut *runtime.descriptor_pool),
            },
            addr,
            size as u64,
        );
    }

    /// A reader that flushes first gets the GPU-written list words owed there (Nx2ListIndirect). The caches are told as by
    /// `RasterizerVulkan::invalidate_inline_data`, one that is in use by `RasterizerVulkan::note_cpu_writes`.
    fn land_owed_words(
        &mut self,
        runtime: &mut vk_texture_cache::Runtime<'_>,
        mut texture_cache: Option<&mut TextureCache>,
        addr: DAddr,
        size: usize,
    ) {
        let (slots, arena) = self.buffer_cache_runtime.nx2_slots_and_arena();
        let landed = slots.land_range(
            arena,
            &mut *runtime.scheduler,
            &mut *runtime.state_tracker,
            addr,
            size as u64,
            OwedReader::Flush,
        );
        for (address, value, real) in landed {
            let device_memory = self.buffer_cache.device_memory().clone();
            if !land_owed_word(&device_memory, address, value, real) {
                continue;
            }
            if let Some(texture_cache) = &mut texture_cache {
                if texture_cache.page_filter.any(address, 4) {
                    texture_cache.write_memory(runtime, address, 4);
                }
            } else if let Some(queries) = &mut self.queries {
                queries.landed_words.texture_cache.push((address, 4));
            }
            self.buffer_cache.claim_cpu_writes(&[(address, 4)]);
            self.buffer_cache.write_memory(
                &mut vk_buffer_cache::Runtime {
                    this: &mut *self.buffer_cache_runtime,
                    memory_allocator: runtime.memory_allocator,
                    scheduler: Some(&mut *runtime.scheduler),
                    state_tracker: Some(&mut *runtime.state_tracker),
                    staging_pool: Some(&mut *runtime.staging_pool),
                    guest_descriptor_queue: &mut *self.guest_descriptor_queue,
                    compute_pass_descriptor_queue: Some(
                        &mut *runtime.compute_pass_descriptor_queue,
                    ),
                    descriptor_pool: Some(&mut *runtime.descriptor_pool),
                },
                address,
                4,
                true,
                true,
                false,
            );
            if let Some(queries) = &mut self.queries {
                queries.query_cache.invalidate_region(queries.query_cache_runtime, address, 4);
                queries.landed_words.pipeline_cache.push((address, 4));
            }
        }
    }

    fn flush_queries(
        &mut self,
        runtime: &mut vk_texture_cache::Runtime<'_>,
        addr: DAddr,
        size: usize,
    ) {
        let Some(queries) = &mut self.queries else { return };
        let mut context = QueryContext {
            device_memory: queries.device_memory,
            buffer_cache: Some(&mut *self.buffer_cache),
            buffer_cache_runtime: Some(&mut *self.buffer_cache_runtime),
            device: queries.device,
            memory_allocator: runtime.memory_allocator,
            state_tracker: &mut *runtime.state_tracker,
            scheduler: &mut *runtime.scheduler,
            staging_pool: &mut *runtime.staging_pool,
            guest_descriptor_queue: &mut *self.guest_descriptor_queue,
            compute_pass_descriptor_queue: &mut *runtime.compute_pass_descriptor_queue,
            descriptor_pool: &mut *runtime.descriptor_pool,
            gpu: queries.gpu,
            maxwell3d: None,
            uncommitted_operations: &mut *queries.uncommitted_operations,
        };
        let (cache, runtime) = (&mut *queries.query_cache, &mut *queries.query_cache_runtime);
        if cache.flush_region(runtime, &mut context, addr, size) {
            // The rasterizer's release_fences runs whole fences, which need the texture cache.
            cache.land_async_flushes(runtime, &mut context);
        }
    }
}

impl RasterizerFlush for CachesFlush<'_, '_> {
    fn flush_region(
        &mut self,
        runtime: &mut vk_texture_cache::Runtime<'_>,
        addr: DAddr,
        size: usize,
        which: CacheType,
    ) {
        if addr == 0 || size == 0 {
            return;
        }
        debug_assert!(!which.has(CacheType::TEXTURE_CACHE));
        if which.has(CacheType::BUFFER_CACHE) {
            self.land_owed_words(runtime, None, addr, size);
            self.download_buffers(runtime, addr, size);
        }
        if which.has(CacheType::QUERY_CACHE) {
            self.flush_queries(runtime, addr, size);
        }
    }
}

/// What the pipeline cache reaches of the rasterizer while it looks up a pipeline: `RasterizerVulkan::FlushRegion` for a read of
/// guest memory by a shader environment (`BoundMemoryManager`), and what it asks of the scheduler and the texture cache.
pub struct LookupCaches<'a> {
    pub texture_cache: &'a mut TextureCache,
    pub texture_cache_runtime: &'a mut TextureCacheRuntime,
    pub scheduler: &'a mut Scheduler,
    pub state_tracker: &'a mut StateTracker,
    pub memory_allocator: &'a Arc<MemoryAllocator>,
    pub staging_pool: &'a mut StagingBufferPool,
    pub blit_image: &'a mut BlitImageHelper,
    pub render_pass_cache: &'a mut RenderPassCache,
    pub descriptor_pool: &'a mut DescriptorPool,
    pub compute_pass_descriptor_queue: &'a mut ComputePassDescriptorQueue,
    pub buffer_cache: &'a mut BufferCache,
    pub buffer_cache_runtime: &'a mut BufferCacheRuntime,
    pub guest_descriptor_queue: &'a mut GuestDescriptorQueue,
    pub queries: QueryFlush<'a>,
}

/// A pair of corners as the blits take it.
const fn region_of([start, end]: [vk::Offset2D; 2]) -> Region2D {
    Region2D { start: Offset2D { x: start.x, y: start.y }, end: Offset2D { x: end.x, y: end.y } }
}

/// The texture cache's runtime and the other caches of a [`LookupCaches`].
macro_rules! lookup_runtime {
    ($self:expr, $flush:expr) => {
        vk_texture_cache::Runtime {
            this: &mut *$self.texture_cache_runtime,
            scheduler: &mut *$self.scheduler,
            state_tracker: &mut *$self.state_tracker,
            memory_allocator: $self.memory_allocator,
            staging_pool: &mut *$self.staging_pool,
            blit_image: &mut *$self.blit_image,
            render_pass_cache: &mut *$self.render_pass_cache,
            descriptor_pool: &mut *$self.descriptor_pool,
            compute_pass_descriptor_queue: &mut *$self.compute_pass_descriptor_queue,
            flush: $flush,
        }
    };
}
macro_rules! lookup_caches {
    ($self:expr) => {
        CachesFlush {
            buffer_cache: &mut *$self.buffer_cache,
            buffer_cache_runtime: &mut *$self.buffer_cache_runtime,
            guest_descriptor_queue: &mut *$self.guest_descriptor_queue,
            queries: Some(&mut $self.queries),
        }
    };
}

impl LookupCaches<'_> {
    /// In the order of `RasterizerVulkan::flush_region`. The writes of the guest's cores stay collected, as in [`CachesFlush`]:
    /// the shader cache, which would have to take them, is in use.
    pub fn flush_region(&mut self, addr: DAddr, size: usize, which: CacheType) {
        if addr == 0 || size == 0 {
            return;
        }
        // Those landed in the middle of its work, before a download writes over them.
        for (address, bytes) in std::mem::take(&mut self.queries.landed_words.texture_cache) {
            if self.texture_cache.page_filter.any(address, bytes as u64) {
                self.texture_cache.write_memory(
                    &mut lookup_runtime!(self, None),
                    address,
                    bytes as u64,
                );
            }
        }
        let mut caches = lookup_caches!(self);
        if which.has(CacheType::BUFFER_CACHE) {
            caches.land_owed_words(
                &mut lookup_runtime!(self, None),
                Some(&mut *self.texture_cache),
                addr,
                size,
            );
        }
        if which.has(CacheType::TEXTURE_CACHE) {
            self.texture_cache.download_memory(
                &mut lookup_runtime!(self, Some(&mut caches)),
                addr,
                size as u64,
            );
        }
        if which.has(CacheType::BUFFER_CACHE) {
            caches.download_buffers(&mut lookup_runtime!(self, None), addr, size);
        }
        if which.has(CacheType::QUERY_CACHE) {
            caches.flush_queries(&mut lookup_runtime!(self, None), addr, size);
        }
    }

    /// `TextureCache::ColorTargetWrittenBeforeThisFrameFromRegs` (zero-lend `rt_history` lookup).
    pub fn color_target_written_before_this_frame(
        &self,
        maxwell3d: &Maxwell3D,
        index: u32,
    ) -> bool {
        self.texture_cache.color_target_written_before_this_frame_from_regs(&maxwell3d.regs, index)
    }

    /// `TextureCache::DepthTargetWrittenBeforeThisFrameFromRegs` (zero-lend `rt_history` lookup).
    pub fn depth_target_written_before_this_frame(&self, maxwell3d: &Maxwell3D) -> bool {
        self.texture_cache.depth_target_written_before_this_frame_from_regs(&maxwell3d.regs)
    }
}

/// The runtimes together with what their C++ classes have references to.
macro_rules! buffer_runtime {
    ($self:expr) => {
        vk_buffer_cache::Runtime {
            this: &mut $self.buffer_cache_runtime,
            memory_allocator: &$self.memory_allocator,
            scheduler: Some(&mut $self.scheduler),
            state_tracker: Some(&mut $self.state_tracker),
            staging_pool: Some(&mut $self.staging_pool),
            guest_descriptor_queue: &mut $self.guest_descriptor_queue,
            compute_pass_descriptor_queue: Some(&mut $self.compute_pass_descriptor_queue),
            descriptor_pool: Some(&mut $self.descriptor_pool),
        }
    };
}

macro_rules! query_flush {
    ($self:expr) => {
        QueryFlush {
            gpu: &$self.gpu,
            device_memory: &$self.device_memory,
            device: &$self.device,
            query_cache: &mut $self.query_cache,
            query_cache_runtime: &mut $self.query_cache_runtime,
            uncommitted_operations: &mut $self.fence_manager.uncommitted_operations,
            landed_words: &mut $self.landed_words,
        }
    };
}

/// What the pipeline cache gets for a lookup.
macro_rules! lookup {
    ($self:expr) => {
        LookupCaches {
            texture_cache: &mut $self.texture_cache,
            texture_cache_runtime: &mut $self.texture_cache_runtime,
            scheduler: &mut $self.scheduler,
            state_tracker: &mut $self.state_tracker,
            memory_allocator: &$self.memory_allocator,
            staging_pool: &mut $self.staging_pool,
            blit_image: &mut $self.blit_image,
            render_pass_cache: &mut $self.render_pass_cache,
            descriptor_pool: &mut $self.descriptor_pool,
            compute_pass_descriptor_queue: &mut $self.compute_pass_descriptor_queue,
            buffer_cache: &mut $self.buffer_cache,
            buffer_cache_runtime: &mut $self.buffer_cache_runtime,
            guest_descriptor_queue: &mut $self.guest_descriptor_queue,
            queries: query_flush!($self),
        }
    };
}

/// A channel with the query cache, for a pipeline.
macro_rules! with_queries {
    ($self:expr, $channel:expr) => {
        ChannelInfo {
            maxwell3d: &mut *$channel.maxwell3d,
            kepler_compute: &mut *$channel.kepler_compute,
            gpu_memory: $channel.gpu_memory,
            front: None,
            queries: Some(query_flush!($self)),
        }
    };
}

macro_rules! texture_runtime_render {
    ($self:expr) => {
        vk_texture_cache::Runtime {
            this: &mut $self.texture_cache_runtime,
            scheduler: &mut $self.scheduler,
            state_tracker: &mut $self.state_tracker,
            memory_allocator: &$self.memory_allocator,
            staging_pool: &mut $self.staging_pool,
            blit_image: &mut $self.blit_image,
            render_pass_cache: &mut $self.render_pass_cache,
            descriptor_pool: &mut $self.descriptor_pool,
            compute_pass_descriptor_queue: &mut $self.compute_pass_descriptor_queue,
            flush: None,
        }
    };
}

macro_rules! textures_render {
    ($self:expr, $function:ident($($argument:expr),* $(,)?)) => {
        $self.texture_cache.$function(&mut texture_runtime_render!($self) $(, $argument)*)
    };
}

macro_rules! texture_runtime {
    ($self:expr) => {
        vk_texture_cache::Runtime {
            this: &mut $self.texture_cache_runtime,
            scheduler: &mut $self.scheduler,
            state_tracker: &mut $self.state_tracker,
            memory_allocator: &$self.memory_allocator,
            staging_pool: &mut $self.staging_pool,
            blit_image: &mut $self.blit_image,
            render_pass_cache: &mut $self.render_pass_cache,
            descriptor_pool: &mut $self.descriptor_pool,
            compute_pass_descriptor_queue: &mut $self.compute_pass_descriptor_queue,
            flush: Some(&mut CachesFlush {
                buffer_cache: &mut $self.buffer_cache,
                buffer_cache_runtime: &mut $self.buffer_cache_runtime,
                guest_descriptor_queue: &mut $self.guest_descriptor_queue,
                queries: Some(&mut query_flush!($self)),
            }),
        }
    };
}

/// A function of the buffer cache that reaches its runtime.
macro_rules! buffers {
    ($self:expr, $function:ident($($argument:expr),* $(,)?)) => {
        $self.buffer_cache.$function(&mut buffer_runtime!($self) $(, $argument)*)
    };
}

/// A function of the texture cache that reaches its runtime.
macro_rules! textures {
    ($self:expr, $function:ident($($argument:expr),* $(,)?)) => {
        $self.texture_cache.$function(&mut texture_runtime!($self) $(, $argument)*)
    };
}

/// A function of a pipeline that binds or records: with the references that the pipeline keeps in C++, in the order of its
/// constructor, and the engines that `SetEngine` gives it.
macro_rules! pipelines {
    ($self:expr, $channel:expr, $pipeline:expr, $function:ident($($argument:expr),* $(,)?)) => {
        $pipeline.$function(
            &mut $self.scheduler,
            &mut $self.state_tracker,
            &mut $self.buffer_cache,
            &mut $self.buffer_cache_runtime,
            &mut $self.texture_cache,
            &mut $self.texture_cache_runtime,
            &$self.memory_allocator,
            &mut $self.staging_pool,
            &mut $self.blit_image,
            &mut $self.descriptor_pool,
            &mut $self.guest_descriptor_queue,
            &mut $self.compute_pass_descriptor_queue,
            &mut $self.descriptor_buffer_ring,
            $self.bindless_heap.as_mut(),
            &mut $self.render_pass_cache,
            &mut with_queries!($self, $channel)
            $(, $argument)*
        )
    };
}

/// `submission_policy.h`
pub mod submission_policy {
    pub const DEFAULT_NATIVE_BUDGET: u32 = 128;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Action {
        None,
        Dispatch,
        Flush,
    }

    #[must_use]
    pub fn parse_budget(value: &str) -> Option<u32> {
        if value.is_empty() || !value.bytes().all(|byte| byte.is_ascii_digit()) {
            return None;
        }
        value.parse().ok().filter(|budget| *budget != 0)
    }

    pub fn advance(
        counter: &mut u32,
        native: bool,
        android: bool,
        native_budget: u32,
        legacy_budget: u32,
        pass_boundary: bool,
    ) -> Action {
        *counter += 1;
        if native && !android {
            if *counter >= native_budget || (pass_boundary && *counter >= native_budget / 2) {
                *counter = 0;
                return Action::Flush;
            }
            return if *counter % 32 == 0 { Action::Dispatch } else { Action::None };
        }
        let check_mask = if android { 3 } else { 31 };
        if (*counter & check_mask) != check_mask {
            return Action::None;
        }
        if *counter < (if android { 512 } else { legacy_budget }) {
            return Action::Dispatch;
        }
        *counter = 0;
        Action::Flush
    }
}

/// `framebuffer_clear_layers.h`
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FramebufferClearLayers {
    pub count: u32,
    pub covers_all_layers: bool,
}

#[must_use]
pub fn get_framebuffer_clear_layers(
    base_layer: u32,
    layer_count: u32,
    framebuffer_layers: u32,
) -> FramebufferClearLayers {
    if base_layer >= framebuffer_layers || layer_count == 0 {
        return FramebufferClearLayers::default();
    }
    let count = layer_count.min(framebuffer_layers - base_layer);
    FramebufferClearLayers {
        count,
        covers_all_layers: base_layer == 0 && count == framebuffer_layers,
    }
}

/// `mesh_fallback.h`
#[must_use]
pub fn mesh_fallback_buffer_limit(max_storage_buffer_range: u64) -> u64 {
    max_storage_buffer_range.min(1 << 30)
}

#[must_use]
pub fn mesh_fallback_groups_per_chunk(buffer_limit: u64, bytes_per_group: u64) -> u32 {
    (buffer_limit / bytes_per_group.max(4)) as u32
}

/// `vertex_input_cache.h`: the registers `update_vertex_input` builds a dynamic vertex input state from: every attribute's
/// format word, every binding's stride, divisor and instancing, the bindings the buffer cache repacks, and how many of each
/// the device takes. The build reads nothing else, so equal keys build equal states.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VertexInputKey {
    pub attributes: [u32; VertexInputKey::MAX_ENTRIES],
    pub strides: [u32; VertexInputKey::MAX_ENTRIES],
    pub divisors: [u32; VertexInputKey::MAX_ENTRIES],
    pub instanced: u32,
    pub repacked: u32,
    pub num_attributes: u32,
    pub num_bindings: u32,
}

impl VertexInputKey {
    pub const MAX_ENTRIES: usize = 32;

    #[must_use]
    pub fn hash(&self) -> u64 {
        let mut hash = 0x9E37_79B9_7F4A_7C15_u64
            ^ ((u64::from(self.num_attributes) << 32) | u64::from(self.num_bindings));
        let mut mix = |value: u64| {
            hash = (hash ^ value).wrapping_mul(0xFF51_AFD7_ED55_8CCD);
            hash ^= hash >> 32;
        };
        for index in (0..Self::MAX_ENTRIES).step_by(2) {
            for words in [&self.attributes, &self.strides, &self.divisors] {
                mix(u64::from(words[index]) | (u64::from(words[index + 1]) << 32));
            }
        }
        mix(u64::from(self.instanced) | (u64::from(self.repacked) << 32));
        hash
    }
}

struct VertexInputEntry<State> {
    hash: u64,
    key: VertexInputKey,
    state: Option<Arc<State>>,
}

/// Built vertex input states by their keys, direct-mapped. A state is immutable once built and
/// shared with the recorded commands that set it, so replacing an entry never frees a state a
/// pending command still reads.
pub struct VertexInputCache<State> {
    entries: Vec<VertexInputEntry<State>>,
}

impl<State> Default for VertexInputCache<State> {
    fn default() -> Self {
        Self { entries: Vec::new() }
    }
}

impl<State> VertexInputCache<State> {
    pub const NUM_ENTRIES: usize = 256;

    #[must_use]
    pub fn find(&self, key: &VertexInputKey, hash: u64) -> Option<Arc<State>> {
        let entry = self.entries.get(hash as usize % Self::NUM_ENTRIES)?;
        if entry.hash != hash || entry.key != *key {
            return None;
        }
        entry.state.clone()
    }

    pub fn insert(&mut self, key: &VertexInputKey, hash: u64, state: Arc<State>) {
        if self.entries.is_empty() {
            self.entries.resize_with(Self::NUM_ENTRIES, || VertexInputEntry {
                hash: 0,
                key: VertexInputKey::default(),
                state: None,
            });
        }
        self.entries[hash as usize % Self::NUM_ENTRIES] =
            VertexInputEntry { hash, key: *key, state: Some(state) };
    }
}

/// Returns true when any active vertex stream's current stride differs from the last stride
/// recorded via vkCmdSetVertexInputEXT. Dynamic vertex input pipelines omit
/// VK_DYNAMIC_STATE_VERTEX_INPUT_BINDING_STRIDE_EXT and vkCmdBindVertexBuffers2 does not pass
/// strides for them, so vkCmdSetVertexInputEXT is always the only place the host gets strides
/// (with or without extended dynamic state).
fn vertex_input_stride_changed(
    active_streams: u32,
    recorded_strides: &[u32; VertexInputKey::MAX_ENTRIES],
    current_stride: impl Fn(usize) -> u32,
) -> bool {
    let mut streams = active_streams;
    while streams != 0 {
        let stream = streams.trailing_zeros() as usize;
        if current_stride(stream) != recorded_strides[stream] {
            return true;
        }
        streams &= streams - 1;
    }
    false
}

/// `inline_write_pieces.h`: the caches see an inline write through the device address of its start, as if the rest
/// followed it in device memory. A write that crosses into a GPU page mapped elsewhere must reach
/// them as separate pieces.
///
/// Returns false, calling nothing, when the caller should handle [address, address + size) whole:
/// it is one device-contiguous range, lies inside one 4 KiB page, or wraps past the top of the
/// 64-bit address space. Otherwise calls piece(gpu_address, piece_bytes) once for each part of the
/// range in address order, covering all of it, and returns true. The parts are each mapped,
/// device-contiguous run, and each unmapped or reserved gap between them.
pub fn split_inline_write(
    memory: &MemoryManager,
    address: GPUVAddr,
    data: &[u8],
    mut piece: impl FnMut(GPUVAddr, &[u8]),
) -> bool {
    // GPU and device pages are at least 4 KiB: a write inside one such page stays in one page.
    const MIN_PAGE_SIZE: u64 = 1 << 12;
    let size = data.len() as u64;
    if size == 0 || (address & (MIN_PAGE_SIZE - 1)) + size <= MIN_PAGE_SIZE {
        return false;
    }
    if size > !0 - address {
        return false;
    }
    if memory.is_continuous_range(address, data.len()) {
        return false;
    }
    let end = address + size;
    let mut cursor = address;
    let mut emit = |from: GPUVAddr, to: GPUVAddr| {
        piece(from, &data[(from - address) as usize..(to - address) as usize]);
    };
    for (run_address, run_size) in memory.get_submapped_range(address, data.len()) {
        // The runs come in address order inside the range; skip anything that does not.
        if run_address < cursor || run_address >= end {
            continue;
        }
        let run_end = run_address + (run_size as u64).min(end - run_address);
        if run_address > cursor {
            emit(cursor, run_address);
        }
        emit(run_address, run_end);
        cursor = run_end;
    }
    if cursor < end {
        emit(cursor, end);
    }
    true
}

#[derive(Clone, Copy, Debug, Default)]
struct DrawParams {
    base_instance: u32,
    num_instances: u32,
    base_vertex: u32,
    num_vertices: u32,
    first_index: u32,
    is_indexed: bool,
}

fn record_direct_draw(scheduler: &mut Scheduler, params: DrawParams, hashes: (u64, u64)) {
    if !scheduler.has_trace_work_pool() {
        scheduler.record_with_worker(move |cmdbuf, worker| {
            if worker.graphics_pipeline_missing() {
                return;
            }
            if params.is_indexed {
                cmdbuf.draw_indexed(
                    params.num_vertices,
                    params.num_instances,
                    params.first_index,
                    params.base_vertex,
                    params.base_instance,
                );
            } else {
                cmdbuf.draw(
                    params.num_vertices,
                    params.num_instances,
                    params.base_vertex,
                    params.base_instance,
                );
            }
        });
        return;
    }
    scheduler.record_with_worker(move |cmdbuf, worker| {
        if worker.graphics_pipeline_missing() {
            return;
        }
        worker.trace_gpu_work(
            cmdbuf,
            hashes.0,
            hashes.1,
            [params.num_vertices, params.num_instances, 0],
            || {
                if params.is_indexed {
                    cmdbuf.draw_indexed(
                        params.num_vertices,
                        params.num_instances,
                        params.first_index,
                        params.base_vertex,
                        params.base_instance,
                    );
                } else {
                    cmdbuf.draw(
                        params.num_vertices,
                        params.num_instances,
                        params.base_vertex,
                        params.base_instance,
                    );
                }
            },
        );
    });
}

fn get_viewport_state(device: &Device, regs: &Regs, index: usize, scale: f32) -> vk::Viewport {
    let src = &regs.viewport_transform[index];
    let conv = |value: f32| {
        let mut new_value = value * scale;
        if scale < 1.0 {
            let sign = value.is_sign_negative();
            new_value = new_value.abs().round();
            new_value = if sign { -new_value } else { new_value };
        }
        new_value
    };
    let x = conv(src.translate_x - src.scale_x);
    let width = conv(src.scale_x * 2.0);
    let mut y = conv(src.translate_y - src.scale_y);
    let mut height = conv(src.scale_y * 2.0);

    let lower_left = regs.window_origin.mode() != maxwell::window_origin::Mode::UpperLeft;
    let y_negate = !device.is_nv_viewport_swizzle_supported()
        && src.swizzle.y() == maxwell::ViewportSwizzle::NegativeY;

    if lower_left {
        // Flip by surface clip height
        y += conv(regs.surface_clip.height() as f32);
        height = -height;
    }

    if y_negate {
        // Flip by viewport height
        y += height;
        height = -height;
    }

    let reduce_z = if regs.depth_mode == maxwell::DepthMode::MinusOneToOne { 1.0 } else { 0.0 };
    let mut viewport = vk::Viewport {
        x,
        y,
        width: if width != 0.0 { width } else { 1.0 },
        height: if height != 0.0 { height } else { 1.0 },
        min_depth: src.translate_z - src.scale_z * reduce_z,
        max_depth: src.translate_z + src.scale_z,
    };
    if !device.is_ext_depth_range_unrestricted_supported() {
        viewport.min_depth = viewport.min_depth.clamp(0.0, 1.0);
        viewport.max_depth = viewport.max_depth.clamp(0.0, 1.0);
    }
    viewport
}

fn get_scissor_state(regs: &Regs, index: usize, up_scale: u32, down_shift: u32) -> vk::Rect2D {
    let src = &regs.scissor_test[index];
    let scale_up = |value: i32| scale_scissor_coordinate(value, up_scale, down_shift);

    let lower_left = regs.window_origin.mode() != maxwell::window_origin::Mode::UpperLeft;
    let clip_height = regs.surface_clip.height() as i32;

    // Flip coordinates if lower left
    let (src_min_y, src_max_y) = (src.min_y() as i32, src.max_y() as i32);
    let mut min_y = if lower_left { clip_height - src_max_y } else { src_min_y };
    let mut max_y = if lower_left { clip_height - src_min_y } else { src_max_y };

    // Bound to render area
    min_y = min_y.max(0);
    max_y = max_y.max(0);

    if src.enable != 0 {
        vk::Rect2D {
            offset: vk::Offset2D { x: scale_up(src.min_x() as i32), y: scale_up(min_y) },
            extent: vk::Extent2D {
                width: scale_up(src.max_x() as i32 - src.min_x() as i32) as u32,
                height: scale_up(max_y - min_y) as u32,
            },
        }
    } else {
        vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: vk::Extent2D { width: i32::MAX as u32, height: i32::MAX as u32 },
        }
    }
}

/// The part of a volume slice a clear writes: the scissor (when the clear uses it) limited to the
/// render area and the slice.
fn volume_clear_rect(regs: &Regs, render_area: vk::Extent2D, slice: Extent3D) -> vk::Rect2D {
    let mut rect = if regs.clear_control.use_scissor() != 0 {
        get_scissor_state(regs, 0, 1, 0)
    } else {
        vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: vk::Extent2D { width: slice.width, height: slice.height },
        }
    };
    let clamp_axis = |offset: &mut i32, extent: &mut u32, limit: u32| {
        let limit = i64::from(limit);
        let begin = i64::from(*offset).clamp(0, limit);
        let end = (i64::from(*offset) + i64::from(*extent)).clamp(begin, limit);
        *offset = begin as i32;
        *extent = (end - begin) as u32;
    };
    clamp_axis(&mut rect.offset.x, &mut rect.extent.width, render_area.width.min(slice.width));
    clamp_axis(&mut rect.offset.y, &mut rect.extent.height, render_area.height.min(slice.height));
    rect
}

fn make_draw_params(
    draw_state: &draw_manager::State,
    num_instances: u32,
    is_indexed: bool,
) -> DrawParams {
    let mut params = DrawParams {
        base_instance: draw_state.base_instance,
        num_instances,
        base_vertex: if is_indexed {
            draw_state.base_index
        } else {
            draw_state.vertex_buffer.first
        },
        num_vertices: if is_indexed {
            draw_state.index_buffer.count
        } else {
            draw_state.vertex_buffer.count
        },
        first_index: if is_indexed { draw_state.index_buffer.first } else { 0 },
        is_indexed,
    };
    // 6 triangle vertices per quad, base vertex is part of the index
    // See BindQuadIndexBuffer for more details
    if draw_state.topology == maxwell::PrimitiveTopology::Quads {
        params.num_vertices = (params.num_vertices / 4) * 6;
        params.base_vertex = 0;
        params.is_indexed = true;
    } else if draw_state.topology == maxwell::PrimitiveTopology::QuadStrip {
        params.num_vertices = (params.num_vertices.wrapping_sub(2) / 2).wrapping_mul(6);
        params.base_vertex = 0;
        params.is_indexed = true;
    }
    params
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

fn is_primitive_restart_supported(device: &Device, topology: vk::PrimitiveTopology) -> bool {
    (topology != vk::PrimitiveTopology::PATCH_LIST
        && device.is_topology_list_primitive_restart_supported())
        || supports_primitive_restart(topology)
        || (topology == vk::PrimitiveTopology::PATCH_LIST
            && device.is_patch_list_primitive_restart_supported())
}

/// Polygon offset the game enabled for the primitive type of the draw
fn polygon_offset_enabled(regs: &Regs, topology: maxwell::PrimitiveTopology) -> bool {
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
    let enabled_lut = [
        regs.polygon_offset_point_enable,
        regs.polygon_offset_line_enable,
        regs.polygon_offset_fill_enable,
    ];
    enabled_lut[POLYGON_OFFSET_ENABLE_LUT[topology.0 as usize]] != 0
}

/// Viewport 0 passes position z and w through unswizzled
fn viewport_keeps_depth(regs: &Regs) -> bool {
    let swizzle = &regs.viewport_transform[0].swizzle;
    swizzle.z() == maxwell::ViewportSwizzle::PositiveZ
        && swizzle.w() == maxwell::ViewportSwizzle::PositiveW
}

/// Depth bias, in units of the depth format, that pushes far plane draws past the far value so
/// that depth clamping puts them exactly on it. A vertex shader that stores one value to position
/// z and w puts every vertex on the far plane, the usual way to draw a sky. NVIDIA fills such a
/// triangle with exactly the far value; AMD's rasterizer lands some pixels a step short, so two
/// sky meshes fight and a dome tested EQUAL or LEQUAL against an earlier one loses in blocks.
const FAR_PLANE_DEPTH_BIAS: f32 = 16.0;

/// Earlier writes must be visible to a dispatch, including its indirect arguments.
fn record_dispatch_barrier(cmdbuf: CommandBuffer) {
    let read_barrier = vk::MemoryBarrier::default()
        .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
        .dst_access_mask(vk::AccessFlags::MEMORY_READ);
    cmdbuf.pipeline_barrier_memory(
        PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER,
        vk::PipelineStageFlags::DRAW_INDIRECT | vk::PipelineStageFlags::COMPUTE_SHADER,
        vk::DependencyFlags::empty(),
        &read_barrier,
    );
}

/// `std::getenv`, read once by each caller that C++ gives a static.
fn env_first(name: &str) -> Option<u8> {
    std::env::var_os(name).and_then(|value| value.as_encoded_bytes().first().copied())
}

/// `Nx2Profile::Now`
fn now_ns() -> u64 {
    static START: LazyLock<Instant> = LazyLock::new(Instant::now);
    START.elapsed().as_nanos() as u64 + 1
}

/// `Common::DkbFrameTrace::RateLimit`
#[derive(Clone, Copy, Debug, Default)]
struct RateLimit {
    next: Option<Instant>,
}

impl RateLimit {
    fn ready(&mut self, now: Instant) -> bool {
        if self.next.is_some_and(|next| now < next) {
            return false;
        }
        self.next = Some(now + Duration::from_secs(1));
        true
    }
}

/// `VideoCommon::RenderTrace` (`render_trace.h`)
pub mod render_trace {
    use std::sync::LazyLock;

    pub fn enabled() -> bool {
        static ENABLED: LazyLock<bool> =
            LazyLock::new(|| std::env::var_os("NX2EMU_RENDER_TRACE").is_some());
        *ENABLED
    }

    pub fn sample_frame(frame: u64) -> bool {
        enabled() && frame % 600 == 0
    }
}

/// NX2EMU_DRAW_REUSE_PROBE
fn draw_reuse_probe_enabled() -> bool {
    static ENABLED: LazyLock<bool> =
        LazyLock::new(|| env_first("NX2EMU_DRAW_REUSE_PROBE").is_some_and(|first| first != b'0'));
    *ENABLED
}

/// A span of a staging buffer that outlives the borrow of the pool. The memory stays mapped for as long as the pool.
#[derive(Clone, Copy, Debug)]
struct MappedBytes {
    data: *const u8,
    size: usize,
}

impl Default for MappedBytes {
    fn default() -> Self {
        Self { data: std::ptr::null(), size: 0 }
    }
}

impl MappedBytes {
    fn word(&self, index: u64) -> u32 {
        if index >= self.size as u64 / 4 {
            return 0;
        }
        // SAFETY: the word is inside of the mapped span, which the staging pool keeps mapped. The probe reads it once the
        // GPU has passed the tick that wrote it.
        unsafe { self.data.add(index as usize * 4).cast::<u32>().read_unaligned() }
    }
}

/// Mesh emulation diagnostics with a task program: one draw's distribution arguments.
#[derive(Clone, Copy, Debug, Default)]
struct MeshTaskProbe {
    args: MappedBytes,
    tick: u64,
    tasks: u32,
    capacity: u32,
    pending: bool,
}

/// Mesh emulation diagnostics: one draw's output, read back once the GPU has written it.
#[derive(Clone, Copy, Debug, Default)]
struct MeshEmulationProbe {
    data: MappedBytes,
    tick: u64,
    frame: u64,
    groups: u32,
    block_words: u32,
    vertex_lines: u32,
    max_vertices: u32,
    max_primitives: u32,
    primitive_vertices: u32,
    position_lines: [u32; 4],
    pending: bool,
}

/// Mesh emulation with a task program: the output arena every task draw of a submission
/// allocates its mesh workgroups from, and its host-visible counter of allocated words.
struct MeshArena {
    buffer: Buffer,
    counter: Buffer,
    size: u64,
    tick: u64,
    /// the counter of its last submission was read
    counted: bool,
}

/// `PrepareMeshEmulation`'s static counters.
#[derive(Clone, Copy, Debug)]
struct MeshDrawCounts {
    draws: u64,
    empty: u64,
    total_groups: u64,
    frames: u64,
    frames_drawn: u64,
    last_frame: u64,
    frame_drawn: bool,
}

/// Fast draw (nx2_fast_draw): what the last recorded draw left bound.
#[derive(Clone, Copy, Debug)]
struct ReusableDraw {
    pipeline: *mut GraphicsPipeline,
    maxwell3d: *const Maxwell3D,
    serial: u64,
    map_serial: u64,
    tick: u64,
    render_pass: u64,
    topology: maxwell::PrimitiveTopology,
    is_indexed: bool,
}

impl Default for ReusableDraw {
    fn default() -> Self {
        Self {
            pipeline: std::ptr::null_mut(),
            maxwell3d: std::ptr::null(),
            serial: 0,
            map_serial: 0,
            tick: 0,
            render_pass: 0,
            topology: maxwell::PrimitiveTopology(0),
            is_indexed: false,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FullDraw {
    NoCandidate,
    Kind,
    StateChanged,
    Submitted,
    RenderPass,
    DeltaPipeline,
    HandleBind,
    HandleData,
    SampledImages,
    ComputedHandles,
    VertexInput,
    Count,
}

/// Why a recorded draw can't be followed by a delta draw.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Ineligible {
    Indirect,
    Mesh,
    NotBuilt,
    WritesImages,
    TransformFeedback,
    InlineIndex,
    Quads,
    Repacked,
    NoRenderPass,
    PipelineNotBound,
    OffBackThread,
    Count,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DrawPath {
    Full,
    Delta,
    Count,
}

struct FastDrawStats {
    delta: u64,
    full: [u64; FullDraw::Count as usize],
    ineligible: [u64; Ineligible::Count as usize],
    /// PrepareDraw time and draws per path.
    prepare_ns: [u64; DrawPath::Count as usize],
    prepare_draws: [u64; DrawPath::Count as usize],
    /// NX2EMU_FAST_DRAW_VERIFY
    verified: u64,
    pipeline_mismatches: u64,
    view_mismatches: u64,
    binding_mismatches: u64,
    /// Draws whose recorded dynamic vertex input isn't what the registers give.
    vertex_input_mismatches: u64,
    /// DeltaPipeline draws by GraphicsPipeline::delta_draw_blocker.
    delta_blockers: [u64; DeltaBlocker::Count as usize],
    /// StateChanged draws by the reason of the last break, and by its 3D method.
    breaks: [u64; Reason::Count as usize],
    break_methods: Box<[u32; NUM_REGS]>,
    window_start: u64,
}

impl FastDrawStats {
    fn new(window_start: u64) -> Self {
        Self {
            delta: 0,
            full: [0; FullDraw::Count as usize],
            ineligible: [0; Ineligible::Count as usize],
            prepare_ns: [0; DrawPath::Count as usize],
            prepare_draws: [0; DrawPath::Count as usize],
            verified: 0,
            pipeline_mismatches: 0,
            view_mismatches: 0,
            binding_mismatches: 0,
            vertex_input_mismatches: 0,
            delta_blockers: [0; DeltaBlocker::Count as usize],
            breaks: [0; Reason::Count as usize],
            break_methods: Box::new([0; NUM_REGS]),
            window_start,
        }
    }
}

/// NX2EMU_DRAW_REUSE_PROBE: a configured draw's key (state that rarely changes between
/// frames, leaving out uniform buffers) was in the previous frame, only earlier in this one,
/// or in neither.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DrawReuse {
    Hit,
    Repeat,
    Miss,
    Count,
}

#[derive(Default)]
struct DrawReuseProbe {
    previous_frame: HashSet<u64>,
    frame: HashSet<u64>,
    draws: [[u64; DrawPath::Count as usize]; DrawReuse::Count as usize],
    prepare_ns: [[u64; DrawPath::Count as usize]; DrawReuse::Count as usize],
    /// Full-path hits: their PrepareDraw time over 1.1 us
    gate_ns: u64,
    /// note_draw_reuse's own time, left out of prepare_ns
    probe_ns: u64,
    frames: u64,
    window_start: u64,
}

/// A dynamic vertex input state: what vkCmdSetVertexInputEXT is given.
#[derive(Clone, Debug, Default)]
struct VertexInputState {
    bindings: Vec<vk::VertexInputBindingDescription2EXT<'static>>,
    attributes: Vec<vk::VertexInputAttributeDescription2EXT<'static>>,
}

// SAFETY: the only pointers are the null `p_next` of each description.
unsafe impl Send for VertexInputState {}
// SAFETY: as above, and nothing changes a state once it is shared.
unsafe impl Sync for VertexInputState {}

impl VertexInputState {
    fn same_state(&self, other: &Self) -> bool {
        self.bindings.len() == other.bindings.len()
            && self.attributes.len() == other.attributes.len()
            && self.bindings.iter().zip(&other.bindings).all(|(a, b)| {
                a.binding == b.binding
                    && a.stride == b.stride
                    && a.input_rate == b.input_rate
                    && a.divisor == b.divisor
            })
            && self.attributes.iter().zip(&other.attributes).all(|(a, b)| {
                a.location == b.location
                    && a.binding == b.binding
                    && a.format == b.format
                    && a.offset == b.offset
            })
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct ComputeStorageWrite {
    buffer: vk::Buffer,
    buffer_offset: vk::DeviceSize,
    device_addr: DAddr,
    gpu_addr: GPUVAddr,
    size: u32,
    exact_size: bool,
}
type ComputeStorageWrites = Vec<ComputeStorageWrite>;

pub struct RasterizerVulkan {
    pub gpu: Gpu,
    pub device_memory: Arc<MaxwellDeviceMemoryManager>,

    pub device: Arc<Device>,
    pub memory_allocator: Arc<MemoryAllocator>,
    pub state_tracker: StateTracker,
    bound_channel_id: i32,
    pub scheduler: Scheduler,

    pub staging_pool: StagingBufferPool,
    pub descriptor_pool: DescriptorPool,
    pub guest_descriptor_queue: GuestDescriptorQueue,
    pub compute_pass_descriptor_queue: ComputePassDescriptorQueue,
    pub descriptor_buffer_ring: DescriptorBufferRing,
    pub bindless_heap: Option<BindlessHeap>,
    pub blit_image: BlitImageHelper,
    pub render_pass_cache: RenderPassCache,

    pub texture_cache_runtime: TextureCacheRuntime,
    pub texture_cache: TextureCache,
    pub buffer_cache_runtime: BufferCacheRuntime,
    pub buffer_cache: BufferCache,
    pub query_cache_runtime: QueryCacheRuntime,
    pub query_cache: QueryCache,
    pub pipeline_cache: PipelineCache,
    pub accelerate_dma: AccelerateDMA,
    pub fence_manager: FenceManager,

    draw_counter: u32,
    flush_draw_budget: u32,
    last_tfb_enabled: bool,
    /// Off until `replay --steps` starts it.
    pub frame_dump: FrameDump,
    /// The program of the last dispatch and the images that it writes, while steps are told.
    last_launch: (u64, Vec<ImageViewId>),
    /// `RootTables` at the last draw, for [`Self::finish_step`]. Empty where none is loaded.
    last_root_tables: Vec<u8>,
    draw_counter_tick: u64,
    render_trace_frame: u64,
    render_trace_draws: u32,
    render_trace_clears: u32,
    pending_native_work: bool,
    /// the draw being prepared uses a task/mesh pipeline
    mesh_draw: bool,
    /// Fragment output components the dynamic color write mask was last recorded with
    last_color_output_mask: u32,
    last_integer_targets: u32,
    /// The render targets' formats the integer mask above was taken from
    last_target_formats: u64,
    dynamic_state_mask: Flags,
    /// Subset of `dynamic_state_mask` excluding `Dirty::VertexInput`, `VertexAttribute0..31`, and
    /// `VertexBinding0..31` so vertex-input-only draws skip all other dynamic state updates.
    non_vertex_dynamic_state_mask: Flags,
    /// Exact bitmask of Maxwell3D registers read by `ShaderCache::refresh_stages` and
    /// `FixedPipelineState::refresh` for this device's dynamic features (the upstream reference
    /// `vk_rasterizer.cpp:700-831`), so per-draw dynamic state never breaks `key_unchanged`.
    vulkan_key_mask: nx2_render_view::KeyMaskArray,
    last_repack_dynamic_input: bool,
    last_repack_engine: *const Maxwell3D,

    mesh_task_probe: MeshTaskProbe,
    mesh_probe: MeshEmulationProbe,
    mesh_arenas: Vec<MeshArena>,
    mesh_arena_current: usize,
    mesh_arena_size: u64,
    /// Mesh emulation: the draw's staging buffers, held until its commands are recorded.
    /// Configure can submit (an ASTC decode, a full descriptor buffer ring), so the tick when
    /// they were requested may be older than the submission that writes them.
    mesh_draw_buffers: Vec<StagingBufferRef>,
    mesh_arena_used: bool,
    mesh_chunking_logged: bool,
    mesh_draw_counts: MeshDrawCounts,

    draw_reuse: DrawReuseProbe,
    reusable_draw: ReusableDraw,
    /// The draw take_reusable_draw last returned the pipeline of
    taken_draw: ReusableDraw,
    /// Device memory of the constant buffers take_reusable_draw checks for texture handle writes.
    handle_spans: Vec<[DeviceSpans; MAX_CONST_BUFFERS]>,
    /// The constant buffer binds and data since the previous draw.
    taken_delta: nx2_fast_draw::Delta,
    /// taken_delta hasn't reached begin_graphics_uniforms yet (the draw may still stop before).
    taken_delta_unconsumed: bool,
    /// Constant buffer data since the last begin_graphics_uniforms that no delta it got holds.
    uniform_writes_lost: bool,
    fast_draw_stats: FastDrawStats,
    /// nx2_fast_draw::enabled and verify_enabled as the drawing thread last read them.
    fast_draw_on: bool,
    fast_draw_verify: bool,
    /// Previous value of `nx2_fast_draw::G_ENABLED` saved when `start_render_follower` switched
    /// to uniform-delta-only tracking (`gpu_split.cpp:419-420`).
    fast_draw_restore: bool,
    /// NX2EMU_FAST_DRAW_VERIFY: this draw passed delta_still_holds, so update_vertex_input compares
    /// the vertex input recorded last with what the registers give now.
    verify_vertex_input: bool,
    /// The draw's pipeline puts every vertex on the far plane and the game set no polygon offset
    /// for it: it gets a depth bias towards the far value and depth clamping (see
    /// update_dynamic_states).
    far_plane_draw: bool,
    /// Dynamic vertex input states built before, by the registers they were built from.
    vertex_input_cache: VertexInputCache<VertexInputState>,
    /// The vertex stream strides the vertex input was last recorded with, and the streams its
    /// attributes read: dynamic vertex input pipelines omit binding-stride dynamic state, so
    /// vkCmdSetVertexInputEXT is always the only place the host gets the strides.
    input_strides: [u32; VertexInputKey::MAX_ENTRIES],
    input_stride_streams: u32,
    vertex_input_synced: bool,
    vertex_input_tick: u64,
    last_vertex_input_state: Option<Arc<VertexInputState>>,
    recorded_vertex_input: VertexInputState,
    vertex_input_recorded: bool,
    /// A whole-surface zero colour clear clear_impl recorded over these guest bytes (address, size):
    /// clear zeroes them in guest memory and the buffers over them.
    pending_zero_clear: Option<(GPUVAddr, u64)>,
    /// What inline_to_memory gives to `MemoryManager::AccumulateInvalidation`, as device addresses: the memory managers are
    /// the front's.
    accumulated_invalidations: Vec<(DAddr, usize)>,
    /// The ranges of the last `flush_caching`, for their room.
    cached_writes: CachedWrites,
    landed_words: LandedWords,
    /// Stays all zero: only ever resized.
    zero_clear_bytes: Vec<u8>,
    depth_bias_slope_scale: f32,
    unclipped_rt_extent: [u32; 2],

    trace_rate: RateLimit,
    trace_frame: u64,
    trace_sample_frame: bool,
    trace_window_frames: u64,
    trace_draws: u64,
    trace_skipped: u64,
    trace_zero_direct: u64,
    /// Vertex and fragment hashes of the draw being recorded, for GPU timing.
    trace_draw_hashes: (u64, u64),
    trace_failure_details: u32,
    /// `PrepareDraw`'s static set of the draws whose skipping was logged.
    skipped_draws_seen: HashSet<(u64, u64, &'static str)>,

    /// 3rd GPU thread (`GPURender`) disjoint resources and SPSC follower host.
    unlend_capture: GuestDescriptorQueue,
    render_uniforms: Option<RenderUniformResolver>,
    render_list_pages: SharedListPages,
    render_retired_list_copies: Vec<(u64, StagingBufferRef)>,
    render_flush_flags: Flags,
    urgent_flush_requested: Arc<AtomicBool>,
    urgent_fence_release: Arc<AtomicBool>,
    render_wake_flag: Arc<AtomicBool>,
    /// True while `"GPURender"` exclusively owns `scheduler` and `fence_manager` (`render_flush_active`,
    /// The upstream reference `gpu_split.h:975`); cleared by `drain_render_follower` before any lent op on `GPUBack`.
    render_flush_active: Arc<AtomicBool>,
    /// Serializes idle `GPURender` wake/before-sleep hooks against `drain_render_follower`.
    render_wake_lock: Arc<Mutex<()>>,
    posted_fence_playing: bool,
    query_sync_owed: Arc<AtomicBool>,
    query_pre_resolved_active: bool,
    query_pre_resolved_pages: FastHashMap<DAddr, (vk::Buffer, u64)>,
    /// Single-entry cache for the hottest pre-resolved query page on `GPUBack`.
    last_query_page: (DAddr, vk::Buffer, u64, u64, u64, u64),
    active_render_view: Option<(i32, Box<Maxwell3D>, u64)>,
    render_views: FastHashMap<i32, (Box<Maxwell3D>, u64)>,
    render_view_checkout_epoch: u64,
    render_back_invalidation_pending: bool,
    render_kepler_dummy: Option<Box<KeplerCompute>>,
    null_buffer_address: vk::DeviceAddress,
    render_follower: Option<RenderFollowerHost>,
    unlend_sequence: u64,
    unlent_frame_ticks: u64,
    host_conditional_may_be_set: bool,
    unlent_vb_engine: *const Maxwell3D,
    /// Deferred `StateTracker` channel flags pointer from an unlent `BindChannel`, applied when
    /// `GPURender` next drains back to `GPUBack`.
    pending_channel_flags: *mut Flags,
    unlent_lookup: UnlentLookup,
    owed_clean: OwedCleanCache,
    unlent_cpu_pages: Vec<DAddr>,
    unlent_cb_applied: Vec<(DAddr, usize)>,
    unlent_tex_writes: Vec<(DAddr, u64)>,
    clean_inval: CleanInvalCache,
    free_arenas: Vec<CommandArena>,
    unlent_stats: UnlentStats,
}

const CLEAN_INVAL_TABLE_SIZE: usize = 1024;

#[derive(Clone, Copy)]
struct OwedCleanCache {
    pipeline: usize,
    owed_serial: u64,
    map_serial: u64,
    engine: *const Maxwell3D,
    cbuf_count: u8,
    cbufs: [(u64, u32); 8],
}

impl Default for OwedCleanCache {
    fn default() -> Self {
        Self {
            pipeline: 0,
            owed_serial: u64::MAX,
            map_serial: u64::MAX,
            engine: std::ptr::null(),
            cbuf_count: u8::MAX,
            cbufs: [(0, 0); 8],
        }
    }
}

#[derive(Clone, Copy, Default)]
struct CleanInvalEntry {
    page: DAddr,
    epoch: u32,
}

/// The upstream reference `CleanInvalTable` (`vk_rasterizer.cpp:5201-5240`): direct-mapped cache of single-page
/// ranges verified clean of `PipelineCache`, `TextureCache`, `QueryCache`, and GPU-written pages
/// at the current `(pipe_gen, tex_gen, qry_gen, gpu_gen)` epoch.
struct CleanInvalCache {
    gens: (u64, u64, u64, u64),
    epoch: u32,
    table: Box<[CleanInvalEntry; CLEAN_INVAL_TABLE_SIZE]>,
}

impl Default for CleanInvalCache {
    fn default() -> Self {
        Self {
            gens: (u64::MAX, u64::MAX, u64::MAX, u64::MAX),
            epoch: 0,
            table: Box::new([CleanInvalEntry::default(); CLEAN_INVAL_TABLE_SIZE]),
        }
    }
}

impl CleanInvalCache {
    #[inline]
    fn slot(page_idx: DAddr) -> usize {
        ((page_idx ^ (page_idx >> 7)) as usize) & (CLEAN_INVAL_TABLE_SIZE - 1)
    }

    #[inline]
    fn refresh(&mut self, gens: (u64, u64, u64, u64)) -> u32 {
        if self.gens != gens {
            self.gens = gens;
            self.epoch = self.epoch.wrapping_add(1);
            if self.epoch == 0 {
                self.table.fill(CleanInvalEntry::default());
                self.epoch = 1;
            }
        }
        self.epoch
    }

    #[inline]
    fn is_clean_one(&self, epoch: u32, addr: DAddr, size: u64) -> bool {
        if addr == 0 || size == 0 {
            return true;
        }
        let page_idx = addr >> DEVICE_PAGEBITS;
        if page_idx != ((addr + size - 1) >> DEVICE_PAGEBITS) {
            return false;
        }
        let entry = self.table[Self::slot(page_idx)];
        entry.epoch == epoch && entry.page == page_idx
    }

    #[inline]
    fn mark_clean_one(&mut self, epoch: u32, addr: DAddr, size: u64) {
        if addr == 0 || size == 0 {
            return;
        }
        let page_idx = addr >> DEVICE_PAGEBITS;
        if page_idx != ((addr + size - 1) >> DEVICE_PAGEBITS) {
            return;
        }
        self.table[Self::slot(page_idx)] = CleanInvalEntry { page: page_idx, epoch };
    }

    #[inline]
    fn all_clean_usize(&self, epoch: u32, list: &[(DAddr, usize)]) -> bool {
        for &(addr, size) in list {
            if addr == 0 || size == 0 {
                continue;
            }
            let page_idx = addr >> DEVICE_PAGEBITS;
            if page_idx != ((addr + size as u64 - 1) >> DEVICE_PAGEBITS) {
                return false;
            }
            let entry = self.table[Self::slot(page_idx)];
            if entry.epoch != epoch || entry.page != page_idx {
                return false;
            }
        }
        true
    }

    #[inline]
    fn mark_clean_usize(&mut self, epoch: u32, list: &[(DAddr, usize)]) {
        for &(addr, size) in list {
            if addr == 0 || size == 0 {
                continue;
            }
            let page_idx = addr >> DEVICE_PAGEBITS;
            if page_idx != ((addr + size as u64 - 1) >> DEVICE_PAGEBITS) {
                continue;
            }
            self.table[Self::slot(page_idx)] = CleanInvalEntry { page: page_idx, epoch };
        }
    }

    #[inline]
    fn all_clean_u64(&self, epoch: u32, list: &[(DAddr, u64)]) -> bool {
        for &(addr, size) in list {
            if addr == 0 || size == 0 {
                continue;
            }
            let page_idx = addr >> DEVICE_PAGEBITS;
            if page_idx != ((addr + size - 1) >> DEVICE_PAGEBITS) {
                return false;
            }
            let entry = self.table[Self::slot(page_idx)];
            if entry.epoch != epoch || entry.page != page_idx {
                return false;
            }
        }
        true
    }

    #[inline]
    fn mark_clean_u64(&mut self, epoch: u32, list: &[(DAddr, u64)]) {
        for &(addr, size) in list {
            if addr == 0 || size == 0 {
                continue;
            }
            let page_idx = addr >> DEVICE_PAGEBITS;
            if page_idx != ((addr + size - 1) >> DEVICE_PAGEBITS) {
                continue;
            }
            self.table[Self::slot(page_idx)] = CleanInvalEntry { page: page_idx, epoch };
        }
    }
}

#[derive(Clone, Copy)]
struct UnlentLookup {
    engine: *const Maxwell3D,
    lookups: u64,
    topology: maxwell::PrimitiveTopology,
}

impl Default for UnlentLookup {
    fn default() -> Self {
        Self { engine: std::ptr::null(), lookups: 0, topology: maxwell::PrimitiveTopology::Points }
    }
}

#[derive(Clone, Copy)]
#[repr(usize)]
enum LendReason {
    Disabled,
    Mode,
    Topology,
    CpuWrites,
    FlushCaching,
    NotBuilt,
    ListOwed,
    Repack,
    Count,
}

const LEND_REASON_NAMES: [&str; LendReason::Count as usize] = [
    "disabled",
    "mode",
    "topology",
    "cpu_writes",
    "flush_caching",
    "not_built",
    "list_owed",
    "repack",
];

const DISPATCH_LEND_REASON_NAMES: [&str; 7] =
    ["disabled", "mode", "cpu_writes", "flush_caching", "list_slot", "grid_dim", "pipeline"];

const QUERY_REJECT_NAMES: [&str; 6] =
    ["disabled", "type", "fence_type", "fence_postable", "read_back", "fence_buf_sync"];

const WFI_REJECT_NAMES: [&str; 2] = ["disabled", "query_sync_owed"];

const FENCE_REJECT_NAMES: [&str; 6] =
    ["disabled", "delay_setting", "query_sync_owed", "uncommitted_buf", "cpu_writes", "gather"];

const CLEAR_LEND_REASON_NAMES: [&str; 5] =
    ["disabled", "cpu_writes", "volume", "zero_clear", "flush_caching"];

#[derive(Default)]
struct UnlentStats {
    unlent_draws: u64,
    lent_draws: u64,
    unlent_clears: u64,
    lent_clears: u64,
    unlent_dispatches: u64,
    lent_dispatches: u64,
    draw_lend_reasons: [u64; LendReason::Count as usize],
    clear_lend_reasons: [u64; 5],
    dispatch_lend_reasons: [u64; 7],
    query_reject_reasons: [u64; 6],
    wfi_reject_reasons: [u64; 2],
    fence_reject_reasons: [u64; 6],
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum RenderPacketKind {
    #[default]
    Empty,
    Draw,
    Clear,
    Dispatch,
    BindChannel,
    QueryReset,
    QueryReport,
    FragmentBarrier,
    WaitForIdle,
    FlushCommands,
    FlushDeferred,
    FlushDeferredIfDue,
    SyncOperation,
    SignalFence,
    SignalReference,
    TextureWrites,
    InvalidateRanges,
    InlineUpload,
    ListWords,
    UnlentReadDownload,
    SurfaceCopy,
    DmaCopyTexture,
    TickFrameRender,
    BeginConditionalRendering,
    EndConditionalRendering,
}

#[derive(Default)]
struct PostedConditionalRendering {
    commands: CommandArena,
    stamp: u64,
    buffer: vk::Buffer,
    offset: vk::DeviceSize,
    is_equal: bool,
    compare_to_zero: bool,
    direct: bool,
}

struct PostedDmaCopyTexture {
    commands: CommandArena,
    stamp: u64,
    src_address: GPUVAddr,
    dest_address: GPUVAddr,
    amount: u64,
    touches_textures: bool,
    gpu_written: Vec<(DAddr, usize)>,
    list_copies: Vec<Nx2UnlentListCopy>,
}

struct PostedSurfaceCopy {
    src: fermi::Surface,
    dst: fermi::Surface,
    copy_config: fermi::Config,
}

#[derive(Default)]
struct PostedInlineUpload {
    commands: CommandArena,
    stamp: u64,
    addr: DAddr,
    size: u64,
    query: bool,
    uploaded: bool,
}

#[derive(Default)]
struct PostedListWords {
    commands: CommandArena,
    stamp: u64,
}

struct PostedReadDownload {
    addr: DAddr,
    size: u64,
    download: Nx2UnlentReadDownload,
}

#[derive(Clone, Copy)]
struct PostedQueryReport {
    gpu_addr: GPUVAddr,
    cpu_addr: DAddr,
    asid: usize,
    counter_type: QueryType,
    flags: QueryPropertiesFlags,
    payload: u32,
    subreport: u32,
    skip_buffer_sync: bool,
    pre_resolved: Option<(DAddr, vk::Buffer, u64)>,
    cpu_written_timestamp: Option<u64>,
}

impl Default for PostedQueryReport {
    fn default() -> Self {
        Self {
            gpu_addr: 0,
            cpu_addr: 0,
            asid: 0,
            counter_type: QueryType::Payload,
            flags: QueryPropertiesFlags(0),
            payload: 0,
            subreport: 0,
            skip_buffer_sync: false,
            pre_resolved: None,
            cpu_written_timestamp: None,
        }
    }
}

#[derive(Clone, Copy)]
struct UnlentIndirectDraw {
    buffer: vk::Buffer,
    offset: u64,
    count_buffer: vk::Buffer,
    count_offset: u64,
    max_draws: u32,
    stride: u32,
    is_indexed: bool,
    include_count: bool,
    is_byte_count: bool,
}

struct UnlentDraw {
    channel_id: i32,
    gpu_memory: Option<Arc<MemoryManager>>,
    pipeline: *mut GraphicsPipeline,
    params: DrawParams,
    is_indexed: bool,
    indirect: Option<UnlentIndirectDraw>,
    half: GraphicsBackHalf,
}

impl Default for UnlentDraw {
    fn default() -> Self {
        Self {
            channel_id: -1,
            gpu_memory: None,
            pipeline: std::ptr::null_mut(),
            params: DrawParams::default(),
            is_indexed: false,
            indirect: None,
            half: GraphicsBackHalf::default(),
        }
    }
}

// SAFETY: `pipeline` points to a heap-boxed `GraphicsPipeline` owned by `PipelineCache`, accessed
// exclusively by `GPURender` while unlent packets are in flight.
unsafe impl Send for UnlentDraw {}

#[derive(Default)]
struct UnlentClear {
    channel_id: i32,
    gpu_memory: Option<Arc<MemoryManager>>,
    layer_count: u32,
}

struct UnlentDispatch {
    channel_id: i32,
    gpu_memory: Option<Arc<MemoryManager>>,
    pipeline: *mut ComputePipeline,
    tic: DescriptorTable,
    tsc: DescriptorTable,
    launch_description: LaunchParams,
    grid: [u32; 3],
    indirect: bool,
    indirect_buffer: vk::Buffer,
    indirect_offset: vk::DeviceSize,
    written_storage_buffers: ComputeStorageWrites,
    list_copies: Vec<Nx2UnlentListCopy>,
    early_download: Option<Nx2UnlentReadDownload>,
    half: ComputeBackHalf,
}

impl Default for UnlentDispatch {
    fn default() -> Self {
        Self {
            channel_id: -1,
            gpu_memory: None,
            pipeline: std::ptr::null_mut(),
            tic: DescriptorTable::default(),
            tsc: DescriptorTable::default(),
            launch_description: LaunchParams::default(),
            grid: [0; 3],
            indirect: false,
            indirect_buffer: vk::Buffer::null(),
            indirect_offset: 0,
            written_storage_buffers: ComputeStorageWrites::new(),
            list_copies: Vec::new(),
            early_download: None,
            half: ComputeBackHalf::default(),
        }
    }
}

// SAFETY: `pipeline` points to a heap-boxed `ComputePipeline` owned by `PipelineCache`, accessed
// exclusively by `GPURender` while unlent packets are in flight.
unsafe impl Send for UnlentDispatch {}

#[derive(Default)]
struct RenderSlot {
    kind: RenderPacketKind,
    channel_id: i32,
    /// Shared across `Draw` and `Clear` packets to keep each ring slot compact in L2 cache.
    view: nx2_render_view::Packet,
    draw: UnlentDraw,
    clear: UnlentClear,
    dispatch: UnlentDispatch,
    texture_writes: Vec<(DAddr, u64)>,
    inval_textures: bool,
    inval_queries: bool,
    inline_upload: PostedInlineUpload,
    list_words: PostedListWords,
    unlent_read_download: Option<PostedReadDownload>,
    surface_copy: Option<PostedSurfaceCopy>,
    dma_copy_texture: Option<PostedDmaCopyTexture>,
    query_report: PostedQueryReport,
    conditional_rendering: PostedConditionalRendering,
    fence_op: Option<Operation>,
}

struct RenderFollowerHost {
    sender: Sender<RenderSlot, ()>,
    thread: Option<JoinHandle<()>>,
    wake: Arc<WakeSignal>,
}

/// Raw pointer wrapper passed to the `"GPURender"` thread (lives strictly inside `Box<RasterizerVulkan>`).
struct SendRasterizerPtr(*mut RasterizerVulkan);

// SAFETY: `RasterizerVulkan` lives in a stable `Box` inside `RendererVulkan`; `GPUBack` and
// `GPURender` access strictly disjoint fields while packets are in flight, and `GPURender` is
// joined before `RasterizerVulkan` is dropped.
unsafe impl Send for SendRasterizerPtr {}

/// Restores `StateTracker`'s dirty-flag pointer on scope exit when `GPURender` finishes a packet.
struct SwapFlagsGuard {
    state_tracker: *mut StateTracker,
    prev: *mut Flags,
}

impl Drop for SwapFlagsGuard {
    fn drop(&mut self) {
        // SAFETY: `state_tracker` outlives the guard and `prev` was saved by `swap_flags`.
        unsafe {
            let _ = (*self.state_tracker).swap_flags(self.prev);
        }
    }
}

fn render_follower_enabled() -> bool {
    static ENABLED: LazyLock<bool> =
        LazyLock::new(|| env_first("NX2EMU_RENDER_FOLLOWER") != Some(b'0'));
    *ENABLED
}

/// NX2EMU_NO_MESH=1: skip task/mesh draws as before they were supported (A/B comparisons).
/// NX2EMU_NO_MESH_FILE=<path>: skip them while that file exists (checked every 1024 draws),
/// to compare the same scene with and without them in one run.
fn mesh_draws_disabled() -> bool {
    static NO_MESH_ALWAYS: LazyLock<bool> =
        LazyLock::new(|| std::env::var_os("NX2EMU_NO_MESH").is_some());
    static NO_MESH_FILE: LazyLock<Option<std::ffi::OsString>> =
        LazyLock::new(|| std::env::var_os("NX2EMU_NO_MESH_FILE"));
    static NO_MESH: AtomicBool = AtomicBool::new(false);
    static NO_MESH_CHECK: AtomicU64 = AtomicU64::new(0);
    if let Some(file) = &*NO_MESH_FILE
        && NO_MESH_CHECK.fetch_add(1, Ordering::Relaxed) % 1024 == 0
    {
        NO_MESH.store(std::path::Path::new(file).exists(), Ordering::Relaxed);
    }
    if NO_MESH_FILE.is_some() { NO_MESH.load(Ordering::Relaxed) } else { *NO_MESH_ALWAYS }
}

// SAFETY: the raw pointers name pipelines, which the pipeline cache of the same rasterizer owns, and engines, which are only
// compared. Whoever has the rasterizer has all of it: a lock is around it where two threads use it.
unsafe impl Send for RasterizerVulkan {}

/// The parts that the query cache works with, beside the rest of the rasterizer.
macro_rules! query_context {
    ($self:expr, $maxwell3d:expr) => {
        QueryContext {
            device_memory: &$self.device_memory,
            buffer_cache: Some(&mut $self.buffer_cache),
            buffer_cache_runtime: Some(&mut $self.buffer_cache_runtime),
            device: &$self.device,
            memory_allocator: &$self.memory_allocator,
            state_tracker: &mut $self.state_tracker,
            scheduler: &mut $self.scheduler,
            staging_pool: &mut $self.staging_pool,
            guest_descriptor_queue: &mut $self.guest_descriptor_queue,
            compute_pass_descriptor_queue: &mut $self.compute_pass_descriptor_queue,
            descriptor_pool: &mut $self.descriptor_pool,
            gpu: &$self.gpu,
            maxwell3d: $maxwell3d,
            uncommitted_operations: &mut $self.fence_manager.uncommitted_operations,
        }
    };
}

macro_rules! query_context_render {
    ($self:expr, $maxwell3d:expr) => {
        QueryContext {
            device_memory: &$self.device_memory,
            buffer_cache: None,
            buffer_cache_runtime: None,
            device: &$self.device,
            memory_allocator: &$self.memory_allocator,
            state_tracker: &mut $self.state_tracker,
            scheduler: &mut $self.scheduler,
            staging_pool: &mut $self.staging_pool,
            guest_descriptor_queue: &mut $self.guest_descriptor_queue,
            compute_pass_descriptor_queue: &mut $self.compute_pass_descriptor_queue,
            descriptor_pool: &mut $self.descriptor_pool,
            gpu: &$self.gpu,
            maxwell3d: $maxwell3d,
            uncommitted_operations: &mut $self.fence_manager.uncommitted_operations,
        }
    };
}

macro_rules! queries_render {
    ($self:expr, $maxwell3d:expr, $function:ident($($argument:expr),* $(,)?)) => {
        $self.query_cache.$function(
            &mut $self.query_cache_runtime,
            &mut query_context_render!($self, $maxwell3d)
            $(, $argument)*
        )
    };
}

/// A function of the query cache: with its runtime and what that reaches.
macro_rules! queries {
    ($self:expr, $maxwell3d:expr, $function:ident($($argument:expr),* $(,)?)) => {
        $self.query_cache.$function(
            &mut $self.query_cache_runtime,
            &mut query_context!($self, $maxwell3d)
            $(, $argument)*
        )
    };
}

impl RasterizerVulkan {
    const MAX_TEXTURES: usize = 192;
    const MAX_IMAGES: usize = 48;
    const MAX_IMAGE_VIEWS: usize = Self::MAX_TEXTURES + Self::MAX_IMAGES;

    #[must_use]
    pub fn new(
        gpu: Gpu,
        device_memory: Arc<MaxwellDeviceMemoryManager>,
        device: Arc<Device>,
        memory_allocator: Arc<MemoryAllocator>,
        mut state_tracker: StateTracker,
        mut scheduler: Scheduler,
        sparse_regions: Arc<SparseRegions>,
    ) -> Self {
        let mut staging_pool = StagingBufferPool::new(
            &device,
            &memory_allocator,
            &scheduler,
            None,
            if scheduler.buffer_arena_enabled() { 2 } else { 1 },
        );
        let unlend_capture = GuestDescriptorQueue::new_capture(&device);
        let mut descriptor_pool = DescriptorPool::new(&device, &mut scheduler);
        let mut guest_descriptor_queue = GuestDescriptorQueue::new(
            &device,
            GuestDescriptorQueue::GUEST_FRAME_PAYLOAD_SIZE,
            device.is_ext_descriptor_buffer_supported(),
        );
        let mut compute_pass_descriptor_queue = ComputePassDescriptorQueue::new(
            &device,
            ComputePassDescriptorQueue::COMPUTE_FRAME_PAYLOAD_SIZE,
            false,
        );
        let mut descriptor_buffer_ring = DescriptorBufferRing::new(&device, &memory_allocator);
        let bindless_heap =
            BindlessHeap::new(&device, &memory_allocator, scheduler.get_master_semaphore());
        let mut blit_image =
            BlitImageHelper::new(&device, &mut scheduler, &mut state_tracker, &mut descriptor_pool);
        let mut render_pass_cache = RenderPassCache::new(&device);
        let mut texture_cache_runtime = TextureCacheRuntime::new(
            &device,
            &mut scheduler,
            &memory_allocator,
            &mut staging_pool,
            &mut blit_image,
            &mut render_pass_cache,
            &mut descriptor_pool,
            &mut compute_pass_descriptor_queue,
            sparse_regions,
        );
        texture_cache_runtime
            .set_bindless_registry(bindless_heap.as_ref().map(|h| Arc::clone(h.registry())));
        let mut texture_cache = TextureCache::new(
            &mut vk_texture_cache::Runtime {
                this: &mut texture_cache_runtime,
                scheduler: &mut scheduler,
                state_tracker: &mut state_tracker,
                memory_allocator: &memory_allocator,
                staging_pool: &mut staging_pool,
                blit_image: &mut blit_image,
                render_pass_cache: &mut render_pass_cache,
                descriptor_pool: &mut descriptor_pool,
                compute_pass_descriptor_queue: &mut compute_pass_descriptor_queue,
                flush: None,
            },
            device_memory.clone(),
        );
        let mut buffer_cache_runtime = BufferCacheRuntime::new(
            &device,
            &memory_allocator,
            &mut scheduler,
            &mut staging_pool,
            &mut guest_descriptor_queue,
            &mut compute_pass_descriptor_queue,
            &mut descriptor_pool,
        );
        let mut buffer_cache = BufferCache::new(
            device_memory.clone(),
            &mut vk_buffer_cache::Runtime {
                this: &mut buffer_cache_runtime,
                memory_allocator: &memory_allocator,
                scheduler: Some(&mut scheduler),
                state_tracker: Some(&mut state_tracker),
                staging_pool: Some(&mut staging_pool),
                guest_descriptor_queue: &mut guest_descriptor_queue,
                compute_pass_descriptor_queue: Some(&mut compute_pass_descriptor_queue),
                descriptor_pool: Some(&mut descriptor_pool),
            },
        );
        buffer_cache.set_image_read_trap_guards(
            Arc::clone(&texture_cache.gpu_modified_page_filter),
            Arc::clone(&texture_cache.async_overlap_page_filter),
        );
        let mut uncommitted_operations = OperationList::new();
        let mut query_cache_runtime = QueryCacheRuntime::new(&mut QueryContext {
            device_memory: &device_memory,
            buffer_cache: Some(&mut buffer_cache),
            buffer_cache_runtime: Some(&mut buffer_cache_runtime),
            device: &device,
            memory_allocator: &memory_allocator,
            state_tracker: &mut state_tracker,
            scheduler: &mut scheduler,
            staging_pool: &mut staging_pool,
            guest_descriptor_queue: &mut guest_descriptor_queue,
            compute_pass_descriptor_queue: &mut compute_pass_descriptor_queue,
            descriptor_pool: &mut descriptor_pool,
            gpu: &gpu,
            maxwell3d: None,
            uncommitted_operations: &mut uncommitted_operations,
        });
        let query_cache = QueryCache::new(&mut query_cache_runtime);
        let pipeline_cache = PipelineCache::new(
            &device_memory,
            &device,
            &mut scheduler,
            &mut descriptor_pool,
            &mut guest_descriptor_queue,
            &mut descriptor_buffer_ring,
            bindless_heap.as_ref().map(|h| Arc::clone(h.shared())),
            &mut render_pass_cache,
            &mut buffer_cache,
            &mut texture_cache,
        );
        let mut fence_manager = FenceManager::new(&device);
        fence_manager.uncommitted_operations = uncommitted_operations;

        scheduler.set_render_pass_cache(&render_pass_cache);
        scheduler.set_query_cache(query_cache_runtime.segments().clone());
        {
            let gpu = gpu.clone();
            let device_memory = device_memory.clone();
            buffer_cache.set_pending_cpu_writes(Box::new(
                move |callback: &mut dyn FnMut(DAddr, usize)| {
                    gpu.for_each_pending_cpu_write(&device_memory, callback);
                },
            ));
        }
        {
            // The third condition of C++, that no list word is owed, is the buffer cache's own to ask: the slots are in its
            // runtime.
            let texture_pages = texture_cache.page_filter.clone();
            let query_pages = query_cache.page_filter.clone();
            buffer_cache.set_read_run_page_filter(Box::new(move |addr: DAddr, size: u64| {
                !texture_pages.any(addr, size) && !query_pages.any(addr, size)
            }));
        }
        {
            let gpu = gpu.clone();
            let device_memory = device_memory.clone();
            texture_cache.set_pending_cpu_writes(Box::new(
                move |callback: &mut dyn FnMut(DAddr, usize)| {
                    gpu.for_each_pending_cpu_write(&device_memory, callback);
                },
            ));
        }

        let mut dynamic_state_mask = Flags::ZERO;
        // Core dynamic state flags always checked and cleared by `update_dynamic_states_impl`.
        for flag in [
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
            common_dirty::RescaleViewports,
            common_dirty::RescaleScissors,
            common_dirty::DepthBiasGlobal,
        ] {
            dynamic_state_mask.set(flag as usize);
        }
        if device.is_ext_extended_dynamic_state_supported() {
            for flag in [
                Dirty::CullMode,
                Dirty::DepthCompareOp,
                Dirty::FrontFace,
                Dirty::StencilOp,
                Dirty::StateEnable,
                Dirty::DepthBoundsEnable,
                Dirty::DepthTestEnable,
                Dirty::DepthWriteEnable,
                Dirty::StencilTestEnable,
            ] {
                dynamic_state_mask.set(flag as usize);
            }
        }
        if device.is_ext_extended_dynamic_state2_supported() {
            for flag in [
                Dirty::PrimitiveRestartEnable,
                Dirty::RasterizerDiscardEnable,
                Dirty::DepthBiasEnable,
            ] {
                dynamic_state_mask.set(flag as usize);
            }
        }
        if device.is_ext_extended_dynamic_state2_extras_supported() {
            dynamic_state_mask.set(Dirty::LogicOp as usize);
        }
        if device.is_ext_extended_dynamic_state3_enables_supported() {
            for flag in [
                Dirty::LogicOpEnable,
                Dirty::DepthClampEnable,
                Dirty::LineStippleEnable,
                Dirty::ConservativeRasterizationMode,
                Dirty::AlphaToCoverageEnable,
                Dirty::AlphaToOneEnable,
            ] {
                dynamic_state_mask.set(flag as usize);
            }
            if device.is_ext_line_rasterization_supported() {
                dynamic_state_mask.set(Dirty::LineRasterizationMode as usize);
            }
        }
        if device.is_ext_extended_dynamic_state3_blending_supported() {
            for flag in
                [Dirty::Blending, Dirty::BlendEnable, Dirty::BlendEquations, Dirty::ColorMask]
            {
                dynamic_state_mask.set(flag as usize);
            }
        } else if device.is_ext_color_write_enable_supported() {
            dynamic_state_mask.set(Dirty::ColorMask as usize);
        }
        let non_vertex_dynamic_state_mask = dynamic_state_mask;
        if device.is_ext_vertex_input_dynamic_state_supported() {
            dynamic_state_mask.set(Dirty::VertexInput as usize);
            for i in 0..NUM_VERTEX_ATTRIBUTES {
                dynamic_state_mask.set(Dirty::VertexAttribute0 as usize + i);
            }
            for i in 0..NUM_VERTEX_ARRAYS {
                dynamic_state_mask.set(Dirty::VertexBinding0 as usize + i);
            }
        }

        // Exact Maxwell3D register bitmask read by `ShaderCache::refresh_stages` and
        // `FixedPipelineState::refresh` (upstream `vk_rasterizer.cpp:700-831`).
        let vulkan_key_mask = {
            use std::mem::offset_of;
            let features = *pipeline_cache.features();
            let mut mask: nx2_render_view::KeyMaskArray = [0; nx2_render_view::MASK_WORDS];
            let mut set_regs = |first: usize, count: usize| {
                for i in first..(first + count).min(nx2_gpu::engines::maxwell_3d::NUM_REGS) {
                    mask[i / 64] |= 1u64 << (i % 64);
                }
            };
            macro_rules! reg_idx {
                ($($field:tt)+) => {
                    offset_of!(maxwell::Regs, $($field)+) / size_of::<u32>()
                };
            }
            // ShaderCache::refresh_stages
            set_regs(
                reg_idx!(program_region),
                size_of::<maxwell::ProgramRegion>() / size_of::<u32>(),
            );
            set_regs(
                reg_idx!(pipelines),
                size_of::<[maxwell::Pipeline; nx2_gpu::engines::maxwell_3d::MAX_SHADER_PROGRAM]>()
                    / size_of::<u32>(),
            );
            set_regs(reg_idx!(rasterize_enable), 1);
            set_regs(maxwell::MESH_CONTROL, 4);
            // FixedPipelineState::refresh (unconditional fields)
            set_regs(reg_idx!(transform_feedback_enabled), 1);
            set_regs(reg_idx!(depth_mode), 1);
            set_regs(reg_idx!(polygon_mode_front), 1);
            set_regs(reg_idx!(tessellation.params), 1);
            set_regs(reg_idx!(patch_vertices), 1);
            set_regs(reg_idx!(anti_alias_samples_mode), 1);
            set_regs(reg_idx!(blend), size_of::<maxwell::Blend>() / size_of::<u32>());
            set_regs(reg_idx!(blend_per_target_enabled), 1);
            set_regs(
                reg_idx!(blend_per_target),
                size_of::<maxwell::BlendPerTarget>() / size_of::<u32>(),
            );
            set_regs(reg_idx!(alpha_test_enabled), 1);
            set_regs(reg_idx!(alpha_test_func), 1);
            set_regs(reg_idx!(alpha_test_ref), 1);
            set_regs(reg_idx!(mandated_early_z), 1);
            set_regs(reg_idx!(zeta_enable), 1);
            set_regs(reg_idx!(zeta.format), 1);
            set_regs(reg_idx!(window_origin), 1);
            set_regs(reg_idx!(provoking_vertex), 1);
            set_regs(reg_idx!(conservative_raster_enable), 1);
            set_regs(reg_idx!(offset_render_target_index_by_viewport_index), 1);
            set_regs(reg_idx!(line_anti_alias_enable), 1);
            set_regs(reg_idx!(anti_alias_alpha_control), 1);
            set_regs(reg_idx!(depth_bounds), 2);
            set_regs(reg_idx!(line_stipple_params), 1);
            let rt_stride = size_of::<maxwell::RenderTargetConfig>() / size_of::<u32>();
            let rt_format_off = offset_of!(maxwell::RenderTargetConfig, format) / size_of::<u32>();
            for i in 0..NUM_RENDER_TARGETS {
                set_regs(reg_idx!(rt) + rt_format_off + i * rt_stride, 1);
            }
            set_regs(reg_idx!(point_size), 1);
            set_regs(
                reg_idx!(vertex_attrib_format),
                size_of::<[maxwell::VertexAttribute; maxwell::NUM_VERTEX_ATTRIBUTES]>()
                    / size_of::<u32>(),
            );
            let vp_stride = size_of::<maxwell::ViewportTransform>() / size_of::<u32>();
            let vp_swizzle_off = offset_of!(maxwell::ViewportTransform, swizzle) / size_of::<u32>();
            for i in 0..maxwell::NUM_VIEWPORTS {
                set_regs(reg_idx!(viewport_transform) + vp_swizzle_off + i * vp_stride, 1);
            }
            set_regs(
                reg_idx!(transform_feedback.controls),
                size_of::<
                    [maxwell::transform_feedback::Control; maxwell::NUM_TRANSFORM_FEEDBACK_BUFFERS],
                >() / size_of::<u32>(),
            );
            set_regs(
                reg_idx!(stream_out_layout),
                size_of::<[[maxwell::StreamOutLayout; 32]; maxwell::NUM_TRANSFORM_FEEDBACK_BUFFERS]>(
                ) / size_of::<u32>(),
            );
            // Conditional fields based on Vulkan dynamic state support
            let vs_stride = size_of::<maxwell::VertexStream>() / size_of::<u32>();
            let vs_freq_off = offset_of!(maxwell::VertexStream, frequency) / size_of::<u32>();
            if !features.has_dynamic_vertex_input {
                set_regs(
                    reg_idx!(vertex_stream_instances),
                    size_of::<maxwell::VertexStreamInstances>() / size_of::<u32>(),
                );
                for i in 0..NUM_VERTEX_ARRAYS {
                    set_regs(reg_idx!(vertex_streams) + vs_freq_off + i * vs_stride, 1);
                }
            }
            if !features.has_extended_dynamic_state
                || (!features.has_dynamic_vertex_input && features.has_static_vertex_repack)
            {
                for i in 0..NUM_VERTEX_ARRAYS {
                    set_regs(reg_idx!(vertex_streams) + i * vs_stride, 1);
                }
            }
            if !features.has_extended_dynamic_state {
                set_regs(reg_idx!(gl_front_face), 1);
                set_regs(
                    reg_idx!(stencil_front_op),
                    size_of::<maxwell::StencilOp>() / size_of::<u32>(),
                );
                set_regs(reg_idx!(stencil_two_side_enable), 1);
                set_regs(
                    reg_idx!(stencil_back_op),
                    size_of::<maxwell::StencilOp>() / size_of::<u32>(),
                );
                set_regs(reg_idx!(stencil_enable), 1);
                set_regs(reg_idx!(depth_write_enabled), 1);
                set_regs(reg_idx!(depth_bounds_enable), 1);
                set_regs(reg_idx!(depth_test_enable), 1);
                set_regs(reg_idx!(depth_test_func), 1);
                set_regs(reg_idx!(gl_cull_face), 1);
                set_regs(reg_idx!(gl_cull_test_enabled), 1);
            }
            if !features.has_extended_dynamic_state_2_logic_op {
                set_regs(reg_idx!(logic_op.op), 1);
                if !features.has_extended_dynamic_state_2 {
                    set_regs(reg_idx!(polygon_offset_point_enable), 1);
                    set_regs(reg_idx!(polygon_offset_line_enable), 1);
                    set_regs(reg_idx!(polygon_offset_fill_enable), 1);
                    set_regs(
                        reg_idx!(primitive_restart),
                        size_of::<maxwell::PrimitiveRestart>() / size_of::<u32>(),
                    );
                }
            }
            if !features.has_extended_dynamic_state_3_blend {
                set_regs(
                    reg_idx!(color_mask),
                    size_of::<[maxwell::ColorMask; NUM_RENDER_TARGETS]>() / size_of::<u32>(),
                );
                set_regs(reg_idx!(color_mask_common), 1);
                set_regs(
                    reg_idx!(blend_per_target),
                    size_of::<[maxwell::BlendPerTarget; NUM_RENDER_TARGETS]>() / size_of::<u32>(),
                );
                set_regs(
                    reg_idx!(iterated_blend),
                    size_of::<maxwell::IteratedBlend>() / size_of::<u32>(),
                );
            }
            if !features.has_dynamic_state3_logic_op_enable {
                set_regs(reg_idx!(logic_op.enable), 1);
            }
            if !features.has_dynamic_state3_depth_clamp_enable {
                set_regs(reg_idx!(viewport_clip_control), 1);
            }
            if !features.has_dynamic_state3_line_stipple_enable {
                set_regs(reg_idx!(line_stipple_enable), 1);
            }
            for (word, &watch) in mask.iter_mut().zip(&nx2_render_view::WATCH_MASK) {
                *word &= watch;
            }
            mask
        };

        let render_uniforms = buffer_cache_runtime.take_render_uniform_resolver();
        let render_list_pages = buffer_cache.shared_list_pages();
        Self {
            gpu,
            device_memory,
            device,
            memory_allocator,
            state_tracker,
            bound_channel_id: -1,
            scheduler,
            staging_pool,
            descriptor_pool,
            guest_descriptor_queue,
            compute_pass_descriptor_queue,
            descriptor_buffer_ring,
            bindless_heap,
            blit_image,
            render_pass_cache,
            texture_cache_runtime,
            texture_cache,
            buffer_cache_runtime,
            buffer_cache,
            query_cache_runtime,
            query_cache,
            pipeline_cache,
            accelerate_dma: AccelerateDMA,
            fence_manager,
            draw_counter: 0,
            flush_draw_budget: std::env::var("NX2EMU_FLUSH_DRAWS")
                .ok()
                .and_then(|value| {
                    let parsed = submission_policy::parse_budget(&value);
                    if parsed.is_none() {
                        log_warning!(
                            "Invalid NX2EMU_FLUSH_DRAWS; expected an integer from 1 to {}",
                            u32::MAX
                        );
                    }
                    parsed
                })
                .unwrap_or(submission_policy::DEFAULT_NATIVE_BUDGET),
            last_tfb_enabled: false,
            frame_dump: FrameDump::default(),
            last_launch: (0, Vec::new()),
            last_root_tables: Vec::new(),
            draw_counter_tick: 0,
            render_trace_frame: 0,
            render_trace_draws: 0,
            render_trace_clears: 0,
            pending_native_work: false,
            mesh_draw: false,
            last_color_output_mask: 0,
            last_integer_targets: 0,
            last_target_formats: 0,
            dynamic_state_mask,
            non_vertex_dynamic_state_mask,
            vulkan_key_mask,
            last_repack_dynamic_input: false,
            last_repack_engine: std::ptr::null(),
            mesh_task_probe: MeshTaskProbe::default(),
            mesh_probe: MeshEmulationProbe::default(),
            mesh_arenas: Vec::new(),
            mesh_arena_current: usize::MAX,
            mesh_arena_size: 64 << 20,
            mesh_draw_buffers: Vec::new(),
            mesh_arena_used: false,
            mesh_chunking_logged: false,
            mesh_draw_counts: MeshDrawCounts {
                draws: 0,
                empty: 0,
                total_groups: 0,
                frames: 0,
                frames_drawn: 0,
                last_frame: u64::MAX,
                frame_drawn: false,
            },
            draw_reuse: DrawReuseProbe::default(),
            reusable_draw: ReusableDraw::default(),
            taken_draw: ReusableDraw::default(),
            handle_spans: (0..MAX_SHADER_STAGE)
                .map(|_| std::array::from_fn(|_| DeviceSpans::default()))
                .collect(),
            taken_delta: nx2_fast_draw::Delta::default(),
            taken_delta_unconsumed: false,
            uniform_writes_lost: false,
            fast_draw_stats: FastDrawStats::new(0),
            fast_draw_on: false,
            fast_draw_verify: false,
            fast_draw_restore: false,
            verify_vertex_input: false,
            far_plane_draw: false,
            vertex_input_cache: VertexInputCache::default(),
            input_strides: [0; VertexInputKey::MAX_ENTRIES],
            input_stride_streams: 0,
            vertex_input_synced: false,
            vertex_input_tick: u64::MAX,
            last_vertex_input_state: None,
            recorded_vertex_input: VertexInputState::default(),
            vertex_input_recorded: false,
            pending_zero_clear: None,
            accumulated_invalidations: Vec::new(),
            cached_writes: CachedWrites::default(),
            landed_words: LandedWords::default(),
            zero_clear_bytes: Vec::new(),
            depth_bias_slope_scale: 1.0,
            unclipped_rt_extent: [0; 2],
            trace_rate: RateLimit::default(),
            trace_frame: 0,
            trace_sample_frame: true,
            trace_window_frames: 0,
            trace_draws: 0,
            trace_skipped: 0,
            trace_zero_direct: 0,
            trace_draw_hashes: (0, 0),
            trace_failure_details: 0,
            skipped_draws_seen: HashSet::new(),
            unlend_capture,
            render_uniforms,
            render_list_pages,
            render_retired_list_copies: Vec::new(),
            render_flush_flags: Flags::ZERO,
            urgent_flush_requested: Arc::new(AtomicBool::new(false)),
            urgent_fence_release: Arc::new(AtomicBool::new(false)),
            render_wake_flag: Arc::new(AtomicBool::new(false)),
            render_flush_active: Arc::new(AtomicBool::new(false)),
            render_wake_lock: Arc::new(Mutex::new(())),
            posted_fence_playing: false,
            query_sync_owed: Arc::new(AtomicBool::new(false)),
            query_pre_resolved_active: false,
            query_pre_resolved_pages: FastHashMap::default(),
            last_query_page: (!0, vk::Buffer::null(), 0, 0, 0, 0),
            active_render_view: None,
            render_views: FastHashMap::default(),
            render_view_checkout_epoch: 0,
            render_back_invalidation_pending: false,
            render_kepler_dummy: Some(Box::new(KeplerCompute::default())),
            null_buffer_address: 0,
            render_follower: None,
            unlend_sequence: 0,
            unlent_frame_ticks: 0,
            host_conditional_may_be_set: false,
            unlent_vb_engine: std::ptr::null(),
            pending_channel_flags: std::ptr::null_mut(),
            unlent_lookup: UnlentLookup::default(),
            owed_clean: OwedCleanCache::default(),
            unlent_cpu_pages: Vec::new(),
            unlent_cb_applied: Vec::new(),
            unlent_tex_writes: Vec::new(),
            clean_inval: CleanInvalCache::default(),
            free_arenas: Vec::with_capacity(16),
            unlent_stats: UnlentStats::default(),
        }
    }

    /// Pre-initializes `null_buffer_address` once while single-threaded so `GPURender` can read
    /// it without touching `BufferCacheRuntime`.
    pub fn ensure_null_buffer_address(&mut self) {
        self.null_buffer_address = buffer_runtime!(self).null_buffer_address();
    }

    /// Spawns the `"GPURender"` thread when `NX2EMU_RENDER_FOLLOWER != "0"` and the buffer arena
    /// is enabled. Must only be called once `RasterizerVulkan` resides at a stable heap address.
    pub fn start_render_follower(&mut self) {
        if self.render_follower.is_some()
            || !render_follower_enabled()
            || !self.scheduler.buffer_arena_enabled()
            || !self.buffer_cache_runtime.has_upload_pool()
        {
            return;
        }
        let wake = Arc::new(WakeSignal::new());
        let wake_flag = Arc::clone(&self.render_wake_flag);
        let (sender, mut receiver) =
            nx2_render_follower::follower::<RenderSlot, ()>(nx2_render_follower::Config {
                slots: 512,
                render_wake: Some(Arc::clone(&wake)),
                ..nx2_render_follower::Config::default()
            });
        let ptr = SendRasterizerPtr(std::ptr::from_mut(self));
        match std::thread::Builder::new().name("GPURender".into()).spawn(move || {
            nx2_types::affinity::pin_gpu_render();
            let ptr = ptr;
            loop {
                let kind = receiver.play_next(
                    Some(&wake_flag),
                    || {
                        // Flush any deferred submission or urgent fence release before parking
                        // (`SetRenderFlushHook`, the upstream reference `gpu_split.h:964`), returning any remaining
                        // deferred-flush deadline so `GPURender` never sleeps past a queued flush.
                        // SAFETY: `service_render_wake_idle` holds `render_wake_lock` and checks
                        // `render_flush_active` so it never races with `GPUBack` lent operations.
                        unsafe { (*ptr.0).service_render_wake_idle(true) }
                    },
                    |entry| {
                        if let Entry::Packet(slot) = entry {
                            // SAFETY: `GPUBack` and `GPURender` touch strictly disjoint fields
                            // while packets are in flight, and `stop_render_follower` joins before
                            // drop. Catch unwinds so `play_next` always advances `played` and
                            // wakes `GPUBack` instead of hanging shutdown.
                            let res =
                                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
                                    (*ptr.0).play_render_slot(slot);
                                }));
                            if let Err(payload) = res {
                                let msg = payload
                                    .downcast_ref::<&str>()
                                    .copied()
                                    .or_else(|| {
                                        payload.downcast_ref::<String>().map(String::as_str)
                                    })
                                    .unwrap_or("unknown panic");
                                log_error!(
                                    "GPURender panicked while playing an unlent packet: {msg}"
                                );
                                if matches!(slot.kind, RenderPacketKind::Draw) {
                                    // SAFETY: `render_uniforms` is exclusively owned by `GPURender`.
                                    unsafe {
                                        if let Some(resolver) = &(*ptr.0).render_uniforms {
                                            resolver.release_inline(slot.draw.half.inline_ring_end);
                                        }
                                    }
                                } else if matches!(slot.kind, RenderPacketKind::Dispatch) {
                                    // SAFETY: `render_uniforms` is exclusively owned by `GPURender`.
                                    unsafe {
                                        if let Some(resolver) = &(*ptr.0).render_uniforms {
                                            resolver
                                                .release_inline(slot.dispatch.half.inline_ring_end);
                                        }
                                    }
                                }
                                slot.kind = RenderPacketKind::Empty;
                            }
                        }
                    },
                );
                if kind == Kind::Wake {
                    wake_flag.store(false, Ordering::SeqCst);
                    // SAFETY: `service_render_wake_idle` holds `render_wake_lock` and checks
                    // `render_flush_active` so it never races with `GPUBack` lent operations.
                    unsafe {
                        (*ptr.0).service_render_wake_idle(false);
                    }
                    continue;
                }
                if kind == Kind::Stop {
                    break;
                }
            }
        }) {
            Ok(handle) => {
                // Full fast draws stay off while unlent draws run on GPURender, while uniform
                // delta tracking stays on for BufferCache::BeginGraphicsUniforms (the upstream reference
                // `gpu_split.cpp:419-420`). Leaving G_ENABLED=true without note_handles_read()
                // forced SeqCst fences on guest writes and broke UniformKeep on identical CB writes.
                self.fast_draw_restore = nx2_fast_draw::G_ENABLED.swap(false, Ordering::Relaxed);
                nx2_fast_draw::G_UNIFORM_DELTA.store(true, Ordering::Relaxed);
                self.render_follower =
                    Some(RenderFollowerHost { sender, thread: Some(handle), wake });
            }
            Err(error) => {
                log_warning!("Failed to spawn GPURender thread: {error}");
            }
        }
    }

    /// Shared urgent-flush flag set by the front thread when a deferred list-copy tick is still
    /// unsubmitted on `GPURender`.
    #[must_use]
    pub fn urgent_flush_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.urgent_flush_requested)
    }

    /// Shared urgent fence-release flag set by `GPUFencingThread` so `GPURender` releases
    /// signaled GPU fences right after the next packet instead of queuing behind buffered draws.
    #[must_use]
    pub fn urgent_fence_release_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.urgent_fence_release)
    }

    /// Combined wake flag checked by `GPURender`'s `play_next` so `Front` and `GPUFencingThread`
    /// can wake a sleeping `GPURender` directly without hopping through `GPUBack`.
    #[must_use]
    pub fn render_wake_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.render_wake_flag)
    }

    /// Direct wake signal for `"GPURender"` when the follower thread is active.
    #[must_use]
    pub fn render_wake_signal(&self) -> Option<Arc<WakeSignal>> {
        self.render_follower.as_ref().map(|host| Arc::clone(&host.wake))
    }

    /// Shared flag indicating `"GPURender"` currently owns `scheduler` and may service direct
    /// flush/fence wakeups without racing a lent `GPUBack` operation.
    #[must_use]
    pub fn render_flush_active_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.render_flush_active)
    }

    /// Shared flag indicating pending query-cache buffer sync work owed on `GPUBack`.
    #[must_use]
    pub fn query_sync_owed_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.query_sync_owed)
    }

    /// Whether the `"GPURender"` follower thread is currently active.
    #[must_use]
    #[inline]
    pub fn render_follower_active(&self) -> bool {
        self.render_follower.is_some()
    }

    /// Whether `"GPURender"` has unplayed packets in flight (`GpuSplit::Guarding`).
    #[must_use]
    #[inline]
    pub fn render_follower_pending(&self) -> bool {
        self.render_follower.as_ref().is_some_and(|host| host.sender.pending())
    }

    /// Waits for `"GPURender"` to finish all in-flight unlent packets (fast local check when already drained).
    #[inline]
    #[track_caller]
    pub fn drain_render_follower(&mut self) {
        // Every post to `render_follower` sets `render_flush_active = true` on `GPUBack` before
        // enqueueing, and `drain_render_follower` clears it with `SeqCst` and synchronizes
        // `render_wake_lock`. If it is already false with no pending channel/invalidation flags,
        // `GPURender` is already idle and nothing needs synchronization.
        if !self.render_flush_active.load(Ordering::Relaxed)
            && self.pending_channel_flags.is_null()
            && !self.render_back_invalidation_pending
        {
            return;
        }
        let profile = crate::renderer_vulkan::vk_master_semaphore::nx2_profile::enabled();
        let start = if profile {
            crate::renderer_vulkan::vk_master_semaphore::nx2_profile::now()
        } else {
            0
        };
        self.render_flush_active.store(false, Ordering::SeqCst);
        if let Some(host) = &self.render_follower
            && host.sender.pending()
        {
            host.sender.wait();
        }
        let _guard = self.render_wake_lock.lock().unwrap_or_else(PoisonError::into_inner);
        if !self.pending_channel_flags.is_null() {
            let flags = std::mem::replace(&mut self.pending_channel_flags, std::ptr::null_mut());
            // SAFETY: `GPURender` is drained above and `flags` points to the currently bound
            // channel's `Maxwell3D.dirty.flags` (cleared on `release_channel`).
            unsafe {
                let _ = self.state_tracker.swap_flags(&mut *flags);
            }
            self.state_tracker.invalidate_state();
            self.render_back_invalidation_pending = false;
        } else if std::mem::take(&mut self.render_back_invalidation_pending) {
            self.state_tracker.invalidate_command_buffer_state();
        }
        self.buffer_cache.deferred_direct_pages.clear();
        nx2_fast_draw::clear_deferred_direct();
        if self.query_pre_resolved_active {
            let watched_deleted = self.buffer_cache.query_watched_buffer_deleted();
            let has_pending =
                self.query_cache.has_pending_fence_work(&mut self.query_cache_runtime);
            if watched_deleted || !has_pending {
                self.query_pre_resolved_active = false;
                self.query_pre_resolved_pages.clear();
                self.last_query_page.0 = !0;
                self.buffer_cache.clear_query_watched_buffers();
                self.query_cache_runtime.clear_pre_resolved_buffers();
                if watched_deleted && has_pending {
                    self.query_sync_owed.store(true, Ordering::Release);
                }
            }
        }
        if profile {
            let elapsed_us = (crate::renderer_vulkan::vk_master_semaphore::nx2_profile::now()
                .saturating_sub(start))
                / 1_000;
            let caller = std::panic::Location::caller();
            Scheduler::count_profile_site("Render follower drains", caller, 1);
            if elapsed_us != 0 {
                Scheduler::count_profile_site("Render follower drain us", caller, elapsed_us);
            }
        }
    }

    /// Stops and joins the `"GPURender"` thread cleanly before teardown.
    pub fn stop_render_follower(&mut self) {
        self.render_flush_active.store(false, Ordering::SeqCst);
        if let Some(mut host) = self.render_follower.take() {
            host.sender.stop();
            if let Some(handle) = host.thread.take() {
                let _ = handle.join();
            }
            if self.fast_draw_restore {
                nx2_fast_draw::G_ENABLED.store(true, Ordering::Relaxed);
                self.fast_draw_restore = false;
            }
            nx2_fast_draw::G_UNIFORM_DELTA.store(false, Ordering::Relaxed);
        }
        self.active_render_view = None;
        self.render_views.clear();
    }

    #[inline]
    fn take_render_view(&mut self, channel_id: i32) -> Box<Maxwell3D> {
        let current_epoch = self.scheduler.recording_epoch();
        self.render_view_checkout_epoch = current_epoch;
        let taken = if let Some((active_id, view, epoch)) = self.active_render_view.take() {
            if active_id == channel_id {
                Some((view, epoch))
            } else {
                self.render_views.insert(active_id, (view, epoch));
                self.render_views.remove(&channel_id)
            }
        } else {
            self.render_views.remove(&channel_id)
        };
        match taken {
            Some((mut view, epoch)) => {
                if epoch != current_epoch {
                    self.state_tracker.apply_command_buffer_invalidation(&mut view.dirty.flags);
                }
                view
            }
            None => {
                let mut view = Box::new(Maxwell3D::default());
                view.dirty.flags.fill(true);
                view
            }
        }
    }

    #[inline]
    fn take_render_view_with_packet(
        &mut self,
        channel_id: i32,
        view_packet: &nx2_render_view::Packet,
    ) -> Box<Maxwell3D> {
        let current_epoch = self.scheduler.recording_epoch();
        self.render_view_checkout_epoch = current_epoch;
        let taken = if let Some((active_id, view, epoch)) = self.active_render_view.take() {
            if active_id == channel_id {
                Some((view, epoch))
            } else {
                self.render_views.insert(active_id, (view, epoch));
                self.render_views.remove(&channel_id)
            }
        } else {
            self.render_views.remove(&channel_id)
        };
        let (mut view, epoch) = taken.unwrap_or_else(|| {
            let mut view = Box::new(Maxwell3D::default());
            view.dirty.flags.fill(true);
            (view, u64::MAX)
        });
        nx2_render_view::apply(&mut view, view_packet);
        if epoch != current_epoch {
            self.state_tracker.apply_command_buffer_invalidation(&mut view.dirty.flags);
        }
        view
    }

    #[inline]
    fn put_render_view(&mut self, channel_id: i32, view: Box<Maxwell3D>) {
        let epoch = self.scheduler.recording_epoch();
        if epoch != self.render_view_checkout_epoch {
            self.render_back_invalidation_pending = true;
        }
        if let Some((old_id, old_view, old_epoch)) =
            self.active_render_view.replace((channel_id, view, epoch))
        {
            self.render_views.insert(old_id, (old_view, old_epoch));
        }
    }

    /// Synchronizes `GPURender`'s cached `Maxwell3D` dirty flags back into `GPUBack`'s engine
    /// for the currently bound channel (called after `drain_render_follower` on lent channel ops).
    pub fn sync_bound_render_view(&mut self, maxwell3d: &mut Maxwell3D) {
        let channel_id = self.bound_channel_id;
        if channel_id >= 0 {
            self.sync_render_view_into_engine(channel_id, maxwell3d);
        }
    }

    /// Synchronizes `GPURender`'s cached `Maxwell3D` dirty flags back into `GPUBack`'s engine
    /// after draining `GPURender` so a lent draw/clear/channel-bind sees every submit invalidation.
    fn sync_render_view_into_engine(&mut self, channel_id: i32, maxwell3d: &mut Maxwell3D) {
        let current_epoch = self.scheduler.recording_epoch();
        let taken = if let Some((active_id, view, epoch)) = self.active_render_view.take() {
            if active_id == channel_id {
                Some((view, epoch))
            } else {
                self.render_views.insert(active_id, (view, epoch));
                self.render_views.remove(&channel_id)
            }
        } else {
            self.render_views.remove(&channel_id)
        };
        if let Some((view, epoch)) = taken {
            maxwell3d.dirty.flags.or_assign(view.dirty.flags);
            if epoch != current_epoch {
                self.state_tracker.apply_command_buffer_invalidation(&mut maxwell3d.dirty.flags);
            }
            maxwell3d.render_view_writes = None;
        }
    }

    /// Processes buffer-only guest CPU writes inline on `GPUBack` without draining `GPURender`.
    /// Posts a batch of `TextureCache::write_memory` ranges to `"GPURender"` in FIFO order so
    /// CPU or cached writes hitting texture pages never need to drain `GPURender`.
    fn post_texture_writes(&mut self, writes: &mut Vec<(DAddr, u64)>) {
        if writes.is_empty() {
            return;
        }
        if self.scheduler.has_pending_arena()
            && !self.render_follower.as_ref().is_some_and(|h| h.sender.pending())
        {
            self.scheduler.flush_pending_arena();
        }
        if !self.render_flush_active.load(Ordering::Relaxed) {
            self.render_flush_active.store(true, Ordering::Release);
        }
        self.unlend_sequence += 1;
        let seq = self.unlend_sequence;
        let host = self.render_follower.as_mut().expect("render_follower checked");
        host.sender.emplace(seq, |slot| {
            slot.kind = RenderPacketKind::TextureWrites;
            slot.texture_writes.clear();
            slot.texture_writes.extend_from_slice(writes);
        });
        writes.clear();
    }

    /// Processes guest CPU writes inline on `GPUBack` without draining `GPURender`, posting
    /// `TextureCache`-hitting ranges asynchronously as `RenderPacketKind::TextureWrites`.
    /// Returns `false` (leaving the blocking write in `self.gpu` for `note_cpu_writes`) only
    /// when a landed pipeline-cache word or a written page touches `PipelineCache` or a
    /// GPU-modified buffer page.
    fn note_cpu_writes_unlent(&mut self) -> bool {
        if !self.landed_words.pipeline_cache.is_empty() {
            return false;
        }
        let mut tex_writes = std::mem::take(&mut self.unlent_tex_writes);
        tex_writes.clear();
        if !self.landed_words.texture_cache.is_empty() {
            for (addr, size) in std::mem::take(&mut self.landed_words.texture_cache) {
                if self.texture_cache.page_filter.any(addr, size as u64) {
                    tex_writes.push((addr, size as u64));
                }
            }
        }
        let mut pages = std::mem::take(&mut self.unlent_cpu_pages);
        pages.clear();
        let mut ok = true;
        while let Some(range) = self.gpu.next_written(&self.device_memory) {
            let (addr, size) = range;
            if self.buffer_cache.deferred_direct_pages.any(addr, size) {
                // Permanently switch this repeatedly-trapping CPU page to `RenderInlineRing` so
                // future draws never drain `GPURender` on it again.
                self.buffer_cache.engine_written_pages.mark(addr, size);
                ok = false;
                break;
            }
            if self.pipeline_cache.page_filter.any(addr, size) {
                ok = false;
                break;
            }
            self.buffer_cache.on_cbuf_watch_cpu_write(addr, size);
            if self.buffer_cache.is_region_registered(addr, size as usize) {
                if nx2_may_be_gpu_written(addr, size)
                    && self.buffer_cache.is_region_gpu_modified(addr, size as usize)
                {
                    // Matches `on_cpu_write` -> `BufferCache::on_cpu_write` returning `true`:
                    // collect into `self.gpu`'s pending writes (applied on the next fence/gather)
                    // without draining `GPURender`.
                    self.gpu.noted_written(range, true);
                    pages.push(addr);
                    continue;
                }
                let Self {
                    buffer_cache,
                    buffer_cache_runtime,
                    memory_allocator,
                    unlend_capture,
                    ..
                } = self;
                let mut back_runtime = vk_buffer_cache::Runtime {
                    this: buffer_cache_runtime,
                    memory_allocator,
                    scheduler: None,
                    state_tracker: None,
                    staging_pool: None,
                    guest_descriptor_queue: unlend_capture,
                    compute_pass_descriptor_queue: None,
                    descriptor_pool: None,
                };
                let collect = buffer_cache.on_cpu_write(&mut back_runtime, addr, size);
                debug_assert!(!collect);
            }
            if self.texture_cache.page_filter.any(addr, size) {
                tex_writes.push((addr, size));
            }
            self.gpu.noted_written(range, false);
            pages.push(addr);
        }
        if !pages.is_empty() {
            self.device_memory.watch_cached(&pages);
        }
        if !tex_writes.is_empty() {
            self.post_texture_writes(&mut tex_writes);
        }
        self.unlent_cpu_pages = pages;
        self.unlent_tex_writes = tex_writes;
        ok
    }

    /// Applies `flush_caching` inline on `GPUBack` when all pending writes only affect non-GPU-
    /// modified buffer pages, streamed uniform pages, or `TextureCache` pages (posted
    /// asynchronously via `TextureWrites`).
    /// Returns `false` (keeping `self.cached_writes` intact for the lent path after draining
    /// `GPURender`) if any range hits `QueryCache`, `PipelineCache`, or a GPU-modified buffer.
    fn try_unlend_flush_caching(&mut self, channel: &mut ChannelInfo<'_>) -> bool {
        let mut writes = std::mem::take(&mut self.cached_writes);
        if let Some(front) = channel.front.as_deref_mut() {
            front.flush_caching(&mut writes);
        }
        writes.inner.append(&mut self.accumulated_invalidations);
        if writes.inner.is_empty()
            && writes.inline_data.is_empty()
            && writes.constant_buffer_data.is_empty()
        {
            self.cached_writes = writes;
            return true;
        }
        let clean_epoch = self.clean_inval.refresh((
            self.pipeline_cache.page_filter.generation(),
            self.texture_cache.page_filter.generation(),
            self.query_cache.page_filter.generation(),
            nx2_gpu_written_generation(),
        ));
        if SKIP_CPU_INNER_INVALIDATION {
            if writes.inline_data.is_empty()
                && self.clean_inval.all_clean_usize(clean_epoch, &writes.inner)
                && self.clean_inval.all_clean_usize(clean_epoch, &writes.constant_buffer_data)
            {
                writes.clear();
                self.cached_writes = writes;
                return true;
            }
            // Check inline_data for blocking caches / GPU-modified buffers first so a fallback
            // leaves buffer_cache untouched.
            for &(addr, size) in &writes.inline_data {
                let sz = size as u64;
                if self.query_cache.page_filter.any(addr, sz)
                    || self.pipeline_cache.page_filter.any(addr, sz)
                {
                    self.cached_writes = writes;
                    return false;
                }
                let page_begin = align_down(addr, DEVICE_PAGESIZE as usize);
                let page_end = align_up(addr + sz, DEVICE_PAGESIZE as usize);
                let page_len = page_end - page_begin;
                if nx2_may_be_gpu_written(page_begin, page_len)
                    && self.buffer_cache.is_region_gpu_modified(page_begin, page_len as usize)
                {
                    self.cached_writes = writes;
                    return false;
                }
            }
            // Single-pass per-entry clean_inval filter over `inner` + `constant_buffer_data`:
            // skips query/pipeline/texture page-filter lookups on already-verified clean pages
            // even when `inline_data` is non-empty or another entry hits a texture page.
            let mut tex_writes = std::mem::take(&mut self.unlent_tex_writes);
            tex_writes.clear();
            let mut blocked = false;
            'scan_clean: for list in [&writes.inner, &writes.constant_buffer_data] {
                for &(addr, size) in list {
                    let sz = size as u64;
                    if self.clean_inval.is_clean_one(clean_epoch, addr, sz) {
                        continue;
                    }
                    if self.query_cache.page_filter.any(addr, sz)
                        || self.pipeline_cache.page_filter.any(addr, sz)
                    {
                        blocked = true;
                        break 'scan_clean;
                    }
                    if self.texture_cache.page_filter.any(addr, sz) {
                        tex_writes.push((addr, sz));
                    } else {
                        self.clean_inval.mark_clean_one(clean_epoch, addr, sz);
                    }
                }
            }
            if blocked {
                tex_writes.clear();
                self.unlent_tex_writes = tex_writes;
                self.cached_writes = writes;
                return false;
            }
            if !writes.inline_data.is_empty() {
                let Self {
                    buffer_cache,
                    buffer_cache_runtime,
                    memory_allocator,
                    unlend_capture,
                    ..
                } = self;
                let mut back_runtime = vk_buffer_cache::Runtime {
                    this: buffer_cache_runtime,
                    memory_allocator,
                    scheduler: None,
                    state_tracker: None,
                    staging_pool: None,
                    guest_descriptor_queue: unlend_capture,
                    compute_pass_descriptor_queue: None,
                    descriptor_pool: None,
                };
                for &(addr, size) in &writes.inline_data {
                    let sz = size as u64;
                    buffer_cache.write_memory(&mut back_runtime, addr, sz, true, true, false);
                    if self.texture_cache.page_filter.any(addr, sz) {
                        tex_writes.push((addr, sz));
                    }
                }
            }
            if !tex_writes.is_empty() {
                self.post_texture_writes(&mut tex_writes);
            }
            self.unlent_tex_writes = tex_writes;
            writes.clear();
            self.cached_writes = writes;
            return true;
        }
        let mut tex_writes = std::mem::take(&mut self.unlent_tex_writes);
        tex_writes.clear();
        let mut blocked = false;
        'scan_non_skip: for list in
            [&writes.inner, &writes.inline_data, &writes.constant_buffer_data]
        {
            for &(addr, size) in list {
                let sz = size as u64;
                if self.buffer_cache.deferred_direct_pages.any(addr, sz) {
                    self.buffer_cache.engine_written_pages.mark(addr, sz);
                    blocked = true;
                    break 'scan_non_skip;
                }
                if self.clean_inval.is_clean_one(clean_epoch, addr, sz) {
                    continue;
                }
                if self.query_cache.page_filter.any(addr, sz)
                    || self.pipeline_cache.page_filter.any(addr, sz)
                {
                    blocked = true;
                    break 'scan_non_skip;
                }
                if self.texture_cache.page_filter.any(addr, sz) {
                    tex_writes.push((addr, sz));
                } else {
                    let page_begin = align_down(addr, DEVICE_PAGESIZE as usize);
                    let page_end = align_up(addr + sz, DEVICE_PAGESIZE as usize);
                    if !nx2_may_be_gpu_written(page_begin, page_end - page_begin) {
                        self.clean_inval.mark_clean_one(clean_epoch, addr, sz);
                    }
                }
            }
        }
        if blocked {
            tex_writes.clear();
            self.unlent_tex_writes = tex_writes;
            self.cached_writes = writes;
            return false;
        }
        let mut cb_applied = std::mem::take(&mut self.unlent_cb_applied);
        cb_applied.clear();
        let Self {
            buffer_cache,
            buffer_cache_runtime,
            memory_allocator,
            unlend_capture,
            clean_inval,
            ..
        } = self;
        let mut back_runtime = vk_buffer_cache::Runtime {
            this: buffer_cache_runtime,
            memory_allocator,
            scheduler: None,
            state_tracker: None,
            staging_pool: None,
            guest_descriptor_queue: unlend_capture,
            compute_pass_descriptor_queue: None,
            descriptor_pool: None,
        };
        for &(addr, size) in &writes.constant_buffer_data {
            if buffer_cache.constant_data_reaches_buffers(&back_runtime, addr, size as u64) {
                cb_applied.push((addr, size));
            }
        }
        let hits_gpu_buffer = |list: &[(DAddr, usize)]| {
            list.iter().any(|&(addr, size)| {
                let sz = size as u64;
                if clean_inval.is_clean_one(clean_epoch, addr, sz) {
                    return false;
                }
                let page_begin = align_down(addr, DEVICE_PAGESIZE as usize);
                let page_end = align_up(addr + sz, DEVICE_PAGESIZE as usize);
                let page_len = page_end - page_begin;
                nx2_may_be_gpu_written(page_begin, page_len)
                    && buffer_cache.is_region_gpu_modified(page_begin, page_len as usize)
            })
        };
        if hits_gpu_buffer(&writes.inner)
            || hits_gpu_buffer(&cb_applied)
            || hits_gpu_buffer(&writes.inline_data)
        {
            tex_writes.clear();
            self.unlent_tex_writes = tex_writes;
            self.unlent_cb_applied = cb_applied;
            self.cached_writes = writes;
            return false;
        }
        for &(addr, size) in &writes.inner {
            buffer_cache.write_memory(&mut back_runtime, addr, size as u64, true, true, false);
        }
        for &(addr, size) in &cb_applied {
            buffer_cache.write_memory(&mut back_runtime, addr, size as u64, true, true, false);
        }
        for &(addr, size) in &writes.inline_data {
            buffer_cache.write_memory(&mut back_runtime, addr, size as u64, true, true, false);
        }
        if !tex_writes.is_empty() {
            self.post_texture_writes(&mut tex_writes);
        }
        self.unlent_tex_writes = tex_writes;
        writes.clear();
        self.unlent_cb_applied = cb_applied;
        self.cached_writes = writes;
        true
    }

    /// Runs `f` on `"GPURender"` with a private `StateTracker` dirty-flag array so any
    /// `scheduler.flush` or `scheduler.invalidate_state` never touches `GPUBack`'s
    /// `Maxwell3D.dirty.flags`, then propagates invalidation flags to all cached render views
    /// and marks `GPUBack` for invalidation on drain.
    fn with_render_flush_flags(&mut self, f: impl FnOnce(&mut Self)) {
        let tick_before = self.scheduler.current_tick();
        let epoch_before = self.scheduler.recording_epoch();
        self.render_flush_flags.fill(false);
        // SAFETY: `self.render_flush_flags` is exclusively owned by `GPURender` while playing
        // packets, and `_guard` restores the previous pointer before returning.
        let prev_flags = unsafe { self.state_tracker.swap_flags(&mut self.render_flush_flags) };
        let _guard = SwapFlagsGuard {
            state_tracker: std::ptr::from_mut(&mut self.state_tracker),
            prev: prev_flags,
        };
        f(self);
        drop(_guard);
        if self.scheduler.current_tick() != tick_before
            || self.scheduler.recording_epoch() != epoch_before
        {
            self.render_back_invalidation_pending = true;
            if let Some((_, view, epoch)) = &mut self.active_render_view {
                view.dirty.flags.or_assign(self.render_flush_flags);
                *epoch = u64::MAX;
            }
            for (view, epoch) in self.render_views.values_mut() {
                view.dirty.flags.or_assign(self.render_flush_flags);
                *epoch = u64::MAX;
            }
        }
    }

    fn flush_deferred_on_render(&mut self) {
        if !self.scheduler.has_flush_pending() {
            return;
        }
        self.with_render_flush_flags(|this| {
            this.scheduler.flush_deferred(&mut this.state_tracker);
        });
    }

    fn flush_deferred_if_due_on_render(&mut self) {
        // Never flush mid-render-pass from the periodic timer (matches the upstream reference
        // `vk_scheduler.cpp:283` + `gpu_split.cpp:1909`), and check due-ness before
        // `with_render_flush_flags` so non-due packets pay zero dirty-flag clears.
        if self.scheduler.is_render_pass_active() || !self.scheduler.is_deferred_flush_due() {
            return;
        }
        self.with_render_flush_flags(|this| {
            this.scheduler.flush_deferred(&mut this.state_tracker);
        });
    }

    fn run_posted_fence_on_render(&mut self, f: impl FnOnce(&mut Self)) {
        self.with_render_flush_flags(|this| {
            this.posted_fence_playing = true;
            this.fence_manager.skip_buffer_half = true;
            f(this);
            this.fence_manager.skip_buffer_half = false;
            this.posted_fence_playing = false;
        });
    }

    fn service_render_wake_idle(&mut self, before_sleep: bool) -> Option<Duration> {
        if !self.render_flush_active.load(Ordering::Acquire) {
            return None;
        }
        if before_sleep
            && !self.scheduler.has_flush_pending()
            && !self.urgent_flush_requested.load(Ordering::Relaxed)
            && !self.urgent_fence_release.load(Ordering::Relaxed)
        {
            return None;
        }
        let wake_lock = Arc::clone(&self.render_wake_lock);
        let _guard = wake_lock.lock().unwrap_or_else(PoisonError::into_inner);
        if !self.render_flush_active.load(Ordering::Acquire) {
            return None;
        }
        self.service_render_wake(before_sleep);
        before_sleep.then(|| self.scheduler.deferred_flush_remaining()).flatten()
    }

    fn service_render_wake(&mut self, before_sleep: bool) {
        if !before_sleep && self.render_wake_flag.load(Ordering::Relaxed) {
            self.render_wake_flag.store(false, Ordering::Release);
        }
        let mut kick = false;
        let flush_pending = self.scheduler.has_flush_pending();
        let in_render_pass = !before_sleep && self.scheduler.is_render_pass_active();
        if !in_render_pass
            && self.urgent_flush_requested.load(Ordering::Relaxed)
            && (before_sleep || flush_pending)
            && self.urgent_flush_requested.swap(false, Ordering::AcqRel)
        {
            self.flush_deferred_on_render();
            kick = true;
        } else if before_sleep {
            // Flush deferred submissions before GPURender parks only once the deferred batching
            // window has elapsed; GPUBack posts `FlushDeferred` explicitly when `front_sleeps()`
            // or GPU-written lists wait, and GPUFront sets `urgent_flush_requested` if it waits.
            if self.scheduler.is_deferred_flush_due() {
                self.flush_deferred_on_render();
                kick = true;
            }
        } else if !in_render_pass && flush_pending {
            // Ensure deferred list copies / fences never wait past their 500 us window while
            // GPURender is continuously busy playing draws, without chopping an active render pass.
            self.flush_deferred_if_due_on_render();
        }
        if kick
            && !self.fence_manager.uncommitted_operations.is_empty()
            && !self.fence_manager.has_pending_buffer_flushes()
            && !self.query_cache.has_pending_fence_work(&mut self.query_cache_runtime)
        {
            self.run_posted_fence_on_render(|this| {
                crate::fence_manager::FenceManager::kick_pending_fences(this);
            });
        }
        if self.urgent_fence_release.load(Ordering::Relaxed)
            && !self.fence_manager.has_pending_buffer_flushes()
        {
            if in_render_pass {
                // Pop already-completed fences immediately without breaking the active render
                // pass, waking GPUFront right away while keeping unsubmitted fences batched until
                // the pass closes.
                self.run_posted_fence_on_render(|this| {
                    crate::fence_manager::FenceManager::release_signaled(this);
                });
                if !self.scheduler.has_flush_pending() {
                    self.urgent_fence_release.store(false, Ordering::Release);
                }
            } else if self.urgent_fence_release.swap(false, Ordering::AcqRel) {
                self.run_posted_fence_on_render(|this| {
                    crate::fence_manager::FenceManager::flush_unsubmitted_and_release(this);
                });
            }
        }
    }

    #[inline]
    fn play_posted_query_report(&mut self, report: PostedQueryReport) {
        if let Some((page_base, vk_buf, page_off)) = report.pre_resolved {
            self.query_cache_runtime.register_pre_resolved_buffer(page_base, vk_buf, page_off);
        }
        self.run_posted_fence_on_render(|this| {
            QueryCache::counter_report_posted(
                this,
                report.gpu_addr,
                report.cpu_addr,
                report.asid,
                report.counter_type,
                report.flags,
                report.payload,
                report.subreport,
                report.skip_buffer_sync,
                report.cpu_written_timestamp,
            );
        });
    }

    /// Dispatches one unlent packet on the `"GPURender"` thread.
    fn play_render_slot(&mut self, slot: &mut RenderSlot) {
        match slot.kind {
            RenderPacketKind::Empty => {}
            RenderPacketKind::Draw => self.play_unlent_draw(&mut slot.draw, &slot.view),
            RenderPacketKind::Clear => self.play_unlent_clear(&mut slot.clear, &slot.view),
            RenderPacketKind::Dispatch => self.play_unlent_dispatch(&mut slot.dispatch),
            RenderPacketKind::BindChannel => {
                self.texture_cache_runtime.end_depth_feedback();
                self.texture_cache.bind_to_channel(slot.channel_id);
                let mut view = self.take_render_view(slot.channel_id);
                // SAFETY: `view` outlives `_guard`, which restores the previous `dirty.flags`
                // pointer before `view` is stored back into `active_render_view`.
                let prev_flags = unsafe { self.state_tracker.swap_flags(&mut view.dirty.flags) };
                let _guard = SwapFlagsGuard {
                    state_tracker: std::ptr::from_mut(&mut self.state_tracker),
                    prev: prev_flags,
                };
                self.state_tracker.invalidate_state();
                drop(_guard);
                self.put_render_view(slot.channel_id, view);
            }
            RenderPacketKind::QueryReset => {
                queries_render!(self, None, counter_reset(QueryType::ZPassPixelCount64));
                self.fence_manager.sync_uncommitted_count();
            }
            RenderPacketKind::QueryReport => {
                self.play_posted_query_report(slot.query_report);
                self.fence_manager.sync_uncommitted_count();
            }
            RenderPacketKind::FragmentBarrier => self.scheduler.defer_fragment_barrier(),
            RenderPacketKind::WaitForIdle => {
                self.run_posted_fence_on_render(|this| this.wait_for_idle());
            }
            RenderPacketKind::FlushCommands => self.play_unlent_flush_commands(slot.channel_id),
            RenderPacketKind::FlushDeferred => {
                self.flush_deferred_on_render();
                if !self.fence_manager.uncommitted_operations.is_empty()
                    && !self.fence_manager.has_pending_buffer_flushes()
                    && !self.query_cache.has_pending_fence_work(&mut self.query_cache_runtime)
                {
                    self.run_posted_fence_on_render(|this| {
                        crate::fence_manager::FenceManager::kick_pending_fences(this);
                    });
                }
            }
            RenderPacketKind::FlushDeferredIfDue => self.flush_deferred_if_due_on_render(),
            RenderPacketKind::SyncOperation => {
                if let Some(op) = slot.fence_op.take() {
                    self.fence_manager.sync_operation(op);
                }
            }
            RenderPacketKind::SignalFence => {
                if let Some(op) = slot.fence_op.take() {
                    self.run_posted_fence_on_render(|this| {
                        nx2_fast_draw::note_sync();
                        crate::fence_manager::FenceManager::signal_fence(this, op);
                    });
                }
            }
            RenderPacketKind::SignalReference => {
                self.run_posted_fence_on_render(|this| {
                    nx2_fast_draw::note_sync();
                    crate::fence_manager::FenceManager::signal_reference(this);
                });
            }
            RenderPacketKind::TextureWrites => {
                let writes = std::mem::take(&mut slot.texture_writes);
                self.with_render_flush_flags(|this| {
                    for &(addr, size) in &writes {
                        textures_render!(this, write_memory(addr, size));
                    }
                });
                slot.texture_writes = writes;
            }
            RenderPacketKind::InvalidateRanges => {
                let writes = std::mem::take(&mut slot.texture_writes);
                let inval_textures = slot.inval_textures;
                let inval_queries = slot.inval_queries;
                self.with_render_flush_flags(|this| {
                    if inval_textures {
                        for &(addr, size) in &writes {
                            textures_render!(this, write_memory(addr, size));
                        }
                    }
                    if inval_queries {
                        for &(addr, size) in &writes {
                            this.query_cache.invalidate_region(
                                &mut this.query_cache_runtime,
                                addr,
                                size as usize,
                            );
                        }
                    }
                });
                slot.texture_writes = writes;
            }
            RenderPacketKind::InlineUpload => {
                let inline = &mut slot.inline_upload;
                if !inline.commands.empty() {
                    self.scheduler.play_collected_arena(&inline.commands, inline.stamp, 0);
                    inline.commands.clear();
                }
                let query = inline.query;
                let uploaded = inline.uploaded;
                let addr = inline.addr;
                let size = inline.size;
                if query || uploaded {
                    self.with_render_flush_flags(|this| {
                        if query {
                            this.query_cache.invalidate_region(
                                &mut this.query_cache_runtime,
                                addr,
                                size as usize,
                            );
                        }
                        if uploaded {
                            textures_render!(this, write_memory(addr, size));
                        }
                    });
                }
            }
            RenderPacketKind::ListWords => {
                let list_words = &mut slot.list_words;
                if !list_words.commands.empty() {
                    self.scheduler.play_collected_arena(&list_words.commands, list_words.stamp, 0);
                    list_words.commands.clear();
                }
            }
            RenderPacketKind::UnlentReadDownload => {
                if let Some(read) = slot.unlent_read_download.take() {
                    self.with_render_flush_flags(|this| {
                        if this.texture_cache.page_filter.any(read.addr, read.size) {
                            textures_render!(this, download_memory(read.addr, read.size));
                        }
                        this.play_unlent_read_download(read.download);
                        if this.query_cache.page_filter.any(read.addr, read.size) {
                            this.flush_queries(read.addr, read.size);
                        }
                    });
                }
            }
            RenderPacketKind::SurfaceCopy => {
                if let Some(copy) = slot.surface_copy.take() {
                    self.with_render_flush_flags(|this| {
                        let _ = textures_render!(
                            this,
                            blit_image(&copy.dst, &copy.src, &copy.copy_config)
                        );
                    });
                }
            }
            RenderPacketKind::DmaCopyTexture => {
                if let Some(mut copy) = slot.dma_copy_texture.take() {
                    if !copy.commands.empty() {
                        self.scheduler.play_collected_arena(&copy.commands, copy.stamp, 0);
                        copy.commands.clear();
                    }
                    if !copy.list_copies.is_empty() {
                        self.play_unlent_list_copies(&copy.list_copies);
                    }
                    if copy.touches_textures {
                        self.with_render_flush_flags(|this| {
                            textures_render!(
                                this,
                                write_dma_copy(
                                    copy.src_address,
                                    copy.dest_address,
                                    copy.amount,
                                    &copy.gpu_written,
                                )
                            );
                        });
                    }
                }
            }
            RenderPacketKind::TickFrameRender => self.tick_frame_render(),
            RenderPacketKind::BeginConditionalRendering => {
                let cr = &mut slot.conditional_rendering;
                self.scheduler.play_collected_arena(&cr.commands, cr.stamp, 0);
                let (buffer, offset, is_equal, compare_to_zero, direct) =
                    (cr.buffer, cr.offset, cr.is_equal, cr.compare_to_zero, cr.direct);
                let (_, runtime, mut context) = self.query_parts_render(None);
                runtime.begin_host_conditional_rendering_pre_resolved(
                    &mut context,
                    buffer,
                    offset,
                    is_equal,
                    compare_to_zero,
                    direct,
                );
            }
            RenderPacketKind::EndConditionalRendering => {
                queries_render!(self, None, end_host_conditional_rendering());
            }
        }
        slot.kind = RenderPacketKind::Empty;
        self.service_render_wake(false);
    }

    fn sync_query_buffer_deletions(&mut self) {
        if self.query_pre_resolved_active && self.buffer_cache.query_watched_buffer_deleted() {
            self.drain_render_follower();
        }
    }

    pub fn begin_render_batch(&mut self) {
        if let Some(host) = &mut self.render_follower {
            host.sender.begin_batch();
        }
    }

    pub fn end_render_batch(&mut self) {
        if let Some(host) = &mut self.render_follower {
            host.sender.end_batch();
        }
    }

    /// Posts `wait_for_idle` onto `"GPURender"` when no query buffer sync is owed
    /// (upstream `RasterizerVulkan::WaitForIdle`, `vk_rasterizer.cpp:5752-5780`).
    /// `buffer_cache.accumulate_flushes()` runs here on `GPUBack`, and `FenceManager::release_batch`
    /// stops cleanly before any `BUFFER_FLUSHES` fence while `skip_buffer_half` is set.
    pub fn try_post_wait_for_idle(&mut self) -> bool {
        self.sync_query_buffer_deletions();
        if self.render_follower.is_none() || self.bound_channel_id < 0 {
            self.unlent_stats.wfi_reject_reasons[0] += 1;
            return false;
        }
        if self.query_sync_owed.load(Ordering::Relaxed) {
            self.unlent_stats.wfi_reject_reasons[1] += 1;
            return false;
        }
        self.buffer_cache.accumulate_flushes();
        if !self.render_flush_active.load(Ordering::Relaxed) {
            self.render_flush_active.store(true, Ordering::Release);
        }
        self.unlend_sequence += 1;
        let seq = self.unlend_sequence;
        let host = self.render_follower.as_mut().expect("render_follower checked");
        host.sender.emplace(seq, |slot| {
            slot.kind = RenderPacketKind::WaitForIdle;
        });
        host.sender.flush_wake();
        true
    }

    /// Posts `flush_deferred` (`PostedOp::IdleHook`, the upstream reference `vk_rasterizer.cpp:749`) to
    /// `"GPURender"` without draining when the follower is active.
    ///
    /// When packets are still queued in the follower ring, posts `RenderPacketKind::FlushDeferred`
    /// in strict FIFO order so it runs after any just-enqueued dispatches, list copies, or fences
    /// (instead of being consumed prematurely by `service_render_wake` on an earlier draw).
    pub fn try_post_flush_deferred(&mut self) -> bool {
        let Some(host) = &self.render_follower else {
            return false;
        };
        let pending = host.sender.pending();
        let flush_pending = self.scheduler.has_flush_pending();
        if !flush_pending && !pending {
            return true;
        }
        if !self.render_flush_active.load(Ordering::Acquire) {
            return false;
        }
        // When packets are still queued in the follower ring, post `FlushDeferred` strictly in
        // FIFO order (`PostedOp::IdleHook`, the upstream reference `vk_rasterizer.cpp:658`) without ALSO raising
        // `urgent_flush_requested`, which would flush prematurely in the middle of queued draws.
        if pending {
            self.unlend_sequence += 1;
            let seq = self.unlend_sequence;
            let host = self.render_follower.as_mut().expect("render_follower checked");
            host.sender.emplace(seq, |slot| {
                slot.kind = RenderPacketKind::FlushDeferred;
            });
            host.sender.flush_wake();
        } else if flush_pending {
            self.urgent_flush_requested.store(true, Ordering::SeqCst);
            self.render_wake_flag.store(true, Ordering::SeqCst);
            host.wake.notify_if_sleeping();
        }
        true
    }

    /// Posts `flush_deferred_if_due` to `"GPURender"` without draining when the follower is active.
    pub fn try_post_flush_deferred_if_due(&mut self) -> bool {
        if self.render_follower.is_none() {
            return false;
        }
        if !self.scheduler.has_flush_pending() {
            return true;
        }
        if !self.render_flush_active.load(Ordering::Relaxed) {
            self.render_flush_active.store(true, Ordering::Release);
        }
        self.unlend_sequence += 1;
        let seq = self.unlend_sequence;
        let host = self.render_follower.as_mut().expect("render_follower checked");
        host.sender.emplace(seq, |slot| {
            slot.kind = RenderPacketKind::FlushDeferredIfDue;
        });
        host.sender.flush_wake();
        true
    }

    /// Whether a fence op can be posted asynchronously to `"GPURender"` without draining
    /// (`RasterizerVulkan::FencePostable`).
    fn fence_postable(&mut self) -> bool {
        self.sync_query_buffer_deletions();
        if self.render_follower.is_none() || self.bound_channel_id < 0 {
            self.unlent_stats.fence_reject_reasons[0] += 1;
            return false;
        }
        if crate::fence_manager::delay_by_setting() {
            self.unlent_stats.fence_reject_reasons[1] += 1;
            return false;
        }
        if self.query_sync_owed.load(Ordering::Relaxed) {
            self.unlent_stats.fence_reject_reasons[2] += 1;
            return false;
        }
        if self.buffer_cache.has_uncommitted_flushes() {
            self.unlent_stats.fence_reject_reasons[3] += 1;
            return false;
        }
        if !self.note_cpu_writes_unlent() {
            self.unlent_stats.fence_reject_reasons[4] += 1;
            return false;
        }
        if self.gpu.has_pending_gather() {
            self.unlent_stats.fence_reject_reasons[5] += 1;
            return false;
        }
        true
    }

    /// Posts `sync_operation` onto `"GPURender"` in strict FIFO order without draining.
    pub fn try_post_sync_operation(&mut self, func: Operation) -> Result<(), Operation> {
        if self.render_follower.is_none() || self.bound_channel_id < 0 {
            return Err(func);
        }
        if !self.render_flush_active.load(Ordering::Relaxed) {
            self.render_flush_active.store(true, Ordering::Release);
        }
        self.unlend_sequence += 1;
        let seq = self.unlend_sequence;
        let host = self.render_follower.as_mut().expect("render_follower checked");
        let mut func = Some(func);
        host.sender.emplace(seq, |slot| {
            slot.kind = RenderPacketKind::SyncOperation;
            slot.fence_op = func.take();
        });
        Ok(())
    }

    /// Posts `signal_fence` / `signal_sync_point` onto `"GPURender"` when `fence_postable()`.
    pub fn try_post_signal_fence(&mut self, func: Operation) -> Result<(), Operation> {
        if !self.fence_postable() {
            return Err(func);
        }
        self.buffer_cache.accumulate_flushes();
        if !self.render_flush_active.load(Ordering::Relaxed) {
            self.render_flush_active.store(true, Ordering::Release);
        }
        self.unlend_sequence += 1;
        let seq = self.unlend_sequence;
        let host = self.render_follower.as_mut().expect("render_follower checked");
        let mut func = Some(func);
        host.sender.emplace(seq, |slot| {
            slot.kind = RenderPacketKind::SignalFence;
            slot.fence_op = func.take();
        });
        host.sender.flush_wake();
        Ok(())
    }

    /// Posts `signal_reference` onto `"GPURender"` when `fence_postable()`.
    pub fn try_post_signal_reference(&mut self) -> bool {
        if !self.fence_postable() {
            return false;
        }
        self.buffer_cache.accumulate_flushes();
        if !self.render_flush_active.load(Ordering::Relaxed) {
            self.render_flush_active.store(true, Ordering::Release);
        }
        self.unlend_sequence += 1;
        let seq = self.unlend_sequence;
        let host = self.render_follower.as_mut().expect("render_follower checked");
        host.sender.emplace(seq, |slot| {
            slot.kind = RenderPacketKind::SignalReference;
        });
        host.sender.flush_wake();
        true
    }

    /// Posts `flush_unsubmitted_and_release` onto `"GPURender"` (called by `GPUFencingThread`)
    /// without draining `GPURender` whenever no queued fence carries `BUFFER_FLUSHES`.
    pub fn try_post_release_signaled_fences(&mut self) -> bool {
        let Some(host) = &self.render_follower else {
            return false;
        };
        if self.fence_manager.has_pending_buffer_flushes() {
            return false;
        }
        if !self.fence_manager.has_pending_fences() && !self.scheduler.has_flush_pending() {
            return true;
        }
        if !self.render_flush_active.load(Ordering::Acquire) {
            return false;
        }
        self.urgent_fence_release.store(true, Ordering::SeqCst);
        self.render_wake_flag.store(true, Ordering::SeqCst);
        host.wake.notify_if_sleeping();
        true
    }

    /// Posts `BindChannel` onto `"GPURender"` (`PostedOp::BindChannel`, the upstream reference
    /// `vk_rasterizer.cpp:8346-8374`) without draining.
    pub fn try_unlend_bind_channel(&mut self, channel_id: i32, maxwell3d: &mut Maxwell3D) -> bool {
        if self.render_follower.is_none() || self.bound_channel_id < 0 {
            return false;
        }
        self.last_repack_engine = std::ptr::null();
        self.unlent_vb_engine = std::ptr::null();
        self.vertex_input_synced = false;
        self.uniform_writes_lost = true;
        self.buffer_cache.bind_to_channel(channel_id);
        self.pipeline_cache.bind_to_channel(channel_id);
        self.bound_channel_id = channel_id;
        maxwell3d.dirty.flags.fill(true);
        self.pending_channel_flags = &raw mut maxwell3d.dirty.flags;
        if !self.render_flush_active.load(Ordering::Relaxed) {
            self.render_flush_active.store(true, Ordering::Release);
        }
        self.unlend_sequence += 1;
        let seq = self.unlend_sequence;
        let host = self.render_follower.as_mut().expect("render_follower checked");
        host.sender.emplace(seq, |slot| {
            slot.kind = RenderPacketKind::BindChannel;
            slot.channel_id = channel_id;
        });
        true
    }

    /// Posts `ResetCounter(ZPassPixelCount64)` onto `"GPURender"` (`PostedOp::QueryReset`, the upstream reference
    /// `vk_rasterizer.cpp:4338`).
    pub fn try_post_reset_counter(&mut self, query_type: QueryType) -> bool {
        if self.render_follower.is_none() || query_type != QueryType::ZPassPixelCount64 {
            return false;
        }
        if !self.render_flush_active.load(Ordering::Relaxed) {
            self.render_flush_active.store(true, Ordering::Release);
        }
        self.unlend_sequence += 1;
        let seq = self.unlend_sequence;
        let host = self.render_follower.as_mut().expect("render_follower checked");
        host.sender.emplace(seq, |slot| {
            slot.kind = RenderPacketKind::QueryReset;
        });
        true
    }

    /// Posts `QueryReport` / `FenceReport` / `PayloadWrite` onto `"GPURender"` (the upstream reference
    /// `vk_rasterizer.cpp:4415-4595`) without draining `GPURender`.
    pub fn try_post_query_report(
        &mut self,
        channel: &ChannelInfo<'_>,
        gpu_addr: GPUVAddr,
        query_type: QueryType,
        flags: QueryPropertiesFlags,
        payload: u32,
        subreport: u32,
    ) -> bool {
        if self.render_follower.is_none()
            || self.bound_channel_id < 0
            || crate::query_cache::frame_trace::enabled()
        {
            self.unlent_stats.query_reject_reasons[0] += 1;
            return false;
        }
        let is_fence = flags.has(QueryPropertiesFlags::IsAFence);
        let effective_type = match query_type {
            QueryType::Payload | QueryType::ZPassPixelCount64 => query_type,
            _ => {
                self.unlent_stats.query_reject_reasons[1] += 1;
                return false;
            }
        };
        if is_fence && effective_type != QueryType::Payload {
            self.unlent_stats.query_reject_reasons[2] += 1;
            return false;
        }
        if is_fence && !self.fence_postable() {
            self.unlent_stats.query_reject_reasons[3] += 1;
            return false;
        }
        let map_serial = channel.gpu_memory.map_serial();
        let Some(dev_page) = self.buffer_cache.lookup_gpu_page_device_fast(
            channel.gpu_memory,
            gpu_addr & !0xfff,
            map_serial,
        ) else {
            return true;
        };
        let cpu_addr = dev_page + (gpu_addr & 0xfff);
        let has_timestamp = flags.has(QueryPropertiesFlags::HasTimeout);
        let mirrored = flags.has(QueryPropertiesFlags::Nx2Mirror);
        let sync_timestamp = has_timestamp && !mirrored && !is_fence;
        let report_size = if has_timestamp { 16u64 } else { 4u64 };
        if self.buffer_cache.may_be_read_back_page(cpu_addr)
            || crate::rasterizer_interface::read_downloads_may_cover(cpu_addr, report_size)
        {
            self.unlent_stats.query_reject_reasons[4] += 1;
            return false;
        }
        self.sync_query_buffer_deletions();
        let skip_buffer_sync = effective_type == QueryType::Payload
            && !sync_timestamp
            && !self.buffer_cache.is_region_registered(cpu_addr, report_size as usize);
        let mut pre_resolved = None;
        if !skip_buffer_sync {
            let page_base = align_down(cpu_addr, DEVICE_PAGESIZE as usize);
            let single_page =
                align_down(cpu_addr + report_size - 1, DEVICE_PAGESIZE as usize) == page_base;
            if single_page
                && self.buffer_cache_runtime.arena().is_enabled()
                && !self.buffer_cache_runtime.arena().is_collecting()
            {
                let deletions = self.buffer_cache.buffer_deletions();
                let ext_cpu_serial = self.buffer_cache.external_cpu_dirty_serial();
                let tracked_write_serial = self.buffer_cache.tracked_write_serial();
                if self.last_query_page.0 == page_base
                    && self.last_query_page.3 == deletions
                    && self.last_query_page.4 == ext_cpu_serial
                    && self.last_query_page.5 == tracked_write_serial
                {
                    self.buffer_cache.outdate_read_downloads(cpu_addr, report_size);
                    pre_resolved =
                        Some((page_base, self.last_query_page.1, self.last_query_page.2));
                } else if let Some(&(vk_buf, page_off)) =
                    self.query_pre_resolved_pages.get(&page_base)
                    && !self
                        .buffer_cache
                        .is_region_cpu_modified(page_base, DEVICE_PAGESIZE as usize)
                {
                    self.last_query_page = (
                        page_base,
                        vk_buf,
                        page_off,
                        deletions,
                        ext_cpu_serial,
                        tracked_write_serial,
                    );
                    self.buffer_cache.outdate_read_downloads(cpu_addr, report_size);
                    pre_resolved = Some((page_base, vk_buf, page_off));
                } else {
                    if self.scheduler.has_pending_arena()
                        && !self.render_follower.as_ref().is_some_and(|h| h.sender.pending())
                    {
                        self.scheduler.flush_pending_arena();
                    }
                    let arena = self.take_free_arena();
                    self.buffer_cache_runtime.arena().begin_collect(arena);
                    let (vk_buf, page_off) = {
                        let Self {
                            buffer_cache,
                            buffer_cache_runtime,
                            memory_allocator,
                            unlend_capture,
                            ..
                        } = self;
                        let mut back_runtime = vk_buffer_cache::Runtime {
                            this: buffer_cache_runtime,
                            memory_allocator,
                            scheduler: None,
                            state_tracker: None,
                            staging_pool: None,
                            guest_descriptor_queue: unlend_capture,
                            compute_pass_descriptor_queue: None,
                            descriptor_pool: None,
                        };
                        let (buffer_id, offset) = buffer_cache.obtain_cpu_buffer(
                            &mut back_runtime,
                            page_base,
                            DEVICE_PAGESIZE as u32,
                            ObtainBufferSynchronize::FullSynchronize,
                            ObtainBufferOperation::DoNothing,
                        );
                        buffer_cache.outdate_read_downloads(cpu_addr, report_size);
                        (buffer_cache.get_buffer(buffer_id).handle(), u64::from(offset))
                    };
                    let (commands, stamp) = self.buffer_cache_runtime.arena().close_collect();
                    if self.query_pre_resolved_active
                        && self.buffer_cache.query_watched_buffer_deleted()
                    {
                        // A prior pre-resolved query buffer merged/deleted during obtain_cpu_buffer.
                        self.drain_render_follower();
                        if self.query_sync_owed.load(Ordering::Relaxed) {
                            self.post_list_words(commands, stamp);
                            self.drain_render_follower();
                            return false;
                        }
                    }
                    self.post_list_words(commands, stamp);
                    self.query_pre_resolved_pages.insert(page_base, (vk_buf, page_off));
                    self.buffer_cache.watch_query_buffer(vk_buf);
                    pre_resolved = Some((page_base, vk_buf, page_off));
                    self.query_pre_resolved_active = true;
                }
            } else {
                if is_fence {
                    self.unlent_stats.query_reject_reasons[5] += 1;
                    return false;
                }
                self.query_sync_owed.store(true, Ordering::Release);
            }
        }
        if is_fence {
            self.buffer_cache.accumulate_flushes();
        }
        self.query_cache.page_filter.mark(cpu_addr, 16);
        let immediate_payload = !is_fence
            && !crate::common::settings::is_gpu_level_high()
            && effective_type == QueryType::Payload
            && !self.query_cache.has_pending_reports(cpu_addr, report_size)
            && !self.buffer_cache.deferred_direct_pages.any(cpu_addr, report_size);
        let cpu_written_timestamp = if immediate_payload {
            let timestamp = if has_timestamp { self.gpu.get_ticks() } else { 0 };
            QueryCache::write_immediate_guest_only(
                &self.gpu,
                &self.device_memory,
                gpu_addr,
                cpu_addr,
                payload,
                has_timestamp,
                mirrored,
                timestamp,
            );
            nx2_fast_draw::note_device_data(cpu_addr, cpu_addr + report_size);
            if skip_buffer_sync
                && !QueryCache::defers_timestamp(has_timestamp, mirrored)
                && !self.query_cache.has_pending_timestamps_atomic()
            {
                return true;
            }
            Some(timestamp)
        } else {
            self.query_cache.note_pending_report(cpu_addr);
            if is_fence {
                nx2_fast_draw::note_sync();
            } else if effective_type == QueryType::Payload {
                nx2_fast_draw::note_device_data(cpu_addr, cpu_addr + report_size);
            }
            None
        };
        let report = PostedQueryReport {
            gpu_addr,
            cpu_addr,
            asid: channel.gpu_memory.get_id(),
            counter_type: effective_type,
            flags,
            payload,
            subreport,
            skip_buffer_sync,
            pre_resolved,
            cpu_written_timestamp,
        };
        if !self.render_flush_active.load(Ordering::Relaxed) {
            self.render_flush_active.store(true, Ordering::Release);
        }
        self.unlend_sequence += 1;
        let seq = self.unlend_sequence;
        let host = self.render_follower.as_mut().expect("render_follower checked");
        host.sender.emplace(seq, |slot| {
            slot.kind = RenderPacketKind::QueryReport;
            slot.query_report = report;
        });
        if is_fence {
            host.sender.flush_wake();
        }
        true
    }

    /// Splits a cache invalidation between `GPUBack` (`BufferCache` + `PipelineCache`) and
    /// `"GPURender"` (`TextureCache` + `QueryCache`) without draining when no range touches a
    /// GPU-modified buffer page (`PostedOp::Invalidation`, the upstream reference `vk_rasterizer.cpp:5265-5340`).
    pub fn try_unlend_invalidation(
        &mut self,
        ranges: &[(DAddr, u64)],
        which: CacheType,
        keep_tracked: bool,
        claim_writes: bool,
    ) -> bool {
        if self.render_follower.is_none() {
            return false;
        }
        let check_buf = which.has(CacheType::BUFFER_CACHE);
        let check_tex = which.has(CacheType::TEXTURE_CACHE);
        let check_query = which.has(CacheType::QUERY_CACHE);
        let check_shader = which.has(CacheType::SHADER_CACHE);
        let clean_epoch = self.clean_inval.refresh((
            self.pipeline_cache.page_filter.generation(),
            self.texture_cache.page_filter.generation(),
            self.query_cache.page_filter.generation(),
            nx2_gpu_written_generation(),
        ));
        let mut need_tex = false;
        let mut need_query = false;
        let mut any_may_be_gpu_written = false;
        let cached_clean =
            !ranges.is_empty() && self.clean_inval.all_clean_u64(clean_epoch, ranges);
        if !cached_clean {
            for &(addr, size) in ranges {
                if addr == 0 || size == 0 {
                    continue;
                }
                if check_buf {
                    let page_begin = align_down(addr, DEVICE_PAGESIZE as usize);
                    let page_end = align_up(addr + size, DEVICE_PAGESIZE as usize);
                    let page_len = page_end - page_begin;
                    if nx2_may_be_gpu_written(page_begin, page_len) {
                        any_may_be_gpu_written = true;
                        if self.buffer_cache.is_region_gpu_modified(page_begin, page_len as usize) {
                            return false;
                        }
                    }
                }
                if check_shader && self.pipeline_cache.page_filter.any(addr, size) {
                    return false;
                }
                if check_tex && !need_tex && self.texture_cache.page_filter.any(addr, size) {
                    need_tex = true;
                }
                if check_query && !need_query && self.query_cache.page_filter.any(addr, size) {
                    need_query = true;
                }
            }
            if !need_tex
                && !need_query
                && !any_may_be_gpu_written
                && check_buf
                && check_tex
                && check_query
                && check_shader
            {
                self.clean_inval.mark_clean_u64(clean_epoch, ranges);
            }
        }
        if check_buf {
            if claim_writes {
                let claimed: Vec<(DAddr, usize)> =
                    ranges.iter().map(|&(a, s)| (a, s as usize)).collect();
                self.buffer_cache.claim_cpu_writes(&claimed);
            }
            let Self {
                buffer_cache, buffer_cache_runtime, memory_allocator, unlend_capture, ..
            } = self;
            let mut back_runtime = vk_buffer_cache::Runtime {
                this: buffer_cache_runtime,
                memory_allocator,
                scheduler: None,
                state_tracker: None,
                staging_pool: None,
                guest_descriptor_queue: unlend_capture,
                compute_pass_descriptor_queue: None,
                descriptor_pool: None,
            };
            for &(addr, size) in ranges {
                if addr != 0 && size != 0 {
                    buffer_cache.write_memory(
                        &mut back_runtime,
                        addr,
                        size,
                        true,
                        keep_tracked,
                        claim_writes,
                    );
                }
            }
        }
        if need_tex || need_query {
            if !self.render_flush_active.load(Ordering::Relaxed) {
                self.render_flush_active.store(true, Ordering::Release);
            }
            self.unlend_sequence += 1;
            let seq = self.unlend_sequence;
            let host = self.render_follower.as_mut().expect("render_follower checked");
            host.sender.emplace(seq, |slot| {
                slot.kind = RenderPacketKind::InvalidateRanges;
                slot.inval_textures = need_tex;
                slot.inval_queries = need_query;
                slot.texture_writes.clear();
                slot.texture_writes
                    .extend(ranges.iter().copied().filter(|&(a, s)| a != 0 && s != 0));
            });
        }
        true
    }

    /// Non-draining `on_cpu_write` fast path when no GPU-modified buffer page is hit.
    pub fn try_unlend_on_cpu_write(&mut self, addr: DAddr, size: u64) -> Option<bool> {
        if self.render_follower.is_none() {
            return None;
        }
        if self.pipeline_cache.page_filter.any(addr, size) {
            return None;
        }
        let page_begin = align_down(addr, DEVICE_PAGESIZE as usize);
        let page_end = align_up(addr + size, DEVICE_PAGESIZE as usize);
        let page_len = page_end - page_begin;
        if nx2_may_be_gpu_written(page_begin, page_len)
            && self.buffer_cache.is_region_gpu_modified(page_begin, page_len as usize)
        {
            return None;
        }
        let Self { buffer_cache, buffer_cache_runtime, memory_allocator, unlend_capture, .. } =
            self;
        let mut back_runtime = vk_buffer_cache::Runtime {
            this: buffer_cache_runtime,
            memory_allocator,
            scheduler: None,
            state_tracker: None,
            staging_pool: None,
            guest_descriptor_queue: unlend_capture,
            compute_pass_descriptor_queue: None,
            descriptor_pool: None,
        };
        if buffer_cache.on_cpu_write(&mut back_runtime, addr, size) {
            return Some(true);
        }
        if self.texture_cache.page_filter.any(addr, size) {
            if !self.render_flush_active.load(Ordering::Relaxed) {
                self.render_flush_active.store(true, Ordering::Release);
            }
            self.unlend_sequence += 1;
            let seq = self.unlend_sequence;
            let host = self.render_follower.as_mut().expect("render_follower checked");
            host.sender.emplace(seq, |slot| {
                slot.kind = RenderPacketKind::TextureWrites;
                slot.texture_writes.clear();
                slot.texture_writes.push((addr, size));
            });
        }
        Some(false)
    }

    /// Clears `query_sync_owed` after a lent fence drains pending query cache work.
    pub fn clear_query_sync_owed_if_empty(&mut self) {
        if self.query_sync_owed.load(Ordering::Relaxed)
            && !self.query_cache.has_pending_fence_work(&mut self.query_cache_runtime)
        {
            self.query_sync_owed.store(false, Ordering::Release);
        }
    }

    /// Posts `fragment_barrier` to `"GPURender"` when the follower is active.
    pub fn try_unlend_fragment_barrier(&mut self) -> bool {
        if self.render_follower.is_none() || self.bound_channel_id < 0 {
            return false;
        }
        if !self.render_flush_active.load(Ordering::Relaxed) {
            self.render_flush_active.store(true, Ordering::Release);
        }
        self.unlend_sequence += 1;
        let seq = self.unlend_sequence;
        let host = self.render_follower.as_mut().expect("render_follower checked");
        host.sender.emplace(seq, |slot| {
            slot.kind = RenderPacketKind::FragmentBarrier;
        });
        true
    }

    /// Posts `flush_commands` to `"GPURender"` when the follower is active.
    pub fn try_unlend_flush_commands(&mut self) -> bool {
        if self.render_follower.is_none() || self.bound_channel_id < 0 {
            return false;
        }
        if !self.render_flush_active.load(Ordering::Relaxed) {
            self.render_flush_active.store(true, Ordering::Release);
        }
        self.unlend_sequence += 1;
        let seq = self.unlend_sequence;
        let channel_id = self.bound_channel_id;
        let host = self.render_follower.as_mut().expect("render_follower checked");
        host.sender.emplace(seq, |slot| {
            slot.kind = RenderPacketKind::FlushCommands;
            slot.channel_id = channel_id;
        });
        true
    }

    fn play_unlent_flush_commands(&mut self, channel_id: i32) {
        let mut view = self.take_render_view(channel_id);
        // SAFETY: `view` outlives `_guard`, which restores the previous `dirty.flags` pointer.
        let prev_flags = unsafe { self.state_tracker.swap_flags(&mut view.dirty.flags) };
        let _guard = SwapFlagsGuard {
            state_tracker: std::ptr::from_mut(&mut self.state_tracker),
            prev: prev_flags,
        };
        self.flush_commands();
        drop(_guard);
        self.put_render_view(channel_id, view);
    }

    /// Handles `invalidate_cached_writes` directly on `GPUBack` when no range touches
    /// `TextureCache`, `QueryCache`, `PipelineCache`, or a GPU-modified buffer page.
    pub fn try_unlend_invalidate_cached_writes(
        &mut self,
        sequences: &[(DAddr, usize)],
        constant_buffer_data: bool,
        allow_skip: bool,
    ) -> bool {
        if sequences.is_empty() {
            return true;
        }
        if sequences.iter().any(|&(addr, size)| {
            let size = size as u64;
            self.texture_cache.page_filter.any(addr, size)
                || self.query_cache.page_filter.any(addr, size)
                || self.pipeline_cache.page_filter.any(addr, size)
        }) {
            return false;
        }
        if allow_skip && SKIP_CPU_INNER_INVALIDATION {
            return true;
        }
        let mut applied = std::mem::take(&mut self.unlent_cb_applied);
        applied.clear();
        let Self { buffer_cache, buffer_cache_runtime, memory_allocator, unlend_capture, .. } =
            self;
        let mut back_runtime = vk_buffer_cache::Runtime {
            this: buffer_cache_runtime,
            memory_allocator,
            scheduler: None,
            state_tracker: None,
            staging_pool: None,
            guest_descriptor_queue: unlend_capture,
            compute_pass_descriptor_queue: None,
            descriptor_pool: None,
        };
        for &(addr, size) in sequences {
            if !constant_buffer_data
                || buffer_cache.constant_data_reaches_buffers(&back_runtime, addr, size as u64)
            {
                let page_begin = align_down(addr, DEVICE_PAGESIZE as usize);
                let page_end = align_up(addr + size as u64, DEVICE_PAGESIZE as usize);
                let page_len = page_end - page_begin;
                if nx2_may_be_gpu_written(page_begin, page_len)
                    && buffer_cache.is_region_gpu_modified(page_begin, page_len as usize)
                {
                    self.unlent_cb_applied = applied;
                    return false;
                }
                applied.push((addr, size));
            }
        }
        for &(addr, size) in &applied {
            buffer_cache.write_memory(&mut back_runtime, addr, size as u64, true, true, false);
        }
        self.unlent_cb_applied = applied;
        true
    }

    /// The upstream reference `RasterizerVulkan::PostInlineToMemory` (`vk_rasterizer.cpp:6900-6950`): writes guest
    /// memory on `GPUBack`, runs `BufferCache::inline_memory` into a collected `CommandArena` when
    /// touching GPU-modified buffer data, and posts `PostedOp::Inline` (`InlineUpload`) onto
    /// `GPURender` without draining.
    pub fn try_unlend_inline_to_device_memory(&mut self, cpu_addr: DAddr, memory: &[u8]) -> bool {
        if self.render_follower.is_none() || !inline_defers() {
            return false;
        }
        let copy_size = memory.len() as u64;
        if self.buffer_cache.deferred_direct_pages.any(cpu_addr, copy_size) {
            self.buffer_cache.engine_written_pages.mark(cpu_addr, copy_size);
            return false;
        }
        if self.pipeline_cache.page_filter.any(cpu_addr, copy_size) {
            return false;
        }
        self.device_memory.write_block_unsafe(cpu_addr, memory);
        let page_begin = align_down(cpu_addr, DEVICE_PAGESIZE as usize);
        let page_end = align_up(cpu_addr + copy_size, DEVICE_PAGESIZE as usize);
        let page_len = page_end - page_begin;
        let query = self.query_cache.page_filter.any(cpu_addr, copy_size);
        let may_upload = nx2_may_be_gpu_written(page_begin, page_len)
            && self.buffer_cache.is_region_registered(cpu_addr, memory.len())
            && self.buffer_cache.is_region_gpu_modified(page_begin, page_len as usize);
        let mut uploaded = false;
        let mut commands = CommandArena::default();
        let mut stamp = 0u64;
        if may_upload {
            if !self.buffer_cache_runtime.arena().is_enabled()
                || self.buffer_cache_runtime.arena().is_collecting()
            {
                // Revert to lent inline buffer upload only when BufferArena is unavailable.
                // Guest bytes are already written; inline_buffer_half is idempotent on guest RAM.
                return false;
            }
            if self.scheduler.has_pending_arena()
                && !self.render_follower.as_ref().is_some_and(|h| h.sender.pending())
            {
                self.scheduler.flush_pending_arena();
            }
            self.buffer_cache.nx2_note_list_host_write(cpu_addr, copy_size);
            let arena = self.take_free_arena();
            self.buffer_cache_runtime.arena().begin_collect(arena);
            {
                let Self {
                    buffer_cache,
                    buffer_cache_runtime,
                    memory_allocator,
                    unlend_capture,
                    ..
                } = self;
                let mut back_runtime = vk_buffer_cache::Runtime {
                    this: buffer_cache_runtime,
                    memory_allocator,
                    scheduler: None,
                    state_tracker: None,
                    staging_pool: None,
                    guest_descriptor_queue: unlend_capture,
                    compute_pass_descriptor_queue: None,
                    descriptor_pool: None,
                };
                uploaded =
                    buffer_cache.inline_memory(&mut back_runtime, cpu_addr, memory.len(), memory);
            }
            let (collected, closed_stamp) = self.buffer_cache_runtime.arena().close_collect();
            commands = collected;
            stamp = closed_stamp;
        } else {
            self.buffer_cache.nx2_note_list_host_write(cpu_addr, copy_size);
        }
        if !uploaded {
            match self.accumulated_invalidations.last_mut() {
                Some((begin, size)) if *begin + *size as u64 == cpu_addr => *size += memory.len(),
                _ => self.accumulated_invalidations.push((cpu_addr, memory.len())),
            }
        }
        if commands.empty() && !query && !uploaded {
            return true;
        }
        if !self.render_flush_active.load(Ordering::Relaxed) {
            self.render_flush_active.store(true, Ordering::Release);
        }
        self.unlend_sequence += 1;
        let seq = self.unlend_sequence;
        let host = self.render_follower.as_mut().expect("render_follower checked");
        let mut commands = Some(commands);
        let free_arenas = &mut self.free_arenas;
        host.sender.emplace(seq, |slot| {
            slot.kind = RenderPacketKind::InlineUpload;
            let mut old = std::mem::replace(
                &mut slot.inline_upload,
                PostedInlineUpload {
                    commands: commands.take().unwrap_or_default(),
                    stamp,
                    addr: cpu_addr,
                    size: copy_size,
                    query,
                    uploaded,
                },
            );
            if free_arenas.len() < 16 {
                old.commands.clear();
                free_arenas.push(old.commands);
            }
        });
        true
    }

    /// Non-draining `InvalidateGPUCache` (`vk_rasterizer.cpp:5440`): applies clean CPU writes on
    /// `GPUBack` and posts texture-page writes asynchronously when no shader or GPU-modified buffer
    /// page is touched.
    pub fn try_unlend_invalidate_gpu_cache(&mut self) -> bool {
        if self.render_follower.is_none() {
            return false;
        }
        self.note_cpu_writes_unlent() && !self.gpu.has_pending_gather()
    }

    /// `accelerate_inline_to_memory` without draining `GPURender` for deferred buffer-only writes.
    pub fn accelerate_inline_to_memory_unlent(
        &mut self,
        channel: &mut ChannelInfo<'_>,
        address: GPUVAddr,
        memory: &[u8],
    ) {
        let mut pieces = Vec::new();
        let mut offset = 0;
        if split_inline_write(channel.gpu_memory, address, memory, |piece_address, piece| {
            pieces.push((piece_address, offset, piece.len()));
            offset += piece.len();
        }) {
            for (piece_address, offset, size) in pieces {
                self.inline_to_memory_piece_unlent(
                    channel,
                    piece_address,
                    &memory[offset..offset + size],
                );
            }
            return;
        }
        self.inline_to_memory_piece_unlent(channel, address, memory);
    }

    fn inline_to_memory_piece_unlent(
        &mut self,
        channel: &mut ChannelInfo<'_>,
        address: GPUVAddr,
        memory: &[u8],
    ) {
        static INLINE_TRACE_ACTIVE: LazyLock<bool> =
            LazyLock::new(|| std::env::var_os("NX2EMU_SEM_WATCH").is_some());
        if *INLINE_TRACE_ACTIVE {
            Self::trace_inline_to_memory(address, memory);
        }
        let Some(cpu_addr) = channel.gpu_memory.gpu_to_cpu_address(address) else {
            return;
        };
        if self.try_unlend_inline_to_device_memory(cpu_addr, memory) {
            return;
        }
        self.drain_render_follower();
        self.note_cpu_writes();
        self.inline_to_device_memory(cpu_addr, memory);
    }

    fn note_draw_lend(&mut self, reason: LendReason) -> bool {
        self.unlent_stats.lent_draws += 1;
        self.unlent_stats.draw_lend_reasons[reason as usize] += 1;
        false
    }

    /// `RasterizerVulkan::TryUnlendDraw` (`vk_rasterizer.cpp:2139-2435`).
    fn try_unlend_draw(
        &mut self,
        channel: &mut ChannelInfo<'_>,
        gpu_memory_arc: &Arc<MemoryManager>,
        is_indexed: bool,
        draw_params: DrawParams,
    ) -> bool {
        self.try_unlend_draw_impl(channel, gpu_memory_arc, is_indexed, draw_params, None)
    }

    fn try_unlend_draw_impl(
        &mut self,
        channel: &mut ChannelInfo<'_>,
        gpu_memory_arc: &Arc<MemoryManager>,
        is_indexed: bool,
        draw_params: DrawParams,
        indirect_params: Option<crate::buffer_cache::buffer_cache_base::IndirectParams>,
    ) -> bool {
        if self.render_follower.is_none() || self.bound_channel_id < 0 {
            return self.note_draw_lend(LendReason::Disabled);
        }
        if self.frame_dump.is_capturing
            || self.frame_dump.is_counting
            || render_trace::enabled()
            || draw_reuse_probe_enabled()
            || crate::query_cache::frame_trace::enabled()
            || channel.maxwell3d.regs.transform_feedback_enabled != 0
        {
            return self.note_draw_lend(LendReason::Mode);
        }
        let draw_state = &channel.maxwell3d.draw_manager.draw_state;
        let topology = draw_state.topology;
        if topology == maxwell::PrimitiveTopology::Quads
            || topology == maxwell::PrimitiveTopology::QuadStrip
        {
            let first = u64::from(draw_state.vertex_buffer.first);
            let count = u64::from(draw_state.vertex_buffer.count);
            if indirect_params.is_some()
                || is_indexed
                || (topology == maxwell::PrimitiveTopology::QuadStrip && count < 4)
                || (count >= 4
                    && !self
                        .buffer_cache_runtime
                        .has_quad_index_capacity(topology, (first + count) as u32))
            {
                return self.note_draw_lend(LendReason::Topology);
            }
        }
        if is_indexed
            && channel.maxwell3d.regs.index_buffer.format == maxwell::IndexFormat::UnsignedByte
            && !self.device.is_ext_index_type_uint8_supported()
        {
            return self.note_draw_lend(LendReason::Topology);
        }
        let unlend_mesh = self.device.is_ext_mesh_shader_supported() && !mesh_draws_disabled();
        if channel.maxwell3d.regs.is_mesh_enabled() && !unlend_mesh {
            return self.note_draw_lend(LendReason::Mode);
        }
        if !self.note_cpu_writes_unlent() {
            return self.note_draw_lend(LendReason::CpuWrites);
        }
        if !self.try_unlend_flush_caching(channel) {
            return self.note_draw_lend(LendReason::FlushCaching);
        }
        let maxwell3d_ptr = std::ptr::from_ref::<Maxwell3D>(channel.maxwell3d);
        let key_unchanged = self.unlent_lookup.engine == maxwell3d_ptr
            && self.unlent_lookup.lookups == self.pipeline_cache.graphics_lookups()
            && self.unlent_lookup.topology == topology
            && channel
                .maxwell3d
                .render_view_writes
                .as_deref()
                .is_some_and(|w| !w.key_words_written(channel.maxwell3d));
        let Some((pipeline_ptr, back_spec)) = self.pipeline_cache.try_unlent_graphics_pipeline(
            channel.maxwell3d,
            channel.gpu_memory,
            key_unchanged,
            unlend_mesh,
        ) else {
            return self.note_draw_lend(LendReason::NotBuilt);
        };
        if indirect_params.is_some() && back_spec.is_mesh_pipeline {
            return self.note_draw_lend(LendReason::Mode);
        }
        if self.buffer_cache_runtime.nx2_slots().has_owed() {
            let owed_serial = self.buffer_cache_runtime.nx2_slots().owed_serial();
            let map_serial = channel.gpu_memory.map_serial();
            let mut cur_cbufs = [(0u64, 0u32); 8];
            let mut cur_count = 0usize;
            let mut overflow = false;
            for (stage, &mask) in back_spec.handle_constant_buffers.iter().enumerate() {
                let cbufs = &channel.maxwell3d.state.shader_stages[stage].const_buffers;
                let mut bits = mask;
                while bits != 0 {
                    let index = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    if index >= cbufs.len() {
                        break;
                    }
                    let cbuf = &cbufs[index];
                    let entry = if cbuf.enabled { (cbuf.address, cbuf.size) } else { (0, 0) };
                    if cur_count < 8 {
                        cur_cbufs[cur_count] = entry;
                        cur_count += 1;
                    } else {
                        overflow = true;
                        break;
                    }
                }
            }
            let cached_clean = !overflow
                && self.owed_clean.pipeline == pipeline_ptr as usize
                && self.owed_clean.owed_serial == owed_serial
                && self.owed_clean.map_serial == map_serial
                && self.owed_clean.engine == maxwell3d_ptr
                && usize::from(self.owed_clean.cbuf_count) == cur_count
                && self.owed_clean.cbufs[..cur_count] == cur_cbufs[..cur_count];
            if !cached_clean {
                let mut owes = false;
                'owed_check: for (stage, &mask) in
                    back_spec.handle_constant_buffers.iter().enumerate()
                {
                    let cbufs = &channel.maxwell3d.state.shader_stages[stage].const_buffers;
                    let mut bits = mask;
                    while bits != 0 {
                        let index = bits.trailing_zeros() as usize;
                        bits &= bits - 1;
                        if index >= cbufs.len() {
                            break;
                        }
                        let cbuf = &cbufs[index];
                        if !cbuf.enabled || cbuf.address == 0 || cbuf.size == 0 {
                            continue;
                        }
                        let (r_begin, r_end) = back_spec.handle_ranges[stage][index];
                        let w_begin =
                            if r_begin < r_end && r_begin < cbuf.size { r_begin } else { 0 };
                        let w_end = if r_begin < r_end { r_end.min(cbuf.size) } else { cbuf.size };
                        if w_end <= w_begin {
                            continue;
                        }
                        let w_addr = cbuf.address + u64::from(w_begin);
                        let w_size = w_end - w_begin;
                        let page_mask = DEVICE_PAGESIZE - 1;
                        if u64::from(w_size) <= DEVICE_PAGESIZE - (w_addr & page_mask) {
                            if let Some(dev_page) = self.buffer_cache.lookup_gpu_page_device_fast(
                                channel.gpu_memory,
                                w_addr & !page_mask,
                                map_serial,
                            ) && self
                                .buffer_cache_runtime
                                .nx2_slots()
                                .owes(dev_page + (w_addr & page_mask), u64::from(w_size))
                            {
                                owes = true;
                                break 'owed_check;
                            }
                            continue;
                        }
                        if w_size <= 0x1_0000 {
                            let mut cur = w_addr;
                            let mut rem = w_size;
                            while rem != 0 {
                                let off = (cur & page_mask) as u32;
                                let chunk = rem.min(DEVICE_PAGESIZE as u32 - off);
                                if let Some(dev_page) =
                                    self.buffer_cache.lookup_gpu_page_device_fast(
                                        channel.gpu_memory,
                                        cur & !page_mask,
                                        map_serial,
                                    )
                                    && self
                                        .buffer_cache_runtime
                                        .nx2_slots()
                                        .owes(dev_page + u64::from(off), u64::from(chunk))
                                {
                                    owes = true;
                                    break 'owed_check;
                                }
                                cur += u64::from(chunk);
                                rem -= chunk;
                            }
                            continue;
                        }
                        for (device_addr, size) in
                            channel.gpu_memory.get_submapped_device_range(w_addr, w_size as usize)
                        {
                            if self.buffer_cache_runtime.nx2_slots().owes(device_addr, size as u64)
                            {
                                owes = true;
                                break 'owed_check;
                            }
                        }
                    }
                }
                if owes {
                    return self.note_draw_lend(LendReason::ListOwed);
                }
                if !overflow {
                    self.owed_clean = OwedCleanCache {
                        pipeline: pipeline_ptr as usize,
                        owed_serial,
                        map_serial,
                        engine: maxwell3d_ptr,
                        cbuf_count: cur_count as u8,
                        cbufs: cur_cbufs,
                    };
                }
            }
        }
        if !back_spec.is_mesh_pipeline && self.buffer_cache_runtime.has_vertex_repack_pass() {
            let dyn_vi = back_spec.has_dynamic_vertex_input;
            let flags = &channel.maxwell3d.dirty.flags;
            if flags.get(Dirty::VertexInput as usize)
                || flags.get(common_dirty::VertexBuffers as usize)
                || dyn_vi != self.last_repack_dynamic_input
                || maxwell3d_ptr != self.last_repack_engine
            {
                let next_mask = self
                    .buffer_cache_runtime
                    .compute_vertex_repack_mask(&channel.maxwell3d.regs, dyn_vi);
                if next_mask != 0 {
                    return self.note_draw_lend(LendReason::Repack);
                }
                self.last_repack_dynamic_input = dyn_vi;
                self.last_repack_engine = maxwell3d_ptr;
                if self.buffer_cache_runtime.vertex_repack_bindings_mask() != 0 {
                    let repack_dirty = self
                        .buffer_cache_runtime
                        .set_vertex_repack_layout(&channel.maxwell3d.regs, dyn_vi);
                    if repack_dirty != 0 {
                        const {
                            assert!(
                                common_dirty::VertexBuffer0 == 16
                                    && common_dirty::VertexBuffer31 == 47
                            );
                        }
                        let flags = &mut channel.maxwell3d.dirty.flags;
                        flags.set(common_dirty::VertexBuffers as usize);
                        flags.set(Dirty::VertexInput as usize);
                        flags.words_mut()[0] |= u64::from(repack_dirty) << 16;
                    }
                }
            }
        }
        if !back_spec.is_mesh_pipeline && self.buffer_cache_runtime.any_vertex_repacked() {
            return self.note_draw_lend(LendReason::Repack);
        }
        if !back_spec.is_mesh_pipeline && self.unlent_vb_engine != maxwell3d_ptr {
            const {
                assert!(common_dirty::VertexBuffer0 == 16 && common_dirty::VertexBuffer31 == 47);
            }
            channel.maxwell3d.dirty.flags.words_mut()[0] |= 0xFFFF_FFFF_u64 << 16;
        }

        if self.scheduler.has_pending_arena()
            && !self.render_follower.as_ref().is_some_and(|h| h.sender.pending())
        {
            self.scheduler.flush_pending_arena();
        }
        self.buffer_cache.apply_deleted_flags(channel.maxwell3d);
        let has_active_delta = if nx2_fast_draw::uniform_delta_enabled() {
            nx2_fast_draw::take_delta(&mut self.taken_delta);
            let active_delta = (!self.uniform_writes_lost).then_some(&self.taken_delta);
            self.buffer_cache.begin_graphics_uniforms(channel.gpu_memory, active_delta);
            active_delta.is_some()
        } else {
            self.buffer_cache.begin_graphics_uniforms(channel.gpu_memory, None);
            false
        };
        self.uniform_writes_lost = false;
        self.taken_delta_unconsumed = false;

        let forwarded = *nx2_render_view::forwarded();
        let start_flags = channel.maxwell3d.dirty.flags.and(forwarded);
        let vulkan_key_mask = self.vulkan_key_mask;
        let writes = channel.maxwell3d.render_view_writes.get_or_insert_with(|| {
            let mut w = Box::new(nx2_render_view::Writes::new());
            w.set_key_mask(vulkan_key_mask);
            w
        });
        writes.key_words_seen();
        self.unlent_lookup = UnlentLookup {
            engine: maxwell3d_ptr,
            lookups: self.pipeline_cache.graphics_lookups(),
            topology,
        };
        if !self.render_flush_active.load(Ordering::Relaxed) {
            self.render_flush_active.store(true, Ordering::Release);
        }
        self.unlend_sequence += 1;
        let seq = self.unlend_sequence;
        let channel_id = self.bound_channel_id;
        self.unlent_stats.unlent_draws += 1;

        let Self {
            render_follower,
            buffer_cache,
            buffer_cache_runtime,
            pipeline_cache,
            memory_allocator,
            unlend_capture,
            unlent_vb_engine,
            taken_delta,
            ..
        } = self;
        let back_caches = pipeline_cache.back_half_cache_mut(pipeline_ptr);
        let active_delta = has_active_delta.then_some(&*taken_delta);
        let host = render_follower.as_mut().expect("render_follower checked");
        host.sender.emplace(seq, |slot| {
            slot.kind = RenderPacketKind::Draw;
            let draw = &mut slot.draw;
            draw.channel_id = channel_id;
            if draw.gpu_memory.as_ref().is_none_or(|m| !Arc::ptr_eq(m, gpu_memory_arc)) {
                draw.gpu_memory = Some(Arc::clone(gpu_memory_arc));
            }
            draw.pipeline = pipeline_ptr;
            draw.params = draw_params;
            draw.is_indexed = is_indexed;
            draw.indirect = None;

            let arena_storage = std::mem::take(&mut draw.half.commands);
            buffer_cache_runtime.arena().begin_collect(arena_storage);
            {
                let mut back_runtime = vk_buffer_cache::Runtime {
                    this: buffer_cache_runtime,
                    memory_allocator,
                    scheduler: None,
                    state_tracker: None,
                    staging_pool: None,
                    guest_descriptor_queue: unlend_capture,
                    compute_pass_descriptor_queue: None,
                    descriptor_pool: None,
                };
                back_spec.configure_back(
                    channel.maxwell3d,
                    channel.gpu_memory,
                    buffer_cache,
                    &mut back_runtime,
                    back_caches,
                    active_delta,
                    is_indexed,
                    &mut draw.half,
                );
            }
            if let Some(ind) = indirect_params {
                let (buffer, offset) = buffer_cache.get_draw_indirect_buffer();
                let (count_buffer, count_offset) = if ind.include_count {
                    let (cbuf, coff) = buffer_cache.get_draw_indirect_count();
                    (cbuf.handle(), u64::from(coff))
                } else {
                    (vk::Buffer::null(), 0)
                };
                draw.indirect = Some(UnlentIndirectDraw {
                    buffer: buffer.handle(),
                    offset: u64::from(offset),
                    count_buffer,
                    count_offset,
                    max_draws: ind.max_draw_counts as u32,
                    stride: ind.stride as u32,
                    is_indexed: ind.is_indexed,
                    include_count: ind.include_count,
                    is_byte_count: ind.is_byte_count,
                });
            }
            if !back_spec.is_mesh_pipeline {
                *unlent_vb_engine = maxwell3d_ptr;
            }
            let (commands, stamp) = buffer_cache_runtime.arena().close_collect();
            draw.half.commands = commands;
            draw.half.stamp = stamp;

            let mut writes = channel.maxwell3d.render_view_writes.take().unwrap_or_else(|| {
                let mut w = Box::new(nx2_render_view::Writes::new());
                w.set_key_mask(vulkan_key_mask);
                w
            });
            writes.pack_into(channel.maxwell3d, true, &mut slot.view);
            channel.maxwell3d.render_view_writes = Some(writes);
            commit_unlent_draw_flags(
                &mut slot.view.raised,
                &mut channel.maxwell3d.dirty.flags,
                start_flags,
                forwarded,
            );
        });
        true
    }

    /// `RasterizerVulkan::PlayUnlentDraw` (`vk_rasterizer.cpp:2437-2525`): runs on `"GPURender"`.
    fn play_unlent_draw(&mut self, draw: &mut UnlentDraw, view_packet: &nx2_render_view::Packet) {
        let inline_ring_end = draw.half.inline_ring_end;
        let Some(gpu_memory) = draw.gpu_memory.as_deref() else {
            if let Some(resolver) = &self.render_uniforms {
                resolver.release_inline(inline_ring_end);
            }
            return;
        };
        let mut view = self.take_render_view_with_packet(draw.channel_id, view_packet);
        // SAFETY: `view` lives until the end of this function, and `guard` restores the previous
        // `dirty.flags` pointer on every exit path before `view` is put back.
        let prev_flags = unsafe { self.state_tracker.swap_flags(&mut view.dirty.flags) };
        let _guard = SwapFlagsGuard {
            state_tracker: std::ptr::from_mut(&mut self.state_tracker),
            prev: prev_flags,
        };

        self.flush_work(&view, false);

        let mut kepler_dummy =
            self.render_kepler_dummy.take().unwrap_or_else(|| Box::new(KeplerCompute::default()));
        // SAFETY: `draw.pipeline` is exclusively owned by `GPURender` while packets are in flight.
        let pipeline = unsafe { &mut *draw.pipeline };
        let configured = {
            let mut channel = ChannelInfo {
                maxwell3d: &mut view,
                kepler_compute: &mut kepler_dummy,
                gpu_memory,
                front: None,
                queries: None,
            };
            pipeline.configure_render(
                &mut self.scheduler,
                &mut self.state_tracker,
                &mut self.texture_cache,
                &mut self.texture_cache_runtime,
                &self.memory_allocator,
                &mut self.staging_pool,
                &mut self.blit_image,
                &mut self.descriptor_pool,
                &mut self.guest_descriptor_queue,
                &mut self.compute_pass_descriptor_queue,
                &mut self.descriptor_buffer_ring,
                self.bindless_heap.as_mut(),
                &mut self.render_pass_cache,
                &mut channel,
                self.null_buffer_address,
                self.render_uniforms.as_mut(),
                &self.device_memory,
                &mut draw.half,
                draw.params.is_indexed,
            )
        };
        if let Some(resolver) = &self.render_uniforms {
            resolver.release_inline(inline_ring_end);
        }
        if configured {
            let mut channel = ChannelInfo {
                maxwell3d: &mut view,
                kepler_compute: &mut kepler_dummy,
                gpu_memory,
                front: None,
                queries: None,
            };
            self.update_dynamic_states_impl(&mut channel, Some(pipeline), true);
            const {
                assert!(common_dirty::VertexBuffer0 == 16 && common_dirty::VertexBuffer31 == 47);
            }
            channel.maxwell3d.dirty.flags.clear(common_dirty::VertexBuffers as usize);
            channel.maxwell3d.dirty.flags.words_mut()[0] &= !(0xFFFF_FFFF_u64 << 16);
            if self.query_cache_runtime.segments().hcr_is_set()
                && !self.query_cache_runtime.segments().hcr_is_running()
            {
                queries_render!(self, Some(&*channel.maxwell3d), notify_segment(true));
            }
            let zpass = channel.maxwell3d.regs.zpass_pixel_count_enable != 0;
            if self.query_cache_runtime.segments().samples_started() != zpass {
                queries_render!(
                    self,
                    Some(&*channel.maxwell3d),
                    counter_enable(QueryType::ZPassPixelCount64, zpass)
                );
            }
            let hashes = pipeline.shader_hashes();
            self.scheduler.trace_graphics_pipeline(hashes);
            self.trace_draw_hashes = (hashes[1], hashes[5]);
            if let Some(ind) = draw.indirect {
                let (v_hash, f_hash) = self.trace_draw_hashes;
                self.scheduler.record_with_worker(move |cmdbuf, worker| {
                    if worker.graphics_pipeline_missing() {
                        return;
                    }
                    if ind.is_byte_count {
                        cmdbuf.draw_indirect_byte_count_ext(
                            1, 0, ind.buffer, ind.offset, 0, ind.stride,
                        );
                    } else if ind.include_count {
                        if ind.is_indexed {
                            cmdbuf.draw_indexed_indirect_count(
                                ind.buffer,
                                ind.offset,
                                ind.count_buffer,
                                ind.count_offset,
                                ind.max_draws,
                                ind.stride,
                            );
                        } else {
                            cmdbuf.draw_indirect_count(
                                ind.buffer,
                                ind.offset,
                                ind.count_buffer,
                                ind.count_offset,
                                ind.max_draws,
                                ind.stride,
                            );
                        }
                    } else {
                        worker.trace_gpu_work(cmdbuf, v_hash, f_hash, [0; 3], || {
                            if ind.is_indexed {
                                cmdbuf.draw_indexed_indirect(
                                    ind.buffer,
                                    ind.offset,
                                    ind.max_draws,
                                    ind.stride,
                                );
                            } else {
                                cmdbuf.draw_indirect(
                                    ind.buffer,
                                    ind.offset,
                                    ind.max_draws,
                                    ind.stride,
                                );
                            }
                        });
                    }
                });
            } else if pipeline.is_mesh_pipeline() {
                let groups = draw.params.num_vertices;
                self.scheduler.record_with_worker(move |cmdbuf, worker| {
                    if worker.graphics_pipeline_missing() {
                        return;
                    }
                    cmdbuf.draw_mesh_tasks_ext(groups, 1, 1);
                });
            } else {
                record_direct_draw(&mut self.scheduler, draw.params, self.trace_draw_hashes);
            }
        }
        self.render_kepler_dummy = Some(kepler_dummy);
        drop(_guard);
        self.put_render_view(draw.channel_id, view);
    }

    /// `RasterizerVulkan::TryUnlendClear` (`vk_rasterizer.cpp:3241-3335`).
    fn try_unlend_clear(
        &mut self,
        channel: &mut ChannelInfo<'_>,
        gpu_memory_arc: &Arc<MemoryManager>,
        layer_count: u32,
    ) -> bool {
        if self.render_follower.is_none()
            || self.bound_channel_id < 0
            || self.frame_dump.is_capturing
            || self.frame_dump.is_counting
            || render_trace::enabled()
            || draw_reuse_probe_enabled()
            || crate::query_cache::frame_trace::enabled()
        {
            self.unlent_stats.lent_clears += 1;
            self.unlent_stats.clear_lend_reasons[0] += 1;
            return false;
        }
        if !self.note_cpu_writes_unlent() {
            self.unlent_stats.lent_clears += 1;
            self.unlent_stats.clear_lend_reasons[1] += 1;
            return false;
        }
        let regs = &*channel.maxwell3d.regs;
        let surface = regs.clear_surface;
        let slot = surface.rt() as usize;
        // Volume color-only clears can take `clear_volume_slices` (which reads staging / guest).
        if surface.z() == 0 && surface.s() == 0 && slot < regs.rt.len() && regs.rt[slot].depth() > 1
        {
            self.unlent_stats.lent_clears += 1;
            self.unlent_stats.clear_lend_reasons[2] += 1;
            return false;
        }
        // Whole-surface zero color clears mirror zeros into overlapping storage buffers and guest
        // memory via `zero_buffers_under_clear`; lend them so `GPUBack` owns `buffer_cache`.
        if surface.r() != 0
            && surface.g() != 0
            && surface.b() != 0
            && surface.a() != 0
            && layer_count == 1
            && slot < regs.rt.len()
        {
            let rt = &regs.rt[slot];
            if rt.address() != 0
                && rt.depth() <= 1
                && clear_covers_target(regs, rt.width, rt.height)
            {
                let format = surface::pixel_format_from_render_target_format(rt.format);
                let is_integer = surface::is_pixel_format_integer(format);
                let is_signed = surface::is_pixel_format_signed_integer(format);
                let int_size = surface::pixel_component_size_bits_integer(format) as u64;
                let zero_bits = (0..4).all(|i| {
                    let value = regs.clear_color[i];
                    let bits = if !is_integer {
                        value.to_bits()
                    } else if !is_signed {
                        ((int_size << 1) as f32 * value) as u32
                    } else {
                        (((int_size as i64 - 1) << 1) as f32 * (value - 0.5)) as i32 as u32
                    };
                    bits == 0
                });
                if zero_bits {
                    let info = crate::texture_cache::image_info::ImageInfo::from_render_target(
                        rt,
                        regs.anti_alias_samples_mode,
                    );
                    let size = texture_util::calculate_guest_size_in_bytes(&info) as u64;
                    if texture_util::guest_bytes_are_pixels(&info)
                        && channel.gpu_memory.max_continuous_range(rt.address(), size as usize)
                            as u64
                            == size
                    {
                        // If no buffer overlaps the render target and its guest memory is already
                        // all zero, `zero_buffers_under_clear` is an exact no-op, so we can unlend
                        // the clear without draining `GPURender`.
                        let mut already_clean_zero = true;
                        for (device, bytes) in channel
                            .gpu_memory
                            .get_submapped_device_range(rt.address(), size as usize)
                        {
                            if self.buffer_cache.is_region_registered(device, bytes)
                                || !self.device_memory.is_range_zero(device, bytes)
                            {
                                already_clean_zero = false;
                                break;
                            }
                        }
                        if !already_clean_zero {
                            self.unlent_stats.lent_clears += 1;
                            self.unlent_stats.clear_lend_reasons[3] += 1;
                            return false;
                        }
                    }
                }
            }
        }
        if !self.try_unlend_flush_caching(channel) {
            self.unlent_stats.lent_clears += 1;
            self.unlent_stats.clear_lend_reasons[4] += 1;
            return false;
        }
        if surface.r() == 0
            && surface.g() == 0
            && surface.b() == 0
            && surface.a() == 0
            && surface.z() == 0
            && surface.s() == 0
        {
            self.unlent_stats.unlent_clears += 1;
            return true;
        }

        if self.scheduler.has_pending_arena()
            && !self.render_follower.as_ref().is_some_and(|h| h.sender.pending())
        {
            self.scheduler.flush_pending_arena();
        }
        if !self.render_flush_active.load(Ordering::Relaxed) {
            self.render_flush_active.store(true, Ordering::Release);
        }
        self.unlend_sequence += 1;
        let seq = self.unlend_sequence;
        let channel_id = self.bound_channel_id;
        self.unlent_stats.unlent_clears += 1;
        let forwarded = nx2_render_view::forwarded();
        let vulkan_key_mask = self.vulkan_key_mask;
        let host = self.render_follower.as_mut().expect("render_follower checked");
        host.sender.emplace(seq, |slot| {
            slot.kind = RenderPacketKind::Clear;
            let clear = &mut slot.clear;
            clear.channel_id = channel_id;
            if clear.gpu_memory.as_ref().is_none_or(|m| !Arc::ptr_eq(m, gpu_memory_arc)) {
                clear.gpu_memory = Some(Arc::clone(gpu_memory_arc));
            }
            clear.layer_count = layer_count;
            let mut writes = channel.maxwell3d.render_view_writes.take().unwrap_or_else(|| {
                let mut w = Box::new(nx2_render_view::Writes::new());
                w.set_key_mask(vulkan_key_mask);
                w
            });
            writes.pack_into(channel.maxwell3d, true, &mut slot.view);
            channel.maxwell3d.render_view_writes = Some(writes);
            commit_unlent_clear_flags(
                &mut slot.view.raised,
                &mut channel.maxwell3d.dirty.flags,
                *forwarded,
            );
        });
        true
    }

    /// `RasterizerVulkan::PlayUnlentClear` (`vk_rasterizer.cpp:3336-3360`): runs on `"GPURender"`.
    fn play_unlent_clear(
        &mut self,
        clear: &mut UnlentClear,
        view_packet: &nx2_render_view::Packet,
    ) {
        let Some(gpu_memory) = clear.gpu_memory.as_deref() else {
            return;
        };
        let mut view = self.take_render_view_with_packet(clear.channel_id, view_packet);
        // SAFETY: `view` outlives `_guard`, which restores the previous `dirty.flags` pointer.
        let prev_flags = unsafe { self.state_tracker.swap_flags(&mut view.dirty.flags) };
        let _guard = SwapFlagsGuard {
            state_tracker: std::ptr::from_mut(&mut self.state_tracker),
            prev: prev_flags,
        };
        self.flush_work(&view, false);
        let mut kepler_dummy =
            self.render_kepler_dummy.take().unwrap_or_else(|| Box::new(KeplerCompute::default()));
        {
            let mut channel = ChannelInfo {
                maxwell3d: &mut view,
                kepler_compute: &mut kepler_dummy,
                gpu_memory,
                front: None,
                queries: None,
            };
            self.clear_impl_inner(&mut channel, clear.layer_count, true);
        }
        self.render_kepler_dummy = Some(kepler_dummy);
        drop(_guard);
        self.put_render_view(clear.channel_id, view);
    }

    /// `RasterizerVulkan::TryUnlendDispatch` (`vk_rasterizer.cpp:3722-3905`).
    fn try_unlend_dispatch(
        &mut self,
        channel: &mut ChannelInfo<'_>,
        gpu_memory_arc: &Arc<MemoryManager>,
    ) -> bool {
        if self.render_follower.is_none() || self.bound_channel_id < 0 {
            self.unlent_stats.lent_dispatches += 1;
            self.unlent_stats.dispatch_lend_reasons[0] += 1;
            return false;
        }
        if self.frame_dump.is_capturing
            || self.frame_dump.is_counting
            || render_trace::enabled()
            || draw_reuse_probe_enabled()
            || crate::query_cache::frame_trace::enabled()
        {
            self.unlent_stats.lent_dispatches += 1;
            self.unlent_stats.dispatch_lend_reasons[1] += 1;
            return false;
        }
        if !self.note_cpu_writes_unlent() {
            self.unlent_stats.lent_dispatches += 1;
            self.unlent_stats.dispatch_lend_reasons[2] += 1;
            return false;
        }
        if !self.try_unlend_flush_caching(channel) {
            self.unlent_stats.lent_dispatches += 1;
            self.unlent_stats.dispatch_lend_reasons[3] += 1;
            return false;
        }
        let list_slot = channel.kepler_compute.get_indirect_list_slot();
        if let Some(slot) = list_slot
            && !self.buffer_cache_runtime.nx2_slots().held(slot)
        {
            self.unlent_stats.lent_dispatches += 1;
            self.unlent_stats.dispatch_lend_reasons[4] += 1;
            return false;
        }
        let indirect_address = channel.kepler_compute.get_indirect_compute_address();
        let qmd = &channel.kepler_compute.launch_description;
        let grid = [qmd.grid_dim_x(), qmd.grid_dim_y(), qmd.grid_dim_z()];
        if indirect_address.is_none() && list_slot.is_none() {
            let max_dim = self.device.get_max_compute_work_group_count();
            if grid[0] > max_dim[0] || grid[1] > max_dim[1] || grid[2] > max_dim[2] {
                self.unlent_stats.lent_dispatches += 1;
                self.unlent_stats.dispatch_lend_reasons[5] += 1;
                return false;
            }
        }
        let Some((pipeline_ptr, back_spec)) =
            self.pipeline_cache.unlent_compute_pipeline(channel.kepler_compute, channel.gpu_memory)
        else {
            self.unlent_stats.lent_dispatches += 1;
            self.unlent_stats.dispatch_lend_reasons[6] += 1;
            return false;
        };

        if self.scheduler.has_pending_arena()
            && !self.render_follower.as_ref().is_some_and(|h| h.sender.pending())
        {
            self.scheduler.flush_pending_arena();
        }
        self.buffer_cache.compute_launch = ComputeLaunch::from(&*channel.kepler_compute);
        if !self.render_flush_active.load(Ordering::Relaxed) {
            self.render_flush_active.store(true, Ordering::Release);
        }
        self.unlend_sequence += 1;
        let seq = self.unlend_sequence;
        let channel_id = self.bound_channel_id;
        self.unlent_stats.unlent_dispatches += 1;
        let tic = channel.kepler_compute.regs.tic;
        let tsc = channel.kepler_compute.regs.tsc;
        let launch_description = channel.kepler_compute.launch_description;

        let Self {
            render_follower,
            buffer_cache,
            buffer_cache_runtime,
            memory_allocator,
            unlend_capture,
            ..
        } = self;
        let host = render_follower.as_mut().expect("render_follower checked");
        host.sender.emplace(seq, |slot| {
            slot.kind = RenderPacketKind::Dispatch;
            let dispatch = &mut slot.dispatch;
            dispatch.channel_id = channel_id;
            if dispatch.gpu_memory.as_ref().is_none_or(|m| !Arc::ptr_eq(m, gpu_memory_arc)) {
                dispatch.gpu_memory = Some(Arc::clone(gpu_memory_arc));
            }
            dispatch.pipeline = pipeline_ptr;
            dispatch.tic = tic;
            dispatch.tsc = tsc;
            dispatch.launch_description = launch_description;
            dispatch.grid = grid;
            dispatch.indirect = indirect_address.is_some() || list_slot.is_some();
            dispatch.indirect_buffer = vk::Buffer::null();
            dispatch.indirect_offset = 0;

            let arena_storage = std::mem::take(&mut dispatch.half.commands);
            buffer_cache_runtime.arena().begin_collect(arena_storage);
            {
                let mut back_runtime = vk_buffer_cache::Runtime {
                    this: buffer_cache_runtime,
                    memory_allocator,
                    scheduler: None,
                    state_tracker: None,
                    staging_pool: None,
                    guest_descriptor_queue: unlend_capture,
                    compute_pass_descriptor_queue: None,
                    descriptor_pool: None,
                };
                buffer_cache.nx2_collect_list_copies(true);
                back_spec.configure_back(
                    channel.kepler_compute,
                    channel.gpu_memory,
                    buffer_cache,
                    &mut back_runtime,
                    &mut dispatch.half,
                );
                dispatch.written_storage_buffers.clear();
                buffer_cache.for_each_written_compute_storage_buffer(
                    |buffer, offset, device_addr, gpu_addr, size, exact_size| {
                        dispatch.written_storage_buffers.push(ComputeStorageWrite {
                            buffer: buffer.handle(),
                            buffer_offset: u64::from(offset),
                            device_addr,
                            gpu_addr,
                            size,
                            exact_size,
                        });
                    },
                );
                if let Some(slot) = list_slot {
                    let (buffer, offset) = back_runtime.this.nx2_slots().dispatch_arguments(slot);
                    dispatch.indirect_buffer = buffer;
                    dispatch.indirect_offset = offset;
                } else if let Some(addr) = indirect_address {
                    let (buffer, offset) = obtain_indirect_buffer(
                        buffer_cache,
                        &mut back_runtime,
                        channel.gpu_memory,
                        addr,
                    );
                    dispatch.indirect_buffer = buffer_cache.get_buffer(buffer).handle();
                    dispatch.indirect_offset = u64::from(offset);
                }
                // The upstream reference `vk_rasterizer.cpp:3873-3886`: prepare speculative early downloads on
                // GPUBack so GPURender plays them right behind the dispatch without lending or
                // dropping early downloads.
                dispatch.early_download = if buffer_cache.has_early_downloads() {
                    let early = buffer_cache.prepare_unlent_early_download(&mut back_runtime);
                    (!early.copies.is_empty()).then_some(early)
                } else {
                    None
                };
                buffer_cache.note_work_recorded(&mut back_runtime, false);
                buffer_cache
                    .nx2_take_unlent_list_copies(&mut back_runtime, &mut dispatch.list_copies);
            }
            let (commands, stamp) = buffer_cache_runtime.arena().close_collect();
            dispatch.half.commands = commands;
            dispatch.half.stamp = stamp;
        });
        true
    }

    /// `RasterizerVulkan::PlayUnlentDispatch` (`vk_rasterizer.cpp:3909-4045`): runs on `"GPURender"`.
    fn play_unlent_dispatch(&mut self, dispatch: &mut UnlentDispatch) {
        let Some(gpu_memory) = dispatch.gpu_memory.as_deref() else {
            if let Some(resolver) = &self.render_uniforms {
                resolver.release_inline(dispatch.half.inline_ring_end);
            }
            return;
        };
        let mut view = self.take_render_view(dispatch.channel_id);
        // SAFETY: `view` outlives `_guard`, which restores the previous `dirty.flags` pointer.
        let prev_flags = unsafe { self.state_tracker.swap_flags(&mut view.dirty.flags) };
        let _guard = SwapFlagsGuard {
            state_tracker: std::ptr::from_mut(&mut self.state_tracker),
            prev: prev_flags,
        };
        self.flush_work(&view, true);
        self.texture_cache_runtime.end_depth_feedback();

        let mut kepler_dummy =
            self.render_kepler_dummy.take().unwrap_or_else(|| Box::new(KeplerCompute::default()));
        kepler_dummy.regs.tic = dispatch.tic;
        kepler_dummy.regs.tsc = dispatch.tsc;
        kepler_dummy.launch_description = dispatch.launch_description;
        let linked_tsc = dispatch.launch_description.linked_tsc();

        let recorded = Recorded(dispatch.pipeline.cast_const());
        // SAFETY: `dispatch.pipeline` is exclusively owned by `GPURender` while packets are in flight.
        let pipeline = unsafe { &mut *dispatch.pipeline };
        let defer_bind = !dispatch.written_storage_buffers.is_empty();
        let mut deferred_bind: Option<BindCommand> = None;
        let configured = {
            let mut channel = ChannelInfo {
                maxwell3d: &mut view,
                kepler_compute: &mut kepler_dummy,
                gpu_memory,
                front: None,
                queries: None,
            };
            let mut context = crate::renderer_vulkan::pipeline_helper::ConfigureContext {
                scheduler: &mut self.scheduler,
                state_tracker: &mut self.state_tracker,
                buffer_cache: None,
                buffer_cache_runtime: None,
                texture_cache: &mut self.texture_cache,
                texture_cache_runtime: &mut self.texture_cache_runtime,
                memory_allocator: &self.memory_allocator,
                staging_pool: &mut self.staging_pool,
                blit_image: &mut self.blit_image,
                descriptor_pool: &mut self.descriptor_pool,
                guest_descriptor_queue: &mut self.guest_descriptor_queue,
                compute_pass_descriptor_queue: &mut self.compute_pass_descriptor_queue,
                descriptor_buffer_ring: &mut self.descriptor_buffer_ring,
                bindless_heap: self.bindless_heap.as_mut(),
                render_pass_cache: &mut self.render_pass_cache,
                channel: &mut channel,
                null_buffer_address: self.null_buffer_address,
            };
            pipeline.configure_render(
                &mut context,
                self.render_uniforms.as_mut(),
                &self.device_memory,
                &mut dispatch.half,
                linked_tsc,
                if defer_bind { Some(&mut deferred_bind) } else { None },
            ) == ConfigureResult::Ready
        };
        if let Some(resolver) = &self.render_uniforms {
            resolver.release_inline(dispatch.half.inline_ring_end);
        }
        self.render_kepler_dummy = Some(kepler_dummy);
        if configured {
            let shader_hash = pipeline.shader_hash();
            if !pipeline.written_images().is_empty() {
                let written_images = pipeline.written_images().to_vec();
                for written_view_id in written_images {
                    let _ = textures_render!(
                        self,
                        publish_compute_collision_image_view(written_view_id)
                    );
                }
            }
            self.scheduler.request_outside_render_pass_operation_context();
            self.scheduler.note_compute_writes();
            let prepared_storage =
                self.prepare_compute_storage_writes_render(&dispatch.written_storage_buffers);
            self.scheduler.trace_compute_pipeline(shader_hash);
            let worker = self.scheduler.worker_state();
            if dispatch.indirect {
                let indirect_buffer = dispatch.indirect_buffer;
                let indirect_offset = dispatch.indirect_offset;
                if indirect_buffer != vk::Buffer::null() {
                    self.scheduler.record(move |cmdbuf| {
                        record_dispatch_barrier(cmdbuf);
                        if let Some(bind) = &mut deferred_bind {
                            bind(cmdbuf);
                        }
                        if !recorded.get().is_bound() {
                            return;
                        }
                        worker.trace_gpu_work(cmdbuf, shader_hash, 0, [0; 3], || {
                            cmdbuf.dispatch_indirect(indirect_buffer, indirect_offset);
                        });
                    });
                }
            } else {
                let dim = dispatch.grid;
                self.scheduler.record(move |cmdbuf| {
                    record_dispatch_barrier(cmdbuf);
                    if let Some(bind) = &mut deferred_bind {
                        bind(cmdbuf);
                    }
                    if !recorded.get().is_bound() {
                        return;
                    }
                    worker.trace_gpu_work(cmdbuf, shader_hash, 0, dim, || {
                        cmdbuf.dispatch(dim[0], dim[1], dim[2]);
                    });
                });
            }
            self.sync_compute_storage_writes_render(&dispatch.written_storage_buffers);
            if prepared_storage {
                self.scheduler.invalidate_state(&mut self.state_tracker);
            }
            if let Some(early) = dispatch.early_download.take() {
                self.play_unlent_read_download(early);
            }
            if !dispatch.list_copies.is_empty() {
                self.play_unlent_list_copies(&dispatch.list_copies);
            }
        }
        drop(_guard);
        self.put_render_view(dispatch.channel_id, view);
    }

    /// `BufferCache::PlayUnlentReadDownload` (upstream `buffer_cache.h:1188-1230`): runs on
    /// `"GPURender"`, allocating download staging directly from `staging_pool`, recording copy +
    /// host-read barrier directly on `scheduler`, and publishing `(staging, tick)` to `pending`.
    fn play_unlent_read_download(&mut self, download: Nx2UnlentReadDownload) {
        let Some(pending) = download.pending else {
            return;
        };
        if download.copies.is_empty() || download.total_size_bytes == 0 {
            pending.cancel();
            return;
        }
        let staging = self.staging_pool.request_direct(
            &self.memory_allocator,
            download.total_size_bytes as usize,
            MemoryUsage::Download,
            true,
        );
        let mut batch: Vec<(vk::Buffer, vk::Buffer, vk::BufferCopy)> =
            Vec::with_capacity(download.copies.len());
        for copy in &download.copies {
            if copy.src == vk::Buffer::null() || staging.buffer == vk::Buffer::null() {
                continue;
            }
            batch.push((
                copy.src,
                staging.buffer,
                vk::BufferCopy {
                    src_offset: copy.region.src_offset,
                    dst_offset: copy.region.dst_offset + staging.offset,
                    size: copy.region.size as u64,
                },
            ));
        }
        if !batch.is_empty() {
            Scheduler::count_copy(batch.len() as u64);
            self.scheduler.request_outside_render_pass_operation_context();
            self.scheduler.record(move |cmdbuf| {
                let read_barrier = vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
                    .dst_access_mask(vk::AccessFlags::TRANSFER_READ);
                cmdbuf.pipeline_barrier_memory(
                    crate::vulkan_common::vulkan_wrapper::PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &read_barrier,
                );
                for &(src, dst, region) in &batch {
                    cmdbuf.copy_buffer(src, dst, &[region]);
                }
                let host_barrier = vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::HOST_READ);
                cmdbuf.pipeline_barrier_memory(
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::HOST,
                    vk::DependencyFlags::empty(),
                    &host_barrier,
                );
            });
        }
        let mut tick = 0u64;
        self.with_render_flush_flags(|this| {
            if download.early {
                let current = this.scheduler.current_tick();
                if !this.scheduler.defer_flush() {
                    tick = this.scheduler.flush(&mut this.state_tracker);
                } else {
                    tick = current;
                }
            } else {
                tick = this.scheduler.flush(&mut this.state_tracker);
            }
        });
        pending.complete(staging, tick);
    }

    /// `BufferCache::Nx2PlayUnlentListCopies` + `BufferCacheRuntime::RecordListPageCopiesDirect`
    /// (upstream `buffer_cache.h:5015-5080`, `vk_buffer_cache.cpp:1290-1325`): runs on `"GPURender"`
    /// directly after an unlent compute dispatch, touching only `staging_pool`, `scheduler`, and
    /// the mutex-guarded `render_list_pages` (never `buffer_cache`).
    fn play_unlent_list_copies(&mut self, requests: &[Nx2UnlentListCopy]) {
        const LIST_PAGE_SIZE: usize = 1 << crate::buffer_cache::nx2::NX2_WRITTEN_PAGE_BITS;
        if requests.is_empty() {
            return;
        }
        let tick = self.scheduler.current_tick();
        let mut batch: Vec<(vk::Buffer, vk::Buffer, vk::BufferCopy)> =
            Vec::with_capacity(requests.len());
        for req in requests {
            let open_copy = {
                let map = self
                    .render_list_pages
                    .pages
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                map.get(&req.page)
                    .filter(|state| state.copy_tick == tick)
                    .and_then(|state| state.copy.clone())
            };
            let reuses = open_copy.is_some();
            let staging = open_copy.unwrap_or_else(|| {
                self.staging_pool.request_direct(
                    &self.memory_allocator,
                    LIST_PAGE_SIZE,
                    MemoryUsage::Download,
                    true,
                )
            });
            if staging.buffer != vk::Buffer::null() {
                batch.push((
                    req.src,
                    staging.buffer,
                    vk::BufferCopy {
                        src_offset: req.src_offset,
                        dst_offset: staging.offset + u64::from(req.page_offset),
                        size: u64::from(req.size),
                    },
                ));
            }
            let mut map = self
                .render_list_pages
                .pages
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let entry = map.entry(req.page).or_default();
            if let Some(old) = entry.copy.replace(staging)
                && !reuses
            {
                self.render_retired_list_copies.push((entry.copy_tick, old));
            }
            entry.copy_writes = req.writes;
            entry.copy_tick = tick;
            entry.copy_begin = req.page_offset;
            entry.copy_end = req.page_offset + req.size;
        }
        let recorded = !batch.is_empty();
        if recorded {
            let count = batch.len() as u64;
            self.scheduler.request_outside_render_pass_operation_context();
            self.scheduler.record(move |cmdbuf| {
                let pre_barrier = vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
                    .dst_access_mask(
                        vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE,
                    );
                let post_barrier = vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(
                        vk::AccessFlags::MEMORY_READ
                            | vk::AccessFlags::MEMORY_WRITE
                            | vk::AccessFlags::HOST_READ,
                    );
                cmdbuf.pipeline_barrier_memory(
                    PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &pre_barrier,
                );
                for &(src, dst, region) in &batch {
                    cmdbuf.copy_buffer(src, dst, &[region]);
                }
                cmdbuf.pipeline_barrier_memory(
                    vk::PipelineStageFlags::TRANSFER,
                    PIPELINE_STAGE_GRAPHICS_COMPUTE_TRANSFER | vk::PipelineStageFlags::HOST,
                    vk::DependencyFlags::empty(),
                    &post_barrier,
                );
            });
            Scheduler::count_copy(count);
        }
        self.render_retired_list_copies.retain_mut(|(retired_tick, staging)| {
            if !self.scheduler.is_free(*retired_tick) {
                return true;
            }
            self.staging_pool.free_deferred(staging);
            false
        });
        if recorded {
            let has_waiters = self.render_list_pages.has_waiters();
            if has_waiters
                || self.scheduler.idle_gpu_awaits_work(false)
                || !self.scheduler.defer_flush()
            {
                self.scheduler.flush(&mut self.state_tracker);
            }
            self.render_list_pages.notify_waiters();
        }
    }

    /// The query cache, its runtime and what both reach, apart from each other.
    pub fn query_parts<'a>(
        &'a mut self,
        maxwell3d: Option<&'a Maxwell3D>,
    ) -> (&'a mut QueryCache, &'a mut QueryCacheRuntime, QueryContext<'a>) {
        (&mut self.query_cache, &mut self.query_cache_runtime, query_context!(self, maxwell3d))
    }

    pub fn query_parts_render<'a>(
        &'a mut self,
        maxwell3d: Option<&'a Maxwell3D>,
    ) -> (&'a mut QueryCache, &'a mut QueryCacheRuntime, QueryContext<'a>) {
        (
            &mut self.query_cache,
            &mut self.query_cache_runtime,
            query_context_render!(self, maxwell3d),
        )
    }

    #[must_use]
    pub const fn is_posted_fence_playing(&self) -> bool {
        self.posted_fence_playing
    }

    /// `MemoryManager::FlushCaching`: the writes that the front end collected reach the caches.
    fn flush_caching(&mut self, channel: &mut ChannelInfo<'_>) {
        self.note_cpu_writes();
        let mut writes = std::mem::take(&mut self.cached_writes);
        if let Some(front) = channel.front.as_deref_mut() {
            front.flush_caching(&mut writes);
        }
        writes.inner.append(&mut self.accumulated_invalidations);
        if !writes.inner.is_empty() {
            self.inner_invalidation(&writes.inner);
        }
        if !writes.inline_data.is_empty() {
            self.invalidate_inline_data(&writes.inline_data);
        }
        if !writes.constant_buffer_data.is_empty() {
            self.invalidate_constant_buffer_data(&writes.constant_buffer_data);
        }
        writes.clear();
        self.cached_writes = writes;
    }

    /// Reads back the mesh emulation's output for the probe frame and logs how many primitives of
    /// primitive_vertices() indices it holds: unused slots, primitives with every vertex off screen
    /// and bad indices.
    fn read_mesh_emulation_probe(&mut self) {
        let probe = self.mesh_probe;
        self.mesh_probe.pending = false;
        let word = |index: u64| probe.data.word(index);
        let position = |base: u64, vertex: u32| {
            let mut result = [0.0_f32; 4];
            for (element, line) in result.iter_mut().zip(probe.position_lines) {
                if line != !0 {
                    *element = f32::from_bits(word(
                        base + u64::from(vertex) * u64::from(probe.vertex_lines) + u64::from(line),
                    ));
                }
            }
            result
        };
        let (mut triangles, mut unused_slots, mut outside, mut bad_index) =
            (0_u64, 0_u64, 0_u64, 0_u64);
        let mut sample = String::new();
        let corners = probe.primitive_vertices;
        for group in 0..probe.groups {
            let base = u64::from(group) * u64::from(probe.block_words);
            let index_base = base + u64::from(probe.max_vertices) * u64::from(probe.vertex_lines);
            for primitive in 0..probe.max_primitives {
                let mut storage = [0_u32; 3];
                for corner in 0..corners {
                    storage[corner as usize] = word(
                        index_base + u64::from(primitive) * u64::from(corners) + u64::from(corner),
                    );
                }
                let indices = &storage[..corners as usize];
                if indices[0] == spirv::MESH_EMULATION_UNUSED_VERTEX {
                    unused_slots += 1;
                    continue;
                }
                triangles += 1;
                let mut any_bad = false;
                let mut any_inside = false;
                for &vertex in indices {
                    if vertex >= probe.max_vertices {
                        any_bad = true;
                        continue;
                    }
                    let p = position(base, vertex);
                    let w = p[3].abs();
                    any_inside |= w > 0.0 && p[0].abs() <= w && p[1].abs() <= w;
                }
                bad_index += u64::from(any_bad);
                outside += u64::from(!any_inside);
                if sample.len() < 400 && triangles <= 2 {
                    for &vertex in indices {
                        let p = position(base, vertex.min(probe.max_vertices - 1));
                        sample += &format!(
                            " g{group} v{vertex} ({:.3} {:.3} {:.3} {:.3})",
                            p[0], p[1], p[2], p[3]
                        );
                    }
                }
            }
        }
        log_info!(
            "Mesh emulation probe frame {}: {} groups, {} primitives of {} vertices ({} unused \
             slots), {} with every vertex off screen, {} with a bad index; first primitives:{}",
            probe.frame,
            probe.groups,
            triangles,
            corners,
            unused_slots,
            outside,
            bad_index,
            sample
        );
    }

    /// The current submission's arena, after its counter is reset: its index in `mesh_arenas`.
    fn acquire_mesh_arena(&mut self) -> usize {
        let tick = self.scheduler.current_tick();
        if self.mesh_arenas.get(self.mesh_arena_current).is_some_and(|arena| arena.tick == tick) {
            return self.mesh_arena_current;
        }
        // A finished submission's counter holds the words its draws asked for, including those
        // that did not fit: grow later arenas to hold them.
        let max_size = mesh_fallback_buffer_limit(self.device.get_max_storage_buffer_range());
        self.mesh_arena_size = self.mesh_arena_size.min(max_size);
        for arena in &mut self.mesh_arenas {
            if arena.counted || !self.scheduler.is_free(arena.tick) {
                continue;
            }
            arena.counted = true;
            arena.counter.invalidate();
            let mapped = arena.counter.mapped();
            let words = u32::from_ne_bytes([mapped[0], mapped[1], mapped[2], mapped[3]]);
            let needed = u64::from(words) * 4;
            if needed > arena.size && self.mesh_arena_size < max_size {
                self.mesh_arena_size = (needed + needed / 4).next_power_of_two().min(max_size);
                log_info!(
                    "Mesh emulation: a submission needed {} MiB of output, arenas grow to {} MiB",
                    needed >> 20,
                    self.mesh_arena_size >> 20
                );
            }
        }
        let arena_size = self.mesh_arena_size;
        self.mesh_arenas.retain(|arena| !(arena.counted && arena.size < arena_size));
        let index = match self.mesh_arenas.iter().position(|arena| arena.counted) {
            Some(index) => index,
            None => {
                let make_buffer = |size: u64, memory: MemoryUsage| {
                    self.memory_allocator
                        .create_buffer(
                            &vk::BufferCreateInfo::default()
                                .size(size)
                                .usage(vk::BufferUsageFlags::STORAGE_BUFFER)
                                .sharing_mode(vk::SharingMode::EXCLUSIVE),
                            memory,
                        )
                        .expect("vmaCreateBuffer")
                };
                let arena = MeshArena {
                    buffer: make_buffer(arena_size, MemoryUsage::DeviceLocal),
                    counter: make_buffer(4, MemoryUsage::Download),
                    size: arena_size,
                    tick: 0,
                    counted: false,
                };
                self.mesh_arenas.push(arena);
                self.mesh_arenas.len() - 1
            }
        };
        // The GPU is done with this arena, and this submission's commands have not been sent yet.
        let arena = &mut self.mesh_arenas[index];
        arena.counter.mapped_mut()[..4].fill(0);
        arena.counter.flush();
        arena.tick = tick;
        arena.counted = false;
        self.mesh_arena_current = index;
        index
    }

    fn release_mesh_emulation_buffers(&mut self) {
        for reference in &mut self.mesh_draw_buffers {
            self.staging_pool.free_deferred(reference);
        }
        self.mesh_draw_buffers.clear();
        if self.mesh_arena_used {
            self.mesh_arena_used = false;
            self.mesh_arenas[self.mesh_arena_current].tick = self.scheduler.current_tick();
        }
    }

    fn prepare_mesh_emulation(
        &mut self,
        maxwell3d: &Maxwell3D,
        pipeline: &mut GraphicsPipeline,
        is_indexed: bool,
    ) -> bool {
        const ARGS_BYTES: u64 = spirv::MESH_EMULATION_ARGS_WORDS as u64 * 4;
        let draw_state = &maxwell3d.draw_manager.draw_state;
        let groups = make_draw_params(draw_state, 1, is_indexed)
            .num_vertices
            .min(self.device.get_max_compute_work_group_count()[0]);
        {
            let counts = &mut self.mesh_draw_counts;
            if self.render_trace_frame != counts.last_frame {
                if counts.last_frame != u64::MAX {
                    counts.frames += 1;
                    counts.frames_drawn += u64::from(counts.frame_drawn);
                }
                counts.last_frame = self.render_trace_frame;
                counts.frame_drawn = false;
            }
            counts.draws += 1;
            counts.empty += u64::from(groups == 0);
            counts.total_groups += u64::from(groups);
            counts.frame_drawn |= groups != 0;
            if counts.draws % 2000 == 0 {
                log_info!(
                    "Mesh emulation draws: {} ({} with no groups), {} groups; frames with emulated \
                     draws: {} of {}",
                    counts.draws,
                    counts.empty,
                    counts.total_groups,
                    counts.frames_drawn,
                    counts.frames
                );
            }
        }
        if groups == 0 {
            pipeline.set_mesh_emulation_chunks(MeshEmulationChunks::new());
            return true;
        }
        let has_task = pipeline.mesh_emulation_has_task();
        let limit = mesh_fallback_buffer_limit(self.device.get_max_storage_buffer_range());
        let block_bytes = pipeline.mesh_emulation_block_bytes();
        let payload_bytes = u64::from(pipeline.mesh_emulation_payload_stride()) * 4;
        let groups_per_chunk = mesh_fallback_groups_per_chunk(
            limit,
            if has_task { payload_bytes } else { block_bytes },
        );
        if groups_per_chunk == 0 || (has_task && limit < ARGS_BYTES) {
            return false;
        }
        let args_stride =
            align_up(ARGS_BYTES, self.device.get_storage_buffer_alignment().max(4) as usize);
        let args_size = u64::from((groups - 1) / groups_per_chunk) * args_stride + ARGS_BYTES;
        if has_task && args_size > limit {
            return false;
        }
        if groups > groups_per_chunk && !self.mesh_chunking_logged {
            self.mesh_chunking_logged = true;
            log_info!(
                "Mesh emulation: splitting {} {} workgroups into chunks of at most {} (buffer \
                 limit {} bytes)",
                groups,
                if has_task { "task" } else { "mesh" },
                groups_per_chunk,
                limit
            );
        }

        if self.mesh_probe.pending && self.scheduler.is_free(self.mesh_probe.tick) {
            self.read_mesh_emulation_probe();
        }
        if self.mesh_task_probe.pending && self.scheduler.is_free(self.mesh_task_probe.tick) {
            self.mesh_task_probe.pending = false;
            let words: [u32; spirv::MESH_EMULATION_ARGS_WORDS as usize] =
                std::array::from_fn(|index| self.mesh_task_probe.args.word(index as u64));
            log_info!(
                "Mesh emulation task probe: {} tasks asked for {} mesh workgroups, {} dispatched \
                 at arena word {} (arena {} words)",
                self.mesh_task_probe.tasks,
                words[spirv::MESH_EMULATION_ARGS_REQUESTED as usize],
                words[0],
                words[spirv::MESH_EMULATION_ARGS_BASE as usize],
                self.mesh_task_probe.capacity
            );
        }
        static PROBE: LazyLock<bool> =
            LazyLock::new(|| std::env::var_os("NX2EMU_MESH_EMULATION_PROBE").is_some());
        let probe_frame = *PROBE && self.render_trace_frame % 60 == 0;
        let arena = has_task.then(|| {
            let index = self.acquire_mesh_arena();
            let arena = &self.mesh_arenas[index];
            (*arena.buffer, *arena.counter, arena.size)
        });
        self.mesh_arena_used = has_task;

        fn request(
            this: &mut RasterizerVulkan,
            size: u64,
            download: bool,
        ) -> (vk::DescriptorBufferInfo, MappedBytes) {
            let usage = if download { MemoryUsage::Download } else { MemoryUsage::DeviceLocal };
            let reference = this.staging_pool.request(
                &this.memory_allocator,
                &mut this.scheduler,
                size as usize,
                usage,
                true,
            );
            let info = vk::DescriptorBufferInfo {
                buffer: reference.buffer,
                offset: reference.offset,
                range: size,
            };
            let span = reference.mapped_span();
            let span = &span[(reference.offset as usize).min(span.len())..];
            let bytes = MappedBytes { data: span.as_ptr(), size: span.len() };
            this.mesh_draw_buffers.push(reference);
            (info, bytes)
        }

        let mut chunks = MeshEmulationChunks::new();
        let probe_task = arena.is_some() && probe_frame && !self.mesh_task_probe.pending;
        let (args, args_span) =
            if arena.is_some() { request(self, args_size, probe_task) } else { Default::default() };
        let mut first = 0;
        while first < groups {
            let count = (groups - first).min(groups_per_chunk);
            let mut chunk = MeshEmulationChunk::default();
            chunk.first_group = first;
            chunk.groups = count;
            if let Some((buffer, counter, size)) = arena {
                chunk.output = vk::DescriptorBufferInfo { buffer, offset: 0, range: size };
                chunk.task_buffers = [
                    request(self, u64::from(count) * payload_bytes, false).0,
                    request(self, u64::from(count) * 4, false).0,
                    vk::DescriptorBufferInfo {
                        buffer: args.buffer,
                        offset: args.offset + chunks.len() as u64 * args_stride,
                        range: ARGS_BYTES,
                    },
                    vk::DescriptorBufferInfo { buffer: counter, offset: 0, range: 4 },
                ];
                if probe_task && first == 0 && args_span.size as u64 >= ARGS_BYTES {
                    self.mesh_task_probe = MeshTaskProbe {
                        args: args_span,
                        tick: self.scheduler.current_tick(),
                        tasks: count,
                        capacity: (size / 4) as u32,
                        pending: true,
                    };
                }
            } else {
                let probe_draw = probe_frame && first == 0 && !self.mesh_probe.pending;
                let bytes = u64::from(count) * block_bytes;
                let (output, data) = request(self, bytes, probe_draw);
                chunk.output = output;
                if probe_draw && data.size as u64 >= bytes {
                    let setup = pipeline.mesh_emulation().expect("an emulated mesh pipeline");
                    self.mesh_probe = MeshEmulationProbe {
                        data: MappedBytes { data: data.data, size: bytes as usize },
                        tick: self.scheduler.current_tick(),
                        frame: self.render_trace_frame,
                        groups: count,
                        block_words: setup.block_words,
                        vertex_lines: setup.vertex_lines,
                        max_vertices: setup.max_vertices,
                        max_primitives: setup.max_primitives,
                        primitive_vertices: setup.primitive_vertices,
                        position_lines: setup.position_lines,
                        pending: true,
                    };
                } else if probe_draw && data.size == 0 {
                    static WARNED: AtomicBool = AtomicBool::new(false);
                    if !WARNED.swap(true, Ordering::Relaxed) {
                        log_warning!("Mesh emulation probe: output buffer is not mapped");
                    }
                }
            }
            chunks.push(chunk);
            first += count;
        }
        pipeline.set_mesh_emulation_chunks(chunks);
        true
    }
}

impl Drop for RasterizerVulkan {
    fn drop(&mut self) {
        let stats = &self.unlent_stats;
        let total_draws = stats.unlent_draws + stats.lent_draws;
        let total_clears = stats.unlent_clears + stats.lent_clears;
        let total_dispatches = stats.unlent_dispatches + stats.lent_dispatches;
        if total_draws != 0 || total_clears != 0 || total_dispatches != 0 {
            let mut reasons = String::new();
            for (i, &count) in stats.draw_lend_reasons.iter().enumerate() {
                if count != 0 {
                    if !reasons.is_empty() {
                        reasons.push_str(", ");
                    }
                    reasons.push_str(&format!("{}={count}", LEND_REASON_NAMES[i]));
                }
            }
            let mut dispatch_reasons = String::new();
            for (i, &count) in stats.dispatch_lend_reasons.iter().enumerate() {
                if count != 0 {
                    if !dispatch_reasons.is_empty() {
                        dispatch_reasons.push_str(", ");
                    }
                    dispatch_reasons
                        .push_str(&format!("{}={count}", DISPATCH_LEND_REASON_NAMES[i]));
                }
            }
            let format_reasons = |counts: &[u64], names: &[&str]| -> String {
                let mut out = String::new();
                for (i, &count) in counts.iter().enumerate() {
                    if count != 0 {
                        if !out.is_empty() {
                            out.push_str(", ");
                        }
                        out.push_str(&format!("{}={count}", names[i]));
                    }
                }
                out
            };
            let clear_reasons = format_reasons(&stats.clear_lend_reasons, &CLEAR_LEND_REASON_NAMES);
            let query_reasons = format_reasons(&stats.query_reject_reasons, &QUERY_REJECT_NAMES);
            let wfi_reasons = format_reasons(&stats.wfi_reject_reasons, &WFI_REJECT_NAMES);
            let fence_reasons = format_reasons(&stats.fence_reject_reasons, &FENCE_REJECT_NAMES);
            let draw_pct = if total_draws != 0 {
                (stats.unlent_draws as f64 * 100.0) / total_draws as f64
            } else {
                0.0
            };
            log_info!(
                "GPURender unlend stats: draws {}/{} ({draw_pct:.1}%), clears {}/{}, dispatches \
                 {}/{}{}{}{}{}{}{}",
                stats.unlent_draws,
                total_draws,
                stats.unlent_clears,
                total_clears,
                stats.unlent_dispatches,
                total_dispatches,
                if reasons.is_empty() {
                    String::new()
                } else {
                    format!(" | draw lends: {reasons}")
                },
                if clear_reasons.is_empty() {
                    String::new()
                } else {
                    format!(" | clear lends: {clear_reasons}")
                },
                if dispatch_reasons.is_empty() {
                    String::new()
                } else {
                    format!(" | dispatch lends: {dispatch_reasons}")
                },
                if query_reasons.is_empty() {
                    String::new()
                } else {
                    format!(" | query rejects: {query_reasons}")
                },
                if wfi_reasons.is_empty() {
                    String::new()
                } else {
                    format!(" | wfi rejects: {wfi_reasons}")
                },
                if fence_reasons.is_empty() {
                    String::new()
                } else {
                    format!(" | fence rejects: {fence_reasons}")
                }
            );
        }
        // The channels are gone by now, and submitting invalidates the state tracker's flags.
        self.state_tracker.clear_channel();
        self.scheduler.wait_worker();
        self.scheduler.finish(&mut self.state_tracker);
        self.buffer_cache_runtime.clear_multi_range_buffers();
    }
}

/// Fast draws, and what every draw starts with.
impl RasterizerVulkan {
    /// The pipeline the draw can take the delta path with, or `None` for a full resolve. Clears
    /// the remembered draw either way: only a recorded draw remembers one again.
    fn take_reusable_draw(
        &mut self,
        channel: &mut ChannelInfo<'_>,
        is_indexed: bool,
        is_indirect: bool,
    ) -> Option<*mut GraphicsPipeline> {
        let draw = std::mem::take(&mut self.reusable_draw);
        nx2_fast_draw::take_delta(&mut self.taken_delta);
        // A draw that stopped before binding its uniforms never handed its writes to the keeps.
        self.uniform_writes_lost |= std::mem::replace(&mut self.taken_delta_unconsumed, true);
        let stats = &mut self.fast_draw_stats;
        let mut full = |reason: FullDraw| {
            stats.full[reason as usize] += 1;
            None
        };
        if draw.pipeline.is_null() {
            return full(FullDraw::NoCandidate);
        }
        // SAFETY: the pipeline cache owns the pipeline, and evicts none between two draws of the same submission.
        let pipeline = unsafe { &*draw.pipeline };
        let maxwell3d = &*channel.maxwell3d;
        let draw_state = &maxwell3d.draw_manager.draw_state;
        if is_indirect
            || draw.is_indexed != is_indexed
            || draw.maxwell3d != std::ptr::from_ref(maxwell3d)
            || draw.topology != draw_state.topology
            || !draw_state.inline_index_draw_indexes.is_empty()
            || self.frame_dump.is_counting
        {
            return full(FullDraw::Kind);
        }
        if draw.serial != nx2_fast_draw::serial() {
            let last_break = nx2_fast_draw::G_LAST_BREAK.load(Ordering::Relaxed);
            stats.breaks[(last_break & 0xff) as usize] += 1;
            if let Some(count) = stats.break_methods.get_mut((last_break >> 8) as usize) {
                *count += 1;
            }
            stats.full[FullDraw::StateChanged as usize] += 1;
            return None;
        }
        if draw.map_serial != channel.gpu_memory.map_serial() {
            stats.breaks[Reason::Map as usize] += 1;
            stats.full[FullDraw::StateChanged as usize] += 1;
            return None;
        }
        let mut full = |reason: FullDraw| {
            stats.full[reason as usize] += 1;
            None
        };
        if draw.tick != self.scheduler.current_tick() {
            return full(FullDraw::Submitted);
        }
        if draw.render_pass != self.scheduler.render_pass_serial()
            || !self.scheduler.is_render_pass_active()
            || self.scheduler.bound_graphics_pipeline() != draw.pipeline.cast_const()
        {
            return full(FullDraw::RenderPass);
        }
        if !pipeline.takes_delta_draws() {
            stats.delta_blockers[pipeline.delta_draw_blocker() as usize] += 1;
            stats.full[FullDraw::DeltaPipeline as usize] += 1;
            return None;
        }
        // Vertex attribute formats are draw parameters with dynamic vertex input (update_vertex_input
        // records them for every draw); only the type class of each attribute is in the pipeline key.
        let regs = &*maxwell3d.regs;
        if maxwell3d.dirty.flags.get(Dirty::VertexInput as usize)
            && (!pipeline.has_dynamic_vertex_input()
                || FixedPipelineState::dynamic_attribute_types(regs)
                    != pipeline.dynamic_attribute_types())
        {
            return full(FullDraw::VertexInput);
        }
        // With extended dynamic state 3 blending, blend registers stay out of the pipeline key except
        // whether attachment 0 selects a dual-source blend factor.
        if maxwell3d.dirty.flags.get(Dirty::Blending as usize)
            && FixedPipelineState::attachment0_dual_source_blend_of(regs)
                != (pipeline.key().state.attachment0_dual_source_blend() != 0)
        {
            return full(FullDraw::StateChanged);
        }
        let delta = &self.taken_delta;
        let handles = pipeline.handle_constant_buffers();
        for (stage, &stage_handles) in handles.iter().enumerate() {
            if delta.empty() {
                break;
            }
            if (delta.binds[stage] & stage_handles) != 0 {
                return full(FullDraw::HandleBind);
            }
            if delta.num_writes == 0 {
                continue;
            }
            let cbufs = &maxwell3d.state.shader_stages[stage].const_buffers;
            let mut mask = stage_handles;
            while mask != 0 {
                let slot = mask.trailing_zeros();
                mask &= mask - 1;
                let cbuf = &cbufs[slot as usize];
                // Only the words the handles are read from: draws write their own data next to them.
                let (begin, end) = pipeline.handle_range(stage, slot);
                let address = cbuf.address + u64::from(begin);
                let size = u64::from(end - begin);
                let spans = &mut self.handle_spans[stage][slot as usize];
                spans.update(channel.gpu_memory, address, size);
                if delta.reaches(address, size, spans)
                    && delta.reaches_words(cbuf.address, pipeline.handle_words(stage, slot), spans)
                {
                    return full(FullDraw::HandleData);
                }
            }
        }
        self.taken_draw = draw;
        Some(draw.pipeline)
    }

    /// Whether the draw take_reusable_draw took still holds once the caches are locked (serial and
    /// map_serial as read then), and the images it samples need no preparing.
    fn delta_still_holds(
        &mut self,
        channel: &mut ChannelInfo<'_>,
        serial: u64,
        map_serial: u64,
    ) -> bool {
        let taken_draw = self.taken_draw;
        let reason = if taken_draw.serial != serial || taken_draw.map_serial != map_serial {
            FullDraw::StateChanged
        } else if taken_draw.tick != self.scheduler.current_tick() {
            FullDraw::Submitted
        } else if taken_draw.render_pass != self.scheduler.render_pass_serial()
            || !self.scheduler.is_render_pass_active()
        {
            FullDraw::RenderPass
        } else {
            // SAFETY: as in `take_reusable_draw`.
            let pipeline = unsafe { &*taken_draw.pipeline };
            // A delta draw prepares none of the images it samples: one with an upload pending or a newer
            // alias to copy in (a render target aliasing it, written by the draw before) needs configure.
            if pipeline.delta_images_change(&self.texture_cache) {
                FullDraw::SampledImages
            } else if pipeline.computed_handles_changed(
                &self.device_memory,
                channel.maxwell3d,
                channel.gpu_memory,
            ) {
                // Handles computed at draw time come from memory the delta doesn't track (storage buffers).
                FullDraw::ComputedHandles
            } else {
                return true;
            }
        };
        self.fast_draw_stats.full[reason as usize] += 1;
        false
    }

    fn note_resolved_draw(
        &mut self,
        maxwell3d: &Maxwell3D,
        pipeline: *mut GraphicsPipeline,
        is_indexed: bool,
        is_indirect: bool,
        serial: u64,
        map_serial: u64,
    ) {
        let draw_state = &maxwell3d.draw_manager.draw_state;
        let topology = draw_state.topology;
        // SAFETY: the pipeline of the draw that was just recorded; the pipeline cache owns it.
        let resolved = unsafe { &*pipeline };
        // GpuSplit::CanReuseDrawState is always so without the split: `OffBackThread` never comes.
        let ineligible = if is_indirect {
            Some(Ineligible::Indirect)
        } else if self.mesh_draw {
            Some(Ineligible::Mesh)
        } else if !resolved.is_built() {
            Some(Ineligible::NotBuilt)
        } else if resolved.writes_images() {
            Some(Ineligible::WritesImages)
        } else if maxwell3d.regs.transform_feedback_enabled != 0 {
            Some(Ineligible::TransformFeedback)
        } else if !draw_state.inline_index_draw_indexes.is_empty() {
            Some(Ineligible::InlineIndex)
        } else if topology == maxwell::PrimitiveTopology::Quads
            || topology == maxwell::PrimitiveTopology::QuadStrip
        {
            Some(Ineligible::Quads)
        } else if self.buffer_cache_runtime.any_vertex_repacked() {
            Some(Ineligible::Repacked)
        } else if !self.scheduler.is_render_pass_active() {
            Some(Ineligible::NoRenderPass)
        } else if self.scheduler.bound_graphics_pipeline() != pipeline.cast_const() {
            Some(Ineligible::PipelineNotBound)
        } else {
            None
        };
        if let Some(ineligible) = ineligible {
            self.fast_draw_stats.ineligible[ineligible as usize] += 1;
            return;
        }
        self.reusable_draw = ReusableDraw {
            pipeline,
            maxwell3d,
            serial,
            map_serial,
            tick: self.scheduler.current_tick(),
            render_pass: self.scheduler.render_pass_serial(),
            topology,
            is_indexed,
        };
    }

    fn report_fast_draws(&mut self) {
        const INELIGIBLE_NAMES: [&str; Ineligible::Count as usize] = [
            "indirect",
            "mesh",
            "not built",
            "writes images",
            "transform feedback",
            "inline index",
            "quads",
            "repacked vertices",
            "no render pass",
            "pipeline not bound",
            "thread ownership gate",
        ];
        const BLOCKER_NAMES: [&str; DeltaBlocker::Count as usize] =
            ["none", "writes images", "mesh", "not configured"];
        let now = now_ns();
        let stats = &self.fast_draw_stats;
        if stats.window_start == 0 {
            self.fast_draw_stats.window_start = now;
            return;
        }
        if now - stats.window_start < 10_000_000_000 {
            return;
        }
        // Logged only with NX2EMU_FAST_DRAW_VERIFY.
        if !self.fast_draw_verify {
            self.fast_draw_stats = FastDrawStats::new(now);
            return;
        }
        let seconds = (now - stats.window_start) as f64 / 1e9;
        let rate = |count: u64| count as f64 / seconds;
        let per_second = |reason: FullDraw| rate(stats.full[reason as usize]);
        log_info!(
            "Fast draw per second: {:.0} delta | full: {:.0} after an ineligible draw, {:.0} \
             different kind, {:.0} state changed, {:.0} after a submit, {:.0} render pass or \
             pipeline changed, {:.0} pipeline takes no delta draws, {:.0} handle buffer bound, \
             {:.0} handle data written, {:.0} sampled image to prepare, {:.0} computed handle \
             changed, {:.0} vertex attribute types changed",
            rate(stats.delta),
            per_second(FullDraw::NoCandidate),
            per_second(FullDraw::Kind),
            per_second(FullDraw::StateChanged),
            per_second(FullDraw::Submitted),
            per_second(FullDraw::RenderPass),
            per_second(FullDraw::DeltaPipeline),
            per_second(FullDraw::HandleBind),
            per_second(FullDraw::HandleData),
            per_second(FullDraw::SampledImages),
            per_second(FullDraw::ComputedHandles),
            per_second(FullDraw::VertexInput)
        );
        let list = |names: &[&str], counts: &[u64]| {
            let mut text = String::new();
            for (name, &count) in names.iter().zip(counts) {
                if count != 0 {
                    text += &format!(" {name} {:.0}", rate(count));
                }
            }
            text
        };
        let micros = |path: DrawPath| {
            let index = path as usize;
            if stats.prepare_draws[index] == 0 {
                0.0
            } else {
                stats.prepare_ns[index] as f64 / 1e3 / stats.prepare_draws[index] as f64
            }
        };
        let all_draws = stats.prepare_draws[0] + stats.prepare_draws[1];
        let all_ns = stats.prepare_ns[0] + stats.prepare_ns[1];
        let mut ineligible = list(&INELIGIBLE_NAMES, &stats.ineligible);
        let blockers = list(&BLOCKER_NAMES, &stats.delta_blockers);
        ineligible += " | pipelines without delta draws:";
        ineligible += if blockers.is_empty() { " none" } else { &blockers };
        log_info!(
            "Fast draw ineligible per second:{} | prepare us per draw: full {:.2}, delta {:.2}, all \
             {:.2} ({:.0} draws/s)",
            ineligible,
            micros(DrawPath::Full),
            micros(DrawPath::Delta),
            if all_draws == 0 { 0.0 } else { all_ns as f64 / 1e3 / all_draws as f64 },
            rate(all_draws)
        );
        log_info!(
            "Fast draw verify per second: {:.0} checked, {:.0} pipeline mismatches, {:.0} view or \
             sampler mismatches, {:.0} kept buffer binding mismatches, {:.0} vertex input \
             mismatches (totals {} {} {} {} {})",
            rate(stats.verified),
            rate(stats.pipeline_mismatches),
            rate(stats.view_mismatches),
            rate(stats.binding_mismatches),
            rate(stats.vertex_input_mismatches),
            stats.verified,
            stats.pipeline_mismatches,
            stats.view_mismatches,
            stats.binding_mismatches,
            stats.vertex_input_mismatches
        );
        let breaks = list(&nx2_fast_draw::REASON_NAMES, &stats.breaks);
        let mut methods: Vec<(u32, usize)> = stats
            .break_methods
            .iter()
            .enumerate()
            .skip(1)
            .filter(|(_, count)| **count != 0)
            .map(|(method, count)| (*count, method))
            .collect();
        methods.sort_unstable_by(|a, b| b.cmp(a));
        let mut top = String::new();
        for (count, method) in methods.iter().take(12) {
            top += &format!(" {method:#x}:{:.0}", rate(u64::from(*count)));
        }
        log_info!(
            "Fast draw state changes per second by last break:{} | by method:{}",
            breaks,
            top
        );
        self.fast_draw_stats = FastDrawStats::new(now);
    }

    /// Classifies the draw just configured with `pipeline` and adds its key to the frame's.
    fn note_draw_reuse(
        &mut self,
        maxwell3d: &Maxwell3D,
        pipeline: &GraphicsPipeline,
        is_indexed: bool,
    ) -> DrawReuse {
        let mut key = self.buffer_cache.kept_graphics_bindings_hash(true, true, false);
        let mut mix = |value: u64| key = (key ^ value).wrapping_mul(0x100_0000_01b3);
        mix(std::ptr::from_ref(pipeline) as u64);
        if let Some(framebuffer) = pipeline.draw_framebuffer(&self.texture_cache) {
            mix(vk::Handle::as_raw(framebuffer.handle()));
            mix(vk::Handle::as_raw(framebuffer.render_pass()));
        }
        for image in pipeline.sampled_images() {
            mix((u64::from(image.id.index) << 32) | u64::from(image.sampler.index));
        }
        for (index, stream) in maxwell3d.regs.vertex_streams.iter().enumerate() {
            if stream.is_enabled() {
                mix(((index as u64) << 32) | u64::from(stream.stride()));
            }
        }
        mix(u64::from(is_indexed));
        if is_indexed {
            let index_buffer = &maxwell3d.draw_manager.draw_state.index_buffer;
            mix(index_buffer.start_address());
            mix(u64::from(index_buffer.format.0));
        }
        if self.draw_reuse.previous_frame.contains(&key) {
            self.draw_reuse.frame.insert(key);
            return DrawReuse::Hit;
        }
        if self.draw_reuse.frame.insert(key) { DrawReuse::Miss } else { DrawReuse::Repeat }
    }

    fn tick_draw_reuse(&mut self) {
        let probe = &mut self.draw_reuse;
        std::mem::swap(&mut probe.previous_frame, &mut probe.frame);
        probe.frame.clear();
        probe.frames += 1;
        let now = now_ns();
        if probe.window_start == 0 {
            probe.window_start = now;
        }
        if now - probe.window_start < 10_000_000_000 {
            return;
        }
        let churn = self.texture_cache.take_churn();
        let (memo_hits, memo_misses) = GraphicsPipeline::take_texture_memo_counts();
        let frames = probe.frames as f64;
        let per_frame = |count: u64| count as f64 / frames;
        let mut classes = String::new();
        let mut classed = 0;
        for (index, name) in ["hit", "same-frame repeat", "miss"].into_iter().enumerate() {
            let draws = &probe.draws[index];
            classed += draws[0] + draws[1];
            let ns = &probe.prepare_ns[index];
            let micros = |path: DrawPath| {
                let i = path as usize;
                if draws[i] == 0 { 0.0 } else { ns[i] as f64 / 1e3 / draws[i] as f64 }
            };
            classes += &format!(
                "{} {} full {:.0} ({:.2} us) delta {:.0} ({:.2} us)",
                if index == 0 { "" } else { "," },
                name,
                per_frame(draws[DrawPath::Full as usize]),
                micros(DrawPath::Full),
                per_frame(draws[DrawPath::Delta as usize]),
                micros(DrawPath::Delta)
            );
        }
        log_info!(
            "Draw reuse per frame over {} frames:{}; gate {:.3} ms/frame (full-path hits over 1.1 \
             us); probe {:.2} us/draw (left out of the times); {:.1} images created, {:.1} deleted, \
             {:.1} joins, {:.1} TIC table invalidations, {:.1} TIC/TSC table moves; texture memo \
             {:.1} hits, {:.1} misses",
            probe.frames,
            classes,
            per_frame(probe.gate_ns) / 1e6,
            if classed == 0 { 0.0 } else { probe.probe_ns as f64 / 1e3 / classed as f64 },
            per_frame(churn.created),
            per_frame(churn.deleted),
            per_frame(churn.joins),
            per_frame(churn.invalidations),
            per_frame(churn.refreshes),
            per_frame(memo_hits),
            per_frame(memo_misses)
        );
        probe.draws = Default::default();
        probe.prepare_ns = Default::default();
        probe.gate_ns = 0;
        probe.probe_ns = 0;
        probe.frames = 0;
        probe.window_start = now;
    }

    fn report_draw_failure(&mut self, maxwell3d: &Maxwell3D, reason: &'static str) {
        self.trace_draw_failure(maxwell3d, reason);
        let regs = &*maxwell3d.regs;
        let program = |index: usize| {
            let reserved = &regs.pipelines[index].reserved;
            (u64::from(reserved[0] & 0xff) << 32) | u64::from(reserved[1])
        };
        let (vs, ps) = (program(1), program(5));
        if self.skipped_draws_seen.len() < 64 && self.skipped_draws_seen.insert((vs, ps, reason)) {
            log_warning!(
                "Draw skipped ({}): vs={:#x} ps={:#x} rt0={:#x} {}x{}",
                reason,
                vs,
                ps,
                regs.rt[0].address(),
                regs.rt[0].width,
                regs.rt[0].height
            );
        }
    }

    /// Common start of every draw: resolves the pipeline and the bound resources, then calls
    /// `draw_func` to record the draw itself. A draw that cannot be prepared is skipped and logged.
    ///
    /// Returns whether the draw was recorded, which C++ notes in the native macro engine here (`native_execution_failed`).
    fn prepare_draw(
        &mut self,
        channel: &mut ChannelInfo<'_>,
        is_indexed: bool,
        draw_func: impl FnOnce(&mut Self, &mut ChannelInfo<'_>, &mut GraphicsPipeline),
        is_indirect: bool,
    ) -> bool {
        let reuse_start = if draw_reuse_probe_enabled() { now_ns() } else { 0 };
        let mut reuse = (DrawReuse::Count, DrawPath::Full, 0);
        if crate::query_cache::frame_trace::enabled() {
            self.trace_draws += 1;
        }
        let submitted = self.prepare_draw_impl(
            channel,
            is_indexed,
            draw_func,
            is_indirect,
            reuse_start,
            &mut reuse,
        );
        self.release_mesh_emulation_buffers();
        // gpu.TickWork() runs requests of other threads, which take the rasterizer's lock instead.
        let (class, path, probe_ns) = reuse;
        if class != DrawReuse::Count {
            let ns = now_ns() - reuse_start - probe_ns;
            self.draw_reuse.probe_ns += probe_ns;
            self.draw_reuse.draws[class as usize][path as usize] += 1;
            self.draw_reuse.prepare_ns[class as usize][path as usize] += ns;
            if class == DrawReuse::Hit && path == DrawPath::Full && ns > 1100 {
                self.draw_reuse.gate_ns += ns - 1100;
            }
        }
        submitted
    }

    fn prepare_draw_impl(
        &mut self,
        channel: &mut ChannelInfo<'_>,
        is_indexed: bool,
        draw_func: impl FnOnce(&mut Self, &mut ChannelInfo<'_>, &mut GraphicsPipeline),
        is_indirect: bool,
        reuse_start: u64,
        reuse: &mut (DrawReuse, DrawPath, u64),
    ) -> bool {
        self.unlent_vb_engine = std::ptr::null();
        // Latched here, on the thread that draws: turning fast draws on starts with a full resolve,
        // and with them off nothing below runs.
        let on = nx2_fast_draw::enabled();
        if on != self.fast_draw_on {
            self.fast_draw_on = on;
            self.reusable_draw = ReusableDraw::default();
            nx2_fast_draw::with_delta(|delta| *delta = nx2_fast_draw::Delta::default());
            self.uniform_writes_lost = true;
            self.fast_draw_stats = FastDrawStats::new(0);
        }
        self.fast_draw_verify = self.fast_draw_on && nx2_fast_draw::verify_enabled();
        // The prepare time per draw: report_fast_draws logs it only with the verify on.
        let time_fast_draw = self.fast_draw_on && self.fast_draw_verify;
        let fast_draw_start = if time_fast_draw { now_ns() } else { 0 };
        self.flush_work(channel.maxwell3d, false);
        self.flush_caching(channel);

        // BufferCache::DeleteBuffer sets these dirty flags itself in C++.
        self.buffer_cache.apply_deleted_flags(channel.maxwell3d);

        let delta_pipeline = if self.fast_draw_on {
            self.take_reusable_draw(channel, is_indexed, is_indirect)
        } else {
            None
        };
        // NX2EMU_FAST_DRAW_VERIFY: resolve in full and compare with what the delta path keeps.
        let verify_pipeline = if self.fast_draw_verify { delta_pipeline } else { None };
        let current = if delta_pipeline.is_some() && verify_pipeline.is_none() {
            delta_pipeline
        } else {
            self.current_graphics_pipeline(channel)
        };
        let Some(pipeline_ptr) = current else {
            self.report_draw_failure(channel.maxwell3d, "no pipeline");
            self.trace_render_state(channel.maxwell3d, is_indexed, "no-pipeline", None);
            // Mesh emulation survey: how many task/mesh draws a device without
            // VK_EXT_mesh_shader drops, how many are indirect and how many groups they launch.
            if channel.maxwell3d.regs.is_mesh_enabled()
                && !self.device.is_ext_mesh_shader_supported()
            {
                static DRAWS: AtomicU64 = AtomicU64::new(0);
                static INDIRECT: AtomicU64 = AtomicU64::new(0);
                static GROUPS: AtomicU64 = AtomicU64::new(0);
                static MAX_GROUPS: AtomicU64 = AtomicU64::new(0);
                let draws = DRAWS.fetch_add(1, Ordering::Relaxed) + 1;
                if is_indirect {
                    INDIRECT.fetch_add(1, Ordering::Relaxed);
                } else {
                    let count =
                        u64::from(channel.maxwell3d.draw_manager.draw_state.vertex_buffer.count);
                    GROUPS.fetch_add(count, Ordering::Relaxed);
                    MAX_GROUPS.fetch_max(count, Ordering::Relaxed);
                }
                if draws == 1 || draws % 5000 == 0 {
                    log_warning!(
                        "Mesh emulation survey: {} mesh draws dropped, {} indirect, {} groups in \
                         direct ones (max {} per draw), frame {}",
                        draws,
                        INDIRECT.load(Ordering::Relaxed),
                        GROUPS.load(Ordering::Relaxed),
                        MAX_GROUPS.load(Ordering::Relaxed),
                        self.render_trace_frame
                    );
                }
            }
            return false;
        };
        // SAFETY: the pipeline cache owns the pipeline in a box of its own and evicts pipelines only in `tick_frame`, so it
        // stays where it is through this draw. Nothing below reaches it through the cache.
        let pipeline = unsafe { &mut *pipeline_ptr };
        // Task/mesh pipelines: the draw's vertex count is the number of task workgroups.
        self.mesh_draw = pipeline.is_mesh_pipeline();
        let no_mesh = mesh_draws_disabled();
        let emulated_mesh = self.mesh_draw && pipeline.is_emulated_mesh();
        if self.mesh_draw
            && (no_mesh
                || (!self.device.is_ext_mesh_shader_supported() && !emulated_mesh)
                || (emulated_mesh && is_indirect))
        {
            self.report_draw_failure(
                channel.maxwell3d,
                if no_mesh {
                    "NX2EMU_NO_MESH"
                } else if emulated_mesh {
                    "indirect emulated mesh draw"
                } else {
                    "no VK_EXT_mesh_shader"
                },
            );
            self.trace_render_state(channel.maxwell3d, is_indexed, "mesh-skipped", None);
            return false;
        }
        if emulated_mesh && !self.prepare_mesh_emulation(channel.maxwell3d, pipeline, is_indexed) {
            self.report_draw_failure(channel.maxwell3d, "mesh emulation buffer limit");
            return false;
        }
        // What the next draw's take_reusable_draw compares with: a
        // break from here on, this draw's own resolve included, ends the delta chain.
        let draw_serial = nx2_fast_draw::serial();
        let draw_map_serial = channel.gpu_memory.map_serial();
        // SetEngine: the pipeline gets the engine with each call.
        self.buffer_cache.apply_deleted_flags(channel.maxwell3d);
        if self.buffer_cache_runtime.has_vertex_repack_pass() {
            let dyn_vi = pipeline.has_dynamic_vertex_input();
            let engine = std::ptr::from_ref::<Maxwell3D>(channel.maxwell3d);
            let flags = &channel.maxwell3d.dirty.flags;
            if flags.get(Dirty::VertexInput as usize)
                || flags.get(common_dirty::VertexBuffers as usize)
                || dyn_vi != self.last_repack_dynamic_input
                || engine != self.last_repack_engine
            {
                self.last_repack_dynamic_input = dyn_vi;
                self.last_repack_engine = engine;
                let repack_dirty = self
                    .buffer_cache_runtime
                    .set_vertex_repack_layout(&channel.maxwell3d.regs, dyn_vi);
                if repack_dirty != 0 {
                    const {
                        assert!(
                            common_dirty::VertexBuffer0 == 16 && common_dirty::VertexBuffer31 == 47
                        );
                    }
                    let flags = &mut channel.maxwell3d.dirty.flags;
                    flags.set(common_dirty::VertexBuffers as usize);
                    flags.set(Dirty::VertexInput as usize);
                    flags.words_mut()[0] |= u64::from(repack_dirty) << 16;
                }
            }
        }
        let delta_holds = delta_pipeline.is_some()
            && self.delta_still_holds(channel, draw_serial, draw_map_serial);
        let verify_views = delta_holds && verify_pipeline == Some(pipeline_ptr);
        if delta_holds && verify_pipeline.is_some() {
            self.fast_draw_stats.verified += 1;
            self.fast_draw_stats.pipeline_mismatches +=
                u64::from(verify_pipeline != Some(pipeline_ptr));
        }
        let path =
            if delta_holds && verify_pipeline.is_none() { DrawPath::Delta } else { DrawPath::Full };
        // NX2EMU_FAST_DRAW_VERIFY compares only draws that would have taken the delta path.
        let verify_kept = verify_views && delta_holds;
        self.verify_vertex_input = verify_kept;
        // Every draw keeps the uniform buffers no write reached since they were streamed.
        let uniform_delta_on = self.fast_draw_on || nx2_fast_draw::uniform_delta_enabled();
        if !self.fast_draw_on && uniform_delta_on {
            nx2_fast_draw::take_delta(&mut self.taken_delta);
        }
        let delta = (uniform_delta_on && !self.uniform_writes_lost).then_some(&self.taken_delta);
        self.buffer_cache.begin_graphics_uniforms(channel.gpu_memory, delta);
        self.uniform_writes_lost = false;
        self.taken_delta_unconsumed = false;
        if path == DrawPath::Delta {
            if !pipelines!(self, channel, pipeline, configure_delta(is_indexed)) {
                self.report_draw_failure(channel.maxwell3d, "configure failed");
                self.trace_render_state(channel.maxwell3d, is_indexed, "configure-failed", None);
                return false;
            }
            self.fast_draw_stats.delta += 1;
        } else {
            // What the delta draw would have kept: the texture buffer bindings.
            let kept_bindings = if verify_kept {
                self.buffer_cache.kept_graphics_bindings_hash(false, false, true)
            } else {
                0
            };
            if self.fast_draw_on {
                pipeline.capture_next_delta(verify_kept);
                nx2_fast_draw::note_handles_read();
            }
            if !pipelines!(self, channel, pipeline, configure(is_indexed)) {
                self.report_draw_failure(channel.maxwell3d, "configure failed");
                self.trace_render_state(channel.maxwell3d, is_indexed, "configure-failed", None);
                return false;
            }
            self.pipeline_cache.register_unlent_current();
            if verify_kept && pipeline.delta_mismatch() {
                self.fast_draw_stats.view_mismatches += 1;
            }
            if verify_kept
                && kept_bindings
                    != self.buffer_cache.kept_graphics_bindings_hash(false, false, true)
            {
                self.fast_draw_stats.binding_mismatches += 1;
            }
        }
        if reuse_start != 0 {
            let probe_start = now_ns();
            let class = self.note_draw_reuse(channel.maxwell3d, pipeline, is_indexed);
            *reuse = (class, path, now_ns() - probe_start);
        }

        self.trace_pending_cpu_writes(false, pipeline.shader_hashes());
        let framebuffer = pipeline
            .draw_framebuffer(&self.texture_cache)
            .map(|framebuffer| (framebuffer.render_area(), framebuffer.layers()));
        self.trace_render_state(channel.maxwell3d, is_indexed, "configured", framebuffer);
        if self.frame_dump.is_counting {
            self.frame_dump_pass(pipeline.draw_framebuffer_id());
            self.frame_dump.note_draw();
            let tables = &channel.maxwell3d.root_tables;
            let words = tables.tables.as_flattened().iter().filter(|_| tables.loaded);
            self.last_root_tables = words.flat_map(|word| word.to_le_bytes()).collect();
        }
        if render_trace::sample_frame(self.render_trace_frame) && self.render_trace_draws <= 2048 {
            log_info!(
                "Render trace pipeline: frame={} draw={} hashes={:016x?} dynamic_vertex_input={}",
                self.render_trace_frame,
                self.render_trace_draws,
                pipeline.shader_hashes(),
                pipeline.has_dynamic_vertex_input()
            );
        }

        let early_unlock = !is_indirect;
        if early_unlock {
            self.note_work_recorded(false);
        }

        self.update_dynamic_states(channel, Some(&*pipeline));
        self.verify_vertex_input = false;

        queries!(self, Some(&*channel.maxwell3d), notify_segment(true));
        self.handle_transform_feedback(channel.maxwell3d);
        let zpass = channel.maxwell3d.regs.zpass_pixel_count_enable != 0;
        queries!(
            self,
            Some(&*channel.maxwell3d),
            counter_enable(QueryType::ZPassPixelCount64, zpass)
        );
        if crate::renderer_vulkan::vk_buffer_arena::BufferArena::checks_vertex_reads()
            && !self.mesh_draw
        {
            pipeline.check_vertex_reads(
                &mut self.scheduler,
                &self.buffer_cache,
                &mut self.buffer_cache_runtime,
                channel.maxwell3d,
            );
        }
        self.scheduler.trace_graphics_pipeline(pipeline.shader_hashes());
        self.trace_draw_hashes = (pipeline.shader_hashes()[1], pipeline.shader_hashes()[5]);
        draw_func(self, channel, pipeline);

        if !early_unlock {
            self.note_work_recorded(false);
        }
        if self.fast_draw_on {
            self.note_resolved_draw(
                channel.maxwell3d,
                pipeline_ptr,
                is_indexed,
                is_indirect,
                draw_serial,
                draw_map_serial,
            );
        }
        if time_fast_draw {
            self.fast_draw_stats.prepare_ns[path as usize] += now_ns() - fast_draw_start;
            self.fast_draw_stats.prepare_draws[path as usize] += 1;
        }
        true
    }

    /// `PipelineCache::CurrentGraphicsPipeline`. A pointer as in C++: the pipeline and the rasterizer's other fields are
    /// used together.
    fn current_graphics_pipeline(
        &mut self,
        channel: &mut ChannelInfo<'_>,
    ) -> Option<*mut GraphicsPipeline> {
        self.pipeline_cache.current_graphics_pipeline(
            &mut lookup!(self),
            channel.maxwell3d,
            channel.gpu_memory,
            false,
        )
    }

    /// `BufferCache::NoteWorkRecorded`
    fn note_work_recorded(&mut self, dispatch: bool) {
        buffers!(self, note_work_recorded(dispatch));
    }

    /// `MayRunNx2IndirectReset` (`vk_rasterizer.cpp:1281-1318`): checks if the bound vertex shader
    /// matches the Turing indirect-record reset kernel.
    fn may_run_nx2_indirect_reset(
        &self,
        channel: &ChannelInfo<'_>,
        is_indexed: bool,
        instance_count: u32,
    ) -> bool {
        const PROGRAM: [u32; 44] = [
            0xff007321, 0x0002fcff, 0x00000000, 0x000e2400, 0x00007a11, 0x00004400, 0x078018ff,
            0x001fca00, 0xff017624, 0x00004500, 0x000e06ff, 0x000fcc00, 0x00007381, 0x00000000,
            0x001eab00, 0x000ea200, 0x00037802, 0x00000001, 0x00000f00, 0x000fca00, 0x00007386,
            0x00000403, 0x0010a900, 0x004fe800, 0x00007386, 0x000000ff, 0x0010a900, 0x000fe800,
            0x00007386, 0x000008ff, 0x0010a900, 0x000fe800, 0x00007386, 0x00000cff, 0x0010a900,
            0x000fe800, 0x00007386, 0x000010ff, 0x0010a900, 0x000fe200, 0x0000794d, 0x00000000,
            0x03800000, 0x000fea00,
        ];
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let enabled = *ENABLED.get_or_init(|| {
            !std::env::var("NX2EMU_INDIRECT_RESET").is_ok_and(|value| value.starts_with('0'))
        });
        let regs = &channel.maxwell3d.regs;
        let draw = &channel.maxwell3d.draw_manager.draw_state;
        if !enabled
            || is_indexed
            || instance_count != 1
            || regs.is_mesh_enabled()
            || draw.topology != maxwell::PrimitiveTopology::Points
        {
            return false;
        }
        let program = (u64::from(regs.pipelines[1].reserved[0] & 0xff) << 32)
            | u64::from(regs.pipelines[1].reserved[1]);
        let address = program.wrapping_add(128);
        let byte_size = size_of_val(&PROGRAM);
        if !channel.gpu_memory.is_fully_mapped_range(address, byte_size) {
            return false;
        }
        let mut raw = [0u8; size_of_val(&PROGRAM)];
        channel.gpu_memory.read_block_unsafe(address, &mut raw);
        let mut code = [0u32; 44];
        for (dst, chunk) in code.iter_mut().zip(raw.chunks_exact(4)) {
            *dst = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
        code == PROGRAM
    }

    /// `TryNx2IndirectReset` (`vk_rasterizer.cpp:1322-1391`): executes the Turing indirect-record
    /// reset shader's pointer-list writes directly on the host.
    fn try_nx2_indirect_reset(
        &mut self,
        channel: &mut ChannelInfo<'_>,
        is_indexed: bool,
        instance_count: u32,
    ) -> bool {
        if !self.may_run_nx2_indirect_reset(channel, is_indexed, instance_count) {
            return false;
        }
        nx2_fast_draw::break_(nx2_fast_draw::Reason::IndirectReset, 0);
        self.flush_work(channel.maxwell3d, false);
        let reject = |reason: &str| {
            static REPORTED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if REPORTED.fetch_add(1, Ordering::Relaxed) < 8 {
                log_warning!("Indirect reset skipped: {reason}");
            }
            false
        };
        let in_gpu_range = |address: u64, size: usize| -> bool {
            size != 0
                && address <= u64::MAX - size as u64
                && channel.gpu_memory.is_within_gpu_address_range(address)
                && channel.gpu_memory.is_within_gpu_address_range(address + size as u64 - 1)
        };
        let cbuf = channel.maxwell3d.state.shader_stages[0].const_buffers[0];
        if !cbuf.enabled
            || cbuf.size < 0x120
            || !in_gpu_range(cbuf.address, 0x120)
            || !channel.gpu_memory.is_fully_mapped_range(cbuf.address + 0x110, 16)
        {
            return reject("descriptor unavailable");
        }
        let mut desc_raw = [0u8; 16];
        channel.gpu_memory.read_block_unsafe(cbuf.address + 0x110, &mut desc_raw);
        let list = u64::from_le_bytes(desc_raw[0..8].try_into().unwrap());
        let list_size = u64::from_le_bytes(desc_raw[8..16].try_into().unwrap()) as u32;
        let draw = &channel.maxwell3d.draw_manager.draw_state;
        let first = u64::from(draw.vertex_buffer.first);
        let count = u64::from(draw.vertex_buffer.count);
        let entries = u64::from(list_size) / 8;
        const MAX_ENTRIES: u64 = 1 << 20;
        if list == 0
            || count == 0
            || count > MAX_ENTRIES
            || first > entries
            || count > entries - first
            || list > u64::MAX - first * 8
        {
            return reject("list outside mapped descriptor");
        }
        let range_begin = list + first * 8;
        let range_size = (count * 8) as usize;
        if range_begin > u64::MAX - range_size as u64
            || !in_gpu_range(range_begin, range_size)
            || !channel.gpu_memory.is_fully_mapped_range(range_begin, range_size)
        {
            return reject("list outside mapped descriptor");
        }
        let mut ptr_bytes = vec![0u8; range_size];
        channel.gpu_memory.read_block_unsafe(range_begin, &mut ptr_bytes);
        let pointers: Vec<u64> = ptr_bytes
            .chunks_exact(8)
            .map(|c| u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
            .collect();
        const RECORD: [u32; 5] = [0, 1, 0, 0, 0];
        let mut record_bytes = [0u8; 20];
        for (dst, &word) in record_bytes.chunks_exact_mut(4).zip(&RECORD) {
            dst.copy_from_slice(&word.to_le_bytes());
        }
        for &pointer in &pointers {
            if pointer == 0 {
                return reject("record is null");
            }
            if !in_gpu_range(pointer, record_bytes.len())
                || !channel.gpu_memory.is_fully_mapped_range(pointer, record_bytes.len())
            {
                return reject("record not mapped");
            }
            if pointer < range_begin + range_size as u64
                && range_begin < pointer + record_bytes.len() as u64
            {
                return reject("record overlaps pointer list");
            }
            let segments = channel.gpu_memory.get_submapped_range(pointer, record_bytes.len());
            if segments.len() != 1
                || segments[0].0 != pointer
                || segments[0].1 != record_bytes.len()
            {
                return reject("record crosses a mapping boundary");
            }
        }
        for pointer in pointers {
            self.accelerate_inline_to_memory(channel, pointer, &record_bytes);
        }
        static REPORTED: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if REPORTED.fetch_add(1, Ordering::Relaxed) < 5 {
            log_info!("Indirect reset: {} records", count);
        }
        true
    }

    /// Returns whether the draw was recorded or had nothing to record.
    pub fn draw(
        &mut self,
        channel: &mut ChannelInfo<'_>,
        gpu_memory_arc: Option<&Arc<MemoryManager>>,
        is_indexed: bool,
        instance_count: u32,
    ) -> bool {
        if self.may_run_nx2_indirect_reset(channel, is_indexed, instance_count) {
            self.drain_render_follower();
            let channel_id = self.bound_channel_id;
            self.sync_render_view_into_engine(channel_id, channel.maxwell3d);
            if self.try_nx2_indirect_reset(channel, is_indexed, instance_count) {
                return true;
            }
        }
        {
            // A draw's first and count can come from memory a skipped (rejected) compute program
            // should have written. Past 16M vertices they are garbage: building the quad index
            // buffer for one threw out of the GPU thread and ended the process, and indexed ones read far out of bounds.
            const MAX_VERTICES: u64 = 1 << 24;
            let state = &channel.maxwell3d.draw_manager.draw_state;
            let (first, count) = if is_indexed {
                (u64::from(state.index_buffer.first), u64::from(state.index_buffer.count))
            } else {
                (u64::from(state.vertex_buffer.first), u64::from(state.vertex_buffer.count))
            };
            if first + count > MAX_VERTICES {
                static SKIPPED: AtomicU64 = AtomicU64::new(0);
                if SKIPPED.fetch_add(1, Ordering::Relaxed) < 16 {
                    log_warning!(
                        "Draw skipped: {} {} from {} (vertex/index count past {})",
                        count,
                        if is_indexed { "indices" } else { "vertices" },
                        first,
                        MAX_VERTICES
                    );
                }
                return true;
            }
        }
        // A direct draw with no vertices, or no instances outside task/mesh pipelines, records
        // nothing. Skip it before the pipeline, buffer and descriptor work: dirty state, deferred
        // clears and query counter toggles stay pending for the next recorded draw, clear or render
        // pass end, which apply them before anything can observe them. With transform feedback on
        // the draw goes through, since its counters are begun and closed around draws.
        let draw_params = make_draw_params(
            &channel.maxwell3d.draw_manager.draw_state,
            instance_count,
            is_indexed,
        );
        if channel.maxwell3d.regs.transform_feedback_enabled == 0 && draw_params.num_vertices == 0 {
            if crate::query_cache::frame_trace::enabled() {
                self.trace_draws += 1;
                self.trace_zero_direct += 1;
            }
            return true;
        }
        if (instance_count != 0 || channel.maxwell3d.regs.is_mesh_enabled())
            && let Some(gpu_memory_arc) = gpu_memory_arc
            && self.try_unlend_draw(channel, gpu_memory_arc, is_indexed, draw_params)
        {
            return true;
        }
        self.drain_render_follower();
        let channel_id = self.bound_channel_id;
        self.sync_render_view_into_engine(channel_id, channel.maxwell3d);
        self.note_cpu_writes();
        if channel.maxwell3d.regs.transform_feedback_enabled == 0
            && instance_count == 0
            && self.current_graphics_pipeline(channel).is_some_and(|pipeline| {
                // SAFETY: the pipeline cache just gave it out and owns it.
                !unsafe { &*pipeline }.is_mesh_pipeline()
            })
        {
            if crate::query_cache::frame_trace::enabled() {
                self.trace_draws += 1;
                self.trace_zero_direct += 1;
            }
            return true;
        }
        self.prepare_draw(
            channel,
            is_indexed,
            |this, channel, pipeline| {
                if render_trace::sample_frame(this.render_trace_frame)
                    && this.render_trace_draws <= 2048
                {
                    log_info!(
                        "Render trace direct: frame={} draw={} count={} instances={} first_index={} \
                         base_vertex={} base_instance={} mesh={}",
                        this.render_trace_frame,
                        this.render_trace_draws,
                        draw_params.num_vertices,
                        draw_params.num_instances,
                        draw_params.first_index,
                        draw_params.base_vertex,
                        draw_params.base_instance,
                        this.mesh_draw
                    );
                }

                if crate::query_cache::frame_trace::enabled()
                    && (draw_params.num_vertices == 0
                        || (!this.mesh_draw && draw_params.num_instances == 0))
                {
                    this.trace_zero_direct += 1;
                }

                if pipeline.is_emulated_mesh() {
                    pipelines!(this, channel, pipeline, record_mesh_emulation_draw());
                    return;
                }
                if this.mesh_draw {
                    let groups = draw_params.num_vertices;
                    let worker = this.scheduler.worker_state();
                    this.scheduler.record(move |cmdbuf| {
                        if worker.graphics_pipeline_missing() {
                            return;
                        }
                        cmdbuf.draw_mesh_tasks_ext(groups, 1, 1);
                    });
                    return;
                }
                record_direct_draw(&mut this.scheduler, draw_params, this.trace_draw_hashes);
            },
            false,
        )
    }

    /// `RasterizerVulkan::DrawIndirect` (`vk_rasterizer.cpp:2796-2890`).
    pub fn draw_indirect(
        &mut self,
        channel: &mut ChannelInfo<'_>,
        gpu_memory_arc: Option<&Arc<MemoryManager>>,
    ) {
        let src = channel.maxwell3d.draw_manager.indirect_state;
        let params = crate::buffer_cache::buffer_cache_base::IndirectParams {
            is_byte_count: src.is_byte_count,
            is_indexed: src.is_indexed,
            include_count: src.include_count,
            count_start_address: src.count_start_address,
            indirect_start_address: src.indirect_start_address,
            buffer_size: src.buffer_size,
            max_draw_counts: src.max_draw_counts,
            stride: src.stride,
        };
        self.buffer_cache.set_draw_indirect(Some(params));
        if let Some(gpu_memory_arc) = gpu_memory_arc {
            let draw_params = DrawParams { is_indexed: params.is_indexed, ..DrawParams::default() };
            if self.try_unlend_draw_impl(
                channel,
                gpu_memory_arc,
                params.is_indexed,
                draw_params,
                Some(params),
            ) {
                self.buffer_cache.set_draw_indirect(None);
                return;
            }
        }
        self.drain_render_follower();
        self.sync_bound_render_view(channel.maxwell3d);
        self.note_cpu_writes();
        let _ = self.prepare_draw(
            channel,
            params.is_indexed,
            |this, channel, _pipeline| {
                if render_trace::sample_frame(this.render_trace_frame)
                    && this.render_trace_draws <= 2048
                {
                    log_info!(
                        "Render trace indirect: frame={} draw={} address={:#x} \
                         count_address={:#x} bytes={} max_draws={} stride={} \
                         include_count={} byte_count={} mesh={}",
                        this.render_trace_frame,
                        this.render_trace_draws,
                        params.indirect_start_address,
                        params.count_start_address,
                        params.buffer_size,
                        params.max_draw_counts,
                        params.stride,
                        params.include_count,
                        params.is_byte_count,
                        this.mesh_draw
                    );
                }
                if this.mesh_draw {
                    this.trace_draw_failure(channel.maxwell3d, "indirect task/mesh unsupported");
                    static LOGGED: AtomicBool = AtomicBool::new(false);
                    if !LOGGED.swap(true, Ordering::Relaxed) {
                        log_warning!("Indirect task/mesh draw skipped");
                    }
                    return;
                }
                let (buffer, offset) = this.buffer_cache.get_draw_indirect_buffer();
                let buffer_obj = buffer.handle();
                let offset = u64::from(offset);
                let worker = this.scheduler.worker_state();
                if params.is_byte_count {
                    let stride = params.stride as u32;
                    this.scheduler.record(move |cmdbuf| {
                        if worker.graphics_pipeline_missing() {
                            return;
                        }
                        cmdbuf.draw_indirect_byte_count_ext(1, 0, buffer_obj, offset, 0, stride);
                    });
                    return;
                }
                if params.include_count {
                    let (count_buffer, offset_base) = this.buffer_cache.get_draw_indirect_count();
                    let draw_buffer_obj = count_buffer.handle();
                    let offset_base = u64::from(offset_base);
                    let max_draws = params.max_draw_counts as u32;
                    let stride = params.stride as u32;
                    let is_indexed = params.is_indexed;
                    this.scheduler.record(move |cmdbuf| {
                        if worker.graphics_pipeline_missing() {
                            return;
                        }
                        if is_indexed {
                            cmdbuf.draw_indexed_indirect_count(
                                buffer_obj,
                                offset,
                                draw_buffer_obj,
                                offset_base,
                                max_draws,
                                stride,
                            );
                        } else {
                            cmdbuf.draw_indirect_count(
                                buffer_obj,
                                offset,
                                draw_buffer_obj,
                                offset_base,
                                max_draws,
                                stride,
                            );
                        }
                    });
                    return;
                }
                let max_draws = params.max_draw_counts as u32;
                let stride = params.stride as u32;
                let is_indexed = params.is_indexed;
                let (v_hash, f_hash) = this.trace_draw_hashes;
                this.scheduler.record(move |cmdbuf| {
                    if worker.graphics_pipeline_missing() {
                        return;
                    }
                    worker.trace_gpu_work(cmdbuf, v_hash, f_hash, [0; 3], || {
                        if is_indexed {
                            cmdbuf.draw_indexed_indirect(buffer_obj, offset, max_draws, stride);
                        } else {
                            cmdbuf.draw_indirect(buffer_obj, offset, max_draws, stride);
                        }
                    });
                });
            },
            true,
        );
        self.buffer_cache.set_draw_indirect(None);
    }

    fn trace_draw_failure(&mut self, maxwell3d: &Maxwell3D, reason: &str) {
        if !crate::query_cache::frame_trace::enabled() {
            return;
        }
        self.trace_skipped += 1;
        let details = self.trace_failure_details;
        self.trace_failure_details += 1;
        if details >= 4 {
            return;
        }
        let regs = &*maxwell3d.regs;
        let stages: [GPUVAddr; 6] = std::array::from_fn(|i| {
            if maxwell3d.regs.is_shader_config_enabled(i) {
                let reserved = &regs.pipelines[i].reserved;
                (u64::from(reserved[0] & 0xff) << 32) | u64::from(reserved[1])
            } else {
                0
            }
        });
        log_info!(
            "Frame trace draw skipped frame={} reason={} stages[0..5]={:#x?} rt0={:#x} {}x{}",
            self.trace_frame,
            reason,
            stages,
            regs.rt[0].address(),
            regs.rt[0].width,
            regs.rt[0].height
        );
    }

    pub fn draw_texture(&mut self, channel: &mut ChannelInfo<'_>) {
        self.flush_work(channel.maxwell3d, false);

        self.texture_cache_runtime.end_depth_feedback();
        self.texture_cache.synchronize_descriptors(
            channel.maxwell3d,
            channel.kepler_compute,
            false,
        );
        textures!(self, update_render_targets(channel.maxwell3d, false, 1, 0));

        self.update_dynamic_states(channel, None);

        queries!(self, Some(&*channel.maxwell3d), notify_segment(true));
        let zpass = channel.maxwell3d.regs.zpass_pixel_count_enable != 0;
        queries!(
            self,
            Some(&*channel.maxwell3d),
            counter_enable(QueryType::ZPassPixelCount64, zpass)
        );
        let draw_texture_state = channel.maxwell3d.draw_manager.draw_texture_state;
        let sampler = textures!(self, get_sampler_id(draw_texture_state.src_sampler, false));
        let texture_id = textures!(self, get_image_view_index(draw_texture_state.src_texture));
        let framebuffer_id = textures!(self, get_framebuffer(0xff));
        if self.frame_dump.is_counting {
            self.frame_dump_pass(Some(framebuffer_id));
        }

        let sampler = self.texture_cache.get_sampler(sampler).handle();
        let texture = self.texture_cache.get_image_view(texture_id);
        let is_rescaling = self.texture_cache.is_rescaling();
        let src_rescaling = is_rescaling && texture.is_rescaled();
        let dst_rescaling =
            is_rescaling && self.texture_cache.framebuffer(framebuffer_id).is_rescaled();
        let resolution = &settings::values.resolution_info;
        // ScaleSrc and ScaleDst
        let scale = |rescaling: bool, dim: i32| {
            if rescaling { resolution.scale_up_s32(dim) } else { dim }
        };
        let point = |rescaling: bool, x: f32, y: f32| vk::Offset2D {
            x: scale(rescaling, x as i32),
            y: scale(rescaling, y as i32),
        };
        let dst_region = [
            point(dst_rescaling, draw_texture_state.dst_x0, draw_texture_state.dst_y0),
            point(dst_rescaling, draw_texture_state.dst_x1, draw_texture_state.dst_y1),
        ];
        let src_region = [
            point(src_rescaling, draw_texture_state.src_x0, draw_texture_state.src_y0),
            point(src_rescaling, draw_texture_state.src_x1, draw_texture_state.src_y1),
        ];
        let src_size = Extent3D {
            width: scale(src_rescaling, texture.size.width as i32) as u32,
            height: scale(src_rescaling, texture.size.height as i32) as u32,
            depth: texture.size.depth,
        };
        let (render_target, image_handle) = (texture.render_target(), texture.image_handle());
        if render_target == vk::ImageView::null() || image_handle == vk::Image::null() {
            // A source view whose creation failed has no handle: the blit would write a null image
            // into its combined image sampler.
            static LOGGED: AtomicU64 = AtomicU64::new(0);
            if LOGGED.fetch_add(1, Ordering::Relaxed) < 32 {
                log_warning!(
                    "Draw skipped (texture source has no view): {}x{}",
                    src_size.width,
                    src_size.height
                );
            }
            return;
        }
        self.blit_image.blit_color_image(
            &mut self.scheduler,
            &mut self.state_tracker,
            self.texture_cache.framebuffer(framebuffer_id),
            render_target,
            image_handle,
            sampler,
            &region_of(dst_region),
            &region_of(src_region),
            &src_size,
        );
    }

    /// Clears a 3D color target whose slices the framebuffer can't reach. Returns true when handled.
    ///
    /// A 1-layer depth target bound with a 3D color target limits the framebuffer to one layer, so
    /// vkCmdClearAttachments can't reach the target's other slices. Those slices are zeroed by copying
    /// zeros into the clear's rectangle of exactly the slices the clear names; the rest of the volume
    /// keeps its contents. The rectangle can be smaller than the target: in handheld mode the game
    /// clears a 48-wide fog volume through a 64-wide render target.
    fn clear_volume_slices(
        &mut self,
        regs: &Regs,
        framebuffer_layers: u32,
        framebuffer_render_area: vk::Extent2D,
        first_slice: u32,
        slice_count: u32,
    ) -> bool {
        let clear_surface = regs.clear_surface;
        let target_index = clear_surface.rt() as usize;
        let color_buffer_ids = &self.texture_cache.get_render_targets().color_buffer_ids;
        // Depth and stencil clears take the normal path, so only a colour-only clear qualifies.
        if target_index >= color_buffer_ids.len()
            || clear_surface.z() != 0
            || clear_surface.s() != 0
        {
            return false;
        }
        let view_id = color_buffer_ids[target_index];
        let depth = regs.rt[target_index].depth();
        if !view_id.is_valid() || depth <= framebuffer_layers || first_slice >= depth {
            return false;
        }
        let view = self.texture_cache.get_image_view(view_id);
        let is_volume = (view.flags & ImageViewFlagBits::Slice).any();
        let clears_all_channels = clear_surface.r() != 0
            && clear_surface.g() != 0
            && clear_surface.b() != 0
            && clear_surface.a() != 0;
        let clears_to_zero = regs.clear_color.iter().all(|value| *value == 0.0);
        if !is_volume || !clears_all_channels || !clears_to_zero {
            return false;
        }
        let rect = volume_clear_rect(regs, framebuffer_render_area, view.size);
        if rect.extent.width == 0 || rect.extent.height == 0 {
            return true;
        }
        let vk::Extent2D { width, height } = rect.extent;
        // The host image can use a wider format than the guest's (B10G11R11 falls back to
        // R16G16B16A16): size the zeros for the widest color texel, 16 bytes.
        const WIDEST_TEXEL_BYTES: usize = 16;
        let slice_bytes = width as usize * height as usize * WIDEST_TEXEL_BYTES;
        let count = slice_count.min(depth - first_slice);
        let image = view.image_handle();
        let level = view.range.base.level as u32;
        // The clear's slices count from the view's first slice.
        let base_slice = view.range.base.layer as u32;
        let mut zeros = self.staging_pool.request(
            &self.memory_allocator,
            &mut self.scheduler,
            slice_bytes,
            MemoryUsage::Upload,
            false,
        );
        zeros.mapped_span_mut()[..slice_bytes].fill(0);
        let (buffer, offset) = (zeros.buffer, zeros.offset);
        self.scheduler.request_outside_render_pass_operation_context();
        self.scheduler.record(move |cmdbuf| {
            // Earlier passes may still be reading or writing the volume.
            let clear_waits = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)
                .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE);
            cmdbuf.pipeline_barrier_memory(
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &clear_waits,
            );
            for slice in first_slice..first_slice + count {
                let zero_slice = vk::BufferImageCopy {
                    buffer_offset: offset,
                    buffer_row_length: 0,
                    buffer_image_height: 0,
                    image_subresource: vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: level,
                        base_array_layer: 0,
                        layer_count: 1,
                    },
                    image_offset: vk::Offset3D {
                        x: rect.offset.x,
                        y: rect.offset.y,
                        z: (base_slice + slice) as i32,
                    },
                    image_extent: vk::Extent3D { width, height, depth: 1 },
                };
                cmdbuf.copy_buffer_to_image(buffer, image, vk::ImageLayout::GENERAL, &[zero_slice]);
            }
            let clear_finished = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE);
            cmdbuf.pipeline_barrier_memory(
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::DependencyFlags::empty(),
                &clear_finished,
            );
        });
        true
    }
}

/// `replay --steps`.
impl RasterizerVulkan {
    /// `FrameDumpPass`
    fn frame_dump_pass(&mut self, framebuffer_id: Option<FramebufferId>) {
        let Some(framebuffer_id) = framebuffer_id else { return };
        let framebuffer = self.texture_cache.framebuffer(framebuffer_id);
        if !self.frame_dump.is_other_pass(framebuffer) {
            return;
        }
        if self.frame_dump.end_pass(&self.memory_allocator, &mut self.scheduler) {
            self.scheduler.request_renderpass(&mut self.state_tracker, framebuffer);
        }
        let colors = self
            .texture_cache
            .get_render_targets()
            .color_buffer_ids
            .iter()
            .enumerate()
            .filter(|(slot, id)| id.is_valid() && framebuffer.color_attachment(*slot).is_some())
            .map(|(slot, id)| {
                let view = self.texture_cache.get_image_view(*id);
                (slot, &self.texture_cache.slot_images[view.image_id], view)
            });
        let depth_id = self.texture_cache.get_render_targets().depth_buffer_id;
        let depth = depth_id.is_valid().then(|| {
            let view = self.texture_cache.get_image_view(depth_id);
            (&self.texture_cache.slot_images[view.image_id], view)
        });
        self.frame_dump.begin_pass(&self.device, framebuffer, colors, depth);
    }

    /// What was read back since the last call, once the card has done all that was recorded.
    /// `compute`: a dispatch or a draw that has buffers.
    pub fn finish_step(&mut self, compute: Option<bool>) -> (Vec<Picture>, Vec<BufferData>) {
        self.scheduler.flush_deferred_clear();
        self.frame_dump.read_step(&self.memory_allocator, &mut self.scheduler);
        if let Some(compute) = compute.filter(|_| self.frame_dump.wanted.buffers) {
            self.frame_dump_buffers(compute);
        }
        self.frame_dump.drain(&mut self.scheduler, &mut self.state_tracker)
    }

    /// `FrameDumpBuffers`, with the host's data and the guest's.
    fn frame_dump_buffers(&mut self, compute: bool) {
        const BUFFER_CAP: u32 = 4 << 20;
        let Self { buffer_cache, device_memory, frame_dump, memory_allocator, scheduler, .. } =
            self;
        let mut read = |name: String, binding: &Binding, size: u32, host: Option<&_>, offset| {
            let size = size.min(BUFFER_CAP);
            let device = binding.device_addr;
            let mut name = format!("{name}: {device:#x}, {size} bytes");
            if buffer_cache.is_region_gpu_modified(device, size as usize) {
                name += ", written by the card";
            }
            let mut guest = vec![0; size as usize];
            device_memory.read_block_unsafe(device, &mut guest);
            let host: Option<&vk_buffer_cache::Buffer> = host;
            match host {
                Some(host) => {
                    let host = (host.handle(), offset);
                    frame_dump.record_buffer(memory_allocator, scheduler, host, name, guest);
                }
                None => frame_dump.note_buffer(format!("{name}, without a host buffer")),
            }
        };
        buffer_cache.for_each_bound_buffer(
            compute,
            |stage, storage, index, written, binding, size, host, offset| {
                let kind = if storage { "storage" } else { "uniforms" };
                let written = if written { " written" } else { "" };
                read(
                    format!("{kind} stage {stage} [{index}]{written}"),
                    binding,
                    size,
                    host,
                    offset,
                );
            },
        );
        if !compute {
            buffer_cache.for_each_bound_vertex_buffer(|is_index, slot, binding, host, offset| {
                let name =
                    if is_index { "indices".to_owned() } else { format!("vertex buffer {slot}") };
                read(name, binding, binding.size, host, offset);
            });
        }
        let (host, offset, size) = buffer_cache.root_tables_binding();
        let tables = std::mem::take(&mut self.last_root_tables);
        if !compute && size != 0 && !tables.is_empty() {
            let size = tables.len().min(size as usize);
            let name = "root tables".to_owned();
            let tables = tables[..size].to_vec();
            frame_dump.record_buffer(memory_allocator, scheduler, (host, offset), name, tables);
        }
    }

    fn describe_view(&self, id: ImageViewId) -> String {
        let view = self.texture_cache.get_image_view(id);
        let image = &self.texture_cache.slot_images[view.image_id];
        format!(
            "{} {}x{} at {:#x} level {} layers {}+{} of a {:?} {} {}x{}x{}, {} layers, {} levels, {:?}",
            view.format,
            view.size.width,
            view.size.height,
            view.gpu_addr,
            view.range.base.level,
            view.range.base.layer,
            view.range.extent.layers,
            image.info.r#type,
            image.info.format,
            image.info.size.width,
            image.info.size.height,
            image.info.size.depth,
            image.info.resources.layers,
            image.info.resources.levels,
            image.flags
        )
    }

    fn describe_buffers(&self, compute: bool, lines: &mut Vec<String>) {
        self.buffer_cache.for_each_bound_buffer(
            compute,
            |stage, storage, index, written, binding: &Binding, size, _, _| {
                lines.push(format!(
                    "  {} stage {stage} [{index}]{}: {:#x}, {size} bytes",
                    if storage { "storage" } else { "uniforms" },
                    if written { " written" } else { "" },
                    binding.gpu_addr
                ));
            },
        );
    }

    /// The programs, targets, textures and state of the draw or clear that was just made.
    pub fn describe_draw(
        &self,
        maxwell3d: &Maxwell3D,
        gpu_memory: &MemoryManager,
        is_draw: bool,
    ) -> Vec<String> {
        let regs = &*maxwell3d.regs;
        let mut lines = Vec::new();
        let pipeline = self.pipeline_cache.bound_graphics_pipeline().filter(|_| is_draw);
        if let Some(pipeline) = pipeline {
            let hashes =
                pipeline.shader_hashes().iter().enumerate().filter(|(_, hash)| **hash != 0);
            let programs: Vec<_> = hashes.map(|(at, hash)| format!("{at}:{hash:016x}")).collect();
            lines.push(format!(
                "  programs {}{}{}",
                programs.join(" "),
                if pipeline.is_mesh_pipeline() { ", mesh" } else { "" },
                if pipeline.is_built() { "" } else { ", not built" }
            ));
        }
        let targets = self.texture_cache.get_render_targets();
        for (slot, id) in
            targets.color_buffer_ids.iter().enumerate().filter(|(_, id)| id.is_valid())
        {
            let blend = if regs.blend_per_target_enabled != 0 {
                let blend = &regs.blend_per_target[slot];
                [
                    (blend.color_op.0, blend.color_source.0, blend.color_dest.0),
                    (blend.alpha_op.0, blend.alpha_source.0, blend.alpha_dest.0),
                ]
            } else {
                let blend = &regs.blend;
                [
                    (blend.color_op.0, blend.color_source.0, blend.color_dest.0),
                    (blend.alpha_op.0, blend.alpha_source.0, blend.alpha_dest.0),
                ]
            };
            lines.push(format!(
                "  target {slot}: {}, mask {:#x}{}",
                self.describe_view(*id),
                regs.color_mask[slot].raw,
                if regs.blend.enable[slot] != 0 {
                    format!(", blend (op, source, dest) {blend:x?}")
                } else {
                    String::new()
                }
            ));
        }
        if targets.depth_buffer_id.is_valid() {
            lines.push(format!("  depth: {}", self.describe_view(targets.depth_buffer_id)));
        }
        let viewport = &regs.viewport_transform[0];
        let range = &regs.viewports[0];
        let scissor = &regs.scissor_test[0];
        lines.push(format!(
            "  viewport scale {} {} {} translate {} {} {} depth {}..{}, scissor {} {}..{} {}..{}, \
             clip {}x{}",
            viewport.scale_x,
            viewport.scale_y,
            viewport.scale_z,
            viewport.translate_x,
            viewport.translate_y,
            viewport.translate_z,
            range.depth_range_near,
            range.depth_range_far,
            scissor.enable,
            scissor.min_x(),
            scissor.max_x(),
            scissor.min_y(),
            scissor.max_y(),
            regs.surface_clip.width(),
            regs.surface_clip.height()
        ));
        if !is_draw {
            lines.push(format!(
                "  clears to {:?}, depth {}, stencil {}",
                regs.clear_color, regs.clear_depth, regs.clear_stencil
            ));
            return lines;
        }
        lines.push(format!(
            "  raster {} depth test {} write {} func {:#x} mode {} bounds {}, stencil {}, cull {} face \
             {:#x} front {:#x}, alpha test {}, {:?}",
            regs.rasterize_enable,
            regs.depth_test_enable,
            regs.depth_write_enabled,
            regs.depth_test_func.0,
            regs.depth_mode.0,
            regs.depth_bounds_enable,
            regs.stencil_enable,
            regs.gl_cull_test_enabled,
            regs.gl_cull_face.0,
            regs.gl_front_face.0,
            regs.alpha_test_enabled,
            maxwell3d.draw_manager.draw_state.topology
        ));
        for (stage, slot) in self.buffer_cache.unbound_uniforms() {
            let root =
                if slot == 17 && maxwell3d.root_tables.loaded { ", the root tables" } else { "" };
            lines.push(format!("  uniforms stage {stage} [{slot}]: nothing bound{root}"));
        }
        if maxwell3d.root_tables.loaded {
            for (number, table) in maxwell3d.root_tables.tables.iter().enumerate() {
                let words = table.iter().enumerate().filter(|(_, word)| **word != 0);
                let words: Vec<_> =
                    words.map(|(at, word)| format!("{:x}={word:x}", at * 4)).collect();
                if !words.is_empty() {
                    lines.push(format!("  root table {number}: {}", words.join(" ")));
                }
            }
        }
        lines.push(format!(
            "  indices {:#x} to {:#x}",
            regs.index_buffer.start_address(),
            regs.index_buffer.end_address()
        ));
        for (binding, stream) in regs.vertex_streams.iter().enumerate() {
            if stream.is_enabled() && !regs.is_mesh_enabled() {
                lines.push(format!(
                    "  vertices {binding}: {:#x} to {:#x}, stride {}, in memory {:x?}",
                    stream.address(),
                    regs.vertex_stream_limits[binding].address(),
                    stream.stride(),
                    gpu_memory.get_submapped_device_range(stream.address(), 1 << 21)
                ));
            }
        }
        let attributes = regs.vertex_attrib_format.iter().enumerate();
        for (index, attribute) in attributes.filter(|(_, attribute)| attribute.constant() == 0) {
            if !regs.is_mesh_enabled() {
                lines.push(format!(
                    "  attribute {index}: buffer {} offset {} {:?} {:?}",
                    attribute.buffer(),
                    attribute.offset(),
                    attribute.size(),
                    attribute.r#type()
                ));
            }
        }
        if !self.frame_dump.wanted.buffers {
            self.describe_buffers(false, &mut lines);
        }
        for image in pipeline.map_or(&[][..], GraphicsPipeline::sampled_images) {
            lines.push(format!(
                "  texture stage {} {:#x}: {}",
                image.stage,
                image.tic,
                self.describe_view(image.id)
            ));
        }
        lines
    }

    /// The resources of the dispatch that was just made.
    pub fn describe_dispatch(&self, kepler_compute: &KeplerCompute) -> Vec<String> {
        let mut lines = Vec::new();
        let qmd = &kepler_compute.launch_description;
        lines.push(format!(
            "  program {:016x}, groups {} {} {}, of {} {} {}{}",
            self.last_launch.0,
            qmd.grid_dim_x(),
            qmd.grid_dim_y(),
            qmd.grid_dim_z(),
            qmd.block_dim_x(),
            qmd.block_dim_y(),
            qmd.block_dim_z(),
            if kepler_compute.get_indirect_compute_address().is_some() { ", indirect" } else { "" }
        ));
        if !self.frame_dump.wanted.buffers {
            self.describe_buffers(true, &mut lines);
        }
        for id in &self.last_launch.1 {
            lines.push(format!("  writes {}", self.describe_view(*id)));
        }
        lines
    }
}

/// Clears.
impl RasterizerVulkan {
    pub fn clear(
        &mut self,
        channel: &mut ChannelInfo<'_>,
        gpu_memory_arc: Option<&Arc<MemoryManager>>,
        layer_count: u32,
    ) {
        if let Some(gpu_memory_arc) = gpu_memory_arc
            && self.try_unlend_clear(channel, gpu_memory_arc, layer_count)
        {
            return;
        }
        self.drain_render_follower();
        let channel_id = self.bound_channel_id;
        self.sync_render_view_into_engine(channel_id, channel.maxwell3d);
        self.note_cpu_writes();
        self.flush_work(channel.maxwell3d, false);
        self.flush_caching(channel);
        self.clear_impl_inner(channel, layer_count, false);
        self.zero_buffers_under_clear(channel);
    }

    /// Zeroes the storage buffers under the whole-surface zero clear clear_impl just recorded.
    fn zero_buffers_under_clear(&mut self, channel: &mut ChannelInfo<'_>) {
        // A render target clear lands in its image only. A game that zeroes memory it then reads as
        // storage buffers through such a clear would read stale bytes there.
        // As a DMA clear (MaxwellDMA::Launch): the buffers over the range, then guest memory, so a
        // buffer made or synced there later reads the zeros too.
        if let Some((address, size)) = self.pending_zero_clear.take() {
            AccelerateDMA::buffer_clear(self, channel, address, size / 4, 0);
            self.zero_clear_bytes.resize(size as usize, 0);
            for (device, bytes) in
                channel.gpu_memory.get_submapped_device_range(address, size as usize)
            {
                self.device_memory.write_block_unsafe(device, &self.zero_clear_bytes[..bytes]);
            }
        }
    }

    fn clear_impl_inner(
        &mut self,
        channel: &mut ChannelInfo<'_>,
        layer_count: u32,
        playing_unlent: bool,
    ) {
        let clear_surface = channel.maxwell3d.regs.clear_surface;
        let use_color = clear_surface.r() != 0
            || clear_surface.g() != 0
            || clear_surface.b() != 0
            || clear_surface.a() != 0;
        let use_depth = clear_surface.z() != 0;
        let use_stencil = clear_surface.s() != 0;
        if !use_color && !use_depth && !use_stencil {
            return;
        }

        self.texture_cache_runtime.end_depth_feedback();
        if playing_unlent {
            textures_render!(self, update_render_targets(channel.maxwell3d, true, layer_count, 0));
        } else {
            textures!(self, update_render_targets(channel.maxwell3d, true, layer_count, 0));
        }
        let regs = &*channel.maxwell3d.regs;
        let mut framebuffer_id = if playing_unlent {
            textures_render!(self, get_framebuffer(0xff))
        } else {
            textures!(self, get_framebuffer(0xff))
        };
        // An unrelated attachment can shrink the Vulkan render area. Fast Fusion leaves a
        // 128x128 cubemap depth target bound when it clears the full-size lighting target.
        let slot = clear_surface.rt() as usize;
        {
            let targets = self.texture_cache.get_render_targets();
            let target_size = targets.size;
            let render_area = self.texture_cache.framebuffer(framebuffer_id).render_area();
            if use_color
                && !use_depth
                && !use_stencil
                && targets.color_buffer_ids.get(slot).is_some_and(|id| id.is_valid())
                && (render_area.width < target_size.width
                    || render_area.height < target_size.height)
            {
                framebuffer_id = if playing_unlent {
                    textures_render!(self, get_color_clear_framebuffer(slot as u32))
                } else {
                    textures!(self, get_color_clear_framebuffer(slot as u32))
                };
            }
        }
        if self.frame_dump.is_counting {
            self.frame_dump_pass(Some(framebuffer_id));
        }
        let framebuffer = self.texture_cache.framebuffer(framebuffer_id);
        let render_area = framebuffer.render_area();
        let framebuffer_layers = framebuffer.layers();
        let has_aspect_depth_bit = framebuffer.has_aspect_depth_bit();
        let has_aspect_stencil_bit = framebuffer.has_aspect_stencil_bit();
        // The framebuffer packs its views, but the subpass lists colour attachments by guest slot, with
        // unused slots in between: in-pass clears name the guest slot.
        let color_attachment = framebuffer.color_attachment(slot);
        let has_aspect_color_bit = framebuffer.has_aspect_color_bit(slot);
        let base_array_layer = clear_surface.layer();
        let clear_layers =
            get_framebuffer_clear_layers(base_array_layer, layer_count, framebuffer_layers);
        if !playing_unlent
            && self.clear_volume_slices(
                regs,
                framebuffer_layers,
                render_area,
                base_array_layer,
                layer_count,
            )
        {
            return;
        }
        if clear_layers.count == 0 {
            return;
        }

        const ENABLE_DEFERRED_CLEAR: bool = true;
        let color_full_channels = clear_surface.r() != 0
            && clear_surface.g() != 0
            && clear_surface.b() != 0
            && clear_surface.a() != 0;
        let stencil_partial = use_stencil
            && has_aspect_stencil_bit
            && regs.stencil_front_mask != 0xFF
            && regs.stencil_front_mask != 0;
        let ds_used = use_depth || use_stencil;
        let ds_deferrable = !ds_used
            || ((!has_aspect_depth_bit || use_depth)
                && (!has_aspect_stencil_bit || use_stencil)
                && !stencil_partial);
        let (up_scale, down_shift) = self.up_scale_and_down_shift();
        let default_scissor = vk::Rect2D {
            offset: vk::Offset2D { x: 0, y: 0 },
            extent: vk::Extent2D { width: i32::MAX as u32, height: i32::MAX as u32 },
        };
        let use_scissor = regs.clear_control.use_scissor() != 0;
        let mut clear_rect = vk::ClearRect {
            rect: if use_scissor {
                get_scissor_state(regs, 0, up_scale, down_shift)
            } else {
                default_scissor
            },
            base_array_layer,
            layer_count: clear_layers.count,
        };
        let clamp_axis = |offset: &mut i32, extent: &mut u32, limit: u32| {
            if *extent == 0 {
                *offset = if limit == 0 { 0 } else { (*offset).clamp(0, limit as i32) };
                return;
            }
            if *offset < 0 {
                let shrink = (*extent).min(offset.unsigned_abs());
                *extent -= shrink;
                *offset = 0;
            }
            if limit == 0 {
                *extent = 0;
                *offset = 0;
                return;
            }
            if *offset >= limit as i32 {
                *offset = limit as i32;
                *extent = 0;
                return;
            }
            let end_coord = *offset as u64 + u64::from(*extent);
            if end_coord > u64::from(limit) {
                *extent = limit - *offset as u32;
            }
        };
        {
            let rect = &mut clear_rect.rect;
            clamp_axis(&mut rect.offset.x, &mut rect.extent.width, render_area.width);
            clamp_axis(&mut rect.offset.y, &mut rect.extent.height, render_area.height);
            if rect.extent.width == 0 || rect.extent.height == 0 {
                return;
            }
        }

        if render_trace::sample_frame(self.render_trace_frame) {
            let clears = self.render_trace_clears;
            self.render_trace_clears += 1;
            if clears < 2048 {
                log_info!(
                    "Render trace clear: frame={} color={} depth={} stencil={} color_target={} \
                     color_address={:#x} depth_address={:#x} depth_value={} base_layer={} layers={} \
                     framebuffer_layers={} rect=({},{} {}x{})",
                    self.render_trace_frame,
                    use_color,
                    use_depth,
                    use_stencil,
                    slot,
                    regs.rt.get(slot).map_or(0, |rt| rt.address()),
                    regs.zeta.address(),
                    regs.clear_depth,
                    clear_rect.base_array_layer,
                    clear_rect.layer_count,
                    framebuffer_layers,
                    clear_rect.rect.offset.x,
                    clear_rect.rect.offset.y,
                    clear_rect.rect.extent.width,
                    clear_rect.rect.extent.height
                );
            }
        }

        let clear_covers_render_area = clear_rect.rect.offset.x == 0
            && clear_rect.rect.offset.y == 0
            && clear_rect.rect.extent.width >= render_area.width
            && clear_rect.rect.extent.height >= render_area.height;
        let can_defer_clear = ENABLE_DEFERRED_CLEAR
            && (!use_scissor || clear_covers_render_area)
            && clear_layers.covers_all_layers
            && !self.scheduler.is_render_pass_active()
            && (!use_color || color_full_channels)
            && ds_deferrable;
        if !can_defer_clear {
            self.scheduler.request_renderpass(
                &mut self.state_tracker,
                self.texture_cache.framebuffer(framebuffer_id),
            );
        }

        if playing_unlent {
            queries_render!(self, Some(&*channel.maxwell3d), notify_segment(true));
        } else {
            queries!(self, Some(&*channel.maxwell3d), notify_segment(true));
        }
        // Deferred load-op clears have no render pass yet. Starting a query here
        // would begin it outside the pass and end it inside the next draw's pass.
        let zpass = !can_defer_clear && regs.zpass_pixel_count_enable != 0;
        if playing_unlent {
            queries_render!(
                self,
                Some(&*channel.maxwell3d),
                counter_enable(QueryType::ZPassPixelCount64, zpass)
            );
        } else {
            queries!(
                self,
                Some(&*channel.maxwell3d),
                counter_enable(QueryType::ZPassPixelCount64, zpass)
            );
        }
        self.update_viewports_state(channel.maxwell3d);
        let regs = &*channel.maxwell3d.regs;

        let dst_region = [
            clear_rect.rect.offset,
            vk::Offset2D {
                x: clear_rect.rect.offset.x + clear_rect.rect.extent.width as i32,
                y: clear_rect.rect.offset.y + clear_rect.rect.extent.height as i32,
            },
        ];
        if use_color && color_attachment.is_some() && has_aspect_color_bit {
            let rt = &regs.rt[slot];
            let format = surface::pixel_format_from_render_target_format(rt.format);
            let is_integer = surface::is_pixel_format_integer(format);
            let is_signed = surface::is_pixel_format_signed_integer(format);
            let int_size = surface::pixel_component_size_bits_integer(format) as u64;
            // The words of the VkClearColorValue, whichever type they are of.
            let clear_words: [u32; 4] = std::array::from_fn(|i| {
                let value = regs.clear_color[i];
                if !is_integer {
                    value.to_bits()
                } else if !is_signed {
                    ((int_size << 1) as f32 * value) as u32
                } else {
                    (((int_size as i64 - 1) << 1) as f32 * (value - 0.5)) as i32 as u32
                }
            });
            let clear_value = vk::ClearValue { color: vk::ClearColorValue { uint32: clear_words } };

            if color_full_channels {
                if can_defer_clear {
                    // Deferred clears are keyed by guest slot: their load-op mask and values are read
                    // per slot of the render pass key.
                    self.scheduler.defer_color_clear(
                        &mut self.state_tracker,
                        self.texture_cache.framebuffer(framebuffer_id),
                        slot as u32,
                        clear_value,
                    );
                } else {
                    self.scheduler.record(move |cmdbuf| {
                        let attachment = vk::ClearAttachment {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            color_attachment: slot as u32,
                            clear_value,
                        };
                        cmdbuf.clear_attachments(&[attachment], &[clear_rect]);
                    });
                }
            } else {
                let color_mask = (clear_surface.r()
                    | clear_surface.g() << 1
                    | clear_surface.b() << 2
                    | clear_surface.a() << 3) as u8;
                self.blit_image.clear_color(
                    &mut self.scheduler,
                    &mut self.state_tracker,
                    self.texture_cache.framebuffer(framebuffer_id),
                    slot as u32,
                    color_mask,
                    &regs.clear_color,
                    &region_of(dst_region),
                );
            }
            let zero_bits = clear_words.iter().all(|bits| *bits == 0);
            // The image clear stops at the render area, which a smaller attachment bound with the
            // target also narrows.
            let whole_surface = clear_covers_target(regs, rt.width, rt.height)
                && render_area_covers_target(
                    render_area.width,
                    render_area.height,
                    rt.width,
                    rt.height,
                    up_scale,
                    down_shift,
                )
                && clear_layers.count == 1
                && framebuffer_layers == 1;
            // Skip while host conditional rendering is active: the predicate lives on the GPU, so
            // mirroring on the CPU / buffer_clear would zero guest memory even if the clear is skipped.
            if !playing_unlent
                && color_full_channels
                && zero_bits
                && whole_surface
                && rt.address() != 0
                && !self.query_cache_runtime.is_host_conditional_rendering_set()
            {
                let info = crate::texture_cache::image_info::ImageInfo::from_render_target(
                    rt,
                    regs.anti_alias_samples_mode,
                );
                let size = texture_util::calculate_guest_size_in_bytes(&info) as u64;
                // dma_clear and write_block_unsafe translate the range as one span of device memory.
                if texture_util::guest_bytes_are_pixels(&info)
                    && channel.gpu_memory.max_continuous_range(rt.address(), size as usize) as u64
                        == size
                {
                    self.pending_zero_clear = Some((rt.address(), size));
                }
            }
        }

        if !use_depth && !use_stencil {
            return;
        }
        let mut aspect_flags = vk::ImageAspectFlags::empty();
        if use_depth && has_aspect_depth_bit {
            aspect_flags |= vk::ImageAspectFlags::DEPTH;
        }
        if use_stencil && has_aspect_stencil_bit {
            aspect_flags |= vk::ImageAspectFlags::STENCIL;
        }
        if aspect_flags.is_empty() {
            return;
        }

        let clear_depth = regs.clear_depth;
        let clear_stencil = regs.clear_stencil as u32;
        if stencil_partial {
            self.blit_image.clear_depth_stencil(
                &mut self.scheduler,
                &mut self.state_tracker,
                self.texture_cache.framebuffer(framebuffer_id),
                use_depth,
                clear_depth,
                regs.stencil_front_mask as u8,
                clear_stencil,
                regs.stencil_front_func_mask,
                &region_of(dst_region),
            );
            return;
        }
        let ds_value = vk::ClearValue {
            depth_stencil: vk::ClearDepthStencilValue {
                depth: clear_depth,
                stencil: clear_stencil,
            },
        };
        if can_defer_clear {
            self.scheduler.defer_depth_stencil_clear(
                &mut self.state_tracker,
                self.texture_cache.framebuffer(framebuffer_id),
                ds_value,
            );
        } else {
            self.scheduler.record(move |cmdbuf| {
                let attachment = vk::ClearAttachment {
                    aspect_mask: aspect_flags,
                    color_attachment: 0,
                    clear_value: ds_value,
                };
                cmdbuf.clear_attachments(&[attachment], &[clear_rect]);
            });
        }
    }

    fn collect_compute_storage_writes(&self, writes: &mut ComputeStorageWrites) {
        writes.clear();
        self.buffer_cache.for_each_written_compute_storage_buffer(
            |buffer, offset, device_addr, gpu_addr, size, exact_size| {
                writes.push(ComputeStorageWrite {
                    buffer: buffer.handle(),
                    buffer_offset: u64::from(offset),
                    device_addr,
                    gpu_addr,
                    size,
                    exact_size,
                });
            },
        );
    }

    fn prepare_compute_storage_writes(&mut self, writes: &ComputeStorageWrites) -> bool {
        let mut recorded = false;
        for write in writes {
            if textures!(
                self,
                prepare_compute_storage_write(
                    write.buffer,
                    write.buffer_offset,
                    write.device_addr,
                    write.gpu_addr,
                    write.size,
                    write.exact_size,
                )
            ) {
                recorded = true;
            }
        }
        recorded
    }

    fn sync_compute_storage_writes(&mut self, writes: &ComputeStorageWrites) {
        for write in writes {
            textures!(
                self,
                sync_compute_storage_write(
                    write.buffer,
                    write.buffer_offset,
                    write.device_addr,
                    write.gpu_addr,
                    write.size,
                    write.exact_size,
                )
            );
        }
    }

    fn prepare_compute_storage_writes_render(&mut self, writes: &ComputeStorageWrites) -> bool {
        let mut recorded = false;
        for write in writes {
            if textures_render!(
                self,
                prepare_compute_storage_write(
                    write.buffer,
                    write.buffer_offset,
                    write.device_addr,
                    write.gpu_addr,
                    write.size,
                    write.exact_size,
                )
            ) {
                recorded = true;
            }
        }
        recorded
    }

    fn sync_compute_storage_writes_render(&mut self, writes: &ComputeStorageWrites) {
        for write in writes {
            textures_render!(
                self,
                sync_compute_storage_write(
                    write.buffer,
                    write.buffer_offset,
                    write.device_addr,
                    write.gpu_addr,
                    write.size,
                    write.exact_size,
                )
            );
        }
    }
}

/// A pointer that a recorded command takes to the worker.
#[derive(Clone, Copy)]
struct Recorded<T>(*const T);

// SAFETY: the pipeline cache keeps a pipeline until the commands that name it were recorded, as in C++, and the worker only
// reads what no longer changes once the pipeline is built.
unsafe impl<T> Send for Recorded<T> {}

impl<T> Recorded<T> {
    fn get(&self) -> &T {
        // SAFETY: see above.
        unsafe { &*self.0 }
    }
}

fn native_compute_failure(channel: &ChannelInfo<'_>, what: &str) -> ShaderResult<()> {
    if channel.kepler_compute.is_native_mode() {
        return Err(ShaderError::Runtime(what.to_owned()));
    }
    Ok(())
}

/// Compute, queries and the list slots.
impl RasterizerVulkan {
    /// Fails where C++ throws `Shader::RuntimeError`, which the compute engine catches: the dispatch is dropped.
    pub fn dispatch_compute(
        &mut self,
        channel: &mut ChannelInfo<'_>,
        gpu_memory_arc: Option<&Arc<MemoryManager>>,
    ) -> ShaderResult<()> {
        if let Some(gpu_memory_arc) = gpu_memory_arc
            && self.try_unlend_dispatch(channel, gpu_memory_arc)
        {
            return Ok(());
        }
        self.drain_render_follower();
        let channel_id = self.bound_channel_id;
        self.sync_render_view_into_engine(channel_id, channel.maxwell3d);
        self.note_cpu_writes();
        self.flush_work(channel.maxwell3d, true);
        self.flush_caching(channel);
        self.buffer_cache.compute_launch = ComputeLaunch::from(&*channel.kepler_compute);
        self.frame_dump.end_pass(&self.memory_allocator, &mut self.scheduler);

        let mut native_key = 0;
        let pipeline = self.pipeline_cache.current_compute_pipeline(
            &mut lookup!(self),
            channel.kepler_compute,
            channel.gpu_memory,
            &mut native_key,
        );
        let Some(pipeline) = pipeline else {
            return native_compute_failure(channel, "Native compute pipeline unavailable");
        };
        self.texture_cache_runtime.end_depth_feedback();
        self.buffer_cache.nx2_collect_list_copies(true);
        let mut byte_addressed_shadow = None;
        let result = self.dispatch_compute_impl(channel, pipeline, &mut byte_addressed_shadow);
        if let Some(shader_hash) = self.frame_dump.take_launch() {
            // SAFETY: as in `dispatch_compute_impl`.
            let written = unsafe { &*pipeline }.written_images().iter().map(|id| {
                let view = self.texture_cache.get_image_view(*id);
                (&self.texture_cache.slot_images[view.image_id], view)
            });
            self.frame_dump.capture_dispatch(
                &self.device,
                &self.memory_allocator,
                &mut self.scheduler,
                shader_hash,
                written,
            );
        }
        self.buffer_cache.nx2_collect_list_copies(false);
        if let Some(shadow) = byte_addressed_shadow {
            self.texture_cache_runtime.retire_byte_addressed_shadow(&self.scheduler, &shadow);
        }
        result
    }

    fn dispatch_compute_impl(
        &mut self,
        channel: &mut ChannelInfo<'_>,
        pipeline: *mut ComputePipeline,
        byte_addressed_shadow: &mut Option<ByteAddressedShadow>,
    ) -> ShaderResult<()> {
        let recorded = Recorded(pipeline.cast_const());
        // SAFETY: the pipeline cache owns the pipeline in a box of its own and evicts pipelines only in `tick_frame`.
        let pipeline = unsafe { &mut *pipeline };
        let indirect_address = channel.kepler_compute.get_indirect_compute_address();
        let list_slot = channel.kepler_compute.get_indirect_list_slot();
        let defer_bind = pipeline.has_written_storage_buffers();
        let mut deferred_bind: Option<BindCommand> = None;
        match pipeline.configure(
            &mut self.scheduler,
            &mut self.state_tracker,
            &mut self.buffer_cache,
            &mut self.buffer_cache_runtime,
            &mut self.texture_cache,
            &mut self.texture_cache_runtime,
            &self.memory_allocator,
            &mut self.staging_pool,
            &mut self.blit_image,
            &mut self.descriptor_pool,
            &mut self.guest_descriptor_queue,
            &mut self.compute_pass_descriptor_queue,
            &mut self.descriptor_buffer_ring,
            self.bindless_heap.as_mut(),
            &mut self.render_pass_cache,
            &mut with_queries!(self, channel),
            &mut self.pipeline_cache,
            byte_addressed_shadow,
            if defer_bind { Some(&mut deferred_bind) } else { None },
        ) {
            ConfigureResult::Ready => {}
            ConfigureResult::Failed => {
                return native_compute_failure(channel, "Native compute resources unavailable");
            }
            ConfigureResult::Skipped => return Ok(()),
        }
        let mut written_storage_buffers = ComputeStorageWrites::new();
        self.collect_compute_storage_writes(&mut written_storage_buffers);
        let shader_hash = pipeline.shader_hash();
        self.trace_pending_cpu_writes(true, &[shader_hash]);
        if self.frame_dump.is_counting {
            self.frame_dump.note_launch(shader_hash);
            self.last_launch = (shader_hash, pipeline.written_images().to_vec());
        }
        let written_images = pipeline.written_images().to_vec();
        for written_view_id in written_images {
            let _ = textures!(self, publish_compute_collision_image_view(written_view_id));
        }

        let shadow = byte_addressed_shadow.clone();
        if let Some(list_slot) = list_slot {
            // The grid is GPU-written list words (Nx2ListIndirect): the host GPU copied them into the
            // slot at the list's place, and dispatches from there.
            let slots = self.buffer_cache_runtime.nx2_slots();
            if !slots.held(list_slot) {
                log_error!("Nx2 list slot {} dispatched without a hold", list_slot);
                return Ok(());
            }
            let (indirect_buffer, indirect_offset) = slots.dispatch_arguments(list_slot);
            self.scheduler.request_outside_render_pass_operation_context();
            self.scheduler.note_compute_writes();
            let prepared_storage = self.prepare_compute_storage_writes(&written_storage_buffers);
            self.scheduler.trace_compute_pipeline(shader_hash);
            let worker = self.scheduler.worker_state();
            self.scheduler.record(move |cmdbuf| {
                record_dispatch_barrier(cmdbuf);
                if let Some(bind) = &mut deferred_bind {
                    bind(cmdbuf);
                }
                if !recorded.get().is_bound() {
                    return;
                }
                if let Some(shadow) = &shadow {
                    TextureCacheRuntime::copy_byte_addressed_shadow(cmdbuf, shadow, false);
                }
                worker.trace_gpu_work(cmdbuf, shader_hash, 0, [0; 3], || {
                    cmdbuf.dispatch_indirect(indirect_buffer, indirect_offset);
                });
                if let Some(shadow) = &shadow {
                    TextureCacheRuntime::copy_byte_addressed_shadow(cmdbuf, shadow, true);
                }
            });
            self.finish_dispatch(channel, &written_storage_buffers, prepared_storage);
            return Ok(());
        }
        if let Some(indirect_address) = indirect_address {
            // DispatchIndirect
            let (buffer, offset) = obtain_indirect_buffer(
                &mut self.buffer_cache,
                &mut buffer_runtime!(self),
                channel.gpu_memory,
                indirect_address,
            );
            let indirect_buffer = self.buffer_cache.get_buffer(buffer).handle();
            let indirect_offset = u64::from(offset);
            self.scheduler.request_outside_render_pass_operation_context();
            self.scheduler.note_compute_writes();
            let prepared_storage = self.prepare_compute_storage_writes(&written_storage_buffers);
            self.scheduler.trace_compute_pipeline(shader_hash);
            let worker = self.scheduler.worker_state();
            self.scheduler.record(move |cmdbuf| {
                record_dispatch_barrier(cmdbuf);
                if let Some(bind) = &mut deferred_bind {
                    bind(cmdbuf);
                }
                if !recorded.get().is_bound() {
                    return;
                }
                worker.trace_gpu_work(cmdbuf, shader_hash, 0, [0; 3], || {
                    cmdbuf.dispatch_indirect(indirect_buffer, indirect_offset);
                });
            });
            self.finish_dispatch(channel, &written_storage_buffers, prepared_storage);
            return Ok(());
        }
        let qmd = &channel.kepler_compute.launch_description;
        let dim = [qmd.grid_dim_x(), qmd.grid_dim_y(), qmd.grid_dim_z()];
        let max_dim = self.device.get_max_compute_work_group_count();
        if dim[0] > max_dim[0] || dim[1] > max_dim[1] || dim[2] > max_dim[2] {
            return Ok(());
        }
        self.scheduler.request_outside_render_pass_operation_context();
        self.scheduler.note_compute_writes();
        let prepared_storage = self.prepare_compute_storage_writes(&written_storage_buffers);
        self.scheduler.trace_compute_pipeline(shader_hash);
        let worker = self.scheduler.worker_state();
        self.scheduler.record(move |cmdbuf| {
            record_dispatch_barrier(cmdbuf);
            if let Some(bind) = &mut deferred_bind {
                bind(cmdbuf);
            }
            if !recorded.get().is_bound() {
                return;
            }
            if let Some(shadow) = &shadow {
                TextureCacheRuntime::copy_byte_addressed_shadow(cmdbuf, shadow, false);
            }
            worker.trace_gpu_work(cmdbuf, shader_hash, 0, dim, || {
                cmdbuf.dispatch(dim[0], dim[1], dim[2]);
            });
            if let Some(shadow) = &shadow {
                TextureCacheRuntime::copy_byte_addressed_shadow(cmdbuf, shadow, true);
            }
        });
        self.finish_dispatch(channel, &written_storage_buffers, prepared_storage);
        Ok(())
    }

    /// The end of each kind of dispatch.
    fn finish_dispatch(
        &mut self,
        channel: &mut ChannelInfo<'_>,
        written_storage_buffers: &ComputeStorageWrites,
        prepared_storage: bool,
    ) {
        self.sync_compute_storage_writes(written_storage_buffers);
        if prepared_storage {
            self.scheduler.invalidate_state(&mut self.state_tracker);
        }
        self.note_work_recorded(true);
        self.submit_nx2_list_copies();
    }

    pub fn reset_counter(&mut self, maxwell3d: &Maxwell3D, query_type: QueryType) {
        self.query_sync_owed.store(true, Ordering::Release);
        match query_type {
            QueryType::ZPassPixelCount64
            | QueryType::StreamingByteCount
            | QueryType::StreamingPrimitivesSucceeded
            | QueryType::VtgPrimitivesOut => {
                queries!(self, Some(maxwell3d), counter_reset(query_type));
            }
            _ => log_info!("Unimplemented counter reset={:?}", query_type),
        }
    }

    pub fn query(
        &mut self,
        channel: &mut ChannelInfo<'_>,
        gpu_addr: GPUVAddr,
        query_type: QueryType,
        flags: QueryPropertiesFlags,
        payload: u32,
        subreport: u32,
    ) {
        // Reports and semaphore releases reach guest memory the CPU may wait on.
        nx2_fast_draw::note_sync();
        self.query_sync_owed.store(true, Ordering::Release);
        self.query_cache_runtime
            .segments()
            .set_transform_feedback_enabled(channel.maxwell3d.regs.transform_feedback_enabled != 0);
        QueryCache::counter_report(
            self,
            &*channel.maxwell3d,
            channel.gpu_memory,
            gpu_addr,
            query_type,
            flags,
            payload,
            subreport,
        );
    }

    pub fn bind_graphics_uniform_buffer(
        &mut self,
        gpu_memory: &MemoryManager,
        stage: usize,
        index: u32,
        gpu_addr: GPUVAddr,
        size: u32,
    ) {
        self.buffer_cache.bind_graphics_uniform_buffer(gpu_memory, stage, index, gpu_addr, size);
    }

    pub fn disable_graphics_uniform_buffer(&mut self, stage: usize, index: u32) {
        self.buffer_cache.disable_graphics_uniform_buffer(stage, index);
    }

    pub fn flush_all(&mut self) {}

    /// Switch 2: records and submits the copies of command-list pages asked for by
    /// read_gpu_written_command_list that the work just recorded wrote.
    fn submit_nx2_list_copies(&mut self) {
        // Batched like fences (defer_flush): one submission per dispatch was ~6,000 a second in Hyrule
        // Warriors: Age of Imprisonment fights.
        let tick = self.scheduler.current_tick();
        if buffers!(self, nx2_copy_list_pages(tick, true)) && !self.scheduler.defer_flush() {
            self.scheduler.flush(&mut self.state_tracker);
        }
    }

    pub fn read_gpu_written_command_list(
        &mut self,
        addr: DAddr,
        out: &mut [u8],
        past_sync: bool,
        pending_tick: Option<&mut u64>,
    ) -> GpuWrittenList {
        match buffers!(self, nx2_read_list_copy(addr, out, past_sync, pending_tick)) {
            Nx2ListRead::Copied => GpuWrittenList::Copied,
            Nx2ListRead::Synced => GpuWrittenList::Synced,
            Nx2ListRead::NeedsSync => GpuWrittenList::NeedsSync,
            Nx2ListRead::Pending => GpuWrittenList::Pending,
            Nx2ListRead::Unknown => GpuWrittenList::Unknown,
        }
    }

    /// The current copy of a command list page, for a front that reads several lists of it.
    pub fn gpu_written_command_list_page(&mut self, page: DAddr) -> Option<(u32, Vec<u8>)> {
        buffers!(self, nx2_list_page_copy(page))
    }

    pub fn is_gpu_tick_done(&mut self, tick: u64) -> bool {
        if self.scheduler.is_free(tick) {
            return true;
        }
        if !self.scheduler.is_submitted(tick) {
            self.scheduler.flush_deferred(&mut self.state_tracker);
        }
        self.scheduler.get_master_semaphore().refresh();
        self.scheduler.is_free(tick)
    }

    pub fn note_gpu_written_command_list_synced(&mut self, page: DAddr) {
        self.buffer_cache.nx2_note_list_synced(page);
    }

    #[must_use]
    pub fn nx2_list_slots_supported(&self) -> bool {
        // A direct dispatch skips a grid over the device's limits; an indirect one must not get one.
        // The slot's height and depth are 16 bits, and so is the width where the device takes no
        // more (takes_wide_grids). the upstream reference has no slots there.
        let max_dim = self.device.get_max_compute_work_group_count();
        let fits = max_dim.iter().all(|&dim| dim >= 0xffff);
        static LOGGED: AtomicBool = AtomicBool::new(false);
        if !fits && !LOGGED.swap(true, Ordering::Relaxed) {
            log_warning!(
                "Nx2 list indirect off: the device dispatches at most {}x{}x{} groups",
                max_dim[0],
                max_dim[1],
                max_dim[2]
            );
        }
        fits
    }

    /// Whether the width of a launch may have all of its bits. A width over 31 bits is no culling result.
    fn takes_wide_grids(&self) -> bool {
        self.device.get_max_compute_work_group_count()[0] >= 0x7fff_ffff
    }

    /// Who holds the slots, for the thread that takes them.
    pub fn nx2_list_slot_holds(&mut self) -> Arc<ListSlotHolds> {
        self.buffer_cache_runtime.nx2_slots().holds()
    }

    pub fn nx2_release_list_slot(&mut self, slot: u32) {
        self.buffer_cache_runtime.nx2_slots().release(slot);
    }

    /// `RasterizerVulkan::ListWordsOnBack` (`vk_rasterizer.cpp:4677-4689`).
    fn list_words_on_back(&mut self) -> bool {
        self.render_follower.is_some()
            && self.bound_channel_id >= 0
            && self.buffer_cache_runtime.arena().is_enabled()
            && !self.buffer_cache_runtime.arena().is_collecting()
            && self.buffer_cache_runtime.nx2_slots().ready()
    }

    #[inline]
    fn take_free_arena(&mut self) -> CommandArena {
        self.free_arenas.pop().unwrap_or_default()
    }

    #[inline]
    fn recycle_arena(&mut self, mut arena: CommandArena) {
        if self.free_arenas.len() < 16 {
            arena.clear();
            self.free_arenas.push(arena);
        }
    }

    fn post_list_words(&mut self, commands: CommandArena, stamp: u64) {
        if commands.empty() {
            self.recycle_arena(commands);
            return;
        }
        if !self.render_flush_active.load(Ordering::Relaxed) {
            self.render_flush_active.store(true, Ordering::Release);
        }
        self.unlend_sequence += 1;
        let seq = self.unlend_sequence;
        let host = self.render_follower.as_mut().expect("render_follower checked");
        let mut commands = Some(commands);
        let free_arenas = &mut self.free_arenas;
        host.sender.emplace(seq, |slot| {
            slot.kind = RenderPacketKind::ListWords;
            let mut old = std::mem::replace(
                &mut slot.list_words,
                PostedListWords { commands: commands.take().unwrap_or_default(), stamp },
            );
            if free_arenas.len() < 16 {
                old.commands.clear();
                free_arenas.push(old.commands);
            }
        });
    }

    /// Posts `Nx2SnapshotListWords` onto `"GPURender"` (`PostedOp::ListWords`, the upstream reference
    /// `vk_rasterizer.cpp:4709-4735`) without draining.
    pub fn try_post_nx2_snapshot_list_words(
        &mut self,
        channel: &mut ChannelInfo<'_>,
        device_addr: DAddr,
        count: u32,
        slot: u32,
    ) -> bool {
        if !self.list_words_on_back()
            || !self.note_cpu_writes_unlent()
            || !self.try_unlend_flush_caching(channel)
        {
            return false;
        }
        if self.scheduler.has_pending_arena()
            && !self.render_follower.as_ref().is_some_and(|h| h.sender.pending())
        {
            self.scheduler.flush_pending_arena();
        }
        let is_wide = self.takes_wide_grids();
        let bytes = count * 4;
        let arena = self.take_free_arena();
        self.buffer_cache_runtime.arena().begin_collect(arena);
        {
            let Self {
                buffer_cache, buffer_cache_runtime, memory_allocator, unlend_capture, ..
            } = self;
            let mut back_runtime = vk_buffer_cache::Runtime {
                this: buffer_cache_runtime,
                memory_allocator,
                scheduler: None,
                state_tracker: None,
                staging_pool: None,
                guest_descriptor_queue: unlend_capture,
                compute_pass_descriptor_queue: None,
                descriptor_pool: None,
            };
            let (buffer, offset) = buffer_cache.obtain_cpu_buffer(
                &mut back_runtime,
                device_addr,
                bytes,
                ObtainBufferSynchronize::FullSynchronize,
                ObtainBufferOperation::DoNothing,
            );
            buffer_cache.slot_buffers[buffer].mark_usage(
                &mut back_runtime,
                u64::from(offset),
                u64::from(bytes),
            );
            let handle = buffer_cache.get_buffer(buffer).handle();
            let (slots, arena) = back_runtime.this.nx2_slots_and_arena();
            slots.snapshot(
                memory_allocator,
                arena,
                None,
                handle,
                u64::from(offset),
                count,
                slot,
                is_wide,
            );
        }
        let (commands, stamp) = self.buffer_cache_runtime.arena().close_collect();
        self.post_list_words(commands, stamp);
        true
    }

    /// Posts `Nx2NoteOwedListWord` onto `"GPURender"` (`PostedOp::ListWords`, the upstream reference
    /// `vk_rasterizer.cpp:4737-4763`) without draining.
    pub fn try_post_nx2_note_owed_list_word(&mut self, device_addr: DAddr, value: u32) -> bool {
        if !self.list_words_on_back() {
            return false;
        }
        let landed = {
            let (slots, arena) = self.buffer_cache_runtime.nx2_slots_and_arena();
            slots.land_done(arena)
        };
        if !landed.is_empty() {
            for (address, placeholder, real) in landed {
                if !land_owed_word(&self.device_memory, address, placeholder, real) {
                    continue;
                }
                if !self.try_unlend_invalidate_cached_writes(&[(address, 4)], false, false) {
                    self.drain_render_follower();
                    self.note_cpu_writes();
                    self.invalidate_inline_data(&[(address, 4)]);
                }
            }
        }
        if self.scheduler.has_pending_arena()
            && !self.render_follower.as_ref().is_some_and(|h| h.sender.pending())
        {
            self.scheduler.flush_pending_arena();
        }
        let guest_word = self.device_memory.read_u32(device_addr);
        let arena = self.take_free_arena();
        self.buffer_cache_runtime.arena().begin_collect(arena);
        let owed = {
            let (slots, arena) = self.buffer_cache_runtime.nx2_slots_and_arena();
            slots.note_owed(&self.memory_allocator, arena, None, device_addr, value, guest_word)
        };
        let (commands, stamp) = self.buffer_cache_runtime.arena().close_collect();
        if owed {
            self.device_memory.arm_read_traps(device_addr, 4);
        }
        self.post_list_words(commands, stamp);
        true
    }

    pub fn nx2_snapshot_list_words(
        &mut self,
        channel: &mut ChannelInfo<'_>,
        device_addr: DAddr,
        count: u32,
        slot: u32,
    ) {
        // The words as GPU work sent before the list left them: the buffer cache's, its CPU writes
        // applied (as a dispatch reading them finds them).
        self.flush_caching(channel);
        let bytes = count * 4;
        let (buffer, offset) = buffers!(
            self,
            obtain_cpu_buffer(
                device_addr,
                bytes,
                ObtainBufferSynchronize::FullSynchronize,
                ObtainBufferOperation::DoNothing,
            )
        );
        // As obtain_indirect_buffer: a later upload of the words must not be reordered ahead of the
        // copy.
        self.buffer_cache.slot_buffers[buffer].mark_usage(
            &mut buffer_runtime!(self),
            u64::from(offset),
            u64::from(bytes),
        );
        let handle = self.buffer_cache.get_buffer(buffer).handle();
        let is_wide = self.takes_wide_grids();
        let (slots, arena) = self.buffer_cache_runtime.nx2_slots_and_arena();
        slots.snapshot(
            &self.memory_allocator,
            arena,
            Some(&mut self.scheduler),
            handle,
            u64::from(offset),
            count,
            slot,
            is_wide,
        );
    }

    pub fn nx2_note_owed_list_word(&mut self, device_addr: DAddr, value: u32) {
        let landed = {
            let (slots, arena) = self.buffer_cache_runtime.nx2_slots_and_arena();
            slots.land_done(arena)
        };
        for (address, value, real) in landed {
            self.nx2_land_owed_word(address, value, real);
        }
        let guest_word = self.device_memory.read_u32(device_addr);
        let owed = {
            let (slots, arena) = self.buffer_cache_runtime.nx2_slots_and_arena();
            slots.note_owed(
                &self.memory_allocator,
                arena,
                Some(&mut self.scheduler),
                device_addr,
                value,
                guest_word,
            )
        };
        if owed {
            // A guest CPU read of the word before it lands takes the trap, and get_flush_area lands it.
            self.device_memory.arm_read_traps(device_addr, 4);
        }
    }

    /// Writes one GPU-written list word into guest memory if its placeholder is still there, and
    /// tells the caches (the slots' land callback).
    fn nx2_land_owed_word(&mut self, device_addr: DAddr, value: u32, real: u32) -> bool {
        static SAID: AtomicBool = AtomicBool::new(false);
        if placeholder_word(value) == 0
            && real > 0xffff
            && !self.takes_wide_grids()
            && !SAID.swap(true, Ordering::Relaxed)
        {
            log_warning!("A launch of {real} groups from a list: the device made fewer");
        }
        if !land_owed_word(&self.device_memory, device_addr, value, real) {
            return false;
        }
        // The caches learn of it as of the inline upload that wrote the placeholder.
        self.invalidate_inline_data(&[(device_addr, 4)]);
        true
    }

    /// `Nx2ListSlots::LandRange` with that callback.
    fn nx2_land_range(&mut self, addr: DAddr, size: u64, reader: OwedReader) {
        let (slots, arena) = self.buffer_cache_runtime.nx2_slots_and_arena();
        let landed = slots.land_range(
            arena,
            &mut self.scheduler,
            &mut self.state_tracker,
            addr,
            size,
            reader,
        );
        for (address, value, real) in landed {
            self.nx2_land_owed_word(address, value, real);
        }
    }

    pub fn nx2_note_inline_qmd_grid(&mut self, device_addr: DAddr, x: u32, y: u32, z: u32) {
        self.buffer_cache_runtime.nx2_slots().note_inline_qmd_grid(device_addr, x, y, z);
    }

    pub fn nx2_read_list_slots(&mut self, slots: &[u32], words: &mut [u32]) {
        self.buffer_cache_runtime.nx2_slots().read(
            &self.memory_allocator,
            &mut self.scheduler,
            &mut self.state_tracker,
            slots,
            words,
        );
    }

    pub fn flush_gpu_written_command_list_pages(&mut self, pages: &[DAddr]) {
        self.invalidate_gpu_cache();
        buffers!(self, nx2_flush_list_pages(pages));
    }
}

/// Guest memory: what is flushed and invalidated.
impl RasterizerVulkan {
    /// Answers `MustFlushRegion` on `GPUBack` without draining `"GPURender"` whenever the buffer
    /// cache decides it or no unplayed packet / registered image can cover the range (`FlushesOnBack`,
    /// The upstream reference `vk_rasterizer.cpp:4985-5005`).
    pub fn try_must_flush_region_unlent(
        &mut self,
        addr: DAddr,
        size: u64,
        which: CacheType,
    ) -> Option<bool> {
        if self.render_follower.is_none() {
            return None;
        }
        if which.has(CacheType::BUFFER_CACHE) {
            if self.buffer_cache_runtime.nx2_owes(addr, size) {
                return Some(true);
            }
            if nx2_may_be_gpu_written(addr, size)
                && self.buffer_cache.is_region_gpu_modified(addr, size as usize)
            {
                return Some(true);
            }
        }
        if !which.has(CacheType::TEXTURE_CACHE)
            || (!self.render_follower_pending() && !self.texture_cache.page_filter.any(addr, size))
        {
            return Some(false);
        }
        None
    }

    /// Answers a clean `FlushRegion` on `GPUBack` without draining `"GPURender"` (`FlushesOnBack`,
    /// The upstream reference `vk_rasterizer.cpp:4801-4837`). Returns `true` when nothing needs flushing.
    pub fn try_flush_region_unlent(&mut self, addr: DAddr, size: u64, which: CacheType) -> bool {
        if addr == 0 || size == 0 {
            return true;
        }
        if self.render_follower.is_none() {
            return false;
        }
        if which.has(CacheType::TEXTURE_CACHE | CacheType::BUFFER_CACHE)
            && !self.note_cpu_writes_unlent()
        {
            return false;
        }
        if which.has(CacheType::TEXTURE_CACHE)
            && (self.render_follower_pending() || self.texture_cache.page_filter.any(addr, size))
        {
            return false;
        }
        if which.has(CacheType::BUFFER_CACHE) {
            if self.buffer_cache_runtime.nx2_owes(addr, size) {
                return false;
            }
            let begin = align_down(addr, DEVICE_PAGESIZE as usize);
            let end = align_up(addr + size, DEVICE_PAGESIZE as usize);
            if (self.buffer_cache.has_deferred_cpu_read_ranges()
                || nx2_may_be_gpu_written(begin, end - begin))
                && !self.buffer_cache.downloads_nothing(addr, size)
            {
                return false;
            }
        }
        if which.has(CacheType::QUERY_CACHE) && self.query_cache.has_pending_reports(addr, size) {
            return false;
        }
        true
    }

    pub fn flush_region(&mut self, addr: DAddr, size: u64, which: CacheType) {
        if addr == 0 || size == 0 {
            return;
        }
        if which.has(CacheType::BUFFER_CACHE) {
            // A reader that flushes first gets the GPU-written list words owed there (Nx2ListIndirect).
            self.nx2_land_range(addr, size, OwedReader::Flush);
        }
        if which.has(CacheType::TEXTURE_CACHE | CacheType::BUFFER_CACHE) {
            // CPU writes into GPU-written memory are only collected when they happen. Apply them
            // first, or the download writes the stale GPU copy over them.
            self.invalidate_gpu_cache();
        }
        if which.has(CacheType::TEXTURE_CACHE) {
            textures!(self, download_memory(addr, size));
        }
        if which.has(CacheType::BUFFER_CACHE) {
            buffers!(self, download_memory(addr, size));
        }
        if which.has(CacheType::QUERY_CACHE) {
            self.flush_queries(addr, size);
        }
    }

    /// `QueryCache::FlushRegion`, with the fences it asks to be released.
    fn flush_queries(&mut self, addr: DAddr, size: u64) {
        if queries!(self, None, flush_region(addr, size as usize)) {
            self.release_fences(true);
        }
    }

    /// Posts a buffer-only `FlushRegionForRead` onto `"GPURender"` (`vk_rasterizer.cpp:4895-4920`)
    /// so guest CPU readbacks do not park `GPUBack` on `GPURender`.
    pub fn try_post_flush_region_for_read(&mut self, addr: DAddr, size: u64) -> bool {
        if addr == 0 || size == 0 {
            return true;
        }
        if self.render_follower.is_none()
            || self.bound_channel_id < 0
            || self.buffer_cache_runtime.nx2_owes(addr, size)
            || self.texture_cache.page_filter.any(addr, size)
            || self.query_cache.page_filter.any(addr, size)
        {
            return false;
        }
        if !self.note_cpu_writes_unlent() || self.gpu.has_pending_gather() {
            return false;
        }
        let unlent = {
            let Self {
                buffer_cache, buffer_cache_runtime, memory_allocator, unlend_capture, ..
            } = self;
            let mut back_runtime = vk_buffer_cache::Runtime {
                this: buffer_cache_runtime,
                memory_allocator,
                scheduler: None,
                state_tracker: None,
                staging_pool: None,
                guest_descriptor_queue: unlend_capture,
                compute_pass_descriptor_queue: None,
                descriptor_pool: None,
            };
            buffer_cache.prepare_unlent_read_download(&mut back_runtime, addr, size)
        };
        if !unlent.copies.is_empty() {
            if !self.render_flush_active.load(Ordering::Relaxed) {
                self.render_flush_active.store(true, Ordering::Release);
            }
            self.unlend_sequence += 1;
            let seq = self.unlend_sequence;
            let host = self.render_follower.as_mut().expect("render_follower checked");
            let mut read = Some(PostedReadDownload { addr, size, download: unlent });
            host.sender.emplace(seq, |slot| {
                slot.kind = RenderPacketKind::UnlentReadDownload;
                slot.unlent_read_download = read.take();
            });
            return true;
        }
        !self.render_follower_pending()
    }

    pub fn flush_region_for_read(&mut self, addr: DAddr, size: u64) {
        if addr == 0 || size == 0 {
            return;
        }
        // As flush_region, but the buffer cache doesn't wait for the host GPU here (Scheduler::finish):
        // the reading thread does, in finish_read. GPU-written list words owed
        // there land at once (Nx2ListIndirect, get_flush_area), which waits here.
        self.nx2_land_range(addr, size, OwedReader::CpuRead);
        self.invalidate_gpu_cache();
        textures!(self, download_memory(addr, size));
        buffers!(self, download_memory_for_read(addr, size));
        self.flush_queries(addr, size);
    }

    /// What [`Self::finish_read`] of the range would wait for, submitted. The caller can wait for it without the renderer.
    pub fn submit_read(&mut self, addr: DAddr, size: u64) -> Option<u64> {
        let tick = buffers!(self, read_download_tick(addr, size))?;
        if !self.scheduler.is_submitted(tick) {
            if nx2_gpu::perf_counters::enabled() {
                nx2_gpu::perf_counters::WAITS.read_back_unsub.inc();
            }
            self.scheduler.flush(&mut self.state_tracker);
        }
        Some(tick)
    }

    /// The rest of [`Self::finish_read`], for the reads up to `tick`, which the card has done.
    pub fn land_reads(&mut self, tick: u64) {
        buffers!(self, write_read_downloads(tick));
    }

    /// Lands completed read downloads up to `tick` without draining `GPURender` unless a download
    /// would overwrite a page currently referenced by an in-flight zero-copy deferred direct read.
    pub fn land_reads_unlent(&mut self, tick: u64) {
        if self.render_follower.is_some() && self.render_flush_active.load(Ordering::Relaxed) {
            if self.buffer_cache.read_downloads_overlap_deferred_direct(tick) {
                self.drain_render_follower();
                self.land_reads(tick);
                return;
            }
            let Self {
                buffer_cache, buffer_cache_runtime, memory_allocator, unlend_capture, ..
            } = self;
            let mut back_runtime = vk_buffer_cache::Runtime {
                this: buffer_cache_runtime,
                memory_allocator,
                scheduler: None,
                state_tracker: None,
                staging_pool: None,
                guest_descriptor_queue: unlend_capture,
                compute_pass_descriptor_queue: None,
                descriptor_pool: None,
            };
            buffer_cache.write_read_downloads(&mut back_runtime, tick);
            return;
        }
        self.land_reads(tick);
    }

    pub fn finish_read(&mut self, addr: DAddr, size: u64) {
        buffers!(self, finish_read_downloads(addr, size));
    }

    /// Fast unlent `finish_read`: skips draining `"GPURender"` when no read download overlaps
    /// `[addr, addr + size)` or when every overlapping download already has a submitted/completed
    /// GPU tick that does not overlap in-flight zero-copy deferred direct reads.
    /// Returns `Some(None)` if handled completely, `Some(Some(tick))` if the caller should wait
    /// on `tick` outside the lock and call `land_reads_unlent(tick)`, or `None` if a drained
    /// `finish_read` is required.
    #[must_use]
    pub fn try_finish_read_unlent(&mut self, addr: DAddr, size: u64) -> Option<Option<u64>> {
        let maybe_tick = self.buffer_cache.try_unlent_finish_read_tick(addr, size)?;
        let Some(tick) = maybe_tick else {
            return Some(None);
        };
        let master = Arc::clone(self.scheduler.get_master_semaphore());
        if master.is_free(tick) || {
            master.refresh();
            master.is_free(tick)
        } {
            if !self.buffer_cache.read_downloads_overlap_deferred_direct(tick) {
                self.land_reads_unlent(tick);
                return Some(None);
            }
            return None;
        }
        if self.scheduler.is_submitted(tick)
            && !self.buffer_cache.read_downloads_overlap_deferred_direct(tick)
        {
            return Some(Some(tick));
        }
        None
    }

    /// Notes in the buffer cache a query report the host GPU still has to finish, unless its page
    /// is one the guest never read back; returns whether it did. finish_report ends it.
    pub fn note_report_pending(&mut self, addr: DAddr, size: u64) -> bool {
        // A report per draw (Ocarina of Time's occlusion counts), rarely on a page the guest reads
        // back.
        if !self.buffer_cache.may_be_read_back_page(addr) {
            return false;
        }
        self.buffer_cache.note_report_pending(addr, size)
    }

    pub fn finish_report(&mut self, addr: DAddr, size: u64) {
        self.buffer_cache.finish_report(addr, size);
    }

    pub fn must_flush_region(&mut self, addr: DAddr, size: u64, which: CacheType) -> bool {
        // GPU-written list words owed there land in guest memory at the flush (Nx2ListIndirect).
        if which.has(CacheType::BUFFER_CACHE) && self.buffer_cache_runtime.nx2_owes(addr, size) {
            return true;
        }
        if which.has(CacheType::BUFFER_CACHE)
            && nx2_may_be_gpu_written(addr, size)
            && self.buffer_cache.is_region_gpu_modified(addr, size as usize)
        {
            return true;
        }
        if which.has(CacheType::TEXTURE_CACHE) {
            return self.texture_cache.is_region_gpu_modified(addr, size);
        }
        false
    }

    pub fn has_pending_queries(&mut self, addr: DAddr, size: u64) -> bool {
        self.query_cache.is_region_gpu_modified(&mut self.query_cache_runtime, addr, size as usize)
    }

    pub fn holds_queries(&mut self, addr: DAddr, size: u64) -> bool {
        self.query_cache.holds_queries(addr, size as usize)
    }

    pub fn may_hold_images_or_reports(&mut self, addr: DAddr, size: u64) -> bool {
        self.texture_cache.page_filter.any(addr, size)
            || self.query_cache.holds_queries(addr, size as usize)
    }

    /// Fast unlent `Reader::read_back` check for a single device-address page: handles clean
    /// buffer pages, already-completed buffer read downloads, and already-submitted in-flight
    /// buffer read downloads without draining `GPURender`.
    /// Returns `Some(None)` if the page is already clean/landed, `Some(Some(tick))` if the caller
    /// only needs to wait on `tick` and call `land_reads_unlent(tick)`, or `None` if a full
    /// drained `get_flush_area` pass is required.
    #[must_use]
    pub fn try_read_back_unlent(&mut self, addr: DAddr, size: u64) -> Option<Option<u64>> {
        let start = align_down(addr, DEVICE_PAGESIZE as usize);
        let end = align_up(addr + size, DEVICE_PAGESIZE as usize);
        let len = end - start;
        if self.buffer_cache_runtime.nx2_owes(start, len) {
            if nx2_gpu::perf_counters::enabled() {
                nx2_gpu::perf_counters::WAITS.rb_miss_owes.inc();
            }
            return None;
        }
        if self.texture_cache.gpu_modified_page_filter.any(addr, size)
            || self.texture_cache.async_overlap_page_filter.any(addr, size)
        {
            if nx2_gpu::perf_counters::enabled() {
                nx2_gpu::perf_counters::WAITS.rb_miss_tex.inc();
            }
            return None;
        }
        if !self.buffer_cache.flushes_on_cpu_read() || !nx2_may_be_gpu_written(addr, size) {
            return Some(None);
        }
        if !self.note_cpu_writes_unlent() {
            if nx2_gpu::perf_counters::enabled() {
                nx2_gpu::perf_counters::WAITS.rb_miss_cpuw.inc();
            }
            return None;
        }
        if !self.buffer_cache.is_region_gpu_modified(start, len as usize)
            && !self.buffer_cache.has_pending_read_downloads_in(start, len)
        {
            self.buffer_cache.forget_read_traps(start, len);
            return Some(None);
        }
        let Some(tick) = self.buffer_cache.try_unlent_in_flight_read_tick(start, len) else {
            if nx2_gpu::perf_counters::enabled() {
                nx2_gpu::perf_counters::WAITS.rb_miss_infl.inc();
            }
            return None;
        };
        let master = Arc::clone(self.scheduler.get_master_semaphore());
        if master.is_free(tick) || {
            master.refresh();
            master.is_free(tick)
        } {
            if !self.buffer_cache.read_downloads_overlap_deferred_direct(tick) {
                self.land_reads_unlent(tick);
                if !self.buffer_cache.is_region_gpu_modified(start, len as usize)
                    && !self.buffer_cache.has_pending_read_downloads_in(start, len)
                {
                    self.buffer_cache.forget_read_traps(start, len);
                    self.buffer_cache.note_read_back_range(start, end, true);
                    return Some(None);
                }
            }
            if nx2_gpu::perf_counters::enabled() {
                nx2_gpu::perf_counters::WAITS.rb_miss_unsub.inc();
            }
            return None;
        }
        if self.scheduler.is_submitted(tick) {
            self.buffer_cache.forget_read_traps(start, len);
            self.buffer_cache.note_read_back_range(start, end, true);
            return Some(Some(tick));
        }
        if nx2_gpu::perf_counters::enabled() {
            nx2_gpu::perf_counters::WAITS.rb_miss_unsub.inc();
        }
        None
    }

    pub fn get_flush_area(&mut self, addr: DAddr, size: u64) -> RasterizerDownloadArea {
        // Pages no image was ever registered on, and Switch 2 pages the GPU never wrote,
        // get the clean area the caches would return without a look into them.
        let start_address = align_down(addr, DEVICE_PAGESIZE as usize);
        let end_address = align_up(addr + size, DEVICE_PAGESIZE as usize);
        // GPU-written list words owed on these pages land in guest memory first (flush_region_for_read):
        // the core keeps the area it gets, so later reads in it would not ask again.
        let owed_size = end_address - start_address;
        if self.buffer_cache_runtime.nx2_owes(start_address, owed_size) {
            if self.texture_cache.page_filter.any(start_address, owed_size) {
                self.texture_cache.forget_read_traps(start_address, owed_size);
            }
            self.buffer_cache.forget_read_traps(start_address, owed_size);
            return RasterizerDownloadArea {
                start_address,
                end_address,
                preemtive: false,
                in_flight: false,
            };
        }
        let texture_area = if self.texture_cache.page_filter.any(addr, size) {
            self.texture_cache.get_flush_area(addr, size)
        } else {
            None
        };
        if let Some(area) = texture_area {
            // The core disarmed the read's pages before asking, and skips later reads in this area,
            // even through another device alias of those pages. The buffer cache arms only pages it
            // doesn't count as armed, so it must forget the whole area.
            self.buffer_cache
                .forget_read_traps(area.start_address, area.end_address - area.start_address);
            return area;
        }
        if self.buffer_cache.flushes_on_cpu_read()
            && nx2_may_be_gpu_written(addr, size)
            && let Some(area) = buffers!(self, get_flush_area(addr, size))
        {
            return area;
        }
        RasterizerDownloadArea { start_address, end_address, preemtive: true, in_flight: false }
    }

    pub fn prepare_region_write(&mut self, addr: DAddr, size: u64, which: CacheType) {
        if addr == 0 || size == 0 || !which.has(CacheType::BUFFER_CACHE) {
            return;
        }
        // MemoryManager landed the read downloads here just before (finish_read) and writes guest memory
        // next.
        self.buffer_cache.clear_replaced_download(addr, size);
    }

    pub fn invalidate_region(&mut self, addr: DAddr, size: u64, which: CacheType) {
        if addr == 0 || size == 0 {
            return;
        }
        if which.has(CacheType::TEXTURE_CACHE) {
            textures!(self, write_memory(addr, size));
        }
        if which.has(CacheType::BUFFER_CACHE) {
            // Engine/host backing writes never fault through fastmem; keep tracked pages tracked.
            buffers!(self, write_memory(addr, size, true, true, false));
        }
        if which.has(CacheType::QUERY_CACHE) {
            self.query_cache.invalidate_region(&mut self.query_cache_runtime, addr, size as usize);
        }
        if which.has(CacheType::SHADER_CACHE) {
            self.pipeline_cache.invalidate_region(addr, size as usize);
        }
    }

    pub fn inner_invalidation(&mut self, sequences: &[(DAddr, usize)]) {
        self.invalidate_cached_writes(sequences, false, true);
    }

    pub fn invalidate_inline_data(&mut self, sequences: &[(DAddr, usize)]) {
        self.invalidate_cached_writes(sequences, false, false);
    }

    pub fn invalidate_constant_buffer_data(&mut self, sequences: &[(DAddr, usize)]) {
        self.invalidate_cached_writes(sequences, true, true);
    }

    fn invalidate_cached_writes(
        &mut self,
        sequences: &[(DAddr, usize)],
        constant_buffer_data: bool,
        allow_skip: bool,
    ) {
        // The GPU's own cached writes (constant buffer data, every draw): most land where no image,
        // query or shader was ever registered, which page_filter tells without a look into the caches.
        let any = |filter: &PageFilter| {
            sequences.iter().any(|&(addr, size)| filter.any(addr, size as u64))
        };
        // Even with skip_cpu_inner_invalidation: engines writing images in software (DMA pitch to
        // block linear copies of decoded video frames) reach the texture cache only through here.
        if any(&self.texture_cache.page_filter) {
            for &(addr, size) in sequences {
                textures!(self, write_memory(addr, size as u64));
            }
        }
        if allow_skip && SKIP_CPU_INNER_INVALIDATION {
            return;
        }
        // Constant buffer data only streamed uniform buffers read needs no buffer cache work: those
        // pages stay CPU-modified, and uniform keeps learn of the write from the draw's fast draw
        // delta (BufferCache::constant_data_reaches_buffers).
        let mut applied: Vec<(DAddr, usize)> = Vec::new();
        for &(addr, size) in sequences {
            if !constant_buffer_data
                || buffers!(self, constant_data_reaches_buffers(addr, size as u64))
            {
                applied.push((addr, size));
            }
        }
        if !applied.is_empty() {
            // As on_cache_invalidations: out of the GPU-written ranges first.
            self.buffer_cache.claim_cpu_writes(&applied);
            for &(addr, size) in &applied {
                buffers!(self, write_memory(addr, size as u64, true, true, false));
            }
        }
        if any(&self.query_cache.page_filter) {
            for &(addr, size) in sequences {
                self.query_cache.invalidate_region(&mut self.query_cache_runtime, addr, size);
            }
        }
        if any(&self.pipeline_cache.page_filter) {
            self.pipeline_cache.invalidate_regions(sequences);
        }
    }

    /// The writes of the guest's cores to pages the caches hold: what each write trap does in C++, before the command that
    /// may read them.
    pub fn note_cpu_writes(&mut self) {
        if !self.landed_words.texture_cache.is_empty()
            || !self.landed_words.pipeline_cache.is_empty()
        {
            self.note_landed_words();
        }
        let mut pages = Vec::new();
        while let Some(range) = self.gpu.next_written(&self.device_memory) {
            let collect = self.on_cpu_write(range.0, range.1);
            self.gpu.noted_written(range, collect);
            pages.push(range.0);
        }
        if !pages.is_empty() {
            self.device_memory.watch_cached(&pages);
        }
    }

    /// The rest of `invalidate_inline_data` for the words that `CachesFlush::land_owed_words` landed.
    fn note_landed_words(&mut self) {
        for (addr, size) in std::mem::take(&mut self.landed_words.texture_cache) {
            if self.texture_cache.page_filter.any(addr, size as u64) {
                textures!(self, write_memory(addr, size as u64));
            }
        }
        let words = std::mem::take(&mut self.landed_words.pipeline_cache);
        let page_filter = &self.pipeline_cache.page_filter;
        if words.iter().any(|&(addr, size)| page_filter.any(addr, size as u64)) {
            self.pipeline_cache.invalidate_regions(&words);
        }
    }

    pub fn on_cpu_write(&mut self, addr: DAddr, size: u64) -> bool {
        debug_assert!(addr != 0 || size != 0);
        if buffers!(self, on_cpu_write(addr, size)) {
            return true;
        }
        // Pages no image was ever registered on hold no image or stale page to update, as in
        // get_flush_area.
        if self.texture_cache.page_filter.any(addr, size) {
            textures!(self, write_memory(addr, size));
        }
        self.pipeline_cache.invalidate_region(addr, size as usize);
        false
    }

    pub fn on_cache_invalidations(&mut self, ranges: &[(DAddr, u64)]) {
        let valid = |range: &&(DAddr, u64)| range.0 != 0 && range.1 != 0;
        for &(addr, size) in ranges.iter().filter(valid) {
            textures!(self, write_memory(addr, size));
        }
        // Out of the GPU-written ranges first: applying one write downloads the GPU's bytes
        // elsewhere on its pages (write_memory), which would write over the next collected write.
        let claimed: Vec<(DAddr, usize)> =
            ranges.iter().map(|&(addr, size)| (addr, size as usize)).collect();
        self.buffer_cache.claim_cpu_writes(&claimed);
        for &(addr, size) in ranges.iter().filter(valid) {
            // Collected HLE/host writes never faulted fastmem; keep tracked pages tracked.
            buffers!(self, write_memory(addr, size, true, true, true));
        }
        for &(addr, size) in ranges.iter().filter(valid) {
            self.pipeline_cache.invalidate_region(addr, size as usize);
        }
    }

    pub fn on_cache_invalidation(&mut self, addr: DAddr, size: u64) {
        if addr == 0 || size == 0 {
            return;
        }
        textures!(self, write_memory(addr, size));
        buffers!(self, write_memory(addr, size, true, false, false));
        self.pipeline_cache.invalidate_region(addr, size as usize);
    }

    pub fn try_cache_invalidation(&mut self, addr: DAddr, size: u64) -> bool {
        if addr == 0 || size == 0 {
            return true;
        }
        // write_memory downloads GPU-written bytes elsewhere on the written pages, which only the
        // GPU thread may do: leave those pages to the fallback.
        let page_begin = align_down(addr, DEVICE_PAGESIZE as usize);
        let page_end = align_up(addr + size, DEVICE_PAGESIZE as usize);
        if self.buffer_cache.is_region_gpu_modified(page_begin, (page_end - page_begin) as usize) {
            return false;
        }
        textures!(self, write_memory(addr, size));
        buffers!(self, write_memory(addr, size, true, false, false));
        self.pipeline_cache.invalidate_region(addr, size as usize);
        true
    }

    /// With `GPU::InvalidateGPUCache` and `ApplyCollectedWrites`, which it calls.
    pub fn invalidate_gpu_cache(&mut self) {
        if self.posted_fence_playing {
            return;
        }
        self.note_cpu_writes();
        let writes = self.gpu.gather();
        if writes.is_empty() {
            return;
        }
        // Gathered writes stay pending (for_each_pending_cpu_write) until they are applied: a
        // download written to guest memory meanwhile would
        // otherwise write the GPU's older bytes over them.
        self.on_cache_invalidations(&writes);
        self.gpu.applied(&writes);
    }

    pub fn unmap_memory(&mut self, addr: DAddr, size: u64) {
        textures!(self, unmap_memory(addr, size));
        buffers!(self, write_memory(addr, size, false, false, false));
        self.pipeline_cache.on_cache_invalidation(addr, size as usize);
    }

    pub fn modify_gpu_memory(&mut self, as_id: usize, addr: GPUVAddr, size: u64) {
        textures!(self, unmap_gpu_memory(as_id, addr, size as usize));
        self.buffer_cache.unmap_gpu_memory(as_id, addr, size as usize);
    }
}

/// `Settings::values.skip_cpu_inner_invalidation` without `keep_cpu_inner_invalidation`, at its default.
const SKIP_CPU_INNER_INVALIDATION: bool = false;

/// Fences and barriers.
impl RasterizerVulkan {
    pub fn signal_fence(&mut self, func: Operation) {
        nx2_fast_draw::note_sync();
        FenceManager::signal_fence(self, func);
    }

    pub fn sync_operation(&mut self, func: Operation) {
        nx2_fast_draw::note_sync();
        self.fence_manager.sync_operation(func);
    }

    /// `func` is what `SignalSyncPoint` does with its syncpoint once the fence has passed: the syncpoints are the front's.
    pub fn signal_sync_point(&mut self, func: Operation) {
        nx2_fast_draw::note_sync();
        FenceManager::signal_fence(self, func);
    }

    pub fn signal_reference(&mut self) {
        nx2_fast_draw::note_sync();
        FenceManager::signal_reference(self);
    }

    pub fn release_fences(&mut self, force: bool) {
        FenceManager::wait_pending_fences(self, force);
    }

    pub fn kick_pending_fences(&mut self) {
        FenceManager::kick_pending_fences(self);
    }

    pub const fn set_split_active(&mut self, active: bool) {
        self.scheduler.set_split_active(active);
    }

    pub fn flush_deferred(&mut self) {
        self.scheduler.flush_deferred(&mut self.state_tracker);
    }

    pub fn flush_deferred_if_due(&mut self) {
        self.scheduler.flush_deferred_if_due(&mut self.state_tracker);
    }

    pub fn flush_query_results(&mut self, addr: DAddr, size: u64) {
        if addr == 0 || size == 0 {
            return;
        }
        // Harvest already-completed GPU fences before checking/flushing queries so landed reports
        // avoid breaking an active render pass when possible, while always letting
        // `semi_flush_region` flush any `IS_FINAL_VALUE_SYNCED` query in the range.
        FenceManager::wait_pending_fences(self, false);
        if !queries!(self, None, semi_flush_region(addr, size as usize)) {
            return;
        }
        // C++ waits for an operation queued behind the pending report writes, which the fencing thread runs. That thread
        // needs the rasterizer that this one holds, so the fences up to it are waited for and run here.
        let t_wait = nx2_gpu::perf_counters::enabled().then(std::time::Instant::now);
        self.fence_manager.sync_operation(Operation::Noop);
        FenceManager::signal_fence(self, Operation::Noop);
        self.scheduler.flush_deferred(&mut self.state_tracker);
        FenceManager::wait_pending_fences(self, true);
        if let Some(t) = t_wait {
            nx2_gpu::perf_counters::WAITS.query_flush_calls.inc();
            nx2_gpu::perf_counters::WAITS.query_flush_wait_us.add(t.elapsed().as_micros() as u64);
        }
    }

    pub fn flush_and_invalidate_region(&mut self, addr: DAddr, size: u64, which: CacheType) {
        self.flush_region(addr, size, which);
        self.invalidate_region(addr, size, which);
    }

    pub fn wait_for_idle(&mut self) {
        // Everything but wait pixel operations. This intentionally includes FRAGMENT_SHADER_BIT because
        // fragment shaders can still write storage buffers.
        let mut flags = vk::PipelineStageFlags::DRAW_INDIRECT
            | vk::PipelineStageFlags::VERTEX_INPUT
            | vk::PipelineStageFlags::VERTEX_SHADER
            | vk::PipelineStageFlags::TESSELLATION_CONTROL_SHADER
            | vk::PipelineStageFlags::TESSELLATION_EVALUATION_SHADER
            | vk::PipelineStageFlags::GEOMETRY_SHADER
            | vk::PipelineStageFlags::FRAGMENT_SHADER
            | vk::PipelineStageFlags::COMPUTE_SHADER
            | vk::PipelineStageFlags::TRANSFER;
        if self.device.is_ext_transform_feedback_supported() {
            flags |= vk::PipelineStageFlags::TRANSFORM_FEEDBACK_EXT;
        }

        static DEFER_CLEAN_WFI: LazyLock<bool> =
            LazyLock::new(|| std::env::var_os("NX2EMU_DEFER_WFI").is_none_or(|value| value != "0"));

        let molten_defer = self.device.is_molten_vk() && self.scheduler.is_render_pass_active();
        let synced_queries = if self.posted_fence_playing {
            queries_render!(self, None, notify_wfi(!molten_defer))
        } else {
            queries!(self, None, notify_wfi(!molten_defer))
        };

        // Inside an active render pass with no storage/XFB writes and no synced queries, only the
        // pass's color/depth attachments were written. Deferring via fragment_barrier keeps the pass
        // open unless a subsequent draw samples an active render target; end_render_pass emits full
        // image barriers when the pass closes.
        let clean_rp_defer = *DEFER_CLEAN_WFI
            && !synced_queries
            && self.scheduler.is_render_pass_active()
            && !self.scheduler.render_pass_has_stores()
            && !self.scheduler.render_pass_used_xfb();

        if molten_defer || clean_rp_defer {
            self.scheduler.defer_fragment_barrier();
            FenceManager::signal_ordering(self);
            return;
        }
        let dst_stage = if synced_queries {
            vk::PipelineStageFlags::ALL_COMMANDS | vk::PipelineStageFlags::HOST
        } else {
            vk::PipelineStageFlags::ALL_COMMANDS
        };
        self.scheduler.request_outside_render_pass_operation_context();
        self.scheduler.record(move |cmdbuf| {
            // Later work waits for the earlier work and sees its writes.
            let wfi_barrier = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
                .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE);
            cmdbuf.pipeline_barrier_memory(
                flags,
                dst_stage,
                vk::DependencyFlags::empty(),
                &wfi_barrier,
            );
        });
        FenceManager::signal_ordering(self);
    }

    pub fn fragment_barrier(&mut self) {
        // The next draw breaks the render pass only if it reads what this one wrote.
        self.scheduler.defer_fragment_barrier();
    }

    /// Empty in C++ as well.
    pub fn tiled_cache_barrier(&mut self) {}

    pub fn flush_commands(&mut self) {
        if self.draw_counter == 0 && !self.pending_native_work {
            return;
        }
        self.draw_counter = 0;
        self.pending_native_work = false;
        // A fence with a download is submitted by InnerFence::queue, and signal_fence then comes here
        // with nothing recorded since.
        if !self.scheduler.recorded_since_submit() {
            Scheduler::count_skipped_flush();
            return;
        }
        // Fences with downloads or queries come here right after queueing. Batched like the fences
        // themselves.
        if !self.scheduler.defer_flush() {
            self.scheduler.flush(&mut self.state_tracker);
        }
    }

    fn trace_render_state(
        &mut self,
        maxwell3d: &Maxwell3D,
        is_indexed: bool,
        outcome: &str,
        framebuffer: Option<(vk::Extent2D, u32)>,
    ) {
        if !render_trace::sample_frame(self.render_trace_frame) {
            return;
        }
        let draws = self.render_trace_draws;
        self.render_trace_draws += 1;
        if draws >= 2048 {
            if self.render_trace_draws == 2049 {
                log_info!(
                    "Render trace frame={} truncated after 2048 draws",
                    self.render_trace_frame
                );
            }
            return;
        }
        let regs = &*maxwell3d.regs;
        let draw = &maxwell3d.draw_manager.draw_state;
        let mut shaders = [0_u64; 6];
        let mut stages = 0_u32;
        for (stage, shader) in shaders.iter_mut().enumerate() {
            let reserved = &regs.pipelines[stage].reserved;
            *shader = (u64::from(reserved[0] & 0xff) << 32) | u64::from(reserved[1]);
            stages |= u32::from(maxwell3d.regs.is_shader_config_enabled(stage)) << stage;
        }
        let (extent, layers) = framebuffer.unwrap_or_default();
        log_info!(
            "Render trace frame={} draw={} outcome={} indexed={} stages={:#x} shaders={:x?} \
             guest_count={} guest_instances={} framebuffer={}x{} layers={}",
            self.render_trace_frame,
            self.render_trace_draws,
            outcome,
            is_indexed,
            stages,
            shaders,
            if is_indexed { draw.index_buffer.count } else { draw.vertex_buffer.count },
            draw.instance_count,
            extent.width,
            extent.height,
            layers
        );
        log_info!(
            "Render trace targets: color={:#x} {}x{} layers={} format={:#x} depth={:#x} {}x{} \
             layers={} format={:#x} enabled={} clip={}x{}",
            regs.rt[0].address(),
            regs.rt[0].width,
            regs.rt[0].height,
            regs.rt[0].depth(),
            regs.rt[0].format.0,
            regs.zeta.address(),
            regs.zeta_size.width,
            regs.zeta_size.height,
            regs.zeta_size.depth(),
            regs.zeta.format.0,
            regs.zeta_enable,
            regs.surface_clip.width(),
            regs.surface_clip.height()
        );
        let viewport = &regs.viewport_transform[0];
        let scissor = &regs.scissor_test[0];
        log_info!(
            "Render trace tests: raster={} depth_test={} depth_write={} depth_func={} cull={} \
             face={} alpha={} func={} ref={} color_mask={:#x} viewport_scale=({},{},{}) \
             translate=({},{},{}) scissor={} {}..{} {}..{}",
            regs.rasterize_enable,
            regs.depth_test_enable,
            regs.depth_write_enabled,
            regs.depth_test_func.0,
            regs.gl_cull_test_enabled,
            regs.gl_cull_face.0,
            regs.alpha_test_enabled,
            regs.alpha_test_func.0,
            regs.alpha_test_ref,
            regs.color_mask[0].raw,
            viewport.scale_x,
            viewport.scale_y,
            viewport.scale_z,
            viewport.translate_x,
            viewport.translate_y,
            viewport.translate_z,
            scissor.enable,
            scissor.min_x(),
            scissor.max_x(),
            scissor.min_y(),
            scissor.max_y()
        );
        for (binding, stream) in regs.vertex_streams.iter().enumerate() {
            if stream.is_enabled() {
                log_info!(
                    "Render trace vertex: binding={} address={:#x} limit={:#x} stride={} \
                     frequency={} repacked={}",
                    binding,
                    stream.address(),
                    regs.vertex_stream_limits[binding].address(),
                    stream.stride(),
                    stream.frequency,
                    self.buffer_cache_runtime.is_vertex_repacked(binding as u32)
                );
            }
        }
        if is_indexed {
            log_info!(
                "Render trace index: address={:#x} limit={:#x} format={} first={}",
                regs.index_buffer.start_address(),
                regs.index_buffer.end_address(),
                regs.index_buffer.format.0,
                draw.index_buffer.first
            );
        }
        log_info!(
            "Render trace condition: address={:#x} mode={} override={}",
            regs.render_enable.address(),
            regs.render_enable.mode.0,
            regs.render_enable_override.0
        );
    }

    /// Logs, with NX2EMU_PENDING_WRITE_TRACE set, the draw or dispatch's buffers that overlap CPU
    /// writes still held back.
    fn trace_pending_cpu_writes(&self, compute: bool, shader_hashes: &[u64]) {
        // Guest CPU writes into GPU-written buffer memory are collected, and applied to the host
        // buffers only at the next fence or cache invalidation. A hit here reads the older bytes.
        static ENABLED: LazyLock<bool> =
            LazyLock::new(|| std::env::var_os("NX2EMU_PENDING_WRITE_TRACE").is_some());
        if !*ENABLED {
            return;
        }
        const MAX_LINES: u64 = 100_000;
        static LINES: AtomicU64 = AtomicU64::new(0);
        self.buffer_cache.for_each_bound_buffer(
            compute,
            |stage: u32, storage, index, written, binding: &Binding, bound_size, _, _| {
                if LINES.load(Ordering::Relaxed) > MAX_LINES
                    || !self.gpu.has_pending_cpu_writes(
                        &self.device_memory,
                        binding.device_addr,
                        u64::from(bound_size),
                    )
                {
                    return;
                }
                if LINES.fetch_add(1, Ordering::Relaxed) + 1 > MAX_LINES {
                    log_info!("Pending write trace stopped after {} lines", MAX_LINES);
                    return;
                }
                let program = if compute { 0 } else { stage as usize + 1 };
                log_info!(
                    "Pending CPU write frame={} {} shader={:016x} stage={} {}[{}]{} addr={:#x} \
                     device={:#x} size={:#x}",
                    self.render_trace_frame,
                    if compute { "dispatch" } else { "draw" },
                    shader_hashes.get(program).copied().unwrap_or(0),
                    stage,
                    if storage { "ssbo" } else { "cbuf" },
                    index,
                    if written { " written" } else { "" },
                    binding.gpu_addr,
                    binding.device_addr,
                    bound_size
                );
            },
        );
    }
}

/// NX2EMU_INLINE_DEFER=0: invalidate every cache at once (for comparisons).
fn inline_defers() -> bool {
    static DEFER: LazyLock<bool> =
        LazyLock::new(|| env_first("NX2EMU_INLINE_DEFER").is_none_or(|first| first != b'0'));
    *DEFER
}

/// `FramebufferTextureInfo` (`vk_blit_screen.h`)
#[derive(Clone, Copy, Debug, Default)]
pub struct FramebufferTextureInfo {
    pub image: vk::Image,
    pub image_view: vk::ImageView,
    pub width: u32,
    pub height: u32,
    pub scaled_width: u32,
    pub scaled_height: u32,
}

/// Frames, and what the engines ask the renderer to do in place of guest memory.
impl RasterizerVulkan {
    fn tick_frame_render(&mut self) {
        self.render_trace_frame += 1;
        self.render_trace_draws = 0;
        self.render_trace_clears = 0;
        if crate::query_cache::frame_trace::enabled() {
            let now = Instant::now();
            self.trace_window_frames += 1;
            if self.trace_sample_frame {
                log_info!(
                    "Frame trace draws through_frame={} frames={} attempts={} skipped={} zero_direct={} \
                     attempts_per_frame={:.1} zero_direct_per_frame={:.1} (totals since previous \
                     line)",
                    self.trace_frame,
                    self.trace_window_frames,
                    self.trace_draws,
                    self.trace_skipped,
                    self.trace_zero_direct,
                    self.trace_draws as f64 / self.trace_window_frames as f64,
                    self.trace_zero_direct as f64 / self.trace_window_frames as f64
                );
                self.trace_draws = 0;
                self.trace_skipped = 0;
                self.trace_zero_direct = 0;
                self.trace_window_frames = 0;
                self.trace_failure_details = 0;
                self.trace_rate.next = Some(now + Duration::from_secs(1));
            }
            self.trace_frame += 1;
            self.trace_sample_frame = self.trace_frame < 4 || self.trace_rate.ready(now);
        }
        ComputePipeline::tick_upscaler_trace();
        self.draw_counter = 0;
        self.pending_native_work = false;
        self.guest_descriptor_queue.tick_frame();
        self.compute_pass_descriptor_queue.tick_frame();
        self.descriptor_buffer_ring.tick_frame();
        if let Some(bindless_heap) = &mut self.bindless_heap {
            bindless_heap.tick_frame();
        }
        self.fence_manager.tick_frame();
        self.staging_pool.tick_frame(&self.memory_allocator, &mut self.scheduler);
        if let Some(resolver) = &mut self.render_uniforms {
            resolver.tick_frame(&self.memory_allocator, &self.scheduler);
        }
        textures_render!(self, tick_frame());
        self.scheduler.join_recorders();
    }

    fn tick_frame_back_light(&mut self) {
        let landed = {
            let (slots, arena) = self.buffer_cache_runtime.nx2_slots_and_arena();
            slots.land_done(arena)
        };
        if !landed.is_empty() {
            self.drain_render_follower();
            for (address, value, real) in landed {
                self.nx2_land_owed_word(address, value, real);
            }
        }
        self.buffer_cache.tick_frame_light();
        self.pipeline_cache.tick_frame(&self.scheduler, false);
    }

    fn tick_frame_back_full(&mut self) {
        let landed = {
            let (slots, arena) = self.buffer_cache_runtime.nx2_slots_and_arena();
            slots.land_done(arena)
        };
        for (address, value, real) in landed {
            self.nx2_land_owed_word(address, value, real);
        }
        if self.fast_draw_on {
            self.report_fast_draws();
            nx2_fast_draw::break_(Reason::Frame, 0);
        }
        if draw_reuse_probe_enabled() {
            self.tick_draw_reuse();
        }
        self.pipeline_cache.tick_frame(&self.scheduler, true);
        buffers!(self, tick_frame());
    }

    pub fn tick_frame(&mut self) {
        if self.render_follower.is_some() {
            self.unlent_frame_ticks = self.unlent_frame_ticks.wrapping_add(1);
            let full = (self.unlent_frame_ticks & 7) == 0
                || self.frame_dump.is_capturing
                || self.frame_dump.is_counting
                || self.fast_draw_on
                || draw_reuse_probe_enabled()
                || self.buffer_cache.needs_full_frame_tick();
            if full {
                self.drain_render_follower();
                self.tick_frame_back_full();
            } else {
                self.tick_frame_back_light();
            }
            if !self.render_flush_active.load(Ordering::Relaxed) {
                self.render_flush_active.store(true, Ordering::Release);
            }
            self.unlend_sequence += 1;
            let seq = self.unlend_sequence;
            let host = self.render_follower.as_mut().expect("render_follower checked");
            host.sender.emplace(seq, |slot| {
                slot.kind = RenderPacketKind::TickFrameRender;
            });
            return;
        }
        self.drain_render_follower();
        self.tick_frame_render();
        self.tick_frame_back_full();
    }

    /// The upstream reference `RasterizerVulkan::AccelerateConditionalRendering` (`vk_rasterizer.cpp:6736-6762`):
    /// Unlends static render-enable (`True`/`False`/override) and dynamic hardware conditional
    /// rendering (`Conditional`, plus non-query-cache `IfEqual`/`IfNotEqual`) without draining
    /// `"GPURender"`.
    pub fn try_unlend_conditional_rendering(
        &mut self,
        channel: &mut ChannelInfo<'_>,
    ) -> Option<bool> {
        if self.render_follower.is_none() || self.bound_channel_id < 0 {
            return None;
        }
        let regs = &channel.maxwell3d.regs;
        let mode = ComparisonMode(regs.render_enable.mode.0);
        let dynamic = regs.render_enable_override
            == maxwell::render_enable::Override::UseRenderEnable
            && mode != ComparisonMode::True
            && mode != ComparisonMode::False;
        if !dynamic {
            if !self.try_unlend_flush_caching(channel) {
                return None;
            }
            if self.host_conditional_may_be_set {
                self.host_conditional_may_be_set = false;
                if !self.render_flush_active.load(Ordering::Relaxed) {
                    self.render_flush_active.store(true, Ordering::Release);
                }
                self.unlend_sequence += 1;
                let seq = self.unlend_sequence;
                let host = self.render_follower.as_mut().expect("render_follower checked");
                host.sender.emplace(seq, |slot| {
                    slot.kind = RenderPacketKind::EndConditionalRendering;
                });
            }
            return Some(false);
        }
        if !self.device.is_ext_conditional_rendering() || crate::query_cache::frame_trace::enabled()
        {
            self.host_conditional_may_be_set = true;
            return None;
        }
        let gpu_addr = regs.render_enable.address();
        let Some(cpu_addr_1) = channel.gpu_memory.gpu_to_cpu_address(gpu_addr) else {
            self.host_conditional_may_be_set = true;
            return None;
        };
        let (target_addr, target_size, is_equal, compare_to_zero, direct) = match mode {
            ComparisonMode::Conditional => (cpu_addr_1, 8u32, true, true, false),
            ComparisonMode::IfEqual | ComparisonMode::IfNotEqual => {
                let Some(cpu_addr_2) = channel.gpu_memory.gpu_to_cpu_address(gpu_addr + 16) else {
                    self.host_conditional_may_be_set = true;
                    return None;
                };
                // Only fast-path IfEqual/IfNotEqual when neither address touches QueryCache so
                // `is_in_qc` and `qc_dirty` are guaranteed false without touching `cached_queries`.
                if self.query_cache.page_filter.any(cpu_addr_1, 8)
                    || self.query_cache.page_filter.any(cpu_addr_2, 8)
                {
                    self.host_conditional_may_be_set = true;
                    return None;
                }
                if !self.note_cpu_writes_unlent() || !self.try_unlend_flush_caching(channel) {
                    self.host_conditional_may_be_set = true;
                    return None;
                }
                let in_bc_1 = self.buffer_cache.is_region_gpu_modified(cpu_addr_1, 8);
                let in_bc_2 = self.buffer_cache.is_region_gpu_modified(cpu_addr_2, 8);
                if !in_bc_1 && !in_bc_2 {
                    if self.host_conditional_may_be_set {
                        self.host_conditional_may_be_set = false;
                        if !self.render_flush_active.load(Ordering::Relaxed) {
                            self.render_flush_active.store(true, Ordering::Release);
                        }
                        self.unlend_sequence += 1;
                        let seq = self.unlend_sequence;
                        let host = self.render_follower.as_mut().expect("render_follower checked");
                        host.sender.emplace(seq, |slot| {
                            slot.kind = RenderPacketKind::EndConditionalRendering;
                        });
                    }
                    return Some(false);
                }
                let driver_id = self.device.get_driver_id();
                if matches!(
                    driver_id,
                    vk::DriverId::QUALCOMM_PROPRIETARY
                        | vk::DriverId::ARM_PROPRIETARY
                        | vk::DriverId::MESA_TURNIP
                        | vk::DriverId::MOLTENVK
                ) {
                    self.host_conditional_may_be_set = true;
                    return None;
                }
                let equal_check = mode == ComparisonMode::IfEqual;
                if !in_bc_1 && self.device_memory.read_u64(cpu_addr_1) == 0 {
                    (cpu_addr_2, 8u32, equal_check, false, true)
                } else if !in_bc_2 && self.device_memory.read_u64(cpu_addr_2) == 0 {
                    (cpu_addr_1, 8u32, equal_check, false, true)
                } else {
                    (cpu_addr_1, 24u32, equal_check, false, false)
                }
            }
            _ => {
                self.host_conditional_may_be_set = true;
                return None;
            }
        };
        if mode == ComparisonMode::Conditional
            && (!self.note_cpu_writes_unlent() || !self.try_unlend_flush_caching(channel))
        {
            self.host_conditional_may_be_set = true;
            return None;
        }
        self.buffer_cache_runtime.arena().begin_collect(CommandArena::default());
        let (vk_buf, vk_off) = {
            let Self {
                buffer_cache, buffer_cache_runtime, memory_allocator, unlend_capture, ..
            } = self;
            let mut back_runtime = vk_buffer_cache::Runtime {
                this: buffer_cache_runtime,
                memory_allocator,
                scheduler: None,
                state_tracker: None,
                staging_pool: None,
                guest_descriptor_queue: unlend_capture,
                compute_pass_descriptor_queue: None,
                descriptor_pool: None,
            };
            let (buffer_id, offset) = buffer_cache.obtain_cpu_buffer(
                &mut back_runtime,
                target_addr,
                target_size,
                ObtainBufferSynchronize::FullSynchronize,
                ObtainBufferOperation::DoNothing,
            );
            (buffer_cache.get_buffer(buffer_id).handle(), u64::from(offset))
        };
        let (commands, stamp) = self.buffer_cache_runtime.arena().close_collect();
        if self.query_pre_resolved_active && self.buffer_cache.query_watched_buffer_deleted() {
            self.drain_render_follower();
        }
        self.buffer_cache.watch_query_buffer(vk_buf);
        self.query_pre_resolved_active = true;
        self.host_conditional_may_be_set = true;
        if !self.render_flush_active.load(Ordering::Relaxed) {
            self.render_flush_active.store(true, Ordering::Release);
        }
        self.unlend_sequence += 1;
        let seq = self.unlend_sequence;
        let host = self.render_follower.as_mut().expect("render_follower checked");
        host.sender.emplace(seq, |slot| {
            slot.kind = RenderPacketKind::BeginConditionalRendering;
            slot.conditional_rendering = PostedConditionalRendering {
                commands,
                stamp,
                buffer: vk_buf,
                offset: vk_off,
                is_equal,
                compare_to_zero,
                direct,
            };
        });
        Some(true)
    }

    pub fn accelerate_conditional_rendering(&mut self, channel: &mut ChannelInfo<'_>) -> bool {
        self.flush_caching(channel);
        let result = queries!(
            self,
            Some(&*channel.maxwell3d),
            accelerate_host_conditional_rendering(channel.gpu_memory)
        );
        self.host_conditional_may_be_set =
            self.query_cache_runtime.is_host_conditional_rendering_set();
        result
    }

    #[must_use]
    pub fn has_draw_transform_feedback(&self) -> bool {
        self.device.is_transform_feedback_draw_supported()
    }

    pub fn accelerate_surface_copy(
        &mut self,
        channel: &mut ChannelInfo<'_>,
        src: &fermi::Surface,
        dst: &fermi::Surface,
        copy_config: &fermi::Config,
    ) -> bool {
        textures!(self, blit_image(dst, src, copy_config))
    }

    /// Posts a Fermi2D GPU-accelerated surface copy onto `"GPURender"` without draining when
    /// acceleration is guaranteed and neither source nor destination requires a buffer-cache flush.
    /// Returns `Some(result)` if handled unlent, or `None` to fall back to draining `"GPURender"`.
    pub fn try_unlend_surface_copy(
        &mut self,
        channel: &ChannelInfo<'_>,
        src: &fermi::Surface,
        dst: &fermi::Surface,
        copy_config: &fermi::Config,
    ) -> Option<bool> {
        if self.render_follower.is_none() || self.bound_channel_id < 0 {
            return None;
        }
        let src_addr = src.address();
        let dst_addr = dst.address();
        if src_addr == 0 || dst_addr == 0 {
            return None;
        }
        let src_cpu = channel.gpu_memory.gpu_to_cpu_address(src_addr)?;
        let dst_cpu = channel.gpu_memory.gpu_to_cpu_address(dst_addr)?;
        let src_size =
            (u64::from(src.pitch.max(src.width * 4)) * u64::from(src.height)).max(DEVICE_PAGESIZE);
        let dst_size =
            (u64::from(dst.pitch.max(dst.width * 4)) * u64::from(dst.height)).max(DEVICE_PAGESIZE);
        let mut config = *copy_config;
        if !config.must_accelerate {
            // `get_blit_images` accelerates a `!must_accelerate` copy only when at least one side
            // is a GPU-modified image. Pages without any live GPU-modified image always take the
            // software fallback without touching `GPURender`.
            if !self.texture_cache.gpu_modified_page_filter.any(src_cpu, src_size)
                && !self.texture_cache.gpu_modified_page_filter.any(dst_cpu, dst_size)
            {
                return Some(false);
            }
            if crate::texture_cache::image_info::ImageInfo::from_fermi_2d(src).format
                == crate::surface::PixelFormat::Invalid
                || crate::texture_cache::image_info::ImageInfo::from_fermi_2d(dst).format
                    == crate::surface::PixelFormat::Invalid
            {
                return None;
            }
            config.must_accelerate = true;
        }
        if src.depth > 1 || dst.depth > 1 || !self.note_cpu_writes_unlent() {
            return None;
        }
        // Only post unlent when neither side can need a `BufferCache` flush during `prepare_image`.
        if (nx2_may_be_gpu_written(src_cpu, src_size)
            && self.buffer_cache.is_region_gpu_modified(src_cpu, src_size as usize))
            || (nx2_may_be_gpu_written(dst_cpu, dst_size)
                && self.buffer_cache.is_region_gpu_modified(dst_cpu, dst_size as usize))
        {
            return None;
        }
        if !self.render_flush_active.load(Ordering::Relaxed) {
            self.render_flush_active.store(true, Ordering::Release);
        }
        self.unlend_sequence += 1;
        let seq = self.unlend_sequence;
        let host = self.render_follower.as_mut().expect("render_follower checked");
        let mut posted = Some(PostedSurfaceCopy { src: *src, dst: *dst, copy_config: config });
        host.sender.emplace(seq, |slot| {
            slot.kind = RenderPacketKind::SurfaceCopy;
            slot.surface_copy = posted.take();
        });
        Some(true)
    }

    /// Runs `AccelerateDMA::buffer_clear` on `GPUBack` via `CommandArena` without draining
    /// `"GPURender"`, capturing any command-list page copies for `"GPURender"` to replay in order.
    pub fn try_unlend_buffer_clear(
        &mut self,
        channel: &ChannelInfo<'_>,
        src_address: GPUVAddr,
        amount: u64,
        value: u32,
    ) -> Option<bool> {
        let cpu_dst = channel.gpu_memory.gpu_to_cpu_address(src_address)?;
        let size = amount.checked_mul(4)?;
        if !self.buffer_cache.is_region_registered(cpu_dst, size as usize) {
            return Some(false);
        }
        if self.render_follower.is_none()
            || !self.buffer_cache_runtime.arena().is_enabled()
            || self.buffer_cache_runtime.arena().is_collecting()
            || !self.note_cpu_writes_unlent()
        {
            return None;
        }
        if self.scheduler.has_pending_arena()
            && !self.render_follower.as_ref().is_some_and(|h| h.sender.pending())
        {
            self.scheduler.flush_pending_arena();
        }
        let arena = self.take_free_arena();
        self.buffer_cache_runtime.arena().begin_collect(arena);
        let mut list_copies = Vec::new();
        let cleared = {
            let Self {
                buffer_cache, buffer_cache_runtime, memory_allocator, unlend_capture, ..
            } = self;
            let mut back_runtime = vk_buffer_cache::Runtime {
                this: buffer_cache_runtime,
                memory_allocator,
                scheduler: None,
                state_tracker: None,
                staging_pool: None,
                guest_descriptor_queue: unlend_capture,
                compute_pass_descriptor_queue: None,
                descriptor_pool: None,
            };
            buffer_cache.nx2_collect_list_copies(true);
            let cleared = buffer_cache.dma_clear(
                &mut back_runtime,
                channel.gpu_memory,
                src_address,
                amount,
                value,
            );
            buffer_cache.nx2_take_unlent_list_copies(&mut back_runtime, &mut list_copies);
            buffer_cache.nx2_collect_list_copies(false);
            cleared
        };
        let (commands, stamp) = self.buffer_cache_runtime.arena().close_collect();
        if !list_copies.is_empty() {
            if !self.render_flush_active.load(Ordering::Relaxed) {
                self.render_flush_active.store(true, Ordering::Release);
            }
            self.unlend_sequence += 1;
            let seq = self.unlend_sequence;
            let host = self.render_follower.as_mut().expect("render_follower checked");
            let mut posted = Some(PostedDmaCopyTexture {
                commands,
                stamp,
                src_address: 0,
                dest_address: 0,
                amount: 0,
                touches_textures: false,
                gpu_written: Vec::new(),
                list_copies,
            });
            host.sender.emplace(seq, |slot| {
                slot.kind = RenderPacketKind::DmaCopyTexture;
                slot.dma_copy_texture = posted.take();
            });
        } else {
            self.post_list_words(commands, stamp);
        }
        Some(cleared)
    }

    /// Runs `AccelerateDMA::buffer_copy` on `GPUBack` via `CommandArena` without draining
    /// `"GPURender"`, capturing command-list page copies and texture overlap notifications so
    /// `"GPURender"` replays them in stream order right after the copy arena.
    pub fn try_unlend_buffer_copy(
        &mut self,
        channel: &ChannelInfo<'_>,
        src_address: GPUVAddr,
        dest_address: GPUVAddr,
        amount: u64,
    ) -> Option<bool> {
        let Some(cpu_src) = channel.gpu_memory.gpu_to_cpu_address(src_address) else {
            return Some(false);
        };
        let Some(cpu_dst) = channel.gpu_memory.gpu_to_cpu_address(dest_address) else {
            return Some(false);
        };
        let src_dirty = self.buffer_cache.is_region_registered(cpu_src, amount as usize);
        let dst_dirty = self.buffer_cache.is_region_registered(cpu_dst, amount as usize);
        if !src_dirty && !dst_dirty {
            return Some(false);
        }
        if self.render_follower.is_none()
            || !self.buffer_cache_runtime.arena().is_enabled()
            || self.buffer_cache_runtime.arena().is_collecting()
            || !self.note_cpu_writes_unlent()
        {
            return None;
        }
        let destination =
            channel.gpu_memory.get_submapped_device_range(dest_address, amount as usize);
        let mut touches_textures = false;
        for &(addr, sz) in &destination {
            if self.texture_cache.page_filter.any(addr, sz as u64) {
                touches_textures = true;
                break;
            }
        }
        if self.scheduler.has_pending_arena()
            && !self.render_follower.as_ref().is_some_and(|h| h.sender.pending())
        {
            self.scheduler.flush_pending_arena();
        }
        let arena = self.take_free_arena();
        self.buffer_cache_runtime.arena().begin_collect(arena);
        let mut gpu_written: Vec<(DAddr, usize)> = Vec::new();
        let mut list_copies = Vec::new();
        let copied = {
            let Self {
                buffer_cache, buffer_cache_runtime, memory_allocator, unlend_capture, ..
            } = self;
            let mut back_runtime = vk_buffer_cache::Runtime {
                this: buffer_cache_runtime,
                memory_allocator,
                scheduler: None,
                state_tracker: None,
                staging_pool: None,
                guest_descriptor_queue: unlend_capture,
                compute_pass_descriptor_queue: None,
                descriptor_pool: None,
            };
            buffer_cache.nx2_collect_list_copies(true);
            let copied = buffer_cache.dma_copy(
                &mut back_runtime,
                channel.gpu_memory,
                src_address,
                dest_address,
                amount,
                touches_textures.then_some(&mut gpu_written),
            );
            buffer_cache.nx2_take_unlent_list_copies(&mut back_runtime, &mut list_copies);
            buffer_cache.nx2_collect_list_copies(false);
            copied
        };
        let (commands, stamp) = self.buffer_cache_runtime.arena().close_collect();
        if copied {
            for (addr, sz) in destination {
                if self.pipeline_cache.page_filter.any(addr, sz as u64) {
                    self.pipeline_cache.invalidate_region(addr, sz);
                }
            }
        }
        if (copied && touches_textures) || !list_copies.is_empty() {
            if !self.render_flush_active.load(Ordering::Relaxed) {
                self.render_flush_active.store(true, Ordering::Release);
            }
            self.unlend_sequence += 1;
            let seq = self.unlend_sequence;
            let host = self.render_follower.as_mut().expect("render_follower checked");
            let mut posted = Some(PostedDmaCopyTexture {
                commands,
                stamp,
                src_address,
                dest_address,
                amount,
                touches_textures: copied && touches_textures,
                gpu_written,
                list_copies,
            });
            host.sender.emplace(seq, |slot| {
                slot.kind = RenderPacketKind::DmaCopyTexture;
                slot.dma_copy_texture = posted.take();
            });
        } else {
            self.post_list_words(commands, stamp);
        }
        Some(copied)
    }

    fn trace_inline_to_memory(address: GPUVAddr, memory: &[u8]) {
        static WATCH: LazyLock<u64> = LazyLock::new(|| {
            std::env::var("NX2EMU_SEM_WATCH").ok().map_or(0, |value| {
                u64::from_str_radix(value.trim_start_matches("0x"), 16).unwrap_or(0)
            })
        });
        if *WATCH != 0 && address < *WATCH + 16 && address + memory.len() as u64 > *WATCH {
            let first_word =
                memory.first_chunk::<4>().map_or(0, |bytes| u32::from_le_bytes(*bytes));
            log_info!(
                "Semaphore watch: inline write {:#x} size {} first word {:#x}",
                address,
                memory.len(),
                first_word
            );
        }
    }

    /// The buffer cache's part of an inline write, guest memory written already. Whether it uploaded the write into
    /// GPU-written buffer data.
    fn inline_buffer_half(&mut self, cpu_addr: DAddr, memory: &[u8], defer: bool) -> bool {
        // InlineMemory uploads only into GPU-written buffer data, and Nx2NoteListHostWrite acts only
        // on command list pages and kept words (GPU-written too). Every range the buffer cache records
        // as GPU-written marks its pages in G_NX2_GPU_WRITTEN_PAGES first, on
        // this thread, and the bits never clear. So when no written page has either mark this
        // changes nothing (jpkto/the upstream reference 7a5e5357cb).
        let copy_size = memory.len() as u64;
        let page_begin = align_down(cpu_addr, DEVICE_PAGESIZE as usize);
        let page_end = align_up(cpu_addr + copy_size, DEVICE_PAGESIZE as usize);
        let reaches_list_page = || {
            copy_size != 0
                && G_NX2_HAS_COMMAND_LIST_PAGES.load(Ordering::Relaxed)
                && (page_begin..page_end)
                    .step_by(1 << crate::buffer_cache::nx2::NX2_WRITTEN_PAGE_BITS)
                    .any(nx2_is_command_list_page)
        };
        if defer
            && !nx2_may_be_gpu_written(page_begin, page_end - page_begin)
            && !reaches_list_page()
        {
            return false;
        }
        // Guest memory has the words now: a command list copy of the page no longer does.
        self.buffer_cache.nx2_note_list_host_write(cpu_addr, copy_size);
        let uploaded = buffers!(self, inline_memory(cpu_addr, memory.len(), memory));
        if !uploaded && !defer {
            buffers!(self, write_memory(cpu_addr, copy_size, true, false, false));
        }
        uploaded
    }

    pub fn accelerate_inline_to_memory(
        &mut self,
        channel: &mut ChannelInfo<'_>,
        address: GPUVAddr,
        memory: &[u8],
    ) {
        // Each device-contiguous piece, and each unmapped gap, on its own: inline_to_memory_piece
        // translates the start only.
        let mut pieces = Vec::new();
        let mut offset = 0;
        if split_inline_write(channel.gpu_memory, address, memory, |piece_address, piece| {
            pieces.push((piece_address, offset, piece.len()));
            offset += piece.len();
        }) {
            for (piece_address, offset, size) in pieces {
                self.inline_to_memory_piece(channel, piece_address, &memory[offset..offset + size]);
            }
            return;
        }
        self.inline_to_memory_piece(channel, address, memory);
    }

    fn inline_to_memory_piece(
        &mut self,
        channel: &mut ChannelInfo<'_>,
        address: GPUVAddr,
        memory: &[u8],
    ) {
        static INLINE_TRACE_ACTIVE: LazyLock<bool> =
            LazyLock::new(|| std::env::var_os("NX2EMU_SEM_WATCH").is_some());
        if *INLINE_TRACE_ACTIVE {
            Self::trace_inline_to_memory(address, memory);
        }
        // C++ gives an address that nothing is mapped at to MemoryManager::WriteBlock, which writes the parts that are
        // mapped: split_inline_write gives none that starts in a gap and ends outside of it.
        if let Some(cpu_addr) = channel.gpu_memory.gpu_to_cpu_address(address) {
            self.inline_to_device_memory(cpu_addr, memory);
        }
    }

    /// The rest of `InlineToMemoryPiece`, from the translated address on.
    pub fn inline_to_device_memory(&mut self, cpu_addr: DAddr, memory: &[u8]) {
        let copy_size = memory.len() as u64;
        self.device_memory.write_block_unsafe(cpu_addr, memory);
        let defer = inline_defers();
        let uploaded = self.inline_buffer_half(cpu_addr, memory, defer);
        // Pending query results must not land over the new words later: drop them now.
        self.query_cache.invalidate_region(
            &mut self.query_cache_runtime,
            cpu_addr,
            copy_size as usize,
        );
        if !uploaded && defer {
            // Title 1 makes thousands of small inline writes between draws (~10% of the GPU
            // thread invalidating every cache for each). Guest memory is written; the buffer,
            // texture and shader caches see the merged ranges at the next flush_caching, which runs
            // before anything of theirs is used. Writes into GPU-written buffer data were uploaded
            // in place above, as before.
            match self.accumulated_invalidations.last_mut() {
                Some((begin, size)) if *begin + *size as u64 == cpu_addr => *size += memory.len(),
                _ => self.accumulated_invalidations.push((cpu_addr, memory.len())),
            }
            return;
        }
        textures!(self, write_memory(cpu_addr, copy_size));
        self.pipeline_cache.invalidate_region(cpu_addr, copy_size as usize);
    }

    pub fn accelerate_display(
        &mut self,
        config: &FramebufferConfig,
        framebuffer_addr: DAddr,
        pixel_stride: u32,
    ) -> Option<FramebufferTextureInfo> {
        if framebuffer_addr == 0 {
            return None;
        }
        let image_view = textures!(self, try_find_framebuffer_image_view(config, framebuffer_addr));
        static DISPLAY_TRACE_COUNT: AtomicU64 = AtomicU64::new(0);
        static FRAME_CAPTURE: LazyLock<bool> =
            LazyLock::new(|| std::env::var_os("NX2EMU_NATIVE_FRAME_CAPTURE").is_some());
        if *FRAME_CAPTURE && DISPLAY_TRACE_COUNT.fetch_add(1, Ordering::Relaxed) < 64 {
            log_info!(
                "Native display source: address={:#x}, offset={:#x}, dimensions={}x{}, stride={}, \
                 accelerated={}",
                framebuffer_addr,
                config.offset,
                config.width,
                config.height,
                pixel_stride,
                image_view.is_some()
            );
        }
        let (image_view, scaled) = image_view?;
        self.frame_dump.end_pass(&self.memory_allocator, &mut self.scheduler);

        queries!(self, None, notify_segment(false));

        let resolution = &settings::values.resolution_info;
        let image_view = self.texture_cache.get_image_view(image_view);
        let Extent3D { width, height, .. } = image_view.size;
        Some(FramebufferTextureInfo {
            image: image_view.image_handle(),
            image_view: image_view.handle(TextureType::Color2D),
            width,
            height,
            scaled_width: if scaled { resolution.scale_up(width) } else { width },
            scaled_height: if scaled { resolution.scale_up(height) } else { height },
        })
    }

    pub fn shader_notify(&self) -> Arc<crate::shader_cache::shader_notify::ShaderNotify> {
        self.pipeline_cache.shader_notify()
    }

    pub fn load_disk_resources(
        &mut self,
        title_id: u64,
        stop_loading: &AtomicBool,
        callback: &mut dyn FnMut(LoadCallbackStage, usize, usize),
    ) {
        self.pipeline_cache.load_disk_resources(title_id, stop_loading, callback);
    }

    /// `ends_pass`: the work about to be recorded ends the render pass, if one is active
    /// (a dispatch).
    fn flush_work(&mut self, maxwell3d: &Maxwell3D, ends_pass: bool) {
        // C++ reads the register when a render pass ends, from the channel that is bound then.
        let tfb_enabled = maxwell3d.regs.transform_feedback_enabled != 0;
        if tfb_enabled != self.last_tfb_enabled {
            self.last_tfb_enabled = tfb_enabled;
            self.query_cache_runtime.segments().set_transform_feedback_enabled(tfb_enabled);
        }
        if self.descriptor_buffer_ring.needs_submit(&self.scheduler)
            || self.bindless_heap.as_ref().is_some_and(|heap| heap.needs_submit(&self.scheduler))
        {
            self.draw_counter = 0;
            self.scheduler.flush(&mut self.state_tracker);
            self.pending_native_work = true;
            return;
        }
        let budget = self.flush_draw_budget;
        const LEGACY_BUDGET: u32 = 4096;
        let tick = self.scheduler.current_tick();
        if tick != self.draw_counter_tick {
            self.draw_counter = 0;
            self.draw_counter_tick = tick;
        }
        let pass_ending = ends_pass || self.scheduler.is_between_render_passes();
        let pass_boundary =
            self.draw_counter + 1 >= budget / 2 && self.draw_counter + 1 < budget && pass_ending;
        let mut action = submission_policy::advance(
            &mut self.draw_counter,
            true,
            false,
            budget,
            LEGACY_BUDGET,
            pass_boundary,
        );
        if action != submission_policy::Action::Flush
            && self.scheduler.idle_gpu_awaits_work(pass_ending)
        {
            self.draw_counter = 0;
            action = submission_policy::Action::Flush;
        }
        match action {
            submission_policy::Action::None => {}
            submission_policy::Action::Dispatch => self.scheduler.dispatch_work(),
            submission_policy::Action::Flush => {
                if self.scheduler.recorded_since_submit() {
                    self.scheduler.flush(&mut self.state_tracker);
                    self.draw_counter_tick = self.scheduler.current_tick();
                } else {
                    Scheduler::count_skipped_flush();
                }
            }
        }
        self.pending_native_work = true;
    }
}

/// The copies of the DMA engine that the caches do. C++ keeps references to the caches and the scheduler, so its functions
/// are functions over the rasterizer here.
pub struct AccelerateDMA;

impl AccelerateDMA {
    pub fn buffer_clear(
        rasterizer: &mut RasterizerVulkan,
        channel: &mut ChannelInfo<'_>,
        src_address: GPUVAddr,
        amount: u64,
        value: u32,
    ) -> bool {
        rasterizer.buffer_cache.nx2_collect_list_copies(true);
        let cleared =
            buffers!(rasterizer, dma_clear(channel.gpu_memory, src_address, amount, value));
        Self::copy_list_pages(rasterizer);
        cleared
    }

    fn copy_list_pages(rasterizer: &mut RasterizerVulkan) {
        let tick = rasterizer.scheduler.current_tick();
        if buffers!(rasterizer, nx2_copy_list_pages(tick, false)) {
            rasterizer.scheduler.flush(&mut rasterizer.state_tracker);
        }
        rasterizer.buffer_cache.nx2_collect_list_copies(false);
    }

    pub fn buffer_copy(
        rasterizer: &mut RasterizerVulkan,
        channel: &mut ChannelInfo<'_>,
        src_address: GPUVAddr,
        dest_address: GPUVAddr,
        amount: u64,
    ) -> bool {
        rasterizer.buffer_cache.nx2_collect_list_copies(true);
        let mut gpu_written: Vec<(DAddr, usize)> = Vec::new();
        let copied = buffers!(
            rasterizer,
            dma_copy(channel.gpu_memory, src_address, dest_address, amount, Some(&mut gpu_written),)
        );
        if copied {
            // MemoryManager::InvalidateRegion for the shader cache, with which DMACopy ends in C++.
            let destination =
                channel.gpu_memory.get_submapped_device_range(dest_address, amount as usize);
            for (addr, size) in destination {
                rasterizer.invalidate_region(addr, size as u64, CacheType::SHADER_CACHE);
            }
        }
        Self::copy_list_pages(rasterizer);
        // dma_copy copies guest memory without telling the texture cache. Images over the destination
        // (pitch linear data textures such as Kirby Air Riders' vertex lighting) would keep their old
        // contents, and stale pages would skip the upload of images made there later.
        if copied {
            textures!(rasterizer, write_dma_copy(src_address, dest_address, amount, &gpu_written,));
        }
        copied
    }

    fn dma_buffer_image_copy<const IS_IMAGE_UPLOAD: bool>(
        rasterizer: &mut RasterizerVulkan,
        channel: &mut ChannelInfo<'_>,
        copy_info: &dma::ImageCopy,
        buffer_operand: &dma::BufferOperand,
        image_operand: &dma::ImageOperand,
    ) -> bool {
        let image_id = textures!(
            rasterizer,
            dma_image_id(image_operand, copy_info, buffer_operand, IS_IMAGE_UPLOAD,)
        );
        if image_id == NULL_IMAGE_ID {
            return false;
        }
        let size = u64::from(buffer_operand.pitch) * u64::from(buffer_operand.height);
        if size == 0 || size > u64::from(u32::MAX) {
            return false;
        }
        let buffer_size = size as u32;
        let mut download = None;
        if !IS_IMAGE_UPLOAD {
            let (image_id, copy) = textures!(
                rasterizer,
                dma_buffer_image_copy(
                    copy_info,
                    buffer_operand,
                    image_operand,
                    image_id,
                    IS_IMAGE_UPLOAD,
                )
            );
            download = Some((image_id, copy));
            let image = rasterizer.texture_cache.get_image(image_id);
            if (surface::get_format_type(image.info.format) == surface::SurfaceType::DepthStencil
                || image_operand.remap != dma::RemapKind::Identity)
                && !image.can_pack_depth_stencil()
            {
                return false;
            }
            if image.can_pack_depth_stencil() {
                let bpp = u64::from(image_operand.bytes_per_pixel);
                let level = copy.image_subresource.base_level as u32;
                if !is_d24s8_dma_layout(
                    bpp * u64::from(copy_info.length_x),
                    u64::from(buffer_operand.pitch),
                    bpp * u64::from(image_operand.origin_x()),
                ) || buffer_operand.address % 4 != 0
                    || image.out_of_memory()
                    || level >= image.host_mip_levels()
                    || copy.image_extent.height > copy.buffer_image_height
                    || u64::from(copy.buffer_row_length) * u64::from(copy.image_extent.height) * 4
                        > size
                    || u64::from(copy.image_offset.x as u32) + u64::from(copy.image_extent.width)
                        > u64::from((image.info.size.width >> level).max(1))
                    || u64::from(copy.image_offset.y as u32) + u64::from(copy.image_extent.height)
                        > u64::from((image.info.size.height >> level).max(1))
                {
                    return false;
                }
            }
        }
        let post_op = if IS_IMAGE_UPLOAD {
            ObtainBufferOperation::DoNothing
        } else {
            ObtainBufferOperation::MarkAsWritten
        };
        let (buffer, offset) = buffers!(
            rasterizer,
            obtain_buffer(
                channel.gpu_memory,
                buffer_operand.address,
                buffer_size,
                ObtainBufferSynchronize::FullSynchronize,
                post_op,
            )
        );
        let buffer = rasterizer.buffer_cache.get_buffer(buffer);
        // Downloads to unmapped memory must not write the shared null buffer.
        if !IS_IMAGE_UPLOAD && buffer.is_null() {
            return false;
        }
        let buffer = buffer.handle();

        let (image_id, copy) = match download {
            Some(download) => download,
            None => textures!(
                rasterizer,
                dma_buffer_image_copy(
                    copy_info,
                    buffer_operand,
                    image_operand,
                    image_id,
                    IS_IMAGE_UPLOAD,
                )
            ),
        };

        if IS_IMAGE_UPLOAD {
            textures!(rasterizer, prepare_image(image_id, true, false));
            rasterizer.texture_cache.get_image_mut(image_id).upload_memory(
                &mut rasterizer.texture_cache_runtime,
                &mut rasterizer.scheduler,
                &mut rasterizer.state_tracker,
                &rasterizer.memory_allocator,
                &mut rasterizer.blit_image,
                &mut rasterizer.render_pass_cache,
                buffer,
                u64::from(offset),
                &[copy],
            );
        } else {
            let format = rasterizer.texture_cache.get_image(image_id).info.format;
            if offset % surface::bytes_per_block(format) as u32 != 0 {
                return false;
            }
            let stencil_low_override = match image_operand.remap {
                dma::RemapKind::RotateRight1 => Some(true),
                dma::RemapKind::RotateLeft1 => Some(false),
                _ => None,
            };
            textures!(
                rasterizer,
                download_image_into_buffer(
                    image_id,
                    buffer,
                    offset as usize,
                    &[copy],
                    buffer_operand.address,
                    buffer_size as usize,
                    stencil_low_override,
                )
            );
        }
        true
    }

    pub fn image_to_buffer(
        rasterizer: &mut RasterizerVulkan,
        channel: &mut ChannelInfo<'_>,
        copy_info: &dma::ImageCopy,
        image_operand: &dma::ImageOperand,
        buffer_operand: &dma::BufferOperand,
    ) -> bool {
        Self::dma_buffer_image_copy::<false>(
            rasterizer,
            channel,
            copy_info,
            buffer_operand,
            image_operand,
        )
    }

    pub fn buffer_to_image(
        rasterizer: &mut RasterizerVulkan,
        channel: &mut ChannelInfo<'_>,
        copy_info: &dma::ImageCopy,
        buffer_operand: &dma::BufferOperand,
        image_operand: &dma::ImageOperand,
    ) -> bool {
        Self::dma_buffer_image_copy::<true>(
            rasterizer,
            channel,
            copy_info,
            buffer_operand,
            image_operand,
        )
    }

    pub fn uses_maxwell_gob_layout(
        rasterizer: &mut RasterizerVulkan,
        channel: &mut ChannelInfo<'_>,
        address: GPUVAddr,
        size: usize,
    ) -> bool {
        rasterizer.texture_cache.uses_maxwell_gob_layout_at(address, size)
    }

    pub fn mark_native_layout(
        rasterizer: &mut RasterizerVulkan,
        channel: &mut ChannelInfo<'_>,
        address: GPUVAddr,
        size: usize,
    ) {
        rasterizer.texture_cache.mark_native_order_at(address, size);
    }
}

/// `UpdateBlending`'s `blend_setup`: for `regs.blend` and for an entry of `regs.blend_per_target`.
macro_rules! blend_setup {
    ($guest_blend:expr) => {{
        let guest_blend = &$guest_blend;
        vk::ColorBlendEquationEXT {
            src_color_blend_factor: maxwell_to_vk::blend_factor(guest_blend.color_source),
            dst_color_blend_factor: maxwell_to_vk::blend_factor(guest_blend.color_dest),
            color_blend_op: maxwell_to_vk::blend_equation(guest_blend.color_op),
            src_alpha_blend_factor: maxwell_to_vk::blend_factor(guest_blend.alpha_source),
            dst_alpha_blend_factor: maxwell_to_vk::blend_factor(guest_blend.alpha_dest),
            alpha_blend_op: maxwell_to_vk::blend_equation(guest_blend.alpha_op),
        }
    }};
}

/// Dynamic state.
impl RasterizerVulkan {
    fn update_dynamic_states(
        &mut self,
        channel: &mut ChannelInfo<'_>,
        pipeline: Option<&GraphicsPipeline>,
    ) {
        self.update_dynamic_states_impl(channel, pipeline, false);
    }

    fn update_dynamic_states_impl(
        &mut self,
        channel: &mut ChannelInfo<'_>,
        pipeline: Option<&GraphicsPipeline>,
        playing_unlent: bool,
    ) {
        if !playing_unlent {
            self.buffer_cache.apply_deleted_flags(channel.maxwell3d);
        }
        // Native and emulated mesh pipelines omit input-assembly and vertex-input dynamic states
        // (`VUID-vkCmdDrawMeshTasksEXT-None-08608`). Invalidate those tracked states so the next
        // regular draw re-emits them, and skip emitting them while a mesh pipeline is bound.
        let no_input_assembly =
            pipeline.is_some_and(|p| p.is_emulated_mesh() || p.is_mesh_pipeline());
        if no_input_assembly {
            self.state_tracker.invalidate_input_state();
            self.vertex_input_synced = false;
        }
        let topology = channel.maxwell3d.draw_manager.draw_state.topology;
        let topology_changed =
            !no_input_assembly && self.state_tracker.change_primitive_topology(topology);
        if topology_changed {
            let flags = &mut channel.maxwell3d.dirty.flags;
            flags.set(Dirty::DepthBiasEnable as usize);
            flags.set(Dirty::PrimitiveRestartEnable as usize);
        }
        let far_plane = {
            let regs = &*channel.maxwell3d.regs;
            pipeline.is_some_and(GraphicsPipeline::on_far_plane)
                && !polygon_offset_enabled(regs, topology)
                && viewport_keeps_depth(regs)
        };
        {
            let flags = &mut channel.maxwell3d.dirty.flags;
            if far_plane || far_plane != self.far_plane_draw {
                flags.set(Dirty::DepthBias as usize);
            }
            if far_plane != self.far_plane_draw {
                self.far_plane_draw = far_plane;
                flags.set(Dirty::DepthBiasEnable as usize);
                flags.set(Dirty::DepthClampEnable as usize);
            }
        }

        let dyn_dirty = channel.maxwell3d.dirty.flags.any_and(self.dynamic_state_mask);
        let non_vertex_dyn_dirty =
            dyn_dirty && channel.maxwell3d.dirty.flags.any_and(self.non_vertex_dynamic_state_mask);
        let rt_dirty = self.texture_cache.render_targets_dirty(channel.maxwell3d);
        let stencil_reset = self.state_tracker.stencil_reset();
        let prof = nx2_gpu::perf_counters::enabled();
        if prof {
            nx2_gpu::perf_counters::RENDER_MISC.dyn_state_calls.inc();
        }
        let amd_logic_op = matches!(
            self.device.get_driver_id(),
            vk::DriverId::AMD_OPEN_SOURCE | vk::DriverId::AMD_PROPRIETARY
        );
        // Check cheapest invalidation flags first so draws with non-vertex state dirty skip RT
        // format packing and viewport fallback checks, while vertex-input-only dirty draws (~90%
        // of the slow path) skip all 24 other dynamic state updaters.
        let can_fast_non_vertex = !no_input_assembly
            && !topology_changed
            && !far_plane
            && !stencil_reset
            && !non_vertex_dyn_dirty
            && !rt_dirty
            && self.device.is_ext_extended_dynamic_state_supported()
            && !amd_logic_op;
        if can_fast_non_vertex {
            let blending_clean = if self.device.is_ext_extended_dynamic_state3_blending_supported()
            {
                let color_ok = pipeline.map_or(!0, GraphicsPipeline::color_output_mask)
                    == self.last_color_output_mask;
                if !color_ok {
                    false
                } else {
                    let regs = &*channel.maxwell3d.regs;
                    let mut target_formats = 0_u64;
                    for index in 0..NUM_RENDER_TARGETS {
                        target_formats |= u64::from(regs.rt[index].format.0) << (index * 8);
                    }
                    target_formats == self.last_target_formats
                }
            } else {
                true
            };
            let viewport_fallback_clean = blending_clean && {
                let regs = &*channel.maxwell3d.regs;
                let clip = regs.surface_clip;
                let clip_set = clip.width() != 0 && clip.height() != 0;
                let uses_rt_fallback = regs.viewport_scale_offset_enabled == 0 && !clip_set;
                !uses_rt_fallback
                    || [regs.rt[0].width, regs.rt[0].height] == self.unclipped_rt_extent
            };
            if viewport_fallback_clean && self.depth_bias_slope_scale == self.up_factor() {
                if !dyn_dirty
                    && (!self.device.is_ext_vertex_input_dynamic_state_supported()
                        || (!self.verify_vertex_input
                            && self.vertex_input_synced
                            && self.vertex_input_tick == self.scheduler.current_tick()
                            && !vertex_input_stride_changed(
                                self.input_stride_streams,
                                &self.input_strides,
                                |stream| channel.maxwell3d.regs.vertex_streams[stream].stride(),
                            )))
                {
                    if prof {
                        nx2_gpu::perf_counters::RENDER_MISC.dyn_state_fast_skip.inc();
                    }
                    return;
                }
                if self.device.is_ext_vertex_input_dynamic_state_supported() {
                    let has_dynamic_vertex_input = match pipeline {
                        Some(pipeline) => pipeline.has_dynamic_vertex_input(),
                        None => self.with_current_pipeline(channel, |pipeline| {
                            pipeline.has_dynamic_vertex_input()
                        }),
                    };
                    if has_dynamic_vertex_input {
                        self.update_vertex_input_impl(channel.maxwell3d, playing_unlent);
                    }
                }
                if prof {
                    nx2_gpu::perf_counters::RENDER_MISC.dyn_state_fast_skip.inc();
                }
                return;
            }
            if prof && !blending_clean {
                nx2_gpu::perf_counters::RENDER_MISC.dyn_state_blend_block.inc();
            }
        }
        if prof {
            if no_input_assembly {
                nx2_gpu::perf_counters::RENDER_MISC.dyn_state_mesh_block.inc();
            }
            if topology_changed {
                nx2_gpu::perf_counters::RENDER_MISC.dyn_state_topo_block.inc();
            }
            if far_plane {
                nx2_gpu::perf_counters::RENDER_MISC.dyn_state_far_block.inc();
            }
            if stencil_reset {
                nx2_gpu::perf_counters::RENDER_MISC.dyn_state_stencil_block.inc();
            }
            if dyn_dirty {
                nx2_gpu::perf_counters::RENDER_MISC.dyn_state_dirty_block.inc();
                let f = channel.maxwell3d.dirty.flags.0;
                let m = self.dynamic_state_mask.0;
                nx2_gpu::perf_counters::note_dyn_dirty_words([
                    f[0] & m[0],
                    f[1] & m[1],
                    f[2] & m[2],
                    f[3] & m[3],
                ]);
            }
            if rt_dirty {
                nx2_gpu::perf_counters::RENDER_MISC.dyn_state_rt_dirty_block.inc();
            }
        }

        self.update_viewports_state(channel.maxwell3d);
        {
            let regs = &*channel.maxwell3d.regs;
            self.update_scissors_state(regs);
            self.update_depth_bias(regs);
            self.update_blend_constants(regs);
            self.update_depth_bounds(regs);
            self.update_stencil_faces(regs);
            self.update_line_width(regs);

            if self.device.is_ext_extended_dynamic_state_supported() {
                self.update_cull_mode(regs);
                self.update_depth_compare_op(regs);
                self.update_front_face(regs);
                self.update_stencil_op(regs);
                if self.state_tracker.touch_state_enable() {
                    self.update_depth_bounds_test_enable(regs);
                    self.update_depth_test_enable(regs);
                    self.update_depth_write_enable(regs);
                    self.update_stencil_test_enable(regs);
                }
                if topology_changed {
                    let topology_vk = maxwell_to_vk::primitive_topology(&self.device, topology);
                    self.scheduler
                        .record(move |cmdbuf| cmdbuf.set_primitive_topology_ext(topology_vk));
                }
            }

            if self.device.is_ext_extended_dynamic_state2_supported() {
                if !no_input_assembly {
                    self.update_primitive_restart_enable(regs, topology);
                }
                self.update_rasterizer_discard_enable(regs);
                self.update_depth_bias_enable(regs, topology);
            }

            if self.device.is_ext_extended_dynamic_state2_extras_supported() {
                self.update_logic_op(regs);
            }
        }

        if self.device.is_ext_extended_dynamic_state3_enables_supported() {
            // AMD Workaround: LogicOp incompatible with float render targets
            if amd_logic_op && channel.maxwell3d.regs.logic_op.enable != 0 {
                let has_float = channel
                    .maxwell3d
                    .regs
                    .vertex_attrib_format
                    .iter()
                    .any(|attrib| attrib.r#type() == maxwell::vertex_attribute::Type::Float);
                channel.maxwell3d.regs.logic_op.enable = u32::from(!has_float);
            }
            {
                let regs = &*channel.maxwell3d.regs;
                self.update_logic_op_enable(regs);
                self.update_depth_clamp_enable(regs);
                self.update_line_rasterization_mode(regs);
                self.update_line_stipple_enable(regs);
                self.update_conservative_rasterization_mode(regs);
            }
            self.update_alpha_to_coverage_enable(channel, pipeline);
            self.update_alpha_to_one_enable(channel, pipeline);
        }

        if self.device.is_ext_extended_dynamic_state3_blending_supported() {
            self.update_blending(&channel.maxwell3d.regs, pipeline);
        } else if self.device.is_ext_color_write_enable_supported() {
            self.update_color_write_enable(&channel.maxwell3d.regs);
        }

        if self.device.is_ext_vertex_input_dynamic_state_supported() && !no_input_assembly {
            // A draw passes the pipeline it looked up: a second lookup was ~2.5% of the back thread.
            let has_dynamic_vertex_input = match pipeline {
                Some(pipeline) => pipeline.has_dynamic_vertex_input(),
                None => self
                    .with_current_pipeline(channel, |pipeline| pipeline.has_dynamic_vertex_input()),
            };
            if has_dynamic_vertex_input {
                self.update_vertex_input_impl(channel.maxwell3d, playing_unlent);
            }
        }
    }

    /// What a function that got no pipeline asks of `pipeline_cache.CurrentGraphicsPipeline()`: false without one.
    fn with_current_pipeline(
        &mut self,
        channel: &mut ChannelInfo<'_>,
        ask: impl FnOnce(&GraphicsPipeline) -> bool,
    ) -> bool {
        // SAFETY: the pipeline cache just gave the pointer out and owns the pipeline.
        self.current_graphics_pipeline(channel).is_some_and(|pipeline| ask(unsafe { &*pipeline }))
    }

    fn handle_transform_feedback(&mut self, maxwell3d: &Maxwell3D) {
        static WARN_UNSUPPORTED: std::sync::Once = std::sync::Once::new();

        let regs = &*maxwell3d.regs;
        if !self.device.is_ext_transform_feedback_supported() {
            WARN_UNSUPPORTED.call_once(|| {
                if regs.transform_feedback_enabled != 0 {
                    log_warning!(
                        "Transform feedback requested by guest but VK_EXT_transform_feedback is \
                         unavailable; queries disabled"
                    );
                } else {
                    log_info!("VK_EXT_transform_feedback not available on device");
                }
            });
            return;
        }
        let enabled = regs.transform_feedback_enabled != 0;
        queries!(self, Some(maxwell3d), counter_enable(QueryType::StreamingByteCount, enabled));
        if enabled
            && (maxwell3d
                .regs
                .is_shader_config_enabled(maxwell::ShaderType::TessellationInit.0 as usize)
                || maxwell3d
                    .regs
                    .is_shader_config_enabled(maxwell::ShaderType::Tessellation.0 as usize))
        {
            log_warning!("Unimplemented: transform feedback with tessellation");
        }
    }

    /// `up_scale` and `down_shift` for the bound render targets
    fn up_scale_and_down_shift(&self) -> (u32, u32) {
        let resolution = &settings::values.resolution_info;
        if self.texture_cache.is_rescaling() {
            (resolution.up_scale, resolution.down_shift)
        } else {
            (1, 0)
        }
    }

    /// `up_factor` for the bound render targets
    fn up_factor(&self) -> f32 {
        if self.texture_cache.is_rescaling() {
            settings::values.resolution_info.up_factor
        } else {
            1.0
        }
    }

    fn update_viewports_state(&mut self, maxwell3d: &mut Maxwell3D) {
        let regs = &*maxwell3d.regs;
        let clip = regs.surface_clip;
        let clip_set = clip.width() != 0 && clip.height() != 0;
        let uses_rt_fallback = regs.viewport_scale_offset_enabled == 0 && !clip_set;
        let rt_extent = [regs.rt[0].width, regs.rt[0].height];
        let fallback_changed = uses_rt_fallback && rt_extent != self.unclipped_rt_extent;
        if !self.state_tracker.touch_viewports() && !fallback_changed {
            return;
        }
        self.unclipped_rt_extent = if uses_rt_fallback { rt_extent } else { [0; 2] };

        maxwell3d.dirty.flags.set(Dirty::Scissors as usize);

        let regs = &*maxwell3d.regs;
        let num_viewports = (self.device.get_max_viewports() as usize).min(NUM_VIEWPORTS);
        let scale = self.up_factor();
        let viewport_list: [vk::Viewport; NUM_VIEWPORTS] = if regs.viewport_scale_offset_enabled
            == 0
        {
            let clip_width = if clip_set { clip.width() } else { rt_extent[0] } as f32;
            let clip_height = if clip_set { clip.height() } else { rt_extent[1] } as f32;
            let x = clip.x() as f32 * scale;
            let mut y = clip.y() as f32 * scale;
            let width = (clip_width * scale).max(1.0);
            let mut height = (clip_height * scale).max(1.0);
            if regs.window_origin.mode() != maxwell::window_origin::Mode::UpperLeft {
                y += height;
                height = -height;
            }
            [vk::Viewport { x, y, width, height, min_depth: 0.0, max_depth: 1.0 }; NUM_VIEWPORTS]
        } else {
            std::array::from_fn(|index| get_viewport_state(&self.device, regs, index, scale))
        };
        self.scheduler
            .record(move |cmdbuf| cmdbuf.set_viewport(0, &viewport_list[..num_viewports]));
    }

    fn update_scissors_state(&mut self, regs: &Regs) {
        if !self.state_tracker.touch_scissors() {
            return;
        }
        let (up_scale, down_shift) = self.up_scale_and_down_shift();
        let num_scissors = (self.device.get_max_viewports() as usize).min(NUM_VIEWPORTS);
        let scissor_list: [vk::Rect2D; NUM_VIEWPORTS] = if regs.viewport_scale_offset_enabled == 0 {
            let clip = regs.surface_clip;
            let clip_set = clip.width() != 0 && clip.height() != 0;
            let clip_w = if clip_set { clip.width() } else { regs.rt[0].width };
            let clip_h = if clip_set { clip.height() } else { regs.rt[0].height };
            let x = (clip.x() * up_scale) >> down_shift;
            let mut y = (clip.y() * up_scale) >> down_shift;
            let width = ((clip_w * up_scale) >> down_shift).max(1);
            let height = ((clip_h * up_scale) >> down_shift).max(1);
            if regs.window_origin.mode() != maxwell::window_origin::Mode::UpperLeft {
                let scaled_clip_h = (clip_h * up_scale) >> down_shift;
                y = scaled_clip_h.saturating_sub(y + height);
            }
            [vk::Rect2D {
                offset: vk::Offset2D { x: x as i32, y: y as i32 },
                extent: vk::Extent2D { width, height },
            }; NUM_VIEWPORTS]
        } else {
            std::array::from_fn(|index| get_scissor_state(regs, index, up_scale, down_shift))
        };
        self.scheduler.record(move |cmdbuf| cmdbuf.set_scissor(0, &scissor_list[..num_scissors]));
    }

    fn update_depth_bias(&mut self, regs: &Regs) {
        // The slope term is per pixel, so a rescaled viewport needs it scaled back to guest pixels.
        let slope_scale = self.up_factor();
        if !self.state_tracker.touch_depth_bias() && slope_scale == self.depth_bias_slope_scale {
            return;
        }
        self.depth_bias_slope_scale = slope_scale;
        // C++ rescales the units of a D24 buffer that the host has no format for in the five Switch 1 titles of
        // `NEEDS_D24` only.
        let mut units = regs.depth_bias / 2.0;
        let mut clamp = regs.depth_bias_clamp;
        let mut factor = regs.slope_scale_depth_bias * slope_scale;
        if self.far_plane_draw {
            let reversed =
                regs.viewport_scale_offset_enabled != 0 && regs.viewport_transform[0].scale_z < 0.0;
            units = if reversed { -FAR_PLANE_DEPTH_BIAS } else { FAR_PLANE_DEPTH_BIAS };
            clamp = 0.0;
            factor = 0.0;
        }

        let bias_control = self.device.is_ext_depth_bias_control_supported();
        self.scheduler.record(move |cmdbuf| {
            if bias_control {
                let mut bias_info = vk::DepthBiasRepresentationInfoEXT::default()
                    .depth_bias_representation(
                        vk::DepthBiasRepresentationEXT::LEAST_REPRESENTABLE_VALUE_FORCE_UNORM,
                    )
                    .depth_bias_exact(false);
                cmdbuf.set_depth_bias_representation(units, clamp, factor, &mut bias_info);
            } else {
                cmdbuf.set_depth_bias(units, clamp, factor);
            }
        });
    }

    fn update_blend_constants(&mut self, regs: &Regs) {
        if !self.state_tracker.touch_blend_constants() {
            return;
        }
        let color = &regs.blend_color;
        let blend_color = [color.r, color.g, color.b, color.a];
        self.scheduler.record(move |cmdbuf| cmdbuf.set_blend_constants(&blend_color));
    }

    fn update_depth_bounds(&mut self, regs: &Regs) {
        if !self.state_tracker.touch_depth_bounds() {
            return;
        }
        let [min, max] = regs.depth_bounds;
        self.scheduler.record(move |cmdbuf| cmdbuf.set_depth_bounds(min, max));
    }

    fn update_stencil_faces(&mut self, regs: &Regs) {
        if !self.state_tracker.touch_stencil_properties() {
            return;
        }
        let two_sided = regs.stencil_two_side_enable != 0;
        let mut update_references = self.state_tracker.touch_stencil_reference();
        let mut update_write_mask = self.state_tracker.touch_stencil_write_mask();
        let mut update_compare_masks = self.state_tracker.touch_stencil_compare();
        if self.state_tracker.touch_stencil_side(two_sided) {
            update_references = true;
            update_write_mask = true;
            update_compare_masks = true;
        }
        let faces = |front: u32, back: u32| {
            let set_back = two_sided && front != back;
            let face = if set_back {
                vk::StencilFaceFlags::FRONT
            } else {
                vk::StencilFaceFlags::FRONT_AND_BACK
            };
            (set_back, face)
        };
        if update_references {
            let (front, back) = (regs.stencil_front_ref, regs.stencil_back_ref);
            let front_changed = self.state_tracker.check_stencil_reference_front(front);
            let back_changed = self.state_tracker.check_stencil_reference_back(if two_sided {
                back
            } else {
                front
            });
            if front_changed || back_changed {
                let (set_back, face) = faces(front, back);
                self.scheduler.record(move |cmdbuf| {
                    // Front face
                    cmdbuf.set_stencil_reference(face, front);
                    if set_back {
                        cmdbuf.set_stencil_reference(vk::StencilFaceFlags::BACK, back);
                    }
                });
            }
        }
        if update_write_mask {
            let (front, back) = (regs.stencil_front_mask, regs.stencil_back_mask);
            let front_changed = self.state_tracker.check_stencil_write_mask_front(front);
            let back_changed = self.state_tracker.check_stencil_write_mask_back(if two_sided {
                back
            } else {
                front
            });
            if front_changed || back_changed {
                let (set_back, face) = faces(front, back);
                self.scheduler.record(move |cmdbuf| {
                    // Front face
                    cmdbuf.set_stencil_write_mask(face, front);
                    if set_back {
                        cmdbuf.set_stencil_write_mask(vk::StencilFaceFlags::BACK, back);
                    }
                });
            }
        }
        if update_compare_masks {
            let (front, back) = (regs.stencil_front_func_mask, regs.stencil_back_func_mask);
            let front_changed = self.state_tracker.check_stencil_compare_mask_front(front);
            let back_changed = self.state_tracker.check_stencil_compare_mask_back(if two_sided {
                back
            } else {
                front
            });
            if front_changed || back_changed {
                let (set_back, face) = faces(front, back);
                self.scheduler.record(move |cmdbuf| {
                    // Front face
                    cmdbuf.set_stencil_compare_mask(face, front);
                    if set_back {
                        cmdbuf.set_stencil_compare_mask(vk::StencilFaceFlags::BACK, back);
                    }
                });
            }
        }
        self.state_tracker.clear_stencil_reset();
    }

    fn update_line_width(&mut self, regs: &Regs) {
        if !self.state_tracker.touch_line_width() {
            return;
        }
        let width = if regs.line_anti_alias_enable != 0 {
            regs.line_width_smooth
        } else {
            regs.line_width_aliased
        };
        self.scheduler.record(move |cmdbuf| cmdbuf.set_line_width(width));
    }

    fn update_cull_mode(&mut self, regs: &Regs) {
        if !self.state_tracker.touch_cull_mode() {
            return;
        }
        let mode = if regs.gl_cull_test_enabled != 0 {
            maxwell_to_vk::cull_face(regs.gl_cull_face)
        } else {
            vk::CullModeFlags::NONE
        };
        self.scheduler.record(move |cmdbuf| cmdbuf.set_cull_mode_ext(mode));
    }

    fn update_depth_bounds_test_enable(&mut self, regs: &Regs) {
        if !self.state_tracker.touch_depth_bounds_test_enable() {
            return;
        }
        let mut enable = regs.depth_bounds_enable != 0;
        if enable && !self.device.is_depth_bounds_supported() {
            log_warning!("Depth bounds is enabled but not supported");
            enable = false;
        }
        self.scheduler.record(move |cmdbuf| cmdbuf.set_depth_bounds_test_enable_ext(enable));
    }

    fn update_depth_test_enable(&mut self, regs: &Regs) {
        if !self.state_tracker.touch_depth_test_enable() {
            return;
        }
        let enable = regs.depth_test_enable != 0;
        self.scheduler.record(move |cmdbuf| cmdbuf.set_depth_test_enable_ext(enable));
    }

    fn update_depth_write_enable(&mut self, regs: &Regs) {
        if !self.state_tracker.touch_depth_write_enable() {
            return;
        }
        let enable = regs.depth_write_enabled != 0;
        self.scheduler.record(move |cmdbuf| cmdbuf.set_depth_write_enable_ext(enable));
    }

    fn update_primitive_restart_enable(
        &mut self,
        regs: &Regs,
        topology: maxwell::PrimitiveTopology,
    ) {
        if !self.state_tracker.touch_primitive_restart_enable() {
            return;
        }

        let mut enable = regs.primitive_restart.enabled != 0;
        if self.device.is_molten_vk() {
            enable = true;
        } else if enable {
            let topology = maxwell_to_vk::primitive_topology(&self.device, topology);
            enable = is_primitive_restart_supported(&self.device, topology);
        }

        self.scheduler.record(move |cmdbuf| cmdbuf.set_primitive_restart_enable_ext(enable));
    }

    fn update_rasterizer_discard_enable(&mut self, regs: &Regs) {
        if !self.state_tracker.touch_rasterizer_discard_enable() {
            return;
        }
        let discard = regs.rasterize_enable == 0;
        self.scheduler.record(move |cmdbuf| cmdbuf.set_rasterizer_discard_enable_ext(discard));
    }

    fn update_conservative_rasterization_mode(&mut self, regs: &Regs) {
        if !self.state_tracker.touch_conservative_rasterization_mode() {
            return;
        }

        if !self.device.supports_dynamic_state3_conservative_rasterization_mode() {
            return;
        }

        let mode = if regs.conservative_raster_enable != 0 {
            vk::ConservativeRasterizationModeEXT::OVERESTIMATE
        } else {
            vk::ConservativeRasterizationModeEXT::DISABLED
        };
        self.scheduler.record(move |cmdbuf| cmdbuf.set_conservative_rasterization_mode_ext(mode));
    }

    fn update_line_stipple_enable(&mut self, regs: &Regs) {
        if !self.state_tracker.touch_line_stipple_enable() {
            return;
        }

        if !self.device.supports_dynamic_state3_line_stipple_enable() {
            return;
        }

        let enable = regs.line_stipple_enable != 0;
        self.scheduler.record(move |cmdbuf| cmdbuf.set_line_stipple_enable_ext(enable));
    }

    fn update_line_rasterization_mode(&mut self, regs: &Regs) {
        if !self.device.is_ext_line_rasterization_supported() {
            return;
        }
        if !self.state_tracker.touch_line_rasterization_mode() {
            return;
        }

        if !self.device.supports_dynamic_state3_line_rasterization_mode() {
            static WARN_MISSING_RECT: std::sync::Once = std::sync::Once::new();
            WARN_MISSING_RECT.call_once(|| {
                log_warning!(
                    "Driver lacks rectangular line rasterization support; skipping dynamic line \
                     state updates"
                );
            });
            return;
        }

        let wants_smooth = regs.line_anti_alias_enable != 0;
        let mut mode = vk::LineRasterizationModeEXT::RECTANGULAR;
        if wants_smooth {
            if self.device.supports_smooth_lines() {
                mode = vk::LineRasterizationModeEXT::RECTANGULAR_SMOOTH;
            } else {
                static WARN_MISSING_SMOOTH: std::sync::Once = std::sync::Once::new();
                WARN_MISSING_SMOOTH.call_once(|| {
                    log_warning!(
                        "Line anti-aliasing requested but smoothLines feature unavailable; using \
                         rectangular rasterization"
                    );
                });
            }
        }
        self.scheduler.record(move |cmdbuf| cmdbuf.set_line_rasterization_mode_ext(mode));
    }

    fn update_depth_bias_enable(&mut self, regs: &Regs, topology: maxwell::PrimitiveTopology) {
        if !self.state_tracker.touch_depth_bias_enable() {
            return;
        }
        let enable = self.far_plane_draw || polygon_offset_enabled(regs, topology);
        self.scheduler.record(move |cmdbuf| cmdbuf.set_depth_bias_enable_ext(enable));
    }

    fn update_logic_op_enable(&mut self, regs: &Regs) {
        if !self.state_tracker.touch_logic_op_enable() {
            return;
        }
        if !self.device.supports_dynamic_state3_logic_op_enable() {
            return;
        }
        let enable = regs.logic_op.enable != 0;
        self.scheduler.record(move |cmdbuf| cmdbuf.set_logic_op_enable_ext(enable));
    }

    fn update_depth_clamp_enable(&mut self, regs: &Regs) {
        use maxwell::viewport_clip_control::GeometryClip;
        if !self.state_tracker.touch_depth_clamp_enable() {
            return;
        }
        if !self.device.supports_dynamic_state3_depth_clamp_enable() {
            return;
        }
        let geometry_clip = regs.viewport_clip_control.geometry_clip();
        let is_enabled = self.far_plane_draw
            || !(geometry_clip == GeometryClip::Passthrough
                || geometry_clip == GeometryClip::FrustumXYZ
                || geometry_clip == GeometryClip::FrustumZ);
        self.scheduler.record(move |cmdbuf| cmdbuf.set_depth_clamp_enable_ext(is_enabled));
    }

    fn update_alpha_to_coverage_enable(
        &mut self,
        channel: &mut ChannelInfo<'_>,
        pipeline: Option<&GraphicsPipeline>,
    ) {
        if !self.state_tracker.touch_alpha_to_coverage_enable() {
            return;
        }
        if !self.device.supports_dynamic_state3_alpha_to_coverage_enable() {
            return;
        }
        let supported = match pipeline {
            Some(pipeline) => pipeline.supports_alpha_to_coverage(),
            None => {
                self.with_current_pipeline(channel, GraphicsPipeline::supports_alpha_to_coverage)
            }
        };
        let control = channel.maxwell3d.regs.anti_alias_alpha_control;
        let enable = supported && control.alpha_to_coverage() != 0;
        self.scheduler.record(move |cmdbuf| cmdbuf.set_alpha_to_coverage_enable_ext(enable));
    }

    fn update_alpha_to_one_enable(
        &mut self,
        channel: &mut ChannelInfo<'_>,
        pipeline: Option<&GraphicsPipeline>,
    ) {
        if !self.state_tracker.touch_alpha_to_one_enable() {
            return;
        }
        if !self.device.supports_dynamic_state3_alpha_to_one_enable() {
            static WARN_ALPHA_TO_ONE: std::sync::Once = std::sync::Once::new();
            WARN_ALPHA_TO_ONE.call_once(|| {
                log_warning!("Alpha-to-one is not supported on this device; forcing it disabled");
            });
            return;
        }
        let supported = match pipeline {
            Some(pipeline) => pipeline.supports_alpha_to_one(),
            None => self.with_current_pipeline(channel, GraphicsPipeline::supports_alpha_to_one),
        };
        let control = channel.maxwell3d.regs.anti_alias_alpha_control;
        let enable = supported && control.alpha_to_one() != 0;
        self.scheduler.record(move |cmdbuf| cmdbuf.set_alpha_to_one_enable_ext(enable));
    }

    fn update_depth_compare_op(&mut self, regs: &Regs) {
        if !self.state_tracker.touch_depth_compare_op() {
            return;
        }
        let op = maxwell_to_vk::comparison_op(regs.depth_test_func);
        self.scheduler.record(move |cmdbuf| cmdbuf.set_depth_compare_op_ext(op));
    }

    fn update_front_face(&mut self, regs: &Regs) {
        if !self.state_tracker.touch_front_face() {
            return;
        }

        let mut front_face = maxwell_to_vk::front_face(regs.gl_front_face);
        if regs.window_origin.flip_y() != 0 {
            front_face = if front_face == vk::FrontFace::CLOCKWISE {
                vk::FrontFace::COUNTER_CLOCKWISE
            } else {
                vk::FrontFace::CLOCKWISE
            };
        }
        self.scheduler.record(move |cmdbuf| cmdbuf.set_front_face_ext(front_face));
    }

    fn update_stencil_op(&mut self, regs: &Regs) {
        if !self.state_tracker.touch_stencil_op() {
            return;
        }
        let ops = |op: &maxwell::StencilOp| {
            (
                maxwell_to_vk::stencil_op(op.fail),
                maxwell_to_vk::stencil_op(op.zpass),
                maxwell_to_vk::stencil_op(op.zfail),
                maxwell_to_vk::comparison_op(op.func),
            )
        };
        let (fail, zpass, zfail, compare) = ops(&regs.stencil_front_op);
        if regs.stencil_two_side_enable != 0 {
            // Separate stencil op per face
            let (back_fail, back_zpass, back_zfail, back_compare) = ops(&regs.stencil_back_op);
            self.scheduler.record(move |cmdbuf| {
                cmdbuf.set_stencil_op_ext(vk::StencilFaceFlags::FRONT, fail, zpass, zfail, compare);
                cmdbuf.set_stencil_op_ext(
                    vk::StencilFaceFlags::BACK,
                    back_fail,
                    back_zpass,
                    back_zfail,
                    back_compare,
                );
            });
        } else {
            // Front face defines the stencil op of both faces
            self.scheduler.record(move |cmdbuf| {
                cmdbuf.set_stencil_op_ext(
                    vk::StencilFaceFlags::FRONT_AND_BACK,
                    fail,
                    zpass,
                    zfail,
                    compare,
                );
            });
        }
    }

    fn update_logic_op(&mut self, regs: &Regs) {
        if !self.state_tracker.touch_logic_op() {
            return;
        }
        let op_value = regs.logic_op.op.0;
        let op = if (0x1500..0x1510).contains(&op_value) {
            vk::LogicOp::from_raw((op_value - 0x1500) as i32)
        } else {
            vk::LogicOp::NO_OP
        };
        self.scheduler.record(move |cmdbuf| cmdbuf.set_logic_op_ext(op));
    }

    fn update_blending(&mut self, regs: &Regs, pipeline: Option<&GraphicsPipeline>) {
        // The write mask also excludes components the fragment shader doesn't output, so it has to be
        // recorded again whenever the bound pipeline outputs a different set of components.
        let color_output_mask = pipeline.map_or(!0, GraphicsPipeline::color_output_mask);
        let color_output_changed = color_output_mask != self.last_color_output_mask;
        // Blending is off for an integer target, and that mask is read from the targets' formats: a
        // draw that only switches a target's format has to record the enables again. The formats are
        // compared as they are, so a draw whose targets did not change converts nothing.
        let mut target_formats = 0_u64;
        for index in 0..NUM_RENDER_TARGETS {
            target_formats |= u64::from(regs.rt[index].format.0) << (index * 8);
        }
        let mut targets_changed = false;
        if target_formats != self.last_target_formats {
            self.last_target_formats = target_formats;
            let mut integer_targets = 0_u32;
            for index in 0..NUM_RENDER_TARGETS {
                let format = regs.rt[index].format;
                if format.0 != 0
                    && surface::is_pixel_format_integer(
                        surface::pixel_format_from_render_target_format(format),
                    )
                {
                    integer_targets |= 1 << index;
                }
            }
            targets_changed = integer_targets != self.last_integer_targets;
            self.last_integer_targets = integer_targets;
        }
        if !self.state_tracker.touch_blending() && !color_output_changed && !targets_changed {
            return;
        }

        if self.state_tracker.touch_color_mask() || color_output_changed {
            self.last_color_output_mask = color_output_mask;
            let setup_masks: [vk::ColorComponentFlags; NUM_RENDER_TARGETS] =
                std::array::from_fn(|index| {
                    let mask =
                        &regs.color_mask[if regs.color_mask_common != 0 { 0 } else { index }];
                    let mut current = vk::ColorComponentFlags::empty();
                    if mask.r() != 0 {
                        current |= vk::ColorComponentFlags::R;
                    }
                    if mask.g() != 0 {
                        current |= vk::ColorComponentFlags::G;
                    }
                    if mask.b() != 0 {
                        current |= vk::ColorComponentFlags::B;
                    }
                    if mask.a() != 0 {
                        current |= vk::ColorComponentFlags::A;
                    }
                    current
                        & vk::ColorComponentFlags::from_raw(
                            (color_output_mask >> (index * 4)) & 0xF,
                        )
                });
            self.scheduler.record(move |cmdbuf| cmdbuf.set_color_write_mask_ext(0, &setup_masks));
        }

        if self.state_tracker.touch_blend_enable() || targets_changed {
            let integer_targets = self.last_integer_targets;
            let setup_enables: [vk::Bool32; NUM_RENDER_TARGETS] = std::array::from_fn(|index| {
                let is_integer = ((integer_targets >> index) & 1) != 0;
                u32::from(!is_integer && regs.blend.enable[index] != 0)
            });
            self.scheduler
                .record(move |cmdbuf| cmdbuf.set_color_blend_enable_ext(0, &setup_enables));
        }

        if self.state_tracker.touch_blend_equations() {
            // C++ has a blend of its own for `iterated_blend` in one title (`use_squashed_iterated_blend`).
            let setup_blends: [vk::ColorBlendEquationEXT; NUM_RENDER_TARGETS] =
                if regs.blend_per_target_enabled == 0 {
                    // Single blend equation for all targets
                    [blend_setup!(regs.blend); NUM_RENDER_TARGETS]
                } else {
                    // Per-target blending
                    std::array::from_fn(|index| blend_setup!(regs.blend_per_target[index]))
                };

            self.scheduler
                .record(move |cmdbuf| cmdbuf.set_color_blend_equation_ext(0, &setup_blends));
        }
    }

    fn update_color_write_enable(&mut self, regs: &Regs) {
        if !self.state_tracker.touch_color_mask() {
            return;
        }
        let setup_enables: [vk::Bool32; NUM_RENDER_TARGETS] = std::array::from_fn(|index| {
            let mask = &regs.color_mask[if regs.color_mask_common != 0 { 0 } else { index }];
            u32::from(mask.r() != 0 || mask.g() != 0 || mask.b() != 0 || mask.a() != 0)
        });
        self.scheduler.record(move |cmdbuf| cmdbuf.set_color_write_enable_ext(&setup_enables));
    }

    fn update_stencil_test_enable(&mut self, regs: &Regs) {
        if !self.state_tracker.touch_stencil_test_enable() {
            return;
        }
        let enable = regs.stencil_enable != 0;
        self.scheduler.record(move |cmdbuf| cmdbuf.set_stencil_test_enable_ext(enable));
    }

    fn update_vertex_input(&mut self, maxwell3d: &mut Maxwell3D) {
        self.update_vertex_input_impl(maxwell3d, false);
    }

    fn update_vertex_input_impl(&mut self, maxwell3d: &mut Maxwell3D, playing_unlent: bool) {
        if !playing_unlent {
            self.buffer_cache.apply_deleted_flags(maxwell3d);
        }
        let current_tick = self.scheduler.current_tick();
        let mut record = maxwell3d.dirty.flags.get(Dirty::VertexInput as usize)
            || !self.vertex_input_synced
            || self.vertex_input_tick != current_tick;
        if !record {
            // Dynamic vertex input pipelines omit VK_DYNAMIC_STATE_VERTEX_INPUT_BINDING_STRIDE_EXT and
            // BufferArena sets pass_strides=false for them, so vkCmdBindVertexBuffers2 carries no
            // strides even when extended dynamic state is supported: only vkCmdSetVertexInputEXT gives
            // the host the strides. Check active streams' strides even when only VertexBuffers changed
            // (address-only changes skip rebuilding and recording vkCmdSetVertexInputEXT).
            let regs = &*maxwell3d.regs;
            record = vertex_input_stride_changed(
                self.input_stride_streams,
                &self.input_strides,
                |stream| regs.vertex_streams[stream].stride(),
            );
        }
        if !record && !self.verify_vertex_input {
            return;
        }

        let max_attributes =
            (NUM_VERTEX_ATTRIBUTES as u32).min(self.device.get_max_vertex_input_attributes());
        let max_bindings =
            (NUM_VERTEX_ARRAYS as u32).min(self.device.get_max_vertex_input_bindings());

        if !record {
            // NX2EMU_FAST_DRAW_VERIFY: no dirty flag asked for it, so the vertex input recorded
            // last must be what the registers give.
            let state = self.build_vertex_input(&maxwell3d.regs, max_attributes, max_bindings);
            if self.vertex_input_recorded && !state.same_state(&self.recorded_vertex_input) {
                self.fast_draw_stats.vertex_input_mismatches += 1;
            }
            return;
        }
        const VERTEX_INPUT_CLEAR_MASK: Flags = {
            let mut f = Flags::ZERO;
            f.set(Dirty::VertexInput as usize);
            let mut i = 0;
            while i < NUM_VERTEX_ATTRIBUTES {
                f.set(Dirty::VertexAttribute0 as usize + i);
                i += 1;
            }
            let mut i = 0;
            while i < NUM_VERTEX_ARRAYS {
                f.set(Dirty::VertexBinding0 as usize + i);
                i += 1;
            }
            f
        };
        maxwell3d.dirty.flags.and_not_assign(VERTEX_INPUT_CLEAR_MASK);

        // The state these registers built before, recorded by reference instead of built and copied
        // into the command again (jpkto/the upstream reference e7581fa9f6).
        let regs = &*maxwell3d.regs;
        let key = self.vertex_input_key_of(regs, max_attributes, max_bindings);
        self.input_strides = key.strides;
        self.input_stride_streams = 0;
        for attribute in &regs.vertex_attrib_format[..max_attributes as usize] {
            let binding = attribute.buffer();
            if attribute.constant() == 0 && binding < max_bindings {
                self.input_stride_streams |= 1 << binding;
            }
        }
        let hash = key.hash();
        let state = match self.vertex_input_cache.find(&key, hash) {
            Some(state) => {
                if self.fast_draw_verify {
                    // The key must hold everything the build reads.
                    let built = self.build_vertex_input(regs, max_attributes, max_bindings);
                    if !built.same_state(&state) {
                        self.fast_draw_stats.vertex_input_mismatches += 1;
                    }
                }
                state
            }
            None => {
                let state = Arc::new(self.build_vertex_input(regs, max_attributes, max_bindings));
                self.vertex_input_cache.insert(&key, hash, state.clone());
                state
            }
        };
        if self.fast_draw_verify {
            self.recorded_vertex_input = (*state).clone();
            self.vertex_input_recorded = true;
        }

        let already_bound = self.vertex_input_synced
            && self.vertex_input_tick == current_tick
            && self.last_vertex_input_state.as_ref().is_some_and(|prev| Arc::ptr_eq(prev, &state));
        self.vertex_input_synced = true;
        self.vertex_input_tick = current_tick;
        if already_bound {
            return;
        }
        self.last_vertex_input_state = Some(Arc::clone(&state));
        self.scheduler.record(move |cmdbuf| {
            cmdbuf.set_vertex_input_ext(&state.bindings, &state.attributes);
        });
    }

    fn vertex_input_key_of(
        &self,
        regs: &Regs,
        max_attributes: u32,
        max_bindings: u32,
    ) -> VertexInputKey {
        let mut key = VertexInputKey {
            num_attributes: max_attributes,
            num_bindings: max_bindings,
            ..Default::default()
        };
        for index in 0..max_attributes as usize {
            key.attributes[index] = regs.vertex_attrib_format[index].hex;
        }
        for binding in 0..max_bindings as usize {
            let stream = &regs.vertex_streams[binding];
            key.strides[binding] = stream.stride();
            key.divisors[binding] = stream.frequency;
            key.instanced |=
                u32::from(regs.vertex_stream_instances.is_instancing_enabled(binding)) << binding;
            key.repacked |=
                u32::from(self.buffer_cache_runtime.is_vertex_repacked(binding as u32)) << binding;
        }
        key
    }

    fn build_vertex_input(
        &self,
        regs: &Regs,
        max_attributes: u32,
        max_bindings: u32,
    ) -> VertexInputState {
        let mut state = VertexInputState::default();
        for index in 0..max_attributes {
            let attribute = &regs.vertex_attrib_format[index as usize];
            let binding = attribute.buffer();
            if attribute.constant() != 0 || binding >= max_bindings {
                continue;
            }
            let offset = attribute.offset();
            let repacked = self.buffer_cache_runtime.is_vertex_repacked(binding) && offset >= 65;
            state.attributes.push(
                vk::VertexInputAttributeDescription2EXT::default()
                    .location(index)
                    .binding(binding)
                    .format(maxwell_to_vk::vertex_format(
                        &self.device,
                        attribute.r#type(),
                        attribute.size(),
                    ))
                    .offset(offset + if repacked { 3 } else { 0 }),
            );
        }

        for binding in 0..max_bindings {
            let input_binding = &regs.vertex_streams[binding as usize];
            let is_instanced = regs.vertex_stream_instances.is_instancing_enabled(binding as usize);
            state.bindings.push(
                vk::VertexInputBindingDescription2EXT::default()
                    .binding(binding)
                    .stride(if self.buffer_cache_runtime.is_vertex_repacked(binding) {
                        72
                    } else {
                        input_binding.stride()
                    })
                    .input_rate(if is_instanced {
                        vk::VertexInputRate::INSTANCE
                    } else {
                        vk::VertexInputRate::VERTEX
                    })
                    .divisor(if is_instanced { input_binding.frequency } else { 1 }),
            );
        }
        state
    }
}

/// Channels. The query cache keeps nothing of its own for a channel.
impl RasterizerVulkan {
    pub fn initialize_channel(
        &mut self,
        channel_id: i32,
        maxwell3d: &mut Maxwell3D,
        gpu_memory: &Arc<MemoryManager>,
    ) {
        self.texture_cache.create_channel(channel_id, gpu_memory);
        self.buffer_cache.create_channel(channel_id);
        self.pipeline_cache.create_channel(channel_id);
        self.state_tracker.setup_tables(maxwell3d);
        let mut writes = Box::new(nx2_render_view::Writes::new());
        writes.set_key_mask(self.vulkan_key_mask);
        maxwell3d.render_view_writes = Some(writes);
    }

    pub fn bind_channel(&mut self, channel_id: i32, maxwell3d: &mut Maxwell3D) {
        self.pending_channel_flags = std::ptr::null_mut();
        self.drain_render_follower();
        self.sync_render_view_into_engine(channel_id, maxwell3d);
        self.last_repack_engine = std::ptr::null();
        self.unlent_vb_engine = std::ptr::null();
        self.vertex_input_synced = false;
        self.uniform_writes_lost = true;
        self.texture_cache_runtime.end_depth_feedback();
        self.texture_cache.bind_to_channel(channel_id);
        self.buffer_cache.bind_to_channel(channel_id);
        self.pipeline_cache.bind_to_channel(channel_id);
        self.state_tracker.change_channel(maxwell3d);
        self.state_tracker.invalidate_state();
        self.bound_channel_id = channel_id;
    }

    pub fn release_channel(&mut self, channel_id: i32) {
        if channel_id == self.bound_channel_id {
            self.pending_channel_flags = std::ptr::null_mut();
        }
        self.drain_render_follower();
        if self.active_render_view.as_ref().is_some_and(|(id, _, _)| *id == channel_id) {
            self.active_render_view = None;
        }
        self.render_views.remove(&channel_id);
        if channel_id == self.bound_channel_id {
            self.state_tracker.clear_channel();
            self.last_repack_engine = std::ptr::null();
            self.unlent_vb_engine = std::ptr::null();
            self.vertex_input_synced = false;
            self.bound_channel_id = -1;
        }
        self.texture_cache.erase_channel(channel_id);
        self.buffer_cache.erase_channel(channel_id);
        self.pipeline_cache.erase_channel(channel_id);
    }

    #[must_use]
    pub fn bound_channel_id(&self) -> i32 {
        self.bound_channel_id
    }
}

/// Merges `start_flags` and `dirty & forwarded` into `raised`, and clears forwarded bits in
/// `dirty`, across all 256 packed dirty bits.
#[inline(always)]
fn commit_unlent_draw_flags(
    raised: &mut Flags,
    dirty: &mut Flags,
    start_flags: Flags,
    forwarded: Flags,
) {
    let d = *dirty;
    raised.or_assign(start_flags.or(d.and(forwarded)));
    *dirty = d.and_not(forwarded);
}

/// Raises forwarded dirty flags into `raised` and clears forwarded bits in `dirty` except the
/// four state flags preserved across unlent clears.
#[inline(always)]
fn commit_unlent_clear_flags(raised: &mut Flags, dirty: &mut Flags, forwarded: Flags) {
    const CLEAR_PRESERVE: Flags = {
        let mut f = Flags::ZERO;
        f.set(common_dirty::Shaders as usize);
        f.set(common_dirty::VertexBuffers as usize);
        f.set(Dirty::VertexInput as usize);
        f.set(Dirty::ViewportSwizzles as usize);
        f
    };
    let d = *dirty;
    raised.or_assign(d.and(forwarded));
    *dirty = d.and_not(forwarded.and_not(CLEAR_PRESERVE));
}

#[cfg(test)]
mod flag_vector_tests {
    use super::*;

    #[test]
    fn packed_flag_helpers_match_scalar_bit_for_bit() {
        let mut forwarded = Flags::ZERO;
        let mut dirty_start = Flags::ZERO;
        let mut dirty_end = Flags::ZERO;
        let mut raised_init = Flags::ZERO;
        for i in 0..256 {
            forwarded.set_to(i, (i * 7 + 3) % 5 != 0);
            dirty_start.set_to(i, (i * 11 + 1) % 3 == 0);
            dirty_end.set_to(i, (i * 13 + 5) % 4 != 0);
            raised_init.set_to(i, (i * 17 + 2) % 7 == 0);
        }
        // Test draw path.
        let mut expected_start = Flags::ZERO;
        for i in 0..256 {
            expected_start.set_to(i, dirty_start.get(i) & forwarded.get(i));
        }
        let got_start = dirty_start.and(forwarded);
        assert_eq!(got_start, expected_start);

        let mut expected_raised = raised_init;
        let mut expected_dirty = dirty_end;
        for i in 0..256 {
            let f = forwarded.get(i);
            let d = expected_dirty.get(i);
            expected_raised.set_to(i, expected_raised.get(i) | expected_start.get(i) | (d & f));
            expected_dirty.set_to(i, d & !f);
        }
        let mut got_raised = raised_init;
        let mut got_dirty = dirty_end;
        commit_unlent_draw_flags(&mut got_raised, &mut got_dirty, got_start, forwarded);
        assert_eq!(got_raised, expected_raised);
        assert_eq!(got_dirty, expected_dirty);

        // Test clear path.
        let mut expected_clear_raised = raised_init;
        let mut expected_clear_dirty = dirty_end;
        for i in 0..256 {
            if forwarded.get(i) {
                expected_clear_raised
                    .set_to(i, expected_clear_raised.get(i) | expected_clear_dirty.get(i));
                if i != common_dirty::Shaders as usize
                    && i != common_dirty::VertexBuffers as usize
                    && i != Dirty::VertexInput as usize
                    && i != Dirty::ViewportSwizzles as usize
                {
                    expected_clear_dirty.clear(i);
                }
            }
        }
        let mut got_clear_raised = raised_init;
        let mut got_clear_dirty = dirty_end;
        commit_unlent_clear_flags(&mut got_clear_raised, &mut got_clear_dirty, forwarded);
        assert_eq!(got_clear_raised, expected_clear_raised);
        assert_eq!(got_clear_dirty, expected_clear_dirty);
    }
}
