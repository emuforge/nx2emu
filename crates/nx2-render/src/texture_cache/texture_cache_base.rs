//! `video_core/texture_cache/texture_cache_base.h` (upstream reference), with `ChannelSetupCaches` of
//! `video_core/control/channel_state_cache` (.h and .inc), which the texture cache derives from.
//!
//! SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
//! SPDX-License-Identifier: GPL-3.0-or-later
//!
//! The runtime and the engine of the bound channel, which C++ keeps references to, are the first arguments of the functions
//! that reach them. The guest's address space is an `Arc`, so the cache keeps the one that is bound.

use std::collections::VecDeque;
use std::ops::{Deref, DerefMut};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, Weak};

use ash::vk;

use crate::buffer_cache::device_memory_manager::MaxwellDeviceMemoryManager;
use crate::buffer_cache::read_trap_tracker::ReadTrapTracker;
use crate::cache_types::{CacheType, DAddr, DEVICE_PAGESIZE, GPUVAddr};
use crate::common::alignment::u64::{align_down, align_up};
use crate::common::lru_cache::LeastRecentlyUsedCache;
use crate::common::page_hash::PageMap;
use crate::common::scratch_buffer::ScratchBuffer;
use crate::common::slot_vector::SlotVector;
use crate::common::thread_worker::ThreadWorker;
use crate::delayed_destruction_ring::DelayedDestructionRing;
use crate::fermi_2d;
use crate::memory_manager::MemoryManager;
use crate::page_filter::{ActivePageFilter, ActivePageRefCounts, PageFilter};
use crate::renderer_vulkan::vk_staging_buffer_pool::StagingBufferRef;
use crate::renderer_vulkan::vk_texture_cache::{
    AsyncBuffer, Framebuffer, Image, ImageAlloc, ImageView, Runtime, Sampler, TextureCacheParams,
    TextureCacheRuntime,
};
use crate::renderer_vulkan::{FastHashMap, FastHashSet};
use crate::surface::PixelFormat;
use crate::texture_cache::descriptor_table::{DescriptorTable, Snapshot};
use crate::texture_cache::image_base::{ImageBase, ImageFlagBits, SAMPLING_CHANGE_SERIAL};
use crate::texture_cache::image_info::ImageInfo;
use crate::texture_cache::image_view_base::NullImageViewParams;
use crate::texture_cache::image_view_info::ImageViewInfo;
use crate::texture_cache::image_view_slots::ImageViewSlots;
use crate::texture_cache::pending_download::{PendingImageDownload, RetiredImage};
use crate::texture_cache::render_targets::RenderTargets;
use crate::texture_cache::sampled_views::sampled_views_change;
use crate::texture_cache::stale_pages::{NativeOrderRanges, StalePages};
use crate::texture_cache::types::*;
use crate::texture_cache::util::RenderTargetClip;
use crate::texture_cache::writeback_ranges::{self, TickedRanges};
use crate::textures::texture::{TICEntry, TSCEntry};
use crate::textures::unswizzle_worker::UnswizzleWorker;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DepthFeedback {
    #[default]
    None,
    Capture,
    Reuse,
}

/// What TextureCacheRuntime::DefineRecycledContents did with a pooled image whose first use
/// defines none of it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecycledFill {
    /// Given zeros
    Zeroed,
    /// Already initialized: it had contents of its own, nothing was done
    HadContents,
    /// Only its layout: no clear for its format and no zeros could be given
    Left,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ImageViewInOut {
    pub index: u32,
    pub blacklist: bool,
    pub id: ImageViewId,
}

/// A compute dispatch's texture and sampler pools, as its engine held them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ComputePools {
    pub tic: GPUVAddr,
    pub tic_limit: u32,
    pub tsc: GPUVAddr,
    pub tsc_limit: u32,
    pub linked_tsc: bool,
}

/// A texture handle word a draw read, and where.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TextureHandleRead {
    pub address: GPUVAddr,
    pub raw: u32,
}

/// `SampledTextureMemo::Entry`. A device address stands for each host pointer.
#[derive(Clone, Copy, Debug, Default)]
pub struct SampledTextureMemoEntry {
    pub handle_address: GPUVAddr,
    /// The handle word in host memory
    pub handle_host: Option<DAddr>,
    pub tic_host: Option<DAddr>,
    pub tsc_host: Option<DAddr>,
    pub tic: TICEntry,
    pub tsc: TSCEntry,
    /// The handle word
    pub raw: u32,
    /// The texture header index the handle gives
    pub view_index: u32,
    /// The clamped TIC table index bound_ids[] holds
    pub tic_index: u32,
    pub view: ImageViewId,
    pub sampler: SamplerId,
}

/// What a draw's sampled textures were resolved from, kept by the pipeline that drew them. The
/// next draw with the same pipeline resolves its textures from it (resolve_memoized_textures) while
/// every byte they came from is the same: the handle words, the texture and sampler descriptors
/// and the tables, mappings and views behind them.
#[derive(Clone, Debug, Default)]
pub struct SampledTextureMemo {
    pub entries: Vec<SampledTextureMemoEntry>,
    /// The address space the pointers belong to
    pub memory: Option<usize>,
    /// The channel's table the views were read from
    pub image_table: Option<usize>,
    /// MemoryManager::HostPointerSerial
    pub host_serial: u64,
    /// DescriptorTable::changes of both tables
    pub image_changes: u64,
    pub sampler_changes: u64,
    /// The sampler binding the handles were split with
    pub via_header_index: bool,
    pub valid: bool,
    /// Draws in a row that did not find the memo good
    pub misses: u32,
}

/// What the worker of an `AsyncDecodeContext` writes.
#[derive(Default)]
pub struct AsyncDecodeData {
    pub decoded_data: ScratchBuffer<u8>,
    pub copies: Vec<BufferImageCopy>,
    /// No host memory for the result: nothing to upload.
    pub failed: bool,
}

/// Shared with the worker, where C++ gives it a pointer to one that the cache owns.
pub struct AsyncDecodeContext {
    pub image_id: ImageId,
    pub data: Mutex<AsyncDecodeData>,
    pub complete: AtomicBool,
    /// The image was deleted meanwhile: drop the result (GPU thread only).
    pub cancelled: AtomicBool,
}

pub type TextureCacheGPUMap = PageMap<u64, Vec<ImageId>>;

/// The flags of `maxwell3d->dirty` that deleting or scaling an image sets. It happens where the rasterizer has no engine at
/// hand (`TickFrame`, unmapped memory), so the channel keeps them until the cache next has its engine
/// (`apply_dirty_render_targets`). Outside the cache they are read with `render_targets_dirty`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RenderTargetsDirty {
    pub render_targets: bool,
    pub color_buffers: [bool; NUM_RT],
    pub zeta_buffer: bool,
}

pub struct TextureCacheChannelInfo {
    // ChannelInfo
    pub gpu_memory: Arc<MemoryManager>,
    pub dirty: RenderTargetsDirty,

    pub graphics_image_table: DescriptorTable<TICEntry, ImageViewId>,
    pub graphics_sampler_table: DescriptorTable<TSCEntry, SamplerId>,
    pub compute_image_table: DescriptorTable<TICEntry, ImageViewId>,
    pub compute_sampler_table: DescriptorTable<TSCEntry, SamplerId>,

    pub(crate) image_views: FastHashMap<TICEntry, ImageViewId>,
    pub(crate) samplers: FastHashMap<TSCEntry, SamplerId>,

    /// Indices into `gpu_page_table_storage`, which C++ points into.
    pub gpu_page_table: usize,
    pub sparse_page_table: usize,
}

impl TextureCacheChannelInfo {
    pub fn new(gpu_memory: Arc<MemoryManager>) -> Self {
        Self {
            gpu_memory,
            dirty: RenderTargetsDirty::default(),
            graphics_image_table: DescriptorTable::default(),
            graphics_sampler_table: DescriptorTable::default(),
            compute_image_table: DescriptorTable::default(),
            compute_sampler_table: DescriptorTable::default(),
            image_views: FastHashMap::default(),
            samplers: FastHashMap::default(),
            gpu_page_table: usize::MAX,
            sparse_page_table: usize::MAX,
        }
    }
}

/// `ChannelSetupCaches::AddressSpaceRef`
pub struct AddressSpaceRef {
    pub ref_count: usize,
    pub storage_id: usize,
    /// nvdrv owns the memory manager and destroys it when the address space is closed.
    pub owner: Weak<MemoryManager>,
}

/// `rasterizer->FlushRegion`, which `MemoryManager::ReadBlock` calls first. The buffer and query caches write back what the
/// host GPU wrote with the same scheduler and pools as the texture cache's runtime has, so they get them from it.
pub trait RasterizerFlush {
    fn flush_region(
        &mut self,
        runtime: &mut Runtime<'_>,
        addr: DAddr,
        size: usize,
        which: CacheType,
    );
}

impl Deref for Runtime<'_> {
    type Target = TextureCacheRuntime;
    fn deref(&self) -> &TextureCacheRuntime {
        self.this
    }
}

impl DerefMut for Runtime<'_> {
    fn deref_mut(&mut self) -> &mut TextureCacheRuntime {
        self.this
    }
}

/// The functions of the runtime and of its images, with what C++ stores references to filled in.
impl Runtime<'_> {
    /// `flush_region` is `Option<&'a mut dyn RasterizerFlush>`: out of the runtime while it runs, as it gets the runtime.
    pub fn flush_region(&mut self, addr: DAddr, size: usize, which: CacheType) {
        let Some(flush) = self.flush.take() else { return };
        flush.flush_region(self, addr, size, which);
        self.flush = Some(flush);
    }

    pub fn finish(&mut self) {
        self.this.finish(self.scheduler, self.state_tracker);
    }

    pub fn upload_staging_buffer(&mut self, size: usize, deferred: bool) -> StagingBufferRef {
        self.this.upload_staging_buffer(
            self.scheduler,
            self.memory_allocator,
            self.staging_pool,
            size,
            deferred,
        )
    }

    pub fn download_staging_buffer(&mut self, size: usize, deferred: bool) -> StagingBufferRef {
        self.this.download_staging_buffer(
            self.scheduler,
            self.memory_allocator,
            self.staging_pool,
            size,
            deferred,
        )
    }

    pub fn free_deferred_staging_buffer(&mut self, buffer: &mut StagingBufferRef) {
        self.this.free_deferred_staging_buffer(self.scheduler, self.staging_pool, buffer);
    }

    pub fn memory_pressure_events(&self) -> u32 {
        self.this.memory_pressure_events(self.memory_allocator)
    }

    pub fn failed_images(&self) -> u32 {
        self.this.failed_images(self.memory_allocator)
    }

    pub fn take_spilled_bytes(&self) -> u64 {
        self.this.take_spilled_bytes(self.memory_allocator)
    }

    pub fn current_tick(&self) -> u64 {
        self.this.current_tick(self.scheduler)
    }

    pub fn is_free(&self, tick: u64) -> bool {
        self.this.is_free(self.scheduler, tick)
    }

    pub fn tick_frame(&mut self) {
        self.this.tick_frame(self.scheduler);
    }

    pub fn barrier_feedback_loop(&mut self) {
        self.this.barrier_feedback_loop(self.scheduler);
    }

    pub fn flush_deferred_clear(&mut self) {
        self.this.flush_deferred_clear(self.scheduler);
    }

    pub fn reinterpret_image(&mut self, dst: &Image, src: &Image, copies: &[ImageCopy]) {
        self.this.reinterpret_image(self.scheduler, self.memory_allocator, dst, src, copies);
    }

    pub fn blit_image(
        &mut self,
        dst_framebuffer: &Framebuffer,
        dst: &ImageView,
        src: &ImageView,
        dst_region: &Region2D,
        src_region: &Region2D,
        filter: fermi_2d::Filter,
        operation: fermi_2d::Operation,
    ) {
        self.this.blit_image(
            self.scheduler,
            self.state_tracker,
            self.blit_image,
            dst_framebuffer,
            dst,
            src,
            dst_region,
            src_region,
            filter,
            operation,
        );
    }

    pub fn convert_image(&mut self, dst: &Framebuffer, dst_view: &ImageView, src_view: &ImageView) {
        self.this.convert_image(
            self.scheduler,
            self.state_tracker,
            self.blit_image,
            dst,
            dst_view,
            src_view,
        );
    }

    pub fn copy_image(&mut self, dst: &Image, src: &Image, copies: &[ImageCopy]) {
        self.this.copy_image(self.scheduler, self.memory_allocator, dst, src, copies);
    }

    pub fn copy_image_msaa(&mut self, dst: &Image, src: &Image, copies: &[ImageCopy]) {
        self.this.copy_image_msaa(
            self.scheduler,
            self.state_tracker,
            self.blit_image,
            self.render_pass_cache,
            dst,
            src,
            copies,
        );
    }

    pub fn retire_depth_image(&mut self, image: &mut Image) {
        self.this.retire_depth_image(self.scheduler, image);
    }

    pub fn retire_transient_images(&mut self, image: &mut Image) {
        self.this.retire_transient_images(self.scheduler, image);
    }

    pub fn accelerate_image_upload(
        &mut self,
        image: &mut Image,
        map: &StagingBufferRef,
        swizzles: &[SwizzleParameters],
        z_start: u32,
        z_count: u32,
    ) {
        self.this.accelerate_image_upload(
            self.scheduler,
            self.state_tracker,
            self.memory_allocator,
            self.staging_pool,
            self.blit_image,
            self.render_pass_cache,
            self.compute_pass_descriptor_queue,
            image,
            map,
            swizzles,
            z_start,
            z_count,
        );
    }

    pub fn accelerate_image_upload_layers(
        &mut self,
        image: &mut Image,
        map: &StagingBufferRef,
        swizzles: &[SwizzleParameters],
        layers: &[u32],
    ) {
        self.this.accelerate_image_upload_layers(
            self.scheduler,
            self.state_tracker,
            self.compute_pass_descriptor_queue,
            image,
            map,
            swizzles,
            layers,
        );
    }

    pub fn copy_image_to_buffer_for_compute(
        &mut self,
        image: &mut Image,
        dst_buffer: vk::Buffer,
        dst_offset: u64,
        dst_size: u64,
    ) -> bool {
        self.this.copy_image_to_buffer_for_compute(
            self.scheduler,
            self.compute_pass_descriptor_queue,
            image,
            dst_buffer,
            dst_offset,
            dst_size,
        )
    }

    pub fn copy_buffer_to_image_from_compute(
        &mut self,
        image: &mut Image,
        src_buffer: vk::Buffer,
        src_offset: u64,
        src_size: u64,
    ) -> bool {
        self.this.copy_buffer_to_image_from_compute(
            self.scheduler,
            self.compute_pass_descriptor_queue,
            image,
            src_buffer,
            src_offset,
            src_size,
        )
    }

    pub fn define_recycled_contents(
        &mut self,
        image: &mut Image,
        may_allocate: bool,
    ) -> RecycledFill {
        self.this.define_recycled_contents(self.scheduler, image, may_allocate)
    }

    pub fn transition_image_layout(&mut self, image: &mut Image) {
        self.this.transition_image_layout(self.scheduler, image);
    }

    pub fn clear_zero_image(&mut self, image: &mut Image) {
        self.this.clear_zero_image(self.scheduler, image);
    }

    /// `Image(runtime, info, gpu_addr, cpu_addr)`
    pub fn new_image(&mut self, info: &ImageInfo, gpu_addr: GPUVAddr, cpu_addr: DAddr) -> Image {
        Image::new(self.this, self.scheduler, self.memory_allocator, info, gpu_addr, cpu_addr)
    }

    /// `~Image`
    pub fn destroy_image(&mut self, image: Image) {
        image.destroy(self.this, self.scheduler, self.memory_allocator);
    }

    pub fn new_image_view(
        &mut self,
        info: &ImageViewInfo,
        image_id: ImageId,
        image: &Image,
    ) -> ImageView {
        ImageView::new(self.this, info, image_id, image)
    }

    pub fn new_buffer_view(
        &mut self,
        info: &ImageInfo,
        view_info: &ImageViewInfo,
        gpu_addr: GPUVAddr,
    ) -> ImageView {
        ImageView::new_buffer(self.this, info, view_info, gpu_addr)
    }

    pub fn new_null_image_view(&mut self) -> ImageView {
        ImageView::new_null(self.this, self.scheduler, self.memory_allocator, &NullImageViewParams)
    }

    pub fn new_sampler(&mut self, tsc: &TSCEntry) -> Sampler {
        Sampler::new(self.this, tsc)
    }

    pub fn new_framebuffer(
        &mut self,
        color_buffers: &[Option<&ImageView>; NUM_RT],
        depth_buffer: Option<&ImageView>,
        key: &RenderTargets,
    ) -> Framebuffer {
        Framebuffer::new(
            self.this,
            self.scheduler,
            self.memory_allocator,
            self.render_pass_cache,
            color_buffers,
            depth_buffer,
            key,
        )
    }

    /// `image.UploadMemory(map, copies)`
    pub fn upload_image(
        &mut self,
        image: &mut Image,
        map: &StagingBufferRef,
        copies: &[BufferImageCopy],
    ) {
        image.upload_memory_staging(
            self.this,
            self.scheduler,
            self.state_tracker,
            self.memory_allocator,
            self.blit_image,
            self.render_pass_cache,
            map,
            copies,
        );
    }

    /// `image.DownloadMemory(map, copies)`
    pub fn download_image(
        &mut self,
        image: &mut Image,
        map: &StagingBufferRef,
        copies: &[BufferImageCopy],
    ) {
        image.download_memory_staging(
            self.this,
            self.scheduler,
            self.state_tracker,
            self.memory_allocator,
            self.staging_pool,
            self.blit_image,
            self.render_pass_cache,
            self.descriptor_pool,
            self.compute_pass_descriptor_queue,
            map,
            copies,
        );
    }

    /// `image.DownloadMemory(buffers, offsets, copies, stencil_low_override)`
    pub fn download_image_buffers(
        &mut self,
        image: &mut Image,
        buffers: &[vk::Buffer],
        offsets: &[usize],
        copies: &[BufferImageCopy],
        stencil_low_override: Option<bool>,
    ) {
        image.download_memory_buffers(
            self.this,
            self.scheduler,
            self.state_tracker,
            self.memory_allocator,
            self.staging_pool,
            self.blit_image,
            self.render_pass_cache,
            self.descriptor_pool,
            self.compute_pass_descriptor_queue,
            buffers,
            offsets,
            copies,
            stencil_low_override,
        );
    }

    /// `image.BackTilesWhole()`
    pub fn back_tiles_whole(&mut self, image: &mut Image) -> bool {
        image.back_tiles_whole(self.scheduler, self.memory_allocator)
    }

    /// `image.BindTiles(rects)`
    pub fn bind_tiles(&mut self, image: &mut Image, rects: &[LevelRect]) -> bool {
        image.bind_tiles(self.scheduler, self.memory_allocator, rects)
    }

    /// `image.BindLayers(layers)`
    pub fn bind_layers(&mut self, image: &mut Image, layers: &[u32]) -> Vec<u32> {
        image.bind_layers(self.scheduler, self.memory_allocator, layers)
    }

    /// `image.ScaleUp(ignore)`
    pub fn scale_up_image(&mut self, image: &mut Image, ignore: bool) -> bool {
        image.scale_up(
            self.this,
            self.scheduler,
            self.state_tracker,
            self.memory_allocator,
            self.blit_image,
            self.render_pass_cache,
            ignore,
        )
    }

    /// `image.ScaleDown(ignore)`
    pub fn scale_down_image(&mut self, image: &mut Image, ignore: bool) -> bool {
        image.scale_down(
            self.this,
            self.scheduler,
            self.state_tracker,
            self.memory_allocator,
            self.blit_image,
            self.render_pass_cache,
            ignore,
        )
    }
}

/// Address shift for caching images into a hash table
pub(super) const TEXTURE_PAGEBITS: u64 = 20;

/// Enables debugging features to the texture cache
pub(super) const ENABLE_VALIDATION: bool = TextureCacheParams::ENABLE_VALIDATION;
/// True when some copies have to be emulated
pub(super) const HAS_EMULATED_COPIES: bool = TextureCacheParams::HAS_EMULATED_COPIES;
/// True when the API can provide info about the memory of the device.
pub(super) const HAS_DEVICE_MEMORY_INFO: bool = TextureCacheParams::HAS_DEVICE_MEMORY_INFO;
/// True when the API can do asynchronous texture downloads.
pub(super) const IMPLEMENTS_ASYNC_DOWNLOADS: bool = TextureCacheParams::IMPLEMENTS_ASYNC_DOWNLOADS;

pub(super) const UNSET_CHANNEL: usize = usize::MAX;

pub(super) const KIB: u64 = 1 << 10;
pub(super) const MIB: u64 = 1 << 20;
pub(super) const GIB: u64 = 1 << 30;

pub(super) const TARGET_THRESHOLD: i64 = 4 * GIB as i64;

pub(super) const DEFAULT_EXPECTED_MEMORY: i64 = (GIB + 125 * MIB) as i64;
pub(super) const DEFAULT_CRITICAL_MEMORY: i64 = (GIB + 625 * MIB) as i64;
/// The most device memory the collector lets the cache fill before it collects in earnest on
/// cards up to 8 GiB; larger ones 5/8 of the driver's budget (apply_threshold_overrides).
pub(super) const MAX_CRITICAL_MEMORY: u64 = 5 * GIB;
pub(super) const GC_EMERGENCY_COUNTS: usize = 2;

pub(super) const LAYER_UPLOAD_MIN_SIZE: u32 = 64 << 20;
/// Smallest plain array whose layers are uploaded one at a time when only some are dirty.
pub(super) const PLAIN_ARRAY_UPLOAD_MIN_SIZE: u32 = 32 << 20;
pub(super) const LARGE_SCRATCH_CAPACITY: usize = 64 << 20;

pub(super) const OVERLAP_PAGE_BITS: u32 = 12;
pub(super) const RENDER_TARGET_VIEW_CACHE_SIZE: usize = 32;
pub(super) const TICKS_TO_DESTROY: usize = 8;

pub(super) struct PendingUnswizzle {
    pub image_id: ImageId,
    pub info: ImageInfo,
    pub current_offset: usize,
    pub total_size: usize,
    /// Set when `initialized` is.
    pub staging_buffer: Option<AsyncBuffer>,
    pub last_submitted_offset: usize,
    pub bytes_per_slice: usize,
    pub initialized: bool,
}

#[derive(Clone, Copy)]
pub(super) struct BlitImages {
    pub dst_id: ImageId,
    pub src_id: ImageId,
    pub dst_format: PixelFormat,
    pub src_format: PixelFormat,
}

/// Where the guest CPU writes into GPU-written memory that were collected but not applied yet
/// come from (as BufferCache::SetPendingCpuWrites): the collector's write-backs must not write
/// over them.
pub type PendingCpuWrites = Box<dyn Fn(&mut dyn FnMut(DAddr, usize)) + Send>;

pub type ImageSnapshot = Snapshot<TICEntry>;
pub type SamplerSnapshot = Snapshot<TSCEntry>;

/// Images created, deleted and created from overlapping ones (joins), invalidations of every
/// channel's TIC tables, and TIC or TSC tables moved, since the last call.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Churn {
    pub created: u64,
    pub deleted: u64,
    pub joins: u64,
    pub invalidations: u64,
    pub refreshes: u64,
}

#[derive(Clone, Copy)]
pub(super) struct PendingRenderTarget {
    pub image_id: ImageId,
    pub view_info: ImageViewInfo,
    pub info: ImageInfo,
    pub gpu_addr: GPUVAddr,
    pub rt_cache_idx: usize,
    pub rt_layer_override: i32,
    pub uses_native_tiling: bool,
    pub can_cache: bool,
}

impl Default for PendingRenderTarget {
    fn default() -> Self {
        Self {
            image_id: ImageId::default(),
            view_info: ImageViewInfo::default(),
            info: ImageInfo::default(),
            gpu_addr: 0,
            rt_cache_idx: 0,
            rt_layer_override: -1,
            uses_native_tiling: false,
            can_cache: false,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct ImageViewTicSlot {
    pub channel: usize,
    pub index: u32,
    pub compute: bool,
}

#[derive(Clone, Default)]
pub(super) struct ImageViewTicSlots {
    pub slots: Vec<ImageViewTicSlot>,
    pub overflowed: bool,
}

impl ImageViewTicSlots {
    pub const MAX_TRACKED_SLOTS: usize = 16;
}

#[derive(Clone, Copy)]
pub(super) struct RenderTargetViewCacheEntry {
    pub gpu_memory: Option<usize>,
    pub host_serial: u64,
    pub structure_serial: u64,
    pub view_removal_serial: u64,
    pub gpu_addr: GPUVAddr,
    pub format: PixelFormat,
    pub r#type: ImageType,
    pub resources: SubresourceExtent,
    pub size: Extent3D,
    pub block: Extent3D,
    pub pitch: u32,
    pub layer_stride: u32,
    pub num_samples: u32,
    pub tile_width_spacing: u32,
    pub rt_layer_override: i32,
    pub uses_native_tiling: bool,
    pub maxwell_gob_layout: bool,
    pub rescaleable: bool,
    pub downscaleable: bool,
    pub view_id: ImageViewId,
}

impl Default for RenderTargetViewCacheEntry {
    fn default() -> Self {
        Self {
            gpu_memory: None,
            host_serial: 0,
            structure_serial: 0,
            view_removal_serial: 0,
            gpu_addr: 0,
            format: PixelFormat::Invalid,
            r#type: ImageType::E1D,
            resources: SubresourceExtent::default(),
            size: Extent3D::default(),
            block: Extent3D::default(),
            pitch: 0,
            layer_stride: 0,
            num_samples: 0,
            tile_width_spacing: 0,
            rt_layer_override: -1,
            uses_native_tiling: false,
            maxwell_gob_layout: false,
            rescaleable: false,
            downscaleable: false,
            view_id: ImageViewId::default(),
        }
    }
}

/// Device byte ranges [begin, end) of a write-back that newer data owns.
pub(super) type KeepRanges = Vec<(DAddr, DAddr)>;

/// Collector write-backs waiting for the GPU: written to guest
/// memory once their command buffer is done, except bytes the guest writes first; dropped if
/// the memory is unmapped first. Their pages stay write-tracked meanwhile.
pub(super) struct AsyncOverlapDownload {
    pub gpu_tick: u64,
    pub gpu_addr: GPUVAddr,
    pub cpu_addr: DAddr,
    pub size: u64,
    pub info: ImageInfo,
    pub copies: Vec<BufferImageCopy>,
    pub map: StagingBufferRef,
    pub cancelled: bool,
    pub keep: KeepRanges,
    /// The modification tick of the data each kept range holds instead (newer images', or
    /// past the cache's tick for the guest's writes).
    pub keep_ticks: TickedRanges,
    /// Modification tick of the written-back image's contents.
    pub tick: u64,
    /// The image's address space: gpu_addr is in it, whichever channel is bound on landing.
    pub address_space: usize,
    pub gob_view: bool,
}

impl writeback_ranges::Download for AsyncOverlapDownload {
    fn cpu_addr(&self) -> DAddr {
        self.cpu_addr
    }
    fn size(&self) -> u64 {
        self.size
    }
    fn tick(&self) -> u64 {
        self.tick
    }
    fn keep(&mut self) -> (&mut Vec<(DAddr, DAddr)>, &mut TickedRanges) {
        (&mut self.keep, &mut self.keep_ticks)
    }
}

/// The same write-backs by byte range, per page they touch (a few each, cap_page_records):
/// small targets share pages, and a page-wide skip dropped a neighbour's data with them
/// (black UI boxes).
#[derive(Clone, Copy)]
pub(super) struct WritebackRange {
    pub begin: DAddr,
    pub end: DAddr,
    pub tick: u64,
    /// An image dropped without a write-back: newer, but its data is gone
    pub lost: bool,
}

impl writeback_ranges::Record for WritebackRange {
    fn begin(&self) -> DAddr {
        self.begin
    }
    fn end(&self) -> DAddr {
        self.end
    }
    fn tick(&self) -> u64 {
        self.tick
    }
    fn lost(&self) -> bool {
        self.lost
    }
}

/// The four cases of tc_recycled_defined.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum RecycledCase {
    StaleSkip,
    MemoryBackoff,
    LayersNoMemory,
    UploadNoMemory,
}

#[derive(Clone, Copy, Default)]
pub(super) struct BufferDownload {
    pub address: GPUVAddr,
    pub size: usize,
    pub data_offset: usize,
    pub row_bytes: usize,
    pub row_pitch: usize,
    pub rows: u32,
}

pub(super) type PendingDownload = PendingImageDownload<Image>;

/// Deleted images on runtimes that report GPU progress (CurrentTick, IsFree): destroyed, with
/// their device memory, as soon as the GPU is past them rather than TICKS_TO_DESTROY frames
/// later. While the collector deletes dozens a frame, eight frames of them held 1-1.5 GB of
/// VRAM above its threshold (title 1 on an 8 GB card: 6.6-7.0 GB in use against 5 GiB).
pub(super) struct GpuSentencedImage {
    pub tick: u64,
    pub bytes: u64,
    pub image: Image,
}

/// Queued downloads can land before later GPU work using the image completes.
pub(super) struct RetainedImageKeeper {
    pub tick: u64,
    pub image: RetiredImage<Image>,
}

#[derive(Clone, Copy, Default)]
pub(super) struct FreeGuardStats {
    pub retained_held: u64,
    pub landed_early: u64,
    pub freed_early: u64,
    pub unswizzle_dropped: u64,
}

#[derive(Default)]
pub(super) struct KeptViewRange {
    pub indices: Vec<u32>,
    pub ids: Vec<ImageViewId>,
    /// Shared with the caller, which goes on using the cache while it has it.
    pub distinct: Arc<Vec<ImageViewInOut>>,
    pub headers: ImageSnapshot,
    pub frame: u64,
    /// Set only when `distinct` needs no preparing
    pub sampling_serial: Option<u64>,
    /// New whenever `ids` are
    pub fill_serial: u64,
    pub removal_serial: u64,
    pub image_changes: u64,
    pub epoch: u64,
    pub image_table: Option<usize>,
    pub memory: Option<usize>,
}

#[derive(Clone, Copy)]
pub(super) struct JoinCopy {
    pub is_alias: bool,
    pub id: ImageId,
}

/// Compact storage for GPU-modified page ranges of an image (inline for 99%+ non-sparse images).
pub(super) enum ModifiedRanges {
    One(u64, u64),
    Many(Vec<(u64, u64)>),
}

/// Entry in `TextureCache::rt_history` tracking a render or depth target written during a draw.
#[derive(Clone, Copy, Debug)]
pub(super) struct RtHistoryEntry {
    pub image_id: ImageId,
    pub gpu_addr: GPUVAddr,
    pub format: PixelFormat,
    pub width: u32,
    pub height: u32,
    pub first_written_frame: u64,
}

pub struct TextureCache {
    // ChannelSetupCaches
    pub(super) current_channel_id: usize,
    pub(super) current_address_space: usize,
    pub(super) gpu_memory: Option<Arc<MemoryManager>>,
    pub(super) channel_storage: Vec<TextureCacheChannelInfo>,
    pub(super) free_channel_ids: VecDeque<usize>,
    pub(super) channel_map: FastHashMap<i32, usize>,
    pub(super) active_channel_ids: Vec<usize>,
    pub(super) address_spaces: FastHashMap<usize, AddressSpaceRef>,

    /// Device pages this cache ever registered objects on (InnerInvalidation skips the rest).
    pub page_filter: Arc<PageFilter>,
    /// Device pages currently covered by a GPU-modified image (used by the split front).
    pub gpu_modified_page_filter: Arc<ActivePageFilter>,
    pub(super) gpu_modified_page_counts: ActivePageRefCounts,
    pub(super) gpu_modified_ranges: FastHashMap<ImageId, ModifiedRanges>,
    /// Tracks images currently marked `BadOverlap` so low-pressure GC skips the full LRU scan
    /// when no bad-overlap images exist.
    pub(super) bad_overlap_ids: FastHashMap<ImageId, ()>,

    // Periodic statistics (TickFrame).
    pub(super) gc_deletes: u64,
    pub(super) gc_costly_deletes: u64,
    /// Evictions that downloaded the image first (a full GPU wait)
    pub(super) gc_download_deletes: u64,
    pub(super) async_decodes_queued: u64,
    pub(super) images_created: u64,
    /// Image contents uploaded from guest memory (last 600 frames)
    pub(super) images_uploaded: u64,
    /// Guest bytes those uploads read
    pub(super) uploaded_bytes: u64,
    /// Largest of them
    pub(super) largest_upload: u64,
    /// Of them, uploads of only the written layers
    pub(super) layer_uploads: u64,
    pub(super) native_thresholds_applied: bool,
    pub(super) native_critical_memory: u64,
    pub(super) native_expected_memory: u64,
    pub(super) budget_check_frames: u64,
    /// Usage under which the collector keeps recently used images (EvictionAge): the driver's
    /// budget less the out-of-memory and block slack margins, within the host's commit bound.
    /// Not less the base margin too: a Mario Kart World race on a 7.6 GB budget then reached it
    /// (6.48 GB) and the collector deleted ~40 recently used images a frame again; images that
    /// do not fit add to the out-of-memory margin.
    pub(super) retention_limit: u64,
    /// The lowest driver budget read lately (RetentionBudget)
    pub(super) retention_budget: u64,
    /// Allocator pressure events already answered
    pub(super) seen_pressure_events: u32,
    /// Images the allocator could not make, already collected for
    pub(super) seen_failed_images: u32,
    /// Extra room under the budget after images did not fit
    pub(super) pressure_margin: u64,
    /// Frames since the last such image
    pub(super) pressure_quiet_frames: u64,
    /// Extra room for allocator block space the driver counts as used
    pub(super) slack_margin: u64,
    // Device-local memory the allocator placed in host memory (heap over budget): see TickFrame.
    /// Extra room for it, sized to what spilled (at most 768 MiB)
    pub(super) spill_margin: u64,
    /// Spilled in the current window
    pub(super) spill_window_bytes: u64,
    /// frame_tick the current window began at
    pub(super) spill_window_start: u64,
    /// Frames since the last spill
    pub(super) spill_quiet_frames: u64,
    /// frame_tick of the first forced collect of this episode + 1
    pub(super) spill_collect_tick: u64,
    /// Forced collects in this episode
    pub(super) spill_forced_collects: u32,
    /// frame_tick of the last forced collect
    pub(super) spill_last_collect: u64,
    pub(super) astc_opaque_images: u64,
    pub(super) astc_alpha_images: u64,
    pub(super) astc_scan_buffer: ScratchBuffer<u8>,
    pub(super) images_deleted: u64,
    pub(super) scale_epoch: u64,

    pub(super) pending_cpu_writes: Option<PendingCpuWrites>,

    /// Per image view, the (channel, descriptor) entries of the channels' image_views maps that
    /// point to it. Deleting an image erased them by scanning every map (title 1: ~5,000 entries,
    /// 50-130 us for each deleted image, dozens a frame while the collector runs).
    pub(super) image_view_descriptors: FastHashMap<ImageViewId, Vec<(usize, TICEntry)>>,
    /// Flat per-ImageViewId index of the TIC table slots holding it, so DeleteImage and
    /// InvalidateScale evict only those slots instead of invalidating every channel's full table.
    pub(super) image_view_tic_slots: Vec<ImageViewTicSlots>,

    pub(super) device_memory: Arc<MaxwellDeviceMemoryManager>,
    pub(super) gpu_page_table_storage: Vec<TextureCacheGPUMap>,

    pub(super) render_targets: RenderTargets,
    pub(super) render_targets_serial: u64,
    pub(super) rt_active_mask: u32,
    pub(super) has_a2b10g10r10_color_rt: bool,
    pub(super) rt_image_id: [ImageId; 8],
    pub(super) rt_depth_image_id: ImageId,
    pub(super) has_failed_render_target: bool,
    pub(super) churn: Churn,
    pub(super) image_view_removal_serial: u64,
    pub(super) image_structure_serial: u64,
    pub(super) feedback_render_targets_serial: u64,
    pub(super) feedback_depth_dirty: bool,
    pub(super) last_framebuffer_id: FramebufferId,
    pub(super) last_framebuffer_serial: u64,
    pub(super) last_framebuffer_color_slots: u8,

    pub(super) rt_view_cache: [RenderTargetViewCacheEntry; RENDER_TARGET_VIEW_CACHE_SIZE],

    pub(super) framebuffers: FastHashMap<RenderTargets, FramebufferId>,
    pub(super) view_framebuffers: FastHashMap<ImageViewId, Vec<RenderTargets>>,
    pub(super) page_table: PageMap<u64, Vec<ImageMapId>>,
    pub(super) sparse_views: FastHashMap<ImageId, Vec<ImageViewId>>,

    pub(super) virtual_invalid_space: DAddr,

    pub(super) join_writeback_reuses: u64,
    pub(super) async_overlap_downloads: VecDeque<AsyncOverlapDownload>,
    pub async_overlap_page_filter: Arc<ActivePageFilter>,
    pub(super) async_overlap_page_counts: ActivePageRefCounts,
    pub(super) async_overlap_cancels: u64,
    pub(super) join_writebacks: u64,
    pub(super) join_writeback_images: u64,
    /// Per 4 KiB device page: the newest modification tick of a dropped GPU-written overlapping
    /// image over it (written back or lost), so older ones are not written back over it.
    pub(super) overlap_writeback_ticks: FastHashMap<DAddr, u64>,
    /// Whether OverlapHasNewerData's last call found a lost image's range among the cover.
    pub(super) last_cover_lost: bool,
    pub(super) overlap_writeback_ranges: FastHashMap<DAddr, Vec<WritebackRange>>,
    pub(super) overlap_partial_keeps: u64,
    pub(super) overlap_download_skips: u64,
    pub(super) overlap_download_batches: u64,
    pub(super) overlap_download_images: u64,
    pub(super) overlap_download_bytes: u64,
    pub(super) stale_pages: StalePages,
    /// Zelda NS2E (TotK/BotW): pages a deleted native image the GPU wrote leaves in the native GOB
    /// order (written back) or stale. Kept tracked and cleared with stale_pages, so a CPU write
    /// (the game's own texels, in the Maxwell order) ends it; while marked, hinted views and DMA
    /// there keep the native order.
    pub(super) native_order_pages: NativeOrderRanges,
    /// Uploads skipped (last 600 frames)
    pub(super) tc_stale_skips: u64,
    pub(super) tc_stale_skip_bytes: u64,
    /// Stale but buffer-written pages: uploaded after all
    pub(super) tc_stale_gpu_written: u64,

    /// Images from the image pool given zeros where their first use defined nothing (last 600
    /// frames), by case: the stale-page skip, the host-memory backoff, the layered upload and the
    /// single upload that could not allocate; and those left as they were (no clear for their
    /// format, and no memory for zeros or no layout to put them in).
    pub(super) tc_recycled_defined: [u64; 4],
    pub(super) tc_recycled_left: u64,

    pub(super) has_deleted_images: bool,
    /// LogPrepares
    pub(super) prepare_log: Option<Vec<ImageId>>,
    pub(super) prepare_log_dry: bool,
    /// True while a clear binds its render targets (UpdateRenderTargets(true)), so JoinImages can
    /// skip the upload of a new target the clear overwrites whole.
    pub(super) clearing_render_targets: bool,
    pub(super) active_rt_layer_override: i32,
    /// The layers the clear binding its render targets writes (UpdateRenderTargets).
    pub(super) clear_layer_count: u32,
    /// True while a draw binds its render targets (UpdateRenderTargets(false)): only these writes
    /// set first_written_frame, not blits, copies or DMA.
    pub(super) drawing_render_targets: bool,
    /// Thread-safe render-target and depth-target history table queried without lending.
    pub(super) rt_history: std::sync::Mutex<Vec<RtHistoryEntry>>,
    /// Published frame tick paired with `rt_history` for lock-free history checks.
    pub(super) rt_history_frame_tick: std::sync::atomic::AtomicU64,
    pub(super) is_rescaling: bool,
    /// The bound depth target is wider than tall by padding only (see FindDepthBuffer).
    pub(super) depth_target_padded: bool,
    pub(super) render_target_clip: RenderTargetClip,
    pub(super) total_used_memory: u64,
    pub(super) minimum_memory: u64,
    pub(super) expected_memory: u64,
    pub(super) critical_memory: u64,
    /// `runtime.GetMaxScaledExtent()`, which a device does not change.
    pub(super) max_scaled_extent: u32,
    pub(super) gpu_unswizzle_maxsize: usize,
    pub(super) swizzle_chunk_size: usize,
    pub(super) swizzle_slices_per_batch: u32,

    pub slot_images: SlotVector<Image>,
    pub(super) slot_map_views: SlotVector<super::image_base::ImageMapView>,
    pub slot_image_views: ImageViewSlots<ImageView>,
    pub(super) slot_image_allocs: SlotVector<ImageAlloc>,
    pub slot_samplers: SlotVector<Sampler>,
    pub(super) slot_framebuffers: SlotVector<Framebuffer>,
    pub(super) slot_buffer_downloads: SlotVector<BufferDownload>,

    // TODO: This data structure is not optimal and it should be reworked
    pub(super) uncommitted_downloads: Vec<PendingDownload>,
    pub(super) committed_downloads: VecDeque<Vec<PendingDownload>>,
    pub(super) uncommitted_async_buffers: Vec<AsyncBuffer>,
    pub(super) async_buffers: VecDeque<Vec<AsyncBuffer>>,
    pub(super) async_buffers_death_ring: VecDeque<AsyncBuffer>,

    pub(super) lru_cache: LeastRecentlyUsedCache<ImageId>,

    /// `sentenced_images`, a ring by frames for hosts that report no GPU progress, is left out: Vulkan's runtime does.
    pub(super) gpu_sentenced_images: VecDeque<GpuSentencedImage>,
    pub(super) gpu_sentenced_bytes: u64,

    pub(super) retained_image_keepers: VecDeque<RetainedImageKeeper>,
    pub(super) free_guard: FreeGuardStats,

    /// Bytes of images per device memory block, for the collector (refreshed every 60 frames).
    pub(super) block_image_bytes: FastHashMap<u64, u64>,
    pub(super) block_image_bytes_frame: u64,
    pub(super) gc_candidates: Vec<ImageId>,
    pub(super) gc_ordered: Vec<(f64, ImageId)>,
    pub(super) sentenced_image_view: DelayedDestructionRing<ImageView, TICKS_TO_DESTROY>,
    pub(super) sentenced_framebuffers: DelayedDestructionRing<Framebuffer, TICKS_TO_DESTROY>,

    pub(super) image_allocs_table: FastHashMap<GPUVAddr, ImageAllocId>,

    pub(super) swizzle_data_buffer: ScratchBuffer<u8>,
    pub(super) unswizzle_data_buffer: ScratchBuffer<u8>,
    pub(super) unswizzle_worker: UnswizzleWorker,

    pub(super) read_trapped_ranges: ReadTrapTracker,
    pub(super) modification_tick: u64,
    pub(super) frame_tick: u64,

    pub(super) kept_view_ranges: FastHashMap<u64, KeptViewRange>,
    pub(super) view_range_scratch: Vec<u32>,
    pub(super) view_header_scratch: Vec<u32>,
    pub(super) next_fill_serial: u64,

    pub(super) texture_decode_worker: ThreadWorker,
    pub(super) async_decodes: Vec<Arc<AsyncDecodeContext>>,

    pub(super) unswizzle_queue: VecDeque<PendingUnswizzle>,
    pub(super) current_unswizzle_frame: u8,

    // Join caching
    pub(super) join_overlap_ids: Vec<ImageId>,
    pub(super) join_overlaps_found: FastHashSet<ImageId>,
    pub(super) join_left_aliased_ids: Vec<ImageId>,
    pub(super) join_right_aliased_ids: Vec<ImageId>,
    pub(super) join_ignore_textures: FastHashSet<ImageId>,
    pub(super) join_bad_overlap_ids: Vec<ImageId>,
    pub(super) join_copies_to_do: Vec<JoinCopy>,
    pub(super) join_alias_indices: FastHashMap<ImageId, usize>,
}

/// `ChannelSetupCaches`
impl TextureCache {
    /// Create channel state. The texture cache's own `CreateChannel` calls it.
    pub(super) fn setup_create_channel(&mut self, bind_id: i32, gpu_memory: &Arc<MemoryManager>) {
        debug_assert!(!self.channel_map.contains_key(&bind_id) && bind_id >= 0);
        let channel = TextureCacheChannelInfo::new(gpu_memory.clone());
        let new_id = match self.free_channel_ids.pop_front() {
            Some(id) => {
                self.channel_storage[id] = channel;
                id
            }
            None => {
                self.channel_storage.push(channel);
                self.channel_storage.len() - 1
            }
        };
        self.channel_map.insert(bind_id, new_id);
        self.active_channel_ids.push(new_id);
        if let Some(space) = self.address_spaces.get_mut(&gpu_memory.get_id()) {
            space.ref_count += 1;
            return;
        }
        let new_gpu_mem_ref = AddressSpaceRef {
            ref_count: 1,
            storage_id: self.address_spaces.len(),
            owner: Arc::downgrade(gpu_memory),
        };
        self.address_spaces.insert(gpu_memory.get_id(), new_gpu_mem_ref);
        self.on_gpuas_register(gpu_memory.get_id());
    }

    /// Bind a channel for execution.
    pub fn bind_to_channel(&mut self, id: i32) {
        debug_assert!(id >= 0);
        self.current_channel_id = self.channel_map[&id];
        let gpu_memory = self.channel_storage[self.current_channel_id].gpu_memory.clone();
        self.current_address_space = gpu_memory.get_id();
        self.gpu_memory = Some(gpu_memory);
    }

    /// Erase channel's state.
    pub fn erase_channel(&mut self, id: i32) {
        debug_assert!(id >= 0);
        let this_id = self.channel_map.remove(&id).expect("a channel that was created");
        self.free_channel_ids.push_back(this_id);
        if this_id == self.current_channel_id {
            self.current_channel_id = UNSET_CHANNEL;
            self.gpu_memory = None;
        }
        self.active_channel_ids.retain(|&active| active != this_id);
    }

    /// `GetFromID`: none when nvdrv has closed the address space.
    pub fn get_from_id(&self, id: usize) -> Option<Arc<MemoryManager>> {
        self.address_spaces.get(&id)?.owner.upgrade()
    }

    pub fn get_storage_id(&self, id: usize) -> Option<usize> {
        self.address_spaces.get(&id).map(|space| space.storage_id)
    }

    /// `channel_state`
    pub(super) fn channel_state(&self) -> &TextureCacheChannelInfo {
        &self.channel_storage[self.current_channel_id]
    }

    pub(super) fn channel_state_mut(&mut self) -> &mut TextureCacheChannelInfo {
        &mut self.channel_storage[self.current_channel_id]
    }

    /// `gpu_memory` of the bound channel.
    pub fn gpu_memory(&self) -> Arc<MemoryManager> {
        self.gpu_memory.clone().expect("a channel is bound")
    }
}

impl TextureCache {
    pub fn set_pending_cpu_writes(&mut self, source: PendingCpuWrites) {
        self.pending_cpu_writes = Some(source);
    }

    pub fn try_get_image_view(&mut self, id: ImageViewId) -> Option<&mut ImageView> {
        if self.slot_image_views.contains(id) { Some(&mut self.slot_image_views[id]) } else { None }
    }

    pub fn image_view_generation(&self, id: ImageViewId) -> u32 {
        self.slot_image_views.generation(id)
    }

    pub fn get_image_view_if_current(
        &mut self,
        id: ImageViewId,
        generation: u32,
    ) -> Option<&mut ImageView> {
        self.slot_image_views.get_if_current(id, generation)
    }

    pub fn image_view_removal_serial(&self) -> u64 {
        self.image_view_removal_serial
    }

    /// Whether sampling the views now needs PrepareImageView: an image with an upload pending or
    /// a newer alias to copy in (fast draw delta draws keep their views and prepare none).
    pub fn sampled_views_change(&self, views: &[ImageViewInOut]) -> bool {
        sampled_views_change(
            views.iter().map(|view| view.id),
            &self.slot_image_views,
            &self.slot_images,
        )
    }

    /// NX2EMU_TEXTURE_MEMO_VERIFY: PrepareImage adds the images it is asked to prepare to the log
    /// (None stops it, and gives the one that was kept) and, with `dry`, does nothing else.
    pub fn log_prepares(&mut self, log: Option<Vec<ImageId>>, dry: bool) -> Option<Vec<ImageId>> {
        self.prepare_log_dry = dry;
        std::mem::replace(&mut self.prepare_log, log)
    }

    pub fn frame_tick(&self) -> u64 {
        self.frame_tick
    }

    pub fn sampling_change_serial(&self) -> u64 {
        SAMPLING_CHANGE_SERIAL.load(Ordering::Relaxed)
    }

    /// `GraphicsImageTableKey`: the number of the bound channel, whose table it is.
    pub fn graphics_image_table_key(&self) -> usize {
        self.current_channel_id
    }

    pub fn graphics_image_table_changes(&self) -> u64 {
        self.channel_state().graphics_image_table.changes
    }

    /// `GpuMemoryKey`: the address space's number.
    pub fn gpu_memory_key(&self) -> usize {
        self.current_address_space
    }

    pub fn graphics_images_match(&mut self, snapshot: &ImageSnapshot) -> bool {
        let gpu_memory = self.gpu_memory.as_deref().expect("a channel is bound");
        self.channel_storage[self.current_channel_id]
            .graphics_image_table
            .matches_snapshot(gpu_memory, snapshot)
    }

    /// The graphics sampler table GetSamplerId(index, false) reads, and its binding generation.
    pub fn graphics_sampler_table_key(&self) -> usize {
        self.current_channel_id
    }

    pub fn graphics_sampler_table_changes(&self) -> u64 {
        self.channel_state().graphics_sampler_table.changes
    }

    pub fn capture_graphics_samplers(
        &self,
        indices: &mut [u32],
        ids: &[SamplerId],
        snapshot: &mut SamplerSnapshot,
    ) {
        let table = &self.channel_state().graphics_sampler_table;
        for (&index, &id) in indices.iter().zip(ids) {
            if table.contains_index(index) && table.bound_ids[index as usize] != id {
                snapshot.valid = false;
                return;
            }
        }
        table.capture_snapshot(indices, snapshot);
    }

    pub fn graphics_samplers_match(&mut self, snapshot: &SamplerSnapshot) -> bool {
        let gpu_memory = self.gpu_memory.as_deref().expect("a channel is bound");
        self.channel_storage[self.current_channel_id]
            .graphics_sampler_table
            .matches_snapshot(gpu_memory, snapshot)
    }

    /// Keep the draw framebuffer and its fast lookup intact across a color-only clear.
    /// An image has one resolve target, so a draw framebuffer that resolves clears itself:
    /// a second one of another size would retire the resolve view the draw still uses.
    pub fn get_color_clear_framebuffer(
        &mut self,
        runtime: &mut Runtime<'_>,
        slot: u32,
    ) -> FramebufferId {
        let draw = self.get_framebuffer(runtime, 0xff);
        if self.slot_framebuffers[draw].resolves_color() {
            return draw;
        }
        let key = self.render_targets.for_color_clear(slot);
        self.get_framebuffer_id(runtime, &key)
    }

    /// The framebuffer that `get_framebuffer` gave the id of.
    pub fn framebuffer(&self, id: FramebufferId) -> &Framebuffer {
        &self.slot_framebuffers[id]
    }

    pub fn framebuffer_mut(&mut self, id: FramebufferId) -> &mut Framebuffer {
        &mut self.slot_framebuffers[id]
    }

    pub fn render_targets_serial(&self) -> u64 {
        self.render_targets_serial
    }

    pub fn get_render_targets(&self) -> &RenderTargets {
        &self.render_targets
    }

    pub fn has_a2b10g10r10_color_rt(&self) -> bool {
        self.has_a2b10g10r10_color_rt
    }

    pub fn take_churn(&mut self) -> Churn {
        std::mem::take(&mut self.churn)
    }

    /// Counts InvalidateScale calls: an image changed its scale and lost its views.
    pub fn scale_epoch(&self) -> u64 {
        self.scale_epoch
    }

    /// Forget armed read-trap bookkeeping for pages disarmed or uncached externally.
    pub fn forget_read_traps(&mut self, cpu_addr: DAddr, size: u64) {
        if size == 0 || cpu_addr >= !(1 << 40) {
            return;
        }
        let begin = align_down(cpu_addr, DEVICE_PAGESIZE as usize);
        let end = align_up(cpu_addr + size, DEVICE_PAGESIZE as usize);
        self.read_trapped_ranges.subtract(begin, end - begin);
    }

    /// `ForEachCPUPage` and `ForEachGPUPage`: all page indices in a range.
    pub(super) fn pages(addr: u64, size: usize) -> std::ops::RangeInclusive<u64> {
        let page_end = addr.wrapping_add(size as u64).wrapping_sub(1) >> TEXTURE_PAGEBITS;
        (addr >> TEXTURE_PAGEBITS)..=page_end
    }

    /// Whether the image's guest memory is the one range at its cpu_addr, which write-backs
    /// track, keep and note: not sparse, and not a stand-in address for GPU memory without CPU
    /// backing (ImageCpuAddress; TrackImage skips those the same way).
    pub(super) fn has_guest_range(image: &ImageBase) -> bool {
        (image.flags & ImageFlagBits::Sparse).none() && image.cpu_addr < !(1 << 40)
    }

    /// Arms fine-grained read traps for GPU-modified image memory so reactive flushing does not
    /// need blanket read protection on read-only cached pages.
    pub(super) fn arm_read_traps(&mut self, cpu_addr: DAddr, size: u64) {
        if size == 0 || cpu_addr >= !(1 << 40) {
            return;
        }
        let begin = align_down(cpu_addr, DEVICE_PAGESIZE as usize);
        let end = align_up(cpu_addr + size, DEVICE_PAGESIZE as usize);
        let device_memory = &self.device_memory;
        self.read_trapped_ranges.arm(begin, end - begin, |part, part_size| {
            device_memory.arm_read_traps(part, part_size as usize);
        });
    }

    pub(super) fn arm_image_read_traps(&mut self, image_id: ImageId) {
        let image = &self.slot_images[image_id];
        if (image.flags & ImageFlagBits::Tracked).none() {
            return;
        }
        let (cpu_addr, size) = (image.cpu_addr, image.guest_size_bytes);
        if (image.flags & ImageFlagBits::Sparse).none() {
            self.arm_read_traps(cpu_addr, size);
            return;
        }
        for (_, segment_addr, segment_size) in self.sparse_segments(image_id) {
            self.arm_read_traps(segment_addr, segment_size as u64);
        }
    }
}
