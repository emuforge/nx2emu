//! `video_core/buffer_cache/buffer_cache_base` (.h) (upstream reference), with what the buffer cache uses of
//! `video_core/control/channel_state_cache` (.h, .inc).
//!
//! SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
//! SPDX-License-Identifier: GPL-3.0-or-later
//!
//! The C++ has the cache's data and declarations here and its functions in `buffer_cache.h`. So it
//! is here: [`BufferCache`] and the functions the header itself has, the others in `buffer_cache_`.
//!
//! What the cache has references to is passed: `runtime` always, `maxwell3d` where registers are
//! read, and `gpu_memory` where graphics addresses are. A pointer kept to compare it later is the
//! number of what it points to: the channel for a channel and its engine, the space for a memory
//! manager.

use std::collections::VecDeque;
use std::ops::{Deref, DerefMut};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use nx2_types::PAddr;

use crate::page_filter::ActivePageFilter;

use crate::renderer_vulkan::vk_master_semaphore::MasterSemaphore;
use crate::renderer_vulkan::{FastHashMap, FastHashSet};

use super::compute_write_grid::ComputeLaunch;
use super::device_memory_manager::{DeviceTracker, MaxwellDeviceMemoryManager};
use super::memory_tracker_base::MemoryTrackerBase;
use super::nx2;
use super::nx2_fast_draw;
use super::nx2_owed_words::{OwedReader, land_owed_word};
use super::range_sets::RangeSet;
use super::read_trap_tracker::ReadTrapTracker;
use super::uniform_stream_reuse::UniformStreamReuse;
use super::virtual_range_cache::VirtualRangeCache;
use crate::cache_types::{DAddr, DEVICE_PAGEMASK, DEVICE_PAGESIZE, GPUVAddr};
use crate::common::lru_cache::LeastRecentlyUsedCache;
use crate::common::scratch_buffer::ScratchBuffer;
use crate::common::slot_vector::{SlotId, SlotVector};
use crate::delayed_destruction_ring::DelayedDestructionRing;
use crate::memory_manager::MemoryManager;
use crate::page_filter::{ClearablePageBitmap, FastPageBitmap};
use crate::renderer_vulkan::vk_buffer_cache::{Buffer, Runtime, StreamUniformRef};
use crate::renderer_vulkan::vk_staging_buffer_pool::StagingBufferRef;
use crate::shader_environment::shader_info::Info;
use crate::surface::PixelFormat;
use crate::texture_cache::types::BufferCopy;

pub type BufferId = SlotId;

pub const NUM_VERTEX_BUFFERS: u32 = 32;
pub const NUM_TRANSFORM_FEEDBACK_BUFFERS: u32 = 4;
pub const NUM_GRAPHICS_UNIFORM_BUFFERS: u32 = 18;
pub const NUM_COMPUTE_UNIFORM_BUFFERS: u32 = 8;
/// Native shaders can reference more than 16 storage buffers. Dropping a binding shifts all
/// following descriptor payloads into the wrong descriptor types.
pub const NUM_STORAGE_BUFFERS: u32 = Info::MAX_SSBOS as u32;
const _: () = assert!(NUM_STORAGE_BUFFERS <= 64, "storage binding masks must fit u64");
pub const NUM_TEXTURE_BUFFERS: u32 = 32;
pub const NUM_STAGES: u32 = 5;
const _: () = assert!(NUM_GRAPHICS_UNIFORM_BUFFERS <= 32, "fast bitmask must fit u32");

const STAGES: usize = NUM_STAGES as usize;
const GRAPHICS_UNIFORMS: usize = NUM_GRAPHICS_UNIFORM_BUFFERS as usize;
const COMPUTE_UNIFORMS: usize = NUM_COMPUTE_UNIFORM_BUFFERS as usize;
const STORAGES: usize = NUM_STORAGE_BUFFERS as usize;
const TEXTURES: usize = NUM_TEXTURE_BUFFERS as usize;
const VERTICES: usize = NUM_VERTEX_BUFFERS as usize;

pub type UniformBufferSizes = [[u32; GRAPHICS_UNIFORMS]; STAGES];
pub type ComputeUniformBufferSizes = [u32; COMPUTE_UNIFORMS];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum ObtainBufferSynchronize {
    NoSynchronize = 0,
    FullSynchronize = 1,
    SynchronizeNoDirty = 2,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum ObtainBufferOperation {
    DoNothing = 0,
    MarkAsWritten = 1,
    DiscardWrite = 2,
    MarkQuery = 3,
}

pub const NULL_BUFFER_ID: BufferId = BufferId { index: 0 };
pub const DEFAULT_SKIP_CACHE_SIZE: u32 = 4 << 10;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Binding {
    pub device_addr: DAddr,
    pub gpu_addr: GPUVAddr,
    pub size: u32,
    pub buffer_id: BufferId,
    pub segment_first: u32,
    pub segment_count: u16,
    pub known_single_range: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MultiRangeSegment {
    pub buffer_id: BufferId,
    pub device_addr: DAddr,
    pub size: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TextureBufferBinding {
    pub binding: Binding,
    pub format: PixelFormat,
}

impl Default for TextureBufferBinding {
    fn default() -> Self {
        Self { binding: Binding::default(), format: PixelFormat::Invalid }
    }
}

impl Deref for TextureBufferBinding {
    type Target = Binding;

    fn deref(&self) -> &Binding {
        &self.binding
    }
}

impl DerefMut for TextureBufferBinding {
    fn deref_mut(&mut self) -> &mut Binding {
        &mut self.binding
    }
}

pub const NULL_BINDING: Binding = Binding {
    device_addr: 0,
    gpu_addr: 0,
    size: 0,
    buffer_id: NULL_BUFFER_ID,
    segment_first: 0,
    segment_count: 0,
    known_single_range: false,
};

/// The buffers are the ids of what the C++ points to.
pub struct HostBindings {
    pub buffers: [BufferId; NUM_VERTEX_BUFFERS as usize],
    pub offsets: [u64; NUM_VERTEX_BUFFERS as usize],
    pub sizes: [u64; NUM_VERTEX_BUFFERS as usize],
    pub strides: [u64; NUM_VERTEX_BUFFERS as usize],
    pub len: usize,
    pub min_index: u32,
    pub max_index: u32,
}

impl Default for HostBindings {
    #[inline]
    fn default() -> Self {
        Self {
            buffers: [NULL_BUFFER_ID; NUM_VERTEX_BUFFERS as usize],
            offsets: [0; NUM_VERTEX_BUFFERS as usize],
            sizes: [0; NUM_VERTEX_BUFFERS as usize],
            strides: [0; NUM_VERTEX_BUFFERS as usize],
            len: 0,
            min_index: NUM_VERTEX_BUFFERS,
            max_index: 0,
        }
    }
}

impl HostBindings {
    #[inline]
    pub fn clear(&mut self) {
        self.len = 0;
        self.min_index = NUM_VERTEX_BUFFERS;
        self.max_index = 0;
    }

    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn push_vertex(&mut self, buffer: BufferId, offset: u64, size: u64, stride: u64) {
        let i = self.len;
        self.buffers[i] = buffer;
        self.offsets[i] = offset;
        self.sizes[i] = size;
        self.strides[i] = stride;
        self.len = i + 1;
    }

    #[inline]
    pub fn push_tfb(&mut self, buffer: BufferId, offset: u64, size: u64) {
        let i = self.len;
        self.buffers[i] = buffer;
        self.offsets[i] = offset;
        self.sizes[i] = size;
        self.len = i + 1;
    }
}

/// Result of a single GPU-page TLB lookup for direct word reads.
#[derive(Clone, Copy)]
pub enum TlbPage {
    /// Direct host RAM pointer to the 4 KiB page.
    Host(*const u8),
    /// Valid physical address when direct RAM pointers are unavailable (slow memory mode).
    Phys(PAddr),
    /// Confirmed unmapped / unbacked page (reads as 0).
    Unmapped,
}

#[derive(Clone, Copy, Debug)]
pub struct GpuBindMemo {
    /// The memory manager, by number; `None` in an unused entry.
    pub memory: Option<usize>,
    pub map_serial: u64,
    pub gpu_page: GPUVAddr,
    /// Device page base, or `u64::MAX` when `gpu_page` is cached as unmapped.
    pub device_page: DAddr,
    pub phys_page: PAddr,
    pub host_page: *const u8,
    pub translation_gen: u64,
}

impl Default for GpuBindMemo {
    fn default() -> Self {
        Self {
            memory: None,
            map_serial: 0,
            gpu_page: 0,
            device_page: u64::MAX,
            phys_page: PAddr(0),
            host_page: std::ptr::null(),
            translation_gen: 0,
        }
    }
}

// SAFETY: `host_page` points into `PhysicalMemory`'s immutable backing RAM mapping (or null).
unsafe impl Send for GpuBindMemo {}
// SAFETY: `host_page` is read-only and backed by `PhysicalMemory`'s thread-safe RAM mapping.
unsafe impl Sync for GpuBindMemo {}

/// 4-entry contiguous GPU -> device range cache covering multi-MiB heaps without 4 KiB TLB collisions.
#[derive(Clone, Copy, Default)]
pub struct GpuRangeMemo {
    pub gpu_begin: GPUVAddr,
    pub gpu_end: GPUVAddr,
    pub dev_begin: DAddr,
}

pub struct BufferCacheChannelInfo {
    pub gpu_range_tlb_memory: Option<usize>,
    pub gpu_range_tlb_serial: u64,
    pub gpu_range_tlb: [GpuRangeMemo; 8],
    pub gpu_range_next: u8,
    pub gpu_page_tlb: Box<[GpuBindMemo; Self::GPU_PAGE_TLB_SIZE]>,
    pub index_buffer: Binding,
    pub vertex_buffers: [Binding; VERTICES],
    pub uniform_buffers: [[Binding; GRAPHICS_UNIFORMS]; STAGES],
    pub storage_buffers: [[Binding; STORAGES]; STAGES],
    pub texture_buffers: [[TextureBufferBinding; TEXTURES]; STAGES],
    pub transform_feedback_buffers: [Binding; NUM_TRANSFORM_FEEDBACK_BUFFERS as usize],
    pub count_buffer_binding: Binding,
    pub indirect_buffer_binding: Binding,

    pub compute_uniform_buffers: [Binding; COMPUTE_UNIFORMS],
    pub compute_storage_buffers: [Binding; STORAGES],
    pub compute_texture_buffers: [TextureBufferBinding; TEXTURES],

    pub enabled_uniform_buffer_masks: [u32; STAGES],
    pub unresolved_uniform_buffers: [u32; STAGES],
    pub enabled_compute_uniform_buffer_mask: u32,

    /// Shared pointer into the pipeline's uniform buffer sizes (avoids 360-byte memcmp/memcpy).
    pub uniform_buffer_sizes: Option<Arc<UniformBufferSizes>>,
    pub compute_uniform_buffer_sizes: Option<ComputeUniformBufferSizes>,

    pub enabled_storage_buffers: [u64; STAGES],
    pub written_storage_buffers: [u64; STAGES],
    pub enabled_compute_storage_buffers: u64,
    pub written_compute_storage_buffers: u64,
    /// Bound by a native (Switch 2) compute program, whose pointers carry no size.
    pub native_compute_storage_buffers: u64,
    /// Written compute storage bindings whose write mark is an exact bound rather than a
    /// speculative native pointer range.
    pub exact_compute_storage_write_marks: u64,
    /// Bytes from each compute storage binding's start that a dispatch marks GPU-written.
    pub compute_storage_write_marks: [u32; STORAGES],

    pub total_graphics_storage_buffers: u32,
    pub total_compute_storage_buffers: u32,

    pub enabled_texture_buffers: [u32; STAGES],
    pub written_texture_buffers: [u32; STAGES],
    pub image_texture_buffers: [u32; STAGES],
    pub enabled_texture_buffers_stage_mask: u8,
    pub enabled_compute_texture_buffers: u32,
    pub written_compute_texture_buffers: u32,
    pub image_compute_texture_buffers: u32,

    pub uniform_cache_hits: [u32; GRAPHICS_UNIFORMS],
    pub uniform_cache_shots: [u32; GRAPHICS_UNIFORMS],

    pub uniform_buffer_skip_cache_size: u32,

    pub has_deleted_buffers: bool,
    /// Dirty flags a deletion raised that the channel's engine does not have yet
    /// (`apply_deleted_flags`).
    pub deleted_index_buffer: bool,
    pub deleted_vertex_buffers: u32,

    pub dirty_uniform_buffers: [u32; STAGES],
    pub fast_bound_uniform_buffers: [u32; STAGES],
    pub uniform_buffer_binding_sizes: [[u32; GRAPHICS_UNIFORMS]; STAGES],
    pub uniform_reuse: Box<UniformStreamReuse>,
}

impl BufferCacheChannelInfo {
    pub const GPU_PAGE_TLB_SIZE: usize = 2048;
}

impl Default for BufferCacheChannelInfo {
    fn default() -> Self {
        Self {
            gpu_range_tlb_memory: None,
            gpu_range_tlb_serial: u64::MAX,
            gpu_range_tlb: [GpuRangeMemo::default(); 8],
            gpu_range_next: 0,
            gpu_page_tlb: Box::new([GpuBindMemo::default(); Self::GPU_PAGE_TLB_SIZE]),
            index_buffer: Binding::default(),
            vertex_buffers: [Binding::default(); VERTICES],
            uniform_buffers: [[Binding::default(); GRAPHICS_UNIFORMS]; STAGES],
            storage_buffers: [[Binding::default(); STORAGES]; STAGES],
            texture_buffers: [[TextureBufferBinding::default(); TEXTURES]; STAGES],
            transform_feedback_buffers: Default::default(),
            count_buffer_binding: Binding::default(),
            indirect_buffer_binding: Binding::default(),
            compute_uniform_buffers: [Binding::default(); COMPUTE_UNIFORMS],
            compute_storage_buffers: [Binding::default(); STORAGES],
            compute_texture_buffers: [TextureBufferBinding::default(); TEXTURES],
            enabled_uniform_buffer_masks: [0; STAGES],
            unresolved_uniform_buffers: [0; STAGES],
            enabled_compute_uniform_buffer_mask: 0,
            uniform_buffer_sizes: None,
            compute_uniform_buffer_sizes: None,
            enabled_storage_buffers: [0; STAGES],
            written_storage_buffers: [0; STAGES],
            enabled_compute_storage_buffers: 0,
            written_compute_storage_buffers: 0,
            native_compute_storage_buffers: 0,
            exact_compute_storage_write_marks: 0,
            compute_storage_write_marks: [0; STORAGES],
            total_graphics_storage_buffers: 0,
            total_compute_storage_buffers: 0,
            enabled_texture_buffers: [0; STAGES],
            written_texture_buffers: [0; STAGES],
            image_texture_buffers: [0; STAGES],
            enabled_texture_buffers_stage_mask: 0,
            enabled_compute_texture_buffers: 0,
            written_compute_texture_buffers: 0,
            image_compute_texture_buffers: 0,
            uniform_cache_hits: [0; GRAPHICS_UNIFORMS],
            uniform_cache_shots: [0; GRAPHICS_UNIFORMS],
            uniform_buffer_skip_cache_size: DEFAULT_SKIP_CACHE_SIZE,
            has_deleted_buffers: false,
            deleted_index_buffer: false,
            deleted_vertex_buffers: 0,
            dirty_uniform_buffers: [0; STAGES],
            fast_bound_uniform_buffers: [0; STAGES],
            uniform_buffer_binding_sizes: [[0; GRAPHICS_UNIFORMS]; STAGES],
            uniform_reuse: Box::default(),
        }
    }
}

/// `*channel_state`, as a place: the other fields of the cache stay free to borrow.
macro_rules! channel {
    ($cache:expr) => {
        $cache.channel_storage[$cache.current_channel_id]
    };
}
pub(super) use channel;

pub struct OverlapResult {
    pub ids: Vec<BufferId>,
    /// Large buffers that only touch the range: deleted, not joined
    pub cut: Vec<BufferId>,
    pub begin: DAddr,
    pub end: DAddr,
    pub has_stream_leap: bool,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct NativeBankHash {
    pub size: u64,
    pub hash: u64,
    pub creation_id: u64,
}

/// The range each geometry slot last scanned for uploads (`synchronize_geometry_buffer`).
#[derive(Clone, Copy, Debug, Default)]
pub struct GeometrySync {
    pub buffer_id: BufferId,
    pub device_addr: DAddr,
    pub size: u32,
    pub deletions: u64,
}

/// The buffer a binding slot last touched in the LRU, and in which frame (`touch_buffer_once`).
#[derive(Clone, Copy, Debug)]
pub struct TouchMemo {
    pub frame: u64,
    pub buffer_id: BufferId,
    /// `buffer_deletions` then: the id may be another buffer's since
    pub deletions: u64,
}

impl Default for TouchMemo {
    fn default() -> Self {
        Self { frame: !0, buffer_id: BufferId::default(), deletions: 0 }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct VertexBindFastCheck {
    /// Stands for the engine too.
    pub channel_id: usize,
    pub enabled_mask: u32,
    pub vertex_serial: u64,
    pub deletions: u64,
    pub ext_cpu_serial: u64,
    pub tracked_write_serial: u64,
    pub gpu_serial: u64,
    pub frame_tick: u64,
    pub tick: u64,
    pub valid: bool,
}

impl Default for VertexBindFastCheck {
    fn default() -> Self {
        Self {
            channel_id: !0,
            enabled_mask: 0,
            vertex_serial: 0,
            deletions: 0,
            ext_cpu_serial: 0,
            tracked_write_serial: 0,
            gpu_serial: 0,
            frame_tick: 0,
            tick: !0,
            valid: false,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct IndexUsageMemo {
    pub buffer_id: BufferId,
    pub offset: u32,
    pub size: u32,
    pub deletions: u64,
    pub tick: u64,
}

impl Default for IndexUsageMemo {
    fn default() -> Self {
        Self { buffer_id: BufferId::default(), offset: 0, size: 0, deletions: 0, tick: !0 }
    }
}

/// Per-slot cached bind memo: skips TouchBuffer,
/// SynchronizeBuffer, and MarkUsage when the same binding re-binds in the same tick/frame with
/// unchanged CPU/GPU dirty serials (surviving unrelated tracked cbuf writes and unrelated GPU
/// writes on non-GPU-written pages) and no owed list words.
#[derive(Clone, Copy, Debug, Default)]
pub struct BindMemo {
    pub channel: usize,
    pub buffer_id: BufferId,
    pub device_addr: DAddr,
    pub size: u32,
    pub deletions: u64,
    pub ext_cpu_serial: u64,
    pub tracked_write_serial: u64,
    pub gpu_serial: u64,
    pub gpu_written_gen: u64,
    pub frame: u64,
    pub tick: u64,
    pub may_be_gpu_written: bool,
    pub valid: bool,
    pub usage_marked: bool,
    pub native_checked: bool,
}

/// `find_buffer`'s recent results by caching page (Fibonacci-hashed to avoid alignment collisions).
#[derive(Clone, Copy, Debug)]
pub struct FindMemo {
    pub page: u64,
    /// `buffer_deletions` then
    pub deletions: u64,
    pub begin: DAddr,
    pub end: DAddr,
    pub buffer_id: BufferId,
    pub sparse_compatible: bool,
}

impl Default for FindMemo {
    fn default() -> Self {
        Self {
            page: !0,
            deletions: 0,
            begin: 0,
            end: 0,
            buffer_id: BufferId::default(),
            sparse_compatible: false,
        }
    }
}

/// Storage ranges VirtualRangeCache found in one segment (`resolve_multi_range_storage`).
#[derive(Clone, Copy, Debug, Default)]
pub struct SingleRangeMemo {
    pub memory: Option<usize>,
    pub map_serial: u64,
    pub gpu_addr: GPUVAddr,
    pub size: u32,
}

/// Ranges proven clean by `upload_modified_memory` at `(ext_cpu_serial, tracked_write_serial)`.
#[derive(Clone, Copy, Debug, Default)]
pub struct CleanUploadMemo {
    pub ext_cpu_serial: u64,
    pub tracked_write_serial: u64,
    pub creation_id: u64,
    pub device_addr: DAddr,
    pub size: u32,
    pub shader_read_marked: bool,
}

/// Uniform keeps: a draw binds a small uniform buffer from the stream allocation an earlier draw of
/// the command buffer made for its slot and range, without reading guest memory, when nothing
/// ordered between them wrote the range: no inline constant data, no rebind, no CPU write the
/// caches were told about, no GPU write, no buffer deletion and no memory map change. Nor anything
/// the guest CPU could have synchronised with (`nx2_fast_draw::sync_serial`): it may write pages the
/// caches don't watch after one.
#[derive(Clone, Copy, Debug)]
pub struct UniformKeep {
    /// Slots whose last stream allocation still holds what guest memory has at `ranges`.
    pub clean: [u32; STAGES],
    /// Slots whose previous `GPURender` deferred stream allocation is still valid for the exact
    /// `ranges[stage][slot]` in the current `deferred_frame`.
    pub deferred_clean: [u32; STAGES],
    /// Subset of `clean | deferred_clean` whose range was tracked-clean & cached when saved,
    /// allowing keeps to survive `sync_serial` bumps after verifying `is_region_tracked_clean`.
    pub tracked_at_save: [u32; STAGES],
    /// Subset of `tracked_at_save` already verified clean for `(verified_ext_cpu_serial,
    /// verified_tracked_write_serial)`.
    pub verified_tracked: [u32; STAGES],
    pub ranges: [[(DAddr, u32); GRAPHICS_UNIFORMS]; STAGES],
    /// `frame_tick` when `deferred_clean` entries were populated on `GPURender`
    pub deferred_frame: u64,
    /// `buffer_deletions` when the previous draw began
    pub draw_deletions: u64,
    /// `memory_tracker.external_cpu_dirty_serial()` when the previous draw began
    pub ext_cpu_serial: u64,
    /// Serial pair at which `verified_tracked` was validated
    pub verified_ext_cpu_serial: u64,
    pub verified_tracked_write_serial: u64,
    /// `nx2_fast_draw::sync_serial` then
    pub sync_serial: u64,
    /// `MemoryManager::RemapHostSerial` then
    pub host_serial: u64,
    /// gpu_memory then: another one's RemapHostSerial can be the same number
    pub gpu_memory: Option<usize>,
    pub channel_id: usize,
    pub kept: u64,
    pub streamed_binds: u64,
    pub verified: u64,
    pub mismatches: u64,
}

impl Default for UniformKeep {
    fn default() -> Self {
        Self {
            clean: [0; STAGES],
            deferred_clean: [0; STAGES],
            tracked_at_save: [0; STAGES],
            verified_tracked: [0; STAGES],
            ranges: [[(0, 0); GRAPHICS_UNIFORMS]; STAGES],
            deferred_frame: !0,
            draw_deletions: 0,
            ext_cpu_serial: 0,
            verified_ext_cpu_serial: 0,
            verified_tracked_write_serial: 0,
            sync_serial: 0,
            host_serial: 0,
            gpu_memory: None,
            channel_id: !0,
            kept: 0,
            streamed_binds: 0,
            verified: 0,
            mismatches: 0,
        }
    }
}

/// Shared completion state between `GPUBack` (`ReadDownload`) and `GPURender`
/// (`play_unlent_read_download`) for an unlent read/early download whose staging copy and submit
/// run asynchronously on `GPURender` (upstream `Nx2PendingReadTick`).
pub struct Nx2PendingReadTick {
    pub tick: AtomicU64,
    pub staging: Mutex<Option<StagingBufferRef>>,
    pub cv: Condvar,
}

impl Default for Nx2PendingReadTick {
    fn default() -> Self {
        Self { tick: AtomicU64::new(0), staging: Mutex::new(None), cv: Condvar::new() }
    }
}

impl Nx2PendingReadTick {
    /// Publishes the staging buffer and GPU tick from `GPURender` and wakes any waiter.
    pub fn complete(&self, staging: StagingBufferRef, tick: u64) {
        {
            let mut guard = self.staging.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            *guard = Some(staging);
            self.tick.store(tick, Ordering::Release);
        }
        self.cv.notify_all();
    }

    /// Marks the pending download cancelled (e.g. empty copy batch) and wakes any waiter.
    pub fn cancel(&self) {
        {
            let _guard = self.staging.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
            self.tick.store(u64::MAX, Ordering::Release);
        }
        self.cv.notify_all();
    }

    /// Blocks until `GPURender` publishes a non-zero tick.
    #[must_use]
    pub fn wait_tick(&self) -> u64 {
        let tick = self.tick.load(Ordering::Acquire);
        if tick != 0 {
            return tick;
        }
        let mut guard = self.staging.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        loop {
            let tick = self.tick.load(Ordering::Acquire);
            if tick != 0 {
                return tick;
            }
            guard = self.cv.wait(guard).unwrap_or_else(std::sync::PoisonError::into_inner);
        }
    }
}

/// One source buffer copy inside an unlent read/early download (upstream `Nx2UnlentReadCopy`).
#[derive(Clone, Copy)]
pub struct Nx2UnlentReadCopy {
    pub src: ash::vk::Buffer,
    pub region: BufferCopy,
}

/// Read/early download prepared on `GPUBack` for asynchronous staging + recording on `GPURender`
/// (upstream `Nx2UnlentReadDownload`).
#[derive(Default)]
pub struct Nx2UnlentReadDownload {
    pub copies: Vec<Nx2UnlentReadCopy>,
    pub total_size_bytes: u64,
    pub early: bool,
    pub pending: Option<Arc<Nx2PendingReadTick>>,
}

/// A DownloadMemoryForRead: its copies, and what is left of them to do once the host GPU has run
/// them.
pub struct ReadDownload {
    /// The submission with the copies
    pub tick: u64,
    pub staging: StagingBufferRef,
    /// Pending unlent download state until `GPURender` allocates staging and publishes its tick.
    pub pending: Option<Arc<Nx2PendingReadTick>>,
    /// `src_offset`: the device address copied; `dst_offset`: where it is in `staging`.
    pub copies: Vec<BufferCopy>,
    /// Still to write to guest memory: a newer value there (ClearDownload) takes its bytes out. A
    /// newer GPU write doesn't: until a download of its own lands, guest memory is to hold what a
    /// synchronous flush would have left.
    pub write_ranges: RangeSet,
    /// No longer GPU-modified once written: a newer GPU write (MarkWrittenBuffer) or value in guest
    /// memory takes its bytes out.
    pub clean_ranges: RangeSet,
    pub speculative_clean_ranges: Option<RangeSet>,
    pub min_addr: DAddr,
    pub max_end: DAddr,
    pub first_extra_copy: usize,
    /// Recorded right after a GPU write, before any read (RecordEarlyDownloads)
    pub early: bool,
}

impl Default for ReadDownload {
    fn default() -> Self {
        Self {
            tick: 0,
            staging: StagingBufferRef::default(),
            pending: None,
            copies: Vec::new(),
            write_ranges: RangeSet::default(),
            clean_ranges: RangeSet::default(),
            speculative_clean_ranges: None,
            min_addr: !0,
            max_end: 0,
            first_extra_copy: 0,
            early: false,
        }
    }
}

impl ReadDownload {
    pub fn add_copy_range(&mut self, begin: DAddr, size: u64, speculative: bool) {
        self.min_addr = self.min_addr.min(begin);
        self.max_end = self.max_end.max(begin + size);
        self.write_ranges.add(begin, size);
        if speculative {
            self.speculative_clean_ranges.get_or_insert_default().add(begin, size);
        } else {
            self.clean_ranges.add(begin, size);
        }
    }
}

/// A page the guest CPU read GPU writes from. Switch 2 titles read compute results back every
/// frame, milliseconds after the dispatch that wrote them: a download recorded at the read waits for
/// all the GPU work recorded in between. Pages read after each of their writes get their download
/// recorded right behind the write instead (RecordEarlyDownloads), which the read finds landed or on
/// its way (GetFlushArea: in_flight).
#[derive(Clone, Copy, Debug, Default)]
pub struct ReadBackPage {
    pub page: DAddr,
    /// `read_back_reads` at its last read of a write (eviction)
    pub last_read: u64,
    /// Writes in a row the guest read, up to EARLY_AFTER_READS
    pub reads: u16,
    /// GPU writes since its last read
    pub unread_writes: u16,
    /// A GPU write since its last read
    pub written: bool,
}

/// `note_report_pending`'s results not yet written, oldest first.
#[derive(Clone, Copy, Debug)]
pub struct PendingReport {
    pub addr: DAddr,
    pub size: u64,
    /// A GPU write over it since the report
    pub rewritten: bool,
}

/// Command list page size (`1 << NX2_WRITTEN_PAGE_BITS`).
pub const LIST_PAGE_SIZE: u64 = 1 << nx2::NX2_WRITTEN_PAGE_BITS;

/// One command-list page copy captured on `GPUBack` for `GPURender` (`Nx2UnlentListCopy`,
/// The upstream reference `buffer_cache_base.h:2002`).
#[derive(Clone, Copy)]
pub struct Nx2UnlentListCopy {
    pub src: ash::vk::Buffer,
    pub page: DAddr,
    pub src_offset: u64,
    pub page_offset: u32,
    pub size: u32,
    pub writes: u64,
}

/// Shared state for command-list page copies between `GPUBack` (`BufferCache`), `GPURender`
/// (`play_unlent_list_copies`), and the front `graphics` thread (`CacheView`).
pub(crate) struct SharedListPagesState {
    pub(crate) pages: Mutex<FastHashMap<DAddr, Nx2ListPage>>,
    pub(crate) cv: Condvar,
    pub(crate) waiters: AtomicU32,
}

impl SharedListPagesState {
    pub(crate) fn new() -> Self {
        Self {
            pages: Mutex::new(FastHashMap::default()),
            cv: Condvar::new(),
            waiters: AtomicU32::new(0),
        }
    }

    #[inline]
    pub(crate) fn notify_waiters(&self) {
        if self.waiters.load(Ordering::Acquire) != 0 {
            self.cv.notify_all();
        }
    }

    #[inline]
    pub(crate) fn has_waiters(&self) -> bool {
        self.waiters.load(Ordering::Acquire) != 0
    }
}

/// Thread-safe handle to command-list page copies shared across `GPUBack`, `GPURender`, and front.
pub(crate) type SharedListPages = Arc<SharedListPagesState>;

/// Reads a completed command-list page copy directly on the front thread without waking `GPUBack`,
/// matching upstream `BufferCache::Nx2ReadListCopy`. Returns `None` only when a non-pending read
/// must wait on `Scheduler` for an unsubmitted/in-flight copy.
pub(crate) fn try_read_list_copy_direct(
    state: &SharedListPages,
    master_semaphore: &MasterSemaphore,
    device_addr: DAddr,
    out: &mut [u8],
    past_sync: bool,
    pending_tick: Option<&mut u64>,
    request_flush: Option<&dyn Fn()>,
) -> Option<Nx2ListRead> {
    let page = device_addr & !(LIST_PAGE_SIZE - 1);
    let offset = device_addr - page;
    let end = offset + out.len() as u64;
    if end > LIST_PAGE_SIZE {
        return Some(Nx2ListRead::Unknown);
    }
    let mut map = state.pages.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    // If an unlent dispatch on GPUBack already queued a list copy for the latest write on
    // GPURender (`pending_writes == writes`), wait briefly for GPURender to record the copy
    // and publish `copy_tick` instead of falsely returning `Unknown` and draining the GPU.
    let needs_render_publish = map.get(&page).is_some_and(|entry| {
        entry.synced_writes != entry.writes
            && entry.copy_writes != entry.writes
            && entry.pending_writes == entry.writes
    });
    if needs_render_publish {
        struct WaiterGuard<'a>(&'a AtomicU32);
        impl Drop for WaiterGuard<'_> {
            fn drop(&mut self) {
                self.0.fetch_sub(1, Ordering::Release);
            }
        }
        state.waiters.fetch_add(1, Ordering::AcqRel);
        let _guard = WaiterGuard(&state.waiters);
        if let Some(flush) = request_flush {
            flush();
        }
        let deadline = Instant::now() + Duration::from_millis(50);
        while map.get(&page).is_some_and(|entry| {
            entry.synced_writes != entry.writes
                && entry.copy_writes != entry.writes
                && entry.pending_writes == entry.writes
        }) {
            let now = Instant::now();
            if now >= deadline {
                break;
            }
            let remaining = (deadline - now).min(Duration::from_micros(250));
            let (guard, _) = state
                .cv
                .wait_timeout(map, remaining)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            map = guard;
        }
    }
    let Some(entry) = map.get(&page) else {
        return Some(Nx2ListRead::Unknown);
    };
    if entry.draw_written {
        static ALWAYS_DRAIN: OnceLock<bool> = OnceLock::new();
        if *ALWAYS_DRAIN.get_or_init(|| std::env::var_os("NX2EMU_CMDPAGE_DRAIN").is_some()) {
            return Some(Nx2ListRead::Unknown);
        }
        if !past_sync {
            return Some(Nx2ListRead::NeedsSync);
        }
    }
    if entry.synced_writes == entry.writes {
        return Some(Nx2ListRead::Synced);
    }
    let is_current = entry.copy_writes == entry.writes
        && offset >= u64::from(entry.copy_begin)
        && end <= u64::from(entry.copy_end);
    let Some(copy) = entry.copy.as_ref().filter(|_| is_current) else {
        return Some(Nx2ListRead::Unknown);
    };
    if !master_semaphore.is_free(entry.copy_tick) {
        master_semaphore.refresh();
        if !master_semaphore.is_free(entry.copy_tick) {
            if entry.copy_tick >= master_semaphore.current_tick()
                && let Some(flush) = request_flush
            {
                flush();
            }
            if let Some(pending_tick) = pending_tick {
                *pending_tick = entry.copy_tick;
                return Some(Nx2ListRead::Pending);
            }
            return None;
        }
    }
    out.copy_from_slice(&copy.mapped_span()[offset as usize..end as usize]);
    Some(Nx2ListRead::Copied)
}

/// Reads the current completed copy of a whole command-list page without locking the rasterizer.
pub(crate) fn try_read_list_page_direct(
    state: &SharedListPages,
    master_semaphore: &MasterSemaphore,
    page: DAddr,
) -> Option<(u32, Vec<u8>)> {
    let map = state.pages.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let entry = map.get(&page)?;
    let copy = entry.copy.as_ref()?;
    if entry.copy_writes != entry.writes || entry.synced_writes == entry.writes {
        return None;
    }
    if !master_semaphore.is_free(entry.copy_tick) {
        master_semaphore.refresh();
        if !master_semaphore.is_free(entry.copy_tick) {
            return None;
        }
    }
    let part = entry.copy_begin as usize..entry.copy_end as usize;
    Some((entry.copy_begin, copy.mapped_span()[part].to_vec()))
}

/// Marks a command-list page as synced in the shared map without locking the rasterizer.
pub(crate) fn note_list_page_synced_direct(state: &SharedListPages, page: DAddr) {
    {
        let mut map = state.pages.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let entry = map.entry(page).or_default();
        entry.synced_writes = entry.writes;
        nx2::nx2_set_command_list_page_synced(page, true);
    }
    state.notify_waiters();
}

impl BufferCache {
    /// Shared handle to `nx2_list_pages` for lock-free front-thread list reads.
    #[must_use]
    pub(crate) fn shared_list_pages(&self) -> SharedListPages {
        Arc::clone(&self.nx2_list_pages)
    }
}

/// A command list page (Nx2CopyListPages): the GPU writes noted to it and the last copy.
pub struct Nx2ListPage {
    /// GPU writes noted to the page
    pub writes: u64,
    /// `writes` for which an unlent dispatch already queued a copy on `GPURender`
    pub pending_writes: u64,
    /// `writes` when the copy was made: the copy is current while equal
    pub copy_writes: u64,
    /// GPU tick that completes the copy
    pub copy_tick: u64,
    /// `writes` when the front last flushed the page: guest memory holds it while equal
    pub synced_writes: u64,
    /// Bytes of the page the copy holds (a buffer can end inside it)
    pub copy_begin: u32,
    pub copy_end: u32,
    /// Written outside a compute dispatch or a DMA copy (a draw's storage writes) at least once:
    /// the front can't tell from what it sent which draws write the page. A draw's writes reach a
    /// pushbuffer fetch only after a host-level wait, so the page's lists are read once the back
    /// ran the work before the last such wait: from guest memory if no write came since the front
    /// flushed the page, else from a copy made after the last write (Nx2ReadListCopy).
    pub draw_written: bool,
    pub copy: Option<StagingBufferRef>,
}

impl Default for Nx2ListPage {
    fn default() -> Self {
        Self {
            writes: 0,
            pending_writes: 0,
            copy_writes: 0,
            copy_tick: 0,
            synced_writes: !0,
            copy_begin: 0,
            copy_end: 0,
            draw_written: false,
            copy: None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Nx2ListRead {
    Unknown,
    Copied,
    Synced,
    NeedsSync,
    Pending,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct RootTablesStreamCache {
    pub reference: StreamUniformRef,
    /// The channel, which stands for its engine.
    pub engine: Option<usize>,
    pub serial: u64,
    pub tick: u64,
    pub size: u32,
}

/// `Maxwell3D::DrawManager::IndirectParams`, as the rasterizer sets it for a draw.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IndirectParams {
    pub is_byte_count: bool,
    pub is_indexed: bool,
    pub include_count: bool,
    pub count_start_address: GPUVAddr,
    pub indirect_start_address: GPUVAddr,
    pub buffer_size: usize,
    pub max_draw_counts: usize,
    pub stride: usize,
}

/// Where the CPU writes into GPU-written memory that were collected but not applied yet
/// (WriteMemory) come from: downloads must not write the GPU's older copy over them.
pub type PendingCpuWrites = Box<dyn Fn(&mut dyn FnMut(DAddr, usize)) + Send>;

pub type ReadRunPageFilter = Box<dyn Fn(DAddr, u64) -> bool + Send>;

pub struct BufferCache {
    // ChannelSetupCaches
    pub(super) channel_storage: Vec<BufferCacheChannelInfo>,
    pub(super) free_channel_ids: VecDeque<usize>,
    pub(super) channel_map: FastHashMap<i32, usize>,
    pub(super) current_channel_id: usize,

    pub any_buffer_uploaded: bool,
    /// Indirectly read banks of native programs already uploaded this frame.
    pub native_indirect_uniforms_this_frame: RangeSet,
    pub last_native_indirect_begin: DAddr,
    pub last_native_indirect_end: DAddr,
    pub(crate) native_indirect_hashes: FastHashMap<DAddr, NativeBankHash>,
    pub next_buffer_creation_id: u64,

    /// What `kepler_compute` holds of the dispatch being made: the rasterizer sets it before each.
    pub compute_launch: ComputeLaunch,

    pub(super) device_memory: Arc<MaxwellDeviceMemoryManager>,

    pub slot_buffers: SlotVector<Buffer>,
    pub(super) delayed_destruction_ring: DelayedDestructionRing<Buffer, TICKS_TO_DESTROY>,

    pub(super) current_draw_indirect: Option<IndirectParams>,

    pub(super) last_index_count: u32,

    pub(super) enabled_vertex_buffers_mask: u32,
    pub(super) stale_vertex_buffers_mask: u32,
    pub(super) vertex_buffers_serial: u64,
    pub(super) v_buffer: [Binding; 32],

    pub(super) geometry_syncs: [GeometrySync; VERTICES + 1],
    pub(super) vertex_touches: [TouchMemo; VERTICES],
    pub(super) vertex_bind_fast_check: VertexBindFastCheck,
    pub(super) uniform_touches: [[TouchMemo; GRAPHICS_UNIFORMS]; STAGES],
    pub(super) index_touch: TouchMemo,
    pub(super) index_usage_memo: IndexUsageMemo,
    pub(super) uniform_bind_memo: [[BindMemo; GRAPHICS_UNIFORMS]; STAGES],
    pub(super) storage_bind_memo: Box<[[BindMemo; STORAGES]; STAGES]>,
    pub(super) compute_uniform_bind_memo: [BindMemo; COMPUTE_UNIFORMS],
    pub(super) compute_storage_bind_memo: Box<[BindMemo; STORAGES]>,
    pub(super) find_memos: Box<[FindMemo; 512]>,
    pub(super) single_ranges: Box<[SingleRangeMemo; 1024]>,
    pub(super) clean_upload_memos: Box<[CleanUploadMemo; 1024]>,
    /// Counts `delete_buffer` calls: a buffer id older than this count may have been freed or
    /// reused.
    pub(super) buffer_deletions: u64,
    /// Pre-resolved Vulkan buffer handles currently held by `GPURender`'s query cache; tracked so
    /// unrelated buffer GC/merges never force `sync_query_buffer_deletions` to drain `GPURender`.
    pub(super) query_watched_buffers: Vec<ash::vk::Buffer>,
    pub(super) query_watched_buffer_deleted: bool,
    /// The pipeline, by a number of the caller's.
    pub(super) last_graphics_ssbo_pipeline: Option<usize>,
    pub(super) last_graphics_ssbo_channel: usize,
    pub(super) last_graphics_ssbo_deletions: u64,
    pub(super) draw_generation: u64,

    /// NX2EMU_UBO_KEEP_VERIFY=1: binds what a keep would skip the original way and logs where
    /// guest memory changed.
    pub(super) ubo_keep_verify: bool,
    pub(super) uniform_keep: UniformKeep,

    pub(super) upload_copies: Vec<BufferCopy>,

    pub(super) memory_tracker: MemoryTrackerBase,
    pub(super) uncommitted_gpu_modified_ranges: RangeSet,

    pub(super) read_trapped_ranges: ReadTrapTracker,
    pub(super) image_gpu_modified: Option<Arc<ActivePageFilter>>,
    pub(super) image_async_downloads: Option<Arc<ActivePageFilter>>,
    /// Ranges the guest CPU read after GPU writes. A read that must flush downloads the GPU writes
    /// in all of them, so the reads that usually follow it find nothing left to flush.
    pub(super) cpu_read_ranges: RangeSet,
    pub(super) download_cpu_read_ranges: bool,
    pub(super) gpu_modified_ranges: RangeSet,
    pub(super) committed_gpu_modified_ranges: VecDeque<RangeSet>,

    // Async Buffers
    pub(super) async_buffers: VecDeque<Option<StagingBufferRef>>,
    pub(super) pending_downloads: VecDeque<Vec<BufferCopy>>,
    /// For each entry of `pending_downloads`: the ranges it still writes to guest memory when its
    /// fence pops. A write to a range after a download was taken removes it from that download (and
    /// every other pending one): its bytes are older than the write.
    pub(super) pending_download_ranges: VecDeque<RangeSet>,
    pub(super) pending_cpu_writes: Option<PendingCpuWrites>,
    pub(super) current_buffer: Option<StagingBufferRef>,

    /// Oldest first, and written to guest memory in that order: none lands over newer bytes.
    pub(super) read_downloads: VecDeque<ReadDownload>,
    pub(super) read_run_page_allowed: Option<ReadRunPageFilter>,
    /// Required `clean_ranges` only: GPU-modified bytes later reads can wait for without recording
    /// another copy. A speculative copy can be discarded, so it never contributes coverage.
    pub(super) read_download_ranges: RangeSet,

    /// Sorted by page
    pub(super) read_back_pages: Vec<ReadBackPage>,
    /// The first and last page of `read_back_pages` (`may_be_read_back_page`).
    pub(super) read_back_first: DAddr,
    pub(super) read_back_last: DAddr,
    pub(super) pending_reports: Vec<PendingReport>,
    /// Pages to download once the work writing them is recorded.
    pub(super) early_pages: Vec<DAddr>,
    pub(super) read_back_reads: u64,
    pub(super) early_bytes_this_frame: u64,
    pub(super) pending_early_downloads: u32,
    pub(super) early_landing_checks: u32,
    pub(super) early_dispatch_checks: u32,

    pub(super) async_buffers_death_ring: VecDeque<StagingBufferRef>,

    pub(super) guest_uint8_indices: Vec<u8>,

    pub(super) lru_cache: LeastRecentlyUsedCache<BufferId>,
    pub(super) virtual_ranges: VirtualRangeCache,
    pub(super) graphics_segments: Vec<MultiRangeSegment>,
    pub(super) compute_segments: Vec<MultiRangeSegment>,
    pub(super) frame_tick: u64,
    /// Buffers created since the last `tick_frame`; `resolve_overlaps` does not cut these
    pub(super) frame_created_buffers: Vec<BufferId>,
    pub(super) total_used_memory: u64,
    /// The buffers' allocated size (`total_used_memory` may be the device's)
    pub(super) buffer_bytes: u64,
    pub(super) minimum_memory: u64,
    pub(super) critical_memory: u64,
    pub(super) inline_buffer_id: BufferId,

    /// Covers the device address space (`MaxwellDeviceTraits::device_virtual_bits`).
    pub(super) page_table: Box<[BufferId]>,
    pub(super) shader_read_pages: FastPageBitmap,
    pub(super) tmp_buffer: ScratchBuffer<u8>,

    pub(super) nx2_list_pages: SharedListPages,
    /// Copies replaced while the GPU may still write them: freed once it is past their tick.
    pub(super) nx2_retired_list_copies: Vec<(u64, StagingBufferRef)>,
    pub(super) nx2_list_copy_requests: Vec<(BufferId, DAddr)>,
    pub(super) nx2_collect_list_copies: bool,

    pub(super) root_tables_stream_cache: RootTablesStreamCache,
    /// Pages written by inline GPU commands (`process_cb_multi_data`, `I2M`): small UBOs on these
    /// pages must snapshot into `RenderInlineRing`, while untouched guest-CPU ring-buffer UBOs can
    /// stream directly from guest RAM on `GPURender`.
    pub engine_written_pages: FastPageBitmap,
    /// Guest RAM pages currently referenced by in-flight zero-copy `GPURender` reads (direct
    /// deferred UBOs and deferred indirect handle SSBOs). Cleared on `drain_render_follower()`.
    pub deferred_direct_pages: ClearablePageBitmap,
    /// 4-way set-associative cache of resolved `storage_buffer_binding` results (owned directly on
    /// `BufferCache` to avoid per-bind TLS + `RefCell` overhead).
    pub(super) binding_cache: Box<[[CachedBinding; BINDING_CACHE_WAYS]; BINDING_CACHE_SETS]>,
    /// Streamed constant-buffer pages write-watched for `GraphicsBackSpec::cbufs_unchanged` so
    /// unchanging SSBO/handle cbufs stay valid across draws without forcing a buffer upload.
    pub(super) cbuf_watch_pages: FastHashSet<DAddr>,
    /// 128-slot direct-mapped L1 memo of verified single-page zero-copy UBO pages (clean in
    /// `G_NX2_GPU_WRITTEN`, clean in `engine_written_pages`, and already marked in
    /// `deferred_direct_pages` + `shader_read_pages`), indexed by `(page_idx as usize) & 127`.
    pub(super) zcopy_page_memo: Box<[u64; 512]>,
    pub(super) zcopy_page_memo_epoch: (u64, u64, u64),
}

/// `StorageBufferBinding`'s recent results.
#[derive(Clone, Copy, Default)]
pub(super) struct CachedBinding {
    /// 0 in an unused entry
    pub(super) owner: usize,
    pub(super) gpu_addr: GPUVAddr,
    pub(super) next_qword: u64,
    pub(super) serial: u64,
    pub(super) alignment: u32,
    pub(super) flags: u32,
    pub(super) binding: Binding,
}

pub(super) const BINDING_CACHE_WAYS: usize = 4;
pub(super) const BINDING_CACHE_SETS: usize = 512;

/// Page size for caching purposes. This is unrelated to the CPU page size and it can be changed as
/// it seems optimal.
pub const CACHING_PAGEBITS: u32 = 16;
pub const CACHING_PAGESIZE: u64 = 1 << CACHING_PAGEBITS;
pub const TARGET_THRESHOLD: i64 = 4 << 30;
pub const DEFAULT_EXPECTED_MEMORY: i64 = 512 << 20;
pub const DEFAULT_CRITICAL_MEMORY: i64 = 1 << 30;
/// Debug Flags.
pub const DISABLE_DOWNLOADS: bool = true;
pub const TICKS_TO_DESTROY: usize = 8;
pub const PAGE_TABLE_SIZE: usize = (1 << 36) >> CACHING_PAGEBITS;
pub const UNSET_CHANNEL: usize = usize::MAX;

/// Reads of a page's writes in a row before its writes get early downloads.
pub const EARLY_AFTER_READS: u16 = 2;
/// Writes in a row without a read that stop them. A page the guest reads every few frames keeps
/// them: some titles read each of their read-back pages every 5 to 40 frames, and several
/// dispatches write it in between.
pub const MAX_UNREAD_WRITES: u16 = 256;
/// Learned pages; the one read longest ago makes room.
pub const MAX_READ_BACK_PAGES: usize = 512;
/// Early download bytes a frame, and early downloads not yet in guest memory: past them, reads
/// flush on demand. These limits only decide which downloads are recorded early, never what a read
/// finds: a read that no early download covers flushes.
pub const EARLY_BYTES_PER_FRAME: u64 = 8 << 20;
pub const MAX_PENDING_EARLY_DOWNLOADS: u32 = 512;

pub(super) const fn align_down(value: u64, size: u64) -> u64 {
    value - value % size
}

pub(super) const fn align_up(value: u64, size: u64) -> u64 {
    value.div_ceil(size) * size
}

/// `ForEachEnabledBit`, as an iterator over a mask.
pub(super) fn enabled_bits(mask: impl Into<u64>) -> impl Iterator<Item = u32> {
    let mut mask = mask.into();
    std::iter::from_fn(move || {
        if mask == 0 {
            return None;
        }
        let index = mask.trailing_zeros();
        mask &= mask - 1;
        Some(index)
    })
}

/// The channels, from `ChannelSetupCaches`. The address spaces it counts have no reader here.
impl BufferCache {
    /// Create channel state.
    pub fn create_channel(&mut self, bind_id: i32) {
        assert!(!self.channel_map.contains_key(&bind_id) && bind_id >= 0);
        let new_id = if let Some(id) = self.free_channel_ids.pop_front() {
            self.channel_storage[id] = BufferCacheChannelInfo::default();
            id
        } else {
            self.channel_storage.push(BufferCacheChannelInfo::default());
            self.channel_storage.len() - 1
        };
        self.channel_map.insert(bind_id, new_id);
    }

    /// Bind a channel for execution.
    pub fn bind_to_channel(&mut self, id: i32) {
        self.current_channel_id = self.channel_map[&id];
    }

    /// Erase channel's state.
    pub fn erase_channel(&mut self, id: i32) {
        let this_id = self.channel_map.remove(&id).expect("the channel was created");
        self.free_channel_ids.push_back(this_id);
        if this_id == self.current_channel_id {
            self.current_channel_id = UNSET_CHANNEL;
        }
    }

    /// `channel_state != nullptr`, and `gpu_memory` with it
    #[must_use]
    pub(super) fn has_channel(&self) -> bool {
        self.current_channel_id != UNSET_CHANNEL
    }

    #[must_use]
    pub fn current_channel_id(&self) -> usize {
        self.current_channel_id
    }
}

impl BufferCache {
    /// The buffer of an id that `obtain_buffer` or `obtain_cpu_buffer` gave.
    #[must_use]
    pub fn get_buffer(&self, id: BufferId) -> &Buffer {
        &self.slot_buffers[id]
    }

    /// Cached GPU page -> device page lookup via the active channel's contiguous range cache +
    /// GPU page TLB.
    #[inline]
    #[must_use]
    pub fn lookup_gpu_page_device_fast(
        &mut self,
        gpu_memory: &MemoryManager,
        gpu_page: GPUVAddr,
        map_serial: u64,
    ) -> Option<DAddr> {
        if !self.has_channel() {
            return gpu_memory.gpu_to_cpu_address(gpu_page);
        }
        let id = Some(gpu_memory.get_id());
        let ch = &mut channel!(self);
        if ch.gpu_range_tlb_memory == id && ch.gpu_range_tlb_serial == map_serial {
            let r0 = ch.gpu_range_tlb[0];
            if gpu_page >= r0.gpu_begin && gpu_page < r0.gpu_end {
                return Some((r0.dev_begin + (gpu_page - r0.gpu_begin)) & !0xfff);
            }
            for i in 1..ch.gpu_range_tlb.len() {
                let r = ch.gpu_range_tlb[i];
                if gpu_page >= r.gpu_begin && gpu_page < r.gpu_end {
                    ch.gpu_range_tlb.swap(0, i);
                    return Some((r.dev_begin + (gpu_page - r.gpu_begin)) & !0xfff);
                }
            }
        } else {
            ch.gpu_range_tlb_memory = id;
            ch.gpu_range_tlb_serial = map_serial;
            ch.gpu_range_tlb = [GpuRangeMemo::default(); 8];
            ch.gpu_range_next = 0;
        }
        let slot = ((gpu_page >> 12).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 53) as usize;
        let memo = &mut ch.gpu_page_tlb[slot];
        if memo.memory == id && memo.map_serial == map_serial && memo.gpu_page == gpu_page {
            return (memo.device_page != u64::MAX).then_some(memo.device_page);
        }
        if let Some((gpu_begin, gpu_end, dev_begin)) = gpu_memory.find_gpu_range(gpu_page) {
            let idx = 1 + (usize::from(ch.gpu_range_next) % (ch.gpu_range_tlb.len() - 1));
            ch.gpu_range_next = ch.gpu_range_next.wrapping_add(1);
            ch.gpu_range_tlb[idx] = ch.gpu_range_tlb[0];
            ch.gpu_range_tlb[0] = GpuRangeMemo { gpu_begin, gpu_end, dev_begin };
            let device_page = (dev_begin + (gpu_page - gpu_begin)) & !0xfff;
            *memo = GpuBindMemo {
                memory: id,
                map_serial,
                gpu_page,
                device_page,
                phys_page: PAddr(0),
                host_page: std::ptr::null(),
                translation_gen: u64::MAX,
            };
            return Some(device_page);
        }
        *memo = GpuBindMemo {
            memory: id,
            map_serial,
            gpu_page,
            device_page: u64::MAX,
            phys_page: PAddr(0),
            host_page: std::ptr::null(),
            translation_gen: self.device_memory.translation_generation(),
        };
        None
    }

    /// Cached GPU page -> guest physical page lookup via the active channel's GPU page TLB,
    /// bypassing both GMMU and `DeviceRanges::find` on hits.
    #[must_use]
    pub fn lookup_gpu_page_phys_fast(
        &mut self,
        gpu_memory: &MemoryManager,
        gpu_page: GPUVAddr,
        map_serial: u64,
    ) -> Option<PAddr> {
        match self.lookup_gpu_page_tlb_fast(gpu_memory, gpu_page, map_serial) {
            TlbPage::Phys(paddr) => Some(paddr),
            TlbPage::Host(_) => {
                if self.has_channel() {
                    let slot =
                        ((gpu_page >> 12).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 53) as usize;
                    let phys = channel!(self).gpu_page_tlb[slot].phys_page;
                    return (phys.0 != 0).then_some(phys);
                }
                let dev = gpu_memory.gpu_to_cpu_address(gpu_page)?;
                let paddr = self.device_memory.get_pointer(dev & !0xfff)?;
                self.device_memory.physical().contains(paddr, DEVICE_PAGESIZE).then_some(paddr)
            }
            TlbPage::Unmapped => None,
        }
    }

    /// Single-lookup GPU page TLB resolution (caches both positive and negative results).
    #[inline(always)]
    #[must_use]
    pub fn lookup_gpu_page_tlb_fast(
        &mut self,
        gpu_memory: &MemoryManager,
        gpu_page: GPUVAddr,
        map_serial: u64,
    ) -> TlbPage {
        if !self.has_channel() {
            let Some(dev) = gpu_memory.gpu_to_cpu_address(gpu_page) else {
                return TlbPage::Unmapped;
            };
            let Some(paddr) = self.device_memory.get_pointer(dev & !0xfff) else {
                return TlbPage::Unmapped;
            };
            if !self.device_memory.physical().contains(paddr, DEVICE_PAGESIZE) {
                return TlbPage::Unmapped;
            }
            return match self.device_memory.physical().direct_ptr(paddr, DEVICE_PAGESIZE as usize) {
                Some(ptr) => TlbPage::Host(ptr),
                None => TlbPage::Phys(paddr),
            };
        }
        let id = Some(gpu_memory.get_id());
        let translation_gen = self.device_memory.translation_generation();
        let slot = ((gpu_page >> 12).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 53) as usize;
        let memo = &mut channel!(self).gpu_page_tlb[slot];
        if memo.memory == id && memo.map_serial == map_serial && memo.gpu_page == gpu_page {
            if memo.device_page == u64::MAX {
                return TlbPage::Unmapped;
            }
            if memo.translation_gen == translation_gen {
                if !memo.host_page.is_null() {
                    return TlbPage::Host(memo.host_page);
                }
                return if memo.phys_page.0 != 0 {
                    TlbPage::Phys(memo.phys_page)
                } else {
                    TlbPage::Unmapped
                };
            }
            let phys_page = self
                .device_memory
                .get_pointer(memo.device_page)
                .filter(|&paddr| self.device_memory.physical().contains(paddr, DEVICE_PAGESIZE))
                .unwrap_or(PAddr(0));
            let host_page = if phys_page.0 != 0 {
                self.device_memory
                    .physical()
                    .direct_ptr(phys_page, DEVICE_PAGESIZE as usize)
                    .unwrap_or(std::ptr::null())
            } else {
                std::ptr::null()
            };
            memo.phys_page = phys_page;
            memo.host_page = host_page;
            memo.translation_gen = translation_gen;
            if !host_page.is_null() {
                return TlbPage::Host(host_page);
            }
            return if phys_page.0 != 0 { TlbPage::Phys(phys_page) } else { TlbPage::Unmapped };
        }
        let Some(dev) = gpu_memory.gpu_to_cpu_address(gpu_page) else {
            *memo = GpuBindMemo {
                memory: id,
                map_serial,
                gpu_page,
                device_page: u64::MAX,
                phys_page: PAddr(0),
                host_page: std::ptr::null(),
                translation_gen,
            };
            return TlbPage::Unmapped;
        };
        let dev_page = dev & !0xfff;
        let phys_page = self
            .device_memory
            .get_pointer(dev_page)
            .filter(|&paddr| self.device_memory.physical().contains(paddr, DEVICE_PAGESIZE))
            .unwrap_or(PAddr(0));
        let host_page = if phys_page.0 != 0 {
            self.device_memory
                .physical()
                .direct_ptr(phys_page, DEVICE_PAGESIZE as usize)
                .unwrap_or(std::ptr::null())
        } else {
            std::ptr::null()
        };
        *memo = GpuBindMemo {
            memory: id,
            map_serial,
            gpu_page,
            device_page: dev_page,
            phys_page,
            host_page,
            translation_gen,
        };
        if !host_page.is_null() {
            TlbPage::Host(host_page)
        } else if phys_page.0 != 0 {
            TlbPage::Phys(phys_page)
        } else {
            TlbPage::Unmapped
        }
    }

    /// Reads an aligned or single-page `u32` from GPU virtual memory via the cached physical TLB.
    #[inline(always)]
    #[must_use]
    pub fn read_u32_fast(
        &mut self,
        gpu_memory: &MemoryManager,
        gpu_addr: GPUVAddr,
        map_serial: u64,
    ) -> u32 {
        let off = gpu_addr & 0xfff;
        if off <= 0xffc {
            return match self.lookup_gpu_page_tlb_fast(gpu_memory, gpu_addr & !0xfff, map_serial) {
                TlbPage::Host(host_page) => {
                    // SAFETY: `host_page` is a valid 4 KiB direct guest RAM page and `off <= 0xffc`.
                    u32::from_le(unsafe {
                        std::ptr::read_unaligned(host_page.add(off as usize).cast::<u32>())
                    })
                }
                TlbPage::Phys(phys_page) => {
                    self.device_memory.physical().read::<u32>(PAddr(phys_page.0 + off))
                }
                TlbPage::Unmapped => 0,
            };
        }
        gpu_memory.read_u32(gpu_addr)
    }

    /// Reads a single-page `u64` from GPU virtual memory via the cached physical TLB.
    #[inline(always)]
    #[must_use]
    pub fn read_u64_fast(
        &mut self,
        gpu_memory: &MemoryManager,
        gpu_addr: GPUVAddr,
        map_serial: u64,
    ) -> u64 {
        let off = gpu_addr & 0xfff;
        if off <= 0xff8 {
            return match self.lookup_gpu_page_tlb_fast(gpu_memory, gpu_addr & !0xfff, map_serial) {
                TlbPage::Host(host_page) => {
                    // SAFETY: `host_page` is a valid 4 KiB direct guest RAM page and `off <= 0xff8`.
                    u64::from_le(unsafe {
                        std::ptr::read_unaligned(host_page.add(off as usize).cast::<u64>())
                    })
                }
                TlbPage::Phys(phys_page) => {
                    self.device_memory.physical().read::<u64>(PAddr(phys_page.0 + off))
                }
                TlbPage::Unmapped => 0,
            };
        }
        gpu_memory.read_u64(gpu_addr)
    }

    #[must_use]
    pub fn lookup_gpu_page_device(
        &mut self,
        gpu_memory: &MemoryManager,
        gpu_page: GPUVAddr,
    ) -> Option<DAddr> {
        let map_serial = gpu_memory.remap_serial();
        self.lookup_gpu_page_device_fast(gpu_memory, gpu_page, map_serial)
    }

    pub fn set_read_run_page_filter(&mut self, filter: ReadRunPageFilter) {
        self.read_run_page_allowed = Some(filter);
    }

    /// False when the page under `device_addr` can't be one the guest reads back
    /// (`note_report_pending` would return false).
    #[must_use]
    pub fn may_be_read_back_page(&self, device_addr: DAddr) -> bool {
        let page = align_down(device_addr, DEVICE_PAGESIZE);
        page >= self.read_back_first
            && page <= self.read_back_last
            && self.read_back_pages.binary_search_by_key(&page, |entry| entry.page).is_ok()
    }

    /// The core consumed the read traps of these pages for a read the texture cache answered: the
    /// next GPU write here must arm them again (`get_flush_area` forgets them otherwise).
    pub fn forget_read_traps(&mut self, device_addr: DAddr, size: u64) {
        let begin = align_down(device_addr, DEVICE_PAGESIZE);
        self.read_trapped_ranges
            .subtract(begin, align_up(device_addr + size, DEVICE_PAGESIZE) - begin);
    }

    /// Without downloads at every fence, a guest CPU read is the only way GPU-written buffer data
    /// reaches guest memory, so reads must ask the buffer cache (`get_flush_area`).
    #[must_use]
    pub fn flushes_on_cpu_read(&self) -> bool {
        !self.async_buffer_downloads()
    }

    #[must_use]
    pub fn last_graphics_storage_pipeline(&self) -> Option<usize> {
        if self.last_graphics_ssbo_channel == self.current_channel_id
            && self.last_graphics_ssbo_deletions == self.buffer_deletions
        {
            self.last_graphics_ssbo_pipeline
        } else {
            None
        }
    }

    pub fn set_last_graphics_storage_pipeline(&mut self, pipeline: Option<usize>) {
        self.last_graphics_ssbo_pipeline = pipeline;
        self.last_graphics_ssbo_channel = self.current_channel_id;
        self.last_graphics_ssbo_deletions = self.buffer_deletions;
    }

    pub fn clear_last_graphics_storage_pipeline(&mut self) {
        self.last_graphics_ssbo_pipeline = None;
    }

    #[must_use]
    pub fn buffer_deletions(&self) -> u64 {
        self.buffer_deletions
    }

    pub fn watch_query_buffer(&mut self, handle: ash::vk::Buffer) {
        if !self.query_watched_buffers.contains(&handle) {
            self.query_watched_buffers.push(handle);
        }
    }

    #[must_use]
    pub fn query_watched_buffer_deleted(&self) -> bool {
        self.query_watched_buffer_deleted
    }

    pub fn clear_query_watched_buffers(&mut self) {
        self.query_watched_buffers.clear();
        self.query_watched_buffer_deleted = false;
    }

    #[must_use]
    pub fn cpu_dirty_serial(&self) -> u64 {
        self.memory_tracker.cpu_dirty_serial()
    }

    #[must_use]
    pub fn external_cpu_dirty_serial(&self) -> u64 {
        self.memory_tracker.external_cpu_dirty_serial()
    }

    #[must_use]
    pub fn tracked_write_serial(&self) -> u64 {
        self.memory_tracker.tracked_write_serial()
    }

    #[must_use]
    pub fn clean_since(
        &self,
        saved_ext_serial: u64,
        saved_tracked_serial: u64,
        addr: DAddr,
        size: u64,
    ) -> bool {
        self.memory_tracker.clean_since(saved_ext_serial, saved_tracked_serial, addr, size)
    }

    #[must_use]
    pub fn gpu_dirty_serial(&self) -> u64 {
        self.memory_tracker.gpu_dirty_serial()
    }

    #[must_use]
    pub fn nx2_has_owed(&self, runtime: &mut Runtime<'_>) -> bool {
        runtime.nx2_slots().has_owed()
    }

    #[must_use]
    pub fn draw_generation(&self) -> u64 {
        self.draw_generation
    }

    /// Checks whether the specific storage buffers read by handle programs (`ssbo_masks`) are
    /// clean enough to defer indirect handle-program evaluation to `GPURender` (single-range,
    /// not GPU-written, not owed), and records their device ranges in `deferred_direct_pages` so
    /// any later host/inline write drains `GPURender` first.
    #[must_use]
    pub fn can_defer_indirect_handles(
        &mut self,
        runtime: &mut Runtime<'_>,
        has_owed: bool,
        ssbo_masks: &[u64; STAGES],
    ) -> bool {
        if !self.has_channel() {
            return false;
        }
        let channel_state = &channel!(self);
        for (stage, &want_mask) in ssbo_masks.iter().enumerate() {
            let mask = channel_state.enabled_storage_buffers[stage] & want_mask;
            for idx in enabled_bits(mask) {
                let b = &channel_state.storage_buffers[stage][idx as usize];
                if b.segment_count != 0 {
                    return false;
                }
                if b.size == 0 {
                    continue;
                }
                let size = u64::from(b.size);
                if nx2::nx2_may_be_gpu_written(b.device_addr, size)
                    || (has_owed && runtime.nx2_owes(b.device_addr, size))
                {
                    return false;
                }
            }
        }
        let channel_id = self.current_channel_id;
        for (stage, &want_mask) in ssbo_masks.iter().enumerate() {
            let mask = self.channel_storage[channel_id].enabled_storage_buffers[stage] & want_mask;
            for idx in enabled_bits(mask) {
                let b = self.channel_storage[channel_id].storage_buffers[stage][idx as usize];
                if b.size != 0 {
                    let size = u64::from(b.size);
                    if self.deferred_direct_pages.mark_added(b.device_addr, size) {
                        let page_start = b.device_addr & !DEVICE_PAGEMASK;
                        let page_end =
                            b.device_addr.saturating_add(size).saturating_add(DEVICE_PAGEMASK)
                                & !DEVICE_PAGEMASK;
                        nx2_fast_draw::note_deferred_direct(page_start, page_end - page_start);
                    }
                }
            }
        }
        true
    }

    #[must_use]
    pub fn all_graphics_storage_clean_since(
        &self,
        runtime: &mut Runtime<'_>,
        has_owed: bool,
        saved_ext: u64,
        saved_tracked: u64,
        saved_cb_serial: u64,
    ) -> bool {
        if !self.has_channel() {
            return false;
        }
        let channel_state = &channel!(self);
        let tracked_same = saved_ext == self.memory_tracker.external_cpu_dirty_serial()
            && saved_tracked == self.memory_tracker.tracked_write_serial();
        let cb_same = saved_cb_serial == nx2_fast_draw::device_write_serial();
        const MAX_CACHED_STORAGE_SCAN_BYTES: u32 = 256 * 1024;
        for stage in 0..STAGES {
            for idx in enabled_bits(channel_state.enabled_storage_buffers[stage]) {
                let b = &channel_state.storage_buffers[stage][idx as usize];
                if b.segment_count != 0 {
                    return false;
                }
                if b.size == 0 {
                    continue;
                }
                if has_owed && runtime.nx2_owes(b.device_addr, u64::from(b.size)) {
                    return false;
                }
                if b.size > MAX_CACHED_STORAGE_SCAN_BYTES
                    || !self.device_memory.is_range_cached(b.device_addr, b.size as usize)
                {
                    return false;
                }
                if !tracked_same
                    && !self.memory_tracker.clean_since(
                        saved_ext,
                        saved_tracked,
                        b.device_addr,
                        u64::from(b.size),
                    )
                {
                    return false;
                }
                if !cb_same
                    && !nx2_fast_draw::device_writes_clean_since(
                        saved_cb_serial,
                        b.device_addr,
                        b.device_addr + u64::from(b.size),
                    )
                {
                    return false;
                }
            }
        }
        true
    }

    #[must_use]
    pub fn any_graphics_storage_overlaps(&self, delta: &nx2_fast_draw::Delta) -> bool {
        if delta.num_device_writes == 0 || !self.has_channel() {
            return false;
        }
        let channel_state = &channel!(self);
        let count = delta.num_device_writes as usize;
        for stage in 0..STAGES {
            for idx in enabled_bits(channel_state.enabled_storage_buffers[stage]) {
                let b = &channel_state.storage_buffers[stage][idx as usize];
                if b.segment_count != 0 {
                    return true;
                }
                if b.size == 0 {
                    continue;
                }
                let b_begin = b.device_addr;
                let b_end = b_begin + u64::from(b.size);
                for w in 0..count {
                    if delta.device_begin[w] < b_end && b_begin < delta.device_end[w] {
                        return true;
                    }
                }
            }
        }
        false
    }

    #[must_use]
    pub fn graphics_storage_buffer_gpu_addr(&self, stage: usize, ssbo_index: usize) -> GPUVAddr {
        channel!(self).storage_buffers[stage][ssbo_index].gpu_addr
    }

    #[must_use]
    pub fn graphics_storage_buffer_device_range(
        &self,
        stage: usize,
        ssbo_index: usize,
    ) -> (DAddr, u32) {
        let b = &channel!(self).storage_buffers[stage][ssbo_index];
        (b.device_addr, b.size)
    }

    #[must_use]
    pub fn device_memory(&self) -> &Arc<MaxwellDeviceMemoryManager> {
        &self.device_memory
    }

    pub fn set_pending_cpu_writes(&mut self, source: PendingCpuWrites) {
        self.pending_cpu_writes = Some(source);
    }

    /// Switch 2 GPU-written command lists (nx2.h, g_nx2_command_list_pages). While collecting (a
    /// compute dispatch or a DMA copy being recorded), writes to command list pages are noted;
    /// `nx2_copy_list_pages` then records copies of those pages into host memory after the work.
    pub fn nx2_collect_list_copies(&mut self, collect: bool) {
        self.nx2_collect_list_copies = collect;
        if !collect {
            self.nx2_list_copy_requests.clear();
        }
    }

    #[must_use]
    pub fn nx2_has_list_copy_requests(&self) -> bool {
        !self.nx2_list_copy_requests.is_empty()
    }

    /// Pages a dispatch's `note_work_recorded` records early downloads of.
    #[must_use]
    pub fn has_early_downloads(&self) -> bool {
        !self.early_pages.is_empty()
    }

    /// Drops queued speculative early-download pages (actual CPU reads still flush on demand).
    pub fn drop_early_downloads(&mut self) {
        self.early_pages.clear();
    }

    /// Whether `download_memory(device_addr, size)` would download nothing: no deferred CPU read
    /// ranges, and no GPU-modified range on the pages it visits.
    #[must_use]
    pub fn downloads_nothing(&self, device_addr: DAddr, size: u64) -> bool {
        if self.download_cpu_read_ranges {
            return false;
        }
        let begin = align_down(device_addr, DEVICE_PAGESIZE);
        let end = align_up(device_addr + size, DEVICE_PAGESIZE);
        !self.is_region_gpu_modified(begin, (end - begin) as usize)
    }

    #[must_use]
    pub fn has_deferred_cpu_read_ranges(&self) -> bool {
        self.download_cpu_read_ranges
    }

    /// The buffer that holds a whole range, and the range's offset in it.
    fn visit_host(&self, device_addr: DAddr, size: u32) -> (Option<&Buffer>, u32) {
        let id = self.page_table[(device_addr >> CACHING_PAGEBITS) as usize];
        if id.is_valid() {
            let buffer = &self.slot_buffers[id];
            if buffer.is_in_bounds(device_addr, u64::from(size)) {
                return (Some(buffer), buffer.offset(device_addr));
            }
        }
        (None, 0)
    }

    /// Visits the uniform and storage buffers bound for the last draw or dispatch with the cached
    /// host buffer holding each range, if one does, for diagnostics. Nothing is created or
    /// synchronized. Stage 5 is compute. `func(stage, storage, index, written, binding, size, host,
    /// offset)`.
    pub fn for_each_bound_buffer(
        &self,
        compute: bool,
        mut func: impl FnMut(u32, bool, u32, bool, &Binding, u32, Option<&Buffer>, u32),
    ) {
        let mut visit =
            |stage: u32, storage: bool, index: u32, written: bool, binding: &Binding, size: u32| {
                if binding.device_addr == 0 || size == 0 {
                    return;
                }
                let (host, offset) = self.visit_host(binding.device_addr, size);
                func(stage, storage, index, written, binding, size, host, offset);
            };
        let channel_state = &channel!(self);
        if compute {
            let sizes = channel_state.compute_uniform_buffer_sizes.as_ref();
            for index in enabled_bits(channel_state.enabled_compute_uniform_buffer_mask) {
                let binding = &channel_state.compute_uniform_buffers[index as usize];
                let size = sizes.map_or(binding.size, |s| binding.size.min(s[index as usize]));
                visit(5, false, index, false, binding, size);
            }
            for index in enabled_bits(channel_state.enabled_compute_storage_buffers) {
                let binding = &channel_state.compute_storage_buffers[index as usize];
                let written = (channel_state.written_compute_storage_buffers >> index) & 1 != 0;
                visit(5, true, index, written, binding, binding.size);
            }
            return;
        }
        let sizes = channel_state.uniform_buffer_sizes.as_ref();
        for stage in 0..STAGES {
            for index in enabled_bits(channel_state.enabled_uniform_buffer_masks[stage]) {
                let binding = &channel_state.uniform_buffers[stage][index as usize];
                let size =
                    sizes.map_or(binding.size, |s| binding.size.min(s[stage][index as usize]));
                visit(stage as u32, false, index, false, binding, size);
            }
            for index in enabled_bits(channel_state.enabled_storage_buffers[stage]) {
                let binding = &channel_state.storage_buffers[stage][index as usize];
                let written = (channel_state.written_storage_buffers[stage] >> index) & 1 != 0;
                visit(stage as u32, true, index, written, binding, binding.size);
            }
        }
    }

    /// The stage and the slot of each uniform buffer that the last draw's programs read and that nothing is bound to, for
    /// diagnostics.
    pub fn unbound_uniforms(&self) -> Vec<(usize, u32)> {
        let state = &channel!(self);
        let stages = state.enabled_uniform_buffer_masks.iter().enumerate();
        let slots =
            stages.flat_map(|(stage, mask)| enabled_bits(*mask).map(move |slot| (stage, slot)));
        slots
            .filter(|(stage, slot)| state.uniform_buffers[*stage][*slot as usize].size == 0)
            .collect()
    }

    /// The host buffer that the root tables were last bound from, for diagnostics: it, where in it, and how much.
    pub fn root_tables_binding(&self) -> (ash::vk::Buffer, u32, u32) {
        let RootTablesStreamCache { reference, size, .. } = &self.root_tables_stream_cache;
        (reference.buffer, reference.offset, *size)
    }

    /// Visits the vertex buffer slots and the index buffer bound for the last draw, with the cached
    /// host buffer holding each range, if one does, for diagnostics. Nothing is created or
    /// synchronized, exactly as `for_each_bound_buffer`. `is_index` distinguishes the index buffer
    /// (slot 0) from vertex streams (`slot` is the stream index).
    pub fn for_each_bound_vertex_buffer(
        &self,
        mut func: impl FnMut(bool, u32, &Binding, Option<&Buffer>, u32),
    ) {
        let mut visit = |is_index: bool, slot: u32, binding: &Binding| {
            if binding.device_addr == 0 || binding.size == 0 || binding.buffer_id == NULL_BUFFER_ID
            {
                return;
            }
            let (host, offset) = self.visit_host(binding.device_addr, binding.size);
            func(is_index, slot, binding, host, offset);
        };
        for index in 0..NUM_VERTEX_BUFFERS {
            visit(false, index, &self.v_buffer[index as usize]);
        }
        visit(true, 0, &channel!(self).index_buffer);
    }

    /// Return true when a region has ever been uploaded/synchronized or GPU-modified.
    #[must_use]
    pub fn is_region_ever_synchronized(&self, addr: DAddr, size: usize) -> bool {
        self.memory_tracker.is_region_ever_synchronized(addr, size as u64)
    }

    /// Return true when a region has ever been bound/read by a draw or compute dispatch (excludes
    /// RecordPayloadSyncs / ObtainCPUBuffer / DMA copy traffic).
    #[must_use]
    pub fn is_region_shader_read(&self, addr: DAddr, size: usize) -> bool {
        self.shader_read_pages.any(addr, size as u64)
    }

    pub fn set_draw_indirect(&mut self, current_draw_indirect: Option<IndirectParams>) {
        self.current_draw_indirect = current_draw_indirect;
    }

    pub fn buffer_operations(
        &mut self,
        runtime: &mut Runtime<'_>,
        mut func: impl FnMut(&mut Self, &mut Runtime<'_>),
    ) {
        loop {
            channel!(self).has_deleted_buffers = false;
            func(self, runtime);
            if !channel!(self).has_deleted_buffers {
                break;
            }
        }
    }

    /// The vertex streams that resolved to memory, the ones `bind_host_vertex_buffers` binds.
    #[must_use]
    pub fn enabled_vertex_buffers_mask(&self) -> u32 {
        self.enabled_vertex_buffers_mask
    }

    #[must_use]
    pub fn has_any_graphics_texture_buffers(&self) -> bool {
        self.has_channel() && channel!(self).enabled_texture_buffers_stage_mask != 0
    }

    #[must_use]
    pub fn nx2_is_list_page_range(&self, device_addr: DAddr, size: u64) -> bool {
        if size == 0
            || !nx2::G_NX2_HAS_COMMAND_LIST_PAGES.load(std::sync::atomic::Ordering::Relaxed)
        {
            return false;
        }
        let mut found = false;
        nx2::nx2_for_each_command_list_page(device_addr, size, |_| {
            found = true;
            false
        });
        found
    }

    pub(super) fn reset_native_uniform_upload_history(&mut self) {
        self.native_indirect_uniforms_this_frame.clear();
        self.last_native_indirect_begin = 0;
        self.last_native_indirect_end = 0;
    }

    /// The buffers of `ForEachBufferInRange`, in its order. It calls a function on each, which may
    /// not change the page table.
    pub(super) fn buffers_in_range(&self, device_addr: DAddr, size: u64) -> Vec<BufferId> {
        let mut result = Vec::new();
        let page_end = (device_addr + size).div_ceil(CACHING_PAGESIZE);
        let mut page = device_addr >> CACHING_PAGEBITS;
        while page < page_end {
            let buffer_id = self.page_table[page as usize];
            if !buffer_id.is_valid() {
                page += 1;
                continue;
            }
            result.push(buffer_id);
            let buffer = &self.slot_buffers[buffer_id];
            let end_addr = buffer.cpu_addr() + buffer.size_bytes() as u64;
            page = end_addr.div_ceil(CACHING_PAGESIZE);
        }
        result
    }

    pub(super) const fn is_range_granular(device_addr: DAddr, size: usize) -> bool {
        (device_addr & !DEVICE_PAGEMASK) == ((device_addr + size as u64) & !DEVICE_PAGEMASK)
    }

    /// Lands the GPU-written list words owed in [device_addr, +size) in guest memory at once, as
    /// FlushRegion does (waits for the host GPU), and tells the buffer cache as
    /// RasterizerVulkan::InvalidateCachedWrites would.
    pub(super) fn nx2_land_owed(
        &mut self,
        runtime: &mut Runtime<'_>,
        device_addr: DAddr,
        size: u64,
    ) {
        let landed = runtime.nx2_land_owed(device_addr, size, OwedReader::Flush);
        for (word, value, real) in landed {
            if !land_owed_word(&self.device_memory, word, value, real) {
                continue;
            }
            self.claim_cpu_writes(&[(word, 4)]);
            self.write_memory(runtime, word, 4, true, true, false);
        }
    }

    /// The host GPU writes [device_addr, +size) of `buffer`: an owed list word it covers only in
    /// part gets its slot word's other bytes in `buffer` first, and the range grows over the whole
    /// word, so the write's download lands all of it in guest memory. The range as it is then.
    pub(super) fn nx2_widen_over_owed(
        &mut self,
        runtime: &mut Runtime<'_>,
        buffer: BufferId,
        device_addr: DAddr,
        size: u32,
    ) -> (DAddr, u32) {
        let Some(owed) = runtime.nx2_owed_span(device_addr, u64::from(size)) else {
            return (device_addr, size);
        };
        let buffer = &mut self.slot_buffers[buffer];
        let device_memory = &self.device_memory;
        let mut patch = |begin: DAddr, end: DAddr| {
            if begin >= end || !buffer.is_in_bounds(begin, end - begin) {
                return false;
            }
            let offset = u64::from(buffer.offset(begin));
            let bytes = (end - begin) as u32;
            if !runtime.nx2_patch_owed(
                device_memory,
                begin,
                bytes,
                buffer.handle(),
                offset,
                OwedReader::Bind,
            ) {
                return false;
            }
            buffer.mark_usage(runtime, offset, u64::from(bytes));
            true
        };
        let end = device_addr + u64::from(size);
        let begin = if patch(owed.0, device_addr) { owed.0 } else { device_addr };
        let last = if patch(end, owed.1) { owed.1 } else { end };
        (begin, (last - begin) as u32)
    }

    #[must_use]
    pub(super) fn bind_memo_sync_hit(
        &self,
        memo: &mut BindMemo,
        buffer_id: BufferId,
        device_addr: DAddr,
        size: u32,
    ) -> bool {
        if !memo.valid
            || memo.channel != self.current_channel_id
            || memo.buffer_id != buffer_id
            || memo.device_addr != device_addr
            || memo.size != size
            || memo.deletions != self.buffer_deletions
            || memo.frame != self.frame_tick
        {
            return false;
        }
        let cur_gpu = self.memory_tracker.gpu_dirty_serial();
        if memo.gpu_serial != cur_gpu {
            if memo.may_be_gpu_written || memo.gpu_written_gen != nx2::nx2_gpu_written_generation()
            {
                return false;
            }
            memo.gpu_serial = cur_gpu;
        }
        if !self.memory_tracker.clean_since(
            memo.ext_cpu_serial,
            memo.tracked_write_serial,
            device_addr,
            u64::from(size),
        ) {
            return false;
        }
        memo.tracked_write_serial = self.memory_tracker.tracked_write_serial();
        true
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn bind_memo_note(
        &self,
        runtime: &Runtime<'_>,
        memo: &mut BindMemo,
        buffer_id: BufferId,
        device_addr: DAddr,
        size: u32,
        ext_cpu_before: u64,
        tracked_before: u64,
        usage_marked: bool,
        owes: bool,
        native_checked: bool,
    ) {
        if owes
            || self.memory_tracker.external_cpu_dirty_serial() != ext_cpu_before
            || self.memory_tracker.tracked_write_serial() != tracked_before
        {
            memo.valid = false;
            return;
        }
        const MAX_GPU_WRITTEN_SCAN_SIZE: u32 = 256 * 1024;
        let gpu_written_gen = nx2::nx2_gpu_written_generation();
        let may_be_gpu_written = size > MAX_GPU_WRITTEN_SCAN_SIZE
            || nx2::nx2_may_be_gpu_written(device_addr, u64::from(size));
        *memo = BindMemo {
            channel: self.current_channel_id,
            buffer_id,
            device_addr,
            size,
            deletions: self.buffer_deletions,
            ext_cpu_serial: ext_cpu_before,
            tracked_write_serial: tracked_before,
            gpu_serial: self.memory_tracker.gpu_dirty_serial(),
            gpu_written_gen,
            frame: self.frame_tick,
            tick: runtime.current_tick(),
            may_be_gpu_written,
            valid: true,
            usage_marked,
            native_checked,
        };
    }

    pub(super) fn note_uniform_write(&mut self, device_addr: DAddr, size: u64) {
        if size == 0 {
            return;
        }
        let keep = &mut self.uniform_keep;
        let write_end = device_addr + size;
        // Clear overlapping kept slots immediately so mid-draw GPU writes (e.g. transform feedback
        // or an earlier stage's SSBO before a later stage's UBO) invalidate before the next
        // bind_host_graphics_uniform_buffer, without overflowing memory_writes.
        for ((clean, deferred), ranges) in
            keep.clean.iter_mut().zip(&mut keep.deferred_clean).zip(&keep.ranges)
        {
            let active = *clean | *deferred;
            if active == 0 {
                continue;
            }
            for index in enabled_bits(active) {
                let (begin, kept_size) = ranges[index as usize];
                if device_addr < begin + u64::from(kept_size) && begin < write_end {
                    let bit = !(1u32 << index);
                    *clean &= bit;
                    *deferred &= bit;
                }
            }
        }
    }

    /// Whether GPU-written buffer ranges are copied back to guest memory at the next fence;
    /// otherwise only when something flushes them (below High GPU accuracy). Not
    /// for Switch 2 titles, whose CPU rarely reads GPU-written memory, while the copies of every
    /// fence cost bandwidth and hold the cache. NX2EMU_BUFFER_DOWNLOADS=0/1 forces it.
    #[must_use]
    pub(super) fn async_buffer_downloads(&self) -> bool {
        static FORCED: OnceLock<Option<bool>> = OnceLock::new();
        let forced = *FORCED.get_or_init(|| {
            std::env::var("NX2EMU_BUFFER_DOWNLOADS").ok().map(|value| !value.starts_with('0'))
        });
        forced.unwrap_or(!self.has_channel())
    }

    /// Whether a GPU write to this range is copied back at the next fence. Ranges the guest CPU has
    /// read (Preflushable, set by the first reactive flush) always are: later reads skip the flush
    /// and rely on these downloads, e.g. collision meshes skinned by compute shaders.
    #[must_use]
    pub(super) fn downloads_at_fence(&mut self, device_addr: DAddr, size: u64) -> bool {
        self.async_buffer_downloads()
            || self.memory_tracker.is_region_preflushable(device_addr, size)
    }

    /// Whether the range holds GPU-written data that no fence downloads (not Preflushable).
    #[must_use]
    pub(super) fn has_gpu_writes_not_downloaded_at_fence(
        &mut self,
        device_addr: DAddr,
        size: u64,
    ) -> bool {
        if self.async_buffer_downloads() {
            return false;
        }
        let mut ranges = Vec::new();
        self.memory_tracker.for_each_download_range(device_addr, size, false, |start, size| {
            ranges.push((start, size));
        });
        for (start, range_size) in ranges {
            let mut covered = 0;
            self.memory_tracker.for_each_preflushable_range(start, range_size, |lower, length| {
                let begin = lower.max(start);
                let end = (lower + length).min(start + range_size);
                covered += end.saturating_sub(begin);
            });
            if covered < range_size {
                return true;
            }
        }
        false
    }

    /// Queues a GPU write for download at the next fence where `downloads_at_fence` holds. With only
    /// Preflushable marks, just the marked pages are queued: a write that covers one marked page of
    /// a large buffer would otherwise copy the whole buffer back at every fence.
    pub(super) fn queue_fence_download(&mut self, device_addr: DAddr, size: u64) {
        static EXACT: OnceLock<bool> = OnceLock::new();
        let exact = *EXACT.get_or_init(|| {
            !std::env::var("NX2EMU_EXACT_PREFLUSH").is_ok_and(|value| value.starts_with('0'))
        });
        if self.async_buffer_downloads() {
            self.uncommitted_gpu_modified_ranges.add(device_addr, size);
            self.arm_read_traps(device_addr, size);
            return;
        }
        if !exact {
            if self.memory_tracker.is_region_preflushable(device_addr, size) {
                self.uncommitted_gpu_modified_ranges.add(device_addr, size);
            }
            self.arm_read_traps(device_addr, size);
            return;
        }
        let end = device_addr + size;
        let uncommitted = &mut self.uncommitted_gpu_modified_ranges;
        self.memory_tracker.for_each_preflushable_range(device_addr, size, |begin, length| {
            let lower = begin.max(device_addr);
            let upper = (begin + length).min(end);
            if lower < upper {
                uncommitted.add(lower, upper - lower);
            }
        });
        self.arm_read_traps(device_addr, size);
    }

    pub fn set_image_read_trap_guards(
        &mut self,
        image_gpu_modified: Arc<ActivePageFilter>,
        image_async_downloads: Arc<ActivePageFilter>,
    ) {
        self.image_gpu_modified = Some(image_gpu_modified);
        self.image_async_downloads = Some(image_async_downloads);
    }

    /// GPU writes that are not downloaded at fences: trap the guest CPU's next read of their pages,
    /// which flushes them on demand (or marks them Preflushable with preflushing enabled).
    pub(super) fn arm_read_traps(&mut self, device_addr: DAddr, size: u64) {
        let begin = align_down(device_addr, DEVICE_PAGESIZE);
        let end = align_up(device_addr + size, DEVICE_PAGESIZE);
        // Only the parts not armed yet: the core visits each page it is given, and a buffer the GPU
        // rewrites every frame is mostly still armed (the guest read a few of its pages).
        let device_memory = &self.device_memory;
        self.read_trapped_ranges.arm(begin, end - begin, |part, part_size| {
            device_memory.arm_read_traps(part, part_size as usize);
        });
    }
}

/// `BufferCache::BufferCache`, but for what it does with the runtime (`buffer_cache_`).
pub(super) fn new_buffer_cache(device_memory: Arc<MaxwellDeviceMemoryManager>) -> BufferCache {
    let tracker: Arc<dyn DeviceTracker> = Arc::clone(&device_memory) as Arc<dyn DeviceTracker>;
    BufferCache {
        channel_storage: Vec::new(),
        free_channel_ids: VecDeque::new(),
        channel_map: FastHashMap::default(),
        current_channel_id: UNSET_CHANNEL,
        any_buffer_uploaded: false,
        native_indirect_uniforms_this_frame: RangeSet::default(),
        last_native_indirect_begin: 0,
        last_native_indirect_end: 0,
        native_indirect_hashes: FastHashMap::default(),
        next_buffer_creation_id: 1,
        compute_launch: ComputeLaunch::default(),
        device_memory,
        slot_buffers: SlotVector::default(),
        delayed_destruction_ring: DelayedDestructionRing::default(),
        current_draw_indirect: None,
        last_index_count: 0,
        enabled_vertex_buffers_mask: 0,
        stale_vertex_buffers_mask: 0,
        vertex_buffers_serial: 0,
        v_buffer: [Binding::default(); 32],
        geometry_syncs: [GeometrySync::default(); VERTICES + 1],
        vertex_touches: [TouchMemo::default(); VERTICES],
        vertex_bind_fast_check: VertexBindFastCheck::default(),
        uniform_touches: [[TouchMemo::default(); GRAPHICS_UNIFORMS]; STAGES],
        index_touch: TouchMemo::default(),
        index_usage_memo: IndexUsageMemo::default(),
        uniform_bind_memo: [[BindMemo::default(); GRAPHICS_UNIFORMS]; STAGES],
        storage_bind_memo: Box::new([[BindMemo::default(); STORAGES]; STAGES]),
        compute_uniform_bind_memo: [BindMemo::default(); COMPUTE_UNIFORMS],
        compute_storage_bind_memo: Box::new([BindMemo::default(); STORAGES]),
        find_memos: Box::new([FindMemo::default(); 512]),
        single_ranges: Box::new([SingleRangeMemo::default(); 1024]),
        clean_upload_memos: Box::new([CleanUploadMemo::default(); 1024]),
        buffer_deletions: 0,
        query_watched_buffers: Vec::new(),
        query_watched_buffer_deleted: false,
        last_graphics_ssbo_pipeline: None,
        last_graphics_ssbo_channel: UNSET_CHANNEL,
        last_graphics_ssbo_deletions: !0,
        draw_generation: 1,
        ubo_keep_verify: std::env::var("NX2EMU_UBO_KEEP_VERIFY")
            .is_ok_and(|value| value.starts_with('1')),
        uniform_keep: UniformKeep::default(),
        upload_copies: Vec::new(),
        memory_tracker: MemoryTrackerBase::new(tracker),
        uncommitted_gpu_modified_ranges: RangeSet::default(),
        read_trapped_ranges: ReadTrapTracker::default(),
        image_gpu_modified: None,
        image_async_downloads: None,
        cpu_read_ranges: RangeSet::default(),
        download_cpu_read_ranges: false,
        gpu_modified_ranges: RangeSet::default(),
        committed_gpu_modified_ranges: VecDeque::new(),
        async_buffers: VecDeque::new(),
        pending_downloads: VecDeque::new(),
        pending_download_ranges: VecDeque::new(),
        pending_cpu_writes: None,
        current_buffer: None,
        read_downloads: VecDeque::new(),
        read_run_page_allowed: None,
        read_download_ranges: RangeSet::default(),
        read_back_pages: Vec::new(),
        read_back_first: !0,
        read_back_last: 0,
        pending_reports: Vec::new(),
        early_pages: Vec::new(),
        read_back_reads: 0,
        early_bytes_this_frame: 0,
        pending_early_downloads: 0,
        early_landing_checks: 0,
        early_dispatch_checks: 0,
        async_buffers_death_ring: VecDeque::new(),
        guest_uint8_indices: Vec::new(),
        lru_cache: LeastRecentlyUsedCache::default(),
        virtual_ranges: VirtualRangeCache::default(),
        graphics_segments: Vec::new(),
        compute_segments: Vec::new(),
        frame_tick: 0,
        frame_created_buffers: Vec::new(),
        total_used_memory: 0,
        buffer_bytes: 0,
        minimum_memory: 0,
        critical_memory: 0,
        inline_buffer_id: BufferId::default(),
        page_table: vec![BufferId::default(); PAGE_TABLE_SIZE].into_boxed_slice(),
        shader_read_pages: FastPageBitmap::new(),
        tmp_buffer: ScratchBuffer::new(0),
        nx2_list_pages: Arc::new(SharedListPagesState::new()),
        nx2_retired_list_copies: Vec::new(),
        nx2_list_copy_requests: Vec::new(),
        nx2_collect_list_copies: false,
        root_tables_stream_cache: RootTablesStreamCache::default(),
        engine_written_pages: FastPageBitmap::new(),
        deferred_direct_pages: ClearablePageBitmap::new(),
        binding_cache: vec![[CachedBinding::default(); BINDING_CACHE_WAYS]; BINDING_CACHE_SETS]
            .into_boxed_slice()
            .try_into()
            .ok()
            .expect("exact length"),
        cbuf_watch_pages: FastHashSet::default(),
        zcopy_page_memo: Box::new([u64::MAX; 512]),
        zcopy_page_memo_epoch: (u64::MAX, u64::MAX, u64::MAX),
    }
}
