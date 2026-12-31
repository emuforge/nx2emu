//! `video_core/renderer_vulkan/vk_buffer_cache` (.h, .cpp) and `vk_buffer_cache_base` (.cpp) of
//! The upstream reference, with what it uses of `vertex_repack` (.h) and `vk_texel_buffer_range` (.h).
//!
//! SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
//! SPDX-License-Identifier: GPL-3.0-or-later
//! SPDX-License-Identifier: GPL-2.0-or-later
//!
//! [`BufferCacheRuntime`] is what the C++ class owns, and [`Runtime`] is it together with what the
//! class has references to. All calls to the scheduler, the arena and the staging pool go through
//! the small functions at the start of `Runtime`.

use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::collections::VecDeque;
use std::ops::{Deref, DerefMut};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use ash::vk;
use nx2_gpu::engines::maxwell_3d::{IndexFormat, PrimitiveTopology, Regs, vertex_attribute};

use crate::buffer_cache::buffer_base::{BufferBase, NullBufferParams};
use crate::buffer_cache::buffer_cache_base::{BufferId, HostBindings};
use crate::buffer_cache::device_memory_manager::MaxwellDeviceMemoryManager;
use crate::buffer_cache::nx2_async_readback::T_READING;
use crate::buffer_cache::nx2_owed_words::OwedReader;
use crate::buffer_cache::texel_view_cache::{BoundView, TexelViewCache};
use crate::buffer_cache::uniform_stream_reuse::{
    DIRECT_BINDS, DIRECT_BINDS_MAX, DeferredStreamUniform, MAX_BYTES as REUSE_MAX_BYTES,
    MISS_STREAK, NUM_SLOTS as REUSE_NUM_SLOTS, NUM_STAGES as REUSE_NUM_STAGES, UniformStreamReuse,
    slot_size_compatible, uniform_stream_reuse_enabled,
};
use crate::buffer_cache::usage_tracker::UsageTracker;
use crate::cache_types::DAddr;
use crate::common::slot_vector::SlotVector;
use crate::delayed_destruction_ring::DelayedDestructionRing;
use crate::renderer_vulkan::maxwell_to_vk;
use crate::renderer_vulkan::nx2_list_slots::{self, Nx2ListSlots};
use crate::renderer_vulkan::vk_buffer_arena::{Barrier, BufferArena, CopyMode};
use crate::renderer_vulkan::vk_compute_pass::{QuadIndexedPass, Uint8Pass, VertexRepackPass};
use crate::renderer_vulkan::vk_descriptor_pool::DescriptorPool;
use crate::renderer_vulkan::vk_master_semaphore::{MasterSemaphore, WaitSource};
use crate::renderer_vulkan::vk_multi_range_buffer::{MultiRangeBufferCache, MultiRangeSource};
use crate::renderer_vulkan::vk_scheduler::Scheduler;
use crate::renderer_vulkan::vk_staging_buffer_pool::{StagingBufferPool, StagingBufferRef};
use crate::renderer_vulkan::vk_state_tracker::StateTracker;
use crate::renderer_vulkan::vk_update_descriptor::{
    BindlessEntry, ComputePassDescriptorQueue, DescriptorAddress, DescriptorUpdateEntry,
    GuestDescriptorQueue,
};
use crate::surface::PixelFormat;
use crate::texture_cache::types::BufferCopy;
use crate::vulkan_common::vulkan_device::{Device, FormatType};
use crate::vulkan_common::vulkan_memory_allocator::{
    MemoryAllocator, MemoryUsage, create_after_recovery,
};
use crate::vulkan_common::vulkan_wrapper as vkw;

/// Zero-filled space after each buffer on MoltenVK. Shaders declare every constant buffer at its
/// full 64 KiB and Metal validates that length from the binding offset.
const MOLTENVK_BUFFER_TAIL: vk::DeviceSize = 65536;

/// `Settings::values.disable_buffer_reorder`
const DISABLE_BUFFER_REORDER: bool = false;

/// `vk_texel_buffer_range.h`
#[must_use]
pub fn clamp_texel_buffer_range(
    offset: u64,
    requested: u64,
    buffer_size: u64,
    alignment: u64,
    block_size: u32,
    texels_per_block: u32,
    max_elements: u32,
) -> u64 {
    if offset >= buffer_size
        || alignment == 0
        || offset % alignment != 0
        || block_size == 0
        || texels_per_block == 0
    {
        return 0;
    }
    let block_size = u64::from(block_size);
    let blocks = (requested / block_size)
        .min((buffer_size - offset) / block_size)
        .min(u64::from(max_elements / texels_per_block));
    blocks * block_size
}

/// `VertexRepackInputSupported`
#[must_use]
pub const fn vertex_repack_input_supported(dynamic_input: bool, experimental_static: bool) -> bool {
    dynamic_input || experimental_static
}

/// Pipelines without dynamic vertex input repack when the device cannot fetch the 69-byte stride.
/// NX2EMU_EXPERIMENTAL_STATIC_VERTEX_REPACK=1 forces the repack on, =0 forces it off.
#[must_use]
pub fn static_vertex_repack_enabled(stride_alignment: u32) -> bool {
    match std::env::var("NX2EMU_EXPERIMENTAL_STATIC_VERTEX_REPACK").as_deref() {
        Ok("1") => true,
        Ok("0") => false,
        _ => stride_alignment > 1 && 69 % stride_alignment != 0,
    }
}

#[must_use]
pub fn vertex_repack_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("NX2EMU_TEST_VERTEX_REPACK").as_deref() != Ok("0"))
}

/// `VertexRepackMask`
#[must_use]
pub fn vertex_repack_mask(regs: &Regs) -> u32 {
    if !vertex_repack_enabled() {
        return 0;
    }
    let mut candidates = 0u32;
    let mut excluded = 0u32;
    for attribute in &regs.vertex_attrib_format {
        let binding = attribute.buffer();
        if attribute.constant() != 0 || regs.vertex_streams[binding as usize].stride() != 69 {
            continue;
        }
        if attribute.size() == vertex_attribute::Size::Invalid {
            excluded |= 1 << binding;
            continue;
        }
        let offset = attribute.offset();
        let size = attribute.size_in_bytes();
        if offset == 65 && size == 4 {
            candidates |= 1 << binding;
        }
        if offset + size > 69 || (offset < 65 && offset + size > 65) {
            excluded |= 1 << binding;
        }
    }
    candidates & !excluded
}

/// `vkuFormatTexelBlockSize` and `vkuFormatTexelsPerBlock` of the Vulkan utility headers.
fn format_texel_block(format: vk::Format) -> (u32, u32) {
    const ASTC: [(u32, u32); 14] = [
        (4, 4),
        (5, 4),
        (5, 5),
        (6, 5),
        (6, 6),
        (8, 5),
        (8, 6),
        (8, 8),
        (10, 5),
        (10, 6),
        (10, 8),
        (10, 10),
        (12, 10),
        (12, 12),
    ];
    match format.as_raw() {
        1 | 9..=15 | 127 => (1, 1),
        2..=8 | 16..=22 | 70..=76 | 124 | 1_000_340_000..=1_000_340_001 => (2, 1),
        23..=36 | 128 => (3, 1),
        37..=69 | 77..=83 | 98..=100 | 122..=123 | 125..=126 | 129 => (4, 1),
        130 => (5, 1),
        84..=90 => (6, 1),
        91..=97 | 101..=103 | 110..=112 => (8, 1),
        104..=106 => (12, 1),
        107..=109 | 113..=115 => (16, 1),
        116..=118 => (24, 1),
        119..=121 => (32, 1),
        131..=134 | 139..=140 | 147..=150 | 153..=154 => (8, 16),
        135..=138 | 141..=146 | 151..=152 | 155..=156 => (16, 16),
        raw @ 157..=184 => {
            let (width, height) = ASTC[(raw as usize - 157) / 2];
            (16, width * height)
        }
        _ => (0, 0),
    }
}

fn make_buffer_copy(copy: &BufferCopy) -> vk::BufferCopy {
    vk::BufferCopy {
        src_offset: copy.src_offset,
        dst_offset: copy.dst_offset,
        size: copy.size as u64,
    }
}

fn index_type_from_num_elements(device: &Device, num_elements: u32) -> vk::IndexType {
    if num_elements <= 0xff && device.is_ext_index_type_uint8_supported() {
        return vk::IndexType::UINT8_EXT;
    }
    if num_elements <= 0xffff {
        return vk::IndexType::UINT16;
    }
    vk::IndexType::UINT32
}

fn bytes_per_index(index_type: vk::IndexType) -> usize {
    match index_type {
        vk::IndexType::UINT8_EXT => 1,
        vk::IndexType::UINT16 => 2,
        vk::IndexType::UINT32 => 4,
        _ => {
            eprintln!("Invalid index type={index_type:?}");
            1
        }
    }
}

fn create_buffer(
    runtime: &mut Runtime<'_>,
    size: u64,
    sparse_alignment: vk::DeviceSize,
) -> vkw::Buffer {
    let device = Arc::clone(&runtime.device);
    let mut flags = vk::BufferUsageFlags::TRANSFER_SRC
        | vk::BufferUsageFlags::TRANSFER_DST
        | vk::BufferUsageFlags::UNIFORM_TEXEL_BUFFER
        | vk::BufferUsageFlags::STORAGE_TEXEL_BUFFER
        | vk::BufferUsageFlags::UNIFORM_BUFFER
        | vk::BufferUsageFlags::STORAGE_BUFFER
        | vk::BufferUsageFlags::INDEX_BUFFER
        | vk::BufferUsageFlags::VERTEX_BUFFER
        | vk::BufferUsageFlags::INDIRECT_BUFFER;
    if device.is_ext_transform_feedback_supported() {
        flags |= vk::BufferUsageFlags::TRANSFORM_FEEDBACK_BUFFER_EXT;
    }
    if device.is_ext_conditional_rendering() {
        flags |= vk::BufferUsageFlags::CONDITIONAL_RENDERING_EXT;
    }
    if device.is_buffer_device_address_supported() {
        flags |= vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
    }
    let buffer_ci = vk::BufferCreateInfo::default()
        .size(size + if device.is_molten_vk() { MOLTENVK_BUFFER_TAIL } else { 0 })
        .usage(flags)
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    // The staging pool holds most of the memory that can be freed now.
    let memory_allocator = runtime.memory_allocator;
    create_after_recovery(
        || {
            if sparse_alignment > 1 {
                return memory_allocator.create_buffer_aligned(
                    &buffer_ci,
                    MemoryUsage::DeviceLocal,
                    sparse_alignment,
                );
            }
            let usage =
                if device.is_molten_vk() { MemoryUsage::Stream } else { MemoryUsage::DeviceLocal };
            memory_allocator.create_buffer(&buffer_ci, usage)
        },
        || {
            static LOGGED: AtomicU32 = AtomicU32::new(0);
            if LOGGED.fetch_add(1, Ordering::Relaxed) < 32 {
                eprintln!(
                    "No memory for a {size} byte buffer; freeing staging buffers and retrying"
                );
            }
            runtime.release_staging_memory();
        },
    )
    .expect("vkCreateBuffer")
}

/// A texel buffer view a binding will use, with the stamp it refreshes where its binding is
/// recorded, since a tick can complete in between.
pub type TexelView = BoundView<vk::BufferView>;

pub struct Buffer {
    base: BufferBase,
    /// The buffer's own slot, by which the runtime's list of tracked buffers names it.
    pub id: BufferId,
    device: Arc<Device>,
    buffer: vkw::Buffer,
    views: TexelViewCache<vk::BufferView>,
    tracker: UsageTracker,
    prev_tracker: UsageTracker,
    device_address: vk::DeviceAddress,
    last_usage_tick: u64,
    prev_usage_tick: u64,
    prev_not_free_gpu_tick: u64,
    last_tracked_offset: [u64; 2],
    last_tracked_size: [u64; 2],
    last_upload_tick: u64,
    is_null: bool,
    sparse_compatible: bool,
    has_usage_tracking: bool,
    curr_whole_used: bool,
    prev_whole_used: bool,
    tracker_dirty: bool,
    prev_tracker_dirty: bool,
}

impl Deref for Buffer {
    type Target = BufferBase;

    fn deref(&self) -> &BufferBase {
        &self.base
    }
}

impl DerefMut for Buffer {
    fn deref_mut(&mut self) -> &mut BufferBase {
        &mut self.base
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        let dld = self.device.get_logical().dispatch();
        for view in self.views.drain() {
            drop(vkw::BufferView::new(view, dld));
        }
    }
}

impl Buffer {
    fn of(base: BufferBase, device: Arc<Device>, buffer: vkw::Buffer, tracked_size: usize) -> Self {
        Self {
            base,
            id: BufferId::default(),
            device,
            buffer,
            views: TexelViewCache::default(),
            tracker: UsageTracker::new(tracked_size),
            prev_tracker: UsageTracker::new(0),
            device_address: 0,
            last_usage_tick: 0,
            prev_usage_tick: 0,
            prev_not_free_gpu_tick: !0,
            last_tracked_offset: [!0; 2],
            last_tracked_size: [0; 2],
            last_upload_tick: 0,
            is_null: false,
            sparse_compatible: false,
            has_usage_tracking: false,
            curr_whole_used: false,
            prev_whole_used: false,
            tracker_dirty: false,
            prev_tracker_dirty: false,
        }
    }

    #[must_use]
    pub fn new_null(runtime: &mut Runtime<'_>, null_params: NullBufferParams) -> Self {
        let device = Arc::clone(&runtime.device);
        let base = BufferBase::new_null(null_params);
        if device.has_null_descriptor() {
            return Self::of(base, device, vkw::Buffer::default(), 4096);
        }
        let buffer = runtime.create_null_buffer();
        let mut result = Self::of(base, device, buffer, 4096);
        result.is_null = true;
        if result.device.is_buffer_device_address_supported() {
            result.device_address =
                result.device.get_logical().get_buffer_device_address(*result.buffer);
        }
        result
    }

    #[must_use]
    pub fn new(
        runtime: &mut Runtime<'_>,
        cpu_addr: DAddr,
        size_bytes: u64,
        sparse_compatible: bool,
    ) -> Self {
        let device = Arc::clone(&runtime.device);
        let base = BufferBase::new(cpu_addr, size_bytes);
        let size = base.size_bytes() as u64;
        let sparse_alignment = runtime.sparse_alignment_for(sparse_compatible);
        let buffer = create_buffer(runtime, size, sparse_alignment);
        if device.is_molten_vk() {
            runtime.arena_outside_render_pass();
            runtime.arena_fill(*buffer, size, MOLTENVK_BUFFER_TAIL, vk::AccessFlags::UNIFORM_READ);
        }
        if device.names_objects() {
            buffer.set_object_name_ext(&format!("Buffer {cpu_addr:#x}"));
        }
        let mut result = Self::of(base, device, buffer, size as usize);
        result.sparse_compatible = sparse_compatible;
        if result.device.is_buffer_device_address_supported() {
            result.device_address =
                result.device.get_logical().get_buffer_device_address(*result.buffer);
        }
        result
    }

    #[must_use]
    pub fn handle(&self) -> vk::Buffer {
        *self.buffer
    }

    /// True for the buffer cache's null buffer slot, which unmapped bindings share.
    #[must_use]
    pub fn is_null(&self) -> bool {
        self.is_null || self.buffer.is_null()
    }

    #[must_use]
    pub fn device_address(&self) -> vk::DeviceAddress {
        self.device_address
    }

    #[must_use]
    pub fn is_sparse_compatible(&self) -> bool {
        self.sparse_compatible
    }

    #[must_use]
    pub fn location(&self) -> vkw::MemoryLocation {
        self.buffer.location()
    }

    #[must_use]
    pub fn is_region_used(&self, offset: u64, size: u64) -> bool {
        self.is_curr_region_used(offset, size) || self.is_prev_region_used(offset, size)
    }

    #[must_use]
    pub fn is_curr_region_used(&self, offset: u64, size: u64) -> bool {
        self.curr_whole_used || (self.tracker_dirty && self.tracker.is_used(offset, size))
    }

    #[must_use]
    pub fn is_prev_region_used(&self, offset: u64, size: u64) -> bool {
        self.prev_usage_tick != 0
            && (self.prev_whole_used
                || (self.prev_tracker_dirty && self.prev_tracker.is_used(offset, size)))
    }

    pub fn note_upload(&mut self, runtime: &Runtime<'_>) {
        self.last_upload_tick = runtime.arena_now();
    }

    fn track(&mut self, offset: u64, size: u64) {
        self.tracker.track(offset, size);
        self.tracker_dirty = true;
        self.last_tracked_offset = [offset, self.last_tracked_offset[0]];
        self.last_tracked_size = [size, self.last_tracked_size[0]];
    }

    fn is_last_tracked(&self, offset: u64, size: u64) -> bool {
        (offset == self.last_tracked_offset[0] && size == self.last_tracked_size[0])
            || (offset == self.last_tracked_offset[1] && size == self.last_tracked_size[1])
    }

    pub fn mark_usage(&mut self, runtime: &mut Runtime<'_>, offset: u64, size: u64) {
        const FINE_USAGE_WINDOW: u64 = 64;
        let now = runtime.arena_now();
        let in_use = |buffer: &Self, runtime: &Runtime<'_>| {
            let mapped = runtime.arena_mapped_fast(now);
            buffer.last_usage_tick > mapped
                && (buffer.prev_usage_tick == 0
                    || buffer.prev_usage_tick > mapped
                    || buffer.prev_not_free_gpu_tick == runtime.arena_gpu_tick_fast())
        };
        if self.last_upload_tick == 0 || now - self.last_upload_tick > FINE_USAGE_WINDOW {
            if self.has_usage_tracking && self.curr_whole_used {
                if self.last_usage_tick == now {
                    return;
                }
                if in_use(self, runtime) {
                    self.last_usage_tick = now;
                    return;
                }
            }
            self.mark_usage_whole(runtime, now);
            return;
        }
        if self.has_usage_tracking {
            if self.last_usage_tick == now {
                if !self.is_last_tracked(offset, size) {
                    self.track(offset, size);
                }
                return;
            }
            if in_use(self, runtime) {
                if (offset != self.last_tracked_offset[0] || size != self.last_tracked_size[0])
                    && (offset != self.last_tracked_offset[1] || size != self.last_tracked_size[1])
                {
                    self.track(offset, size);
                }
                self.last_usage_tick = now;
                return;
            }
        }
        self.mark_usage_slow(runtime, offset, size, now);
    }

    /// The first half of MarkUsageWhole and MarkUsageSlow: the usage of older ticks is dropped when
    /// the GPU is past it, or becomes the previous one.
    fn retire_usage(&mut self, runtime: &Runtime<'_>, now: u64) {
        if self.last_usage_tick == 0 || self.last_usage_tick == now {
            return;
        }
        let mapped = runtime.arena_mapped_fast(now);
        if self.last_usage_tick > mapped
            && (self.prev_usage_tick == 0 || self.prev_usage_tick > mapped)
        {
            return;
        }
        if runtime.arena_is_free_fast(self.last_usage_tick, now) {
            if self.tracker_dirty {
                self.tracker.reset();
                self.tracker_dirty = false;
            }
            self.curr_whole_used = false;
            self.last_tracked_offset = [!0; 2];
            self.last_tracked_size = [0; 2];
            if self.prev_usage_tick != 0 {
                self.reset_prev_usage_tracking();
            }
            return;
        }
        if self.prev_usage_tick != 0 {
            if runtime.arena_is_free_fast(self.prev_usage_tick, now) {
                self.reset_prev_usage_tracking();
            } else {
                self.prev_not_free_gpu_tick = runtime.arena_gpu_tick_fast();
            }
        }
        if self.prev_usage_tick == 0 {
            if self.tracker_dirty {
                self.prev_tracker.ensure_size(self.base.size_bytes().max(4096));
                std::mem::swap(&mut self.tracker, &mut self.prev_tracker);
                self.prev_tracker_dirty = true;
                self.tracker_dirty = false;
            }
            self.prev_whole_used = self.curr_whole_used;
            self.curr_whole_used = false;
            self.last_tracked_offset = [!0; 2];
            self.last_tracked_size = [0; 2];
            self.prev_usage_tick = self.last_usage_tick;
            self.prev_not_free_gpu_tick = runtime.arena_gpu_tick_fast();
        }
    }

    fn start_usage_tracking(&mut self, runtime: &mut BufferCacheRuntime) {
        if !self.has_usage_tracking {
            self.has_usage_tracking = true;
            runtime.link_usage_tracked(self.id);
        }
    }

    pub fn mark_usage_whole(&mut self, runtime: &mut Runtime<'_>, now: u64) {
        self.retire_usage(runtime, now);
        self.curr_whole_used = true;
        self.last_usage_tick = now;
        self.start_usage_tracking(runtime);
    }

    pub fn mark_usage_slow(&mut self, runtime: &mut Runtime<'_>, offset: u64, size: u64, now: u64) {
        self.retire_usage(runtime, now);
        self.track(offset, size);
        self.last_usage_tick = now;
        self.start_usage_tracking(runtime);
    }

    pub fn reset_usage_tracking(&mut self, runtime: &mut BufferCacheRuntime) {
        if self.tracker_dirty {
            self.tracker.reset();
            self.tracker_dirty = false;
        }
        self.reset_prev_usage_tracking();
        self.curr_whole_used = false;
        self.last_usage_tick = 0;
        self.last_tracked_offset = [!0; 2];
        self.last_tracked_size = [0; 2];
        if self.has_usage_tracking {
            runtime.unlink_usage_tracked(self.id);
            self.has_usage_tracking = false;
        }
    }

    pub fn reset_prev_usage_tracking(&mut self) {
        if self.prev_tracker_dirty {
            self.prev_tracker.reset();
            self.prev_tracker_dirty = false;
        }
        self.prev_whole_used = false;
        self.prev_usage_tick = 0;
        self.prev_not_free_gpu_tick = !0;
    }

    #[must_use]
    pub fn has_usage_tracking(&self) -> bool {
        self.has_usage_tracking
    }

    #[must_use]
    pub fn last_usage_tick(&self) -> u64 {
        self.last_usage_tick
    }

    #[must_use]
    pub fn prev_usage_tick(&self) -> u64 {
        self.prev_usage_tick
    }

    #[must_use]
    pub fn mapped(&self) -> &[u8] {
        if self.buffer.is_host_coherent() { self.buffer.mapped() } else { &[] }
    }

    /// `View`. `None` when the driver makes none.
    pub fn view(
        &mut self,
        runtime: &mut Runtime<'_>,
        offset: vk::DeviceSize,
        size: vk::DeviceSize,
        format: vk::Format,
    ) -> Option<TexelView> {
        let stamp = runtime.arena_now();
        let key = format.as_raw() as u32;
        if let Some(found) = self.views.find(offset, size, key, stamp) {
            return Some(found);
        }
        let dld = self.device.get_logical().dispatch();
        let ci = vk::BufferViewCreateInfo::default()
            .buffer(*self.buffer)
            .format(format)
            .offset(offset)
            .range(size);
        let mut retired = Vec::new();
        let mut attempt = 0;
        // A failed creation sweeps as well and retries once. Once the driver's view table is full,
        // this is the only place the views the GPU has finished get dropped; without it the failure
        // latches even after every view here is free.
        let result = loop {
            // SAFETY: the buffer is alive, and the range was clamped to it.
            match unsafe { dld.device.create_buffer_view(&ci, None) } {
                Ok(view) => {
                    let bound = self.views.insert(
                        offset,
                        size,
                        key,
                        stamp,
                        view,
                        |last_use| runtime.arena_is_free(last_use),
                        |handle| retired.push(handle),
                    );
                    for handle in retired {
                        runtime.retire_texel_view(vkw::BufferView::new(handle, dld));
                    }
                    return Some(bound);
                }
                Err(result) => {
                    if result == vk::Result::ERROR_DEVICE_LOST || attempt != 0 {
                        break result;
                    }
                    let dropped = self.views.sweep(
                        stamp,
                        |last_use| runtime.arena_is_free(last_use),
                        |handle| retired.push(handle),
                    );
                    if dropped == 0 {
                        break result;
                    }
                }
            }
            attempt += 1;
        };
        for handle in retired {
            runtime.retire_texel_view(vkw::BufferView::new(handle, dld));
        }
        static LOGGED: AtomicU32 = AtomicU32::new(0);
        if LOGGED.fetch_add(1, Ordering::Relaxed) < 32 || result == vk::Result::ERROR_DEVICE_LOST {
            eprintln!(
                "vkCreateBufferView failed: VkResult={result:?} buffer={:?} format={format:?} \
                 offset={offset} range={size} views on the buffer={}",
                *self.buffer,
                self.views.size()
            );
        }
        if result == vk::Result::ERROR_DEVICE_LOST {
            self.device.report_loss();
        }
        None
    }
}

/// Which of the two index tables: `QuadArrayIndexBuffer` or `QuadStripIndexBuffer`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum QuadKind {
    Array,
    Strip,
}

struct QuadIndexBuffer {
    kind: QuadKind,
    buffer: vkw::Buffer,
    /// GPU tick that frees each one
    retired_buffers: Vec<(u64, vkw::Buffer)>,
    index_type: vk::IndexType,
    num_indices: u32,
}

impl QuadIndexBuffer {
    fn new(kind: QuadKind) -> Self {
        Self {
            kind,
            buffer: vkw::Buffer::default(),
            retired_buffers: Vec::new(),
            index_type: vk::IndexType::UINT16,
            num_indices: 0,
        }
    }

    fn has_capacity(&self, required_indices: u32) -> bool {
        self.buffer.is_some() && required_indices <= self.num_indices
    }

    fn update_buffer(&mut self, runtime: &mut Runtime<'_>, num_indices: u32) {
        if runtime.scheduler.is_some() {
            while self.retired_buffers.first().is_some_and(|(tick, _)| runtime.is_free(*tick)) {
                self.retired_buffers.remove(0);
            }
        }
        if num_indices <= self.num_indices {
            return;
        }

        // Commands recorded so far may still use the old buffer: it stays until the GPU is past
        // them.
        if self.buffer.is_some() {
            self.retired_buffers.push((runtime.current_tick(), std::mem::take(&mut self.buffer)));
        }

        // Grown by at least half, so that a draw count creeping up doesn't redo this every time.
        self.num_indices = num_indices.max(self.num_indices + self.num_indices / 2);
        self.index_type = index_type_from_num_elements(&runtime.device, self.num_indices);

        const NUM_FIRST_OFFSET_COPIES: u32 = 4;
        let num_quads = self.get_quads_num(self.num_indices);
        let num_triangle_indices = num_quads * 6;
        let bytes_per_index = bytes_per_index(self.index_type);
        let size_bytes =
            num_triangle_indices as usize * bytes_per_index * NUM_FIRST_OFFSET_COPIES as usize;
        let buffer_ci = vk::BufferCreateInfo::default()
            .size(size_bytes as u64)
            .usage(vk::BufferUsageFlags::INDEX_BUFFER | vk::BufferUsageFlags::TRANSFER_DST)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        self.buffer = runtime
            .memory_allocator
            .create_buffer(&buffer_ci, MemoryUsage::DeviceLocal)
            .expect("vkCreateBuffer");
        if runtime.device.names_objects() {
            self.buffer.set_object_name_ext("Quad LUT");
        }

        let host_visible = self.buffer.is_host_visible();
        let mut staging = if host_visible {
            None
        } else {
            Some(runtime.request_staging(size_bytes, MemoryUsage::Upload, false))
        };
        let quad_size = bytes_per_index * 6;
        {
            let data = match &mut staging {
                None => self.buffer.mapped_mut(),
                Some(staging) => staging.mapped_span_mut(),
            };
            let mut quads = data.chunks_exact_mut(quad_size);
            for first in 0..NUM_FIRST_OFFSET_COPIES {
                for quad in 0..num_quads {
                    let quad_data = quads.next().expect("the table holds each quad");
                    self.make_and_update_indices(quad_data, quad, first);
                }
            }
        }

        if let Some(staging) = staging {
            runtime.arena_outside_render_pass();
            runtime.arena_index_table(
                staging.buffer,
                staging.offset,
                *self.buffer,
                size_bytes as u64,
            );
        } else {
            self.buffer.flush();
        }
    }

    fn bind_buffer(&self, runtime: &mut Runtime<'_>, first: u32) {
        let sub_first_offset = (first % 4) as usize * self.get_quads_num(self.num_indices) as usize;
        let offset = (sub_first_offset + self.get_quads_num(first) as usize)
            * 6
            * bytes_per_index(self.index_type);
        runtime.arena_bind_index(*self.buffer, offset as u64, self.index_type, false);
    }

    fn get_quads_num(&self, num_indices: u32) -> u32 {
        match self.kind {
            QuadKind::Array => num_indices / 4,
            QuadKind::Strip if num_indices >= 4 => (num_indices - 2) / 2,
            QuadKind::Strip => 0,
        }
    }

    fn make_indices(&self, quad: u32, first: u32) -> [u32; 6] {
        let (indices, step) = match self.kind {
            QuadKind::Array => ([0, 1, 2, 0, 2, 3], 4),
            QuadKind::Strip => ([0, 3, 1, 0, 2, 3], 2),
        };
        indices.map(|index| first + index + quad * step)
    }

    fn make_and_update_indices(&self, staging_data: &mut [u8], quad: u32, first: u32) {
        let indices = self.make_indices(quad, first);
        let size = bytes_per_index(self.index_type);
        for (data, index) in staging_data.chunks_exact_mut(size).zip(indices) {
            match size {
                1 => data[0] = index as u8,
                2 => data.copy_from_slice(&(index as u16).to_ne_bytes()),
                _ => data.copy_from_slice(&index.to_ne_bytes()),
            }
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct StreamUniformRef {
    pub buffer: vk::Buffer,
    /// base of `buffer`, 0 without buffer device address
    pub device_address: vk::DeviceAddress,
    pub offset: u32,
    pub alloc_size: u32,
    pub stream_epoch0: u64,
    pub stream_epoch1: u64,
}

struct RetiredSparseSource {
    buffer: Buffer,
    tick: Option<u64>,
}

/// Swept texel buffer views keep their driver objects this many frame ticks before they are
/// destroyed, so a view a draw still reads cannot be freed by a sweep that ran a tick early.
const TEXEL_VIEW_TICKS_TO_DESTROY: usize = 8;

/// Capacity of the zero-malloc SPSC inline snapshot ring (`RenderInlineRingBytes` in the upstream reference).
pub const RENDER_INLINE_RING_BYTES: usize = 16 * 1024 * 1024;
const _: () = assert!(RENDER_INLINE_RING_BYTES.is_power_of_two());

struct RenderInlineRing {
    buf: *mut u8,
    freed: AtomicU64,
}

// SAFETY: `GPUBack` (`RenderInlineWriter`) and `GPURender` (`RenderUniformResolver`) access
// strictly disjoint subranges synchronized via the `freed` atomic watermark and the SPSC packet
// queue release/acquire barrier.
unsafe impl Send for RenderInlineRing {}
// SAFETY: as above.
unsafe impl Sync for RenderInlineRing {}

impl RenderInlineRing {
    fn new() -> Self {
        let layout = Layout::from_size_align(RENDER_INLINE_RING_BYTES, 64)
            .expect("valid render inline ring layout");
        // SAFETY: layout has non-zero size and power-of-two alignment 64.
        let buf = unsafe { alloc_zeroed(layout) };
        assert!(!buf.is_null(), "render inline ring allocation failed");
        Self { buf, freed: AtomicU64::new(0) }
    }
}

impl Drop for RenderInlineRing {
    fn drop(&mut self) {
        let layout = Layout::from_size_align(RENDER_INLINE_RING_BYTES, 64)
            .expect("valid render inline ring layout");
        // SAFETY: `self.buf` was allocated with this exact layout and no references remain.
        unsafe { dealloc(self.buf, layout) };
    }
}

/// Producer half of the SPSC `RenderInlineRing`, owned exclusively by `GPUBack` inside
/// `BufferCacheRuntime`.
struct RenderInlineWriter {
    ring: Arc<RenderInlineRing>,
    write_pos: u64,
    freed_cache: u64,
}

impl RenderInlineWriter {
    fn new(ring: Arc<RenderInlineRing>) -> Self {
        Self { ring, write_pos: 0, freed_cache: 0 }
    }

    #[inline]
    fn alloc(&mut self, bytes: u32) -> Option<(&mut [u8], u32)> {
        const HOT_INLINE_RING_WINDOW: usize = 256 * 1024;
        const MAX_INFLIGHT_FOR_REWIND: u64 = (HOT_INLINE_RING_WINDOW / 4) as u64;
        if bytes == 0 || bytes > 65536 {
            return None;
        }
        let alloc = u64::from((bytes + 7) & !7);
        let off = (self.write_pos as usize) & (RENDER_INLINE_RING_BYTES - 1);
        let mut pad = if off + alloc as usize > RENDER_INLINE_RING_BYTES {
            (RENDER_INLINE_RING_BYTES - off) as u64
        } else {
            0
        };
        if pad == 0 && off >= HOT_INLINE_RING_WINDOW {
            // Rewind to offset 0 once GPURender caught up so inline copies stay L2-hot (256 KiB).
            let mut inflight = self.write_pos - self.freed_cache;
            let mut can_rewind =
                inflight <= MAX_INFLIGHT_FOR_REWIND && inflight + alloc <= off as u64;
            if !can_rewind {
                self.freed_cache = self.ring.freed.load(Ordering::Acquire);
                inflight = self.write_pos - self.freed_cache;
                can_rewind = inflight <= MAX_INFLIGHT_FOR_REWIND && inflight + alloc <= off as u64;
            }
            if can_rewind {
                pad = (RENDER_INLINE_RING_BYTES - off) as u64;
            }
        }
        let needed = pad + alloc;
        if self.write_pos + needed - self.freed_cache > RENDER_INLINE_RING_BYTES as u64 {
            self.freed_cache = self.ring.freed.load(Ordering::Acquire);
            if self.write_pos + needed - self.freed_cache > RENDER_INLINE_RING_BYTES as u64 {
                return None;
            }
        }
        let res_off = if pad != 0 { 0u32 } else { off as u32 };
        self.write_pos += needed;
        // SAFETY: `res_off..res_off + bytes` lies within the 16 MiB ring and does not overlap any
        // unread consumer range because `write_pos - freed <= RENDER_INLINE_RING_BYTES`.
        let slice = unsafe {
            std::slice::from_raw_parts_mut(self.ring.buf.add(res_off as usize), bytes as usize)
        };
        Some((slice, res_off))
    }

    #[inline]
    const fn write_pos(&self) -> u64 {
        self.write_pos
    }
}

const RENDER_LARGE_UNIFORM_SLOTS: usize = 64;

#[derive(Default)]
struct RenderLargeUniformSlot {
    device_addr: u64,
    size: u32,
    bound_size: u32,
    tick: u64,
    ref_: StreamUniformRef,
    bytes: Vec<u8>,
}

/// Consumer half of `RenderInlineRing` plus `GPURender`'s dedicated lock-free uniform stream pool
/// and per-channel `UniformStreamReuse` caches (`render_uniform_pool` in the upstream reference).
///
/// Owned exclusively by `GPURender` inside `RasterizerVulkan` so `GPURender` resolves deferred
/// uniform binds and deferred handle cbuf slices without ever touching `BufferCacheRuntime`.
const RENDER_GPU_PAGE_CACHE_SLOTS: usize = 256;

#[derive(Clone, Copy)]
struct RenderGpuPageEntry {
    gpu_page: u64,
    host_ptr: *const u8,
}

impl Default for RenderGpuPageEntry {
    fn default() -> Self {
        Self { gpu_page: !0, host_ptr: std::ptr::null() }
    }
}

// SAFETY: `host_ptr` points into the immutable host mapping of `PhysicalMemory`, which outlives
// `RenderUniformResolver` and is never moved across threads independently of `PhysicalMemory`.
unsafe impl Send for RenderGpuPageEntry {}

pub struct RenderUniformResolver {
    ring: Arc<RenderInlineRing>,
    pool: StagingBufferPool,
    master_semaphore: Arc<MasterSemaphore>,
    reuse: Vec<Option<Box<UniformStreamReuse>>>,
    large_slots: Box<[RenderLargeUniformSlot; RENDER_LARGE_UNIFORM_SLOTS]>,
    large_scratch: Vec<u8>,
    gpu_page_cache: Box<[RenderGpuPageEntry; RENDER_GPU_PAGE_CACHE_SLOTS]>,
    gpu_page_cache_epoch: (usize, u64, u64),
    gpu_page_cache_valid: bool,
}

impl RenderUniformResolver {
    fn new(
        ring: Arc<RenderInlineRing>,
        device: &Arc<Device>,
        memory_allocator: &MemoryAllocator,
        scheduler: &Scheduler,
    ) -> Self {
        Self {
            ring,
            pool: StagingBufferPool::new(device, memory_allocator, scheduler, None, 2),
            master_semaphore: Arc::clone(scheduler.get_master_semaphore()),
            reuse: Vec::new(),
            large_slots: Box::new(std::array::from_fn(|_| RenderLargeUniformSlot::default())),
            large_scratch: Vec::new(),
            gpu_page_cache: Box::new([RenderGpuPageEntry::default(); RENDER_GPU_PAGE_CACHE_SLOTS]),
            gpu_page_cache_epoch: (0, 0, 0),
            gpu_page_cache_valid: false,
        }
    }

    /// Validates `gpu_page_cache` once per draw against `(memory_id, map_serial, trans_gen)` so
    /// per-handle lookups only compare `entry.gpu_page == gpu_page`.
    #[inline]
    pub fn prepare_gpu_page_cache(&mut self, memory_id: usize, map_serial: u64, trans_gen: u64) {
        let prof = nx2_gpu::perf_counters::enabled();
        if prof {
            nx2_gpu::perf_counters::RENDER_MISC.prep_page_calls.inc();
        }
        let epoch = (memory_id, map_serial, trans_gen);
        if !self.gpu_page_cache_valid || self.gpu_page_cache_epoch != epoch {
            if prof {
                nx2_gpu::perf_counters::RENDER_MISC.prep_page_rebuilds.inc();
            }
            self.gpu_page_cache.fill(RenderGpuPageEntry::default());
            self.gpu_page_cache_epoch = epoch;
            self.gpu_page_cache_valid = true;
        }
    }

    /// Reads an aligned or single-page `u32` after [`Self::prepare_gpu_page_cache`].
    #[inline(always)]
    pub fn read_gpu_u32_prepared(
        &mut self,
        gpu_memory: &crate::memory_manager::MemoryManager,
        device_memory: &MaxwellDeviceMemoryManager,
        addr: u64,
    ) -> u32 {
        const PAGE_MASK: u64 = 0xfff;
        let offset = addr & PAGE_MASK;
        if offset <= 0xffc {
            let gpu_page = addr & !PAGE_MASK;
            let idx = (((gpu_page >> 12) ^ (gpu_page >> 20)) as usize)
                & (RENDER_GPU_PAGE_CACHE_SLOTS - 1);
            let entry = &mut self.gpu_page_cache[idx];
            if entry.gpu_page == gpu_page {
                // SAFETY: `entry.host_ptr` points to a valid 4 KiB guest page and `offset <= 0xffc`.
                return unsafe {
                    entry.host_ptr.add(offset as usize).cast::<u32>().read_unaligned()
                };
            }
            if let Some(dev_page) = gpu_memory.gpu_to_cpu_address(gpu_page)
                && let Some(host_ptr) = device_memory.get_direct_page_ptr(dev_page)
            {
                *entry = RenderGpuPageEntry { gpu_page, host_ptr };
                // SAFETY: `host_ptr` points to a valid 4 KiB guest page and `offset <= 0xffc`.
                return unsafe { host_ptr.add(offset as usize).cast::<u32>().read_unaligned() };
            }
        }
        u32::from_le_bytes(gpu_memory.read::<4>(addr))
    }

    /// Reads an aligned or single-page `u64` after [`Self::prepare_gpu_page_cache`].
    #[inline(always)]
    pub fn read_gpu_u64_prepared(
        &mut self,
        gpu_memory: &crate::memory_manager::MemoryManager,
        device_memory: &MaxwellDeviceMemoryManager,
        addr: u64,
    ) -> u64 {
        const PAGE_MASK: u64 = 0xfff;
        let offset = addr & PAGE_MASK;
        if offset <= 0xff8 {
            let gpu_page = addr & !PAGE_MASK;
            let idx = (((gpu_page >> 12) ^ (gpu_page >> 20)) as usize)
                & (RENDER_GPU_PAGE_CACHE_SLOTS - 1);
            let entry = &mut self.gpu_page_cache[idx];
            if entry.gpu_page == gpu_page {
                // SAFETY: `entry.host_ptr` points to a valid 4 KiB guest page and `offset <= 0xff8`.
                return u64::from_le(unsafe {
                    entry.host_ptr.add(offset as usize).cast::<u64>().read_unaligned()
                });
            }
            if let Some(dev_page) = gpu_memory.gpu_to_cpu_address(gpu_page)
                && let Some(host_ptr) = device_memory.get_direct_page_ptr(dev_page)
            {
                *entry = RenderGpuPageEntry { gpu_page, host_ptr };
                // SAFETY: `host_ptr` points to a valid 4 KiB guest page and `offset <= 0xff8`.
                return u64::from_le(unsafe {
                    entry.host_ptr.add(offset as usize).cast::<u64>().read_unaligned()
                });
            }
        }
        u64::from_le_bytes(gpu_memory.read::<8>(addr))
    }

    /// `LookupRenderGpuPageHost`: 256-entry GPURender-private GPU page -> direct host page pointer
    /// cache for deferred handle reads (`vk_graphics_pipeline.cpp:1834`), with caller-hoisted
    /// `(memory_id, map_serial, trans_gen)` to avoid per-handle atomic loads.
    #[inline]
    pub fn read_gpu_u32_fast(
        &mut self,
        gpu_memory: &crate::memory_manager::MemoryManager,
        device_memory: &MaxwellDeviceMemoryManager,
        memory_id: usize,
        map_serial: u64,
        trans_gen: u64,
        addr: u64,
    ) -> u32 {
        self.prepare_gpu_page_cache(memory_id, map_serial, trans_gen);
        self.read_gpu_u32_prepared(gpu_memory, device_memory, addr)
    }

    /// Reads an aligned or single-page `u64` from GPU virtual memory on `"GPURender"` using the
    /// render thread's direct-mapped host RAM page cache.
    #[inline(always)]
    pub fn read_gpu_u64_fast(
        &mut self,
        gpu_memory: &crate::memory_manager::MemoryManager,
        device_memory: &MaxwellDeviceMemoryManager,
        memory_id: usize,
        map_serial: u64,
        trans_gen: u64,
        addr: u64,
    ) -> u64 {
        self.prepare_gpu_page_cache(memory_id, map_serial, trans_gen);
        self.read_gpu_u64_prepared(gpu_memory, device_memory, addr)
    }

    /// Convenience wrapper over [`Self::read_gpu_u32_fast`].
    #[inline]
    pub fn read_gpu_u32_cached(
        &mut self,
        gpu_memory: &crate::memory_manager::MemoryManager,
        device_memory: &MaxwellDeviceMemoryManager,
        addr: u64,
    ) -> u32 {
        let memory_id = gpu_memory.get_id();
        let map_serial = gpu_memory.remap_serial();
        let trans_gen = device_memory.translation_generation();
        self.read_gpu_u32_fast(gpu_memory, device_memory, memory_id, map_serial, trans_gen, addr)
    }

    /// Reads an inline byte slice written by `GPUBack` for the currently executing `RenderSlot`.
    #[inline]
    #[must_use]
    pub fn inline_slice(&self, offset: u32, len: u32) -> &[u8] {
        let end = (offset as usize).saturating_add(len as usize);
        debug_assert!(end <= RENDER_INLINE_RING_BYTES);
        // SAFETY: `GPUBack` finished writing `offset..end` before publishing the packet and will
        // not overwrite it until `release_inline` advances `ring.freed`.
        unsafe { std::slice::from_raw_parts(self.ring.buf.add(offset as usize), len as usize) }
    }

    /// Advances the SPSC inline snapshot ring consumer watermark (`ReleaseRenderInline`).
    #[inline]
    pub fn release_inline(&self, end_pos: u64) {
        if end_pos != 0 {
            self.ring.freed.store(end_pos, Ordering::Release);
        }
    }

    /// `BufferCacheRuntime::TickFrameRender`: ticks `GPURender`'s dedicated uniform staging pool.
    pub fn tick_frame(&mut self, memory_allocator: &MemoryAllocator, scheduler: &Scheduler) {
        self.pool.tick_frame(memory_allocator, scheduler);
    }

    /// `BufferCacheRuntime::ExtendRenderUniformsTick`: extends lifetimes when a scheduler flush
    /// happened between deferred uniform resolution and draw/dispatch recording.
    pub fn extend_tick(&mut self, from_tick: u64) {
        self.pool.extend_tick(from_tick);
    }

    #[inline]
    fn write_entry(
        target: &mut DescriptorUpdateEntry,
        ref_: &StreamUniformRef,
        bound_size: u32,
        use_descriptor_buffer: bool,
        use_bindless_bda: bool,
    ) {
        if use_bindless_bda {
            let row = if ref_.device_address == 0 {
                [0, 0, 0, 1]
            } else {
                let address = ref_.device_address + u64::from(ref_.offset);
                [address as u32, (address >> 32) as u32, bound_size, 0]
            };
            *target = DescriptorUpdateEntry {
                bindless: BindlessEntry { row, view: vk::ImageView::null() },
            };
        } else if use_descriptor_buffer {
            let (address, range) = if ref_.device_address == 0 {
                (0, vk::WHOLE_SIZE)
            } else {
                (ref_.device_address + u64::from(ref_.offset), u64::from(bound_size))
            };
            *target = DescriptorUpdateEntry {
                address: DescriptorAddress { address, range, format: vk::Format::UNDEFINED },
            };
        } else {
            *target = DescriptorUpdateEntry {
                buffer: vk::DescriptorBufferInfo {
                    buffer: ref_.buffer,
                    offset: u64::from(ref_.offset),
                    range: u64::from(bound_size),
                },
            };
        }
    }

    #[inline(always)]
    fn is_ref_alive(
        pool: &StagingBufferPool,
        cur_tick: u64,
        ref_: &StreamUniformRef,
        slot_tick: u64,
    ) -> bool {
        slot_tick == cur_tick
            || (ref_.stream_epoch0 != 0
                && pool.is_stream_range_reusable(
                    u64::from(ref_.offset),
                    ref_.alloc_size as usize,
                    ref_.stream_epoch0,
                    ref_.stream_epoch1,
                ))
    }

    #[inline(always)]
    fn alloc_and_write(
        pool: &mut StagingBufferPool,
        memory_allocator: &MemoryAllocator,
        target: &mut DescriptorUpdateEntry,
        bound_size: u32,
        use_descriptor_buffer: bool,
        use_bindless_bda: bool,
    ) -> (StreamUniformRef, *mut u8) {
        let (ref_, ptr) = pool.alloc_stream_upload(memory_allocator, bound_size as usize);
        Self::write_entry(target, &ref_, bound_size, use_descriptor_buffer, use_bindless_bda);
        (ref_, ptr)
    }

    #[inline(always)]
    fn rebind_ref(
        pool: &mut StagingBufferPool,
        cur_tick: u64,
        slot_tick: &mut u64,
        target: &mut DescriptorUpdateEntry,
        ref_: &StreamUniformRef,
        bound_size: u32,
        use_descriptor_buffer: bool,
        use_bindless_bda: bool,
    ) {
        if *slot_tick != cur_tick {
            if ref_.stream_epoch0 != 0 {
                pool.touch_stream_range_with_tick(
                    u64::from(ref_.offset),
                    ref_.alloc_size as usize,
                    cur_tick,
                );
            }
            *slot_tick = cur_tick;
        }
        Self::write_entry(target, ref_, bound_size, use_descriptor_buffer, use_bindless_bda);
    }

    /// `BufferCacheRuntime::ResolveDeferredUniforms`: resolves deferred small uniform binds on
    /// `GPURender`, writing descriptors directly into `entries`.
    #[expect(clippy::too_many_arguments)]
    pub fn resolve_deferred_uniforms(
        &mut self,
        memory_allocator: &MemoryAllocator,
        channel_id: usize,
        uniforms: &[DeferredStreamUniform],
        entries: &mut [DescriptorUpdateEntry],
        use_descriptor_buffer: bool,
        use_bindless_bda: bool,
        device_memory: &MaxwellDeviceMemoryManager,
    ) {
        if uniforms.is_empty() {
            return;
        }
        if nx2_gpu::perf_counters::enabled() {
            nx2_gpu::perf_counters::RENDER_MISC.ubo_res_draws.inc();
            nx2_gpu::perf_counters::RENDER_MISC.ubo_res_entries.add(uniforms.len() as u64);
        }
        if !uniform_stream_reuse_enabled() {
            let pool = &mut self.pool;
            let ring = &self.ring;
            for u in uniforms {
                let target = &mut entries[u.entry_index as usize];
                let u_size = u32::from(u.size);
                let u_bound_size = u32::from(u.bound_size);
                let (_, dst_ptr) = Self::alloc_and_write(
                    pool,
                    memory_allocator,
                    target,
                    u_bound_size,
                    use_descriptor_buffer,
                    use_bindless_bda,
                );
                let bytes = u_size as usize;
                if (u.device_addr >> 63) != 0 {
                    let off = (u.device_addr & 0x7FFF_FFFF) as u32;
                    // SAFETY: `off..off + bytes` is valid in `ring` and `dst_ptr` holds `bound_size >= bytes`.
                    unsafe {
                        std::ptr::copy_nonoverlapping(ring.buf.add(off as usize), dst_ptr, bytes);
                    }
                } else {
                    // SAFETY: `dst_ptr` is exclusively owned mapped staging memory of `bound_size >= bytes`.
                    let dst_slice = unsafe { std::slice::from_raw_parts_mut(dst_ptr, bytes) };
                    device_memory.read_block_unsafe(u.device_addr, dst_slice);
                }
                if u_bound_size > u_size {
                    // SAFETY: `dst_ptr + bytes..bound_size` is valid mapped staging memory.
                    unsafe {
                        std::ptr::write_bytes(
                            dst_ptr.add(bytes),
                            0,
                            (u_bound_size - u_size) as usize,
                        );
                    }
                }
            }
            return;
        }
        if self.reuse.len() <= channel_id {
            self.reuse.resize_with(channel_id + 1, || None);
        }
        let reuse =
            self.reuse[channel_id].get_or_insert_with(|| Box::new(UniformStreamReuse::default()));
        let pool = &mut self.pool;
        let cur_tick = self.master_semaphore.current_tick();
        let host_serial = device_memory.translation_generation();
        let entry_mode = if use_bindless_bda {
            3u8
        } else if use_descriptor_buffer {
            2u8
        } else {
            1u8
        };
        let ring = &self.ring;
        let large_slots = &mut self.large_slots;
        let large_scratch = &mut self.large_scratch;

        for u in uniforms {
            let target = &mut entries[u.entry_index as usize];
            let u_size = u32::from(u.size);
            let bytes = u_size as usize;
            let bound_size = u32::from(u.bound_size);
            let is_inline = (u.device_addr
                & crate::buffer_cache::uniform_stream_reuse::DEFERRED_INLINE_BIT)
                != 0;
            let is_keep = !is_inline
                && (u.device_addr & crate::buffer_cache::uniform_stream_reuse::DEFERRED_KEEP_BIT)
                    != 0;
            if is_keep {
                let stage = u.stage as usize;
                let slot_idx = u.slot as usize;
                if u_size <= REUSE_MAX_BYTES
                    && stage < REUSE_NUM_STAGES
                    && slot_idx < REUSE_NUM_SLOTS
                {
                    let slot = &mut reuse.slots[stage][slot_idx];
                    if slot_size_compatible(slot, u_size, bound_size)
                        && Self::is_ref_alive(pool, cur_tick, &slot.ref_, slot.tick)
                    {
                        if slot.tick != cur_tick {
                            if slot.ref_.stream_epoch0 != 0 {
                                pool.touch_stream_range_with_tick(
                                    u64::from(slot.ref_.offset),
                                    slot.ref_.alloc_size as usize,
                                    cur_tick,
                                );
                            }
                            slot.tick = cur_tick;
                        }
                        if slot.cached_entry_mode == entry_mode && slot.bound_size == bound_size {
                            *target = slot.cached_entry;
                        } else {
                            Self::write_entry(
                                target,
                                &slot.ref_,
                                bound_size,
                                use_descriptor_buffer,
                                use_bindless_bda,
                            );
                        }
                        continue;
                    }
                    // Safe fallback if the previous allocation rotated out: snapshot into CPU
                    // memory first (never read back from write-combined staging BAR `dst_ptr`).
                    let real_addr = u.device_addr
                        & crate::buffer_cache::uniform_stream_reuse::DEFERRED_ADDR_MASK;
                    if let Some(direct) = device_memory.get_direct_ptr(real_addr, bytes) {
                        // SAFETY: `direct` is valid for `bytes` in guest RAM and `slot.bytes`
                        // holds at least `REUSE_MAX_BYTES >= bytes`.
                        unsafe {
                            crate::buffer_cache::uniform_stream_reuse::small_bytes_copy(
                                slot.bytes.as_mut_ptr(),
                                direct,
                                bytes,
                            );
                        }
                    } else {
                        device_memory.read_block_unsafe(real_addr, &mut slot.bytes[..bytes]);
                    }
                    let (ref_, dst_ptr) = Self::alloc_and_write(
                        pool,
                        memory_allocator,
                        target,
                        bound_size,
                        use_descriptor_buffer,
                        use_bindless_bda,
                    );
                    // SAFETY: `slot.bytes` and `dst_ptr` do not overlap and hold at least `bytes`.
                    unsafe { std::ptr::copy_nonoverlapping(slot.bytes.as_ptr(), dst_ptr, bytes) };
                    if bound_size > u_size {
                        // SAFETY: `dst_ptr + bytes..bound_size` is valid mapped staging memory.
                        unsafe {
                            std::ptr::write_bytes(
                                dst_ptr.add(bytes),
                                0,
                                (bound_size - u_size) as usize,
                            );
                        }
                    }
                    slot.ref_ = ref_;
                    slot.tick = cur_tick;
                    slot.device_addr = real_addr;
                    slot.size = u_size;
                    slot.bound_size = bound_size;
                    slot.cached_entry = *target;
                    slot.cached_entry_mode = entry_mode;
                    continue;
                }
            }
            if is_inline {
                let off = (u.device_addr & 0x7FFF_FFFF) as u32;
                // SAFETY: `off..off + u_size` is a valid inline ring slice for this packet.
                let src_ptr = unsafe { ring.buf.add(off as usize) };
                let stage = u.stage as usize;
                let slot_idx = u.slot as usize;
                if u_size > REUSE_MAX_BYTES
                    || stage >= REUSE_NUM_STAGES
                    || slot_idx >= REUSE_NUM_SLOTS
                {
                    let (_, dst_ptr) = Self::alloc_and_write(
                        pool,
                        memory_allocator,
                        target,
                        bound_size,
                        use_descriptor_buffer,
                        use_bindless_bda,
                    );
                    // SAFETY: `src_ptr` is valid for `bytes` and does not overlap `dst_ptr`.
                    unsafe { std::ptr::copy_nonoverlapping(src_ptr, dst_ptr, bytes) };
                    if bound_size > u_size {
                        // SAFETY: `dst_ptr + bytes..bound_size` is valid mapped staging memory.
                        unsafe {
                            std::ptr::write_bytes(
                                dst_ptr.add(bytes),
                                0,
                                (bound_size - u_size) as usize,
                            );
                        }
                    }
                    continue;
                }
                let slot = &mut reuse.slots[stage][slot_idx];
                if slot.direct > 0 {
                    slot.direct -= 1;
                    let (ref_, dst_ptr) = Self::alloc_and_write(
                        pool,
                        memory_allocator,
                        target,
                        bound_size,
                        use_descriptor_buffer,
                        use_bindless_bda,
                    );
                    // SAFETY: `src_ptr` and `dst_ptr` do not overlap and hold at least `bytes`.
                    // Uses `copy_nonoverlapping` (glibc AVX2/ERMS memcpy) for full WC BAR throughput.
                    unsafe { std::ptr::copy_nonoverlapping(src_ptr, dst_ptr, bytes) };
                    if bound_size > u_size {
                        // SAFETY: `dst_ptr + bytes..bound_size` is valid mapped staging memory.
                        unsafe {
                            std::ptr::write_bytes(
                                dst_ptr.add(bytes),
                                0,
                                (bound_size - u_size) as usize,
                            );
                        }
                    }
                    if slot.direct == 0 {
                        // SAFETY: `src_ptr` and `slot.bytes` do not overlap and hold at least `bytes`.
                        unsafe {
                            std::ptr::copy_nonoverlapping(src_ptr, slot.bytes.as_mut_ptr(), bytes);
                        }
                    }
                    slot.ref_ = ref_;
                    slot.tick = cur_tick;
                    slot.device_addr = u.device_addr;
                    slot.size = u_size;
                    slot.bound_size = bound_size;
                    slot.cached_entry = *target;
                    slot.cached_entry_mode = entry_mode;
                    continue;
                }
                if slot_size_compatible(slot, u_size, bound_size)
                    && Self::is_ref_alive(pool, cur_tick, &slot.ref_, slot.tick)
                    && {
                        // SAFETY: `slot.bytes` and `src_ptr` are valid host-RAM buffers of `bytes`.
                        // Fast 8-byte head check rejects changing UBOs in one load before calling
                        // glibc AVX2 `bcmp` via slice equality.
                        let src_slice = unsafe { std::slice::from_raw_parts(src_ptr, bytes) };
                        let head_eq = bytes < 8
                            // SAFETY: `bytes >= 8`, so 8 bytes are readable at both pointers.
                            || unsafe {
                                slot.bytes.as_ptr().cast::<u64>().read_unaligned()
                                    == src_ptr.cast::<u64>().read_unaligned()
                            };
                        head_eq && slot.bytes[..bytes] == *src_slice
                    }
                {
                    slot.misses = 0;
                    slot.direct_cap = DIRECT_BINDS;
                    Self::rebind_ref(
                        pool,
                        cur_tick,
                        &mut slot.tick,
                        target,
                        &slot.ref_,
                        bound_size,
                        use_descriptor_buffer,
                        use_bindless_bda,
                    );
                    continue;
                }
                let (ref_, dst_ptr) = Self::alloc_and_write(
                    pool,
                    memory_allocator,
                    target,
                    bound_size,
                    use_descriptor_buffer,
                    use_bindless_bda,
                );
                // SAFETY: `src_ptr` and `dst_ptr` do not overlap and hold at least `bytes`.
                unsafe { std::ptr::copy_nonoverlapping(src_ptr, dst_ptr, bytes) };
                if bound_size > u_size {
                    // SAFETY: `dst_ptr + bytes..bound_size` is valid mapped staging memory.
                    unsafe {
                        std::ptr::write_bytes(
                            dst_ptr.add(bytes),
                            0,
                            (bound_size - u_size) as usize,
                        );
                    }
                }
                slot.misses += 1;
                if slot.misses >= MISS_STREAK {
                    slot.direct = slot.direct_cap;
                    slot.direct_cap = (slot.direct_cap * 2).min(DIRECT_BINDS_MAX);
                    slot.misses = 0;
                } else {
                    // SAFETY: `src_ptr` and `slot.bytes` do not overlap and hold at least `bytes`.
                    unsafe {
                        std::ptr::copy_nonoverlapping(src_ptr, slot.bytes.as_mut_ptr(), bytes);
                    }
                }
                slot.ref_ = ref_;
                slot.tick = cur_tick;
                slot.device_addr = u.device_addr;
                slot.size = u_size;
                slot.bound_size = bound_size;
                slot.cached_entry = *target;
                slot.cached_entry_mode = entry_mode;
                continue;
            }
            // Non-inline small uniform (`BindSmallUniformReusing`, the upstream reference `vk_buffer_cache.cpp:992`).
            let stage = u.stage as usize;
            let slot_idx = u.slot as usize;
            if u_size > 0
                && u_size <= REUSE_MAX_BYTES
                && stage < REUSE_NUM_STAGES
                && slot_idx < REUSE_NUM_SLOTS
            {
                let slot = &mut reuse.slots[stage][slot_idx];
                let direct_ptr =
                    crate::buffer_cache::uniform_stream_reuse::resolve_direct_ptr_with_serial(
                        slot,
                        device_memory,
                        u.device_addr,
                        u_size,
                        host_serial,
                    );
                let src_ptr = if !direct_ptr.is_null() {
                    direct_ptr
                } else {
                    device_memory.read_block_unsafe(u.device_addr, &mut reuse.scratch[..bytes]);
                    reuse.scratch.as_ptr()
                };
                if slot.direct > 0 {
                    slot.direct -= 1;
                    let (ref_, dst_ptr) = Self::alloc_and_write(
                        pool,
                        memory_allocator,
                        target,
                        bound_size,
                        use_descriptor_buffer,
                        use_bindless_bda,
                    );
                    // SAFETY: `src_ptr` and `dst_ptr` do not overlap and hold at least `bytes`.
                    unsafe { std::ptr::copy_nonoverlapping(src_ptr, dst_ptr, bytes) };
                    if bound_size > u_size {
                        // SAFETY: `dst_ptr + bytes..bound_size` is valid mapped staging memory.
                        unsafe {
                            std::ptr::write_bytes(
                                dst_ptr.add(bytes),
                                0,
                                (bound_size - u_size) as usize,
                            );
                        }
                    }
                    if slot.direct == 0 {
                        // SAFETY: `src_ptr` and `slot.bytes` do not overlap and hold at least `bytes`.
                        unsafe {
                            std::ptr::copy_nonoverlapping(src_ptr, slot.bytes.as_mut_ptr(), bytes);
                        }
                    }
                    slot.ref_ = ref_;
                    slot.tick = cur_tick;
                    slot.device_addr = u.device_addr;
                    slot.size = u_size;
                    slot.bound_size = bound_size;
                    slot.cached_entry = *target;
                    slot.cached_entry_mode = entry_mode;
                    continue;
                }
                if slot_size_compatible(slot, u_size, bound_size)
                    && Self::is_ref_alive(pool, cur_tick, &slot.ref_, slot.tick)
                    // SAFETY: `slot.bytes` and `src_ptr` are valid for `bytes`; uses raw SIMD
                    // loads without materializing a Rust slice reference to live guest memory.
                    && unsafe {
                        crate::buffer_cache::uniform_stream_reuse::small_bytes_equal(
                            slot.bytes.as_ptr(),
                            src_ptr,
                            bytes,
                        )
                    }
                {
                    slot.misses = 0;
                    slot.direct_cap = DIRECT_BINDS;
                    slot.device_addr = u.device_addr;
                    slot.size = u_size;
                    Self::rebind_ref(
                        pool,
                        cur_tick,
                        &mut slot.tick,
                        target,
                        &slot.ref_,
                        bound_size,
                        use_descriptor_buffer,
                        use_bindless_bda,
                    );
                    continue;
                }
                let (ref_, dst_ptr) = Self::alloc_and_write(
                    pool,
                    memory_allocator,
                    target,
                    bound_size,
                    use_descriptor_buffer,
                    use_bindless_bda,
                );
                // SAFETY: `src_ptr` and `dst_ptr` do not overlap and hold at least `bytes`.
                unsafe { std::ptr::copy_nonoverlapping(src_ptr, dst_ptr, bytes) };
                if bound_size > u_size {
                    // SAFETY: `dst_ptr + bytes..bound_size` is valid mapped staging memory.
                    unsafe {
                        std::ptr::write_bytes(
                            dst_ptr.add(bytes),
                            0,
                            (bound_size - u_size) as usize,
                        );
                    }
                }
                slot.misses += 1;
                if slot.misses >= MISS_STREAK {
                    slot.direct = slot.direct_cap;
                    slot.direct_cap = (slot.direct_cap * 2).min(DIRECT_BINDS_MAX);
                    slot.misses = 0;
                } else {
                    // SAFETY: `src_ptr` and `slot.bytes` do not overlap and hold at least `bytes`.
                    unsafe {
                        std::ptr::copy_nonoverlapping(src_ptr, slot.bytes.as_mut_ptr(), bytes);
                    }
                }
                slot.ref_ = ref_;
                slot.tick = cur_tick;
                slot.device_addr = u.device_addr;
                slot.size = u_size;
                slot.bound_size = bound_size;
                slot.cached_entry = *target;
                slot.cached_entry_mode = entry_mode;
                continue;
            }
            // Non-inline large fallback (uses direct guest-RAM pointer when contiguous, matching
            // The upstream reference `vk_buffer_cache.cpp:998-1025`).
            let src_ptr = if let Some(direct) = device_memory.get_direct_ptr(u.device_addr, bytes) {
                direct
            } else {
                if large_scratch.len() < bytes {
                    large_scratch.resize(bytes, 0);
                }
                device_memory.read_block_unsafe(u.device_addr, &mut large_scratch[..bytes]);
                large_scratch.as_ptr()
            };
            let lidx = (((u.device_addr >> 10) ^ (u.device_addr >> 16)) as usize)
                & (RENDER_LARGE_UNIFORM_SLOTS - 1);
            let lslot = &mut large_slots[lidx];
            if lslot.device_addr == u.device_addr
                && lslot.size == u_size
                && lslot.bound_size >= bound_size
                && Self::is_ref_alive(pool, cur_tick, &lslot.ref_, lslot.tick)
                && lslot.bytes.len() >= bytes
                // SAFETY: `lslot.bytes` and `src_ptr` are valid for `bytes`.
                && unsafe {
                    crate::buffer_cache::uniform_stream_reuse::small_bytes_equal(
                        lslot.bytes.as_ptr(),
                        src_ptr,
                        bytes,
                    )
                }
            {
                Self::rebind_ref(
                    pool,
                    cur_tick,
                    &mut lslot.tick,
                    target,
                    &lslot.ref_,
                    bound_size,
                    use_descriptor_buffer,
                    use_bindless_bda,
                );
                continue;
            }
            let (ref_, dst_ptr) = Self::alloc_and_write(
                pool,
                memory_allocator,
                target,
                bound_size,
                use_descriptor_buffer,
                use_bindless_bda,
            );
            // SAFETY: `src_ptr` and `dst_ptr` do not overlap and hold at least `bytes`.
            unsafe { std::ptr::copy_nonoverlapping(src_ptr, dst_ptr, bytes) };
            if bound_size > u_size {
                // SAFETY: `dst_ptr + bytes..bound_size` is valid mapped staging memory.
                unsafe {
                    std::ptr::write_bytes(dst_ptr.add(bytes), 0, (bound_size - u_size) as usize);
                }
            }
            lslot.bytes.resize(bytes, 0);
            // SAFETY: `src_ptr` and `lslot.bytes` do not overlap and hold at least `bytes`.
            unsafe { std::ptr::copy_nonoverlapping(src_ptr, lslot.bytes.as_mut_ptr(), bytes) };
            lslot.ref_ = ref_;
            lslot.tick = cur_tick;
            lslot.device_addr = u.device_addr;
            lslot.size = u_size;
            lslot.bound_size = bound_size;
        }
    }
}

pub struct BufferCacheRuntime {
    pub device: Arc<Device>,
    master_semaphore: Arc<MasterSemaphore>,
    uniform_buffer_alignment: u32,
    storage_buffer_alignment: u32,
    arena: BufferArena,
    /// The uploads' pool while the arena queues, whose memory is free by the arena's stamps.
    upload_pool: Option<StagingBufferPool>,
    /// Producer half of the 16 MiB SPSC inline snapshot ring (`GPUBack` only).
    render_inline: Option<RenderInlineWriter>,
    /// Consumer half + `render_uniform_pool`, moved to `RasterizerVulkan` on startup for
    /// exclusive `GPURender` ownership.
    pending_render_resolver: Option<RenderUniformResolver>,
    quad_array_index_buffer: QuadIndexBuffer,
    quad_strip_index_buffer: QuadIndexBuffer,
    null_buffer: vkw::Buffer,
    null_buffer_address: vk::DeviceAddress,
    uint8_pass: Option<Uint8Pass>,
    vertex_repack_pass: Option<VertexRepackPass>,
    vertex_repack_mask: u32,
    static_vertex_repack: bool,
    quad_index_pass: QuadIndexedPass,
    retired_sparse_sources: VecDeque<RetiredSparseSource>,
    retired_texel_views: DelayedDestructionRing<vkw::BufferView, TEXEL_VIEW_TICKS_TO_DESTROY>,
    multi_range_buffers: MultiRangeBufferCache,
    multi_range_sources: Vec<MultiRangeSource>,
    multi_range_total: vk::DeviceSize,
    last_stream_uniform: StreamUniformRef,
    limit_dynamic_storage_buffers: bool,
    max_dynamic_storage_buffers: u32,
    /// The buffers with usage tracking. The C++ links them through the buffers themselves.
    usage_tracked: crate::common::page_hash::PageSet<BufferId>,
    nx2_list_slots: Nx2ListSlots,
}

impl BufferCacheRuntime {
    #[must_use]
    pub fn new(
        device: &Arc<Device>,
        memory_allocator: &MemoryAllocator,
        scheduler: &mut Scheduler,
        staging_pool: &mut StagingBufferPool,
        _guest_descriptor_queue: &mut GuestDescriptorQueue,
        compute_pass_descriptor_queue: &mut ComputePassDescriptorQueue,
        descriptor_pool: &mut DescriptorPool,
    ) -> Self {
        let arena = BufferArena::new(Arc::clone(device), scheduler);
        let quad_index_pass = QuadIndexedPass::new(
            Arc::clone(device),
            scheduler,
            descriptor_pool,
            staging_pool,
            compute_pass_descriptor_queue,
        );
        let driver_id = device.get_driver_id();
        let enable_vertex_repack = vertex_repack_enabled();
        let static_vertex_repack =
            static_vertex_repack_enabled(device.get_min_vertex_input_binding_stride_alignment());
        let vertex_repack_pass = enable_vertex_repack.then(|| {
            VertexRepackPass::new(
                Arc::clone(device),
                scheduler,
                descriptor_pool,
                staging_pool,
                compute_pass_descriptor_queue,
            )
        });
        let limit_dynamic_storage_buffers = driver_id == vk::DriverId::QUALCOMM_PROPRIETARY
            || driver_id == vk::DriverId::ARM_PROPRIETARY;
        // Guest storage buffers are bound as plain VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, so the
        // per-stage limit applies, not the much lower dynamic one.
        let max_dynamic_storage_buffers = if limit_dynamic_storage_buffers {
            device.get_max_per_stage_descriptor_storage_buffers()
        } else {
            u32::MAX
        };
        let uint8_pass = device.supports_uint8_indices().then(|| {
            Uint8Pass::new(
                Arc::clone(device),
                scheduler,
                descriptor_pool,
                staging_pool,
                compute_pass_descriptor_queue,
            )
        });
        let upload_pool = scheduler.buffer_arena_enabled().then(|| {
            StagingBufferPool::new(device, memory_allocator, scheduler, arena.clock().cloned(), 2)
        });
        let (render_inline, pending_render_resolver) = if scheduler.buffer_arena_enabled() {
            let ring = Arc::new(RenderInlineRing::new());
            let writer = RenderInlineWriter::new(Arc::clone(&ring));
            let resolver = RenderUniformResolver::new(ring, device, memory_allocator, scheduler);
            (Some(writer), Some(resolver))
        } else {
            (None, None)
        };
        Self {
            master_semaphore: Arc::clone(scheduler.get_master_semaphore()),
            uniform_buffer_alignment: device.get_uniform_buffer_alignment() as u32,
            storage_buffer_alignment: device.get_storage_buffer_alignment() as u32,
            arena,
            upload_pool,
            render_inline,
            pending_render_resolver,
            quad_array_index_buffer: QuadIndexBuffer::new(QuadKind::Array),
            quad_strip_index_buffer: QuadIndexBuffer::new(QuadKind::Strip),
            null_buffer: vkw::Buffer::default(),
            null_buffer_address: 0,
            uint8_pass,
            vertex_repack_pass,
            vertex_repack_mask: 0,
            static_vertex_repack,
            quad_index_pass,
            retired_sparse_sources: VecDeque::new(),
            retired_texel_views: DelayedDestructionRing::default(),
            multi_range_buffers: MultiRangeBufferCache::new(device),
            multi_range_sources: Vec::with_capacity(16),
            multi_range_total: 0,
            last_stream_uniform: StreamUniformRef::default(),
            limit_dynamic_storage_buffers,
            max_dynamic_storage_buffers,
            usage_tracked: crate::common::page_hash::PageSet::default(),
            nx2_list_slots: Nx2ListSlots::default(),
            device: Arc::clone(device),
        }
    }

    pub fn link_usage_tracked(&mut self, buffer: BufferId) {
        self.usage_tracked.insert(buffer);
    }

    pub fn unlink_usage_tracked(&mut self, buffer: BufferId) {
        self.usage_tracked.remove(&buffer);
    }

    /// Computes the mask of bindings that require vertex repacking without mutating state.
    #[must_use]
    pub fn compute_vertex_repack_mask(&self, regs: &Regs, dynamic_input: bool) -> u32 {
        let input_supported =
            vertex_repack_input_supported(dynamic_input, self.static_vertex_repack);
        if self.vertex_repack_pass.is_some() && input_supported {
            vertex_repack_mask(regs)
        } else {
            0
        }
    }

    /// Returns the mask of bindings whose repacked state changed.
    pub fn set_vertex_repack_layout(&mut self, regs: &Regs, dynamic_input: bool) -> u32 {
        let old_mask = self.vertex_repack_mask;
        self.vertex_repack_mask = self.compute_vertex_repack_mask(regs, dynamic_input);
        old_mask ^ self.vertex_repack_mask
    }

    #[must_use]
    pub fn has_vertex_repack_pass(&self) -> bool {
        self.vertex_repack_pass.is_some()
    }

    #[must_use]
    pub fn vertex_repack_bindings_mask(&self) -> u32 {
        self.vertex_repack_mask
    }

    #[must_use]
    pub fn is_vertex_repacked(&self, binding: u32) -> bool {
        (self.vertex_repack_mask & (1 << binding)) != 0
    }

    #[must_use]
    pub fn any_vertex_repacked(&self) -> bool {
        self.vertex_repack_mask != 0
    }

    #[must_use]
    pub fn arena(&mut self) -> &mut BufferArena {
        &mut self.arena
    }

    #[must_use]
    pub const fn has_upload_pool(&self) -> bool {
        self.upload_pool.is_some()
    }

    /// Takes the `GPURender`-owned deferred uniform resolver once during `RasterizerVulkan::new`.
    pub fn take_render_uniform_resolver(&mut self) -> Option<RenderUniformResolver> {
        self.pending_render_resolver.take()
    }

    /// Whether `GPUBack` can defer clean small uniform binds into `RenderInlineRing`.
    #[inline]
    #[must_use]
    pub const fn has_render_inline(&self) -> bool {
        self.render_inline.is_some()
    }

    /// Bump-allocates `bytes` from the zero-malloc SPSC inline snapshot ring (`AllocRenderInline`).
    #[inline]
    pub fn alloc_render_inline(&mut self, bytes: u32) -> Option<(&mut [u8], u32)> {
        self.render_inline.as_mut()?.alloc(bytes)
    }

    /// Current producer watermark of `RenderInlineRing` (`InlineRingWritePos`).
    #[inline]
    #[must_use]
    pub fn inline_ring_write_pos(&self) -> u64 {
        self.render_inline.as_ref().map_or(0, RenderInlineWriter::write_pos)
    }

    /// Read-only accessor for the null buffer's BDA (safe to read once initialized).
    #[must_use]
    pub const fn null_buffer_address_ro(&self) -> vk::DeviceAddress {
        self.null_buffer_address
    }

    /// Retires a swept texel buffer view for delayed destruction.
    pub fn retire_texel_view(&mut self, view: vkw::BufferView) {
        self.retired_texel_views.push(view);
    }

    #[must_use]
    pub fn get_device_local_memory(&self) -> u64 {
        self.device.get_device_local_memory()
    }

    #[must_use]
    pub fn get_device_memory_usage(&self) -> u64 {
        self.device.get_device_memory_usage()
    }

    #[must_use]
    pub fn can_report_memory_usage(&self) -> bool {
        self.device.can_report_memory_usage()
    }

    /// Bytes each cached buffer allocates past its size.
    #[must_use]
    pub fn get_buffer_allocation_tail(&self) -> u64 {
        if self.device.is_molten_vk() { MOLTENVK_BUFFER_TAIL } else { 0 }
    }

    #[must_use]
    pub fn get_uniform_buffer_alignment(&self) -> u32 {
        self.uniform_buffer_alignment
    }

    #[must_use]
    pub fn get_storage_buffer_alignment(&self) -> u32 {
        self.storage_buffer_alignment
    }

    /// Largest range a storage buffer binding may have
    #[must_use]
    pub fn get_max_storage_buffer_range(&self) -> u64 {
        self.device.get_max_storage_buffer_range()
    }

    #[must_use]
    pub fn has_quad_index_capacity(
        &self,
        topology: PrimitiveTopology,
        required_indices: u32,
    ) -> bool {
        match topology {
            PrimitiveTopology::Quads => self.quad_array_index_buffer.has_capacity(required_indices),
            PrimitiveTopology::QuadStrip => {
                self.quad_strip_index_buffer.has_capacity(required_indices)
            }
            _ => false,
        }
    }

    #[must_use]
    pub fn widens_uint8_indices_on_host(&self) -> bool {
        self.device.is_molten_vk() && !self.device.is_ext_index_type_uint8_supported()
    }

    /// The allocation of the latest `bind_mapped_uniform_buffer` call.
    #[must_use]
    pub fn last_stream_uniform_ref(&self) -> StreamUniformRef {
        self.last_stream_uniform
    }

    /// Whether [device_addr, +size) holds owed list words (Nx2ListIndirect).
    #[must_use]
    pub fn nx2_owes(&self, device_addr: DAddr, size: u64) -> bool {
        self.nx2_list_slots.owes(device_addr, size)
    }

    /// The host GPU wrote [device_addr, +size): the owed list words there are owed no more.
    pub fn nx2_forget_owed(&mut self, device_addr: DAddr, size: u64) {
        if self.nx2_list_slots.has_owed() {
            self.nx2_list_slots.forget(device_addr, size);
        }
    }

    /// [first word, end of the last) of the owed list words in [device_addr, +size).
    #[must_use]
    pub fn nx2_owed_span(&self, device_addr: DAddr, size: u64) -> Option<(DAddr, DAddr)> {
        self.nx2_list_slots.owed_span(device_addr, size)
    }

    /// The slots of GPU-written list words (Nx2ListIndirect).
    #[must_use]
    pub fn nx2_slots(&mut self) -> &mut Nx2ListSlots {
        &mut self.nx2_list_slots
    }

    /// Disjoint mutable access to `nx2_list_slots` and `arena` (for `PostedOp::ListWords`).
    #[must_use]
    pub fn nx2_slots_and_arena(&mut self) -> (&mut Nx2ListSlots, &mut BufferArena) {
        (&mut self.nx2_list_slots, &mut self.arena)
    }

    #[must_use]
    pub fn sparse_alignment_for(&self, sparse_compatible: bool) -> vk::DeviceSize {
        if !sparse_compatible || !self.multi_range_buffers.use_sparse {
            return 0;
        }
        self.multi_range_buffers.block_size
    }

    #[must_use]
    pub fn prefers_sparse_sources(&self) -> bool {
        self.multi_range_buffers.use_sparse
    }

    pub fn reset_multi_range(&mut self) {
        self.multi_range_sources.clear();
        self.multi_range_total = 0;
    }

    pub fn push_multi_range_source(&mut self, buffer: &Buffer, offset: u32, size: u32) {
        let location = buffer.location();
        self.multi_range_sources.push(MultiRangeSource {
            handle: buffer.handle(),
            memory: location.memory,
            memory_offset: location.offset,
            offset: u64::from(offset),
            size: u64::from(size),
            write_tick: buffer.get_write_tick(),
            memory_type: location.memory_type,
        });
        self.multi_range_total += u64::from(size);
    }

    pub fn invalidate_multi_range(&mut self, key: u64) {
        self.multi_range_buffers.invalidate(key);
    }

    /// Call after GPU work finishes, before the live buffer cache destroys its sources.
    pub fn clear_multi_range_buffers(&mut self) {
        self.multi_range_buffers.clear();
    }

    #[must_use]
    pub fn should_limit_dynamic_storage_buffers(&self) -> bool {
        self.limit_dynamic_storage_buffers
    }

    #[must_use]
    pub fn get_max_dynamic_storage_buffers(&self) -> u32 {
        self.max_dynamic_storage_buffers
    }

    fn null_buffer_size(&self) -> vk::DeviceSize {
        if self.device.is_molten_vk() {
            MOLTENVK_BUFFER_TAIL
        } else if self.device.is_bindless_bda_supported() {
            0x1_0000
        } else {
            16
        }
    }
}

/// The runtime with what the C++ class has references to, in the order of its constructor.
/// During `GPUBack::ConfigureBack` (arena collecting mode), `scheduler`, `state_tracker`,
/// `compute_pass_descriptor_queue`, and `descriptor_pool` are `None` so `GPUBack` holds zero
/// mutable references to `GPURender`-owned state.
pub struct Runtime<'a> {
    pub this: &'a mut BufferCacheRuntime,
    pub memory_allocator: &'a MemoryAllocator,
    pub scheduler: Option<&'a mut Scheduler>,
    pub state_tracker: Option<&'a mut StateTracker>,
    pub staging_pool: Option<&'a mut StagingBufferPool>,
    pub guest_descriptor_queue: &'a mut GuestDescriptorQueue,
    pub compute_pass_descriptor_queue: Option<&'a mut ComputePassDescriptorQueue>,
    pub descriptor_pool: Option<&'a mut DescriptorPool>,
}

impl Deref for Runtime<'_> {
    type Target = BufferCacheRuntime;

    fn deref(&self) -> &BufferCacheRuntime {
        self.this
    }
}

impl DerefMut for Runtime<'_> {
    fn deref_mut(&mut self) -> &mut BufferCacheRuntime {
        self.this
    }
}

/// What reaches the scheduler, the arena and the staging pool.
impl Runtime<'_> {
    fn arena_now(&self) -> u64 {
        self.this.arena.now()
    }

    fn arena_is_free(&self, stamp: u64) -> bool {
        self.this.arena.is_free(stamp)
    }

    fn arena_mapped_fast(&self, now: u64) -> u64 {
        self.this.arena.mapped_fast(now)
    }

    fn arena_gpu_tick_fast(&self) -> u64 {
        self.this.arena.gpu_tick_fast()
    }

    fn arena_is_free_fast(&self, stamp: u64, now: u64) -> bool {
        self.this.arena.is_free_fast(stamp, now)
    }

    fn arena_outside_render_pass(&mut self) {
        self.this
            .arena
            .outside_render_pass(self.scheduler.as_deref_mut(), self.state_tracker.as_deref_mut());
    }

    fn arena_copy(
        &mut self,
        src: vk::Buffer,
        dst: vk::Buffer,
        copies: &[vk::BufferCopy],
        mode: CopyMode,
        barrier: bool,
    ) {
        self.this.arena.copy(self.scheduler.as_deref_mut(), src, dst, copies, mode, barrier);
    }

    fn arena_copy_barrier(&mut self, barrier: Barrier) {
        self.this.arena.copy_barrier(self.scheduler.as_deref_mut(), barrier);
    }

    fn arena_clear(&mut self, buffer: vk::Buffer, offset: u32, size: usize, value: u32) {
        self.this.arena.clear(self.scheduler.as_deref_mut(), buffer, offset, size, value);
    }

    fn arena_fill(
        &mut self,
        buffer: vk::Buffer,
        offset: vk::DeviceSize,
        size: vk::DeviceSize,
        dst_access: vk::AccessFlags,
    ) {
        self.this.arena.fill(self.scheduler.as_deref_mut(), buffer, offset, size, dst_access);
    }

    fn arena_index_table(
        &mut self,
        src: vk::Buffer,
        src_offset: vk::DeviceSize,
        dst: vk::Buffer,
        size: vk::DeviceSize,
    ) {
        self.this.arena.index_table(self.scheduler.as_deref_mut(), src, src_offset, dst, size);
    }

    fn arena_bind_index(
        &mut self,
        buffer: vk::Buffer,
        offset: vk::DeviceSize,
        index_type: vk::IndexType,
        tracked: bool,
    ) {
        self.this.arena.bind_index(
            self.scheduler.as_deref_mut(),
            buffer,
            offset,
            index_type,
            tracked,
        );
    }

    fn request_staging(
        &mut self,
        size: usize,
        usage: MemoryUsage,
        deferred: bool,
    ) -> StagingBufferRef {
        self.staging_pool.as_deref_mut().expect("staging_pool").request_direct(
            self.memory_allocator,
            size,
            usage,
            deferred,
        )
    }

    /// `UploadPool().Request(size, MemoryUsage::Upload)`
    fn request_upload(&mut self, size: usize) -> StagingBufferRef {
        let pool = self
            .this
            .upload_pool
            .as_mut()
            .or_else(|| self.staging_pool.as_deref_mut())
            .expect("upload_pool or staging_pool");
        pool.request_direct(self.memory_allocator, size, MemoryUsage::Upload, false)
    }

    /// `UploadPool()`
    fn upload_pool(&self) -> &StagingBufferPool {
        self.this
            .upload_pool
            .as_ref()
            .or_else(|| self.staging_pool.as_deref())
            .expect("upload_pool or staging_pool")
    }

    fn release_staging_memory(&mut self) {
        if let (Some(scheduler), Some(staging_pool)) =
            (self.scheduler.as_deref(), self.staging_pool.as_deref_mut())
        {
            staging_pool.release_memory(scheduler);
        }
    }

    fn scheduler_flush(&mut self) -> u64 {
        let scheduler = self.scheduler.as_deref_mut().expect("scheduler");
        let state_tracker = self.state_tracker.as_deref_mut().expect("state_tracker");
        scheduler.flush(state_tracker)
    }

    /// `Scheduler::CurrentTick`
    #[must_use]
    pub fn current_tick(&self) -> u64 {
        self.this.master_semaphore.current_tick()
    }

    #[must_use]
    pub fn is_free(&self, tick: u64) -> bool {
        self.this.master_semaphore.is_free(tick)
    }

    pub fn wait(&mut self, tick: u64) {
        if let (Some(scheduler), Some(state_tracker)) =
            (self.scheduler.as_deref_mut(), self.state_tracker.as_deref_mut())
        {
            scheduler.wait(state_tracker, tick);
        } else if tick < self.this.master_semaphore.current_tick() {
            self.this.master_semaphore.wait(tick);
        }
    }

    /// Waits for a submitted tick (flushing first if its submission was deferred).
    pub fn wait_submitted_tick(&mut self, tick: u64) {
        let scheduler = self.scheduler.as_deref_mut().expect("scheduler");
        let state_tracker = self.state_tracker.as_deref_mut().expect("state_tracker");
        if !scheduler.is_submitted(tick) {
            scheduler.flush(state_tracker);
        }
        let master = scheduler.get_master_semaphore();
        if master.is_free(tick) {
            return;
        }
        master.wait(tick);
    }

    pub fn finish(&mut self) {
        let scheduler = self.scheduler.as_deref_mut().expect("scheduler");
        let state_tracker = self.state_tracker.as_deref_mut().expect("state_tracker");
        scheduler.finish(state_tracker);
    }

    pub fn finish_for_host_read(&mut self) {
        self.arena_outside_render_pass();
        self.arena_copy_barrier(Barrier::HostRead);
        self.finish();
    }

    /// `finish_for_host_read` without the wait: submits, and returns the tick to wait for.
    pub fn submit_for_host_read(&mut self) -> u64 {
        self.arena_outside_render_pass();
        self.arena_copy_barrier(Barrier::HostRead);
        self.scheduler_flush()
    }

    /// `submit_for_host_read` without the submission: the copies go with the next one, as a fence's
    /// do (Scheduler::DeferFlush). Returns the tick they go in.
    pub fn queue_for_host_read(&mut self) -> u64 {
        self.arena_outside_render_pass();
        self.arena_copy_barrier(Barrier::HostRead);
        let tick = self.current_tick();
        if !self.scheduler.as_deref_mut().expect("scheduler").defer_flush() {
            self.scheduler_flush();
        }
        tick
    }

    /// Waits for a `submit_for_host_read` or `queue_for_host_read` tick.
    pub fn wait_for_host_read(&mut self, tick: u64) {
        if self.is_free(tick) {
            return;
        }
        let sample = self.this.master_semaphore.begin_wait_sample(tick);
        self.wait(tick);
        let source = if T_READING.get() { WaitSource::GuestRead } else { WaitSource::GpuSideWrite };
        self.this.master_semaphore.end_wait_sample(sample, tick, source);
    }

    /// Whether the host GPU completed `tick`, asking it when the tick is submitted but not known to
    /// be done.
    #[must_use]
    pub fn is_free_now(&self, tick: u64) -> bool {
        if self.this.master_semaphore.is_free(tick) {
            return true;
        }
        if tick >= self.this.master_semaphore.current_tick() {
            return false;
        }
        self.this.master_semaphore.refresh();
        self.this.master_semaphore.is_free(tick)
    }
}

impl Runtime<'_> {
    pub fn tick_frame(&mut self, slot_buffers: &mut SlotVector<Buffer>) {
        let scheduler = self.scheduler.as_deref_mut().expect("scheduler");
        let tick = scheduler.current_tick();
        let completed_tick = scheduler.known_gpu_tick();
        self.this.multi_range_buffers.tick_frame(scheduler, tick, completed_tick);
        for source in self.this.retired_sparse_sources.iter_mut().rev() {
            if source.tick.is_some() {
                break;
            }
            source.tick = Some(tick);
        }
        while self
            .this
            .retired_sparse_sources
            .front()
            .is_some_and(|source| source.tick.is_some_and(|tick| tick <= completed_tick))
        {
            self.this.retired_sparse_sources.pop_front();
        }
        self.this.arena.tick_frame(scheduler);
        self.this.retired_texel_views.tick();
        if let Some(upload_pool) = &mut self.this.upload_pool {
            upload_pool.tick_frame(self.memory_allocator, scheduler);
        }
        let tracked: Vec<BufferId> = self.this.usage_tracked.iter().copied().collect();
        for id in tracked {
            let current = &mut slot_buffers[id];
            if current.prev_usage_tick() != 0 && self.arena_is_free(current.prev_usage_tick()) {
                current.reset_prev_usage_tracking();
            }
            if current.last_usage_tick() == 0 || self.arena_is_free(current.last_usage_tick()) {
                current.reset_usage_tracking(self.this);
            }
        }
    }

    #[must_use]
    pub fn upload_staging_buffer(&mut self, size: usize) -> StagingBufferRef {
        self.request_upload(size)
    }

    #[must_use]
    pub fn download_staging_buffer(&mut self, size: usize, deferred: bool) -> StagingBufferRef {
        self.request_staging(size, MemoryUsage::Download, deferred)
    }

    pub fn free_deferred_staging_buffer(&mut self, staging: &mut StagingBufferRef) {
        self.staging_pool.as_deref_mut().expect("staging_pool").free_deferred(staging);
    }

    pub fn can_reorder_upload(&mut self, buffer: &mut Buffer, copies: &[BufferCopy]) -> bool {
        if DISABLE_BUFFER_REORDER {
            return false;
        }
        buffer.note_upload(self);
        // Reordering to the upload command buffer only avoids ending an active render pass.
        // Outside a render pass, keeping uploads in the in-order batch avoids splitting batches,
        // opening the upload command buffer, and polling timeline semaphores. When collecting into
        // `CommandArena` on `GPUBack` (`scheduler` is `None`), keep reordering enabled so
        // `GPURender` can execute the copy in the upload buffer without breaking its active pass
        // (matching upstream `vk_buffer_cache.cpp:1174`).
        if !self.this.arena.is_collecting()
            && self
                .scheduler
                .as_deref()
                .is_none_or(|scheduler| !scheduler.has_active_render_pass_no_join())
        {
            for copy in copies {
                buffer.mark_usage(self, copy.dst_offset, copy.size as u64);
            }
            return false;
        }
        if buffer.prev_usage_tick() != 0 && self.arena_is_free(buffer.prev_usage_tick()) {
            buffer.reset_prev_usage_tracking();
        }
        let mut curr_used = false;
        let mut prev_used = false;
        for copy in copies {
            if buffer.is_curr_region_used(copy.dst_offset, copy.size as u64) {
                curr_used = true;
                break;
            }
            if !prev_used && buffer.is_prev_region_used(copy.dst_offset, copy.size as u64) {
                prev_used = true;
            }
        }
        let mut reorder = !curr_used && !prev_used;
        let mut refreshed_semaphore = false;
        if !reorder
            && !curr_used
            && prev_used
            && let Some(prev_tick) = self.this.arena.tick_of(buffer.prev_usage_tick())
        {
            refreshed_semaphore = true;
            if self.is_free_now(prev_tick) {
                buffer.reset_prev_usage_tracking();
                reorder = true;
            }
        }
        if !reorder && !refreshed_semaphore {
            // Only work whose submission has finished used the buffer: nothing in flight reads the
            // regions, so the upload may still go to the upload command buffer and leave the render
            // pass open. A use in the open command buffer carries its current tick, which is never
            // finished.
            let tick = self.this.arena.tick_of(buffer.last_usage_tick());
            if tick.is_some_and(|tick| self.is_free_now(tick)) {
                buffer.reset_usage_tracking(self.this);
                reorder = true;
            }
        }
        // Whichever buffer the upload goes to, stamp its regions: a later upload to them stays in
        // order behind it, since the upload command buffer has no barrier between its copies and
        // the open command buffer runs after it.
        for copy in copies {
            buffer.mark_usage(self, copy.dst_offset, copy.size as u64);
        }
        reorder
    }

    pub fn copy_buffer(
        &mut self,
        dst_buffer: vk::Buffer,
        src_buffer: vk::Buffer,
        copies: &[BufferCopy],
        barrier: bool,
        can_reorder_upload: bool,
    ) {
        if dst_buffer == vk::Buffer::null() || src_buffer == vk::Buffer::null() {
            return;
        }
        let mut stack_copies = [vk::BufferCopy::default(); 8];
        let heap_copies;
        let vk_copies: &[vk::BufferCopy] = if copies.len() <= stack_copies.len() {
            for (dst, copy) in stack_copies.iter_mut().zip(copies) {
                *dst = make_buffer_copy(copy);
            }
            &stack_copies[..copies.len()]
        } else {
            heap_copies = copies.iter().map(make_buffer_copy).collect::<Vec<_>>();
            &heap_copies
        };
        let stream = src_buffer == self.upload_pool().stream_buf();
        if stream && can_reorder_upload {
            self.arena_copy(src_buffer, dst_buffer, vk_copies, CopyMode::UploadBuffer, false);
            return;
        }
        self.arena_outside_render_pass();
        // Only in-order stream uploads share barriers. Dedicated staging buffers retain their
        // normal recording path and tick-based reuse.
        let batched = barrier && stream && !vk_copies.is_empty();
        if batched {
            Scheduler::count_batched_upload();
        } else {
            Scheduler::count_copy(1);
        }
        let mode = if batched { CopyMode::Batched } else { CopyMode::Plain };
        self.arena_copy(src_buffer, dst_buffer, vk_copies, mode, barrier);
    }

    pub fn pre_copy_barrier(&mut self) {
        self.arena_outside_render_pass();
        self.arena_copy_barrier(Barrier::PreCopy);
    }

    pub fn post_copy_barrier(&mut self) {
        self.arena_outside_render_pass();
        self.arena_copy_barrier(Barrier::PostCopy);
    }

    pub fn clear_buffer(&mut self, dest_buffer: vk::Buffer, offset: u32, size: usize, value: u32) {
        if dest_buffer == vk::Buffer::null() {
            return;
        }
        self.arena_outside_render_pass();
        self.arena_clear(dest_buffer, offset, size, value);
    }

    pub fn bind_multi_range_storage_buffer(&mut self, key: u64, is_written: bool) -> bool {
        if self.this.multi_range_sources.is_empty() || self.this.multi_range_total == 0 {
            return false;
        }
        let completed_tick = self.this.master_semaphore.known_gpu_tick();
        let reference = self.this.multi_range_buffers.get(
            &self.this.device,
            self.scheduler.as_deref_mut(),
            completed_tick,
            self.memory_allocator,
            key,
            &self.this.multi_range_sources,
            self.this.multi_range_total,
        );
        if reference.handle == vk::Buffer::null() {
            return false;
        }
        if is_written && !reference.sparse {
            return false;
        }
        if reference.needs_gather {
            self.pre_copy_barrier();
            let mut dst_offset = 0;
            for source in self.this.multi_range_sources.clone() {
                let copy = BufferCopy {
                    src_offset: source.offset,
                    dst_offset,
                    size: source.size as usize,
                };
                self.copy_buffer(reference.handle, source.handle, &[copy], false, false);
                dst_offset += source.size;
            }
            self.post_copy_barrier();
            self.this.multi_range_buffers.mark_gathered(key);
        }
        self.guest_descriptor_queue.add_buffer_address(
            reference.handle,
            reference.address,
            0,
            reference.size,
        );
        true
    }

    /// Takes the buffer when an alias still uses it. Otherwise it is given back.
    pub fn retire_buffer_if_sparse_source(&mut self, buffer: Buffer) -> Option<Buffer> {
        let Some(scheduler) = self.scheduler.as_deref_mut() else {
            return Some(buffer);
        };
        if !self.this.multi_range_buffers.drop_owner(scheduler, buffer.handle()) {
            return Some(buffer);
        }
        self.this.retired_sparse_sources.push_back(RetiredSparseSource { buffer, tick: None });
        None
    }

    pub fn bind_index_buffer(
        &mut self,
        topology: PrimitiveTopology,
        index_format: IndexFormat,
        base_vertex: u32,
        num_indices: u32,
        buffer: vk::Buffer,
        offset: u32,
        _size: u32,
    ) {
        let mut vk_index_type = maxwell_to_vk::index_format(index_format);
        let mut vk_offset = u64::from(offset);
        let mut vk_buffer = buffer;
        if topology == PrimitiveTopology::Quads || topology == PrimitiveTopology::QuadStrip {
            vk_index_type = vk::IndexType::UINT32;
            (vk_buffer, vk_offset) = self.this.quad_index_pass.assemble(
                self.scheduler.as_deref_mut().expect("scheduler"),
                self.descriptor_pool.as_deref_mut().expect("descriptor_pool"),
                self.staging_pool.as_deref_mut().expect("staging_pool"),
                self.compute_pass_descriptor_queue
                    .as_deref_mut()
                    .expect("compute_pass_descriptor_queue"),
                self.memory_allocator,
                index_format,
                num_indices,
                base_vertex,
                buffer,
                offset,
                topology == PrimitiveTopology::QuadStrip,
            );
        } else if vk_index_type == vk::IndexType::UINT8_EXT
            && !self.device.is_ext_index_type_uint8_supported()
        {
            vk_index_type = vk::IndexType::UINT16;
            if let Some(uint8_pass) = &mut self.this.uint8_pass {
                (vk_buffer, vk_offset) = uint8_pass.assemble(
                    self.scheduler.as_deref_mut().expect("scheduler"),
                    self.descriptor_pool.as_deref_mut().expect("descriptor_pool"),
                    self.staging_pool.as_deref_mut().expect("staging_pool"),
                    self.compute_pass_descriptor_queue
                        .as_deref_mut()
                        .expect("compute_pass_descriptor_queue"),
                    self.memory_allocator,
                    num_indices,
                    buffer,
                    offset,
                );
            } else if self.device.get_driver_id() == vk::DriverId::QUALCOMM_PROPRIETARY {
                self.reserve_null_buffer();
                vk_buffer = *self.null_buffer;
                vk_offset = 0;
            }
        }
        if vk_buffer == vk::Buffer::null() {
            // Vulkan doesn't support null index buffers. Replace it with our own null buffer.
            self.reserve_null_buffer();
            vk_buffer = *self.null_buffer;
        }
        self.arena_bind_index(vk_buffer, vk_offset, vk_index_type, true);
    }

    pub fn bind_host_uint8_index_buffer(&mut self, indices: &[u8]) {
        let mut staging = self.request_upload(indices.len() * 2);
        for (widened, index) in staging.mapped_span_mut().chunks_exact_mut(2).zip(indices) {
            let index = if *index == 0xff { 0xffff } else { u16::from(*index) };
            widened.copy_from_slice(&index.to_ne_bytes());
        }
        self.arena_bind_index(staging.buffer, staging.offset, vk::IndexType::UINT16, false);
    }

    pub fn bind_quad_index_buffer(&mut self, topology: PrimitiveTopology, first: u32, count: u32) {
        if count == 0 {
            self.reserve_null_buffer();
            let null_buffer = *self.null_buffer;
            self.arena_bind_index(null_buffer, 0, vk::IndexType::UINT32, false);
            return;
        }

        if topology == PrimitiveTopology::Quads {
            let mut table = std::mem::replace(
                &mut self.this.quad_array_index_buffer,
                QuadIndexBuffer::new(QuadKind::Array),
            );
            table.update_buffer(self, first + count);
            table.bind_buffer(self, first);
            self.this.quad_array_index_buffer = table;
        } else if topology == PrimitiveTopology::QuadStrip {
            let mut table = std::mem::replace(
                &mut self.this.quad_strip_index_buffer,
                QuadIndexBuffer::new(QuadKind::Strip),
            );
            table.update_buffer(self, first + count);
            table.bind_buffer(self, first);
            self.this.quad_strip_index_buffer = table;
        }
    }

    fn vertex_repack_assemble(
        &mut self,
        source: vk::Buffer,
        offset: u32,
        size: u32,
        buffer_size: u64,
    ) -> Option<(vk::Buffer, vk::DeviceSize)> {
        self.this.vertex_repack_pass.as_mut()?.assemble(
            self.scheduler.as_deref_mut().expect("scheduler"),
            self.descriptor_pool.as_deref_mut().expect("descriptor_pool"),
            self.staging_pool.as_deref_mut().expect("staging_pool"),
            self.compute_pass_descriptor_queue
                .as_deref_mut()
                .expect("compute_pass_descriptor_queue"),
            self.memory_allocator,
            source,
            offset,
            size,
            buffer_size,
        )
    }

    pub fn bind_vertex_buffer(
        &mut self,
        index: u32,
        mut buffer: vk::Buffer,
        mut offset: u32,
        mut size: u32,
        mut stride: u32,
    ) {
        if index >= self.device.get_max_vertex_input_bindings() {
            return;
        }
        if buffer != vk::Buffer::null() && size != 0 && self.is_vertex_repacked(index) {
            let buffer_size = u64::from(offset) + u64::from(size);
            let Some((repacked, repacked_offset)) =
                self.vertex_repack_assemble(buffer, offset, size, buffer_size)
            else {
                return;
            };
            buffer = repacked;
            offset = repacked_offset as u32;
            size = ((u64::from(size) + 68) / 69 * 72) as u32;
            stride = 72;
        }
        if self.device.is_ext_extended_dynamic_state_supported() {
            self.this.arena.bind_vertex(
                self.scheduler.as_deref_mut(),
                index,
                buffer,
                u64::from(offset),
                u64::from(size),
                u64::from(stride),
                true,
            );
            return;
        }
        if !self.device.has_null_descriptor() && buffer == vk::Buffer::null() {
            self.reserve_null_buffer();
            buffer = *self.null_buffer;
            offset = 0;
        }
        self.this.arena.bind_vertex(
            self.scheduler.as_deref_mut(),
            index,
            buffer,
            u64::from(offset),
            0,
            0,
            false,
        );
    }

    pub fn bind_vertex_buffers(
        &mut self,
        slot_buffers: &SlotVector<Buffer>,
        bindings: &mut HostBindings,
    ) {
        let len = bindings.len;
        let mut buffer_handles = [vk::Buffer::null();
            crate::buffer_cache::buffer_cache_base::NUM_VERTEX_BUFFERS as usize];
        for i in 0..len {
            let buffer = &slot_buffers[bindings.buffers[i]];
            let mut handle = buffer.handle();
            if handle == vk::Buffer::null() {
                bindings.offsets[i] = 0;
                bindings.sizes[i] = vk::WHOLE_SIZE;
                if !self.device.has_null_descriptor() {
                    self.reserve_null_buffer();
                    handle = *self.null_buffer;
                }
            }
            buffer_handles[i] = handle;
            let binding = bindings.min_index + i as u32;
            if handle != vk::Buffer::null()
                && self.is_vertex_repacked(binding)
                && bindings.strides[i] == 69
                && bindings.sizes[i] > 0
            {
                let Some((repacked, repacked_offset)) = self.vertex_repack_assemble(
                    handle,
                    bindings.offsets[i] as u32,
                    bindings.sizes[i] as u32,
                    buffer.size_bytes() as u64,
                ) else {
                    continue;
                };
                buffer_handles[i] = repacked;
                bindings.offsets[i] = repacked_offset;
                bindings.sizes[i] = bindings.sizes[i].wrapping_add(68) / 69 * 72;
                bindings.strides[i] = 72;
                static REPORTED: AtomicBool = AtomicBool::new(false);
                if !REPORTED.swap(true, Ordering::Relaxed) {
                    eprintln!("GPU vertex repacking active: 69 -> 72 bytes");
                }
            }
        }
        let device_max = self.device.get_max_vertex_input_bindings();
        let min_binding = bindings.min_index.min(device_max);
        let max_binding = bindings.max_index.min(device_max);
        let binding_count = max_binding.saturating_sub(min_binding) as usize;
        if binding_count == 0 {
            return;
        }
        let extended = self.device.is_ext_extended_dynamic_state_supported();
        self.this.arena.bind_vertices(
            self.scheduler.as_deref_mut(),
            bindings.min_index,
            &buffer_handles[..binding_count],
            &bindings.offsets[..len],
            &bindings.sizes[..len],
            &bindings.strides[..len],
            extended,
        );
    }

    pub fn bind_transform_feedback_buffer(
        &mut self,
        index: u32,
        mut buffer: vk::Buffer,
        mut offset: u32,
        mut size: u32,
    ) {
        if !self.device.is_ext_transform_feedback_supported() {
            // Already logged in the rasterizer
            return;
        }
        if buffer == vk::Buffer::null() {
            // Vulkan doesn't support null transform feedback buffers.
            // Replace it with our own null buffer.
            self.reserve_null_buffer();
            buffer = *self.null_buffer;
            offset = 0;
            size = 0;
        }
        self.this.arena.bind_transform_feedback(
            self.scheduler.as_deref_mut(),
            index,
            &[buffer],
            &[u64::from(offset)],
            &[u64::from(size)],
        );
    }

    pub fn bind_transform_feedback_buffers(
        &mut self,
        slot_buffers: &SlotVector<Buffer>,
        bindings: &mut HostBindings,
    ) {
        if !self.device.is_ext_transform_feedback_supported() {
            // Already logged in the rasterizer
            return;
        }
        let len = bindings.len;
        let mut buffer_handles = [vk::Buffer::null();
            crate::buffer_cache::buffer_cache_base::NUM_VERTEX_BUFFERS as usize];
        for i in 0..len {
            let mut handle = slot_buffers[bindings.buffers[i]].handle();
            if handle == vk::Buffer::null() {
                self.reserve_null_buffer();
                handle = *self.null_buffer;
                bindings.offsets[i] = 0;
                bindings.sizes[i] = 0;
            }
            buffer_handles[i] = handle;
        }
        self.this.arena.bind_transform_feedback(
            self.scheduler.as_deref_mut(),
            0,
            &buffer_handles[..len],
            &bindings.offsets[..len],
            &bindings.sizes[..len],
        );
    }

    #[inline]
    #[must_use]
    pub fn reserve_deferred_uniform_entry(&mut self) -> u16 {
        self.guest_descriptor_queue.reserve_deferred_entry()
    }

    pub fn bind_mapped_uniform_buffer(
        &mut self,
        _stage: usize,
        _binding_index: u32,
        size: u32,
    ) -> &mut [u8] {
        let staging = self.request_upload(size as usize);
        self.this.last_stream_uniform = StreamUniformRef {
            buffer: staging.buffer,
            device_address: staging.device_address,
            offset: staging.offset as u32,
            alloc_size: size,
            stream_epoch0: staging.stream_epoch0,
            stream_epoch1: staging.stream_epoch1,
        };
        self.guest_descriptor_queue.add_buffer_address(
            staging.buffer,
            staging.device_address,
            staging.offset,
            u64::from(size),
        );
        let mut staging = staging;
        let span = staging.mapped_span_mut();
        // SAFETY: the span is the staging pool's mapped memory, which outlives the reference to it,
        // and the pool gives these bytes to nobody else before the GPU is done with them.
        unsafe { std::slice::from_raw_parts_mut(span.as_mut_ptr(), size as usize) }
    }

    /// True if `reference` still lives in an unrecycled region of the stream ring buffer.
    #[must_use]
    pub fn is_stream_uniform_alive(&self, reference: &StreamUniformRef) -> bool {
        reference.stream_epoch0 != 0
            && self.upload_pool().is_stream_range_reusable(
                u64::from(reference.offset),
                reference.alloc_size as usize,
                reference.stream_epoch0,
                reference.stream_epoch1,
            )
    }

    /// Adds `reference` to the descriptor payload exactly as `bind_mapped_uniform_buffer` did when
    /// it made the allocation. The caller guarantees the allocation is still live: made on the
    /// scheduler tick that is current now, so the staging pool has not recycled it and the GPU has
    /// not even started on it.
    pub fn rebind_stream_uniform(&mut self, reference: &StreamUniformRef, size: u32) {
        if reference.stream_epoch0 != 0 {
            let pool = self
                .this
                .upload_pool
                .as_mut()
                .or_else(|| self.staging_pool.as_deref_mut())
                .expect("upload_pool or staging_pool");
            pool.touch_stream_range_direct(
                u64::from(reference.offset),
                reference.alloc_size as usize,
            );
        }
        self.guest_descriptor_queue.add_buffer_address(
            reference.buffer,
            reference.device_address,
            u64::from(reference.offset),
            u64::from(size),
        );
    }

    /// GPU-written list words the host GPU took over (Nx2ListIndirect), owed in [device_addr,
    /// +size), which `reader` reads from `buffer` at `offset`, filled already: the slot words go
    /// over the placeholders. Whether any went over them.
    pub fn nx2_patch_owed(
        &mut self,
        device_memory: &MaxwellDeviceMemoryManager,
        device_addr: DAddr,
        size: u32,
        buffer: vk::Buffer,
        offset: u64,
        reader: OwedReader,
    ) -> bool {
        if !self.this.nx2_list_slots.has_owed() {
            return false;
        }
        let arena = &mut self.this.arena;
        let scheduler = &mut self.scheduler;
        self.this.nx2_list_slots.patch(
            device_addr,
            size,
            buffer,
            offset,
            |word| device_memory.read_u32(word),
            reader,
            |src, dst, copies| {
                if let Some(scheduler) = scheduler.as_deref_mut() {
                    nx2_list_slots::record_copies(scheduler, src, dst, copies);
                } else {
                    arena.outside_render_pass(None, None);
                    arena.copy(None, src, dst, copies, CopyMode::Plain, true);
                }
            },
        )
    }

    /// The owed list words in [device_addr, +size) to land at once for `reader` (Nx2ListIndirect,
    /// `Nx2ListSlots::land_range`): submits and waits for the host GPU if it has to.
    #[must_use]
    pub fn nx2_land_owed(
        &mut self,
        device_addr: DAddr,
        size: u64,
        reader: OwedReader,
    ) -> Vec<(DAddr, u32, u32)> {
        if !self.this.nx2_list_slots.has_owed() {
            return Vec::new();
        }
        self.this.nx2_list_slots.land_range(
            &self.this.arena,
            self.scheduler.as_deref_mut().expect("scheduler"),
            self.state_tracker.as_deref_mut().expect("state_tracker"),
            device_addr,
            size,
            reader,
        )
    }

    pub fn bind_uniform_buffer(&mut self, buffer: &Buffer, offset: u32, size: u32) {
        self.bind_buffer(buffer, offset, size);
    }

    pub fn bind_storage_buffer(
        &mut self,
        buffer: &Buffer,
        offset: u32,
        size: u32,
        _is_written: bool,
    ) {
        self.bind_buffer(buffer, offset, size);
    }

    fn bind_buffer(&mut self, buffer: &Buffer, offset: u32, size: u32) {
        let handle = buffer.handle();
        if handle == vk::Buffer::null() {
            self.guest_descriptor_queue.add_buffer_address(handle, 0, 0, vk::WHOLE_SIZE);
        } else {
            // A descriptor range of 0 is invalid; an unmapped binding covers the null buffer.
            let range = if buffer.is_null() && size == 0 {
                self.null_buffer_size()
            } else {
                u64::from(size)
            };
            self.guest_descriptor_queue.add_buffer_address(
                handle,
                buffer.device_address(),
                u64::from(offset),
                range,
            );
        }
    }

    pub fn bind_texture_buffer(
        &mut self,
        buffer: &mut Buffer,
        offset: u32,
        size: u32,
        mut format: PixelFormat,
    ) {
        let is_null = buffer.is_null();
        if is_null && self.device.has_null_descriptor() {
            self.guest_descriptor_queue.add_texel_buffer_address(
                vk::BufferView::null(),
                0,
                0,
                0,
                vk::Format::R8_UNORM,
            );
            return;
        }
        if format == PixelFormat::Invalid {
            format = PixelFormat::R8_UNORM;
        }
        let device = Arc::clone(&self.device);
        let host_format =
            maxwell_to_vk::surface_format(&device, FormatType::Buffer, false, format).format;
        let features = vk::FormatFeatureFlags::UNIFORM_TEXEL_BUFFER
            | vk::FormatFeatureFlags::STORAGE_TEXEL_BUFFER;
        let (block_size, texels_per_block) = format_texel_block(host_format);
        let alignment =
            device.get_texel_buffer_offset_alignment(u64::from(if block_size % 3 == 0 {
                block_size / 3
            } else {
                block_size
            }));
        let buffer_size =
            if is_null { self.null_buffer_size() } else { buffer.size_bytes() as u64 };
        let view_offset = if is_null { 0 } else { u64::from(offset) };
        let descriptor_buffer = self.guest_descriptor_queue.uses_descriptor_buffer();
        let address = buffer.device_address();
        let range = clamp_texel_buffer_range(
            view_offset,
            u64::from(if is_null { block_size } else { size }),
            buffer_size,
            if descriptor_buffer { 1 } else { alignment },
            block_size,
            texels_per_block,
            device.get_max_texel_buffer_elements(),
        );
        let invalid_address = descriptor_buffer
            && (address == 0 || alignment == 0 || (address + view_offset) % alignment != 0);
        if range == 0
            || invalid_address
            || !device.is_format_supported(host_format, features, FormatType::Buffer)
        {
            static LOGGED: AtomicU32 = AtomicU32::new(0);
            if LOGGED.fetch_add(1, Ordering::Relaxed) < 32 {
                eprintln!(
                    "Invalid texel buffer binding: format={host_format:?} offset={offset} \
                     size={size} buffer_size={buffer_size} address={address:#x} \
                     alignment={alignment} max_elements={}",
                    device.get_max_texel_buffer_elements()
                );
            }
            self.guest_descriptor_queue.reject_texel_buffer();
            return;
        }
        if descriptor_buffer {
            self.guest_descriptor_queue.add_texel_buffer_address(
                vk::BufferView::null(),
                address,
                view_offset,
                range,
                host_format,
            );
            return;
        }
        match buffer.view(self, view_offset, range, host_format) {
            Some(view) => {
                self.guest_descriptor_queue.add_texel_buffer_stamp(view.handle, view.stamp);
            }
            None => self.guest_descriptor_queue.reject_texel_buffer(),
        }
    }

    pub fn null_buffer_address(&mut self) -> vk::DeviceAddress {
        self.reserve_null_buffer();
        self.this.null_buffer_address
    }

    fn reserve_null_buffer(&mut self) {
        if self.null_buffer.is_null() {
            let buffer = self.create_null_buffer();
            self.this.null_buffer_address = if self.device.is_buffer_device_address_supported() {
                self.device.get_logical().get_buffer_device_address(*buffer)
            } else {
                0
            };
            self.this.null_buffer = buffer;
        }
    }

    fn create_null_buffer(&mut self) -> vkw::Buffer {
        let mut usage = vk::BufferUsageFlags::VERTEX_BUFFER
            | vk::BufferUsageFlags::INDEX_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::INDIRECT_BUFFER
            | vk::BufferUsageFlags::UNIFORM_BUFFER
            | vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::UNIFORM_TEXEL_BUFFER
            | vk::BufferUsageFlags::STORAGE_TEXEL_BUFFER;
        if self.device.is_ext_transform_feedback_supported() {
            usage |= vk::BufferUsageFlags::TRANSFORM_FEEDBACK_BUFFER_EXT;
        }
        if self.device.is_buffer_device_address_supported() {
            usage |= vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        }
        let create_info = vk::BufferCreateInfo::default()
            .size(self.null_buffer_size())
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buffer = self
            .memory_allocator
            .create_buffer(&create_info, MemoryUsage::DeviceLocal)
            .expect("vkCreateBuffer");
        if self.device.names_objects() {
            buffer.set_object_name_ext("Null buffer");
        }

        self.arena_outside_render_pass();
        self.arena_fill(
            *buffer,
            0,
            vk::WHOLE_SIZE,
            vk::AccessFlags::INDIRECT_COMMAND_READ
                | vk::AccessFlags::INDEX_READ
                | vk::AccessFlags::VERTEX_ATTRIBUTE_READ
                | vk::AccessFlags::UNIFORM_READ
                | vk::AccessFlags::SHADER_READ
                | vk::AccessFlags::TRANSFER_READ,
        );
        buffer
    }
}

/// `BufferCacheParams`: what the cache asks of its host, as constants.
pub const HAS_PERSISTENT_UNIFORM_BUFFER_BINDINGS: bool = false;
pub const HAS_FULL_INDEX_AND_PRIMITIVE_SUPPORT: bool = false;
pub const NEEDS_BIND_UNIFORM_INDEX: bool = false;
pub const NEEDS_BIND_STORAGE_INDEX: bool = false;
pub const USE_MEMORY_MAPS: bool = true;
pub const SEPARATE_IMAGE_BUFFER_BINDINGS: bool = false;
pub const USE_MEMORY_MAPS_FOR_UPLOADS: bool = true;

pub use crate::buffer_cache::buffer_cache_base::BufferCache;
