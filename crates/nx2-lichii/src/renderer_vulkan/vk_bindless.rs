//! Global Bindless Descriptor Heap (Set 0), Universal Pipeline Layout, and 8-frame
//! persistently mapped PhysicalStorageBuffer Draw-Args Ring (`BindlessDrawArgsRing`).
//!
//! SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::collections::VecDeque;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use ash::vk;

use crate::renderer_vulkan::FastHashMap;
use crate::renderer_vulkan::vk_master_semaphore::MasterSemaphore;
use crate::renderer_vulkan::vk_scheduler::Scheduler;
use crate::renderer_vulkan::vk_state_tracker::StateTracker;
use crate::vulkan_common::vulkan_device::Device;
use crate::vulkan_common::vulkan_memory_allocator::{MemoryAllocator, MemoryUsage};
use crate::vulkan_common::vulkan_wrapper::{self as vkw, Buffer, CommandBuffer, log_info};

pub const BINDING_SAMPLER: u32 = 0;
pub const BINDING_SAMPLED_IMAGE: u32 = 1;
pub const BINDING_STORAGE_IMAGE: u32 = 2;

pub const DEFAULT_MAX_SAMPLERS: u32 = 4_096;
pub const DEFAULT_MAX_SAMPLED_IMAGES: u32 = 65_536;
pub const DEFAULT_MAX_STORAGE_IMAGES: u32 = 16_384;

/// Unified push constant range size (bytes) for all bindless-BDA pipelines:
///   0..16  rescaling_textures: [u32; 4]
///   16..24 rescaling_images:   [u32; 2]
///   24..28 down_factor:        f32
///   28..32 reserved:           u32
///   32..48 render_area:        [f32; 4]
///   48..56 draw_table_bda:     u64 (uvec2 [lo, hi])
///   56..64 reserved:           u64
pub const BINDLESS_PUSH_CONSTANT_SIZE: u32 = 64;
pub const BINDLESS_RENDER_AREA_OFFSET: u32 = 32;
pub const BINDLESS_DRAW_TABLE_BDA_OFFSET: u32 = 48;

const FRAMES_IN_FLIGHT: usize = 8;
const DRAW_ARGS_FRAME_SIZE: vk::DeviceSize = 4 * 1024 * 1024;
const DRAW_ARGS_ALIGNMENT: vk::DeviceSize = 16;
const MAX_FRAME_GROWTH: usize = 4;

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Immutable Vulkan objects of the global bindless descriptor set (Set 0) and universal pipeline
/// layout, shared safely between the recording thread and `VulkanWorker`.
pub struct BindlessShared {
    device: Arc<Device>,
    _pool: vkw::DescriptorPool,
    _null_sampler: vkw::Sampler,
    set_layout: vkw::DescriptorSetLayout,
    descriptor_set: vk::DescriptorSet,
    pipeline_layout: vkw::PipelineLayout,
    push_stages: vk::ShaderStageFlags,
    max_samplers: u32,
    max_sampled_images: u32,
    max_storage_images: u32,
}

// SAFETY: `vk::DescriptorSet` updates use `UPDATE_AFTER_BIND | UPDATE_UNUSED_WHILE_PENDING` and
// all `vkUpdateDescriptorSets` and `vkCmdBindDescriptorSets` calls execute sequentially on
// `VulkanWorker` in FIFO command order.
unsafe impl Send for BindlessShared {}
// SAFETY: as above.
unsafe impl Sync for BindlessShared {}

impl BindlessShared {
    #[must_use]
    pub fn pipeline_layout(&self) -> vk::PipelineLayout {
        *self.pipeline_layout
    }

    #[must_use]
    pub fn set_layout(&self) -> vk::DescriptorSetLayout {
        *self.set_layout
    }

    #[must_use]
    pub fn descriptor_set(&self) -> vk::DescriptorSet {
        self.descriptor_set
    }

    #[must_use]
    pub const fn push_stages(&self) -> vk::ShaderStageFlags {
        self.push_stages
    }

    #[must_use]
    pub const fn max_samplers(&self) -> u32 {
        self.max_samplers
    }

    #[must_use]
    pub const fn max_sampled_images(&self) -> u32 {
        self.max_sampled_images
    }

    #[must_use]
    pub const fn max_storage_images(&self) -> u32 {
        self.max_storage_images
    }

    pub fn bind_graphics(&self, cmdbuf: CommandBuffer) {
        cmdbuf.bind_descriptor_sets(
            vk::PipelineBindPoint::GRAPHICS,
            *self.pipeline_layout,
            0,
            &[self.descriptor_set],
            &[],
        );
    }

    pub fn bind_compute(&self, cmdbuf: CommandBuffer) {
        cmdbuf.bind_descriptor_sets(
            vk::PipelineBindPoint::COMPUTE,
            *self.pipeline_layout,
            0,
            &[self.descriptor_set],
            &[],
        );
    }

    pub fn write_sampler(&self, slot: u32, sampler: vk::Sampler) {
        debug_assert!(slot < self.max_samplers);
        let info = [vk::DescriptorImageInfo::default().sampler(sampler)];
        let write = [vk::WriteDescriptorSet::default()
            .dst_set(self.descriptor_set)
            .dst_binding(BINDING_SAMPLER)
            .dst_array_element(slot)
            .descriptor_type(vk::DescriptorType::SAMPLER)
            .image_info(&info)];
        self.device.get_logical().update_descriptor_sets(&write, &[]);
    }

    pub fn write_sampled_image(&self, slot: u32, image_view: vk::ImageView) {
        debug_assert!(slot < self.max_sampled_images);
        let info = [vk::DescriptorImageInfo::default()
            .image_view(image_view)
            .image_layout(vk::ImageLayout::GENERAL)];
        let write = [vk::WriteDescriptorSet::default()
            .dst_set(self.descriptor_set)
            .dst_binding(BINDING_SAMPLED_IMAGE)
            .dst_array_element(slot)
            .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
            .image_info(&info)];
        self.device.get_logical().update_descriptor_sets(&write, &[]);
    }

    pub fn write_storage_image(&self, slot: u32, image_view: vk::ImageView) {
        debug_assert!(slot < self.max_storage_images);
        let info = [vk::DescriptorImageInfo::default()
            .image_view(image_view)
            .image_layout(vk::ImageLayout::GENERAL)];
        let write = [vk::WriteDescriptorSet::default()
            .dst_set(self.descriptor_set)
            .dst_binding(BINDING_STORAGE_IMAGE)
            .dst_array_element(slot)
            .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
            .image_info(&info)];
        self.device.get_logical().update_descriptor_sets(&write, &[]);
    }
}

/// Free-list slot allocator with tick-delayed recycling so retired slots are never overwritten
/// while an earlier GPU submission may still read them. Slot 0 is reserved for the null/fallback
/// descriptor.
struct SlotAllocator {
    next: u32,
    limit: u32,
    free: Vec<u32>,
    retired: VecDeque<(u64, u32)>,
}

impl SlotAllocator {
    fn new(limit: u32) -> Self {
        Self { next: 1, limit, free: Vec::new(), retired: VecDeque::new() }
    }

    fn reclaim(&mut self, master: &MasterSemaphore) {
        while let Some(&(tick, slot)) = self.retired.front() {
            if !master.is_free(tick) {
                break;
            }
            self.retired.pop_front();
            self.free.push(slot);
        }
    }

    fn oldest_retired_tick(&self) -> Option<u64> {
        self.retired.front().map(|&(tick, _)| tick)
    }

    fn allocate(&mut self, master: &MasterSemaphore) -> u32 {
        if let Some(slot) = self.free.pop() {
            return slot;
        }
        self.reclaim(master);
        if let Some(slot) = self.free.pop() {
            return slot;
        }
        if self.next < self.limit {
            let slot = self.next;
            self.next += 1;
            return slot;
        }
        master.refresh();
        self.reclaim(master);
        if let Some(slot) = self.free.pop() {
            return slot;
        }
        0
    }

    fn retire(&mut self, slot: u32, tick: u64) {
        if slot != 0 {
            self.retired.push_back((tick, slot));
        }
    }
}

struct SlotTables {
    samplers: SlotAllocator,
    sampled_images: SlotAllocator,
    storage_images: SlotAllocator,
    /// Fallback maps for transient views (feedback snapshots, byte-addressed shadows) and handles
    /// that do not carry an inline cached slot.
    transient_sampled: FastHashMap<vk::ImageView, u32>,
    transient_storage: FastHashMap<vk::ImageView, u32>,
    null_sampler_written: bool,
    null_sampled_written: bool,
    null_storage_written: bool,
}

/// Shared slot-retirement handle stored in `ImageView` / `Sampler` so `Drop` returns bindless
/// slots safely after the current GPU tick retires.
pub struct BindlessRegistry {
    shared: Arc<BindlessShared>,
    master_semaphore: Arc<MasterSemaphore>,
    tables: Mutex<SlotTables>,
}

impl BindlessRegistry {
    #[must_use]
    pub fn shared(&self) -> &Arc<BindlessShared> {
        &self.shared
    }

    /// Ensures slot 0 holds a valid fallback sampler so slot 0 never references an uninitialized
    /// descriptor.
    pub fn ensure_null_sampler(&self, scheduler: &mut Scheduler, sampler: vk::Sampler) {
        if sampler == vk::Sampler::null() {
            return;
        }
        let mut tables = lock(&self.tables);
        if tables.null_sampler_written {
            return;
        }
        tables.null_sampler_written = true;
        drop(tables);
        let shared = Arc::clone(&self.shared);
        scheduler.record(move |_cmdbuf| shared.write_sampler(0, sampler));
    }

    /// Ensures slot 0 holds a valid null sampled image view.
    pub fn ensure_null_sampled_image(&self, scheduler: &mut Scheduler, view: vk::ImageView) {
        if view == vk::ImageView::null() {
            return;
        }
        let mut tables = lock(&self.tables);
        if tables.null_sampled_written {
            return;
        }
        tables.null_sampled_written = true;
        drop(tables);
        let shared = Arc::clone(&self.shared);
        scheduler.record(move |_cmdbuf| shared.write_sampled_image(0, view));
    }

    /// Ensures slot 0 holds a valid null storage image view.
    pub fn ensure_null_storage_image(&self, scheduler: &mut Scheduler, view: vk::ImageView) {
        if view == vk::ImageView::null() {
            return;
        }
        let mut tables = lock(&self.tables);
        if tables.null_storage_written {
            return;
        }
        tables.null_storage_written = true;
        drop(tables);
        let shared = Arc::clone(&self.shared);
        scheduler.record(move |_cmdbuf| shared.write_storage_image(0, view));
    }

    fn allocate_from<F>(&self, scheduler: &Scheduler, pick: F) -> u32
    where
        F: Fn(&mut SlotTables) -> &mut SlotAllocator,
    {
        loop {
            let mut tables = lock(&self.tables);
            let alloc = pick(&mut tables);
            let slot = alloc.allocate(&self.master_semaphore);
            if slot != 0 {
                return slot;
            }
            let Some(oldest_tick) = alloc.oldest_retired_tick() else {
                drop(tables);
                crate::vulkan_common::vulkan_wrapper::log_error!(
                    "Bindless descriptor heap exhausted with no retired slots to reclaim"
                );
                return 0;
            };
            drop(tables);
            if oldest_tick >= self.master_semaphore.current_tick() {
                crate::vulkan_common::vulkan_wrapper::log_warning!(
                    "Bindless descriptor heap exhausted within current unsubmitted tick {oldest_tick}"
                );
                return 0;
            }
            let _ = scheduler.wait_for_submission(oldest_tick);
            self.master_semaphore.wait(oldest_tick);
        }
    }

    /// Allocates a dedicated sampler slot and schedules its 1-shot descriptor write on
    /// `VulkanWorker`. Callers cache the returned slot so subsequent draws pay 0 overhead.
    pub fn allocate_sampler(&self, scheduler: &mut Scheduler, sampler: vk::Sampler) -> u32 {
        if sampler == vk::Sampler::null() {
            return 0;
        }
        let slot = self.allocate_from(scheduler, |t| &mut t.samplers);
        if slot != 0 {
            let shared = Arc::clone(&self.shared);
            scheduler.record(move |_cmdbuf| shared.write_sampler(slot, sampler));
        }
        slot
    }

    /// Allocates a dedicated sampled-image slot and schedules its 1-shot descriptor write on
    /// `VulkanWorker`.
    pub fn allocate_sampled_image(&self, scheduler: &mut Scheduler, view: vk::ImageView) -> u32 {
        if view == vk::ImageView::null() {
            return 0;
        }
        let slot = self.allocate_from(scheduler, |t| &mut t.sampled_images);
        if slot != 0 {
            let shared = Arc::clone(&self.shared);
            scheduler.record(move |_cmdbuf| shared.write_sampled_image(slot, view));
        }
        slot
    }

    /// Allocates a dedicated storage-image slot and schedules its 1-shot descriptor write on
    /// `VulkanWorker`.
    pub fn allocate_storage_image(&self, scheduler: &mut Scheduler, view: vk::ImageView) -> u32 {
        if view == vk::ImageView::null() {
            return 0;
        }
        let slot = self.allocate_from(scheduler, |t| &mut t.storage_images);
        if slot != 0 {
            let shared = Arc::clone(&self.shared);
            scheduler.record(move |_cmdbuf| shared.write_storage_image(slot, view));
        }
        slot
    }

    /// Lookup or allocate a slot for a `vk::ImageView` handle (used for transient feedback
    /// snapshots and fallback handles).
    pub fn get_or_register_sampled_image(
        &self,
        scheduler: &mut Scheduler,
        view: vk::ImageView,
    ) -> u32 {
        if view == vk::ImageView::null() {
            return 0;
        }
        {
            let tables = lock(&self.tables);
            if let Some(&slot) = tables.transient_sampled.get(&view) {
                return slot;
            }
        }
        let slot = self.allocate_from(scheduler, |t| &mut t.sampled_images);
        if slot != 0 {
            let mut tables = lock(&self.tables);
            if let Some(&existing) = tables.transient_sampled.get(&view) {
                tables.sampled_images.free.push(slot);
                return existing;
            }
            tables.transient_sampled.insert(view, slot);
            drop(tables);
            let shared = Arc::clone(&self.shared);
            scheduler.record(move |_cmdbuf| shared.write_sampled_image(slot, view));
        }
        slot
    }

    /// Lookup or allocate a storage-image slot for a `vk::ImageView` handle (e.g.
    /// `ByteAddressedShadow`).
    pub fn get_or_register_storage_image(
        &self,
        scheduler: &mut Scheduler,
        view: vk::ImageView,
    ) -> u32 {
        if view == vk::ImageView::null() {
            return 0;
        }
        {
            let tables = lock(&self.tables);
            if let Some(&slot) = tables.transient_storage.get(&view) {
                return slot;
            }
        }
        let slot = self.allocate_from(scheduler, |t| &mut t.storage_images);
        if slot != 0 {
            let mut tables = lock(&self.tables);
            if let Some(&existing) = tables.transient_storage.get(&view) {
                tables.storage_images.free.push(slot);
                return existing;
            }
            tables.transient_storage.insert(view, slot);
            drop(tables);
            let shared = Arc::clone(&self.shared);
            scheduler.record(move |_cmdbuf| shared.write_storage_image(slot, view));
        }
        slot
    }

    /// Retires a cached sampler slot when its owning `Sampler` is destroyed.
    pub fn retire_sampler_slot(&self, slot: u32) {
        if slot == 0 {
            return;
        }
        let tick = self.master_semaphore.current_tick();
        lock(&self.tables).samplers.retire(slot, tick);
    }

    /// Retires a cached sampled-image slot when its owning `ImageView` is destroyed.
    pub fn retire_sampled_image_slot(&self, slot: u32) {
        if slot == 0 {
            return;
        }
        let tick = self.master_semaphore.current_tick();
        lock(&self.tables).sampled_images.retire(slot, tick);
    }

    /// Retires a cached storage-image slot when its owning `ImageView` is destroyed.
    pub fn retire_storage_image_slot(&self, slot: u32) {
        if slot == 0 {
            return;
        }
        let tick = self.master_semaphore.current_tick();
        lock(&self.tables).storage_images.retire(slot, tick);
    }

    /// Removes a destroyed `vk::ImageView` from transient maps and retires its slots (preventing
    /// ABA reuse if the Vulkan driver later hands out the same raw `VkImageView` handle).
    pub fn retire_transient_image_view(&self, view: vk::ImageView) {
        if view == vk::ImageView::null() {
            return;
        }
        let tick = self.master_semaphore.current_tick();
        let mut tables = lock(&self.tables);
        if let Some(slot) = tables.transient_sampled.remove(&view) {
            tables.sampled_images.retire(slot, tick);
        }
        if let Some(slot) = tables.transient_storage.remove(&view) {
            tables.storage_images.retire(slot, tick);
        }
    }
}

struct DrawArgsChunk {
    _buffer: Buffer,
    address: vk::DeviceAddress,
    host: *mut u8,
    capacity: vk::DeviceSize,
}

/// Persistently mapped 8-frame ring buffer holding 16-byte `[u32; 4]` draw-table rows read by
/// shaders via `PhysicalStorageBuffer` BDA.
pub struct BindlessDrawArgsRing {
    device: Arc<Device>,
    frame_chunks: [Vec<DrawArgsChunk>; FRAMES_IN_FLIGHT],
    chunk_size: vk::DeviceSize,
    frame_index: usize,
    chunk_cursor: usize,
    cursor: vk::DeviceSize,
    generation: u64,
    frame_ticks: [u64; FRAMES_IN_FLIGHT],
    frame_reused: bool,
    valid: bool,
}

// SAFETY: `DrawArgsChunk::host` points into mapped memory owned by `_buffer`, written only by the
// recording thread and read by the GPU after submission.
unsafe impl Send for BindlessDrawArgsRing {}

impl BindlessDrawArgsRing {
    #[must_use]
    pub fn new(device: &Arc<Device>, memory_allocator: &MemoryAllocator) -> Self {
        let mut this = Self {
            device: Arc::clone(device),
            frame_chunks: std::array::from_fn(|_| Vec::new()),
            chunk_size: DRAW_ARGS_FRAME_SIZE,
            frame_index: 0,
            chunk_cursor: 0,
            cursor: 0,
            generation: 1,
            frame_ticks: [0; FRAMES_IN_FLIGHT],
            frame_reused: false,
            valid: false,
        };
        if !device.is_bindless_bda_supported() {
            return this;
        }
        for frame in 0..FRAMES_IN_FLIGHT {
            if !this.push_chunk(memory_allocator, frame, this.chunk_size) {
                for chunks in &mut this.frame_chunks {
                    chunks.clear();
                }
                return this;
            }
        }
        this.valid = true;
        this
    }

    #[must_use]
    pub const fn is_valid(&self) -> bool {
        self.valid
    }

    #[must_use]
    pub const fn current_generation(&self) -> u64 {
        self.generation
    }

    fn push_chunk(
        &mut self,
        memory_allocator: &MemoryAllocator,
        frame: usize,
        size: vk::DeviceSize,
    ) -> bool {
        let buffer_ci = vk::BufferCreateInfo::default()
            .size(size)
            .usage(
                vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            )
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let Ok(buffer) = memory_allocator.create_buffer(&buffer_ci, MemoryUsage::Stream) else {
            return false;
        };
        if !buffer.is_host_visible() || !buffer.is_host_coherent() {
            return false;
        }
        if self.device.names_objects() {
            buffer.set_object_name_ext("Bindless draw args ring");
        }
        let raw_address = self.device.get_logical().get_buffer_device_address(*buffer);
        let address = raw_address.next_multiple_of(DRAW_ARGS_ALIGNMENT);
        let align_pad = address - raw_address;
        // SAFETY: `align_pad < DRAW_ARGS_ALIGNMENT <= size`.
        let host = unsafe { buffer.mapped_ptr().add(align_pad as usize) };
        let capacity = size - align_pad;
        self.frame_chunks[frame].push(DrawArgsChunk { _buffer: buffer, address, host, capacity });
        true
    }

    fn reserve(
        &mut self,
        memory_allocator: &MemoryAllocator,
        scheduler: &mut Scheduler,
        state_tracker: &mut StateTracker,
        needed: vk::DeviceSize,
    ) -> Option<(vk::DeviceAddress, *mut u8, u64)> {
        if self.frame_reused {
            self.frame_reused = false;
            scheduler.wait(state_tracker, self.frame_ticks[self.frame_index]);
        }
        let current_cap = self.frame_chunks[self.frame_index][self.chunk_cursor].capacity;
        if self.cursor + needed > current_cap {
            // Try reusing an existing subsequent chunk in this frame that fits `needed`.
            let mut found_chunk = None;
            for idx in (self.chunk_cursor + 1)..self.frame_chunks[self.frame_index].len() {
                if self.frame_chunks[self.frame_index][idx].capacity >= needed {
                    found_chunk = Some(idx);
                    break;
                }
            }
            if let Some(idx) = found_chunk {
                self.chunk_cursor = idx;
                self.cursor = 0;
            } else {
                // Once we hit the soft per-frame chunk cap, advance to the next frame slot if its
                // tick has already been submitted; otherwise grow the current frame dynamically so
                // draws/dispatches are never silently dropped before a flush.
                let next = (self.frame_index + 1) % FRAMES_IN_FLIGHT;
                let next_tick = self.frame_ticks[next];
                let can_advance = self.frame_chunks[self.frame_index].len() >= MAX_FRAME_GROWTH
                    && next_tick < scheduler.current_tick()
                    && self.frame_chunks[next][0].capacity >= needed;
                if can_advance {
                    scheduler.wait(state_tracker, next_tick);
                    self.frame_index = next;
                    self.chunk_cursor = 0;
                    self.cursor = 0;
                    self.generation += 1;
                    self.frame_reused = false;
                } else {
                    let alloc_size = self.chunk_size.max(needed + DRAW_ARGS_ALIGNMENT);
                    if !self.push_chunk(memory_allocator, self.frame_index, alloc_size) {
                        return None;
                    }
                    self.chunk_cursor = self.frame_chunks[self.frame_index].len() - 1;
                    self.cursor = 0;
                }
            }
        }
        let chunk = &self.frame_chunks[self.frame_index][self.chunk_cursor];
        let offset = self.cursor;
        self.cursor += needed;
        self.frame_ticks[self.frame_index] = scheduler.current_tick();
        // SAFETY: `offset + needed <= chunk.capacity`.
        let host = unsafe { chunk.host.add(offset as usize) };
        Some((chunk.address + offset, host, self.generation))
    }

    pub const fn tick_frame(&mut self) {
        self.frame_index += 1;
        if self.frame_index >= FRAMES_IN_FLIGHT {
            self.frame_index = 0;
        }
        self.chunk_cursor = 0;
        self.cursor = 0;
        self.generation += 1;
        self.frame_reused = true;
    }

    #[must_use]
    pub fn needs_submit(&self, scheduler: &Scheduler) -> bool {
        self.valid
            && self.frame_ticks[(self.frame_index + 1) % FRAMES_IN_FLIGHT]
                >= scheduler.current_tick()
    }

    pub fn touch_frame(&mut self, scheduler: &Scheduler) {
        self.frame_ticks[self.frame_index] = scheduler.current_tick();
    }

    /// Allocates `entries.len() * 16` bytes and packs `DescriptorUpdateEntry::bindless` rows
    /// directly into host-coherent (VRAM BAR) memory, substituting `null_bda` for null buffer rows.
    pub fn write_entries(
        &mut self,
        memory_allocator: &MemoryAllocator,
        scheduler: &mut Scheduler,
        state_tracker: &mut StateTracker,
        entries: &[crate::renderer_vulkan::vk_update_descriptor::DescriptorUpdateEntry],
        null_bda: vk::DeviceAddress,
    ) -> Option<(vk::DeviceAddress, u64)> {
        if !self.valid || entries.is_empty() {
            return Some((0, self.generation));
        }
        let needed = (entries.len() * size_of::<[u32; 4]>()) as vk::DeviceSize;
        let (address, host, generation) =
            self.reserve(memory_allocator, scheduler, state_tracker, needed)?;
        let null_row = [null_bda as u32, (null_bda >> 32) as u32, 0, 0];
        // SAFETY: `host` is 16-byte aligned with `needed` writable bytes, and every entry is a
        // `BindlessEntry` in bindless mode.
        unsafe {
            let mut dst = host.cast::<[u32; 4]>();
            for entry in entries {
                let row = entry.bindless.row;
                dst.write(if row[3] != 0 { null_row } else { row });
                dst = dst.add(1);
            }
        }
        Some((address, generation))
    }

    /// Allocates `rows.len() * 16` bytes, copies `rows` into host-coherent GPU memory, and returns
    /// `(device_address, generation)`.
    pub fn write_rows(
        &mut self,
        memory_allocator: &MemoryAllocator,
        scheduler: &mut Scheduler,
        state_tracker: &mut StateTracker,
        rows: &[[u32; 4]],
    ) -> Option<(vk::DeviceAddress, u64)> {
        if !self.valid || rows.is_empty() {
            return Some((0, self.generation));
        }
        let needed = (rows.len() * size_of::<[u32; 4]>()) as vk::DeviceSize;
        let (address, host, generation) =
            self.reserve(memory_allocator, scheduler, state_tracker, needed)?;
        // SAFETY: `host` has `needed` writable host-coherent bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(rows.as_ptr().cast::<u8>(), host, needed as usize);
        }
        Some((address, generation))
    }
}

/// Top-level bindless state owned by `RasterizerVulkan`.
pub struct BindlessHeap {
    registry: Arc<BindlessRegistry>,
    draw_args: BindlessDrawArgsRing,
}

impl BindlessHeap {
    #[must_use]
    pub fn new(
        device: &Arc<Device>,
        memory_allocator: &MemoryAllocator,
        master_semaphore: &Arc<MasterSemaphore>,
    ) -> Option<Self> {
        if !device.is_bindless_bda_supported() {
            return None;
        }
        let draw_args = BindlessDrawArgsRing::new(device, memory_allocator);
        if !draw_args.is_valid() {
            return None;
        }
        let props = device.descriptor_indexing_properties();
        let max_samplers = DEFAULT_MAX_SAMPLERS
            .min(props.max_descriptor_set_update_after_bind_samplers)
            .min(props.max_per_stage_descriptor_update_after_bind_samplers);
        let max_sampled_images = DEFAULT_MAX_SAMPLED_IMAGES
            .min(props.max_descriptor_set_update_after_bind_sampled_images)
            .min(props.max_per_stage_descriptor_update_after_bind_sampled_images);
        let max_storage_images = DEFAULT_MAX_STORAGE_IMAGES
            .min(props.max_descriptor_set_update_after_bind_storage_images)
            .min(props.max_per_stage_descriptor_update_after_bind_storage_images);

        let mut stage_flags = vk::ShaderStageFlags::ALL_GRAPHICS | vk::ShaderStageFlags::COMPUTE;
        if device.is_ext_mesh_shader_supported() {
            stage_flags |= vk::ShaderStageFlags::TASK_EXT | vk::ShaderStageFlags::MESH_EXT;
        }

        let bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(BINDING_SAMPLER)
                .descriptor_type(vk::DescriptorType::SAMPLER)
                .descriptor_count(max_samplers)
                .stage_flags(stage_flags),
            vk::DescriptorSetLayoutBinding::default()
                .binding(BINDING_SAMPLED_IMAGE)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .descriptor_count(max_sampled_images)
                .stage_flags(stage_flags),
            vk::DescriptorSetLayoutBinding::default()
                .binding(BINDING_STORAGE_IMAGE)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(max_storage_images)
                .stage_flags(stage_flags),
        ];
        let binding_flags = [vk::DescriptorBindingFlags::UPDATE_AFTER_BIND
            | vk::DescriptorBindingFlags::PARTIALLY_BOUND
            | vk::DescriptorBindingFlags::UPDATE_UNUSED_WHILE_PENDING;
            3];
        let mut binding_flags_ci =
            vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&binding_flags);
        let set_layout_ci = vk::DescriptorSetLayoutCreateInfo::default()
            .flags(vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL)
            .bindings(&bindings)
            .push_next(&mut binding_flags_ci);
        let logical = device.get_logical();
        let set_layout = logical.create_descriptor_set_layout(&set_layout_ci).ok()?;

        let pool_sizes = [
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::SAMPLER)
                .descriptor_count(max_samplers),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::SAMPLED_IMAGE)
                .descriptor_count(max_sampled_images),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(max_storage_images),
        ];
        let pool_ci = vk::DescriptorPoolCreateInfo::default()
            .flags(vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND)
            .max_sets(1)
            .pool_sizes(&pool_sizes);
        let pool = logical.create_descriptor_pool(&pool_ci).ok()?;
        let layouts = [*set_layout];
        let alloc_ci =
            vk::DescriptorSetAllocateInfo::default().descriptor_pool(*pool).set_layouts(&layouts);
        let sets = pool.allocate(&alloc_ci).ok()??;
        let descriptor_set = *sets.first()?;

        let push_ranges = [vk::PushConstantRange::default()
            .stage_flags(stage_flags)
            .offset(0)
            .size(BINDLESS_PUSH_CONSTANT_SIZE)];
        let pipeline_layout_ci = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(&layouts)
            .push_constant_ranges(&push_ranges);
        let pipeline_layout = logical.create_pipeline_layout(&pipeline_layout_ci).ok()?;
        let null_sampler = logical
            .create_sampler(&vk::SamplerCreateInfo {
                mag_filter: vk::Filter::NEAREST,
                min_filter: vk::Filter::NEAREST,
                mipmap_mode: vk::SamplerMipmapMode::NEAREST,
                address_mode_u: vk::SamplerAddressMode::CLAMP_TO_EDGE,
                address_mode_v: vk::SamplerAddressMode::CLAMP_TO_EDGE,
                address_mode_w: vk::SamplerAddressMode::CLAMP_TO_EDGE,
                ..Default::default()
            })
            .ok()?;

        // Initialize slot 0 of Binding 0 with the fallback sampler. When `nullDescriptor` is
        // supported, also write `vk::ImageView::null()` to slot 0 of Bindings 1 and 2; otherwise
        // `PARTIALLY_BOUND` leaves slot 0 unwritten and `NULL_IMAGE_VIEW_ID` supplies real typed
        // null views.
        let null_samp_info = [vk::DescriptorImageInfo::default().sampler(*null_sampler)];
        let null_img_info = [vk::DescriptorImageInfo::default()
            .image_view(vk::ImageView::null())
            .image_layout(vk::ImageLayout::GENERAL)];
        let samp_write = vk::WriteDescriptorSet::default()
            .dst_set(descriptor_set)
            .dst_binding(BINDING_SAMPLER)
            .dst_array_element(0)
            .descriptor_type(vk::DescriptorType::SAMPLER)
            .image_info(&null_samp_info);
        if device.has_null_descriptor() {
            let init_writes = [
                samp_write,
                vk::WriteDescriptorSet::default()
                    .dst_set(descriptor_set)
                    .dst_binding(BINDING_SAMPLED_IMAGE)
                    .dst_array_element(0)
                    .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                    .image_info(&null_img_info),
                vk::WriteDescriptorSet::default()
                    .dst_set(descriptor_set)
                    .dst_binding(BINDING_STORAGE_IMAGE)
                    .dst_array_element(0)
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .image_info(&null_img_info),
            ];
            logical.update_descriptor_sets(&init_writes, &[]);
        } else {
            logical.update_descriptor_sets(&[samp_write], &[]);
        }

        if device.names_objects() {
            set_layout.set_object_name_ext("Global bindless set layout");
            pipeline_layout.set_object_name_ext("Universal bindless pipeline layout");
        }
        log_info!(
            "Global BDA + Bindless enabled: samplers={max_samplers}, \
             sampled_images={max_sampled_images}, storage_images={max_storage_images}"
        );

        let shared = Arc::new(BindlessShared {
            device: Arc::clone(device),
            _pool: pool,
            _null_sampler: null_sampler,
            set_layout,
            descriptor_set,
            pipeline_layout,
            push_stages: stage_flags,
            max_samplers,
            max_sampled_images,
            max_storage_images,
        });
        let registry = Arc::new(BindlessRegistry {
            shared,
            master_semaphore: Arc::clone(master_semaphore),
            tables: Mutex::new(SlotTables {
                samplers: SlotAllocator::new(max_samplers),
                sampled_images: SlotAllocator::new(max_sampled_images),
                storage_images: SlotAllocator::new(max_storage_images),
                transient_sampled: FastHashMap::default(),
                transient_storage: FastHashMap::default(),
                null_sampler_written: false,
                null_sampled_written: false,
                null_storage_written: false,
            }),
        });
        Some(Self { registry, draw_args })
    }

    #[must_use]
    pub fn registry(&self) -> &Arc<BindlessRegistry> {
        &self.registry
    }

    #[must_use]
    pub fn shared(&self) -> &Arc<BindlessShared> {
        self.registry.shared()
    }

    #[must_use]
    pub fn draw_args(&mut self) -> &mut BindlessDrawArgsRing {
        &mut self.draw_args
    }

    pub const fn tick_frame(&mut self) {
        self.draw_args.tick_frame();
    }

    #[must_use]
    pub fn needs_submit(&self, scheduler: &Scheduler) -> bool {
        self.draw_args.needs_submit(scheduler)
    }
}
