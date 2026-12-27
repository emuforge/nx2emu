//! `video_core/renderer_vulkan/vk_staging_buffer_pool` (.h and.cpp) (upstream reference), with `vk_stream_ring.h` in [`vk_stream_ring`]
//! and `vk_staging_buffer_entries.h` in [`vk_staging_buffer_entries`].
//!
//! SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
//! SPDX-FileCopyrightText: Copyright 2026 Lichii Emulator Project
//! SPDX-License-Identifier: GPL-3.0-or-later
//!
//! The pool of `GPURender` (`unshared`) and the lock of a pool that it shares belong to the split's render thread, and are left
//! out with it.

use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use ash::vk;

use self::vk_staging_buffer_entries::StagingBufferEntries;
use self::vk_stream_ring::StreamRing;
use crate::buffer_cache::command_arena::ArenaClock;
use crate::renderer_vulkan::vk_buffer_cache::StreamUniformRef;
use crate::renderer_vulkan::vk_master_semaphore::MasterSemaphore;
use crate::renderer_vulkan::vk_scheduler::Scheduler;
use crate::vulkan_common::vulkan_device::Device;
use crate::vulkan_common::vulkan_memory_allocator::{
    MemoryAllocator, MemoryUsage, for_each_device_local_host_visible_heap, log_memory_trace,
};
use crate::vulkan_common::vulkan_wrapper::{Buffer, log_error};

/// `video_core/renderer_vulkan/vk_stream_ring.h`
pub mod vk_stream_ring {
    /// The stream buffer's cursor. The buffer is a ring of `NUM_REGIONS` equal regions, each tagged with
    /// the last tick that wrote to it; a range is handed out only when every region it needs that was
    /// not already checked in this lap is free (its tick reached by the GPU). Ticks are marked lazily:
    /// the regions the cursor has left get the tick of the next request.
    pub struct StreamRing<const NUM_REGIONS: usize> {
        size: usize,
        region_size: usize,
        /// `region_size.trailing_zeros()` when `region_size` is a power of two, else `u8::MAX`.
        region_shift: u8,
        alignment: usize,
        /// `alignment - 1` when `alignment` is a power of two, else `0`.
        align_mask: usize,
        /// Where the next range starts
        iterator: usize,
        /// Ranges from here to the cursor are not marked yet
        used_iterator: usize,
        /// The regions up to the one holding this were checked in this lap
        free_iterator: usize,
        sync_ticks: [u64; NUM_REGIONS],
        region_epochs: [u64; NUM_REGIONS],
    }

    impl<const NUM_REGIONS: usize> StreamRing<NUM_REGIONS> {
        pub const MAX_REUSE_REGION_LAG: usize = 4;

        #[must_use]
        pub fn new(size: usize, alignment: usize) -> Self {
            let region_size = size / NUM_REGIONS;
            let region_shift = if region_size.is_power_of_two() {
                region_size.trailing_zeros() as u8
            } else {
                u8::MAX
            };
            let align_mask = if alignment.is_power_of_two() { alignment - 1 } else { 0 };
            let mut region_epochs = [0; NUM_REGIONS];
            region_epochs[0] = 1;
            Self {
                size,
                region_size,
                region_shift,
                alignment,
                align_mask,
                iterator: 0,
                used_iterator: 0,
                free_iterator: 0,
                sync_ticks: [0; NUM_REGIONS],
                region_epochs,
            }
        }

        #[inline(always)]
        #[must_use]
        pub fn region_size(&self) -> usize {
            self.region_size
        }

        /// Epoch pair for `[offset, offset + bytes)`, used to verify that neither region was recycled
        /// before reusing an earlier stream allocation across Vulkan submissions.
        #[inline]
        #[must_use]
        pub fn region_epochs(&self, offset: usize, bytes: usize) -> (u64, u64) {
            if bytes == 0 || offset + bytes > self.size {
                return (0, 0);
            }
            let r0 = self.region(offset);
            let r1 = self.region(offset + bytes - 1);
            (self.region_epochs[r0], self.region_epochs[r1])
        }

        /// True if `[offset, offset + bytes)` has not been recycled since `(epoch0, epoch1)` and sits
        /// close enough behind the cursor that extending its sync tick will not pin a wrapping region.
        #[inline]
        #[must_use]
        pub fn is_range_reusable(
            &self,
            offset: usize,
            bytes: usize,
            epoch0: u64,
            epoch1: u64,
        ) -> bool {
            if bytes == 0 || epoch0 == 0 || offset + bytes > self.size {
                return false;
            }
            let r0 = self.region(offset);
            let r1 = self.region(offset + bytes - 1);
            if self.region_epochs[r0] != epoch0 || self.region_epochs[r1] != epoch1 {
                return false;
            }
            let cur = self.region(self.iterator);
            let lag = if NUM_REGIONS.is_power_of_two() {
                (cur + NUM_REGIONS - r0) & (NUM_REGIONS - 1)
            } else {
                (cur + NUM_REGIONS - r0) % NUM_REGIONS
            };
            lag <= Self::MAX_REUSE_REGION_LAG
        }

        /// Extends the lifetime of `[offset, offset + bytes)` to at least `tick` when reused by a
        /// later draw or dispatch.
        #[inline]
        pub fn touch_range(&mut self, offset: usize, bytes: usize, tick: u64) {
            if bytes == 0 || offset + bytes > self.size {
                return;
            }
            let r0 = self.region(offset);
            let r1 = self.region(offset + bytes - 1);
            if self.sync_ticks[r0] < tick {
                self.sync_ticks[r0] = tick;
            }
            if r1 != r0 && self.sync_ticks[r1] < tick {
                self.sync_ticks[r1] = tick;
            }
        }

        /// Extends any region written at or after `from_tick` (plus the open cursor regions) to
        /// `to_tick` when a scheduler flush occurred between allocation and draw/dispatch recording.
        pub fn extend_tick(&mut self, from_tick: u64, to_tick: u64) {
            if to_tick <= from_tick {
                return;
            }
            for t in &mut self.sync_ticks {
                if *t >= from_tick && *t < to_tick {
                    *t = to_tick;
                }
            }
            let r_begin = self.region(self.used_iterator);
            let r_end = self.region(self.iterator).min(NUM_REGIONS - 1);
            for r in r_begin..=r_end {
                if self.sync_ticks[r] < to_tick {
                    self.sync_ticks[r] = to_tick;
                }
            }
        }

        /// The offset of `bytes` for writes in `tick`, or none when a region it needs may still be
        /// read: `is_free(region_tick)` says whether the GPU is past a tick. Then the caller takes a
        /// separate buffer and the cursor stays where it is, so the next request asks again. Requests
        /// larger than a region always get none.
        /// Fast path when `bytes` stays inside the already-cleared current region without crossing
        /// a region boundary (no tick/clock query needed).
        #[inline]
        pub fn try_allocate_fast(&mut self, bytes: usize) -> Option<usize> {
            let end = self.iterator + bytes;
            let iter_region = self.region(self.iterator);
            if bytes <= self.region_size
                && end < self.size
                && self.region(self.used_iterator) == iter_region
                && self.region(end) <= self.region(self.free_iterator)
            {
                let offset = self.iterator;
                self.used_iterator = self.iterator;
                self.free_iterator = self.free_iterator.max(end);
                self.iterator = self.align_up(end);
                return Some(offset);
            }
            None
        }

        /// Combined fast allocation + epoch lookup, avoiding duplicate region computations.
        #[inline]
        pub fn try_allocate_fast_with_epochs(&mut self, bytes: usize) -> Option<(usize, u64, u64)> {
            let end = self.iterator + bytes;
            let r0 = self.region(self.iterator);
            if bytes != 0
                && bytes <= self.region_size
                && end < self.size
                && self.region(self.used_iterator) == r0
                && self.region(end) <= self.region(self.free_iterator)
            {
                let offset = self.iterator;
                let r1 = self.region(end - 1);
                self.used_iterator = self.iterator;
                self.free_iterator = self.free_iterator.max(end);
                self.iterator = self.align_up(end);
                return Some((offset, self.region_epochs[r0], self.region_epochs[r1]));
            }
            None
        }

        pub fn allocate(
            &mut self,
            bytes: usize,
            tick: u64,
            is_free: impl Fn(u64) -> bool,
        ) -> Option<usize> {
            if bytes > self.region_size {
                return None;
            }
            // The regions the cursor has left since the last mark were written in this tick or
            // before; marking them now, as a request handed out would, keeps the check at the wrap
            // from reading an older tick there (take_at_cursor moves the cursor without marking).
            let left = self.region(self.used_iterator)..self.region(self.iterator);
            self.sync_ticks[left].fill(tick);
            self.used_iterator = self.iterator;
            let wraps = self.iterator + bytes >= self.size;
            // Asked before the cursor moves: once it is back at the start, the region it is in counts
            // as checked, and a later request would be handed space in it unchecked.
            if wraps && self.are_regions_active(0, self.region(bytes) + 1, &is_free) {
                return None;
            }
            let prev_free_region = self.region(self.free_iterator);
            if self.are_regions_active(
                prev_free_region + 1,
                (self.region(self.iterator + bytes) + 1).min(NUM_REGIONS),
                &is_free,
            ) {
                return None;
            }
            self.free_iterator = self.free_iterator.max(self.iterator + bytes);
            if wraps {
                let used_region = self.region(self.used_iterator);
                if used_region < NUM_REGIONS {
                    self.sync_ticks[used_region..].fill(tick);
                }
                self.used_iterator = 0;
                self.iterator = 0;
                self.free_iterator = bytes;
                let wrap_end = self.region(bytes);
                for epoch in &mut self.region_epochs[..=wrap_end] {
                    *epoch += 1;
                }
            } else {
                self.renew_epochs(prev_free_region);
            }
            let offset = self.iterator;
            self.iterator = self.align_up(self.iterator + bytes);
            Some(offset)
        }

        /// Out of memory for a separate buffer: `bytes` (any size) at the cursor, without wrapping, if
        /// they fit before the end and the regions they cover are free. The submitted ticks are done,
        /// so the ring after its last range is free unless the open tick wrapped into it; the ranges
        /// before it may hold data for commands not recorded yet.
        pub fn take_at_cursor(
            &mut self,
            bytes: usize,
            is_free: impl Fn(u64) -> bool,
        ) -> Option<usize> {
            if self.iterator + bytes >= self.size
                || self.are_regions_active(
                    self.region(self.iterator),
                    self.region(self.iterator + bytes) + 1,
                    &is_free,
                )
            {
                return None;
            }
            let prev_free_region = self.region(self.free_iterator);
            let offset = self.iterator;
            self.free_iterator = self.free_iterator.max(offset + bytes);
            self.renew_epochs(prev_free_region);
            self.iterator = self.align_up(offset + bytes);
            Some(offset)
        }

        /// The regions after `prev_free_region` up to the one of `free_iterator` begin another lap.
        fn renew_epochs(&mut self, prev_free_region: usize) {
            let new_free_region = self.region(self.free_iterator);
            for r in prev_free_region + 1..=new_free_region {
                self.region_epochs[r] += 1;
            }
        }

        #[inline(always)]
        fn region(&self, iter: usize) -> usize {
            if self.region_shift != u8::MAX {
                iter >> self.region_shift
            } else {
                iter / self.region_size
            }
        }

        #[inline(always)]
        fn align_up(&self, value: usize) -> usize {
            if self.align_mask != 0 {
                (value + self.align_mask) & !self.align_mask
            } else {
                value.next_multiple_of(self.alignment)
            }
        }

        fn are_regions_active(
            &self,
            region_begin: usize,
            region_end: usize,
            is_free: &impl Fn(u64) -> bool,
        ) -> bool {
            region_begin < region_end
                && self.sync_ticks[region_begin..region_end].iter().any(|&tick| !is_free(tick))
        }
    }
}

/// `video_core/renderer_vulkan/vk_staging_buffer_entries.h`
pub mod vk_staging_buffer_entries {
    use crate::common::page_hash::PageMap;

    /// What `StagingBufferEntries` needs of its entry.
    pub trait Entry {
        fn tick(&self) -> u64;
        fn set_tick(&mut self, tick: u64);
        fn retired(&self) -> bool;
        fn set_retired(&mut self);
    }

    pub struct StagingBufferEntries<E> {
        pub entries: Vec<E>,
        /// Handed out deferred, by index, until `free_deferred`: lookups don't scan them. Tens of
        /// thousands of copies of GPU-written command list pages stay held in Hyrule Warriors:
        /// Age of Imprisonment fights, which made each dispatch's copies scan them all.
        pub deferred: PageMap<u64, E>,
        pub retired_count: usize,
        pub delete_index: usize,
        pub iterate_index: usize,
    }

    impl<E> Default for StagingBufferEntries<E> {
        fn default() -> Self {
            Self {
                entries: Vec::new(),
                deferred: PageMap::default(),
                retired_count: 0,
                delete_index: 0,
                iterate_index: 0,
            }
        }
    }

    impl<E: Entry> StagingBufferEntries<E> {
        pub fn retire_deferred(&mut self, index: u64, tick: u64) -> bool {
            let Some(entry) = self.deferred.get_mut(&index).filter(|entry| !entry.retired()) else {
                return false;
            };
            entry.set_tick(tick);
            if self.entries.try_reserve(1).is_ok() {
                self.entries.extend(self.deferred.remove(&index));
                return true;
            }
            entry.set_retired();
            self.retired_count += 1;
            true
        }

        pub fn reap_retired(&mut self, is_free: impl Fn(u64) -> bool) {
            if self.retired_count == 0 {
                return;
            }
            let retired_count = &mut self.retired_count;
            self.deferred.retain(|_, entry| {
                let reaped = *retired_count != 0 && entry.retired() && is_free(entry.tick());
                *retired_count -= usize::from(reaped);
                !reaped
            });
        }
    }
}

const MIB: u64 = 1 << 20;
const KIB: u64 = 1 << 10;

/// Maximum potential alignment of a Vulkan buffer
const MAX_ALIGNMENT: vk::DeviceSize = 256;

/// Stream buffer size in bytes
/// *NIX drivers are more sensitive to increased buffers for streaming.
/// Windows ones however, can intake bigger buffers and generally do not OOM.
/// - GTX 960 on Windows will not OOM with 256mib
/// - GT 1030 on ^NIX will OOM with 256mib
///
/// 128 MiB on Windows too: 256 MiB sat mostly unused in device memory on Switch 2 titles.
const MAX_STREAM_BUFFER_SIZE: vk::DeviceSize = 128 * MIB;

/// Unused space after the end of the stream buffer. Constant buffers are bound from it and the
/// shaders declare each one at its full 64 KiB, so Metal checks 64 KiB from the binding offset
/// against the end of the buffer ("argument c3[0] ... has space for 26624 bytes, but argument has a
/// length(65536)"). The tail is never handed out, so every binding has the full 64 KiB behind it.
const STREAM_BUFFER_TAIL: vk::DeviceSize = 64 * KIB;

fn get_stream_buffer_size(device: &Device) -> vk::DeviceSize {
    if !device.has_debugging_tool_attached() {
        if device.is_integrated() {
            // An integrated GPU's device-local host-visible heap can be no bigger than the stream
            // buffer (Radeon 780M: 256 MiB, 243 MiB budget), which then sat over that budget.
            // Leave a quarter of it free.
            let mut heap_size = 0;
            for_each_device_local_host_visible_heap(device, |_, heap| {
                heap_size = heap_size.max(heap.size);
            });
            if heap_size != 0 && heap_size <= MAX_STREAM_BUFFER_SIZE {
                return (heap_size * 3 / 4).next_multiple_of(MAX_ALIGNMENT);
            }
        }
        return MAX_STREAM_BUFFER_SIZE;
    }

    let mut size = 0;
    let mut has_device_local_host_visible_heap = false;
    for_each_device_local_host_visible_heap(device, |_, heap| {
        has_device_local_host_visible_heap = true;
        size = size.max(heap.size);
    });
    if has_device_local_host_visible_heap {
        // If rebar is not supported, cut the max heap size to 40%. This will allow 2 captures to be
        // loaded at the same time in RenderDoc. If rebar is supported, this shouldn't be an issue
        // as the heap will be much larger.
        if size <= MAX_STREAM_BUFFER_SIZE {
            size = size * 40 / 100;
        }
    } else {
        size = MAX_STREAM_BUFFER_SIZE;
    }
    size.next_multiple_of(MAX_ALIGNMENT).min(MAX_STREAM_BUFFER_SIZE)
}

/// `Common::Log2Ceil`
fn log2_ceil(value: usize) -> u32 {
    if value <= 1 { 0 } else { (value - 1).ilog2() + 1 }
}

/// `std::span<u8>` into mapped memory of a buffer.
#[derive(Clone, Copy, Debug)]
struct MappedSpan {
    data: *mut u8,
    size: usize,
}

impl MappedSpan {
    const EMPTY: Self = Self { data: std::ptr::null_mut(), size: 0 };

    fn of(buffer: &Buffer) -> Self {
        let size = buffer.mapped().len();
        if size == 0 { Self::EMPTY } else { Self { data: buffer.mapped_ptr(), size } }
    }

    fn subspan(self, offset: usize, size: usize) -> Self {
        assert!(offset + size <= self.size);
        // SAFETY: it is inside of the span.
        Self { data: unsafe { self.data.add(offset) }, size }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct StagingBufferRef {
    pub buffer: vk::Buffer,
    pub device_address: vk::DeviceAddress,
    pub offset: vk::DeviceSize,
    mapped_span: MappedSpan,
    pub usage: MemoryUsage,
    pub log2_level: u32,
    pub index: u64,
    pub stream_epoch0: u64,
    pub stream_epoch1: u64,
}

// SAFETY: the span is mapped memory, which every thread can reach. The pool hands it to one user at a time.
unsafe impl Send for StagingBufferRef {}
// SAFETY: as above, and writing asks for `&mut`.
unsafe impl Sync for StagingBufferRef {}

impl Default for StagingBufferRef {
    fn default() -> Self {
        Self {
            buffer: vk::Buffer::null(),
            device_address: 0,
            offset: 0,
            mapped_span: MappedSpan::EMPTY,
            usage: MemoryUsage::DeviceLocal,
            log2_level: 0,
            index: 0,
            stream_epoch0: 0,
            stream_epoch1: 0,
        }
    }
}

impl StagingBufferRef {
    #[must_use]
    pub fn mapped_span(&self) -> &[u8] {
        if self.mapped_span.size == 0 {
            return &[];
        }
        // SAFETY: the pool keeps the buffer mapped until the GPU is done with it, and nobody else has these bytes.
        unsafe { std::slice::from_raw_parts(self.mapped_span.data, self.mapped_span.size) }
    }

    #[must_use]
    pub fn mapped_span_mut(&mut self) -> &mut [u8] {
        if self.mapped_span.size == 0 {
            return &mut [];
        }
        // SAFETY: as above.
        unsafe { std::slice::from_raw_parts_mut(self.mapped_span.data, self.mapped_span.size) }
    }
}

struct StagingBuffer {
    buffer: Buffer,
    device_address: vk::DeviceAddress,
    mapped_span: MappedSpan,
    usage: MemoryUsage,
    log2_level: u32,
    index: u64,
    tick: u64,
    retired: bool,
}

// SAFETY: the span is mapped memory of the buffer beside it.
unsafe impl Send for StagingBuffer {}

impl StagingBuffer {
    fn r#ref(&self) -> StagingBufferRef {
        StagingBufferRef {
            buffer: *self.buffer,
            device_address: self.device_address,
            offset: 0,
            mapped_span: self.mapped_span,
            usage: self.usage,
            log2_level: self.log2_level,
            index: self.index,
            stream_epoch0: 0,
            stream_epoch1: 0,
        }
    }
}

impl vk_staging_buffer_entries::Entry for StagingBuffer {
    fn tick(&self) -> u64 {
        self.tick
    }

    fn set_tick(&mut self, tick: u64) {
        self.tick = tick;
    }

    fn retired(&self) -> bool {
        self.retired
    }

    fn set_retired(&mut self) {
        self.retired = true;
    }
}

const NUM_LEVELS: usize = usize::BITS as usize;
type StagingBuffers = StagingBufferEntries<StagingBuffer>;
type StagingBuffersCache = [StagingBuffers; NUM_LEVELS];

pub struct StagingBufferPool {
    device: Arc<Device>,
    /// The scheduler's, for the ticks that C++ asks the scheduler for
    master_semaphore: Arc<MasterSemaphore>,
    clock: Option<Arc<ArenaClock>>,

    stream_buffer: Buffer,
    stream_buffer_address: vk::DeviceAddress,
    stream_pointer: MappedSpan,
    stream_buffer_size: vk::DeviceSize,

    stream_ring: StreamRing<{ StagingBufferPool::NUM_SYNCS }>,

    device_local_cache: StagingBuffersCache,
    upload_cache: StagingBuffersCache,
    download_cache: StagingBuffersCache,

    current_delete_level: usize,
    buffer_index: u64,
    unique_ids: u64,
}

// SAFETY: the span is mapped memory of the stream buffer beside it.
unsafe impl Send for StagingBufferPool {}

impl StagingBufferPool {
    pub const NUM_SYNCS: usize = 16;

    /// `clock`: the buffer side's pool (`NX2EMU_BUFFER_ARENA`) tags its memory with the arena's
    /// stamps instead of scheduler ticks. Two pools share one stream buffer's size (divisor 2).
    #[must_use]
    pub fn new(
        device: &Arc<Device>,
        memory_allocator: &MemoryAllocator,
        scheduler: &Scheduler,
        clock: Option<Arc<ArenaClock>>,
        stream_divisor: u32,
    ) -> Self {
        let stream_buffer_size =
            get_stream_buffer_size(device) / u64::from(stream_divisor) / MAX_ALIGNMENT
                * MAX_ALIGNMENT;
        let mut stream_ci = vk::BufferCreateInfo::default()
            .size(stream_buffer_size + STREAM_BUFFER_TAIL)
            // Transfer destination too: GPU-written list words are copied over their placeholders
            // in the constant buffers streamed here (Nx2ListSlots::patch_uniform).
            .usage(
                vk::BufferUsageFlags::TRANSFER_SRC
                    | vk::BufferUsageFlags::TRANSFER_DST
                    | vk::BufferUsageFlags::UNIFORM_BUFFER
                    | vk::BufferUsageFlags::INDEX_BUFFER
                    | vk::BufferUsageFlags::STORAGE_BUFFER,
            )
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        if device.is_ext_transform_feedback_supported() {
            stream_ci.usage |= vk::BufferUsageFlags::TRANSFORM_FEEDBACK_BUFFER_EXT;
        }
        if device.is_buffer_device_address_supported() {
            stream_ci.usage |= vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        }
        let stream_buffer = memory_allocator
            .create_buffer(&stream_ci, MemoryUsage::Stream)
            .expect("the stream buffer");
        if device.names_objects() {
            stream_buffer.set_object_name_ext("Stream Buffer");
        }
        let stream_buffer_address = if device.is_buffer_device_address_supported() {
            device.get_logical().get_buffer_device_address(*stream_buffer)
        } else {
            0
        };
        let stream_pointer = MappedSpan::of(&stream_buffer);
        assert!(stream_pointer.size != 0, "Stream buffer must be host visible!");
        Self {
            device: Arc::clone(device),
            master_semaphore: Arc::clone(scheduler.get_master_semaphore()),
            clock,
            stream_buffer,
            stream_buffer_address,
            stream_pointer,
            stream_buffer_size,
            stream_ring: StreamRing::new(stream_buffer_size as usize, MAX_ALIGNMENT as usize),
            device_local_cache: std::array::from_fn(|_| StagingBuffers::default()),
            upload_cache: std::array::from_fn(|_| StagingBuffers::default()),
            download_cache: std::array::from_fn(|_| StagingBuffers::default()),
            current_delete_level: 0,
            buffer_index: 0,
            unique_ids: 0,
        }
    }

    #[must_use]
    pub fn stream_buf(&self) -> vk::Buffer {
        *self.stream_buffer
    }

    #[inline]
    #[must_use]
    pub fn is_stream_range_reusable(
        &self,
        offset: vk::DeviceSize,
        size: usize,
        epoch0: u64,
        epoch1: u64,
    ) -> bool {
        self.stream_ring.is_range_reusable(offset as usize, size, epoch0, epoch1)
    }

    #[inline]
    pub fn touch_stream_range(
        &mut self,
        _scheduler: &Scheduler,
        offset: vk::DeviceSize,
        size: usize,
    ) {
        self.touch_stream_range_direct(offset, size);
    }

    /// Touches a stream range without needing `&Scheduler` (safe during `GPUBack::ConfigureBack`).
    #[inline]
    pub fn touch_stream_range_direct(&mut self, offset: vk::DeviceSize, size: usize) {
        let now = self.now();
        self.stream_ring.touch_range(offset as usize, size, now);
    }

    /// Touches a stream range with a caller-cached current tick (avoids per-uniform atomic loads).
    #[inline]
    pub fn touch_stream_range_with_tick(&mut self, offset: vk::DeviceSize, size: usize, tick: u64) {
        self.stream_ring.touch_range(offset as usize, size, tick);
    }

    fn now(&self) -> u64 {
        self.clock
            .as_ref()
            .map_or_else(|| self.master_semaphore.current_tick(), |clock| clock.now())
    }

    /// `IsFree(tick)`, which does not borrow the pool
    fn is_free(&self) -> impl Fn(u64) -> bool + use<> {
        let clock = self.clock.clone();
        let master_semaphore = Arc::clone(&self.master_semaphore);
        move |tick| match &clock {
            Some(clock) => clock.is_free(tick, |real| master_semaphore.is_free(real)),
            None => master_semaphore.is_free(tick),
        }
    }

    pub fn request(
        &mut self,
        memory_allocator: &MemoryAllocator,
        _scheduler: &Scheduler,
        size: usize,
        usage: MemoryUsage,
        deferred: bool,
    ) -> StagingBufferRef {
        self.request_direct(memory_allocator, size, usage, deferred)
    }

    /// Fast inline stream-buffer upload allocation for `RenderUniformResolver`: avoids building
    /// and returning the full 72-byte `StagingBufferRef` on the hot path.
    #[inline(always)]
    pub fn alloc_stream_upload(
        &mut self,
        memory_allocator: &MemoryAllocator,
        size: usize,
    ) -> (StreamUniformRef, *mut u8) {
        if let Some((offset, stream_epoch0, stream_epoch1)) =
            self.stream_ring.try_allocate_fast_with_epochs(size)
        {
            debug_assert!(offset + size <= self.stream_pointer.size);
            let ref_ = StreamUniformRef {
                buffer: *self.stream_buffer,
                device_address: self.stream_buffer_address,
                offset: offset as u32,
                alloc_size: size as u32,
                stream_epoch0,
                stream_epoch1,
            };
            // SAFETY: `try_allocate_fast_with_epochs` ensures `offset + size < self.size <= stream_pointer.size`.
            let ptr = unsafe { self.stream_pointer.data.add(offset) };
            return (ref_, ptr);
        }
        self.alloc_stream_upload_slow(memory_allocator, size)
    }

    #[cold]
    #[inline(never)]
    fn alloc_stream_upload_slow(
        &mut self,
        memory_allocator: &MemoryAllocator,
        size: usize,
    ) -> (StreamUniformRef, *mut u8) {
        let mut staging = if size <= self.stream_ring.region_size() {
            self.get_stream_buffer_slow(memory_allocator, size)
        } else {
            self.get_staging_buffer(memory_allocator, size, MemoryUsage::Upload, false)
        };
        let ref_ = StreamUniformRef {
            buffer: staging.buffer,
            device_address: staging.device_address,
            offset: staging.offset as u32,
            alloc_size: size as u32,
            stream_epoch0: staging.stream_epoch0,
            stream_epoch1: staging.stream_epoch1,
        };
        (ref_, staging.mapped_span_mut().as_mut_ptr())
    }

    /// Allocates a staging buffer without needing `&Scheduler` (uses atomic `master_semaphore` /
    /// `ArenaClock`, safe during `GPUBack::ConfigureBack`).
    #[inline]
    pub fn request_direct(
        &mut self,
        memory_allocator: &MemoryAllocator,
        size: usize,
        usage: MemoryUsage,
        deferred: bool,
    ) -> StagingBufferRef {
        if !deferred && usage == MemoryUsage::Upload && size <= self.stream_ring.region_size() {
            return self.get_stream_buffer(memory_allocator, size);
        }
        self.get_staging_buffer(memory_allocator, size, usage, deferred)
    }

    pub fn free_deferred(&mut self, r#ref: &mut StagingBufferRef) {
        let now = self.now();
        let cache_level = &mut self.get_cache(r#ref.usage)[r#ref.log2_level as usize];
        let retired = cache_level.retire_deferred(r#ref.index, now);
        assert!(retired, "a staging buffer that was not handed out deferred");
    }

    pub fn extend_tick(&mut self, from_tick: u64) {
        let now = self.now();
        if now <= from_tick {
            return;
        }
        self.stream_ring.extend_tick(from_tick, now);
        for level in &mut self.upload_cache {
            for entry in &mut level.entries {
                if !entry.retired && entry.tick >= from_tick && entry.tick < now {
                    entry.tick = now;
                }
            }
        }
    }

    pub fn tick_frame(&mut self, _memory_allocator: &MemoryAllocator, _scheduler: &Scheduler) {
        self.current_delete_level = (self.current_delete_level + 1) % NUM_LEVELS;

        self.release_cache(MemoryUsage::DeviceLocal);
        self.release_cache(MemoryUsage::Upload);
        self.release_cache(MemoryUsage::Download);

        // Reclaim excess idle large staging buffers (>= 4 MiB) every frame instead of waiting up
        // to 31 frames for `current_delete_level` to reach their bucket (levels <= 32 MiB still
        // retain `KEEP_PER_LEVEL = 2` idle buffers in `release_level`).
        const LARGE_REAP_START_LEVEL: usize = 22;
        for level in LARGE_REAP_START_LEVEL..NUM_LEVELS {
            if !self.upload_cache[level].entries.is_empty()
                || !self.upload_cache[level].deferred.is_empty()
            {
                self.release_level(MemoryUsage::Upload, level);
            }
            if !self.device_local_cache[level].entries.is_empty()
                || !self.device_local_cache[level].deferred.is_empty()
            {
                self.release_level(MemoryUsage::DeviceLocal, level);
            }
            if !self.download_cache[level].entries.is_empty()
                || !self.download_cache[level].deferred.is_empty()
            {
                self.release_level(MemoryUsage::Download, level);
            }
        }
    }

    /// Calls `f` with a predicate saying whether the GPU is past a stream buffer region's tick.
    /// Without an arena clock it reads the GPU's tick once for the whole scan; with one it asks
    /// the clock per region.
    fn with_region_free<R>(
        &mut self,
        f: impl FnOnce(&mut StreamRing<{ StagingBufferPool::NUM_SYNCS }>, &dyn Fn(u64) -> bool) -> R,
    ) -> R {
        if self.clock.is_none() {
            let gpu_tick = self.master_semaphore.known_gpu_tick();
            return f(&mut self.stream_ring, &|tick| gpu_tick >= tick);
        }
        let is_free = self.is_free();
        f(&mut self.stream_ring, &is_free)
    }

    #[inline]
    fn get_stream_buffer(
        &mut self,
        memory_allocator: &MemoryAllocator,
        size: usize,
    ) -> StagingBufferRef {
        if let Some((offset, stream_epoch0, stream_epoch1)) =
            self.stream_ring.try_allocate_fast_with_epochs(size)
        {
            return StagingBufferRef {
                stream_epoch0,
                stream_epoch1,
                ..self.stream_ref(offset, size)
            };
        }
        self.get_stream_buffer_slow(memory_allocator, size)
    }

    #[cold]
    #[inline(never)]
    fn get_stream_buffer_slow(
        &mut self,
        memory_allocator: &MemoryAllocator,
        size: usize,
    ) -> StagingBufferRef {
        let now = self.now();
        let offset =
            self.with_region_free(|stream_ring, is_free| stream_ring.allocate(size, now, is_free));
        let Some(offset) = offset else {
            // Avoid waiting for the previous usages to be free
            return self.get_staging_buffer(memory_allocator, size, MemoryUsage::Upload, false);
        };
        let (stream_epoch0, stream_epoch1) = self.stream_ring.region_epochs(offset, size);
        StagingBufferRef { stream_epoch0, stream_epoch1, ..self.stream_ref(offset, size) }
    }

    #[inline(always)]
    fn stream_ref(&self, offset: usize, size: usize) -> StagingBufferRef {
        StagingBufferRef {
            buffer: *self.stream_buffer,
            device_address: self.stream_buffer_address,
            offset: offset as vk::DeviceSize,
            mapped_span: self.stream_pointer.subspan(offset, size),
            ..StagingBufferRef::default()
        }
    }

    fn get_staging_buffer(
        &mut self,
        memory_allocator: &MemoryAllocator,
        size: usize,
        usage: MemoryUsage,
        deferred: bool,
    ) -> StagingBufferRef {
        if let Some(r#ref) = self.try_get_reserved_buffer(size, usage, deferred) {
            return r#ref;
        }
        self.create_staging_buffer(memory_allocator, size, usage, deferred)
    }

    fn try_get_reserved_buffer(
        &mut self,
        size: usize,
        usage: MemoryUsage,
        deferred: bool,
    ) -> Option<StagingBufferRef> {
        let is_tick_free = self.is_free();
        let now = self.now();
        let cache_level = &mut self.get_cache(usage)[log2_ceil(size) as usize];

        let is_free = |entry: &StagingBuffer| is_tick_free(entry.tick);
        let hint = cache_level.iterate_index;
        let entries = &mut cache_level.entries;
        let position = entries[hint..]
            .iter()
            .position(is_free)
            .map(|position| hint + position)
            .or_else(|| entries[..hint].iter().position(is_free))?;
        let r#ref = entries[position].r#ref();
        if !deferred {
            cache_level.iterate_index = position + 1;
            entries[position].tick = now;
            return Some(r#ref);
        }
        // The last entry takes its place, so the next lookup starts there.
        cache_level.iterate_index = position;
        let entry = entries.swap_remove(position);
        cache_level.deferred.insert(entry.index, entry);
        Some(r#ref)
    }

    fn create_staging_buffer(
        &mut self,
        memory_allocator: &MemoryAllocator,
        size: usize,
        usage: MemoryUsage,
        deferred: bool,
    ) -> StagingBufferRef {
        let log2_size = log2_ceil(size);
        let mut buffer_ci = vk::BufferCreateInfo::default()
            .size(1 << log2_size)
            .usage(
                vk::BufferUsageFlags::TRANSFER_SRC
                    | vk::BufferUsageFlags::TRANSFER_DST
                    | vk::BufferUsageFlags::UNIFORM_BUFFER
                    | vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::INDEX_BUFFER
                    | vk::BufferUsageFlags::VERTEX_BUFFER
                    // mesh emulation dispatch and draw arguments
                    | vk::BufferUsageFlags::INDIRECT_BUFFER,
            )
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        if self.device.is_ext_transform_feedback_supported() {
            buffer_ci.usage |= vk::BufferUsageFlags::TRANSFORM_FEEDBACK_BUFFER_EXT;
        }
        if self.device.is_buffer_device_address_supported() {
            buffer_ci.usage |= vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        }
        let try_create =
            || memory_allocator.try_create_buffer(&buffer_ci, usage).expect("a staging buffer");
        let mut buffer = try_create();
        if buffer.is_null() {
            // No memory left for it (#262: Mario Kart World on an 8 GB laptop with Intel UHD, a
            // 128 MiB upload). Free the idle staging buffers and try again, then wait for the GPU.
            self.release_idle_buffers();
            buffer = try_create();
            if buffer.is_null() {
                self.wait_and_release();
                buffer = try_create();
            }
        }
        if buffer.is_null() {
            static LOGGED: AtomicU32 = AtomicU32::new(0);
            let failures = LOGGED.fetch_add(1, Ordering::Relaxed);
            if failures == 0 {
                log_memory_trace(&self.device);
            }
            // The stream buffer at its cursor, without wrapping (StreamRing::take_at_cursor).
            let offset = if usage != MemoryUsage::Upload || deferred {
                None
            } else {
                self.with_region_free(|stream_ring, is_free| {
                    stream_ring.take_at_cursor(size, is_free)
                })
            };
            let Some(offset) = offset else {
                log_error!("No memory for a {size} byte staging buffer (usage {})", usage as u32);
                panic!("{}", vk::Result::ERROR_OUT_OF_DEVICE_MEMORY);
            };
            if failures < 32 {
                log_error!("No memory for a {size} byte upload buffer; using the stream buffer");
            }
            return self.stream_ref(offset, size);
        }
        if self.device.names_objects() {
            self.buffer_index += 1;
            buffer.set_object_name_ext(&format!("Staging Buffer {}", self.buffer_index));
        }
        let mapped_span = MappedSpan::of(&buffer);
        let device_address = if self.device.is_buffer_device_address_supported() {
            self.device.get_logical().get_buffer_device_address(*buffer)
        } else {
            0
        };
        let entry = StagingBuffer {
            buffer,
            device_address,
            mapped_span,
            usage,
            log2_level: log2_size,
            index: self.unique_ids,
            tick: self.now(),
            retired: false,
        };
        self.unique_ids += 1;
        let r#ref = entry.r#ref();
        let cache_level = &mut self.get_cache(usage)[log2_size as usize];
        if deferred {
            cache_level.deferred.insert(entry.index, entry);
        } else {
            cache_level.entries.push(entry);
        }
        r#ref
    }

    fn get_cache(&mut self, usage: MemoryUsage) -> &mut StagingBuffersCache {
        match usage {
            MemoryUsage::DeviceLocal => &mut self.device_local_cache,
            MemoryUsage::Upload => &mut self.upload_cache,
            MemoryUsage::Download => &mut self.download_cache,
            MemoryUsage::Stream => panic!("Invalid memory usage={usage:?}"),
        }
    }

    /// Bytes of the cached staging buffers of a kind, idle or in use (`NX2EMU_MEM_TRACE`).
    #[must_use]
    pub fn cached_bytes(&self, usage: MemoryUsage) -> u64 {
        let cache = match usage {
            MemoryUsage::DeviceLocal => &self.device_local_cache,
            MemoryUsage::Upload => &self.upload_cache,
            MemoryUsage::Download => &self.download_cache,
            MemoryUsage::Stream => panic!("Invalid memory usage={usage:?}"),
        };
        cache
            .iter()
            .enumerate()
            .map(|(level, buffers)| (buffers.entries.len() + buffers.deferred.len(), level))
            .filter(|&(count, _)| count != 0)
            .map(|(count, level)| (count as u64) << level)
            .sum()
    }

    /// Out of device memory: waits for the submitted work without submitting, then frees every
    /// staging buffer the GPU is done with. Those handed out since the last submit stay.
    pub fn release_memory(&mut self, _scheduler: &Scheduler) {
        self.wait_and_release();
    }

    /// The body of `ReleaseMemory`
    fn wait_and_release(&mut self) {
        // Waits for the submitted ticks only (#1993). This runs while a draw or dispatch is set up,
        // and a submit would leave its earlier bindings in the submitted command buffer. Buffers
        // handed out in the open tick stay busy, as they may feed commands not recorded yet.
        self.master_semaphore.wait(self.master_semaphore.current_tick() - 1);
        self.release_idle_buffers();
    }

    /// Frees every staging buffer the GPU is done with, of every kind (out of memory).
    fn release_idle_buffers(&mut self) {
        let is_free = self.is_free();
        let Self { device_local_cache, upload_cache, download_cache, .. } = self;
        for cache in [device_local_cache, upload_cache, download_cache] {
            for staging in cache {
                staging.reap_retired(&is_free);
                staging.entries.retain(|entry| !is_free(entry.tick));
                staging.delete_index = 0;
                staging.iterate_index = 0;
            }
        }
    }

    fn release_cache(&mut self, usage: MemoryUsage) {
        self.release_level(usage, self.current_delete_level);
    }

    /// `ReleaseLevel(cache, log2)`, with the kind that names the cache.
    fn release_level(&mut self, usage: MemoryUsage, log2: usize) {
        const DELETIONS_PER_TICK: usize = 16;
        let is_free = self.is_free();
        let staging = &mut self.get_cache(usage)[log2];
        staging.reap_retired(&is_free);
        let old_size = staging.entries.len();

        // Keep two idle upload buffers per level up to 32 MiB (under 128 MiB in all). Each level is
        // swept every 64 frames, so after a pause each upload over 8 MiB (past the stream buffer's
        // regions) got a new dedicated allocation, written to for the first time (16 MiB on an
        // RTX 4080, idle system: 0.4 ms to create, 1.2 ms more for the first write).
        const KEEP_MAX_LOG2: usize = 25;
        const KEEP_PER_LEVEL: usize = 2;
        if usage == MemoryUsage::Upload && log2 <= KEEP_MAX_LOG2 {
            let mut idle = 0;
            staging.entries.retain(|entry| {
                if !is_free(entry.tick) {
                    return true;
                }
                idle += 1;
                idle <= KEEP_PER_LEVEL
            });
            staging.delete_index = 0;
            if staging.iterate_index > staging.entries.len() {
                staging.iterate_index = 0;
            }
            return;
        }

        // Deferred checkouts take entries out of the vector since the last sweep.
        let begin_offset = staging.delete_index.min(old_size);
        let end_offset = (begin_offset + DELETIONS_PER_TICK).min(old_size);
        let mut index = 0;
        staging.entries.retain(|entry| {
            let in_range = (begin_offset..end_offset).contains(&index);
            index += 1;
            !(in_range && is_free(entry.tick))
        });

        let new_size = staging.entries.len();
        staging.delete_index += DELETIONS_PER_TICK;
        if staging.delete_index >= new_size {
            staging.delete_index = 0;
        }
        if staging.iterate_index > new_size {
            staging.iterate_index = 0;
        }
    }
}
