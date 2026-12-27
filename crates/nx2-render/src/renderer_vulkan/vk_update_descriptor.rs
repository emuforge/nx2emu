//! `video_core/renderer_vulkan/vk_update_descriptor` (.h and.cpp) (upstream reference), with `descriptor_payload_growth.h` in
//! [`descriptor_payload_growth`] and `vk_descriptor_buffer` (.h and .cpp) in [`vk_descriptor_buffer`].
//!
//! SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
//! SPDX-License-Identifier: GPL-3.0-or-later
//! SPDX-License-Identifier: GPL-2.0-or-later
//!
//! Left out: `BeginCapture`, `BeginCaptureInto` and `ReserveDeferredEntry` (vk_update_descriptor.h:141 to 165), with which the
//! back half of the split collects an unlent draw.

use std::mem::MaybeUninit;
use std::sync::Arc;

use ash::vk;

use self::descriptor_payload_growth::{PayloadGrowthResult, grow_descriptor_payload};
pub use self::vk_descriptor_buffer::DescriptorBufferRing;
use crate::buffer_cache::texel_view_cache::{TexelViewStamp, TexelViewStamps};
use crate::renderer_vulkan::vk_scheduler::Scheduler;
use crate::vulkan_common::vulkan_device::Device;
use crate::vulkan_common::vulkan_wrapper::{log_info, log_warning};

/// `video_core/renderer_vulkan/descriptor_payload_growth.h`
pub mod descriptor_payload_growth {
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum PayloadGrowthResult {
        Grown,
        AtLimit,
        AllocationFailed,
    }

    /// Grow within the configured ceiling, preserving old entries until `drain()` completes.
    /// Allocation failure leaves storage and capacity unchanged; drained entries need no copy.
    pub fn grow_descriptor_payload<Storage>(
        storage: &mut Storage,
        capacity: &mut usize,
        maximum: usize,
        frames: usize,
        required: usize,
        drain: impl FnOnce(),
        allocate: impl FnOnce(usize) -> Option<Storage>,
    ) -> PayloadGrowthResult {
        if *capacity == 0 || *capacity >= maximum || required > maximum || frames == 0 {
            return PayloadGrowthResult::AtLimit;
        }
        let mut next = *capacity;
        loop {
            next += next.min(maximum - next);
            if !(next < required && next < maximum) {
                break;
            }
        }
        if next == 0 || next > usize::MAX / frames {
            return PayloadGrowthResult::AtLimit;
        }
        let Some(replacement) = allocate(next * frames) else {
            return PayloadGrowthResult::AllocationFailed;
        };
        drain();
        *storage = replacement;
        *capacity = next;
        PayloadGrowthResult::Grown
    }
}

/// `video_core/renderer_vulkan/vk_descriptor_buffer` (.h and .cpp)
///
/// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
/// SPDX-License-Identifier: GPL-3.0-or-later
pub mod vk_descriptor_buffer {
    use std::sync::Arc;

    use ash::vk;

    use crate::renderer_vulkan::vk_scheduler::Scheduler;
    use crate::renderer_vulkan::vk_state_tracker::StateTracker;
    use crate::vulkan_common::vulkan_device::Device;
    use crate::vulkan_common::vulkan_memory_allocator::{MemoryAllocator, MemoryUsage};
    use crate::vulkan_common::vulkan_wrapper::{Buffer, VkResult};

    const FRAMES_IN_FLIGHT: usize = 8;
    const TILER_FRAME_SIZE: vk::DeviceSize = 2 * 1024 * 1024;
    const DESKTOP_FRAME_SIZE: vk::DeviceSize = 4 * 1024 * 1024;
    /// How many times its initial size a frame may grow to before it moves to the next frame
    const MAX_FRAME_GROWTH: usize = 4;

    /// `DescriptorBufferRing::Allocation`
    #[derive(Clone, Copy, Debug)]
    pub struct Allocation {
        pub host: *mut u8,
        pub offset: vk::DeviceSize,
        pub chunk: u32,
        pub generation: u64,
    }

    impl Default for Allocation {
        fn default() -> Self {
            Self { host: std::ptr::null_mut(), offset: 0, chunk: 0, generation: 0 }
        }
    }

    // SAFETY: it points into mapped memory that only the draw it was made for writes.
    unsafe impl Send for Allocation {}

    pub struct DescriptorBufferRing {
        device: Arc<Device>,
        /// MAX_FRAME_GROWTH times the initial chunks per frame, sized once
        chunks: Vec<Buffer>,
        chunk_addresses: Vec<vk::DeviceAddress>,
        chunk_hosts: Vec<*mut u8>,
        alignment: vk::DeviceSize,
        align_mask: vk::DeviceSize,
        chunk_size: vk::DeviceSize,
        chunk_capacity: vk::DeviceSize,
        max_chunks_per_frame: usize,
        frame_chunk_counts: [usize; FRAMES_IN_FLIGHT],
        frame_index: usize,
        chunk_cursor: usize,
        cursor: vk::DeviceSize,
        generation: u64,
        frame_ticks: [u64; FRAMES_IN_FLIGHT],
        frame_reused: bool,
        valid: bool,
    }

    // SAFETY: the pointers are to mapped memory of the chunks beside them.
    unsafe impl Send for DescriptorBufferRing {}

    impl DescriptorBufferRing {
        #[must_use]
        pub fn new(device: &Arc<Device>, memory_allocator: &MemoryAllocator) -> Self {
            let mut this = Self {
                device: Arc::clone(device),
                chunks: Vec::new(),
                chunk_addresses: Vec::new(),
                chunk_hosts: Vec::new(),
                alignment: 1,
                align_mask: 0,
                chunk_size: 0,
                chunk_capacity: 0,
                max_chunks_per_frame: 0,
                frame_chunk_counts: [0; FRAMES_IN_FLIGHT],
                frame_index: 0,
                chunk_cursor: 0,
                cursor: 0,
                generation: 1,
                frame_ticks: [0; FRAMES_IN_FLIGHT],
                frame_reused: false,
                valid: false,
            };
            if !device.is_ext_descriptor_buffer_supported()
                || !device.is_buffer_device_address_supported()
            {
                return this;
            }
            let props = device.descriptor_buffer_properties();
            this.alignment = props.descriptor_buffer_offset_alignment.max(1);
            this.align_mask = if this.alignment.is_power_of_two() { this.alignment - 1 } else { 0 };

            let max_bound = props
                .max_sampler_descriptor_buffer_range
                .min(props.max_resource_descriptor_buffer_range)
                .min(props.sampler_descriptor_buffer_address_space_size)
                .min(props.resource_descriptor_buffer_address_space_size)
                .min(props.descriptor_buffer_address_space_size);
            let frame_size = if device.is_tiler() { TILER_FRAME_SIZE } else { DESKTOP_FRAME_SIZE };
            this.chunk_size = frame_size.min(max_bound) / this.alignment * this.alignment;
            if this.chunk_size <= this.alignment {
                return this;
            }
            this.chunk_capacity = this.chunk_size - this.alignment;
            let chunks_per_frame = (frame_size / this.chunk_size) as usize;
            this.max_chunks_per_frame = chunks_per_frame * MAX_FRAME_GROWTH;

            let total_chunks = this.max_chunks_per_frame * FRAMES_IN_FLIGHT;
            this.chunks.resize_with(total_chunks, Buffer::default);
            this.chunk_addresses.resize(total_chunks, 0);
            this.chunk_hosts.resize(total_chunks, std::ptr::null_mut());
            for frame in 0..FRAMES_IN_FLIGHT {
                for chunk in 0..chunks_per_frame {
                    if !this
                        .create_chunk(memory_allocator, frame * this.max_chunks_per_frame + chunk)
                        .expect("a descriptor buffer")
                    {
                        this.chunks.clear();
                        return this;
                    }
                }
            }
            this.frame_chunk_counts.fill(chunks_per_frame);
            this.valid = true;
            this
        }

        #[inline(always)]
        const fn align_up(&self, size: vk::DeviceSize) -> vk::DeviceSize {
            if self.align_mask != 0 {
                (size + self.align_mask) & !self.align_mask
            } else {
                size.next_multiple_of(self.alignment)
            }
        }

        #[inline(always)]
        #[must_use]
        pub const fn current_generation(&self) -> u64 {
            self.generation
        }

        #[inline(always)]
        #[must_use]
        pub const fn can_allocate(&self, size: vk::DeviceSize) -> bool {
            self.align_up(size) <= self.chunk_capacity
        }

        #[must_use]
        pub const fn is_valid(&self) -> bool {
            self.valid
        }

        fn create_chunk(
            &mut self,
            memory_allocator: &MemoryAllocator,
            index: usize,
        ) -> VkResult<bool> {
            let buffer_ci = vk::BufferCreateInfo::default()
                .size(self.chunk_size)
                .usage(
                    vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT
                        | vk::BufferUsageFlags::SAMPLER_DESCRIPTOR_BUFFER_EXT
                        | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
                )
                .sharing_mode(vk::SharingMode::EXCLUSIVE);
            let buffer = memory_allocator.create_buffer(&buffer_ci, MemoryUsage::Upload)?;
            if !buffer.is_host_visible() {
                return Ok(false);
            }
            if !buffer.is_host_coherent() {
                return Ok(false);
            }
            if self.device.names_objects() {
                buffer.set_object_name_ext("Descriptor buffer");
            }
            let raw_address = self.device.get_logical().get_buffer_device_address(*buffer);
            let address = raw_address.next_multiple_of(self.alignment);
            self.chunk_addresses[index] = address;
            // SAFETY: a chunk is an alignment longer than what is handed out of it (chunk_capacity).
            self.chunk_hosts[index] =
                unsafe { buffer.mapped_ptr().add((address - raw_address) as usize) };
            self.chunks[index] = buffer;
            Ok(true)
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

        /// Whether the open command buffer has used the next frame's chunks, so this frame could not
        /// move on when it runs out. Checked between draws, where a submit is safe.
        #[must_use]
        pub fn needs_submit(&self, scheduler: &Scheduler) -> bool {
            self.valid
                && self.frame_ticks[(self.frame_index + 1) % FRAMES_IN_FLIGHT]
                    >= scheduler.current_tick()
        }

        #[inline]
        pub fn touch_frame(&mut self, scheduler: &Scheduler) {
            self.frame_ticks[self.frame_index] = scheduler.current_tick();
        }

        #[inline]
        #[must_use]
        pub fn allocate(
            &mut self,
            memory_allocator: &MemoryAllocator,
            scheduler: &mut Scheduler,
            state_tracker: &mut StateTracker,
            size: vk::DeviceSize,
        ) -> Allocation {
            debug_assert!(self.valid);
            let needed = self.align_up(size);
            if needed > self.chunk_capacity {
                return Allocation::default();
            }
            if self.frame_reused || self.cursor + needed > self.chunk_capacity {
                return self.allocate_slow(memory_allocator, scheduler, state_tracker, needed);
            }
            let chunk = self.frame_index * self.max_chunks_per_frame + self.chunk_cursor;
            let offset = self.cursor;
            self.cursor += needed;
            self.frame_ticks[self.frame_index] = scheduler.current_tick();
            Allocation {
                // SAFETY: the cursor stays within the chunk's capacity.
                host: unsafe { self.chunk_hosts[chunk].add(offset as usize) },
                offset,
                chunk: chunk as u32,
                generation: self.generation,
            }
        }

        #[cold]
        #[inline(never)]
        fn allocate_slow(
            &mut self,
            memory_allocator: &MemoryAllocator,
            scheduler: &mut Scheduler,
            state_tracker: &mut StateTracker,
            needed: vk::DeviceSize,
        ) -> Allocation {
            if self.frame_reused {
                self.frame_reused = false;
                scheduler.wait(state_tracker, self.frame_ticks[self.frame_index]);
            }
            if self.cursor + needed > self.chunk_capacity {
                // A full frame takes another chunk rather than submitting: this runs while a draw or
                // dispatch is set up, and a submit here leaves its earlier bindings in the submitted
                // command buffer and frees the buffers stamped for it before it reads them.
                let count = self.frame_chunk_counts[self.frame_index];
                if self.chunk_cursor + 1 < count {
                    self.chunk_cursor += 1;
                } else if count != self.max_chunks_per_frame
                    && self
                        .create_chunk(
                            memory_allocator,
                            self.frame_index * self.max_chunks_per_frame + count,
                        )
                        .unwrap_or(false)
                {
                    self.frame_chunk_counts[self.frame_index] += 1;
                    self.chunk_cursor += 1;
                } else {
                    // Moves on to the next frame's chunks early. Their tick is waited for only once it
                    // was submitted, and the allocation fails (the draw is skipped) when it was not.
                    let next = (self.frame_index + 1) % FRAMES_IN_FLIGHT;
                    if self.frame_ticks[next] >= scheduler.current_tick() {
                        return Allocation::default();
                    }
                    scheduler.wait(state_tracker, self.frame_ticks[next]);
                    self.frame_index = next;
                    self.frame_reused = false;
                    self.chunk_cursor = 0;
                    self.generation += 1;
                }
                self.cursor = 0;
            }
            let chunk = self.frame_index * self.max_chunks_per_frame + self.chunk_cursor;
            let offset = self.cursor;
            self.cursor += needed;
            self.frame_ticks[self.frame_index] = scheduler.current_tick();
            Allocation {
                // SAFETY: the cursor stays within the chunk's capacity.
                host: unsafe { self.chunk_hosts[chunk].add(offset as usize) },
                offset,
                chunk: chunk as u32,
                generation: self.generation,
            }
        }

        #[must_use]
        pub fn binding_info(&self, chunk: u32) -> vk::DescriptorBufferBindingInfoEXT<'static> {
            vk::DescriptorBufferBindingInfoEXT::default()
                .address(self.chunk_addresses[chunk as usize])
                .usage(
                    vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT
                        | vk::BufferUsageFlags::SAMPLER_DESCRIPTOR_BUFFER_EXT,
                )
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct DescriptorAddress {
    pub address: vk::DeviceAddress,
    pub range: vk::DeviceSize,
    pub format: vk::Format,
}

/// One 16-byte draw-table row (`uvec4`) plus the `vk::ImageView` handle (used by depth/color
/// feedback checks; `vk::ImageView::null()` for buffer rows). Exact same 24-byte size as
/// `vk::DescriptorImageInfo`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct BindlessEntry {
    pub row: [u32; 4],
    pub view: vk::ImageView,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub union DescriptorUpdateEntry {
    pub empty: (),
    pub image: vk::DescriptorImageInfo,
    pub buffer: vk::DescriptorBufferInfo,
    pub texel_buffer: vk::BufferView,
    pub address: DescriptorAddress,
    pub bindless: BindlessEntry,
}

/// This should be plenty for the vast majority of cases. Most desktop platforms only
/// provide up to 3 swapchain images.
const FRAMES_IN_FLIGHT: usize = 8;

type Payload = Vec<MaybeUninit<DescriptorUpdateEntry>>;

/// `std::make_unique_for_overwrite<DescriptorUpdateEntry[]>(count)`, none where it throws `std::bad_alloc`
fn allocate_payload(count: usize) -> Option<Payload> {
    let mut payload = Payload::new();
    payload.try_reserve_exact(count).ok()?;
    payload.resize_with(count, MaybeUninit::uninit);
    Some(payload)
}

pub struct UpdateDescriptorQueue {
    frame_payload_size: usize,
    maximum_frame_payload_size: usize,
    supports_descriptor_buffer: bool,
    use_descriptor_buffer: bool,
    use_bindless_bda: bool,
    rejected_texel_buffer: bool,
    frame_index: usize,
    /// The worker reads the entries of a batch while the next ones are added, so these are pointers.
    payload_cursor: *mut DescriptorUpdateEntry,
    payload_start: *mut DescriptorUpdateEntry,
    upload_start: *mut DescriptorUpdateEntry,
    texel_stamps: TexelViewStamps,
    payload: Payload,
    growth_disabled: bool,
    fallback_reported: bool,
}

// SAFETY: the pointers are into the payload beside them.
unsafe impl Send for UpdateDescriptorQueue {}

impl UpdateDescriptorQueue {
    pub const GUEST_FRAME_PAYLOAD_SIZE: usize = 0x80000;
    pub const COMPUTE_FRAME_PAYLOAD_SIZE: usize = 0x20000;

    /// `supports_descriptor_buffer` is false by default in C++.
    #[must_use]
    pub fn new(
        _device: &Arc<Device>,
        frame_payload_size: usize,
        supports_descriptor_buffer: bool,
    ) -> Self {
        let mut payload = allocate_payload(frame_payload_size * FRAMES_IN_FLIGHT)
            .expect("memory for the descriptor payload");
        let start = payload.as_mut_ptr().cast();
        Self {
            frame_payload_size,
            maximum_frame_payload_size: frame_payload_size * 4,
            supports_descriptor_buffer,
            use_descriptor_buffer: false,
            use_bindless_bda: false,
            rejected_texel_buffer: false,
            frame_index: 0,
            payload_cursor: start,
            payload_start: start,
            upload_start: std::ptr::null_mut(),
            texel_stamps: TexelViewStamps::default(),
            payload,
            growth_disabled: false,
            fallback_reported: false,
        }
    }

    /// Standalone capture-only descriptor queue for `GPUBack::ConfigureBack` (never touches
    /// `Scheduler`, resets to offset 0 on each `begin_capture`).
    #[must_use]
    pub fn new_capture(device: &Arc<Device>) -> Self {
        Self::new(device, 0x4000, device.is_ext_descriptor_buffer_supported())
    }

    /// Starts capturing a single draw or dispatch's buffer/BDA entries on `GPUBack` without
    /// touching `Scheduler`.
    #[inline]
    pub fn begin_capture(&mut self, use_descriptor_buffer: bool, use_bindless_bda: bool) {
        self.use_descriptor_buffer = self.supports_descriptor_buffer && use_descriptor_buffer;
        self.use_bindless_bda = use_bindless_bda;
        self.rejected_texel_buffer = false;
        self.texel_stamps.clear();
        self.payload_start = self.payload.as_mut_ptr().cast();
        self.payload_cursor = self.payload_start;
        self.upload_start = self.payload_start;
    }

    /// Entries written since the last `begin_capture` (or `acquire`).
    #[inline]
    #[must_use]
    pub fn captured_entries(&self) -> &[DescriptorUpdateEntry] {
        let count = self.update_count();
        if count == 0 || self.upload_start.is_null() {
            return &[];
        }
        // SAFETY: `upload_start..payload_cursor` holds `count` initialized entries.
        unsafe { std::slice::from_raw_parts(self.upload_start, count) }
    }

    /// Reserves one placeholder slot for a deferred uniform bind and returns its index relative to
    /// `upload_start` (`ReserveDeferredEntry`, `vk_update_descriptor.h:165`).
    #[inline]
    #[must_use]
    pub fn reserve_deferred_entry(&mut self) -> u16 {
        let index = self.update_count() as u16;
        self.push(DescriptorUpdateEntry { buffer: vk::DescriptorBufferInfo::default() });
        index
    }

    #[must_use]
    pub const fn uses_descriptor_buffer(&self) -> bool {
        self.use_descriptor_buffer
    }

    #[must_use]
    pub const fn uses_bindless_bda(&self) -> bool {
        self.use_bindless_bda
    }

    /// `payload.get() + frame_index * frame_payload_size`
    fn frame_start(&mut self) -> *mut DescriptorUpdateEntry {
        self.payload[self.frame_index * self.frame_payload_size..].as_mut_ptr().cast()
    }

    pub fn tick_frame(&mut self) {
        self.frame_index += 1;
        if self.frame_index >= FRAMES_IN_FLIGHT {
            self.frame_index = 0;
        }
        self.payload_start = self.frame_start();
        self.payload_cursor = self.payload_start;
    }

    /// `Acquire(scheduler, required_entries)`, without a descriptor buffer as by default in C++
    #[inline]
    pub fn acquire(&mut self, scheduler: &mut Scheduler, required_entries: usize) {
        self.acquire_descriptor_buffer(scheduler, required_entries, false);
    }

    /// Reserve one batch for a BDA + Global Bindless draw or dispatch.
    #[inline]
    pub fn acquire_bindless_bda(&mut self, scheduler: &mut Scheduler, required_entries: usize) {
        self.acquire_inner(scheduler, required_entries, false, true);
    }

    /// Reserve one batch, growing drained host storage when possible, otherwise reusing it safely.
    #[inline]
    pub fn acquire_descriptor_buffer(
        &mut self,
        scheduler: &mut Scheduler,
        required_entries: usize,
        use_descriptor_buffer: bool,
    ) {
        if self.use_bindless_bda {
            scheduler.invalidate_bindless();
        }
        self.acquire_inner(scheduler, required_entries, use_descriptor_buffer, false);
    }

    #[inline]
    fn acquire_inner(
        &mut self,
        scheduler: &mut Scheduler,
        required_entries: usize,
        use_descriptor_buffer: bool,
        use_bindless_bda: bool,
    ) {
        self.use_descriptor_buffer = self.supports_descriptor_buffer && use_descriptor_buffer;
        self.use_bindless_bda = use_bindless_bda;
        self.rejected_texel_buffer = false;
        // A batch that never reaches its record, or one whose stamps a caller keeps, releases them
        // here: the queue is acquired per draw or dispatch.
        self.texel_stamps.clear();
        const DEFAULT_REQUIRED_ENTRIES: usize = 0x400;
        let reserve =
            if required_entries > 0 { required_entries } else { DEFAULT_REQUIRED_ENTRIES };
        // SAFETY: both point into the payload.
        let used = unsafe { self.payload_cursor.offset_from(self.payload_start) } as usize;
        if reserve > self.frame_payload_size || used > self.frame_payload_size - reserve {
            self.grow_or_drain(scheduler, used, reserve);
        }
        self.upload_start = self.payload_cursor;
    }

    #[cold]
    #[inline(never)]
    fn grow_or_drain(&mut self, scheduler: &mut Scheduler, used: usize, reserve: usize) {
        assert!(
            reserve <= self.maximum_frame_payload_size,
            "Descriptor reservation exceeds the bounded staging capacity"
        );
        let old_capacity = self.frame_payload_size;
        let mut result = PayloadGrowthResult::AtLimit;
        if !self.growth_disabled {
            result = grow_descriptor_payload(
                &mut self.payload,
                &mut self.frame_payload_size,
                self.maximum_frame_payload_size,
                FRAMES_IN_FLIGHT,
                (used + reserve).min(self.maximum_frame_payload_size),
                || scheduler.wait_worker(),
                allocate_payload,
            );
        }
        if result == PayloadGrowthResult::Grown {
            log_info!(
                "Descriptor payload grew: {old_capacity} -> {} entries/frame, host storage {} MiB, used={used}, reserve={reserve}",
                self.frame_payload_size,
                self.frame_payload_size * FRAMES_IN_FLIGHT * size_of::<DescriptorUpdateEntry>()
                    / 1_048_576
            );
        } else {
            self.growth_disabled |= result == PayloadGrowthResult::AllocationFailed;
            assert!(reserve <= self.frame_payload_size, "memory for the descriptor payload");
            if !self.fallback_reported {
                log_warning!(
                    "Descriptor payload growth {} at {} entries/frame; using worker drain fallback",
                    if self.growth_disabled { "allocation failed" } else { "limit reached" },
                    self.frame_payload_size
                );
                self.fallback_reported = true;
            }
            scheduler.wait_worker();
        }
        self.payload_start = self.frame_start();
        self.payload_cursor = self.payload_start;
    }

    #[inline(always)]
    #[must_use]
    pub const fn update_data(&self) -> *const DescriptorUpdateEntry {
        self.upload_start
    }

    #[inline(always)]
    #[must_use]
    pub fn update_count(&self) -> usize {
        if self.upload_start.is_null() {
            return 0;
        }
        // SAFETY: both point into the payload.
        unsafe { self.payload_cursor.offset_from(self.upload_start) as usize }
    }

    #[must_use]
    pub const fn has_rejected_texel_buffer(&self) -> bool {
        self.rejected_texel_buffer
    }

    pub fn reject_texel_buffer(&mut self) {
        self.rejected_texel_buffer = true;
        self.add_texel_buffer(vk::BufferView::null());
    }

    pub fn replace_sampled_image(&mut self, entry: usize, image_view: vk::ImageView) {
        assert!(entry < self.update_count());
        // SAFETY: the entry is one of this batch, and the caller says that it added an image there.
        unsafe { (*self.upload_start.add(entry)).image.image_view = image_view };
    }

    pub fn replace_bindless_sampled_image(
        &mut self,
        entry: usize,
        slot: u32,
        image_view: vk::ImageView,
    ) {
        assert!(entry < self.update_count());
        // SAFETY: the entry is one of this batch in bindless mode.
        unsafe {
            let item = &mut (*self.upload_start.add(entry)).bindless;
            item.row[0] = slot;
            item.view = image_view;
        }
    }

    pub fn add_bindless_row(&mut self, row: [u32; 4], view: vk::ImageView) {
        self.push(DescriptorUpdateEntry { bindless: BindlessEntry { row, view } });
    }

    /// `*(payload_cursor++) = entry`
    #[inline(always)]
    fn push(&mut self, entry: DescriptorUpdateEntry) {
        // SAFETY: `acquire` reserved the entries of the batch.
        unsafe {
            debug_assert!(
                self.payload_cursor.cast_const().cast() < self.payload.as_ptr_range().end
            );
            self.payload_cursor.write(entry);
            self.payload_cursor = self.payload_cursor.add(1);
        }
    }

    #[inline(always)]
    pub fn add_sampled_image(&mut self, image_view: vk::ImageView, sampler: vk::Sampler) {
        self.push(DescriptorUpdateEntry {
            image: vk::DescriptorImageInfo {
                sampler,
                image_view,
                image_layout: vk::ImageLayout::GENERAL,
            },
        });
    }

    #[inline(always)]
    pub fn add_image(&mut self, image_view: vk::ImageView) {
        self.add_sampled_image(image_view, vk::Sampler::null());
    }

    #[inline(always)]
    pub fn add_buffer(&mut self, buffer: vk::Buffer, offset: vk::DeviceSize, size: vk::DeviceSize) {
        self.push(DescriptorUpdateEntry {
            buffer: vk::DescriptorBufferInfo { buffer, offset, range: size },
        });
    }

    #[inline]
    pub fn add_buffer_address(
        &mut self,
        buffer: vk::Buffer,
        base_address: vk::DeviceAddress,
        offset: vk::DeviceSize,
        size: vk::DeviceSize,
    ) {
        if self.use_bindless_bda {
            let row = if base_address == 0 || size == vk::WHOLE_SIZE {
                // Sentinel row[3] == 1 instructs row packing to substitute null_buffer_address with size 0.
                [0, 0, 0, 1]
            } else {
                let address = base_address + offset;
                let range = size.min(u64::from(u32::MAX)) as u32;
                [address as u32, (address >> 32) as u32, range, 0]
            };
            self.add_bindless_row(row, vk::ImageView::null());
            return;
        }
        if !self.use_descriptor_buffer {
            self.add_buffer(buffer, offset, size);
            return;
        }
        self.push_address(base_address, offset, size, vk::Format::UNDEFINED);
    }

    fn push_address(
        &mut self,
        base_address: vk::DeviceAddress,
        offset: vk::DeviceSize,
        size: vk::DeviceSize,
        format: vk::Format,
    ) {
        let (address, range) =
            if base_address == 0 { (0, vk::WHOLE_SIZE) } else { (base_address + offset, size) };
        self.push(DescriptorUpdateEntry { address: DescriptorAddress { address, range, format } });
    }

    pub fn add_texel_buffer(&mut self, texel_buffer: vk::BufferView) {
        self.push(DescriptorUpdateEntry { texel_buffer });
    }

    /// Adds a texel buffer view with its stamp, so the draw refreshes it where its binding is
    /// recorded: a tick can complete between the bind and the record, and the stamp taken at the
    /// bind would then read as finished while the draw still reads the view. The stamp is held, so
    /// a sweep that drops its cache entry in between leaves nothing dangling.
    pub fn add_texel_buffer_stamp(
        &mut self,
        texel_buffer: vk::BufferView,
        stamp: Arc<TexelViewStamp>,
    ) {
        self.add_texel_buffer(texel_buffer);
        self.texel_stamps.add(Some(stamp));
    }

    /// Stamps the texel buffer views this draw binds with the tick it records in, and forgets them.
    pub fn restamp_texel_views(&mut self, stamp: u64) {
        self.texel_stamps.restamp(stamp);
    }

    /// Entries an earlier draw added (delta draws).
    #[inline]
    pub fn add_entries(&mut self, entries: &[DescriptorUpdateEntry]) {
        // SAFETY: `acquire` reserved the entries of the batch, and `entries` are not in the free part of the payload.
        unsafe {
            debug_assert!(
                self.payload_cursor.add(entries.len()).cast_const().cast()
                    <= self.payload.as_ptr_range().end
            );
            std::ptr::copy_nonoverlapping(entries.as_ptr(), self.payload_cursor, entries.len());
            self.payload_cursor = self.payload_cursor.add(entries.len());
        }
    }

    pub fn add_texel_buffer_address(
        &mut self,
        texel_buffer: vk::BufferView,
        base_address: vk::DeviceAddress,
        offset: vk::DeviceSize,
        size: vk::DeviceSize,
        format: vk::Format,
    ) {
        if !self.use_descriptor_buffer {
            self.add_texel_buffer(texel_buffer);
            return;
        }
        self.push_address(base_address, offset, size, format);
    }
}

// TODO: should these be separate classes instead?
pub type GuestDescriptorQueue = UpdateDescriptorQueue;
pub type ComputePassDescriptorQueue = UpdateDescriptorQueue;
