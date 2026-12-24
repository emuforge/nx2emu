//! `video_core/renderer_vulkan/vk_descriptor_buffer` (.h and .cpp) of Lichii.
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

use std::sync::Arc;

use ash::vk;

use crate::common::alignment::{align_down, align_up};
use crate::renderer_vulkan::vk_scheduler::Scheduler;
use crate::renderer_vulkan::vk_state_tracker::StateTracker;
use crate::shader_environment::log::log_debug;
use crate::vulkan_common::vulkan_device::Device;
use crate::vulkan_common::vulkan_memory_allocator::{MemoryAllocator, MemoryUsage};
use crate::vulkan_common::vulkan_wrapper::{self as vkw, VkResult};

const FRAMES_IN_FLIGHT: usize = 8;
const TILER_FRAME_SIZE: vk::DeviceSize = 2 * 1024 * 1024;
const DESKTOP_FRAME_SIZE: vk::DeviceSize = 4 * 1024 * 1024;
/// How many times its initial size a frame may grow to before it moves to the next frame
const MAX_FRAME_GROWTH: usize = 4;

/// `DescriptorBufferRing::Allocation`: a null `host` when there was no room.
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

/// What a pipeline's constructor asks of the ring. It never changes, so a worker that makes pipelines has a copy.
#[derive(Clone, Copy, Debug)]
pub struct DescriptorBufferLimits {
    alignment: vk::DeviceSize,
    chunk_capacity: vk::DeviceSize,
    valid: bool,
}

impl DescriptorBufferLimits {
    #[must_use]
    pub const fn can_allocate(&self, size: vk::DeviceSize) -> bool {
        size.next_multiple_of(self.alignment) <= self.chunk_capacity
    }

    #[must_use]
    pub const fn is_valid(&self) -> bool {
        self.valid
    }
}

pub struct DescriptorBufferRing {
    device: Arc<Device>,
    memory_allocator: Arc<MemoryAllocator>,
    /// MAX_FRAME_GROWTH times the initial chunks per frame, sized once
    chunks: Vec<vkw::Buffer>,
    chunk_addresses: Vec<vk::DeviceAddress>,
    chunk_hosts: Vec<*mut u8>,
    limits: DescriptorBufferLimits,
    chunk_size: vk::DeviceSize,
    max_chunks_per_frame: usize,
    frame_chunk_counts: [usize; FRAMES_IN_FLIGHT],
    frame_index: usize,
    chunk_cursor: usize,
    cursor: vk::DeviceSize,
    generation: u64,
    frame_ticks: [u64; FRAMES_IN_FLIGHT],
    frame_reused: bool,
}
// SAFETY: the pointers are into the ring's own mapped buffers, which move with it.
unsafe impl Send for DescriptorBufferRing {}

impl DescriptorBufferRing {
    #[must_use]
    pub fn new(device: &Arc<Device>, memory_allocator: &Arc<MemoryAllocator>) -> Self {
        let mut this = Self {
            device: Arc::clone(device),
            memory_allocator: Arc::clone(memory_allocator),
            chunks: Vec::new(),
            chunk_addresses: Vec::new(),
            chunk_hosts: Vec::new(),
            limits: DescriptorBufferLimits { alignment: 1, chunk_capacity: 0, valid: false },
            chunk_size: 0,
            max_chunks_per_frame: 0,
            frame_chunk_counts: [0; FRAMES_IN_FLIGHT],
            frame_index: 0,
            chunk_cursor: 0,
            cursor: 0,
            generation: 1,
            frame_ticks: [0; FRAMES_IN_FLIGHT],
            frame_reused: false,
        };
        if !device.is_ext_descriptor_buffer_supported()
            || !device.is_buffer_device_address_supported()
        {
            return this;
        }
        let props = device.descriptor_buffer_properties();
        let alignment = props.descriptor_buffer_offset_alignment.max(1);
        this.limits.alignment = alignment;

        let max_bound = props
            .max_sampler_descriptor_buffer_range
            .min(props.max_resource_descriptor_buffer_range)
            .min(props.sampler_descriptor_buffer_address_space_size)
            .min(props.resource_descriptor_buffer_address_space_size)
            .min(props.descriptor_buffer_address_space_size);
        let frame_size = if device.is_tiler() { TILER_FRAME_SIZE } else { DESKTOP_FRAME_SIZE };
        this.chunk_size = align_down(frame_size.min(max_bound), alignment as usize);
        if this.chunk_size <= alignment {
            log_debug!("Descriptor buffer binding limit of {max_bound} is unusable, disabling");
            return this;
        }
        this.limits.chunk_capacity = this.chunk_size - alignment;
        let chunks_per_frame = (frame_size / this.chunk_size) as usize;
        this.max_chunks_per_frame = chunks_per_frame * MAX_FRAME_GROWTH;

        let total_chunks = this.max_chunks_per_frame * FRAMES_IN_FLIGHT;
        this.chunks.resize_with(total_chunks, Default::default);
        this.chunk_addresses.resize(total_chunks, 0);
        this.chunk_hosts.resize(total_chunks, std::ptr::null_mut());
        for frame in 0..FRAMES_IN_FLIGHT {
            for chunk in 0..chunks_per_frame {
                let created = this.create_chunk(frame * this.max_chunks_per_frame + chunk);
                // C++ lets the exception of a failed allocation end the renderer.
                if !created.expect("vkCreateBuffer of the descriptor buffer") {
                    this.chunks.clear();
                    return this;
                }
            }
        }
        this.frame_chunk_counts.fill(chunks_per_frame);
        this.limits.valid = true;
        this
    }

    #[must_use]
    pub const fn limits(&self) -> DescriptorBufferLimits {
        self.limits
    }

    #[must_use]
    pub const fn current_generation(&self) -> u64 {
        self.generation
    }

    #[must_use]
    pub const fn can_allocate(&self, size: vk::DeviceSize) -> bool {
        self.limits.can_allocate(size)
    }

    #[must_use]
    pub const fn is_valid(&self) -> bool {
        self.limits.valid
    }

    fn create_chunk(&mut self, index: usize) -> VkResult<bool> {
        let buffer_ci = vk::BufferCreateInfo::default()
            .size(self.chunk_size)
            .usage(
                vk::BufferUsageFlags::RESOURCE_DESCRIPTOR_BUFFER_EXT
                    | vk::BufferUsageFlags::SAMPLER_DESCRIPTOR_BUFFER_EXT
                    | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
            )
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buffer = self.memory_allocator.create_buffer(&buffer_ci, MemoryUsage::Upload)?;
        if !buffer.is_host_visible() {
            log_debug!("Descriptor buffer is not host visible");
            return Ok(false);
        }
        if !buffer.is_host_coherent() {
            log_debug!("Descriptor buffer is not host coherent");
            return Ok(false);
        }
        if self.device.names_objects() {
            buffer.set_object_name_ext("Descriptor buffer");
        }
        let raw_address = self.device.get_logical().get_buffer_device_address(*buffer);
        let address = align_up(raw_address, self.limits.alignment as usize);
        self.chunk_addresses[index] = address;
        // SAFETY: a chunk has `alignment` bytes more than are given out.
        self.chunk_hosts[index] =
            unsafe { buffer.mapped_ptr().add((address - raw_address) as usize) };
        self.chunks[index] = buffer;
        Ok(true)
    }

    pub fn tick_frame(&mut self) {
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
        self.limits.valid
            && self.frame_ticks[(self.frame_index + 1) % FRAMES_IN_FLIGHT]
                >= scheduler.current_tick()
    }

    pub fn touch_frame(&mut self, scheduler: &Scheduler) {
        self.frame_ticks[self.frame_index] = scheduler.current_tick();
    }

    pub fn allocate(
        &mut self,
        scheduler: &mut Scheduler,
        state_tracker: &mut StateTracker,
        size: vk::DeviceSize,
    ) -> Allocation {
        debug_assert!(self.limits.valid);
        let chunk_capacity = self.limits.chunk_capacity;
        if !self.can_allocate(size) {
            log_debug!("Descriptor set of {size} bytes exceeds chunk capacity {chunk_capacity}");
            return Allocation::default();
        }
        let needed = align_up(size, self.limits.alignment as usize);
        if self.frame_reused {
            self.frame_reused = false;
            scheduler.wait(state_tracker, self.frame_ticks[self.frame_index]);
        }
        if self.cursor + needed > chunk_capacity {
            // A full frame takes another chunk rather than submitting: this runs while a draw or
            // dispatch is set up, and a submit here leaves its earlier bindings in the submitted
            // command buffer and frees the buffers stamped for it before it reads them.
            let count = self.frame_chunk_counts[self.frame_index];
            if self.chunk_cursor + 1 < count {
                self.chunk_cursor += 1;
            } else if count != self.max_chunks_per_frame
                && self
                    .create_chunk(self.frame_index * self.max_chunks_per_frame + count)
                    .unwrap_or(false)
            {
                self.frame_chunk_counts[self.frame_index] += 1;
                self.chunk_cursor += 1;
                log_debug!(
                    "Descriptor buffer frame {} grew to {} chunks",
                    self.frame_index,
                    count + 1
                );
            } else {
                // Moves on to the next frame's chunks early. Their tick is waited for only once it
                // was submitted, and the allocation fails (the draw is skipped) when it was not.
                let next = (self.frame_index + 1) % FRAMES_IN_FLIGHT;
                if self.frame_ticks[next] >= scheduler.current_tick() {
                    log_debug!("Descriptor buffer exhausted within one command buffer");
                    return Allocation::default();
                }
                log_debug!("Descriptor buffer frame exhausted, moving to the next");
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
            // SAFETY: the range lies in the chunk, as compared above.
            host: unsafe { self.chunk_hosts[chunk].add(offset as usize) },
            offset,
            chunk: chunk as u32,
            generation: self.generation,
        }
    }

    /// Taken before a bind is recorded, where C++ asks on the worker thread.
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

/// [`vk::DescriptorBufferBindingInfoEXT`] for a recorded command
#[derive(Clone, Copy)]
pub struct BindingInfo(pub vk::DescriptorBufferBindingInfoEXT<'static>);
// SAFETY: its `p_next` is null.
unsafe impl Send for BindingInfo {}
