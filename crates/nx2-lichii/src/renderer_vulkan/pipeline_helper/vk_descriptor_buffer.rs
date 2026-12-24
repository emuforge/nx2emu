//! What a pipeline's constructor and its recorded commands need of `vk_descriptor_buffer` beside the ring, which
//! `vk_update_descriptor` has.
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

use ash::vk;

pub use crate::renderer_vulkan::vk_update_descriptor::vk_descriptor_buffer::{
    Allocation, DescriptorBufferRing,
};
use crate::vulkan_common::vulkan_device::Device;

const TILER_FRAME_SIZE: vk::DeviceSize = 2 * 1024 * 1024;
const DESKTOP_FRAME_SIZE: vk::DeviceSize = 4 * 1024 * 1024;

/// What a pipeline's constructor asks of the ring. It never changes, so a worker that makes pipelines has a copy where C++
/// refers to the ring.
#[derive(Clone, Copy, Debug)]
pub struct DescriptorBufferLimits {
    alignment: vk::DeviceSize,
    chunk_capacity: vk::DeviceSize,
    valid: bool,
}

impl DescriptorBufferLimits {
    /// The sizes as the ring's constructor finds them
    #[must_use]
    pub fn new(device: &Device, ring: &DescriptorBufferRing) -> Self {
        if !ring.is_valid() {
            return Self { alignment: 1, chunk_capacity: 0, valid: false };
        }
        let props = device.descriptor_buffer_properties();
        let alignment = props.descriptor_buffer_offset_alignment.max(1);
        let max_bound = props
            .max_sampler_descriptor_buffer_range
            .min(props.max_resource_descriptor_buffer_range)
            .min(props.sampler_descriptor_buffer_address_space_size)
            .min(props.resource_descriptor_buffer_address_space_size)
            .min(props.descriptor_buffer_address_space_size);
        let frame_size = if device.is_tiler() { TILER_FRAME_SIZE } else { DESKTOP_FRAME_SIZE };
        let chunk_size = frame_size.min(max_bound) / alignment * alignment;
        Self { alignment, chunk_capacity: chunk_size - alignment, valid: true }
    }

    #[must_use]
    pub const fn can_allocate(&self, size: vk::DeviceSize) -> bool {
        size.next_multiple_of(self.alignment) <= self.chunk_capacity
    }

    #[must_use]
    pub const fn is_valid(&self) -> bool {
        self.valid
    }
}

/// `VkDescriptorBufferBindingInfoEXT` for a recorded command. It has a null `pNext`.
#[derive(Clone, Copy)]
pub struct BindingInfo(pub vk::DescriptorBufferBindingInfoEXT<'static>);
// SAFETY: the structure points to nothing.
unsafe impl Send for BindingInfo {}
// SAFETY: as above.
unsafe impl Sync for BindingInfo {}
