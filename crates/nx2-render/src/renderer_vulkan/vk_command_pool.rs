//! `video_core/renderer_vulkan/vk_command_pool` (.h and.cpp) (upstream reference).
//!
//! SPDX-License-Identifier: GPL-2.0-or-later

use std::sync::Arc;

use ash::vk;

use crate::renderer_vulkan::vk_master_semaphore::MasterSemaphore;
use crate::renderer_vulkan::vk_resource_pool::ResourcePool;
use crate::vulkan_common::vulkan_device::Device;
use crate::vulkan_common::vulkan_wrapper as vkw;

const COMMAND_BUFFER_POOL_SIZE: usize = 4;

struct Pool {
    handle: vkw::CommandPool,
    cmdbufs: Vec<vk::CommandBuffer>,
}

pub struct CommandPool {
    resource_pool: ResourcePool,
    device: Arc<Device>,
    pools: Vec<Pool>,
}

impl CommandPool {
    #[must_use]
    pub fn new(device: &Arc<Device>) -> Self {
        Self {
            resource_pool: ResourcePool::new(COMMAND_BUFFER_POOL_SIZE),
            device: Arc::clone(device),
            pools: Vec::new(),
        }
    }

    fn allocate(device: &Device, pools: &mut Vec<Pool>, _begin: usize, _end: usize) {
        // Command buffers are going to be committed, recorded, executed every single usage cycle.
        // They are also going to be reset when committed.
        let handle = device
            .get_logical()
            .create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .flags(
                        vk::CommandPoolCreateFlags::TRANSIENT
                            | vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER,
                    )
                    .queue_family_index(device.get_graphics_family()),
            )
            .expect("vkCreateCommandPool");
        let cmdbufs = handle
            .allocate(COMMAND_BUFFER_POOL_SIZE, vk::CommandBufferLevel::PRIMARY)
            .expect("vkAllocateCommandBuffers")
            .expect("vkAllocateCommandBuffers: the pool is out of memory");
        pools.push(Pool { handle, cmdbufs });
    }

    pub fn commit(&mut self, master_semaphore: &MasterSemaphore) -> vk::CommandBuffer {
        let Self { resource_pool, device, pools } = self;
        let index = resource_pool.commit_resource(master_semaphore, |begin, end| {
            Self::allocate(device, pools, begin, end);
        });
        let pool_index = index / COMMAND_BUFFER_POOL_SIZE;
        let sub_index = index % COMMAND_BUFFER_POOL_SIZE;
        self.pools[pool_index].cmdbufs[sub_index]
    }
}
