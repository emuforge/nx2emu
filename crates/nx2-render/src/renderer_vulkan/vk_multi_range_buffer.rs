//! `video_core/renderer_vulkan/vk_multi_range_buffer` (.h,.cpp) (upstream reference).
//!
//! SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::sync::Arc;

use ash::vk;

use crate::renderer_vulkan::FastHashMap;
use crate::renderer_vulkan::vk_scheduler::Scheduler;
use crate::vulkan_common::vulkan_device::Device;
use crate::vulkan_common::vulkan_memory_allocator::{MemoryAllocator, MemoryUsage};
use crate::vulkan_common::vulkan_wrapper as vkw;

/// `vk::Handle<VkBuffer>`: a buffer without memory of its own.
#[derive(Default)]
pub struct SparseBuffer {
    handle: vk::Buffer,
    device: Option<Arc<Device>>,
}

impl SparseBuffer {
    fn new(handle: vk::Buffer, device: Arc<Device>) -> Self {
        Self { handle, device: Some(device) }
    }

    fn is_some(&self) -> bool {
        self.handle != vk::Buffer::null()
    }
}

impl Drop for SparseBuffer {
    fn drop(&mut self) {
        if let Some(device) = &self.device
            && self.is_some()
        {
            // SAFETY: this is the only owner, and it is kept until the GPU is done with it.
            unsafe { device.get_logical().dispatch().device.destroy_buffer(self.handle, None) };
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct MultiRangeSource {
    pub handle: vk::Buffer,
    pub memory: vk::DeviceMemory,
    pub memory_offset: vk::DeviceSize,
    pub offset: vk::DeviceSize,
    pub size: vk::DeviceSize,
    pub write_tick: u64,
    pub memory_type: u32,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct MultiRangeRef {
    pub handle: vk::Buffer,
    pub address: vk::DeviceAddress,
    pub size: vk::DeviceSize,
    pub sparse: bool,
    pub needs_gather: bool,
}

#[derive(Default)]
struct Retired {
    handle: SparseBuffer,
    gathered: vkw::Buffer,
    tick: Option<u64>,
    sparse_sources: Vec<MultiRangeSource>,
}

struct Entry {
    gathered: vkw::Buffer,
    sparse_handle: SparseBuffer,
    sources: Vec<MultiRangeSource>,
    address: vk::DeviceAddress,
    size: vk::DeviceSize,
    content: u64,
    last_used: u64,
    dirty: bool,
}

pub struct MultiRangeBufferCache {
    pub block_size: vk::DeviceSize,
    pub use_sparse: bool,
    entries: FastHashMap<u64, Entry>,
    retired: Vec<Retired>,
    sparse_memory_type_bits: u32,
    sparse_usage: vk::BufferUsageFlags,
    frame: u64,
}

impl MultiRangeBufferCache {
    pub const DEFAULT_BLOCK_SIZE: vk::DeviceSize = 64 * 1024;
    pub const MAX_RETIRED: usize = 256;
    pub const MAX_UNUSED_FRAMES: u64 = 60;

    #[must_use]
    pub fn new(device: &Arc<Device>) -> Self {
        let mut sparse_usage = vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::STORAGE_BUFFER;
        if device.is_buffer_device_address_supported() {
            sparse_usage |= vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        }
        let mut cache = Self {
            block_size: Self::DEFAULT_BLOCK_SIZE,
            use_sparse: false,
            entries: FastHashMap::default(),
            retired: Vec::with_capacity(Self::MAX_RETIRED),
            sparse_memory_type_bits: 0,
            sparse_usage,
            frame: 0,
        };
        if !device.is_sparse_binding_supported() {
            return cache;
        }
        let mut memory_type_bits = 0;
        let queried = cache.query_block_size(device, &mut memory_type_bits);
        if queried == 0 || memory_type_bits == 0 {
            return cache;
        }
        cache.block_size = queried;
        cache.sparse_memory_type_bits = memory_type_bits;
        cache.use_sparse = true;
        cache
    }

    fn sparse_buffer_ci(&self, size: vk::DeviceSize) -> vk::BufferCreateInfo<'static> {
        vk::BufferCreateInfo::default()
            .flags(vk::BufferCreateFlags::SPARSE_BINDING | vk::BufferCreateFlags::SPARSE_ALIASED)
            .size(size)
            .usage(self.sparse_usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
    }

    fn query_block_size(&self, device: &Arc<Device>, memory_type_bits: &mut u32) -> vk::DeviceSize {
        let dld = &device.get_logical().dispatch().device;
        let probe_ci = self.sparse_buffer_ci(Self::DEFAULT_BLOCK_SIZE);
        // SAFETY: the create info is whole, and the device binds sparse memory.
        let Ok(probe) = (unsafe { dld.create_buffer(&probe_ci, None) }) else {
            return 0;
        };
        let owned = SparseBuffer::new(probe, Arc::clone(device));
        let reqs_info = vk::BufferMemoryRequirementsInfo2::default().buffer(owned.handle);
        let mut reqs2 = vk::MemoryRequirements2::default();
        // SAFETY: the buffer was just made.
        unsafe { dld.get_buffer_memory_requirements2(&reqs_info, &mut reqs2) };
        *memory_type_bits = reqs2.memory_requirements.memory_type_bits;
        reqs2.memory_requirements.alignment
    }

    fn hash_content(sources: &[MultiRangeSource]) -> u64 {
        let mut hash = 0xcbf2_9ce4_8422_2325_u64;
        for source in sources {
            hash ^= source.write_tick;
            hash = hash.wrapping_mul(0x0100_0000_01b3);
        }
        hash
    }

    fn can_bind_sparse(&self, sources: &[MultiRangeSource]) -> bool {
        let block = self.block_size;
        let bits = self.sparse_memory_type_bits;
        self.use_sparse
            && !sources.iter().any(|e| {
                let memory_offset = e.memory_offset + e.offset;
                e.memory == vk::DeviceMemory::null()
                    || e.memory_type >= 32
                    || ((bits >> e.memory_type) & 1) == 0
                    || (memory_offset % block) != 0
                    || (e.size % block) != 0
            })
    }

    fn create_sparse(
        &self,
        device: &Arc<Device>,
        scheduler: &mut Scheduler,
        sources: &[MultiRangeSource],
        total: vk::DeviceSize,
    ) -> SparseBuffer {
        let buffer_ci = self.sparse_buffer_ci(total);
        // SAFETY: the create info is whole, and the device binds sparse memory.
        let Ok(raw) =
            (unsafe { device.get_logical().dispatch().device.create_buffer(&buffer_ci, None) })
        else {
            return SparseBuffer::default();
        };
        let handle = SparseBuffer::new(raw, Arc::clone(device));
        let mut binds = Vec::with_capacity(sources.len());
        let mut resource_offset = 0;
        for source in sources {
            binds.push(
                vk::SparseMemoryBind::default()
                    .resource_offset(resource_offset)
                    .size(source.size)
                    .memory(source.memory)
                    .memory_offset(source.memory_offset + source.offset),
            );
            resource_offset += source.size;
        }
        let buffer_bind = [vk::SparseBufferMemoryBindInfo::default().buffer(raw).binds(&binds)];
        let bind_info = vk::BindSparseInfo::default().buffer_binds(&buffer_bind);
        let fence = device
            .get_logical()
            .create_fence(&vk::FenceCreateInfo::default())
            .expect("vkCreateFence");
        let bind_result = {
            let _lock = scheduler.submit_mutex.lock().expect("the submit mutex");
            device.get_graphics_queue().bind_sparse(&[bind_info], *fence)
        };
        if bind_result != vk::Result::SUCCESS {
            return SparseBuffer::default();
        }
        let _ = fence.wait(u64::MAX);
        handle
    }

    fn retire_entry(&mut self, scheduler: Option<&Scheduler>, entry: Entry) {
        if !entry.sparse_handle.is_some() && !entry.gathered.is_some() {
            return;
        }
        // Grows past MAX_RETIRED instead of waiting for the oldest: this runs while a draw binds
        // its buffers, and a wait on the current tick submits it, leaving the draw's earlier
        // bindings in the submitted command buffer and its stamped buffers free before the draw
        // reads them.
        let sparse = entry.sparse_handle.is_some();
        self.retired.push(Retired {
            handle: entry.sparse_handle,
            gathered: entry.gathered,
            tick: match scheduler {
                Some(scheduler) if !sparse && !scheduler.render_recorders_enabled() => {
                    Some(scheduler.current_tick())
                }
                _ => None,
            },
            sparse_sources: if sparse { entry.sources } else { Vec::new() },
        });
    }

    fn drain_retired(&mut self, completed_tick: u64) {
        let mut index = 0;
        while index < self.retired.len() {
            if self.retired[index].tick.is_some_and(|tick| tick <= completed_tick) {
                self.retired.swap_remove(index);
            } else {
                index += 1;
            }
        }
    }

    /// Stamp retirements only after the current draw has recorded. The caller uses the same
    /// completion snapshot for sources.
    pub fn tick_frame(&mut self, scheduler: &Scheduler, tick: u64, completed_tick: u64) {
        self.frame += 1;
        let unused: Vec<u64> = self
            .entries
            .iter()
            .filter(|(_, entry)| self.frame - entry.last_used > Self::MAX_UNUSED_FRAMES)
            .map(|(key, _)| *key)
            .collect();
        for key in unused {
            if let Some(entry) = self.entries.remove(&key) {
                self.retire_entry(Some(scheduler), entry);
            }
        }
        for entry in &mut self.retired {
            entry.tick.get_or_insert(tick);
        }
        self.drain_retired(completed_tick);
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.retired.clear();
    }

    #[must_use]
    pub fn get(
        &mut self,
        device: &Arc<Device>,
        mut scheduler: Option<&mut Scheduler>,
        completed_tick: u64,
        memory_allocator: &MemoryAllocator,
        key: u64,
        sources: &[MultiRangeSource],
        total: vk::DeviceSize,
    ) -> MultiRangeRef {
        if sources.is_empty() || total == 0 {
            return MultiRangeRef::default();
        }
        if !self.retired.is_empty() {
            self.drain_retired(completed_tick);
        }
        let content = Self::hash_content(sources);
        let same_binding = |(a, b): (&MultiRangeSource, &MultiRangeSource)| {
            a.handle == b.handle
                && a.memory == b.memory
                && a.memory_offset == b.memory_offset
                && a.offset == b.offset
                && a.size == b.size
        };
        if let Some(entry) = self.entries.get_mut(&key)
            && entry.size == total
            && entry.sources.len() == sources.len()
            && entry.sources.iter().zip(sources).all(same_binding)
        {
            entry.last_used = self.frame;
            if entry.content != content {
                entry.content = content;
                entry.dirty = true;
            }
            let sparse = entry.sparse_handle.is_some();
            return MultiRangeRef {
                handle: if sparse { entry.sparse_handle.handle } else { *entry.gathered },
                address: entry.address,
                size: entry.size,
                sparse,
                needs_gather: !sparse && entry.dirty,
            };
        }
        if let Some(entry) = self.entries.remove(&key) {
            self.retire_entry(scheduler.as_deref(), entry);
        }

        let mut entry = Entry {
            gathered: vkw::Buffer::default(),
            sparse_handle: SparseBuffer::default(),
            sources: sources.to_vec(),
            address: 0,
            size: total,
            content,
            last_used: self.frame,
            dirty: true,
        };
        if let Some(scheduler) = scheduler.as_deref_mut()
            && self.can_bind_sparse(sources)
        {
            entry.sparse_handle = self.create_sparse(device, scheduler, sources, total);
        }
        let sparse = entry.sparse_handle.is_some();
        if !sparse {
            let mut flags = vk::BufferUsageFlags::TRANSFER_SRC
                | vk::BufferUsageFlags::TRANSFER_DST
                | vk::BufferUsageFlags::STORAGE_BUFFER;
            if device.is_buffer_device_address_supported() {
                flags |= vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
            }
            let gather_ci = vk::BufferCreateInfo::default()
                .size(total)
                .usage(flags)
                .sharing_mode(vk::SharingMode::EXCLUSIVE);
            entry.gathered = memory_allocator
                .create_buffer(&gather_ci, MemoryUsage::DeviceLocal)
                .expect("vkCreateBuffer");
            entry.dirty = true;
        }
        let handle = if sparse { entry.sparse_handle.handle } else { *entry.gathered };
        if device.is_buffer_device_address_supported() {
            entry.address = device.get_logical().get_buffer_device_address(handle);
        }

        let reference = MultiRangeRef {
            handle,
            address: entry.address,
            size: entry.size,
            sparse,
            needs_gather: !sparse,
        };
        self.entries.insert(key, entry);
        reference
    }

    pub fn mark_gathered(&mut self, key: u64) {
        if let Some(entry) = self.entries.get_mut(&key) {
            entry.dirty = false;
        }
    }

    #[must_use]
    pub fn drop_owner(&mut self, scheduler: &Scheduler, owner: vk::Buffer) -> bool {
        if owner == vk::Buffer::null() {
            return false;
        }
        let owns =
            |sources: &[MultiRangeSource]| sources.iter().any(|source| source.handle == owner);
        let mut has_sparse_alias = false;
        let owned: Vec<u64> = self
            .entries
            .iter()
            .filter(|(_, entry)| owns(&entry.sources))
            .map(|(key, _)| *key)
            .collect();
        for key in owned {
            if let Some(entry) = self.entries.remove(&key) {
                has_sparse_alias |= entry.sparse_handle.is_some();
                self.retire_entry(Some(scheduler), entry);
            }
        }
        self.drain_retired(scheduler.known_gpu_tick());
        if has_sparse_alias {
            return true;
        }
        self.retired.iter().any(|entry| owns(&entry.sparse_sources))
    }

    pub fn invalidate(&mut self, key: u64) {
        if let Some(entry) = self.entries.get_mut(&key) {
            entry.dirty = true;
        }
    }
}
