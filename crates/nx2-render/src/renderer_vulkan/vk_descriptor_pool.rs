//! `video_core/renderer_vulkan/vk_descriptor_pool` (.h and.cpp) (upstream reference).
//!
//! SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
//! SPDX-License-Identifier: GPL-3.0-or-later
//! SPDX-License-Identifier: GPL-2.0-or-later

use std::any::Any;
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, MutexGuard, RwLock};

use ash::vk;

use crate::renderer_vulkan::vk_master_semaphore::MasterSemaphore;
use crate::renderer_vulkan::vk_resource_pool::ResourcePool;
use crate::renderer_vulkan::vk_scheduler::Scheduler;
use crate::shader_environment::shader_info::{Info, num_descriptors};
use crate::vulkan_common::vulkan_device::Device;
use crate::vulkan_common::vulkan_wrapper::{self as vkw, VkResult};

/// Prefer small grow rates to avoid saturating the descriptor pool with barely used pipelines
const SETS_GROW_RATE: usize = 16;
const SCORE_THRESHOLD: i32 = 3;

struct DescriptorBank {
    info: DescriptorBankInfo,
    pools: Vec<vkw::DescriptorPool>,
}

impl DescriptorBank {
    /// `bank->pools.back()`
    fn back(&self) -> &vkw::DescriptorPool {
        self.pools.last().expect("a bank has a pool from the start")
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DescriptorBankInfo {
    /// Number of uniform buffer descriptors
    pub uniform_buffers: u32,
    /// Number of storage buffer descriptors
    pub storage_buffers: u32,
    /// Number of texture buffer descriptors
    pub texture_buffers: u32,
    /// Number of image buffer descriptors
    pub image_buffers: u32,
    /// Number of texture descriptors
    pub textures: u32,
    /// Number of image descriptors
    pub images: u32,
    /// Number of sampled image descriptors (without a sampler)
    pub sampled_images: u32,
    /// Number of sampler descriptors
    pub samplers: u32,
    /// Number of descriptors in total
    pub score: i32,
    /// Pools for layouts made for update-after-bind pools
    pub update_after_bind: bool,
}

impl DescriptorBankInfo {
    #[must_use]
    pub const fn is_superset(&self, subset: &Self) -> bool {
        self.uniform_buffers >= subset.uniform_buffers
            && self.storage_buffers >= subset.storage_buffers
            && self.texture_buffers >= subset.texture_buffers
            && self.image_buffers >= subset.image_buffers
            && self.textures >= subset.textures
            && self.images >= subset.images
            && self.sampled_images >= subset.sampled_images
            && self.samplers >= subset.samplers
            && self.update_after_bind == subset.update_after_bind
    }
}

fn make_bank_info(infos: &[Info], update_after_bind: bool) -> DescriptorBankInfo {
    let mut bank = DescriptorBankInfo { update_after_bind, ..DescriptorBankInfo::default() };
    for info in infos {
        bank.uniform_buffers += num_descriptors(&info.constant_buffer_descriptors);
        bank.storage_buffers += num_descriptors(&info.storage_buffers_descriptors);
        bank.texture_buffers += num_descriptors(&info.texture_buffer_descriptors);
        bank.image_buffers += num_descriptors(&info.image_buffer_descriptors);
        bank.textures += num_descriptors(&info.texture_descriptors);
        bank.images += num_descriptors(&info.image_descriptors);
    }
    bank.score = (bank.uniform_buffers
        + bank.storage_buffers
        + bank.texture_buffers
        + bank.image_buffers
        + bank.textures
        + bank.images) as i32;
    bank
}

fn allocate_pool(device: &Device, bank: &mut DescriptorBank) {
    let sets_per_pool = device.get_sets_per_pool();
    let info = &bank.info;
    let pool_sizes: Vec<vk::DescriptorPoolSize> = [
        (vk::DescriptorType::UNIFORM_BUFFER, info.uniform_buffers),
        (vk::DescriptorType::STORAGE_BUFFER, info.storage_buffers),
        (vk::DescriptorType::UNIFORM_TEXEL_BUFFER, info.texture_buffers),
        (vk::DescriptorType::STORAGE_TEXEL_BUFFER, info.image_buffers),
        (vk::DescriptorType::COMBINED_IMAGE_SAMPLER, info.textures),
        (vk::DescriptorType::STORAGE_IMAGE, info.images),
        (vk::DescriptorType::SAMPLED_IMAGE, info.sampled_images),
        (vk::DescriptorType::SAMPLER, info.samplers),
    ]
    .into_iter()
    .filter(|&(_, count)| count > 0)
    .map(|(ty, count)| vk::DescriptorPoolSize { ty, descriptor_count: count * sets_per_pool })
    .collect();
    let flags = if info.update_after_bind {
        vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND
    } else {
        vk::DescriptorPoolCreateFlags::empty()
    };
    let pool = device
        .get_logical()
        .create_descriptor_pool(
            &vk::DescriptorPoolCreateInfo::default()
                .flags(flags)
                .max_sets(sets_per_pool)
                .pool_sizes(&pool_sizes),
        )
        .expect("vkCreateDescriptorPool");
    bank.pools.push(pool);
}

/// What a [`DescriptorAllocator`] points to in C++. A default one has none of it.
struct Source {
    device: Arc<Device>,
    master_semaphore: Arc<MasterSemaphore>,
    /// Allocators of like layouts share a bank, and the worker commits from it.
    bank: Arc<Mutex<DescriptorBank>>,
}

#[derive(Default)]
pub struct DescriptorAllocator {
    resource_pool: ResourcePool,
    source: Option<Source>,
    layout: vk::DescriptorSetLayout,
    sets: Vec<Vec<vk::DescriptorSet>>,
}

impl DescriptorAllocator {
    fn new(
        device: &Arc<Device>,
        master_semaphore: &Arc<MasterSemaphore>,
        bank: Arc<Mutex<DescriptorBank>>,
        layout: vk::DescriptorSetLayout,
    ) -> Self {
        Self {
            resource_pool: ResourcePool::new(SETS_GROW_RATE),
            source: Some(Source {
                device: Arc::clone(device),
                master_semaphore: Arc::clone(master_semaphore),
                bank,
            }),
            layout,
            sets: Vec::new(),
        }
    }

    pub fn commit(&mut self) -> vk::DescriptorSet {
        let Self { resource_pool, source, layout, sets } = self;
        let source = source.as_ref().expect("an allocator that a descriptor pool made");
        let index = resource_pool.commit_resource(&source.master_semaphore, |begin, end| {
            sets.push(allocate_descriptors(source, *layout, end - begin));
        });
        sets[index / SETS_GROW_RATE][index % SETS_GROW_RATE]
    }
}

/// `DescriptorAllocator::AllocateDescriptors`
fn allocate_descriptors(
    source: &Source,
    layout: vk::DescriptorSetLayout,
    count: usize,
) -> Vec<vk::DescriptorSet> {
    let layouts = vec![layout; count];
    let mut bank = source.bank.lock().expect("the descriptor bank");
    let allocate = |bank: &DescriptorBank| {
        let pool = bank.back();
        pool.allocate(
            &vk::DescriptorSetAllocateInfo::default().descriptor_pool(**pool).set_layouts(&layouts),
        )
        .expect("vkAllocateDescriptorSets")
    };
    if let Some(new_sets) = allocate(&bank) {
        return new_sets;
    }
    // Our current pool is out of memory. Allocate a new one and retry
    allocate_pool(&source.device, &mut bank);
    // After allocating a new pool, we are out of memory again. We can't handle this from here.
    allocate(&bank).unwrap_or_else(|| {
        panic!("vkAllocateDescriptorSets: {}", vk::Result::ERROR_OUT_OF_POOL_MEMORY)
    })
}

/// `PipelineLayoutCache::Entry`
pub struct Entry {
    pub set: vkw::DescriptorSetLayout,
    /// Set 1: large texture arrays, when any
    pub separate_set: vkw::DescriptorSetLayout,
    pub pipeline: vkw::PipelineLayout,
}

/// Descriptor set and pipeline layouts shared by every pipeline with the same bindings. They live
/// until the device goes; pipelines only hold their handles (one layout per pipeline cost ~28 KiB
/// of driver memory each, with ~90% duplicates in Ocarina of Time).
#[derive(Default)]
pub struct PipelineLayoutCache {
    entries: Mutex<BTreeMap<Vec<u32>, Arc<Entry>>>,
}

impl PipelineLayoutCache {
    /// Everything layout creation reads that can differ between pipelines on one device: the set
    /// flags, the stages and size of the push constant range (from compute, mesh and mesh
    /// emulation) and each binding. Bindings never carry immutable samplers.
    #[must_use]
    pub fn make_key(
        use_push_descriptor: bool,
        use_descriptor_buffer: bool,
        is_compute: bool,
        uses_mesh: bool,
        mesh_emulation: bool,
        bindings: &[vk::DescriptorSetLayoutBinding<'_>],
    ) -> Vec<u32> {
        let mut key = Vec::with_capacity(1 + bindings.len() * 4);
        key.push(
            u32::from(use_push_descriptor)
                | u32::from(use_descriptor_buffer) << 1
                | u32::from(is_compute) << 2
                | u32::from(uses_mesh) << 3
                | u32::from(mesh_emulation) << 4,
        );
        for entry in bindings {
            assert!(entry.p_immutable_samplers.is_null());
            key.extend([
                entry.binding,
                entry.descriptor_type.as_raw() as u32,
                entry.descriptor_count,
                entry.stage_flags.as_raw(),
            ]);
        }
        key
    }

    /// The entry is shared where C++ gives a reference into the map, which it never leaves.
    pub fn get(
        &self,
        key: Vec<u32>,
        make: impl FnOnce() -> VkResult<Entry>,
    ) -> VkResult<Arc<Entry>> {
        let mut entries = self.entries.lock().expect("the pipeline layout cache");
        if let Some(entry) = entries.get(&key) {
            return Ok(Arc::clone(entry));
        }
        let entry = Arc::new(make()?);
        entries.insert(key, Arc::clone(&entry));
        Ok(entry)
    }
}

#[derive(Default)]
struct Banks {
    bank_infos: Vec<DescriptorBankInfo>,
    banks: Vec<Arc<Mutex<DescriptorBank>>>,
}

pub struct DescriptorPool {
    layout_cache: PipelineLayoutCache,
    separate_sets: Mutex<Option<Box<dyn Any + Send>>>,
    /// Pipelines are made on threads of their own.
    banks: RwLock<Banks>,
}

impl DescriptorPool {
    #[must_use]
    pub fn new(_device: &Arc<Device>, _scheduler: &Scheduler) -> Self {
        Self {
            layout_cache: PipelineLayoutCache::default(),
            separate_sets: Mutex::new(None),
            banks: RwLock::default(),
        }
    }

    pub fn allocator_infos(
        &self,
        device: &Arc<Device>,
        scheduler: &Scheduler,
        layout: vk::DescriptorSetLayout,
        infos: &[Info],
        update_after_bind: bool,
    ) -> DescriptorAllocator {
        self.allocator_bank_info(
            device,
            scheduler,
            layout,
            &make_bank_info(infos, update_after_bind),
        )
    }

    pub fn allocator_info(
        &self,
        device: &Arc<Device>,
        scheduler: &Scheduler,
        layout: vk::DescriptorSetLayout,
        info: &Info,
        update_after_bind: bool,
    ) -> DescriptorAllocator {
        self.allocator_infos(
            device,
            scheduler,
            layout,
            std::slice::from_ref(info),
            update_after_bind,
        )
    }

    pub fn allocator_bank_info(
        &self,
        device: &Arc<Device>,
        scheduler: &Scheduler,
        layout: vk::DescriptorSetLayout,
        info: &DescriptorBankInfo,
    ) -> DescriptorAllocator {
        DescriptorAllocator::new(
            device,
            scheduler.get_master_semaphore(),
            self.bank(device, info),
            layout,
        )
    }

    #[must_use]
    pub const fn layout_cache(&self) -> &PipelineLayoutCache {
        &self.layout_cache
    }

    /// The graphics pipelines' set 1 cache (vk_graphics_pipeline.cpp), made on first use and
    /// destroyed with the pool, before the device.
    pub fn separate_sets(&self) -> MutexGuard<'_, Option<Box<dyn Any + Send>>> {
        self.separate_sets.lock().expect("the separate sets")
    }

    fn bank(&self, device: &Device, reqs: &DescriptorBankInfo) -> Arc<Mutex<DescriptorBank>> {
        {
            let read_lock = self.banks.read().expect("the descriptor banks");
            let found = read_lock.bank_infos.iter().position(|bank| {
                (bank.score - reqs.score).abs() < SCORE_THRESHOLD && bank.is_superset(reqs)
            });
            if let Some(index) = found {
                return Arc::clone(&read_lock.banks[index]);
            }
        }

        let mut write_lock = self.banks.write().expect("the descriptor banks");
        write_lock.bank_infos.push(*reqs);

        let mut bank = DescriptorBank { info: *reqs, pools: Vec::new() };
        allocate_pool(device, &mut bank);
        let bank = Arc::new(Mutex::new(bank));
        write_lock.banks.push(Arc::clone(&bank));
        bank
    }
}
