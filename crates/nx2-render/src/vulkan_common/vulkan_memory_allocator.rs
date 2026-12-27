//! The upstream reference: `video_core/vulkan_common/vulkan_memory_allocator.h`, `vulkan_memory_allocator.cpp`, and in [`unbacked_fallback`]
//! `unbacked_fallback.h`.
//!
//! SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
//! SPDX-License-Identifier: GPL-3.0-or-later
//! SPDX-License-Identifier: GPL-2.0-or-later
//!
//! The upstream reference has its memory from the Vulkan Memory Allocator, a C++ library. What it uses of that is ported in [`vma`], a file of its
//! own with its own license. This file is all the reference.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::sync::atomic::{AtomicI64, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};
use std::time::Instant;

use ash::prelude::VkResult;
use ash::vk;

use self::unbacked_fallback::{
    LARGE_IMAGE_FREE_SHARE, LargeImageAdmission, LargeImagePlan, MAX_BACKED_IMAGE_TEXELS,
    admit_large_image, is_too_large_to_back,
};
pub use super::vma;
use super::vulkan_device::device_buffer_pool::{
    SMALL_DEVICE_BUFFER_POOL_BLOCK_SIZE, fits_device_buffer_pool,
};
use super::vulkan_device::{Device, SEPARATE_POOL_BLOCK_SIZE, SeparatePool};
use super::vulkan_wrapper::{self as vkw, log_error, log_info, log_warning};

/// Images alive right now that the allocator admitted over the dense limit, so the share of free memory they may take is one
/// allowance for all of them rather than one each.
static ADMITTED_IMAGE_BYTES: AtomicU64 = AtomicU64::new(0);

/// The mark on an admitted image's allocation, so freeing it returns its bytes to the share. (`AdmittedImageMarker`)
pub const ADMITTED_IMAGE_MARKER: u64 = 1;

pub fn note_admitted_image(allocation: &vma::Allocation) {
    ADMITTED_IMAGE_BYTES.fetch_add(allocation.size(), Ordering::Relaxed);
}

pub fn note_image_freed(allocation: &vma::Allocation) {
    // Nothing admitted: no query on the way of every image the cache destroys.
    if ADMITTED_IMAGE_BYTES.load(Ordering::Relaxed) == 0 {
        return;
    }
    if allocation.user_data() == ADMITTED_IMAGE_MARKER {
        ADMITTED_IMAGE_BYTES.fetch_sub(allocation.size(), Ordering::Relaxed);
    }
}

/// Hints and requirements for the backing memory type of a commit
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MemoryUsage {
    /// Requests device local host visible buffer, falling back to device local memory.
    DeviceLocal,
    /// Requires a host visible memory type optimized for CPU to GPU uploads
    Upload,
    /// Requires a host visible memory type optimized for GPU to CPU readbacks
    Download,
    /// Requests device local host visible buffer, falling back host memory.
    Stream,
}

pub fn for_each_device_local_host_visible_heap(
    device: &Device,
    mut f: impl FnMut(usize, &vk::MemoryHeap),
) {
    let memory_props = device.get_physical().get_memory_properties();
    for memory_type in memory_props.memory_types_as_slice() {
        if memory_type
            .property_flags
            .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL | vk::MemoryPropertyFlags::HOST_VISIBLE)
        {
            f(
                memory_type.heap_index as usize,
                &memory_props.memory_heaps[memory_type.heap_index as usize],
            );
        }
    }
}

// Helpers translating MemoryUsage to flags/usage

fn memory_usage_preferred_vma_flags(usage: MemoryUsage) -> vk::MemoryPropertyFlags {
    if usage == MemoryUsage::Download {
        return vk::MemoryPropertyFlags::HOST_CACHED | vk::MemoryPropertyFlags::HOST_COHERENT;
    }
    if usage != MemoryUsage::DeviceLocal {
        vk::MemoryPropertyFlags::HOST_COHERENT
    } else {
        vk::MemoryPropertyFlags::empty()
    }
}

fn memory_usage_vma_flags(usage: MemoryUsage) -> u32 {
    match usage {
        MemoryUsage::Upload | MemoryUsage::Stream => {
            vma::ALLOCATION_CREATE_MAPPED_BIT
                | vma::ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT
        }
        MemoryUsage::Download => {
            vma::ALLOCATION_CREATE_MAPPED_BIT | vma::ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT
        }
        MemoryUsage::DeviceLocal => 0,
    }
}

fn memory_usage_vma(usage: MemoryUsage) -> vma::MemoryUsage {
    match usage {
        MemoryUsage::DeviceLocal | MemoryUsage::Stream => vma::MemoryUsage::AutoPreferDevice,
        MemoryUsage::Upload | MemoryUsage::Download => vma::MemoryUsage::AutoPreferHost,
    }
}

/// Ownership handle of a memory commitment (real VMA allocation).
#[derive(Default)]
pub struct MemoryCommit {
    /// VMA allocator
    allocator: Option<Arc<vma::Allocator>>,
    /// VMA allocation handle
    allocation: Option<vma::Allocation>,
    /// Optional persistent mapped pointer, as an address: 0 is none.
    mapped_ptr: usize,
}

impl MemoryCommit {
    pub fn new(allocator: Arc<vma::Allocator>, allocation: vma::Allocation) -> Self {
        let mapped_ptr = allocation.mapped_data() as usize;
        Self { allocator: Some(allocator), allocation: Some(allocation), mapped_ptr }
    }

    /// `explicit operator bool`
    pub fn is_some(&self) -> bool {
        self.allocation.is_some()
    }

    pub fn map(&mut self) -> &mut [u8] {
        let (Some(allocator), Some(allocation)) = (&self.allocator, &mut self.allocation) else {
            return &mut [];
        };
        if self.mapped_ptr == 0 {
            let Ok(data) = allocator.map_memory(allocation) else {
                return &mut [];
            };
            self.mapped_ptr = data as usize;
        }
        // SAFETY: the memory is mapped until `unmap` or the drop, which need this borrow to end, and has this size.
        unsafe {
            std::slice::from_raw_parts_mut(self.mapped_ptr as *mut u8, allocation.size() as usize)
        }
    }

    pub fn unmap(&mut self) {
        if self.mapped_ptr != 0
            && let (Some(allocator), Some(allocation)) = (&self.allocator, &mut self.allocation)
        {
            allocator.unmap_memory(allocation);
            self.mapped_ptr = 0;
        }
    }

    pub fn memory(&self) -> vk::DeviceMemory {
        self.allocation.as_ref().map_or(vk::DeviceMemory::null(), vma::Allocation::memory)
    }

    pub fn offset(&self) -> vk::DeviceSize {
        self.allocation.as_ref().map_or(0, vma::Allocation::offset)
    }

    pub fn size(&self) -> vk::DeviceSize {
        self.allocation.as_ref().map_or(0, vma::Allocation::size)
    }

    pub fn allocation(&self) -> Option<&vma::Allocation> {
        self.allocation.as_ref()
    }
}

impl Drop for MemoryCommit {
    /// `Release`
    fn drop(&mut self) {
        self.unmap();
        if let (Some(allocator), Some(allocation)) = (&self.allocator, self.allocation.take()) {
            allocator.free_memory(allocation);
        }
    }
}

/// Reclaims cached transient images; true when it freed something.
type ImageReclaimCallback = Box<dyn FnMut() -> bool + Send>;

/// Memory allocator container.
/// Allocates and releases memory allocations on demand.
pub struct MemoryAllocator {
    /// Device handle.
    device: Arc<Device>,
    /// VMA allocator.
    allocator: Arc<vma::Allocator>,
    /// Physical device memory properties.
    properties: vk::PhysicalDeviceMemoryProperties,
    /// Adjacent buffer/image granularity
    buffer_image_granularity: vk::DeviceSize,
    valid_memory_types: u32,
    pressure_events: AtomicU32,
    failed_images: AtomicU32,
    /// Time (ns) of the last host placement logged after the first ones.
    last_spill_log: AtomicI64,
    /// Since the start of the session
    spilled_bytes: AtomicU64,
    /// Since the last TakeSpilledBytes
    spill_pending: AtomicU64,
    image_reclaim_callback: Mutex<Option<ImageReclaimCallback>>,
    spill_logged: AtomicU32,
    /// Memory type of device-local buffers by usage and flags (CreateBufferInSeparatePool).
    buffer_memory_types: Mutex<HashMap<u64, u32>>,
}

/// What the allocator needs to place an image over the dense limit: the largest allocation the device accepts, how much of the
/// heap is free, and whether the two memories are the same one.
fn make_large_image_admission(device: &Device, texels: u64, bytes: u64) -> LargeImageAdmission {
    let budget = device.get_device_memory_budget();
    LargeImageAdmission {
        texels,
        bytes,
        max_allocation_size: device.get_max_memory_allocation_size(),
        free_bytes: if budget != 0 {
            budget.saturating_sub(device.get_device_memory_usage())
        } else {
            device.get_device_local_heap_size()
        },
        admitted_bytes: 0,
        unified_memory: device.is_integrated(),
        sparse_residency: device.is_sparse_residency_image_2d_supported(),
    }
}

/// Text for the log lines about an image.
fn describe(ci: &vk::ImageCreateInfo<'_>) -> String {
    format!(
        "Image {}x{}x{} ({} levels, {} layers, format {})",
        ci.extent.width,
        ci.extent.height,
        ci.extent.depth,
        ci.mip_levels,
        ci.array_layers,
        ci.format.as_raw()
    )
}

fn is_out_of_memory(result: vk::Result) -> bool {
    result == vk::Result::ERROR_OUT_OF_DEVICE_MEMORY
        || result == vk::Result::ERROR_OUT_OF_HOST_MEMORY
}

impl MemoryAllocator {
    /// Construct memory allocator
    pub fn new(device: Arc<Device>) -> Self {
        let properties = device.get_physical().get_memory_properties();
        let mut valid_memory_types = !0;
        // Preserve the previous "RenderDoc small heap" trimming behavior that we had in original vma minus the heap bug
        if device.has_debugging_tool_attached() {
            for_each_device_local_host_visible_heap(&device, |heap_idx, heap| {
                if heap.size <= 256 << 20 {
                    for (t, memory_type) in properties.memory_types_as_slice().iter().enumerate() {
                        if memory_type.heap_index as usize == heap_idx {
                            valid_memory_types &= !(1 << t);
                        }
                    }
                }
            });
        }
        Self {
            allocator: device.get_allocator(),
            properties,
            buffer_image_granularity: device
                .get_physical()
                .get_properties()
                .limits
                .buffer_image_granularity,
            valid_memory_types,
            pressure_events: AtomicU32::new(0),
            failed_images: AtomicU32::new(0),
            last_spill_log: AtomicI64::new(0),
            spilled_bytes: AtomicU64::new(0),
            spill_pending: AtomicU64::new(0),
            image_reclaim_callback: Mutex::new(None),
            spill_logged: AtomicU32::new(0),
            buffer_memory_types: Mutex::new(HashMap::new()),
            device,
        }
    }

    /// `dedicated`: own device memory, returned to the driver on destruction (short-lived images would otherwise leave holes in
    /// the shared blocks).
    pub fn create_image(
        &self,
        ci: &vk::ImageCreateInfo<'_>,
        dedicated: bool,
    ) -> VkResult<vkw::Image> {
        self.allocate_image(ci, dedicated, false)
    }

    /// Returns a backed image, or a null image when memory is unavailable.
    pub fn try_create_image(
        &self,
        ci: &vk::ImageCreateInfo<'_>,
        dedicated: bool,
    ) -> VkResult<vkw::Image> {
        match self.allocate_image(ci, dedicated, true) {
            Err(result) if is_out_of_memory(result) => Ok(vkw::Image::default()),
            result => result,
        }
    }

    /// A sparse resident image with nothing bound (reads return zero, writes are dropped), or a null image when the device can't
    /// make one.
    /// aliased: its sparse blocks may share memory (VK_IMAGE_CREATE_SPARSE_ALIASED_BIT).
    pub fn create_unbacked_image(&self, ci: &vk::ImageCreateInfo<'_>, aliased: bool) -> vkw::Image {
        if ci.image_type != vk::ImageType::TYPE_2D
            || !self.device.is_sparse_residency_image_2d_supported()
            || (aliased && !self.device.is_sparse_residency_aliased_supported())
        {
            return vkw::Image::default();
        }
        let dld = self.device.get_dispatch_loader();
        // SAFETY: the physical device is of the instance.
        let sparse_formats = unsafe {
            dld.instance.instance.get_physical_device_sparse_image_format_properties(
                *self.device.get_physical(),
                ci.format,
                ci.image_type,
                ci.samples,
                ci.usage,
                ci.tiling,
            )
        };
        if sparse_formats.is_empty() {
            return vkw::Image::default();
        }
        let mut sparse_ci = *ci;
        sparse_ci.flags |=
            vk::ImageCreateFlags::SPARSE_BINDING | vk::ImageCreateFlags::SPARSE_RESIDENCY;
        if aliased {
            sparse_ci.flags |= vk::ImageCreateFlags::SPARSE_ALIASED;
        }
        // SAFETY: the info and its chain live through the call.
        let Ok(sparse) = (unsafe { dld.device.create_image(&sparse_ci, None) }) else {
            return vkw::Image::default();
        };
        vkw::Image::new(sparse, ci.usage, self.allocator.clone(), None, dld)
    }

    /// Device memory to bind to part of a sparse resource. None when there is none left. The memory and the offset are read from
    /// the allocation.
    pub fn allocate_sparse_memory(
        &self,
        requirements: &vk::MemoryRequirements,
    ) -> Option<vma::Allocation> {
        let alloc_ci = vma::AllocationCreateInfo {
            usage: vma::MemoryUsage::Unknown,
            required_flags: vk::MemoryPropertyFlags::DEVICE_LOCAL,
            memory_type_bits: requirements.memory_type_bits,
            ..Default::default()
        };
        // In a pool of their own (see Device::SeparatePool); anything over half a block, or a pool allocation that fails, takes
        // the default blocks.
        if requirements.size <= SEPARATE_POOL_BLOCK_SIZE / 2
            && let Ok(memory_type) =
                self.allocator.find_memory_type_index(requirements.memory_type_bits, &alloc_ci)
            && let Some(pool) =
                self.device.get_separate_pool(SeparatePool::SparsePages, memory_type)
        {
            let pool_ci = vma::AllocationCreateInfo { pool: Some(pool), ..alloc_ci };
            if let Ok(allocation) = self.allocator.allocate_memory(requirements, &pool_ci) {
                return Some(allocation);
            }
        }
        self.allocator.allocate_memory(requirements, &alloc_ci).ok()
    }

    pub fn free_sparse_memory(&self, allocation: Option<vma::Allocation>) {
        if let Some(allocation) = allocation {
            self.allocator.free_memory(allocation);
        }
    }

    /// Counts the images that did not fit the device memory budget (made anyway, in host memory or with nothing bound): the
    /// texture cache collects harder when it grows.
    pub fn memory_pressure_events(&self) -> u32 {
        self.pressure_events.load(Ordering::Relaxed)
    }

    /// Counts the images that could not be made at all (no memory left anywhere): the texture cache collects aggressively when it
    /// grows.
    pub fn failed_images(&self) -> u32 {
        self.failed_images.load(Ordering::Relaxed)
    }

    /// Registers a callback that reclaims cached transient images before VMA relaxes budget enforcement or spills to host memory
    /// on VK_ERROR_OUT_OF_DEVICE_MEMORY.
    pub fn set_image_reclaim_callback(&self, callback: Option<ImageReclaimCallback>) {
        *self.image_reclaim_callback.lock().unwrap_or_else(PoisonError::into_inner) = callback;
    }

    /// Device-local bytes VMA placed in host memory (device heap over its budget) since the last call, on a discrete GPU. Not a
    /// pressure event: the texture cache sizes its own answer to how much spilled (TextureCache::TickFrame).
    pub fn take_spilled_bytes(&self) -> u64 {
        self.spill_pending.swap(0, Ordering::Relaxed)
    }

    pub fn create_buffer(
        &self,
        ci: &vk::BufferCreateInfo<'_>,
        usage: MemoryUsage,
    ) -> VkResult<vkw::Buffer> {
        self.allocate_buffer(ci, usage, 0)
    }

    /// CreateBuffer, but a null buffer instead of an exception when there is no memory for it.
    pub fn try_create_buffer(
        &self,
        ci: &vk::BufferCreateInfo<'_>,
        usage: MemoryUsage,
    ) -> VkResult<vkw::Buffer> {
        match self.allocate_buffer(ci, usage, 0) {
            Err(result) if is_out_of_memory(result) => Ok(vkw::Buffer::default()),
            result => result,
        }
    }

    /// `CreateBuffer(ci, usage, min_alignment)`
    pub fn create_buffer_aligned(
        &self,
        ci: &vk::BufferCreateInfo<'_>,
        usage: MemoryUsage,
        min_alignment: vk::DeviceSize,
    ) -> VkResult<vkw::Buffer> {
        self.allocate_buffer(ci, usage, min_alignment)
    }

    /// CreateImage's fallbacks.
    /// may_fail: the caller handles out-of-memory errors and only accepts backed images.
    fn allocate_image(
        &self,
        ci: &vk::ImageCreateInfo<'_>,
        dedicated: bool,
        may_fail: bool,
    ) -> VkResult<vkw::Image> {
        let dld = self.device.get_dispatch_loader();
        let mut image_ci = vma::AllocationCreateInfo {
            // Best fit: images freed by the thousand leave holes in the blocks, which new ones should fill before VMA takes
            // another block.
            flags: vma::ALLOCATION_CREATE_WITHIN_BUDGET_BIT
                | vma::ALLOCATION_CREATE_STRATEGY_MIN_MEMORY_BIT
                | if dedicated { vma::ALLOCATION_CREATE_DEDICATED_MEMORY_BIT } else { 0 },
            usage: vma::MemoryUsage::AutoPreferDevice,
            preferred_flags: vk::MemoryPropertyFlags::DEVICE_LOCAL,
            ..Default::default()
        };

        let texels = u64::from(ci.extent.width)
            * u64::from(ci.extent.height)
            * u64::from(ci.extent.depth)
            * u64::from(ci.array_layers);
        let mut bytes = 0;
        if texels > MAX_BACKED_IMAGE_TEXELS {
            // Its memory size decides: an image the driver won't create is too large to back.
            bytes = !0;
            // SAFETY: the info lives through the call, and the image is destroyed right after it was looked at.
            unsafe {
                if let Ok(probe) = dld.device.create_image(ci, None) {
                    bytes = dld.device.get_image_memory_requirements(probe).size;
                    dld.device.destroy_image(probe, None);
                }
            }
        }
        // Only an image over the limit needs the device's limits and the heap's spare memory, and reading the budget costs two
        // driver queries per allocation.
        let admission = if is_too_large_to_back(texels, bytes) {
            LargeImageAdmission {
                admitted_bytes: ADMITTED_IMAGE_BYTES.load(Ordering::Relaxed),
                ..make_large_image_admission(&self.device, texels, bytes)
            }
        } else {
            LargeImageAdmission { texels, bytes, ..Default::default() }
        };
        let plan = admit_large_image(&admission);
        if plan == LargeImagePlan::Admit {
            static ADMITTED: AtomicU32 = AtomicU32::new(0);
            if ADMITTED.fetch_add(1, Ordering::Relaxed) < 32 {
                log_warning!(
                    "{}: {} MiB is over the dense limit, admitted from the heap's spare memory on a unified-memory device ({} \
                     of {} MiB admitted)",
                    describe(ci),
                    bytes >> 20,
                    (admission.admitted_bytes + bytes) >> 20,
                    (admission.free_bytes / LARGE_IMAGE_FREE_SHARE) >> 20
                );
            }
        }
        let huge = plan == LargeImagePlan::Reject;
        if huge && may_fail {
            static REJECTED: AtomicU32 = AtomicU32::new(0);
            if REJECTED.fetch_add(1, Ordering::Relaxed) < 32 {
                log_warning!(
                    "{} exceeds the dense image limit; rejecting the allocation",
                    describe(ci)
                );
            }
            return Err(vk::Result::ERROR_OUT_OF_DEVICE_MEMORY);
        }
        if plan == LargeImagePlan::Admit {
            image_ci.user_data = ADMITTED_IMAGE_MARKER;
        }
        const NO_MEMORY: vk::Result = vk::Result::ERROR_OUT_OF_DEVICE_MEMORY;
        let mut result =
            if huge { Err(NO_MEMORY) } else { self.allocator.create_image(ci, &image_ci) };
        if matches!(result, Err(NO_MEMORY)) && !huge {
            // Taken out for the call, as C++ calls a copy without holding the lock.
            let reclaim =
                self.image_reclaim_callback.lock().unwrap_or_else(PoisonError::into_inner).take();
            if let Some(mut reclaim) = reclaim {
                if reclaim() {
                    result = self.allocator.create_image(ci, &image_ci);
                }
                self.image_reclaim_callback
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .get_or_insert(reclaim);
            }
        }
        if matches!(result, Err(NO_MEMORY)) && !huge {
            // Over the device memory budget (Switch 2 titles fill 8 GB cards): let the driver page it out rather than failing the
            // draw and aborting.
            static LOGGED: AtomicU32 = AtomicU32::new(0);
            if LOGGED.fetch_add(1, Ordering::Relaxed) < 32 {
                log_warning!("{} is over the memory budget; allocating it anyway", describe(ci));
            }
            self.pressure_events.fetch_add(1, Ordering::Relaxed);
            let mut relaxed = image_ci;
            relaxed.flags &= !vma::ALLOCATION_CREATE_WITHIN_BUDGET_BIT;
            result = self.allocator.create_image(ci, &relaxed);
        }
        if matches!(result, Err(NO_MEMORY)) && !huge {
            self.pressure_events.fetch_add(1, Ordering::Relaxed);
        }
        if matches!(result, Err(NO_MEMORY)) && !may_fail {
            let sparse = self.create_unbacked_image(ci, false);
            if sparse.is_some() {
                log_warning!("{} does not fit; using an unbacked sparse image", describe(ci));
                return Ok(sparse);
            }
        }
        let (handle, allocation) = match result {
            Ok(image) => image,
            Err(result) => {
                self.failed_images.fetch_add(1, Ordering::Relaxed);
                static FAILED_LOGGED: AtomicU32 = AtomicU32::new(0);
                let failed_count = FAILED_LOGGED.fetch_add(1, Ordering::Relaxed);
                if failed_count == 0 {
                    // What ran out: the device's heaps or the host's commit. Before the error line, which is the one that
                    // reaches the log file when the session ends here.
                    log_memory_trace(&self.device);
                }
                if failed_count < 32 {
                    log_error!("{} failed: {}", describe(ci), result.as_raw());
                }
                return Err(result);
            }
        };

        if plan == LargeImagePlan::Admit {
            note_admitted_image(&allocation);
        }
        self.note_host_placement(&allocation, true);

        Ok(vkw::Image::new(handle, ci.usage, self.allocator.clone(), Some(allocation), dld))
    }

    /// A device-local image or buffer that VMA quietly placed in host memory because the device heap was over its budget (VMA
    /// picks another memory type instead of failing). Adds its size to the bytes TakeSpilledBytes hands to the texture cache.
    fn note_host_placement(&self, allocation: &vma::Allocation, is_image: bool) {
        // With the device heap over its budget, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE does not fail: it takes a memory type of the
        // host heap instead, so none of the out-of-memory paths above runs and the texture cache never hears of it. RTX 4050
        // Laptop (6 GB, ~4.75 GB budget) in title 1's Castle Town: 288-424 MiB of images and buffers ended up in a host type with
        // no property flags and the frame rate halved (50-57 -> 20-26 fps), with "out of memory 0 MiB" all along. On an
        // integrated GPU every heap is the same memory.
        if self.device.is_integrated() {
            return;
        }
        let flags = self.allocator.get_allocation_memory_properties(allocation);
        if flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL) {
            return;
        }
        let size = allocation.size();
        let total = self.spilled_bytes.fetch_add(size, Ordering::Relaxed) + size;
        // Not a pressure event: each of those keeps 512 MiB more free, and counting spills as such (one every 2 s) took the
        // margin to 1.5 GiB while a scene loaded on that laptop and kept the cache under the scene's working set for minutes
        // (ASTC decodes 55/s -> 950/s). The texture cache takes the bytes and sizes its answer to them
        // (TextureCache::TickFrame).
        self.spill_pending.fetch_add(size, Ordering::Relaxed);
        // The first ones, then at most one every 2 s.
        const INTERVAL: i64 = 2_000_000_000;
        static START: OnceLock<Instant> = OnceLock::new();
        let now = START.get_or_init(Instant::now).elapsed().as_nanos() as i64;
        let mut log = self.spill_logged.fetch_add(1, Ordering::Relaxed) < 32;
        if !log {
            let last = self.last_spill_log.load(Ordering::Relaxed);
            log = now - last >= INTERVAL
                && self
                    .last_spill_log
                    .compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed)
                    .is_ok();
        }
        if log {
            log_warning!(
                "Device-local {} of {} KiB placed in host memory (device heap over budget; {} MiB so far)",
                if is_image { "image" } else { "buffer" },
                size >> 10,
                total >> 20
            );
        }
    }

    /// Device-local buffers in their own VMA pool; None when it doesn't apply or failed.
    fn create_buffer_in_separate_pool(
        &self,
        ci: &vk::BufferCreateInfo<'_>,
        alloc_ci: &vma::AllocationCreateInfo,
    ) -> Option<(vk::Buffer, vma::Allocation)> {
        let memory_type = {
            let mut types = self.buffer_memory_types.lock().unwrap_or_else(PoisonError::into_inner);
            let key = (u64::from(ci.usage.as_raw()) << 32) | u64::from(ci.flags.as_raw());
            if let Some(&memory_type) = types.get(&key) {
                memory_type
            } else {
                let memory_type =
                    self.allocator.find_memory_type_index_for_buffer_info(ci, alloc_ci).ok()?;
                types.insert(key, memory_type);
                memory_type
            }
        };
        let pool = self.device.get_separate_pool(SeparatePool::DeviceBuffers, memory_type)?;
        let pool_ci =
            vma::AllocationCreateInfo { pool: Some(pool), memory_type_bits: 0, ..*alloc_ci };
        let (handle, allocation) = self.allocator.create_buffer(ci, &pool_ci, 1).ok()?;
        let block_size = self.device.get_device_buffer_pool_block_size();
        if block_size == SMALL_DEVICE_BUFFER_POOL_BLOCK_SIZE
            && !fits_device_buffer_pool(allocation.size(), 0, block_size)
        {
            // SAFETY: the buffer was just made, and nothing uses it.
            unsafe {
                self.device.get_dispatch_loader().device.destroy_buffer(handle, None);
            }
            self.allocator.free_memory(allocation);
            return None;
        }
        Some((handle, allocation))
    }

    /// CreateBuffer's fallbacks.
    /// min_alignment over 1 aligns the allocation and skips the separate buffer pool.
    fn allocate_buffer(
        &self,
        ci: &vk::BufferCreateInfo<'_>,
        usage: MemoryUsage,
        min_alignment: vk::DeviceSize,
    ) -> VkResult<vkw::Buffer> {
        // MESA will do memcpy() if not marked as host cached, so just force mark it for most buffers
        let anv_flags = if usage == MemoryUsage::Stream
            && self.device.get_driver_id() == vk::DriverId::INTEL_OPEN_SOURCE_MESA
        {
            vk::MemoryPropertyFlags::HOST_CACHED
        } else {
            vk::MemoryPropertyFlags::empty()
        };
        let alloc_ci = vma::AllocationCreateInfo {
            flags: vma::ALLOCATION_CREATE_WITHIN_BUDGET_BIT | memory_usage_vma_flags(usage),
            usage: memory_usage_vma(usage),
            preferred_flags: memory_usage_preferred_vma_flags(usage) | anv_flags,
            memory_type_bits: if usage == MemoryUsage::Stream {
                0
            } else {
                self.valid_memory_types
            },
            ..Default::default()
        };

        let create = |create_ci: &vma::AllocationCreateInfo| {
            self.allocator.create_buffer(ci, create_ci, min_alignment.max(1))
        };
        let separate = if usage == MemoryUsage::DeviceLocal
            && fits_device_buffer_pool(
                ci.size,
                min_alignment,
                self.device.get_device_buffer_pool_block_size(),
            ) {
            self.create_buffer_in_separate_pool(ci, &alloc_ci)
        } else {
            None
        };
        let (handle, allocation) = match separate {
            Some(buffer) => buffer,
            None => {
                let mut result = create(&alloc_ci);
                if matches!(&result, Err(error) if is_out_of_memory(*error)) {
                    // Over the device memory budget, as images are in CreateImage: buffers have no unbacked fallback, and the
                    // vk::Exception a failed staging or buffer cache allocation throws from the GPU thread aborts the process.
                    // Phones share RAM with the GPU, so the budget is often lower than the memory that is really free.
                    static LOGGED: AtomicU32 = AtomicU32::new(0);
                    if LOGGED.fetch_add(1, Ordering::Relaxed) < 32 {
                        log_warning!(
                            "Buffer of {} bytes (usage {usage:?}) is over the memory budget; allocating it anyway",
                            ci.size
                        );
                    }
                    // The texture cache answers each pressure event by keeping more device memory free. Upload and download
                    // buffers live in host memory on a discrete GPU, so they only count when the heaps are shared or the buffer
                    // asked for device-local memory.
                    if self.device.is_integrated()
                        || usage == MemoryUsage::DeviceLocal
                        || usage == MemoryUsage::Stream
                    {
                        self.pressure_events.fetch_add(1, Ordering::Relaxed);
                    }
                    let mut relaxed = alloc_ci;
                    relaxed.flags &= !vma::ALLOCATION_CREATE_WITHIN_BUDGET_BIT;
                    result = create(&relaxed);
                }
                result?
            }
        };
        let property_flags = self.allocator.get_allocation_memory_properties(&allocation);
        if usage == MemoryUsage::DeviceLocal {
            self.note_host_placement(&allocation, false);
        }

        let is_coherent = property_flags.contains(vk::MemoryPropertyFlags::HOST_COHERENT);
        let location = vkw::MemoryLocation {
            memory: allocation.memory(),
            offset: allocation.offset(),
            memory_type: allocation.memory_type(),
        };
        let data = allocation.mapped_data();
        Ok(vkw::Buffer::new(
            handle,
            self.allocator.clone(),
            allocation,
            data,
            ci.size as usize,
            is_coherent,
            location,
            self.device.get_dispatch_loader(),
        ))
    }

    /// Commits a memory with the specified requirements.
    pub fn commit(
        &self,
        requirements: &vk::MemoryRequirements,
        usage: MemoryUsage,
    ) -> VkResult<MemoryCommit> {
        let ci = vma::AllocationCreateInfo {
            flags: vma::ALLOCATION_CREATE_WITHIN_BUDGET_BIT | memory_usage_vma_flags(usage),
            usage: memory_usage_vma(usage),
            memory_type_bits: requirements.memory_type_bits & self.valid_memory_types,
            preferred_flags: memory_usage_preferred_vma_flags(usage),
            ..Default::default()
        };
        let allocation =
            Self::commit_relaxed(ci, |ci| self.allocator.allocate_memory(requirements, ci))?;
        Ok(MemoryCommit::new(self.allocator.clone(), allocation))
    }

    /// Commits memory required by the buffer and binds it (for buffers created outside VMA).
    pub fn commit_buffer(&self, buffer: vk::Buffer, usage: MemoryUsage) -> VkResult<MemoryCommit> {
        // Allocate memory appropriate for this buffer automatically
        let ci = vma::AllocationCreateInfo {
            flags: vma::ALLOCATION_CREATE_WITHIN_BUDGET_BIT | memory_usage_vma_flags(usage),
            usage: memory_usage_vma(usage),
            preferred_flags: memory_usage_preferred_vma_flags(usage),
            ..Default::default()
        };
        // Let VMA infer memory requirements from the buffer
        let allocation =
            Self::commit_relaxed(ci, |ci| self.allocator.allocate_memory_for_buffer(buffer, ci))?;
        let commit = MemoryCommit::new(self.allocator.clone(), allocation);
        // SAFETY: the buffer has no memory yet, and this part of the memory is its own.
        unsafe {
            self.device.get_dispatch_loader().device.bind_buffer_memory(
                buffer,
                commit.memory(),
                commit.offset(),
            )
        }?;
        Ok(commit)
    }

    /// The steps that both kinds of `Commit` take when there is no memory.
    fn commit_relaxed(
        ci: vma::AllocationCreateInfo,
        allocate: impl Fn(&vma::AllocationCreateInfo) -> VkResult<vma::Allocation>,
    ) -> VkResult<vma::Allocation> {
        allocate(&ci).or_else(|_| {
            // Relax 1: drop budget constraint
            let mut ci2 = ci;
            ci2.flags &= !vma::ALLOCATION_CREATE_WITHIN_BUDGET_BIT;
            allocate(&ci2).or_else(|result| {
                // Relax 2: if we preferred DEVICE_LOCAL, drop that preference
                if ci.preferred_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL) {
                    let mut ci3 = ci2;
                    ci3.preferred_flags &= !vk::MemoryPropertyFlags::DEVICE_LOCAL;
                    allocate(&ci3)
                } else {
                    Err(result)
                }
            })
        })
    }
}

/// create(), and once more after recover() when it failed for lack of memory.
pub fn create_after_recovery<T>(
    mut create: impl FnMut() -> VkResult<T>,
    recover: impl FnOnce(),
) -> VkResult<T> {
    match create() {
        Err(result) if is_out_of_memory(result) => {
            recover();
            create()
        }
        result => result,
    }
}

/// What Linux says about this process, in bytes: `VmData`, resident, and resident but not shared
/// (`Common::GetProcessMemoryUsage`).
fn get_process_memory_usage() -> (u64, u64, u64) {
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let field = |name: &str| {
        status
            .lines()
            .find_map(|line| line.strip_prefix(name))
            .and_then(|rest| rest.split_whitespace().next()?.parse::<u64>().ok())
            .map_or(0, |kilobytes| kilobytes * 1024)
    };
    (field("VmData:"), field("VmRSS:"), field("RssAnon:"))
}

/// One line each for the process's memory, and VMA's heaps and memory types against what the driver reports
/// (NX2EMU_MEM_TRACE).
pub fn describe_memory(device: &Device) -> Vec<String> {
    let mut lines = Vec::new();
    let (commit, working_set, private_working_set) = get_process_memory_usage();
    lines.push(format!(
        "process commit {} MiB, working set {} MiB (private {} MiB)",
        commit >> 20,
        working_set >> 20,
        private_working_set >> 20
    ));
    let allocator = device.get_allocator();
    let properties = allocator.get_memory_properties();
    let budgets = allocator.get_heap_budgets();
    let mut heaps = String::new();
    for (heap, info) in properties.memory_heaps_as_slice().iter().enumerate() {
        let budget = &budgets[heap];
        let _ = write!(
            heaps,
            "{}{heap} ({}): driver {} of {} MiB, VMA {}/{} MiB",
            if heap == 0 { "" } else { "; " },
            if info.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL) { "local" } else { "host" },
            budget.usage >> 20,
            budget.budget >> 20,
            budget.statistics.allocation_bytes >> 20,
            budget.statistics.block_bytes >> 20
        );
    }
    lines.push(format!("heaps {heaps}"));
    let stats = allocator.calculate_statistics();
    let mut types = String::new();
    for (index, memory_type) in properties.memory_types_as_slice().iter().enumerate() {
        let s = &stats[index];
        if s.block_count == 0 {
            continue;
        }
        let _ = write!(
            types,
            "{}{index} (heap {}, flags {:#x}): {} allocs {}/{} MiB",
            if types.is_empty() { "" } else { "; " },
            memory_type.heap_index,
            memory_type.property_flags.as_raw(),
            s.allocation_count,
            s.allocation_bytes >> 20,
            s.block_bytes >> 20
        );
    }
    lines.push(format!("types {types}"));
    lines
}

pub fn log_memory_trace(device: &Device) {
    for line in describe_memory(device) {
        log_info!("Memory trace: {line}");
    }
}

/// Logs VMA's blocks and allocations per memory type, and each heap's budget.
pub fn log_memory_statistics(device: &Device) {
    let allocator = device.get_allocator();
    // The line for each memory type is a LOG_DEBUG in C++, and those are dropped.
    let budgets = allocator.get_heap_budgets();
    for (heap, budget) in budgets.iter().enumerate() {
        log_info!(
            "VMA heap {heap}: usage {} MiB of budget {} MiB, VMA blocks {} MiB",
            budget.usage >> 20,
            budget.budget >> 20,
            budget.statistics.block_bytes >> 20
        );
    }
}

/// The upstream reference: `video_core/vulkan_common/unbacked_fallback.h`
pub mod unbacked_fallback {
    /// Images over both limits are never backed (title 1's sparse texture arrays reach 4.5G texels, ~23 GB): VMA would quietly
    /// place them in system memory once VRAM is full. Texels alone also caught Metroid Prime 4's 1408x256x1008 BC1 and BC6H
    /// light volumes (173 and 346 MiB), which then sampled as zero and drew the world black.
    pub const MAX_BACKED_IMAGE_TEXELS: u64 = 1 << 28;
    pub const MAX_BACKED_IMAGE_BYTES: u64 = 1 << 30;

    pub const fn is_too_large_to_back(texels: u64, bytes: u64) -> bool {
        texels > MAX_BACKED_IMAGE_TEXELS && bytes > MAX_BACKED_IMAGE_BYTES
    }

    /// How a large image gets its memory.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum LargeImagePlan {
        /// Within the dense limit.
        Back,
        /// Over it, on a device whose "system memory" is its own.
        Admit,
        /// Over it, where the spill would cost the rest of the process.
        Reject,
    }

    /// What decides an image over the dense limit. A unified-memory device has nowhere else to put it: the system memory the
    /// limit guards against is the memory the GPU draws from, so admitting the image costs memory the process already owns.
    /// Nothing sparse can hold it either, or the caller would not be asking.
    #[derive(Clone, Copy, Debug, Default)]
    pub struct LargeImageAdmission {
        pub texels: u64,
        pub bytes: u64,
        /// maxMemoryAllocationSize, 0 when the device reports none.
        pub max_allocation_size: u64,
        /// The heap's budget less its usage, or the heap itself.
        pub free_bytes: u64,
        /// What the images admitted over the limit hold right now.
        pub admitted_bytes: u64,
        /// Integrated: the device's memory is the host's.
        pub unified_memory: bool,
        /// Sparse images can bind it a layer or block at a time.
        pub sparse_residency: bool,
    }

    /// The share of the free memory the admitted images may take between them, so the rest of the frame keeps room and a small
    /// machine falls back to a compacted image rather than swapping under the game. Two arrays asking together must not take half
    /// of what is free.
    pub const LARGE_IMAGE_FREE_SHARE: u64 = 4;

    pub const fn admit_large_image(admission: &LargeImageAdmission) -> LargeImagePlan {
        if !is_too_large_to_back(admission.texels, admission.bytes) {
            return LargeImagePlan::Back;
        }
        if !admission.unified_memory
            || admission.sparse_residency
            || admission.max_allocation_size == 0
            || admission.bytes > admission.max_allocation_size
            || admission.admitted_bytes + admission.bytes
                > admission.free_bytes / LARGE_IMAGE_FREE_SHARE
        {
            return LargeImagePlan::Reject;
        }
        LargeImagePlan::Admit
    }

    /// Bytes the mip levels from first_level on take. Every format that reaches this takes 16 bytes a block: BC6H at 4x4 and ASTC
    /// at its own block size.
    pub fn compressed_mip_tail_bytes(
        width: u32,
        height: u32,
        levels: u32,
        layers: u32,
        block_width: u32,
        block_height: u32,
        first_level: u32,
    ) -> u64 {
        let mut bytes = 0;
        for level in first_level..levels {
            let blocks_x = (width >> level).max(1).div_ceil(block_width);
            let blocks_y = (height >> level).max(1).div_ceil(block_height);
            bytes += u64::from(blocks_x) * u64::from(blocks_y) * 16 * u64::from(layers);
        }
        bytes
    }

    /// The first mip level whose tail fits the compacted budget.
    pub fn compact_first_mip(
        width: u32,
        height: u32,
        levels: u32,
        layers: u32,
        block_width: u32,
        block_height: u32,
    ) -> u32 {
        const LIMIT: u64 = 128 << 20;
        let mut first_level = 1;
        while first_level + 1 < levels
            && compressed_mip_tail_bytes(
                width,
                height,
                levels,
                layers,
                block_width,
                block_height,
                first_level,
            ) > LIMIT
        {
            first_level += 1;
        }
        first_level
    }

    pub fn bc6h_mip_tail_bytes(
        width: u32,
        height: u32,
        levels: u32,
        layers: u32,
        first_level: u32,
    ) -> u64 {
        compressed_mip_tail_bytes(width, height, levels, layers, 4, 4, first_level)
    }

    pub fn compact_bc6h_first_mip(width: u32, height: u32, levels: u32, layers: u32) -> u32 {
        compact_first_mip(width, height, levels, layers, 4, 4)
    }
}
