//! The Vulkan Memory Allocator, as far as the upstream reference uses it.
//!
//! SPDX-License-Identifier: MIT
//!
//! Source: Vulkan Memory Allocator 3.3.0, `vk_mem_alloc.h`
//! (<https://github.com/GPUOpen-LibrariesAndSDKs/VulkanMemoryAllocator>), which the upstream reference links. All of this file is ported from
//! there. Nothing in it is the reference: what the upstream reference builds on it is in `vulkan_memory_allocator.rs` (its
//! `vulkan_memory_allocator.h` and `.cpp`). The license of the original, which goes for this port:
//!
//! ```text
//! Copyright (c) 2017-2025 Advanced Micro Devices, Inc. All rights reserved.
//!
//! Permission is hereby granted, free of charge, to any person obtaining a copy
//! of this software and associated documentation files (the "Software"), to deal
//! in the Software without restriction, including without limitation the rights
//! to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
//! copies of the Software, and to permit persons to whom the Software is
//! furnished to do so, subject to the following conditions:
//!
//! The above copyright notice and this permission notice shall be included in
//! all copies or substantial portions of the Software.
//!
//! THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
//! IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
//! FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
//! AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
//! LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
//! OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
//! THE SOFTWARE.
//! ```
//!
//! Names are the library's without `Vma` and `vma`. It is the library as the upstream reference builds it: Vulkan 1.1 or later with the default
//! macros, so with no debug margin. Left out is what the upstream reference does not use: virtual blocks, the linear algorithm, defragmentation,
//! the strategies MIN_TIME and MIN_OFFSET, the usages that are not `UNKNOWN` or `AUTO_PREFER_*`, lazily allocated, external and
//! aliased memory, priorities, host allocation callbacks, names, validation, corruption detection and the JSON dump.

use std::fmt;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, RwLock};

use ash::prelude::VkResult;
use ash::vk;

use super::vulkan_wrapper::DeviceDispatch;

pub const ALLOCATION_CREATE_DEDICATED_MEMORY_BIT: u32 = 0x1;
pub const ALLOCATION_CREATE_MAPPED_BIT: u32 = 0x4;
pub const ALLOCATION_CREATE_WITHIN_BUDGET_BIT: u32 = 0x100;
pub const ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT: u32 = 0x400;
pub const ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT: u32 = 0x800;
pub const ALLOCATION_CREATE_STRATEGY_MIN_MEMORY_BIT: u32 = 0x1_0000;

const HOST_ACCESS_BITS: u32 =
    ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT;

/// `VMA_SMALL_HEAP_MAX_SIZE`
const SMALL_HEAP_MAX_SIZE: u64 = 1024 * 1024 * 1024;

const OUT_OF_DEVICE_MEMORY: vk::Result = vk::Result::ERROR_OUT_OF_DEVICE_MEMORY;

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MemoryUsage {
    #[default]
    Unknown,
    AutoPreferDevice,
    AutoPreferHost,
}

/// A pool that [`Allocator::create_pool`] made.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pool(usize);

#[derive(Clone, Copy, Debug, Default)]
pub struct AllocationCreateInfo {
    pub flags: u32,
    pub usage: MemoryUsage,
    pub required_flags: vk::MemoryPropertyFlags,
    pub preferred_flags: vk::MemoryPropertyFlags,
    /// 0 is all of them.
    pub memory_type_bits: u32,
    pub pool: Option<Pool>,
    pub user_data: u64,
}

impl AllocationCreateInfo {
    const fn has(&self, flags: u32) -> bool {
        self.flags & flags != 0
    }
}

pub struct AllocatorCreateInfo {
    pub memory_budget: bool,
    pub buffer_device_address: bool,
    pub preferred_large_heap_block_size: vk::DeviceSize,
    /// `WHOLE_SIZE` is no limit.
    pub heap_size_limits: [vk::DeviceSize; vk::MAX_MEMORY_HEAPS],
    pub physical_device: vk::PhysicalDevice,
    /// What the device was opened with: its version is 1.1 or later.
    pub dld: &'static DeviceDispatch,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Statistics {
    pub block_count: u32,
    pub allocation_count: u32,
    pub block_bytes: vk::DeviceSize,
    pub allocation_bytes: vk::DeviceSize,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Budget {
    pub statistics: Statistics,
    pub usage: vk::DeviceSize,
    pub budget: vk::DeviceSize,
}

/// `VmaSuballocationType`, without the one for images whose tiling is not known.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
enum SuballocationType {
    #[default]
    Free,
    Unknown,
    Buffer,
    ImageLinear,
    ImageOptimal,
}

/// Returns true if given suballocation types could conflict and must respect
/// VkPhysicalDeviceLimits::bufferImageGranularity. They conflict if one is buffer
/// or linear image and another one is optimal image. If type is unknown, behave
/// conservatively.
fn is_buffer_image_granularity_conflict(one: SuballocationType, other: SuballocationType) -> bool {
    match one.min(other) {
        SuballocationType::Free | SuballocationType::ImageOptimal => false,
        SuballocationType::Unknown => true,
        SuballocationType::Buffer | SuballocationType::ImageLinear => {
            one.max(other) == SuballocationType::ImageOptimal
        }
    }
}

/// `VmaBufferImageUsage`: the usage of a buffer or an image. Both kinds of flags have the same bits for transfers.
#[derive(Clone, Copy, PartialEq, Eq)]
struct BufferImageUsage(u32);

impl BufferImageUsage {
    const UNKNOWN: Self = Self(0);

    const fn contains(self, flag: vk::BufferUsageFlags) -> bool {
        self.0 & flag.as_raw() != 0
    }
}

#[derive(Clone, Copy, Default)]
struct RegionInfo {
    alloc_type: SuballocationType,
    alloc_count: u16,
}

/// `VmaBlockBufferImageGranularity`
struct BlockBufferImageGranularity {
    buffer_image_granularity: vk::DeviceSize,
    region_info: Vec<RegionInfo>,
}

impl BlockBufferImageGranularity {
    const MAX_LOW_BUFFER_IMAGE_GRANULARITY: vk::DeviceSize = 256;

    fn new(buffer_image_granularity: vk::DeviceSize, size: vk::DeviceSize) -> Self {
        let mut granularity = Self { buffer_image_granularity, region_info: Vec::new() };
        if granularity.is_enabled() {
            let region_count = size.div_ceil(buffer_image_granularity) as usize;
            granularity.region_info = vec![RegionInfo::default(); region_count];
        }
        granularity
    }

    const fn is_enabled(&self) -> bool {
        self.buffer_image_granularity > Self::MAX_LOW_BUFFER_IMAGE_GRANULARITY
    }

    fn roundup_alloc_request(
        &self,
        alloc_type: SuballocationType,
        alloc_size: &mut vk::DeviceSize,
        alloc_alignment: &mut vk::DeviceSize,
    ) {
        if self.buffer_image_granularity > 1
            && self.buffer_image_granularity <= Self::MAX_LOW_BUFFER_IMAGE_GRANULARITY
            && matches!(alloc_type, SuballocationType::Unknown | SuballocationType::ImageOptimal)
        {
            *alloc_alignment = (*alloc_alignment).max(self.buffer_image_granularity);
            *alloc_size = alloc_size.next_multiple_of(self.buffer_image_granularity);
        }
    }

    fn check_conflict_and_align_up(
        &self,
        alloc_offset: &mut vk::DeviceSize,
        alloc_size: vk::DeviceSize,
        block_offset: vk::DeviceSize,
        block_size: vk::DeviceSize,
        alloc_type: SuballocationType,
    ) -> bool {
        if self.is_enabled() {
            let conflicts = |page: usize| {
                let region = self.region_info[page];
                region.alloc_count > 0
                    && is_buffer_image_granularity_conflict(region.alloc_type, alloc_type)
            };
            let mut start_page = self.get_start_page(*alloc_offset);
            if conflicts(start_page) {
                *alloc_offset = alloc_offset.next_multiple_of(self.buffer_image_granularity);
                if block_size < alloc_size + *alloc_offset - block_offset {
                    return true;
                }
                start_page += 1;
            }
            let end_page = self.get_end_page(*alloc_offset, alloc_size);
            if end_page != start_page && conflicts(end_page) {
                return true;
            }
        }
        false
    }

    fn alloc_pages(
        &mut self,
        alloc_type: SuballocationType,
        offset: vk::DeviceSize,
        size: vk::DeviceSize,
    ) {
        if self.is_enabled() {
            let start_page = self.get_start_page(offset);
            Self::alloc_page(&mut self.region_info[start_page], alloc_type);

            let end_page = self.get_end_page(offset, size);
            if start_page != end_page {
                Self::alloc_page(&mut self.region_info[end_page], alloc_type);
            }
        }
    }

    fn free_pages(&mut self, offset: vk::DeviceSize, size: vk::DeviceSize) {
        if self.is_enabled() {
            let start_page = self.get_start_page(offset);
            Self::free_page(&mut self.region_info[start_page]);

            let end_page = self.get_end_page(offset, size);
            if start_page != end_page {
                Self::free_page(&mut self.region_info[end_page]);
            }
        }
    }

    const fn get_start_page(&self, offset: vk::DeviceSize) -> usize {
        self.offset_to_page_index(offset & !(self.buffer_image_granularity - 1))
    }

    const fn get_end_page(&self, offset: vk::DeviceSize, size: vk::DeviceSize) -> usize {
        self.offset_to_page_index((offset + size - 1) & !(self.buffer_image_granularity - 1))
    }

    const fn offset_to_page_index(&self, offset: vk::DeviceSize) -> usize {
        (offset >> self.buffer_image_granularity.ilog2()) as usize
    }

    fn alloc_page(page: &mut RegionInfo, alloc_type: SuballocationType) {
        // When current alloc type is free then it can be overridden by new type
        if page.alloc_count == 0 || page.alloc_type == SuballocationType::Free {
            page.alloc_type = alloc_type;
        }

        page.alloc_count += 1;
    }

    const fn free_page(page: &mut RegionInfo) {
        page.alloc_count -= 1;
        if page.alloc_count == 0 {
            page.alloc_type = SuballocationType::Free;
        }
    }
}

/// A block of [`BlockMetadataTlsf`], by its place in `blocks` where the library has a pointer.
type BlockIndex = usize;
/// The null pointer
const NULL: BlockIndex = usize::MAX;

/// `VmaBlockMetadata_TLSF::Block`
#[derive(Clone, Copy)]
struct TlsfBlock {
    offset: vk::DeviceSize,
    size: vk::DeviceSize,
    prev_physical: BlockIndex,
    next_physical: BlockIndex,
    /// Address of the same block here indicates that block is taken
    prev_free: BlockIndex,
    next_free: BlockIndex,
}

/// `VmaAllocationRequest`
#[derive(Clone, Copy)]
struct AllocationRequest {
    alloc_handle: BlockIndex,
    size: vk::DeviceSize,
    /// `customData`
    alloc_type: SuballocationType,
    /// `algorithmData`
    offset: vk::DeviceSize,
}

/// `VmaBlockMetadata_TLSF`
///
/// To not search current larger region if first allocation won't succeed and skip to smaller range
/// use with [`ALLOCATION_CREATE_STRATEGY_MIN_MEMORY_BIT`] as strategy in `create_allocation_request`.
struct BlockMetadataTlsf {
    size: vk::DeviceSize,
    /// Total number of free blocks besides null block
    blocks_free_count: usize,
    /// Total size of free blocks excluding null block
    blocks_free_size: vk::DeviceSize,
    alloc_count: usize,
    is_free_bitmap: u32,
    inner_is_free_bitmap: [u32; Self::MAX_MEMORY_CLASSES],
    /// 0: 0-3 lists for small buffers
    /// 1+: 0-(2^SLI-1) lists for normal buffers
    free_list: Vec<BlockIndex>,
    /// `m_BlockAllocator`, with its unused places
    blocks: Vec<TlsfBlock>,
    unused_blocks: Vec<BlockIndex>,
    null_block: BlockIndex,
    granularity_handler: BlockBufferImageGranularity,
}

impl BlockMetadataTlsf {
    // According to original paper it should be preferable 4 or 5:
    // M. Masmano, I. Ripoll, A. Crespo, and J. Real "TLSF: a New Dynamic Memory Allocator for Real-Time Systems"
    // http://www.gii.upv.es/tlsf/files/ecrts04_tlsf.pdf
    const SECOND_LEVEL_INDEX: u32 = 5;
    const SMALL_BUFFER_SIZE: vk::DeviceSize = 256;
    const MEMORY_CLASS_SHIFT: u32 = 7;
    const MAX_MEMORY_CLASSES: usize = 65 - Self::MEMORY_CLASS_SHIFT as usize;

    /// The constructor and `Init`
    fn new(buffer_image_granularity: vk::DeviceSize, size: vk::DeviceSize) -> Self {
        let memory_class = Self::size_to_memory_class(size);
        let sli = Self::size_to_second_index(size, memory_class);
        let lists_count = if memory_class == 0 {
            0
        } else {
            (memory_class - 1) * (1 << Self::SECOND_LEVEL_INDEX) + sli
        } + 1
            + 4;
        Self {
            size,
            blocks_free_count: 0,
            blocks_free_size: 0,
            alloc_count: 0,
            is_free_bitmap: 0,
            inner_is_free_bitmap: [0; Self::MAX_MEMORY_CLASSES],
            free_list: vec![NULL; lists_count as usize],
            blocks: vec![TlsfBlock {
                offset: 0,
                size,
                prev_physical: NULL,
                next_physical: NULL,
                prev_free: NULL,
                next_free: NULL,
            }],
            unused_blocks: Vec::new(),
            null_block: 0,
            granularity_handler: BlockBufferImageGranularity::new(buffer_image_granularity, size),
        }
    }

    const fn get_size(&self) -> vk::DeviceSize {
        self.size
    }

    fn get_sum_free_size(&self) -> vk::DeviceSize {
        self.blocks_free_size + self.blocks[self.null_block].size
    }

    fn is_empty(&self) -> bool {
        self.blocks[self.null_block].offset == 0
    }

    const fn get_allocation_count(&self) -> usize {
        self.alloc_count
    }

    fn is_free(&self, block: BlockIndex) -> bool {
        self.blocks[block].prev_free != block
    }

    fn mark_taken(&mut self, block: BlockIndex) {
        self.blocks[block].prev_free = block;
    }

    /// `m_BlockAllocator.Alloc()`
    fn new_block(&mut self, block: TlsfBlock) -> BlockIndex {
        if let Some(index) = self.unused_blocks.pop() {
            self.blocks[index] = block;
            index
        } else {
            self.blocks.push(block);
            self.blocks.len() - 1
        }
    }

    fn create_allocation_request(
        &mut self,
        mut alloc_size: vk::DeviceSize,
        mut alloc_alignment: vk::DeviceSize,
        alloc_type: SuballocationType,
        strategy: u32,
    ) -> Option<AllocationRequest> {
        // For small granularity round up
        self.granularity_handler.roundup_alloc_request(
            alloc_type,
            &mut alloc_size,
            &mut alloc_alignment,
        );

        // Quick check for too small pool
        if alloc_size > self.get_sum_free_size() {
            return None;
        }

        let lists_count = self.free_list.len();
        // If no free blocks in pool then check only null block
        if self.blocks_free_count == 0 {
            return self.check_block(
                self.null_block,
                lists_count,
                alloc_size,
                alloc_alignment,
                alloc_type,
            );
        }

        // Round up to the next block
        let mut size_for_next_list = alloc_size;
        let small_size_step = Self::SMALL_BUFFER_SIZE / 4;
        if alloc_size > Self::SMALL_BUFFER_SIZE {
            size_for_next_list += 1 << (alloc_size.ilog2() - Self::SECOND_LEVEL_INDEX);
        } else if alloc_size > Self::SMALL_BUFFER_SIZE - small_size_step {
            size_for_next_list = Self::SMALL_BUFFER_SIZE + 1;
        } else {
            size_for_next_list += small_size_step;
        }

        let mut next_list_index = lists_count;

        // Check blocks according to strategies
        if strategy & ALLOCATION_CREATE_STRATEGY_MIN_MEMORY_BIT != 0 {
            // Check best fit bucket
            if let Some(prev_list_index) = self.find_free_block(alloc_size) {
                let request =
                    self.check_list(prev_list_index, alloc_size, alloc_alignment, alloc_type);
                if request.is_some() {
                    return request;
                }
            }

            // If failed check null block
            let request = self.check_block(
                self.null_block,
                lists_count,
                alloc_size,
                alloc_alignment,
                alloc_type,
            );
            if request.is_some() {
                return request;
            }

            // Check larger bucket
            if let Some(index) = self.find_free_block(size_for_next_list) {
                next_list_index = index;
                let request = self.check_list(index, alloc_size, alloc_alignment, alloc_type);
                if request.is_some() {
                    return request;
                }
            }
        } else {
            // Check larger bucket
            if let Some(index) = self.find_free_block(size_for_next_list) {
                next_list_index = index;
                let request = self.check_list(index, alloc_size, alloc_alignment, alloc_type);
                if request.is_some() {
                    return request;
                }
            }

            // If failed check null block
            let request = self.check_block(
                self.null_block,
                lists_count,
                alloc_size,
                alloc_alignment,
                alloc_type,
            );
            if request.is_some() {
                return request;
            }

            // Check best fit bucket
            if let Some(prev_list_index) = self.find_free_block(alloc_size) {
                let request =
                    self.check_list(prev_list_index, alloc_size, alloc_alignment, alloc_type);
                if request.is_some() {
                    return request;
                }
            }
        }

        // Worst case, full search has to be done
        for index in next_list_index + 1..lists_count {
            let request = self.check_list(index, alloc_size, alloc_alignment, alloc_type);
            if request.is_some() {
                return request;
            }
        }

        // No more memory sadly
        None
    }

    /// The loop of `CreateAllocationRequest` over the blocks of a list
    fn check_list(
        &mut self,
        list_index: usize,
        alloc_size: vk::DeviceSize,
        alloc_alignment: vk::DeviceSize,
        alloc_type: SuballocationType,
    ) -> Option<AllocationRequest> {
        let mut block = self.free_list[list_index];
        while block != NULL {
            let request =
                self.check_block(block, list_index, alloc_size, alloc_alignment, alloc_type);
            if request.is_some() {
                return request;
            }
            block = self.blocks[block].next_free;
        }
        None
    }

    fn alloc(&mut self, request: &AllocationRequest) {
        // Get block and pop it from the free list
        let current_block = request.alloc_handle;
        let offset = request.offset;

        if current_block != self.null_block {
            self.remove_free_block(current_block);
        }

        let missing_alignment = offset - self.blocks[current_block].offset;

        // Append missing alignment to prev block or create new one
        if missing_alignment != 0 {
            let prev_block = self.blocks[current_block].prev_physical;
            assert!(prev_block != NULL, "There should be no missing alignment at offset 0!");

            if self.is_free(prev_block) && self.blocks[prev_block].size != 0 {
                let old_size = self.blocks[prev_block].size;
                let old_list = Self::get_list_index_of_size(old_size);
                // Check if new size crosses list bucket
                if old_list == Self::get_list_index_of_size(old_size + missing_alignment) {
                    self.blocks[prev_block].size += missing_alignment;
                    self.blocks_free_size += missing_alignment;
                } else {
                    self.remove_free_block(prev_block);
                    self.blocks[prev_block].size += missing_alignment;
                    self.insert_free_block(prev_block);
                }
            } else {
                let new_block = self.new_block(TlsfBlock {
                    offset: self.blocks[current_block].offset,
                    size: missing_alignment,
                    prev_physical: prev_block,
                    next_physical: current_block,
                    prev_free: NULL,
                    next_free: NULL,
                });
                self.blocks[current_block].prev_physical = new_block;
                self.blocks[prev_block].next_physical = new_block;
                self.mark_taken(new_block);

                self.insert_free_block(new_block);
            }

            self.blocks[current_block].size -= missing_alignment;
            self.blocks[current_block].offset += missing_alignment;
        }

        let size = request.size;
        let current = self.blocks[current_block];
        if current.size == size {
            if current_block == self.null_block {
                // Setup new null block
                self.null_block = self.new_block(TlsfBlock {
                    offset: current.offset + size,
                    size: 0,
                    prev_physical: current_block,
                    next_physical: NULL,
                    prev_free: NULL,
                    next_free: NULL,
                });
                self.blocks[current_block].next_physical = self.null_block;
                self.mark_taken(current_block);
            }
        } else {
            assert!(current.size > size, "Proper block already found, shouldn't find smaller one!");

            // Create new free block
            let new_block = self.new_block(TlsfBlock {
                offset: current.offset + size,
                size: current.size - size,
                prev_physical: current_block,
                next_physical: current.next_physical,
                prev_free: NULL,
                next_free: NULL,
            });
            self.blocks[current_block].next_physical = new_block;
            self.blocks[current_block].size = size;

            if current_block == self.null_block {
                self.null_block = new_block;
                self.mark_taken(current_block);
            } else {
                self.blocks[current.next_physical].prev_physical = new_block;
                self.mark_taken(new_block);
                self.insert_free_block(new_block);
            }
        }

        let current = self.blocks[current_block];
        self.granularity_handler.alloc_pages(request.alloc_type, current.offset, current.size);
        self.alloc_count += 1;
    }

    fn free(&mut self, block: BlockIndex) {
        let TlsfBlock { offset, size, prev_physical: prev, next_physical: next, .. } =
            self.blocks[block];
        assert!(!self.is_free(block), "Block is already free!");

        self.granularity_handler.free_pages(offset, size);
        self.alloc_count -= 1;

        // Try merging
        if prev != NULL && self.is_free(prev) && self.blocks[prev].size != 0 {
            self.remove_free_block(prev);
            self.merge_block(block, prev);
        }

        if !self.is_free(next) {
            self.insert_free_block(block);
        } else if next == self.null_block {
            self.merge_block(self.null_block, block);
        } else {
            self.remove_free_block(next);
            self.merge_block(next, block);
            self.insert_free_block(next);
        }
    }

    const fn size_to_memory_class(size: vk::DeviceSize) -> u32 {
        if size > Self::SMALL_BUFFER_SIZE { size.ilog2() - Self::MEMORY_CLASS_SHIFT } else { 0 }
    }

    const fn size_to_second_index(size: vk::DeviceSize, memory_class: u32) -> u32 {
        if memory_class == 0 {
            return ((size - 1) / 64) as u32;
        }
        (size >> (memory_class + Self::MEMORY_CLASS_SHIFT - Self::SECOND_LEVEL_INDEX)) as u32
            ^ (1 << Self::SECOND_LEVEL_INDEX)
    }

    const fn get_list_index(memory_class: u32, second_index: u32) -> usize {
        if memory_class == 0 {
            return second_index as usize;
        }
        ((memory_class - 1) * (1 << Self::SECOND_LEVEL_INDEX) + second_index + 4) as usize
    }

    /// `GetListIndex(size)`
    const fn get_list_index_of_size(size: vk::DeviceSize) -> usize {
        let memory_class = Self::size_to_memory_class(size);
        Self::get_list_index(memory_class, Self::size_to_second_index(size, memory_class))
    }

    fn remove_free_block(&mut self, block: BlockIndex) {
        let TlsfBlock { size, prev_free, next_free, .. } = self.blocks[block];

        if next_free != NULL {
            self.blocks[next_free].prev_free = prev_free;
        }
        if prev_free != NULL {
            self.blocks[prev_free].next_free = next_free;
        } else {
            let mem_class = Self::size_to_memory_class(size);
            let second_index = Self::size_to_second_index(size, mem_class);
            self.free_list[Self::get_list_index(mem_class, second_index)] = next_free;
            if next_free == NULL {
                let inner = &mut self.inner_is_free_bitmap[mem_class as usize];
                *inner &= !(1 << second_index);
                if *inner == 0 {
                    self.is_free_bitmap &= !(1 << mem_class);
                }
            }
        }
        self.mark_taken(block);
        self.blocks[block].next_free = NULL;
        self.blocks_free_count -= 1;
        self.blocks_free_size -= size;
    }

    fn insert_free_block(&mut self, block: BlockIndex) {
        assert!(!self.is_free(block), "Cannot insert block twice!");

        let size = self.blocks[block].size;
        let mem_class = Self::size_to_memory_class(size);
        let second_index = Self::size_to_second_index(size, mem_class);
        let index = Self::get_list_index(mem_class, second_index);
        let next_free = self.free_list[index];
        self.blocks[block].prev_free = NULL;
        self.blocks[block].next_free = next_free;
        self.free_list[index] = block;
        if next_free != NULL {
            self.blocks[next_free].prev_free = block;
        } else {
            self.inner_is_free_bitmap[mem_class as usize] |= 1 << second_index;
            self.is_free_bitmap |= 1 << mem_class;
        }
        self.blocks_free_count += 1;
        self.blocks_free_size += size;
    }

    fn merge_block(&mut self, block: BlockIndex, prev: BlockIndex) {
        assert!(!self.is_free(prev), "Cannot merge block that belongs to free list!");

        let TlsfBlock { offset, size, prev_physical, .. } = self.blocks[prev];
        self.blocks[block].offset = offset;
        self.blocks[block].size += size;
        self.blocks[block].prev_physical = prev_physical;
        if prev_physical != NULL {
            self.blocks[prev_physical].next_physical = block;
        }
        self.unused_blocks.push(prev);
    }

    /// The index of the first list with a block for this size: its head is the block that the library returns.
    fn find_free_block(&self, size: vk::DeviceSize) -> Option<usize> {
        let mut memory_class = Self::size_to_memory_class(size);
        let mut inner_free_map = self.inner_is_free_bitmap[memory_class as usize]
            & (!0 << Self::size_to_second_index(size, memory_class));
        if inner_free_map == 0 {
            // Check higher levels for available blocks
            let free_map = u64::from(self.is_free_bitmap) & (!0 << (memory_class + 1));
            if free_map == 0 {
                return None; // No more memory available
            }

            // Find lowest free region
            memory_class = free_map.trailing_zeros();
            inner_free_map = self.inner_is_free_bitmap[memory_class as usize];
        }
        // Find lowest free subregion
        Some(Self::get_list_index(memory_class, inner_free_map.trailing_zeros()))
    }

    fn check_block(
        &mut self,
        block: BlockIndex,
        list_index: usize,
        alloc_size: vk::DeviceSize,
        alloc_alignment: vk::DeviceSize,
        alloc_type: SuballocationType,
    ) -> Option<AllocationRequest> {
        let TlsfBlock { offset, size, prev_free, next_free, .. } = self.blocks[block];

        let mut aligned_offset = offset.next_multiple_of(alloc_alignment);
        if size < alloc_size + aligned_offset - offset {
            return None;
        }

        // Check for granularity conflicts
        if self.granularity_handler.check_conflict_and_align_up(
            &mut aligned_offset,
            alloc_size,
            offset,
            size,
            alloc_type,
        ) {
            return None;
        }

        // Place block at the start of list if it's normal block
        if list_index != self.free_list.len() && prev_free != NULL {
            self.blocks[prev_free].next_free = next_free;
            if next_free != NULL {
                self.blocks[next_free].prev_free = prev_free;
            }
            let first = self.free_list[list_index];
            self.blocks[block].prev_free = NULL;
            self.blocks[block].next_free = first;
            self.free_list[list_index] = block;
            if first != NULL {
                self.blocks[first].prev_free = block;
            }
        }

        // Alloc successful
        Some(AllocationRequest {
            alloc_handle: block,
            size: alloc_size,
            alloc_type,
            offset: aligned_offset,
        })
    }
}

/// `VmaMappingHysteresis`
#[derive(Default)]
struct MappingHysteresis {
    minor_counter: u32,
    major_counter: u32,
    /// 0 or 1.
    extra_mapping: u32,
}

impl MappingHysteresis {
    const COUNTER_MIN_EXTRA_MAPPING: u32 = 7;

    /// Call when Map was called.
    fn post_map(&mut self) {
        if self.extra_mapping == 0 {
            self.major_counter += 1;
            if self.major_counter >= Self::COUNTER_MIN_EXTRA_MAPPING {
                self.extra_mapping = 1;
                self.major_counter = 0;
                self.minor_counter = 0;
            }
        } else {
            self.post_minor_counter();
        }
    }

    /// Call when Unmap was called.
    fn post_unmap(&mut self) {
        if self.extra_mapping == 0 {
            self.major_counter += 1;
        } else {
            self.post_minor_counter();
        }
    }

    /// Call when allocation was made from the memory block.
    fn post_alloc(&mut self) {
        if self.extra_mapping == 1 {
            self.major_counter += 1;
        } else {
            self.post_minor_counter();
        }
    }

    /// Call when allocation was freed from the memory block.
    /// Returns true if switched to extra -1 mapping reference count.
    fn post_free(&mut self) -> bool {
        if self.extra_mapping == 1 {
            self.major_counter += 1;
            if self.major_counter >= Self::COUNTER_MIN_EXTRA_MAPPING
                && self.major_counter > self.minor_counter + 1
            {
                self.extra_mapping = 0;
                self.major_counter = 0;
                self.minor_counter = 0;
                return true;
            }
        } else {
            self.post_minor_counter();
        }
        false
    }

    const fn post_minor_counter(&mut self) {
        if self.minor_counter < self.major_counter {
            self.minor_counter += 1;
        } else if self.major_counter > 0 {
            self.major_counter -= 1;
            self.minor_counter -= 1;
        }
    }
}

/// What a block's `m_MapAndBindMutex` guards
#[derive(Default)]
struct BlockMapping {
    map_count: u32,
    mapping_hysteresis: MappingHysteresis,
    /// The address of the block, 0 while it is not mapped.
    mapped_data: usize,
}

/// `VmaDeviceMemoryBlock`, without its metadata: allocations hold it too, and the vector's lock guards only the metadata.
struct DeviceMemoryBlock {
    memory: vk::DeviceMemory,
    size: vk::DeviceSize,
    map_and_bind: Mutex<BlockMapping>,
}

impl DeviceMemoryBlock {
    fn get_mapped_data(&self) -> usize {
        lock(&self.map_and_bind).mapped_data
    }

    fn post_alloc(&self) {
        lock(&self.map_and_bind).mapping_hysteresis.post_alloc();
    }

    fn post_free(&self, allocator: &Allocator) {
        let mut mapping = lock(&self.map_and_bind);
        if mapping.mapping_hysteresis.post_free() && mapping.map_count == 0 {
            mapping.mapped_data = 0;
            // SAFETY: the memory is mapped, and no allocation has its address any more.
            unsafe { allocator.dld.device.unmap_memory(self.memory) };
        }
    }

    /// The address of the whole block
    fn map(&self, allocator: &Allocator) -> VkResult<usize> {
        let mut mapping = lock(&self.map_and_bind);
        let old_total_map_count = mapping.map_count + mapping.mapping_hysteresis.extra_mapping;
        if old_total_map_count != 0 {
            mapping.mapping_hysteresis.post_map();
            mapping.map_count += 1;
            return Ok(mapping.mapped_data);
        }
        mapping.mapped_data = allocator.map_device_memory(self.memory)?;
        mapping.mapping_hysteresis.post_map();
        mapping.map_count = 1;
        Ok(mapping.mapped_data)
    }

    fn unmap(&self, allocator: &Allocator) {
        let mut mapping = lock(&self.map_and_bind);
        assert!(
            mapping.map_count >= 1,
            "VkDeviceMemory block is being unmapped while it was not previously mapped."
        );
        mapping.map_count -= 1;
        if mapping.map_count + mapping.mapping_hysteresis.extra_mapping == 0 {
            mapping.mapped_data = 0;
            // SAFETY: the memory is mapped, and no allocation has its address any more.
            unsafe { allocator.dld.device.unmap_memory(self.memory) };
        }
        mapping.mapping_hysteresis.post_unmap();
    }
}

/// A `VmaDeviceMemoryBlock` in its vector
struct Block {
    memory: Arc<DeviceMemoryBlock>,
    metadata: BlockMetadataTlsf,
}

/// `VmaBlockVector`: blocks of one memory type.
struct BlockVector {
    memory_type_index: u32,
    preferred_block_size: vk::DeviceSize,
    buffer_image_granularity: vk::DeviceSize,
    explicit_block_size: bool,
    min_allocation_alignment: vk::DeviceSize,
    /// Incrementally sorted by sumFreeSize, ascending.
    blocks: Mutex<Vec<Block>>,
}

impl BlockVector {
    fn allocate(
        self: &Arc<Self>,
        allocator: &Allocator,
        size: vk::DeviceSize,
        alignment: vk::DeviceSize,
        create_info: &AllocationCreateInfo,
        suballoc_type: SuballocationType,
    ) -> VkResult<Allocation> {
        let alignment = alignment.max(self.min_allocation_alignment);
        let mut blocks = lock(&self.blocks);
        self.allocate_page(allocator, &mut blocks, size, alignment, create_info, suballoc_type)
    }

    fn allocate_page(
        self: &Arc<Self>,
        allocator: &Allocator,
        blocks: &mut Vec<Block>,
        size: vk::DeviceSize,
        alignment: vk::DeviceSize,
        create_info: &AllocationCreateInfo,
        suballoc_type: SuballocationType,
    ) -> VkResult<Allocation> {
        const NEW_BLOCK_SIZE_SHIFT_MAX: u32 = 3;

        let heap_budget = allocator
            .get_heap_budget(allocator.memory_type_index_to_heap_index(self.memory_type_index));
        let free_memory = heap_budget.budget.saturating_sub(heap_budget.usage);

        let can_fallback_to_dedicated = !self.explicit_block_size;
        let can_create_new_block = free_memory >= size || !can_fallback_to_dedicated;

        // Early reject: requested allocation size is larger that maximum block size for this block vector.
        if size > self.preferred_block_size {
            return Err(OUT_OF_DEVICE_MEMORY);
        }

        // 1. Search existing allocations. Try to allocate.
        let is_host_visible = allocator
            .flags_of(self.memory_type_index)
            .contains(vk::MemoryPropertyFlags::HOST_VISIBLE);
        if is_host_visible {
            let is_mapping_allowed = create_info.has(HOST_ACCESS_BITS);
            // For non-mappable allocations, check blocks that are not mapped first.
            // For mappable allocations, check blocks that are already mapped first.
            // This way, having many blocks, we will separate mappable and non-mappable allocations,
            // hopefully limiting the number of blocks that are mapped, which will help tools like RenderDoc.
            for mapping_i in 0..2 {
                // Forward order in blocks - prefer blocks with smallest amount of free space.
                for block in blocks.iter_mut() {
                    let is_block_mapped = block.memory.get_mapped_data() != 0;
                    if (mapping_i == 0) == (is_mapping_allowed == is_block_mapped)
                        && let Ok(allocation) = self.allocate_from_block(
                            allocator,
                            block,
                            size,
                            alignment,
                            create_info,
                            suballoc_type,
                        )
                    {
                        Self::incrementally_sort_blocks(blocks);
                        return Ok(allocation);
                    }
                }
            }
        } else {
            // Forward order in blocks - prefer blocks with smallest amount of free space.
            for block in blocks.iter_mut() {
                if let Ok(allocation) = self.allocate_from_block(
                    allocator,
                    block,
                    size,
                    alignment,
                    create_info,
                    suballoc_type,
                ) {
                    Self::incrementally_sort_blocks(blocks);
                    return Ok(allocation);
                }
            }
        }

        // 2. Try to create new block.
        if can_create_new_block {
            // Calculate optimal size for new block.
            let mut new_block_size = self.preferred_block_size;
            let mut new_block_size_shift = 0;

            if !self.explicit_block_size {
                // Allocate 1/8, 1/4, 1/2 as first blocks.
                let max_existing_block_size = Self::calc_max_block_size(blocks);
                for _ in 0..NEW_BLOCK_SIZE_SHIFT_MAX {
                    let smaller_new_block_size = new_block_size / 2;
                    if smaller_new_block_size > max_existing_block_size
                        && smaller_new_block_size >= size * 2
                    {
                        new_block_size = smaller_new_block_size;
                        new_block_size_shift += 1;
                    } else {
                        break;
                    }
                }
            }

            let mut create = |new_block_size| {
                if new_block_size <= free_memory || !can_fallback_to_dedicated {
                    self.create_block(allocator, blocks, new_block_size)
                } else {
                    Err(OUT_OF_DEVICE_MEMORY)
                }
            };
            let mut result = create(new_block_size);
            // Allocation of this size failed? Try 1/2, 1/4, 1/8 of preferred_block_size.
            if !self.explicit_block_size {
                while result.is_err() && new_block_size_shift < NEW_BLOCK_SIZE_SHIFT_MAX {
                    let smaller_new_block_size = new_block_size / 2;
                    if smaller_new_block_size < size {
                        break;
                    }
                    new_block_size = smaller_new_block_size;
                    new_block_size_shift += 1;
                    result = create(new_block_size);
                }
            }

            if let Ok(new_block_index) = result {
                // Allocation from new block failed, possibly due to alignment.
                let allocation = self
                    .allocate_from_block(
                        allocator,
                        &mut blocks[new_block_index],
                        size,
                        alignment,
                        create_info,
                        suballoc_type,
                    )
                    .map_err(|_| OUT_OF_DEVICE_MEMORY)?;
                Self::incrementally_sort_blocks(blocks);
                return Ok(allocation);
            }
        }

        Err(OUT_OF_DEVICE_MEMORY)
    }

    fn free(&self, allocator: &Allocator, allocation: &Allocation, from: &BlockAllocation) {
        let heap_index = allocator.memory_type_index_to_heap_index(self.memory_type_index);
        let heap_budget = allocator.get_heap_budget(heap_index);
        let budget_exceeded = heap_budget.usage >= heap_budget.budget;

        // Scope for lock.
        let block_to_delete = {
            let mut blocks = lock(&self.blocks);
            let mut block_to_delete = None;

            if allocation.persistent_map {
                from.block.unmap(allocator);
            }

            let had_empty_block_before_free = blocks.iter().any(|block| block.metadata.is_empty());
            let index = blocks
                .iter()
                .position(|block| Arc::ptr_eq(&block.memory, &from.block))
                .expect("an allocation's block lives as long as it does");
            blocks[index].metadata.free(from.alloc_handle);
            from.block.post_free(allocator);

            // The block became empty after this deallocation.
            if blocks[index].metadata.is_empty() {
                // Already had empty block. We don't want to have two, so delete this one.
                if had_empty_block_before_free || budget_exceeded {
                    block_to_delete = Some(blocks.remove(index));
                }
                // else: We now have one empty block - leave it. A hysteresis to avoid allocating whole block back and forth.
            }
            // The block didn't become empty, but we have another empty block - find and free that one.
            // (This is optional, heuristics.)
            else if had_empty_block_before_free
                && blocks.last().is_some_and(|block| block.metadata.is_empty())
            {
                block_to_delete = blocks.pop();
            }

            Self::incrementally_sort_blocks(&mut blocks);

            allocator.budget.remove_allocation(heap_index, allocation.size);
            block_to_delete
        };

        // Destruction of a free block. Deferred until this point, outside of mutex
        // lock, for performance reason.
        if let Some(block) = block_to_delete {
            allocator.free_vulkan_memory(
                self.memory_type_index,
                block.metadata.get_size(),
                block.memory.memory,
            );
        }
    }

    fn calc_max_block_size(blocks: &[Block]) -> vk::DeviceSize {
        blocks.iter().map(|block| block.metadata.get_size()).max().unwrap_or(0)
    }

    fn incrementally_sort_blocks(blocks: &mut [Block]) {
        // Bubble sort only until first swap.
        for i in 1..blocks.len() {
            if blocks[i - 1].metadata.get_sum_free_size() > blocks[i].metadata.get_sum_free_size() {
                blocks.swap(i - 1, i);
                return;
            }
        }
    }

    /// With `CommitAllocationRequest`
    fn allocate_from_block(
        self: &Arc<Self>,
        allocator: &Allocator,
        block: &mut Block,
        size: vk::DeviceSize,
        alignment: vk::DeviceSize,
        create_info: &AllocationCreateInfo,
        suballoc_type: SuballocationType,
    ) -> VkResult<Allocation> {
        let request = block
            .metadata
            .create_allocation_request(size, alignment, suballoc_type, create_info.flags)
            .ok_or(OUT_OF_DEVICE_MEMORY)?;

        let persistent_map = create_info.has(ALLOCATION_CREATE_MAPPED_BIT);
        block.memory.post_alloc();
        // Allocate from the block.
        let mapped_data =
            if persistent_map { block.memory.map(allocator)? + request.offset as usize } else { 0 };

        block.metadata.alloc(&request);
        allocator.budget.add_allocation(
            allocator.memory_type_index_to_heap_index(self.memory_type_index),
            request.size,
        );
        Ok(Allocation {
            kind: AllocationKind::Block(BlockAllocation {
                vector: Arc::clone(self),
                block: Arc::clone(&block.memory),
                alloc_handle: request.alloc_handle,
            }),
            memory: block.memory.memory,
            offset: request.offset,
            // Not size, as actual allocation size may be larger than requested!
            size: request.size,
            memory_type_index: self.memory_type_index,
            persistent_map,
            map_count: 0,
            mapped_data,
            user_data: create_info.user_data,
        })
    }

    fn create_block(
        &self,
        allocator: &Allocator,
        blocks: &mut Vec<Block>,
        block_size: vk::DeviceSize,
    ) -> VkResult<usize> {
        // Every standalone block can potentially contain a buffer with VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT - always enable
        // the feature.
        let mut alloc_flags_info =
            vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let mut alloc_info = vk::MemoryAllocateInfo::default()
            .memory_type_index(self.memory_type_index)
            .allocation_size(block_size);
        if allocator.use_khr_buffer_device_address {
            alloc_info = alloc_info.push_next(&mut alloc_flags_info);
        }

        let memory = allocator.allocate_vulkan_memory(&alloc_info)?;

        // New VkDeviceMemory successfully created.
        blocks.push(Block {
            memory: Arc::new(DeviceMemoryBlock {
                memory,
                size: block_size,
                map_and_bind: Mutex::default(),
            }),
            metadata: BlockMetadataTlsf::new(self.buffer_image_granularity, block_size),
        });
        Ok(blocks.len() - 1)
    }
}

/// `VmaAllocation_T::BlockAllocation`
struct BlockAllocation {
    vector: Arc<BlockVector>,
    block: Arc<DeviceMemoryBlock>,
    alloc_handle: BlockIndex,
}

enum AllocationKind {
    Block(BlockAllocation),
    Dedicated,
}

/// `VmaAllocation_T`: memory for one resource. It has to be given back with [`Allocator::free_memory`].
///
/// What `VmaAllocationInfo` and `VmaAllocationInfo2` say of it is in its functions.
pub struct Allocation {
    kind: AllocationKind,
    memory: vk::DeviceMemory,
    offset: vk::DeviceSize,
    size: vk::DeviceSize,
    memory_type_index: u32,
    persistent_map: bool,
    /// Reference counter for [`Allocator::map_memory`]
    map_count: u32,
    /// The address of this part, 0 when it is not mapped.
    mapped_data: usize,
    user_data: u64,
}

impl fmt::Debug for Allocation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Allocation")
            .field("memory", &self.memory)
            .field("offset", &self.offset)
            .field("size", &self.size)
            .field("memory_type_index", &self.memory_type_index)
            .finish_non_exhaustive()
    }
}

impl Allocation {
    pub const fn memory(&self) -> vk::DeviceMemory {
        self.memory
    }

    pub const fn offset(&self) -> vk::DeviceSize {
        self.offset
    }

    pub const fn size(&self) -> vk::DeviceSize {
        self.size
    }

    pub const fn memory_type(&self) -> u32 {
        self.memory_type_index
    }

    /// The size of the memory that this is a part of.
    pub fn block_size(&self) -> vk::DeviceSize {
        match &self.kind {
            AllocationKind::Block(from) => from.block.size,
            AllocationKind::Dedicated => self.size,
        }
    }

    pub const fn is_dedicated(&self) -> bool {
        matches!(self.kind, AllocationKind::Dedicated)
    }

    /// Null when it is not mapped.
    pub const fn mapped_data(&self) -> *mut u8 {
        self.mapped_data as *mut u8
    }

    pub const fn user_data(&self) -> u64 {
        self.user_data
    }
}

/// `VmaCurrentBudgetData`, of one heap
#[derive(Default)]
struct HeapBudget {
    block_count: AtomicU32,
    allocation_count: AtomicU32,
    block_bytes: AtomicU64,
    allocation_bytes: AtomicU64,
}

/// What the driver said last of a heap
#[derive(Clone, Copy, Default)]
struct FetchedBudget {
    vulkan_usage: vk::DeviceSize,
    vulkan_budget: vk::DeviceSize,
    block_bytes_at_budget_fetch: vk::DeviceSize,
}

/// `VmaCurrentBudgetData`
struct CurrentBudgetData {
    heaps: Vec<HeapBudget>,
    operations_since_budget_fetch: AtomicU32,
    /// `m_BudgetMutex` and what it guards
    fetched: RwLock<Vec<FetchedBudget>>,
}

impl CurrentBudgetData {
    fn add_allocation(&self, heap_index: usize, allocation_size: vk::DeviceSize) {
        let heap = &self.heaps[heap_index];
        heap.allocation_bytes.fetch_add(allocation_size, Ordering::SeqCst);
        heap.allocation_count.fetch_add(1, Ordering::SeqCst);
        self.operations_since_budget_fetch.fetch_add(1, Ordering::SeqCst);
    }

    fn remove_allocation(&self, heap_index: usize, allocation_size: vk::DeviceSize) {
        let heap = &self.heaps[heap_index];
        heap.allocation_bytes.fetch_sub(allocation_size, Ordering::SeqCst);
        heap.allocation_count.fetch_sub(1, Ordering::SeqCst);
        self.operations_since_budget_fetch.fetch_add(1, Ordering::SeqCst);
    }
}

/// What memory is allocated for: `dedicatedBuffer`, `dedicatedImage`, `dedicatedBufferImageUsage` and `suballocType`
#[derive(Clone, Copy)]
struct Resource {
    buffer: vk::Buffer,
    image: vk::Image,
    usage: BufferImageUsage,
    suballoc_type: SuballocationType,
}

/// `VmaAllocator_T`
pub struct Allocator {
    dld: &'static DeviceDispatch,
    physical_device: vk::PhysicalDevice,
    use_ext_memory_budget: bool,
    use_khr_buffer_device_address: bool,
    limits: vk::PhysicalDeviceLimits,
    mem_props: vk::PhysicalDeviceMemoryProperties,
    /// Each bit (1 << i) is set if HeapSizeLimit is enabled for that heap, so cannot allocate more than the heap size.
    heap_size_limit_mask: u32,
    /// All memory types without those that need AMD's feature for coherent device memory
    global_memory_type_bits: u32,
    preferred_large_heap_block_size: vk::DeviceSize,
    device_memory_count: AtomicU32,
    budget: CurrentBudgetData,
    /// Default pools, for each supported memory type.
    block_vectors: Vec<Option<Arc<BlockVector>>>,
    pools: RwLock<Vec<Arc<BlockVector>>>,
    /// `m_DedicatedAllocations`, of which only the sums are asked for: for each memory type, with those of the pools.
    dedicated_allocations: Mutex<Vec<Statistics>>,
}

impl Allocator {
    /// `vmaCreateAllocator`
    pub fn new(create_info: &AllocatorCreateInfo) -> Self {
        let instance = &create_info.dld.instance.instance;
        // SAFETY: the physical device is of this instance.
        let (limits, mut mem_props) = unsafe {
            (
                instance.get_physical_device_properties(create_info.physical_device).limits,
                instance.get_physical_device_memory_properties(create_info.physical_device),
            )
        };

        // Exclude memory types that have VK_MEMORY_PROPERTY_DEVICE_COHERENT_BIT_AMD.
        let mut global_memory_type_bits = u32::MAX;
        for (index, memory_type) in mem_props.memory_types_as_slice().iter().enumerate() {
            if memory_type.property_flags.contains(vk::MemoryPropertyFlags::DEVICE_COHERENT_AMD) {
                global_memory_type_bits &= !(1 << index);
            }
        }

        let heap_count = mem_props.memory_heap_count as usize;
        let mut heap_size_limit_mask = 0;
        for (index, heap) in mem_props.memory_heaps[..heap_count].iter_mut().enumerate() {
            let limit = create_info.heap_size_limits[index];
            if limit != vk::WHOLE_SIZE {
                heap_size_limit_mask |= 1 << index;
                heap.size = heap.size.min(limit);
            }
        }

        let mut allocator = Self {
            dld: create_info.dld,
            physical_device: create_info.physical_device,
            use_ext_memory_budget: create_info.memory_budget,
            use_khr_buffer_device_address: create_info.buffer_device_address,
            limits,
            mem_props,
            heap_size_limit_mask,
            global_memory_type_bits,
            preferred_large_heap_block_size: create_info.preferred_large_heap_block_size,
            device_memory_count: AtomicU32::new(0),
            budget: CurrentBudgetData {
                heaps: (0..heap_count).map(|_| HeapBudget::default()).collect(),
                operations_since_budget_fetch: AtomicU32::new(0),
                fetched: RwLock::new(vec![FetchedBudget::default(); heap_count]),
            },
            block_vectors: Vec::new(),
            pools: RwLock::default(),
            dedicated_allocations: Mutex::new(vec![
                Statistics::default();
                mem_props.memory_type_count as usize
            ]),
        };
        allocator.block_vectors = (0..mem_props.memory_type_count)
            .map(|index| {
                // Create only supported types
                (global_memory_type_bits & (1 << index) != 0)
                    .then(|| Arc::new(allocator.new_block_vector(index, 0)))
            })
            .collect();

        // `Init`
        if allocator.use_ext_memory_budget {
            allocator.update_vulkan_budget();
        }
        allocator
    }

    /// The constructor's arguments for a `VmaBlockVector` of a default pool, and `VmaPool_T`'s for one of its own. A block size of
    /// 0 is the preferred one, and not explicit.
    fn new_block_vector(&self, memory_type_index: u32, block_size: vk::DeviceSize) -> BlockVector {
        BlockVector {
            memory_type_index,
            preferred_block_size: if block_size != 0 {
                block_size
            } else {
                self.calc_preferred_block_size(memory_type_index)
            },
            buffer_image_granularity: self.limits.buffer_image_granularity.max(1),
            explicit_block_size: block_size != 0,
            min_allocation_alignment: self.get_memory_type_min_alignment(memory_type_index),
            blocks: Mutex::default(),
        }
    }

    /// `vmaDestroyPool` for each pool, and `vmaDestroyAllocator`: gives all blocks back. Nothing may be allocated from them any
    /// more.
    pub fn destroy(&self) {
        let pools =
            std::mem::take(&mut *self.pools.write().unwrap_or_else(PoisonError::into_inner));
        for vector in pools.iter().chain(self.block_vectors.iter().flatten()) {
            for block in lock(&vector.blocks).drain(..).rev() {
                self.free_vulkan_memory(
                    vector.memory_type_index,
                    block.metadata.get_size(),
                    block.memory.memory,
                );
            }
        }
    }

    /// `vmaGetMemoryProperties`
    pub const fn get_memory_properties(&self) -> &vk::PhysicalDeviceMemoryProperties {
        &self.mem_props
    }

    const fn flags_of(&self, memory_type_index: u32) -> vk::MemoryPropertyFlags {
        self.mem_props.memory_types[memory_type_index as usize].property_flags
    }

    const fn memory_type_index_to_heap_index(&self, memory_type_index: u32) -> usize {
        self.mem_props.memory_types[memory_type_index as usize].heap_index as usize
    }

    fn is_memory_type_non_coherent(&self, memory_type_index: u32) -> bool {
        self.flags_of(memory_type_index)
            & (vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT)
            == vk::MemoryPropertyFlags::HOST_VISIBLE
    }

    /// Minimum alignment for all allocations in specific memory type.
    fn get_memory_type_min_alignment(&self, memory_type_index: u32) -> vk::DeviceSize {
        if self.is_memory_type_non_coherent(memory_type_index) {
            self.limits.non_coherent_atom_size.max(1)
        } else {
            1
        }
    }

    /// `vmaGetAllocationMemoryProperties`
    pub const fn get_allocation_memory_properties(
        &self,
        allocation: &Allocation,
    ) -> vk::MemoryPropertyFlags {
        self.flags_of(allocation.memory_type_index)
    }

    fn calc_preferred_block_size(&self, memory_type_index: u32) -> vk::DeviceSize {
        let heap_index = self.memory_type_index_to_heap_index(memory_type_index);
        let heap_size = self.mem_props.memory_heaps[heap_index].size;
        let is_small_heap = heap_size <= SMALL_HEAP_MAX_SIZE;
        if is_small_heap { heap_size / 8 } else { self.preferred_large_heap_block_size }
            .next_multiple_of(32)
    }

    fn allocate_memory_of_type(
        &self,
        block_vector: &Arc<BlockVector>,
        size: vk::DeviceSize,
        alignment: vk::DeviceSize,
        mut dedicated_preferred: bool,
        resource: &Resource,
        create_info: &AllocationCreateInfo,
    ) -> VkResult<Allocation> {
        let memory_type_index = block_vector.memory_type_index;
        let mut final_create_info = *create_info;
        self.calc_mem_type_params(&mut final_create_info, memory_type_index, size)?;

        if final_create_info.has(ALLOCATION_CREATE_DEDICATED_MEMORY_BIT) {
            return self.allocate_dedicated_memory(
                size,
                memory_type_index,
                &final_create_info,
                resource,
            );
        }

        // Only a pool has an explicit block size.
        let can_allocate_dedicated = !block_vector.explicit_block_size;

        if can_allocate_dedicated {
            // Heuristics: Allocate dedicated memory if requested size if greater than half of preferred block size.
            if size > block_vector.preferred_block_size / 2 {
                dedicated_preferred = true;
            }
            // Protection against creating each allocation as dedicated when we reach or exceed heap size/budget,
            // which can quickly deplete maxMemoryAllocationCount: Don't prefer dedicated allocations when above
            // 3/4 of the maximum allocation count.
            let max_memory_allocation_count = self.limits.max_memory_allocation_count;
            if max_memory_allocation_count < u32::MAX / 4
                && self.device_memory_count.load(Ordering::SeqCst)
                    > max_memory_allocation_count * 3 / 4
            {
                dedicated_preferred = false;
            }

            if dedicated_preferred
                && let Ok(allocation) = self.allocate_dedicated_memory(
                    size,
                    memory_type_index,
                    &final_create_info,
                    resource,
                )
            {
                return Ok(allocation);
            }
        }

        let result = block_vector.allocate(
            self,
            size,
            alignment,
            &final_create_info,
            resource.suballoc_type,
        );
        if result.is_err() && can_allocate_dedicated && !dedicated_preferred {
            // Try dedicated memory.
            return self.allocate_dedicated_memory(
                size,
                memory_type_index,
                &final_create_info,
                resource,
            );
        }
        result
    }

    /// With `AllocateDedicatedMemoryPage`
    fn allocate_dedicated_memory(
        &self,
        size: vk::DeviceSize,
        memory_type_index: u32,
        create_info: &AllocationCreateInfo,
        resource: &Resource,
    ) -> VkResult<Allocation> {
        let mut dedicated_alloc_info = vk::MemoryDedicatedAllocateInfo::default()
            .buffer(resource.buffer)
            .image(resource.image);
        let mut alloc_flags_info =
            vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let mut alloc_info = vk::MemoryAllocateInfo::default()
            .memory_type_index(memory_type_index)
            .allocation_size(size);
        let has_buffer = resource.buffer != vk::Buffer::null();
        let has_image = resource.image != vk::Image::null();
        if has_buffer || has_image {
            alloc_info = alloc_info.push_next(&mut dedicated_alloc_info);
        }
        if self.use_khr_buffer_device_address {
            let can_contain_buffer_with_device_address = if has_buffer {
                resource.usage == BufferImageUsage::UNKNOWN
                    || resource.usage.contains(vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS)
            } else {
                !has_image
            };
            if can_contain_buffer_with_device_address {
                alloc_info = alloc_info.push_next(&mut alloc_flags_info);
            }
        }

        let memory = self.allocate_vulkan_memory(&alloc_info)?;

        let persistent_map = create_info.has(ALLOCATION_CREATE_MAPPED_BIT);
        let mut mapped_data = 0;
        if persistent_map {
            match self.map_device_memory(memory) {
                Ok(address) => mapped_data = address,
                Err(result) => {
                    self.free_vulkan_memory(memory_type_index, size, memory);
                    return Err(result);
                }
            }
        }

        self.budget.add_allocation(self.memory_type_index_to_heap_index(memory_type_index), size);
        let statistics = &mut lock(&self.dedicated_allocations)[memory_type_index as usize];
        statistics.block_count += 1;
        statistics.block_bytes += size;
        statistics.allocation_count += 1;
        statistics.allocation_bytes += size;
        Ok(Allocation {
            kind: AllocationKind::Dedicated,
            memory,
            offset: 0,
            size,
            memory_type_index,
            persistent_map,
            map_count: 0,
            mapped_data,
            user_data: create_info.user_data,
        })
    }

    /// `GetBufferMemoryRequirements`: with whether memory of its own is required, and whether it is preferred
    fn get_buffer_memory_requirements(
        &self,
        buffer: vk::Buffer,
    ) -> (vk::MemoryRequirements, bool, bool) {
        let info = vk::BufferMemoryRequirementsInfo2::default().buffer(buffer);
        let mut dedicated = vk::MemoryDedicatedRequirements::default();
        let mut requirements = vk::MemoryRequirements2::default().push_next(&mut dedicated);
        // SAFETY: the buffer is alive, and the chain lives through the call.
        unsafe { self.dld.device.get_buffer_memory_requirements2(&info, &mut requirements) };
        let requirements = requirements.memory_requirements;
        (
            requirements,
            dedicated.requires_dedicated_allocation != vk::FALSE,
            dedicated.prefers_dedicated_allocation != vk::FALSE,
        )
    }

    /// `GetImageMemoryRequirements`: as for buffers
    fn get_image_memory_requirements(
        &self,
        image: vk::Image,
    ) -> (vk::MemoryRequirements, bool, bool) {
        let info = vk::ImageMemoryRequirementsInfo2::default().image(image);
        let mut dedicated = vk::MemoryDedicatedRequirements::default();
        let mut requirements = vk::MemoryRequirements2::default().push_next(&mut dedicated);
        // SAFETY: the image is alive, and the chain lives through the call.
        unsafe { self.dld.device.get_image_memory_requirements2(&info, &mut requirements) };
        let requirements = requirements.memory_requirements;
        (
            requirements,
            dedicated.requires_dedicated_allocation != vk::FALSE,
            dedicated.prefers_dedicated_allocation != vk::FALSE,
        )
    }

    /// `FindMemoryTypeIndex`, with `FindMemoryPreferences`
    fn find_memory_type_index_for_usage(
        &self,
        mut memory_type_bits: u32,
        create_info: &AllocationCreateInfo,
        usage: BufferImageUsage,
    ) -> VkResult<u32> {
        type Flags = vk::MemoryPropertyFlags;

        memory_type_bits &= self.global_memory_type_bits;
        if create_info.memory_type_bits != 0 {
            memory_type_bits &= create_info.memory_type_bits;
        }

        let mut required_flags = create_info.required_flags;
        let mut preferred_flags = create_info.preferred_flags;
        let mut not_preferred_flags = Flags::empty();
        if create_info.usage != MemoryUsage::Unknown {
            // These usages are only for functions that know the details of the created resource.
            if usage == BufferImageUsage::UNKNOWN {
                return Err(vk::Result::ERROR_FEATURE_NOT_PRESENT);
            }
            let prefer_host = create_info.usage == MemoryUsage::AutoPreferHost;

            // CPU random access - e.g. a buffer written to or transferred from GPU to read back on CPU.
            if create_info.has(ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT) {
                // Prefer cached. Cannot require it, because some platforms don't have it (e.g. Raspberry Pi - see #362)!
                preferred_flags |= Flags::HOST_CACHED;
                // Always CPU memory.
                required_flags |= Flags::HOST_VISIBLE;
            } else {
                // CPU sequential write - may be CPU or host-visible GPU memory, uncached and write-combined.
                if create_info.has(ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT) {
                    // Want uncached and write-combined.
                    not_preferred_flags |= Flags::HOST_CACHED;
                    required_flags |= Flags::HOST_VISIBLE;
                }
                // Whether the GPU accesses it directly only matters without a preference (`VMA_MEMORY_USAGE_AUTO`).
                if prefer_host {
                    not_preferred_flags |= Flags::DEVICE_LOCAL;
                } else {
                    preferred_flags |= Flags::DEVICE_LOCAL;
                }
            }
        }
        // Avoid DEVICE_COHERENT unless explicitly requested.
        if !(create_info.required_flags | create_info.preferred_flags)
            .intersects(Flags::DEVICE_COHERENT_AMD | Flags::DEVICE_UNCACHED_AMD)
        {
            not_preferred_flags |= Flags::DEVICE_UNCACHED_AMD;
        }

        let mut memory_type_index = None;
        let mut min_cost = u32::MAX;
        for (index, memory_type) in self.mem_props.memory_types_as_slice().iter().enumerate() {
            let curr_flags = memory_type.property_flags;
            // This memory type is acceptable according to memory_type_bits bitmask, and contains required_flags.
            if memory_type_bits & (1 << index) != 0 && curr_flags.contains(required_flags) {
                // Calculate cost as number of bits from preferred_flags not present in this memory type.
                let curr_cost = (preferred_flags & !curr_flags).as_raw().count_ones()
                    + (curr_flags & not_preferred_flags).as_raw().count_ones();
                // Remember memory type with lowest cost.
                if curr_cost < min_cost {
                    memory_type_index = Some(index as u32);
                    if curr_cost == 0 {
                        break;
                    }
                    min_cost = curr_cost;
                }
            }
        }
        memory_type_index.ok_or(vk::Result::ERROR_FEATURE_NOT_PRESENT)
    }

    fn calc_mem_type_params(
        &self,
        create_info: &mut AllocationCreateInfo,
        memory_type_index: u32,
        size: vk::DeviceSize,
    ) -> VkResult<()> {
        // If memory type is not HOST_VISIBLE, disable MAPPED.
        if !self.flags_of(memory_type_index).contains(vk::MemoryPropertyFlags::HOST_VISIBLE) {
            create_info.flags &= !ALLOCATION_CREATE_MAPPED_BIT;
        }

        if create_info.has(ALLOCATION_CREATE_DEDICATED_MEMORY_BIT)
            && create_info.has(ALLOCATION_CREATE_WITHIN_BUDGET_BIT)
        {
            let heap_budget =
                self.get_heap_budget(self.memory_type_index_to_heap_index(memory_type_index));
            if heap_budget.usage + size > heap_budget.budget {
                return Err(OUT_OF_DEVICE_MEMORY);
            }
        }
        Ok(())
    }

    /// `CalcAllocationParams`. `pool` is the vector of the pool, when there is one.
    fn calc_allocation_params(
        create_info: &mut AllocationCreateInfo,
        dedicated_required: bool,
        pool: Option<&BlockVector>,
    ) -> VkResult<()> {
        if dedicated_required {
            create_info.flags |= ALLOCATION_CREATE_DEDICATED_MEMORY_BIT;
        }

        // Such a pool doesn't support dedicated allocations.
        if pool.is_some_and(|pool| pool.explicit_block_size)
            && create_info.has(ALLOCATION_CREATE_DEDICATED_MEMORY_BIT)
        {
            return Err(vk::Result::ERROR_FEATURE_NOT_PRESENT);
        }

        // Non-auto USAGE values imply HOST_ACCESS flags.
        // Which specific flag is used doesn't matter. They change things only when used with VMA_MEMORY_USAGE_AUTO*.
        // Here they say which blocks are searched first.
        if create_info.usage == MemoryUsage::Unknown && !create_info.has(HOST_ACCESS_BITS) {
            create_info.flags |= ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT;
        }
        Ok(())
    }

    /// `VmaAllocator_T::AllocateMemory`
    fn allocate_memory_for(
        &self,
        requirements: &vk::MemoryRequirements,
        requires_dedicated_allocation: bool,
        prefers_dedicated_allocation: bool,
        resource: &Resource,
        create_info: &AllocationCreateInfo,
    ) -> VkResult<Allocation> {
        if requirements.size == 0 {
            return Err(vk::Result::ERROR_INITIALIZATION_FAILED);
        }

        let pool = create_info.pool.map(|Pool(index)| {
            Arc::clone(&self.pools.read().unwrap_or_else(PoisonError::into_inner)[index])
        });
        let mut create_info = *create_info;
        Self::calc_allocation_params(
            &mut create_info,
            requires_dedicated_allocation,
            pool.as_deref(),
        )?;

        if let Some(block_vector) = pool {
            return self.allocate_memory_of_type(
                &block_vector,
                requirements.size,
                requirements.alignment,
                prefers_dedicated_allocation,
                resource,
                &create_info,
            );
        }

        // Bit mask of memory Vulkan types acceptable for this allocation.
        let mut memory_type_bits = requirements.memory_type_bits;
        // Can't find any single memory type matching requirements: the error is ERROR_FEATURE_NOT_PRESENT.
        let mut memory_type_index =
            self.find_memory_type_index_for_usage(memory_type_bits, &create_info, resource.usage)?;
        loop {
            let block_vector = self.block_vectors[memory_type_index as usize]
                .as_ref()
                .expect("only supported memory types are found");
            if let Ok(allocation) = self.allocate_memory_of_type(
                block_vector,
                requirements.size,
                requirements.alignment,
                requires_dedicated_allocation || prefers_dedicated_allocation,
                resource,
                &create_info,
            ) {
                return Ok(allocation);
            }

            // Remove old memory_type_index from list of possibilities.
            memory_type_bits &= !(1 << memory_type_index);
            // Find alternative memory_type_index.
            // No other matching memory type index could be found: not that error, because we already failed to allocate once.
            memory_type_index = self
                .find_memory_type_index_for_usage(memory_type_bits, &create_info, resource.usage)
                .map_err(|_| OUT_OF_DEVICE_MEMORY)?;
        }
    }

    /// `vmaFreeMemory`
    pub fn free_memory(&self, allocation: Allocation) {
        match &allocation.kind {
            AllocationKind::Block(from) => from.vector.free(self, &allocation, from),
            AllocationKind::Dedicated => self.free_dedicated_memory(&allocation),
        }
    }

    /// `vmaCalculateStatistics`, one for each memory type.
    pub fn calculate_statistics(&self) -> Vec<Statistics> {
        let mut statistics = lock(&self.dedicated_allocations).clone();
        let pools = self.pools.read().unwrap_or_else(PoisonError::into_inner);
        for vector in self.block_vectors.iter().flatten().chain(pools.iter()) {
            let of_type = &mut statistics[vector.memory_type_index as usize];
            for block in lock(&vector.blocks).iter() {
                let metadata = &block.metadata;
                of_type.block_count += 1;
                of_type.block_bytes += metadata.get_size();
                of_type.allocation_count += metadata.get_allocation_count() as u32;
                of_type.allocation_bytes += metadata.get_size() - metadata.get_sum_free_size();
            }
        }
        statistics
    }

    /// `vmaGetHeapBudgets`, one for each heap.
    pub fn get_heap_budgets(&self) -> Vec<Budget> {
        (0..self.budget.heaps.len()).map(|heap_index| self.get_heap_budget(heap_index)).collect()
    }

    /// `GetHeapBudgets`, for one heap
    fn get_heap_budget(&self, heap_index: usize) -> Budget {
        let heap = &self.budget.heaps[heap_index];
        let heap_size = self.mem_props.memory_heaps[heap_index].size;
        let get_statistics = || Statistics {
            block_count: heap.block_count.load(Ordering::SeqCst),
            allocation_count: heap.allocation_count.load(Ordering::SeqCst),
            block_bytes: heap.block_bytes.load(Ordering::SeqCst),
            allocation_bytes: heap.allocation_bytes.load(Ordering::SeqCst),
        };
        if self.use_ext_memory_budget {
            if self.budget.operations_since_budget_fetch.load(Ordering::SeqCst) >= 30 {
                self.update_vulkan_budget(); // Outside of mutex lock
            }
            let fetched =
                self.budget.fetched.read().unwrap_or_else(PoisonError::into_inner)[heap_index];
            let statistics = get_statistics();
            Budget {
                statistics,
                usage: (fetched.vulkan_usage + statistics.block_bytes)
                    .saturating_sub(fetched.block_bytes_at_budget_fetch),
                // Have to take MIN with heap size because explicit HeapSizeLimit is included in it.
                budget: fetched.vulkan_budget.min(heap_size),
            }
        } else {
            let statistics = get_statistics();
            Budget {
                statistics,
                usage: statistics.block_bytes,
                budget: heap_size * 8 / 10, // 80% heuristics.
            }
        }
    }

    /// `vmaCreatePool`, with no minimum or maximum of blocks
    pub fn create_pool(&self, memory_type: u32, block_size: vk::DeviceSize) -> VkResult<Pool> {
        // Memory type index out of range or forbidden.
        if memory_type >= self.mem_props.memory_type_count
            || self.global_memory_type_bits & (1 << memory_type) == 0
        {
            return Err(vk::Result::ERROR_FEATURE_NOT_PRESENT);
        }
        let vector = Arc::new(self.new_block_vector(memory_type, block_size));
        let mut pools = self.pools.write().unwrap_or_else(PoisonError::into_inner);
        pools.push(vector);
        Ok(Pool(pools.len() - 1))
    }

    fn allocate_vulkan_memory(
        &self,
        allocate_info: &vk::MemoryAllocateInfo<'_>,
    ) -> VkResult<vk::DeviceMemory> {
        let heap_index = self.memory_type_index_to_heap_index(allocate_info.memory_type_index);
        let heap_size = self.mem_props.memory_heaps[heap_index].size;
        let size = allocate_info.allocation_size;

        if size > heap_size {
            return Err(OUT_OF_DEVICE_MEMORY);
        }

        let prev_device_memory_count = self.device_memory_count.fetch_add(1, Ordering::SeqCst);
        if prev_device_memory_count >= self.limits.max_memory_allocation_count {
            self.device_memory_count.fetch_sub(1, Ordering::SeqCst);
            return Err(vk::Result::ERROR_TOO_MANY_OBJECTS);
        }

        let heap = &self.budget.heaps[heap_index];
        // HeapSizeLimit is in effect for this heap.
        if self.heap_size_limit_mask & (1 << heap_index) != 0 {
            let mut block_bytes = heap.block_bytes.load(Ordering::SeqCst);
            loop {
                let block_bytes_after_allocation = block_bytes + size;
                if block_bytes_after_allocation > heap_size {
                    self.device_memory_count.fetch_sub(1, Ordering::SeqCst);
                    return Err(OUT_OF_DEVICE_MEMORY);
                }
                match heap.block_bytes.compare_exchange(
                    block_bytes,
                    block_bytes_after_allocation,
                    Ordering::SeqCst,
                    Ordering::SeqCst,
                ) {
                    Ok(_) => break,
                    Err(now) => block_bytes = now,
                }
            }
        } else {
            heap.block_bytes.fetch_add(size, Ordering::SeqCst);
        }
        heap.block_count.fetch_add(1, Ordering::SeqCst);

        // SAFETY: the info and its chain live through the call.
        let result = unsafe { self.dld.device.allocate_memory(allocate_info, None) };
        if result.is_ok() {
            self.budget.operations_since_budget_fetch.fetch_add(1, Ordering::SeqCst);
        } else {
            heap.block_count.fetch_sub(1, Ordering::SeqCst);
            heap.block_bytes.fetch_sub(size, Ordering::SeqCst);
            self.device_memory_count.fetch_sub(1, Ordering::SeqCst);
        }
        result
    }

    fn free_vulkan_memory(
        &self,
        memory_type_index: u32,
        size: vk::DeviceSize,
        memory: vk::DeviceMemory,
    ) {
        // SAFETY: nothing is bound to the memory any more. The Vulkan spec allows to free it while it is mapped.
        unsafe { self.dld.device.free_memory(memory, None) };

        let heap = &self.budget.heaps[self.memory_type_index_to_heap_index(memory_type_index)];
        heap.block_count.fetch_sub(1, Ordering::SeqCst);
        heap.block_bytes.fetch_sub(size, Ordering::SeqCst);

        self.device_memory_count.fetch_sub(1, Ordering::SeqCst);
    }

    /// `vkMapMemory` for the whole memory
    fn map_device_memory(&self, memory: vk::DeviceMemory) -> VkResult<usize> {
        // SAFETY: the memory is host visible, and is not mapped now.
        unsafe {
            self.dld.device.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
        }
        .map(|address| address as usize)
    }

    /// `vmaMapMemory`
    pub fn map_memory(&self, allocation: &mut Allocation) -> VkResult<*mut u8> {
        match &allocation.kind {
            AllocationKind::Block(from) => {
                allocation.mapped_data = from.block.map(self)? + allocation.offset as usize;
            }
            AllocationKind::Dedicated => {
                if allocation.map_count == 0 && !allocation.persistent_map {
                    allocation.mapped_data = self.map_device_memory(allocation.memory)?;
                }
            }
        }
        allocation.map_count += 1;
        Ok(allocation.mapped_data())
    }

    /// `vmaUnmapMemory`. The library asserts that `vmaMapMemory` was called before. the reference `MemoryCommit` also comes here for
    /// memory that was only made mapped: it stays so until it is freed.
    pub fn unmap_memory(&self, allocation: &mut Allocation) {
        if allocation.map_count == 0 {
            return;
        }
        allocation.map_count -= 1;
        let was_last = allocation.map_count == 0 && !allocation.persistent_map;
        if was_last {
            allocation.mapped_data = 0;
        }
        match &allocation.kind {
            AllocationKind::Block(from) => from.block.unmap(self),
            AllocationKind::Dedicated => {
                if was_last {
                    // SAFETY: the memory is mapped, and no one but the owner of the allocation has its address.
                    unsafe { self.dld.device.unmap_memory(allocation.memory) };
                }
            }
        }
    }

    /// `BindBufferMemory`
    fn bind_buffer_memory(&self, allocation: &Allocation, buffer: vk::Buffer) -> VkResult<()> {
        // This lock is important so that we don't call vkBind... and/or vkMap... simultaneously on the same VkDeviceMemory from
        // multiple threads.
        let _lock = match &allocation.kind {
            AllocationKind::Block(from) => Some(lock(&from.block.map_and_bind)),
            AllocationKind::Dedicated => None,
        };
        // SAFETY: the buffer has no memory yet, and this part of the memory is its own.
        unsafe { self.dld.device.bind_buffer_memory(buffer, allocation.memory, allocation.offset) }
    }

    /// `BindImageMemory`
    fn bind_image_memory(&self, allocation: &Allocation, image: vk::Image) -> VkResult<()> {
        // As for buffers.
        let _lock = match &allocation.kind {
            AllocationKind::Block(from) => Some(lock(&from.block.map_and_bind)),
            AllocationKind::Dedicated => None,
        };
        // SAFETY: the image has no memory yet, and this part of the memory is its own.
        unsafe { self.dld.device.bind_image_memory(image, allocation.memory, allocation.offset) }
    }

    fn free_dedicated_memory(&self, allocation: &Allocation) {
        let memory_type_index = allocation.memory_type_index;
        {
            let statistics = &mut lock(&self.dedicated_allocations)[memory_type_index as usize];
            statistics.block_count -= 1;
            statistics.block_bytes -= allocation.size;
            statistics.allocation_count -= 1;
            statistics.allocation_bytes -= allocation.size;
        }

        self.free_vulkan_memory(memory_type_index, allocation.size, allocation.memory);

        self.budget.remove_allocation(
            self.memory_type_index_to_heap_index(memory_type_index),
            allocation.size,
        );
    }

    fn get_flush_or_invalidate_range(
        &self,
        allocation: &Allocation,
        offset: vk::DeviceSize,
        size: vk::DeviceSize,
    ) -> Option<vk::MappedMemoryRange<'static>> {
        if size == 0 || !self.is_memory_type_non_coherent(allocation.memory_type_index) {
            return None;
        }
        let non_coherent_atom_size = self.limits.non_coherent_atom_size;
        let allocation_size = allocation.size;
        let mut range_offset = offset / non_coherent_atom_size * non_coherent_atom_size;
        let range_size = match &allocation.kind {
            AllocationKind::Dedicated => {
                if size == vk::WHOLE_SIZE {
                    allocation_size - range_offset
                } else {
                    (size + (offset - range_offset))
                        .next_multiple_of(non_coherent_atom_size)
                        .min(allocation_size - range_offset)
                }
            }
            AllocationKind::Block(from) => {
                // 1. Still within this allocation.
                let size = if size == vk::WHOLE_SIZE { allocation_size - offset } else { size };
                let range_size =
                    (size + (offset - range_offset)).next_multiple_of(non_coherent_atom_size);

                // 2. Adjust to whole block.
                range_offset += allocation.offset;
                range_size.min(from.block.size - range_offset)
            }
        };
        Some(
            vk::MappedMemoryRange::default()
                .memory(allocation.memory)
                .offset(range_offset)
                .size(range_size),
        )
    }

    /// `vmaFlushAllocation`
    pub fn flush_allocation(
        &self,
        allocation: &Allocation,
        offset: vk::DeviceSize,
        size: vk::DeviceSize,
    ) {
        if let Some(range) = self.get_flush_or_invalidate_range(allocation, offset, size) {
            // SAFETY: the memory is mapped, and the range lies in it. the upstream reference does not look at the result.
            let _ = unsafe { self.dld.device.flush_mapped_memory_ranges(&[range]) };
        }
    }

    /// `vmaInvalidateAllocation`
    pub fn invalidate_allocation(
        &self,
        allocation: &Allocation,
        offset: vk::DeviceSize,
        size: vk::DeviceSize,
    ) {
        if let Some(range) = self.get_flush_or_invalidate_range(allocation, offset, size) {
            // SAFETY: as for the flush.
            let _ = unsafe { self.dld.device.invalidate_mapped_memory_ranges(&[range]) };
        }
    }

    fn update_vulkan_budget(&self) {
        let mut budget_props = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut mem_props =
            vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget_props);
        // SAFETY: the physical device is of this instance and has the extension.
        unsafe {
            self.dld
                .instance
                .instance
                .get_physical_device_memory_properties2(self.physical_device, &mut mem_props);
        }

        let mut fetched = self.budget.fetched.write().unwrap_or_else(PoisonError::into_inner);
        for (heap_index, fetched) in fetched.iter_mut().enumerate() {
            let heap_size = self.mem_props.memory_heaps[heap_index].size;
            fetched.vulkan_usage = budget_props.heap_usage[heap_index];
            fetched.vulkan_budget = budget_props.heap_budget[heap_index];
            fetched.block_bytes_at_budget_fetch =
                self.budget.heaps[heap_index].block_bytes.load(Ordering::SeqCst);

            // Some bugged drivers return the budget incorrectly, e.g. 0 or much bigger than heap size.
            if fetched.vulkan_budget == 0 {
                fetched.vulkan_budget = heap_size * 8 / 10; // 80% heuristics.
            } else if fetched.vulkan_budget > heap_size {
                fetched.vulkan_budget = heap_size;
            }
            if fetched.vulkan_usage == 0 && fetched.block_bytes_at_budget_fetch > 0 {
                fetched.vulkan_usage = fetched.block_bytes_at_budget_fetch;
            }
        }
        self.budget.operations_since_budget_fetch.store(0, Ordering::SeqCst);
    }

    /// `vmaFindMemoryTypeIndex`
    pub fn find_memory_type_index(
        &self,
        memory_type_bits: u32,
        create_info: &AllocationCreateInfo,
    ) -> VkResult<u32> {
        self.find_memory_type_index_for_usage(
            memory_type_bits,
            create_info,
            BufferImageUsage::UNKNOWN,
        )
    }

    /// `vmaFindMemoryTypeIndexForBufferInfo`, the way with a dummy buffer. The library asks `vkGetDeviceBufferMemoryRequirements`
    /// where there is one, which by its specification gives the same.
    pub fn find_memory_type_index_for_buffer_info(
        &self,
        ci: &vk::BufferCreateInfo<'_>,
        create_info: &AllocationCreateInfo,
    ) -> VkResult<u32> {
        // SAFETY: the info lives through the call, and the buffer is destroyed right after it was looked at.
        let requirements = unsafe {
            let buffer = self.dld.device.create_buffer(ci, None)?;
            let requirements = self.dld.device.get_buffer_memory_requirements(buffer);
            self.dld.device.destroy_buffer(buffer, None);
            requirements
        };
        self.find_memory_type_index_for_usage(
            requirements.memory_type_bits,
            create_info,
            BufferImageUsage(ci.usage.as_raw()),
        )
    }

    /// `vmaAllocateMemory`. With a usage that is not `Unknown` it fails, as nothing is known of the resource.
    pub fn allocate_memory(
        &self,
        requirements: &vk::MemoryRequirements,
        create_info: &AllocationCreateInfo,
    ) -> VkResult<Allocation> {
        let resource = Resource {
            buffer: vk::Buffer::null(),
            image: vk::Image::null(),
            usage: BufferImageUsage::UNKNOWN,
            suballoc_type: SuballocationType::Unknown,
        };
        self.allocate_memory_for(requirements, false, false, &resource, create_info)
    }

    /// `vmaAllocateMemoryForBuffer`. With a usage that is not `Unknown` it fails, as the buffer's usage is not known.
    pub fn allocate_memory_for_buffer(
        &self,
        buffer: vk::Buffer,
        create_info: &AllocationCreateInfo,
    ) -> VkResult<Allocation> {
        let (requirements, requires_dedicated, prefers_dedicated) =
            self.get_buffer_memory_requirements(buffer);
        let resource = Resource {
            buffer,
            image: vk::Image::null(),
            usage: BufferImageUsage::UNKNOWN,
            suballoc_type: SuballocationType::Buffer,
        };
        self.allocate_memory_for(
            &requirements,
            requires_dedicated,
            prefers_dedicated,
            &resource,
            create_info,
        )
    }

    /// `vmaCreateBufferWithAlignment`; with an alignment of 1 it is `vmaCreateBuffer`.
    pub fn create_buffer(
        &self,
        ci: &vk::BufferCreateInfo<'_>,
        create_info: &AllocationCreateInfo,
        min_alignment: vk::DeviceSize,
    ) -> VkResult<(vk::Buffer, Allocation)> {
        if ci.size == 0
            || (ci.usage.contains(vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS)
                && !self.use_khr_buffer_device_address)
        {
            return Err(vk::Result::ERROR_INITIALIZATION_FAILED);
        }

        // 1. Create VkBuffer.
        // SAFETY: the info and its chain live through the call.
        let buffer = unsafe { self.dld.device.create_buffer(ci, None) }?;

        // 2. vkGetBufferMemoryRequirements.
        let (mut requirements, requires_dedicated, prefers_dedicated) =
            self.get_buffer_memory_requirements(buffer);

        // 2a. Include min_alignment
        requirements.alignment = requirements.alignment.max(min_alignment);

        // 3. Allocate memory using allocator, and bind buffer with memory.
        let resource = Resource {
            buffer,
            image: vk::Image::null(),
            usage: BufferImageUsage(ci.usage.as_raw()),
            suballoc_type: SuballocationType::Buffer,
        };
        let result = self
            .allocate_memory_for(
                &requirements,
                requires_dedicated,
                prefers_dedicated,
                &resource,
                create_info,
            )
            .and_then(|allocation| match self.bind_buffer_memory(&allocation, buffer) {
                Ok(()) => Ok(allocation),
                Err(result) => {
                    self.free_memory(allocation);
                    Err(result)
                }
            });
        match result {
            Ok(allocation) => Ok((buffer, allocation)),
            Err(result) => {
                // SAFETY: the buffer was just made, and nothing uses it.
                unsafe { self.dld.device.destroy_buffer(buffer, None) };
                Err(result)
            }
        }
    }

    /// `vmaCreateImage`
    pub fn create_image(
        &self,
        ci: &vk::ImageCreateInfo<'_>,
        create_info: &AllocationCreateInfo,
    ) -> VkResult<(vk::Image, Allocation)> {
        if ci.extent.width == 0
            || ci.extent.height == 0
            || ci.extent.depth == 0
            || ci.mip_levels == 0
            || ci.array_layers == 0
        {
            return Err(vk::Result::ERROR_INITIALIZATION_FAILED);
        }

        // 1. Create VkImage.
        // SAFETY: the info and its chain live through the call.
        let image = unsafe { self.dld.device.create_image(ci, None) }?;

        // 2. Allocate memory using allocator, and bind image with memory.
        let (requirements, requires_dedicated, prefers_dedicated) =
            self.get_image_memory_requirements(image);
        let resource = Resource {
            buffer: vk::Buffer::null(),
            image,
            usage: BufferImageUsage(ci.usage.as_raw()),
            suballoc_type: if ci.tiling == vk::ImageTiling::OPTIMAL {
                SuballocationType::ImageOptimal
            } else {
                SuballocationType::ImageLinear
            },
        };
        let result = self
            .allocate_memory_for(
                &requirements,
                requires_dedicated,
                prefers_dedicated,
                &resource,
                create_info,
            )
            .and_then(|allocation| match self.bind_image_memory(&allocation, image) {
                Ok(()) => Ok(allocation),
                Err(result) => {
                    self.free_memory(allocation);
                    Err(result)
                }
            });
        match result {
            Ok(allocation) => Ok((image, allocation)),
            Err(result) => {
                // SAFETY: the image was just made, and nothing uses it.
                unsafe { self.dld.device.destroy_image(image, None) };
                Err(result)
            }
        }
    }
}
