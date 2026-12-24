//! `video_core/memory_manager` (.h, .cpp) of Lichii for the caches and the pipelines, over the memory manager of nx2-gpu.
//!
//! SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
//! SPDX-License-Identifier: GPL-3.0-or-later
//! SPDX-License-Identifier: GPL-2.0-or-later
//!
//! The front end has the mappings and changes them. The caches keep the memory manager of a channel, and their threads read
//! through it, so a [`MemoryManager`] has the same mappings once more and follows the front end's with each command.
//! This departs from C++, where all share one page table: each change is done twice, and each look takes a lock.
//!
//! nx2-mem gives out no pointer to guest memory: where C++ gives a host pointer or span, a device address (with a size)
//! stands for it, which is read and written through [`MemoryManager::memory`]. The rasterizer that C++ binds to the memory
//! manager is an argument, or is in a [`BoundMemoryManager`]. The writes that tell the caches are the front end's.

use std::collections::HashMap;
use std::ops::Deref;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use nx2_gpu::memory_manager as front;
use nx2_gpu::space::{Memory, Space};
use nx2_gpu::{EngineState, SYNCPOINTS, SparseRegions};
use nx2_types::GpuVa;

use crate::buffer_cache::device_memory_manager::MaxwellDeviceMemoryManager;
use crate::cache_types::{CacheType, DAddr, GPUVAddr};

const ADDRESS_SPACE_BITS: u64 = 40;
const ADDRESS_SPACE_SIZE: u64 = 1 << ADDRESS_SPACE_BITS;

/// `rasterizer->FlushRegion(dev_addr, size, which)`
pub type FlushRegion<'a> = &'a mut dyn FnMut(DAddr, usize, CacheType);

struct Spaces {
    space: Space,
    /// In a recording, `space` leads to addresses of the device, and `memory.device` says where those are in memory.
    memory: Memory,
}

impl Spaces {
    const fn front(&self) -> front::MemoryManager<'_> {
        front::MemoryManager { space: Some(&self.space), memory: &self.memory }
    }
}

pub struct MemoryManager {
    spaces: Mutex<Spaces>,
    memory: Arc<MaxwellDeviceMemoryManager>,
    /// Those of the console, which C++ has once for the process.
    sparse_regions: Arc<SparseRegions>,
    unique_identifier: usize,
    /// Bumped after each page table change.
    map_serial: AtomicU64,
}

/// `!IsWithinGPUAddressRange(gpu_addr) || size > address_space_size - gpu_addr` is what C++ refuses.
const fn is_within_range(gpu_addr: GPUVAddr, size: usize) -> bool {
    gpu_addr < ADDRESS_SPACE_SIZE && size as u64 <= ADDRESS_SPACE_SIZE - gpu_addr
}

impl MemoryManager {
    /// `unique_identifier` is the front end's number of the address space ([`nx2_gpu::Mappings::space`]), which it gives once.
    #[must_use]
    pub fn new(
        memory: Arc<MaxwellDeviceMemoryManager>,
        sparse_regions: Arc<SparseRegions>,
        unique_identifier: usize,
    ) -> Self {
        Self::with_space(memory, sparse_regions, unique_identifier, Space::default(), None)
    }

    /// An address space that has mappings already, and for a recording the one of its device.
    #[must_use]
    pub fn with_space(
        memory: Arc<MaxwellDeviceMemoryManager>,
        sparse_regions: Arc<SparseRegions>,
        unique_identifier: usize,
        space: Space,
        device: Option<Space>,
    ) -> Self {
        let physical = memory.physical().clone();
        let ranges = memory.ranges().clone();
        let its = Memory { physical, device, ranges, sparse_regions: sparse_regions.clone() };
        let map_serial = AtomicU64::new(its.mapping_changes(&space));
        let spaces = Mutex::new(Spaces { space, memory: its });
        Self { spaces, memory, sparse_regions, unique_identifier, map_serial }
    }

    fn lock(&self) -> MutexGuard<'_, Spaces> {
        self.spaces.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Takes over what changed in the front end's mappings. The serial is the front end's, too.
    pub fn follow(&self, front: front::MemoryManager<'_>) {
        let Some(space) = front.space else { return };
        // Other memory behind a sparse region's device addresses is no change of the page table.
        let map_serial = front.memory.mapping_changes(space);
        if map_serial == self.map_serial() {
            return;
        }
        let mut spaces = self.lock();
        spaces.space.follow(space);
        match &front.memory.device {
            Some(device) => spaces.memory.device.get_or_insert_default().follow(device),
            None => spaces.memory.device = None,
        }
        self.map_serial.store(map_serial, Ordering::Release);
    }

    /// Changes the mappings where there is no front end to follow, and the serial after it.
    pub fn change(&self, f: impl FnOnce(&mut Space, &mut Option<Space>)) {
        let mut spaces = self.lock();
        let Spaces { space, memory } = &mut *spaces;
        f(space, &mut memory.device);
        self.map_serial.store(memory.mapping_changes(space), Ordering::Release);
    }

    pub fn map(&self, gpu_addr: GPUVAddr, dev_addr: DAddr, size: usize, kind: u8) {
        self.change(|space, _| space.map(GpuVa(gpu_addr), dev_addr, size as u64, kind));
    }

    pub fn map_sparse(&self, gpu_addr: GPUVAddr, size: usize) {
        self.change(|space, _| space.map_sparse(GpuVa(gpu_addr), size as u64));
    }

    pub fn unmap(&self, gpu_addr: GPUVAddr, size: usize) {
        self.change(|space, _| space.unmap(GpuVa(gpu_addr), size as u64));
    }

    #[must_use]
    pub const fn memory(&self) -> &Arc<MaxwellDeviceMemoryManager> {
        &self.memory
    }

    /// Switch 2 lays out block-linear surfaces with the console's GOB swizzle.
    #[must_use]
    pub const fn uses_native_tiling(&self) -> bool {
        true
    }

    #[must_use]
    pub const fn get_id(&self) -> usize {
        self.unique_identifier
    }

    #[must_use]
    pub fn map_serial(&self) -> u64 {
        self.map_serial.load(Ordering::Acquire)
    }

    /// Changes whenever this address space or the device memory behind it is mapped or unmapped:
    /// a host pointer get_pointer returned is only good while it stays the same.
    #[must_use]
    pub fn host_pointer_serial(&self) -> u64 {
        self.map_serial() + self.memory.translation_generation()
    }

    #[must_use]
    pub const fn is_within_gpu_address_range(&self, gpu_addr: GPUVAddr) -> bool {
        gpu_addr < ADDRESS_SPACE_SIZE
    }

    #[must_use]
    pub fn overlaps_syncpoint_shim(&self, address: GPUVAddr, size: usize) -> bool {
        self.lock().space.syncpoints().is_some_and(|shim| {
            address < shim.0 + u64::from(SYNCPOINTS) * 4 && address + size as u64 > shim.0
        })
    }

    #[must_use]
    pub fn gpu_to_cpu_address(&self, gpu_addr: GPUVAddr) -> Option<DAddr> {
        if !self.is_within_gpu_address_range(gpu_addr) {
            return None;
        }
        self.lock().front().gpu_to_cpu_address(gpu_addr)
    }

    /// `GpuToCpuAddress(addr, size)`: the first page of the range that has memory.
    #[must_use]
    pub fn gpu_to_cpu_address_size(&self, addr: GPUVAddr, size: usize) -> Option<DAddr> {
        if !self.is_within_gpu_address_range(addr) {
            return None;
        }
        self.lock().front().gpu_to_cpu_address_size(addr, size)
    }

    /// Translates `gpu_addr` and returns the contiguous mapped step (up to `max_size`).
    #[must_use]
    pub fn gpu_to_cpu_span(&self, gpu_addr: GPUVAddr, max_size: usize) -> (Option<DAddr>, usize) {
        self.lock().front().gpu_to_cpu_span(gpu_addr, max_size)
    }

    /// `GetPointer`: the device address stands for the host pointer. It holds up to the end of the page.
    #[must_use]
    pub fn get_pointer(&self, gpu_addr: GPUVAddr) -> Option<DAddr> {
        self.gpu_to_cpu_address(gpu_addr)
    }

    /// `GetSpan`: the device address of a range that is mapped by one range of device addresses.
    #[must_use]
    pub fn get_span(&self, src_addr: GPUVAddr, size: usize) -> Option<DAddr> {
        if !self.is_continuous_range(src_addr, size) {
            return None;
        }
        self.gpu_to_cpu_address(src_addr)
    }

    /// `ForEachMappedDeviceRun`: the device address of each run and which bytes of the range it is, taken under the lock so
    /// that copies are done without it. None for a range that runs past the end of the address space.
    fn runs(&self, gpu_addr: GPUVAddr, size: usize) -> Vec<(DAddr, std::ops::Range<usize>)> {
        if !is_within_range(gpu_addr, size) {
            return Vec::new();
        }
        self.lock().front().runs(gpu_addr, size).0
    }

    /// `Read<T>`: what is not mapped reads as zero.
    #[must_use]
    pub fn read<const N: usize>(&self, addr: GPUVAddr) -> [u8; N] {
        let mut value = [0; N];
        self.read_block_unsafe(addr, &mut value);
        value
    }

    #[must_use]
    pub fn read_u32(&self, addr: GPUVAddr) -> u32 {
        u32::from_le_bytes(self.read(addr))
    }

    #[must_use]
    pub fn read_u64(&self, addr: GPUVAddr) -> u64 {
        u64::from_le_bytes(self.read(addr))
    }

    /// ReadBlock is a full read operation over virtual GPU Memory. It flushes host GPU memory.
    pub fn read_block(
        &self,
        rasterizer: FlushRegion<'_>,
        gpu_src_addr: GPUVAddr,
        dest_buffer: &mut [u8],
        which: CacheType,
    ) {
        self.flush_region(rasterizer, gpu_src_addr, dest_buffer.len(), which);
        self.read_block_unsafe(gpu_src_addr, dest_buffer);
    }

    /// ReadBlockUnsafe does no flushing: for memory which is sure to never be represented in the host GPU, or memory
    /// managed by a cache manager. The values of syncpoints are not in it: the front end has them.
    pub fn read_block_unsafe(&self, gpu_src_addr: GPUVAddr, dest_buffer: &mut [u8]) {
        let mut done = 0;
        for (dev_addr, part) in self.runs(gpu_src_addr, dest_buffer.len()) {
            dest_buffer[done..part.start].fill(0);
            done = part.end;
            self.memory.read_block_unsafe(dev_addr, &mut dest_buffer[part]);
        }
        dest_buffer[done..].fill(0);
    }

    pub fn write_block_unsafe(&self, gpu_dest_addr: GPUVAddr, src_buffer: &[u8]) {
        self.sparse_regions.back_sparse_write(gpu_dest_addr, src_buffer);
        for (dev_addr, part) in self.runs(gpu_dest_addr, src_buffer.len()) {
            self.memory.write_block_unsafe(dev_addr, &src_buffer[part]);
        }
    }

    pub fn flush_region(
        &self,
        rasterizer: FlushRegion<'_>,
        gpu_addr: GPUVAddr,
        size: usize,
        which: CacheType,
    ) {
        for (dev_addr, part) in self.runs(gpu_addr, size) {
            rasterizer(dev_addr, part.len(), which);
        }
    }

    /// Checks if a gpu region is mapped by a single range of device addresses.
    #[must_use]
    pub fn is_continuous_range(&self, gpu_addr: GPUVAddr, size: usize) -> bool {
        self.lock().front().is_continuous_range(gpu_addr, size)
    }

    /// Checks if a gpu region is mapped entirely.
    #[must_use]
    pub fn is_fully_mapped_range(&self, gpu_addr: GPUVAddr, size: usize) -> bool {
        self.lock().front().is_fully_mapped_range(gpu_addr, size)
    }

    #[must_use]
    pub fn max_continuous_range(&self, gpu_addr: GPUVAddr, size: usize) -> usize {
        self.lock().front().max_continuous_range(gpu_addr, size)
    }

    /// `GetMemoryLayoutSize`: C++ takes a largest size, too, and does not use it.
    #[must_use]
    pub fn get_memory_layout_size(&self, gpu_addr: GPUVAddr) -> usize {
        self.lock().front().get_memory_layout_size(gpu_addr)
    }

    #[must_use]
    pub fn get_page_kind(&self, gpu_addr: GPUVAddr) -> u8 {
        self.lock().front().get_page_kind(gpu_addr)
    }

    /// Returns a vector with all the subranges of device addresses mapped beneath.
    /// if the region is continuous, a single pair will be returned. If it's unmapped, an empty
    /// vector will be returned;
    #[must_use]
    pub fn get_submapped_range(&self, gpu_addr: GPUVAddr, size: usize) -> Vec<(GPUVAddr, usize)> {
        let runs = self.runs(gpu_addr, size).into_iter();
        runs.map(|(_, part)| (gpu_addr + part.start as u64, part.len())).collect()
    }

    /// The device ranges [gpu_addr, gpu_addr + size) maps to (contiguous pages merged), up to the
    /// end of the address space.
    #[must_use]
    pub fn get_submapped_device_range(
        &self,
        gpu_addr: GPUVAddr,
        size: usize,
    ) -> Vec<(DAddr, usize)> {
        let size = (size as u64).min(ADDRESS_SPACE_SIZE.saturating_sub(gpu_addr)) as usize;
        let runs = self.runs(gpu_addr, size).into_iter();
        runs.map(|(dev_addr, part)| (dev_addr, part.len())).collect()
    }

    /// Whether [gpu_addr, gpu_addr + size) maps only to unbacked-zero device pages or unmapped
    /// GMMU gaps (so reading the whole range is guaranteed to yield all zeros without faulting).
    #[must_use]
    pub fn is_range_unbacked_zero(&self, gpu_addr: GPUVAddr, size: usize) -> bool {
        if size == 0 {
            return true;
        }
        if self.overlaps_syncpoint_shim(gpu_addr, size) || !is_within_range(gpu_addr, size) {
            return false;
        }
        self.get_submapped_device_range(gpu_addr, size)
            .iter()
            .all(|&(dev_addr, dev_size)| self.memory.is_range_unbacked_zero(dev_addr, dev_size))
    }

    /// Appends the device ranges backing [gpu_addr, gpu_addr + size) without copying. Unmapped GMMU gaps are skipped;
    /// returns false if the range overlaps the syncpoint shim or is out of bounds.
    #[must_use]
    pub fn collect_readable_host_spans(
        &self,
        gpu_addr: GPUVAddr,
        size: usize,
        out: &mut Vec<(DAddr, usize)>,
    ) -> bool {
        if size == 0 {
            return true;
        }
        if self.overlaps_syncpoint_shim(gpu_addr, size) || !is_within_range(gpu_addr, size) {
            return false;
        }
        out.extend(self.get_submapped_device_range(gpu_addr, size));
        true
    }
}

/// A memory manager with the rasterizer that `BindRasterizer` gave it, for as long as a lookup of a pipeline takes: the
/// shader environments keep a pointer to it, and their reads flush.
pub struct BoundMemoryManager<'a> {
    pub memory: &'a MemoryManager,
    pub rasterizer: FlushRegion<'a>,
}

impl Deref for BoundMemoryManager<'_> {
    type Target = MemoryManager;
    fn deref(&self) -> &MemoryManager {
        self.memory
    }
}

impl BoundMemoryManager<'_> {
    /// `ReadBlock` for all caches.
    pub fn read_block(&mut self, gpu_src_addr: GPUVAddr, dest_buffer: &mut [u8]) {
        self.memory.read_block(&mut *self.rasterizer, gpu_src_addr, dest_buffer, CacheType::ALL);
    }

    /// `FlushRegion` for all caches.
    pub fn flush_region(&mut self, gpu_addr: GPUVAddr, size: usize) {
        self.memory.flush_region(&mut *self.rasterizer, gpu_addr, size, CacheType::ALL);
    }
}

/// The memory managers by the front end's numbers of the address spaces. nvdrv owns them in C++.
pub struct MemoryManagers {
    memory: Arc<MaxwellDeviceMemoryManager>,
    sparse_regions: Arc<SparseRegions>,
    managers: HashMap<u32, Arc<MemoryManager>>,
}

impl MemoryManagers {
    #[must_use]
    pub fn new(
        memory: Arc<MaxwellDeviceMemoryManager>,
        sparse_regions: Arc<SparseRegions>,
    ) -> Self {
        Self { memory, sparse_regions, managers: HashMap::new() }
    }

    /// That of a command's channel, with the mappings that hold for the command.
    pub fn get(&mut self, state: &dyn EngineState) -> Arc<MemoryManager> {
        let space = state.mappings().space;
        let manager = self.managers.entry(space).or_insert_with(|| {
            let (memory, regions) = (self.memory.clone(), self.sparse_regions.clone());
            Arc::new(MemoryManager::new(memory, regions, space as usize))
        });
        if let Some(front) = state.memory_manager() {
            manager.follow(front);
        }
        manager.clone()
    }

    /// Takes over the mappings of address space `space`, which needs not be that of the bound channel: the old ones in
    /// `ModifyGPUMemory`, which comes before a change, and the new ones in [`nx2_gpu::Renderer::mappings_changed`].
    pub fn follow(&self, space: u32, front: front::MemoryManager<'_>) {
        if let Some(manager) = self.managers.get(&space) {
            manager.follow(front);
        }
    }

    /// nvdrv closes the address space.
    pub fn close(&mut self, space: u32) {
        self.managers.remove(&space);
    }
}
