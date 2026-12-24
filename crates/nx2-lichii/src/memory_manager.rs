//! What the texture cache uses of `video_core/memory_manager` (.h, .cpp) of Lichii, over the address spaces of nx2-gpu.
//!
//! SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
//! SPDX-License-Identifier: GPL-3.0-or-later
//! SPDX-License-Identifier: GPL-2.0-or-later
//!
//! nx2-mem gives out no pointer to guest memory: where C++ gives a host pointer or span, a device address (with a size)
//! stands for it, which is read and written through `memory()`. The front end maps with `map`, `map_sparse` and `unmap`,
//! as nvdrv does in C++.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use nx2_gpu::space::Space;
use nx2_types::GpuVa;

use crate::buffer_cache::device_memory_manager::MaxwellDeviceMemoryManager;
use crate::cache_types::{CacheType, DAddr, DEVICE_PAGEMASK, DEVICE_PAGESIZE, GPUVAddr};

const ADDRESS_SPACE_BITS: u64 = 40;
const ADDRESS_SPACE_SIZE: u64 = 1 << ADDRESS_SPACE_BITS;

/// `rasterizer->FlushRegion(dev_addr, size, which)`
pub type FlushRegion<'a> = &'a mut dyn FnMut(DAddr, usize, CacheType);

struct Spaces {
    space: Space,
    /// In a recording, `space` leads to addresses of the device, and this says where those are in memory.
    device: Option<Space>,
}

impl Spaces {
    /// Where `at` is in memory and how many bytes go on from there, or how many have no memory.
    fn find(&self, at: GPUVAddr) -> (Option<DAddr>, u64) {
        let Some(found) = self.space.find(GpuVa(at)) else {
            return (None, self.space.gap(GpuVa(at)).max(1));
        };
        let Some(target) = found.target else { return (None, found.left.max(1)) };
        let Some(device) = &self.device else { return (Some(target), found.left.max(1)) };
        match device.find(GpuVa(target)) {
            Some(place) => (place.target, place.left.min(found.left).max(1)),
            None => (None, device.gap(GpuVa(target)).min(found.left).max(1)),
        }
    }

    /// `MemoryOperation`: calls `f(device address, offset, size)` for each part of the range, in order, until it gives
    /// `false`. A part without memory has no address.
    fn operation(
        &self,
        gpu_addr: GPUVAddr,
        size: usize,
        mut f: impl FnMut(Option<DAddr>, usize, usize) -> bool,
    ) {
        let mut done = 0;
        while done < size {
            let (address, left) = self.find(gpu_addr + done as u64);
            let count = usize::try_from(left).unwrap_or(usize::MAX).min(size - done);
            if !f(address, done, count) {
                return;
            }
            done += count;
        }
    }
}

pub struct MemoryManager {
    spaces: Mutex<Spaces>,
    memory: Arc<MaxwellDeviceMemoryManager>,
    unique_identifier: usize,
    /// Bumped after each page table change.
    map_serial: AtomicU64,
}

const fn is_within_range(gpu_addr: GPUVAddr, size: usize) -> bool {
    gpu_addr < ADDRESS_SPACE_SIZE && size as u64 <= ADDRESS_SPACE_SIZE - gpu_addr
}

impl MemoryManager {
    pub fn new(memory: Arc<MaxwellDeviceMemoryManager>) -> Self {
        Self::with_space(memory, Space::default(), None)
    }

    /// An address space that has mappings already, and for a recording the one of its device.
    pub fn with_space(
        memory: Arc<MaxwellDeviceMemoryManager>,
        space: Space,
        device: Option<Space>,
    ) -> Self {
        static UNIQUE_IDENTIFIER_GENERATOR: AtomicUsize = AtomicUsize::new(0);
        Self {
            spaces: Mutex::new(Spaces { space, device }),
            memory,
            unique_identifier: UNIQUE_IDENTIFIER_GENERATOR.fetch_add(1, Ordering::AcqRel),
            map_serial: AtomicU64::new(0),
        }
    }

    fn lock(&self) -> MutexGuard<'_, Spaces> {
        self.spaces.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub fn memory(&self) -> &Arc<MaxwellDeviceMemoryManager> {
        &self.memory
    }

    /// Switch 2 lays out block-linear surfaces with the console's GOB swizzle.
    pub const fn uses_native_tiling(&self) -> bool {
        true
    }

    pub const fn get_id(&self) -> usize {
        self.unique_identifier
    }

    pub fn map_serial(&self) -> u64 {
        self.map_serial.load(Ordering::Acquire)
    }

    /// Changes whenever this address space or the device memory behind it is mapped or unmapped:
    /// a host pointer get_pointer returned is only good while it stays the same.
    pub fn host_pointer_serial(&self) -> u64 {
        self.map_serial()
    }

    /// Changes the mappings, and the serial after it.
    pub fn change(&self, f: impl FnOnce(&mut Space, &mut Option<Space>)) {
        let mut spaces = self.lock();
        let Spaces { space, device } = &mut *spaces;
        f(space, device);
        self.map_serial.fetch_add(1, Ordering::Release);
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

    pub fn gpu_to_cpu_address(&self, gpu_addr: GPUVAddr) -> Option<DAddr> {
        if gpu_addr >= ADDRESS_SPACE_SIZE {
            return None;
        }
        self.lock().find(gpu_addr).0
    }

    /// `GpuToCpuAddress(addr, size)`: the first page of the range that has memory.
    pub fn gpu_to_cpu_address_size(&self, addr: GPUVAddr, size: usize) -> Option<DAddr> {
        let mut page_addr = addr & !DEVICE_PAGEMASK;
        let end = (addr + size as u64 + DEVICE_PAGEMASK) & !DEVICE_PAGEMASK;
        let spaces = self.lock();
        while page_addr < end.min(ADDRESS_SPACE_SIZE) {
            let (address, left) = spaces.find(page_addr);
            if address.is_some() {
                return address;
            }
            page_addr += left.div_ceil(DEVICE_PAGESIZE) * DEVICE_PAGESIZE;
        }
        None
    }

    /// `GetPointer`: the device address stands for the host pointer. It holds up to the end of the page.
    pub fn get_pointer(&self, gpu_addr: GPUVAddr) -> Option<DAddr> {
        self.gpu_to_cpu_address(gpu_addr)
    }

    /// `GetSpan`: the device address of a range that is mapped by one range of device addresses.
    pub fn get_span(&self, src_addr: GPUVAddr, size: usize) -> Option<DAddr> {
        if !self.is_continuous_range(src_addr, size) {
            return None;
        }
        self.gpu_to_cpu_address(src_addr)
    }

    /// ReadBlock is a full read operation over virtual GPU Memory. It flushes host GPU memory.
    pub fn read_block(
        &self,
        flush_region: FlushRegion<'_>,
        gpu_src_addr: GPUVAddr,
        dest_buffer: &mut [u8],
        which: CacheType,
    ) {
        if !is_within_range(gpu_src_addr, dest_buffer.len()) {
            dest_buffer.fill(0);
            return;
        }
        self.flush_region(flush_region, gpu_src_addr, dest_buffer.len(), which);
        self.read_block_unsafe(gpu_src_addr, dest_buffer);
    }

    /// ReadBlockUnsafe does no flushing: for memory which is sure to never be represented in the host GPU, or memory
    /// managed by a cache manager.
    pub fn read_block_unsafe(&self, gpu_src_addr: GPUVAddr, dest_buffer: &mut [u8]) {
        if !is_within_range(gpu_src_addr, dest_buffer.len()) {
            dest_buffer.fill(0);
            return;
        }
        for (address, offset, size) in self.parts(gpu_src_addr, dest_buffer.len()) {
            let dest = &mut dest_buffer[offset..offset + size];
            match address {
                Some(address) => self.memory.read_block_unsafe(address, dest),
                None => dest.fill(0),
            }
        }
    }

    pub fn write_block_unsafe(&self, gpu_dest_addr: GPUVAddr, src_buffer: &[u8]) {
        if !is_within_range(gpu_dest_addr, src_buffer.len()) {
            return;
        }
        for (address, offset, size) in self.parts(gpu_dest_addr, src_buffer.len()) {
            if let Some(address) = address {
                self.memory.write_block_unsafe(address, &src_buffer[offset..offset + size]);
            }
        }
    }

    /// The parts of a range, taken under the lock so that the copies are done without it.
    fn parts(&self, gpu_addr: GPUVAddr, size: usize) -> Vec<(Option<DAddr>, usize, usize)> {
        let mut parts = Vec::new();
        self.lock().operation(gpu_addr, size, |address, offset, count| {
            parts.push((address, offset, count));
            true
        });
        parts
    }

    pub fn flush_region(
        &self,
        flush_region: FlushRegion<'_>,
        gpu_addr: GPUVAddr,
        size: usize,
        which: CacheType,
    ) {
        for (address, run_size) in self.get_submapped_device_range(gpu_addr, size) {
            flush_region(address, run_size, which);
        }
    }

    /// Checks if a gpu region is mapped by a single range of device addresses.
    pub fn is_continuous_range(&self, gpu_addr: GPUVAddr, size: usize) -> bool {
        if !is_within_range(gpu_addr, size) {
            return false;
        }
        let mut old_page_addr = None;
        let mut result = true;
        self.lock().operation(gpu_addr, size, |address, _, count| {
            result = address.is_some_and(|address| {
                let goes_on = old_page_addr.is_none_or(|old| old == address);
                old_page_addr = Some(address + count as u64);
                goes_on
            });
            result
        });
        result
    }

    /// Checks if a gpu region is mapped entirely. A sparse part counts as mapped only within small pages in C++; it has
    /// no memory, so it does not here.
    pub fn is_fully_mapped_range(&self, gpu_addr: GPUVAddr, size: usize) -> bool {
        if !is_within_range(gpu_addr, size) {
            return false;
        }
        let mut result = true;
        self.lock().operation(gpu_addr, size, |address, _, _| {
            result = address.is_some();
            result
        });
        result
    }

    /// Whether [gpu_addr, gpu_addr + size) maps only to unbacked-zero device pages or unmapped
    /// GMMU gaps (so reading the whole range is guaranteed to yield all zeros without faulting).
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

    fn overlaps_syncpoint_shim(&self, address: GPUVAddr, size: usize) -> bool {
        self.lock().space.syncpoints().is_some_and(|shim| {
            address < shim.0 + nx2_gpu::space::SYNCPOINT_PAGE && address + size as u64 > shim.0
        })
    }

    /// Appends the device ranges backing [gpu_addr, gpu_addr + size) without copying. Unmapped GMMU gaps are skipped;
    /// returns false if the range overlaps the syncpoint shim or is out of bounds.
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

    /// Returns a vector with all the subranges of device addresses mapped beneath.
    /// if the region is continuous, a single pair will be returned. If it's unmapped, an empty
    /// vector will be returned;
    pub fn get_submapped_range(&self, gpu_addr: GPUVAddr, size: usize) -> Vec<(GPUVAddr, usize)> {
        self.submapped(gpu_addr, size).iter().map(|&(gpu, _, size)| (gpu, size)).collect()
    }

    /// The device ranges [gpu_addr, gpu_addr + size) maps to (contiguous pages merged), up to the
    /// end of the address space.
    pub fn get_submapped_device_range(
        &self,
        gpu_addr: GPUVAddr,
        size: usize,
    ) -> Vec<(DAddr, usize)> {
        self.submapped(gpu_addr, size).iter().map(|&(_, device, size)| (device, size)).collect()
    }

    fn submapped(&self, gpu_addr: GPUVAddr, size: usize) -> Vec<(GPUVAddr, DAddr, usize)> {
        let mut result: Vec<(GPUVAddr, DAddr, usize)> = Vec::new();
        if gpu_addr >= ADDRESS_SPACE_SIZE {
            return result;
        }
        let size = size.min((ADDRESS_SPACE_SIZE - gpu_addr) as usize);
        let mut old_page_addr = None;
        self.lock().operation(gpu_addr, size, |address, offset, count| {
            let Some(address) = address else {
                old_page_addr = None;
                return true;
            };
            match result.last_mut() {
                Some(last) if old_page_addr == Some(address) => last.2 += count,
                _ => result.push((gpu_addr + offset as u64, address, count)),
            }
            old_page_addr = Some(address + count as u64);
            true
        });
        result
    }
}
