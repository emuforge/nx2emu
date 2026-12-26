//! What the caches use of `core/device_memory_manager` (.h, .inc) of Lichii, over the guest memory
//! and the page tracker of `nx2-mem`.
//!
//! A device address below the end of memory is a physical one here. Those above it are of sparse
//! regions, whose memory `nx2_gpu::device_ranges` has: the front end maps and unmaps it there. Kept
//! writes are left out. The tracker has a watch and no end of it: a page whose count falls to zero
//! may report one write more, which finds nothing to do.
//!
//! SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
//! SPDX-License-Identifier: GPL-3.0-or-later
//! SPDX-License-Identifier: GPL-2.0-or-later

use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering, fence};

use nx2_gpu::device_ranges::{DEVICE_SPACE, DeviceMemory, DeviceRanges};
use nx2_mem::{PhysicalMemory, Pod};
use nx2_types::PAddr;

use super::nx2_fast_draw;
use crate::cache_types::{DAddr, DEVICE_PAGEBITS, DEVICE_PAGESIZE};

/// What Lichii's memory tracker asks of the device memory manager.
pub trait DeviceTracker: Send + Sync {
    /// Adds `delta` (1 or -1) to the counts of the pages of sorted, disjoint ranges.
    fn update_pages_cached_batch(&self, ranges: &[(DAddr, usize)], delta: i32);

    fn update_pages_cached_count(&self, addr: DAddr, size: usize, delta: i32) {
        self.update_pages_cached_batch(&[(addr, size)], delta);
    }
}

pub struct MaxwellDeviceMemoryManager {
    memory: DeviceMemory,
    /// The counts of all pages of the device's address space.
    cached_pages: Box<[AtomicU8]>,
}

fn range(addr: PAddr, size: u64) -> std::ops::Range<PAddr> {
    addr..PAddr(addr.0 + size)
}

impl MaxwellDeviceMemoryManager {
    /// The front end has the same `ranges`.
    #[must_use]
    pub fn new(memory: PhysicalMemory, ranges: Arc<DeviceRanges>) -> Self {
        let pages = DEVICE_SPACE.max(memory.size()).div_ceil(DEVICE_PAGESIZE);
        Self {
            memory: DeviceMemory { physical: memory, ranges },
            cached_pages: (0..pages).map(|_| AtomicU8::new(0)).collect(),
        }
    }

    #[must_use]
    pub fn physical(&self) -> &PhysicalMemory {
        &self.memory.physical
    }

    #[must_use]
    pub fn ranges(&self) -> &Arc<DeviceRanges> {
        &self.memory.ranges
    }

    /// `GetPointer`: where a device address is in memory, or `None` when nothing is behind it.
    #[inline]
    #[must_use]
    pub fn get_pointer(&self, address: DAddr) -> Option<PAddr> {
        self.memory.ranges.place(address)
    }

    /// Direct host pointer to a 4 KiB page of guest memory for per-slot page pointer caching
    /// (matching Lichii `DeviceMemoryManager::GetPointer<u8>`).
    #[inline(always)]
    #[must_use]
    pub fn get_direct_page_ptr(&self, page_addr: DAddr) -> Option<*const u8> {
        let paddr = self.memory.ranges.place(page_addr)?;
        self.memory.physical.direct_ptr(paddr, DEVICE_PAGESIZE as usize)
    }

    /// Lichii `DirectUniformPointer` (`uniform_stream_reuse.h:111-129`): returns a direct host
    /// pointer when `[address .. address + size)` lies in one 4 KiB page or two physically
    /// contiguous 4 KiB pages of guest main memory, avoiding per-bind page-table walks and copies.
    #[inline(always)]
    #[must_use]
    pub fn get_direct_ptr(&self, address: DAddr, size: usize) -> Option<*const u8> {
        if size == 0 {
            return None;
        }
        let page_off = address & (DEVICE_PAGESIZE - 1);
        if page_off + size as u64 <= DEVICE_PAGESIZE {
            let paddr = self.memory.ranges.place(address)?;
            return self.memory.physical.direct_ptr(paddr, size);
        }
        let p0 = self.memory.ranges.place(address)?;
        let first_chunk = DEVICE_PAGESIZE - page_off;
        if size as u64 - first_chunk <= DEVICE_PAGESIZE
            && self.memory.ranges.place(address + first_chunk) == Some(PAddr(p0.0 + first_chunk))
        {
            return self.memory.physical.direct_ptr(p0, size);
        }
        None
    }

    /// `TranslationGeneration`: changes whenever other memory is behind device addresses.
    #[inline]
    #[must_use]
    pub fn translation_generation(&self) -> u64 {
        self.memory.ranges.generation()
    }

    /// `ApplyOpOnPAddr`: calls `operation` with each device address that leads to a place in memory.
    pub fn apply_op_on_paddr(&self, address: PAddr, mut operation: impl FnMut(DAddr)) {
        operation(address.0);
        self.memory.ranges.device_addresses(address).into_iter().for_each(operation);
    }

    /// Bytes without memory read as zero.
    pub fn read_block_unsafe(&self, address: DAddr, dest: &mut [u8]) {
        self.memory.read_block_unsafe(address, dest);
    }

    /// A value that lies in one page.
    #[must_use]
    #[inline]
    pub fn read_in_page<T: Pod>(&self, address: DAddr) -> T {
        self.memory.read_in_page(address)
    }

    /// Bytes without memory are lost. `MemoryManager::write_block_unsafe` gives a sparse region's block some first.
    pub fn write_block_unsafe(&self, address: DAddr, src: &[u8]) {
        self.memory.write_block_unsafe(address, src);
    }

    #[inline]
    #[must_use]
    pub fn read_u32(&self, address: DAddr) -> u32 {
        if (address & (DEVICE_PAGESIZE - 1)) <= DEVICE_PAGESIZE - 4 {
            return self.memory.read_in_page::<u32>(address);
        }
        let mut value = [0; 4];
        self.read_block_unsafe(address, &mut value);
        u32::from_le_bytes(value)
    }

    #[inline]
    #[must_use]
    pub fn read_u64(&self, address: DAddr) -> u64 {
        if (address & (DEVICE_PAGESIZE - 1)) <= DEVICE_PAGESIZE - 8 {
            return self.memory.read_in_page::<u64>(address);
        }
        let mut value = [0; 8];
        self.read_block_unsafe(address, &mut value);
        u64::from_le_bytes(value)
    }

    pub fn write_u32(&self, address: DAddr, value: u32) {
        self.write_block_unsafe(address, &value.to_le_bytes());
    }

    /// `Common::AtomicCompareAndSwap` on the word at an aligned address: whether `expected` was there, and `value`
    /// is there now. `false` without memory.
    #[must_use]
    pub fn compare_and_swap_u32(&self, address: DAddr, value: u32, expected: u32) -> bool {
        self.get_pointer(address).is_some_and(|place| {
            self.memory.physical.compare_exchange(place, expected, value) == expected
        })
    }

    /// Whether every page of the range is cached: the guest's writes to it reach the rasterizer.
    #[must_use]
    pub fn is_range_cached(&self, addr: DAddr, size: usize) -> bool {
        let first = (addr >> DEVICE_PAGEBITS) as usize;
        let page_end = (addr + size as u64).div_ceil(DEVICE_PAGESIZE) as usize;
        self.cached_pages
            .get(first..page_end)
            .is_some_and(|pages| pages.iter().all(|page| page.load(Ordering::Acquire) != 0))
    }

    /// Whether no page of the range has memory, so that all of it reads as zero.
    #[must_use]
    pub fn is_range_unbacked_zero(&self, addr: DAddr, size: usize) -> bool {
        // The end of the range is within the address space.
        size == 0
            || addr.checked_add(size as u64).is_some_and(|end| end <= DEVICE_SPACE)
                && self.memory.ranges.is_unbacked(addr, size as u64)
    }

    /// Traps the guest's next read of these pages, to learn which GPU writes the CPU reads.
    pub fn arm_read_traps(&self, addr: DAddr, size: usize) {
        let mut done = 0;
        while done < size as u64 {
            let (place, bytes) = self.memory.ranges.find(addr + done, size as u64 - done);
            if let Some(place) = place {
                self.memory.physical.tracker().mark_gpu_written(range(place, bytes));
            }
            done += bytes;
        }
    }

    /// Disarms read traps (`ON_CARD`) for a page-aligned range when every page maps directly to
    /// main memory with no sparse device-address alias that could still be GPU-written.
    pub fn disarm_read_traps_if_unaliased(&self, addr: DAddr, size: usize) -> bool {
        let end = addr.saturating_add(size as u64);
        let mut cur = addr;
        while cur < end {
            let Some(paddr) = self.memory.ranges.place(cur) else {
                return false;
            };
            if paddr.0 != cur || !self.memory.ranges.device_addresses(paddr).is_empty() {
                return false;
            }
            cur += DEVICE_PAGESIZE;
        }
        self.memory.physical.tracker().clear_gpu_written(range(PAddr(addr), size as u64));
        true
    }

    /// Calls `f` with each watched page the guest wrote, by every device address that it has. The page is not watched until
    /// `watch_cached`, or until a cache tracks it anew.
    pub fn take_all_written(&self, mut f: impl FnMut(DAddr)) {
        let tracker = self.memory.physical.tracker();
        tracker.take_all_written(|page| self.apply_op_on_paddr(page, &mut f));
    }

    /// Watches those of the taken pages again that a cache still counts on after it was told of the writes. Most are not
    /// tracked any more, as their contents have to be uploaded anew.
    pub fn watch_cached(&self, pages: &[DAddr]) {
        let is_cached = |page: &&DAddr| self.is_range_cached(**page, DEVICE_PAGESIZE as usize);
        let mut places: Vec<PAddr> =
            pages.iter().filter(is_cached).filter_map(|page| self.get_pointer(*page)).collect();
        places.sort_unstable();
        places.dedup();
        for run in places.chunk_by(|a, b| a.0 + DEVICE_PAGESIZE == b.0) {
            let size = run.len() as u64 * DEVICE_PAGESIZE;
            self.memory.physical.tracker().watch(range(run[0], size));
        }
    }
}

impl DeviceTracker for MaxwellDeviceMemoryManager {
    fn update_pages_cached_batch(&self, ranges: &[(DAddr, usize)], delta: i32) {
        if ranges.is_empty() {
            return;
        }
        // A page that starts or stops being watched counts as a change to memory for fast draws.
        let mut watch_changed = false;
        let mem_change = nx2_fast_draw::try_begin_memory_change();
        fence(Ordering::Acquire);
        for &(addr, size) in ranges {
            let page_end = (addr + size as u64).div_ceil(DEVICE_PAGESIZE);
            let page_end = page_end.min(self.cached_pages.len() as u64);
            let mut cache_begin = PAddr(0);
            let mut cache_bytes = 0;
            let release_pending = |cache_begin: PAddr, cache_bytes: &mut u64| {
                if *cache_bytes > 0 {
                    self.memory.physical.tracker().watch(range(cache_begin, *cache_bytes));
                    *cache_bytes = 0;
                }
            };
            for page in addr >> DEVICE_PAGEBITS..page_end {
                // A page without memory is not counted.
                let Some(place) = self.get_pointer(page << DEVICE_PAGEBITS) else {
                    release_pending(cache_begin, &mut cache_bytes);
                    continue;
                };
                if place.0 != cache_begin.0 + cache_bytes {
                    release_pending(cache_begin, &mut cache_bytes);
                }
                let count = &self.cached_pages[page as usize];
                let new_count =
                    count.fetch_add(delta as u8, Ordering::Release).wrapping_add(delta as u8);
                watch_changed |= new_count == u8::from(delta > 0);
                if delta > 0 && new_count == 1 {
                    if cache_bytes == 0 {
                        cache_begin = place;
                    }
                    cache_bytes += DEVICE_PAGESIZE;
                } else {
                    release_pending(cache_begin, &mut cache_bytes);
                }
            }
            release_pending(cache_begin, &mut cache_bytes);
        }
        if mem_change {
            nx2_fast_draw::end_memory_change(watch_changed);
        }
    }
}
