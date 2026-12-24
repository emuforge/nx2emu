//! What the caches use of `core/device_memory_manager` (.h, .inc) of Lichii, over the guest memory
//! and the page tracker of `nx2-mem`.
//!
//! A device address is a physical one here, so mapping, unmapping and kept writes have no part in
//! it. The tracker has a watch and no end of it: a page whose count falls to zero may report one
//! write more, which finds nothing to do.
//!
//! SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
//! SPDX-License-Identifier: GPL-3.0-or-later
//! SPDX-License-Identifier: GPL-2.0-or-later

use std::sync::atomic::{AtomicU8, Ordering, fence};

use nx2_mem::PhysicalMemory;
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
    memory: PhysicalMemory,
    cached_pages: Box<[AtomicU8]>,
}

fn range(addr: DAddr, size: u64) -> std::ops::Range<PAddr> {
    PAddr(addr)..PAddr(addr + size)
}

impl MaxwellDeviceMemoryManager {
    #[must_use]
    pub fn new(memory: PhysicalMemory) -> Self {
        let pages = memory.size().div_ceil(DEVICE_PAGESIZE);
        Self { memory, cached_pages: (0..pages).map(|_| AtomicU8::new(0)).collect() }
    }

    #[must_use]
    pub fn physical(&self) -> &PhysicalMemory {
        &self.memory
    }

    /// The part of a range that is memory.
    fn within(&self, address: DAddr, size: usize) -> usize {
        self.memory.size().saturating_sub(address).min(size as u64) as usize
    }

    /// Bytes outside of memory read as zero.
    pub fn read_block_unsafe(&self, address: DAddr, dest: &mut [u8]) {
        let (inside, outside) = dest.split_at_mut(self.within(address, dest.len()));
        if !inside.is_empty() {
            self.memory.copy_out(PAddr(address), inside);
        }
        outside.fill(0);
    }

    pub fn write_block_unsafe(&self, address: DAddr, src: &[u8]) {
        let inside = &src[..self.within(address, src.len())];
        if !inside.is_empty() {
            self.memory.copy_in(PAddr(address), inside);
        }
    }

    #[must_use]
    pub fn read_u32(&self, address: DAddr) -> u32 {
        let mut value = [0; 4];
        self.read_block_unsafe(address, &mut value);
        u32::from_le_bytes(value)
    }

    #[must_use]
    pub fn read_u64(&self, address: DAddr) -> u64 {
        let mut value = [0; 8];
        self.read_block_unsafe(address, &mut value);
        u64::from_le_bytes(value)
    }

    pub fn write_u32(&self, address: DAddr, value: u32) {
        self.write_block_unsafe(address, &value.to_le_bytes());
    }

    /// `Common::AtomicCompareAndSwap` on the word at an aligned address in memory: whether `expected` was there, and `value`
    /// is there now.
    #[must_use]
    pub fn compare_and_swap_u32(&self, address: DAddr, value: u32, expected: u32) -> bool {
        self.memory.compare_exchange(PAddr(address), expected, value) == expected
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
        size == 0 || addr >= self.memory.size()
    }

    /// Traps the guest's next read of these pages, to learn which GPU writes the CPU reads.
    pub fn arm_read_traps(&self, addr: DAddr, size: usize) {
        self.memory.tracker().mark_gpu_written(range(addr, size as u64));
    }

    /// Calls `f` with each watched page the guest wrote. The page is watched again first while a
    /// cache still counts on it.
    pub fn take_all_written(&self, mut f: impl FnMut(DAddr)) {
        let tracker = self.memory.tracker();
        tracker.take_all_written(|page| {
            if self.is_range_cached(page.0, DEVICE_PAGESIZE as usize) {
                tracker.watch(range(page.0, DEVICE_PAGESIZE));
            }
            f(page.0);
        });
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
            let mut cache_begin = 0;
            let mut cache_bytes = 0;
            let mut release_pending = |cache_begin: u64, cache_bytes: &mut u64| {
                if *cache_bytes > 0 {
                    let begin = cache_begin << DEVICE_PAGEBITS;
                    self.memory.tracker().watch(range(begin, *cache_bytes));
                    *cache_bytes = 0;
                }
            };
            for page in addr >> DEVICE_PAGEBITS..page_end {
                let count = &self.cached_pages[page as usize];
                let new_count =
                    count.fetch_add(delta as u8, Ordering::Release).wrapping_add(delta as u8);
                watch_changed |= new_count == u8::from(delta > 0);
                if delta > 0 && new_count == 1 {
                    if cache_bytes == 0 {
                        cache_begin = page;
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
