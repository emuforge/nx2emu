//! `video_core/buffer_cache/memory_tracker_base` (.h) (upstream reference).
//!
//! The managers lie in one vector, and the top tier has their places in it. Addresses past the
//! 36-bit space, which the C++ reads out of bounds for, have no manager.
//!
//! SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::collections::VecDeque;
use std::sync::Arc;

use crate::renderer_vulkan::FastHashSet;

use super::device_memory_manager::DeviceTracker;
use super::word_manager::{
    BYTES_PER_PAGE, BYTES_PER_WORD, CollectedRanges, T_DEFERRED_PAGE_CACHING, Type, WordManager,
};
use crate::cache_types::VAddr;
use crate::page_filter::PageFilter;

const MAX_CPU_PAGE_BITS: u64 = 36;
const HIGHER_PAGE_BITS: u64 = 22;
const HIGHER_PAGE_SIZE: u64 = 1 << HIGHER_PAGE_BITS;
const HIGHER_PAGE_MASK: u64 = HIGHER_PAGE_SIZE - 1;
const NUM_HIGH_PAGES: usize = 1 << (MAX_CPU_PAGE_BITS - HIGHER_PAGE_BITS);
const MANAGER_POOL_SIZE: usize = 32;
const TRACKED_WRITE_RING_SIZE: u64 = 64;
const NO_MANAGER: u32 = u32::MAX;

const fn align_down(value: u64, size: u64) -> u64 {
    value - value % size
}

const fn align_up(value: u64, size: u64) -> u64 {
    value.next_multiple_of(size)
}

#[derive(Clone, Copy, Default)]
struct TrackedWrite {
    begin: VAddr,
    end: VAddr,
}

/// What `IteratePages` calls its function with: the page, the offset in it and the bytes.
fn pages(cpu_address: VAddr, size: u64) -> impl Iterator<Item = (usize, u64, u64)> {
    let mut remaining_size = size;
    let mut page_index = (cpu_address >> HIGHER_PAGE_BITS) as usize;
    let mut page_offset = cpu_address & HIGHER_PAGE_MASK;
    std::iter::from_fn(move || {
        if remaining_size == 0 {
            return None;
        }
        let copy_amount = (HIGHER_PAGE_SIZE - page_offset).min(remaining_size);
        let page = (page_index, page_offset, copy_amount);
        page_index += 1;
        page_offset = 0;
        remaining_size -= copy_amount;
        Some(page)
    })
}

pub struct MemoryTrackerBase {
    top_tier: Box<[u32]>,
    /// One bit per 4 MiB manager: 1 while uncreated or while any word has CPU/Untracked pages.
    dirty_managers: Box<[u64]>,
    cpu_dirty_serial: u64,
    external_cpu_dirty_serial: u64,
    tracked_write_serial: u64,
    gpu_dirty_serial: u64,
    tracked_writes: [TrackedWrite; TRACKED_WRITE_RING_SIZE as usize],
    manager_pool: Vec<WordManager>,
    free_managers: VecDeque<u32>,
    cached_pages: FastHashSet<u32>,
    synchronized_ranges: [(VAddr, VAddr); 64],
    synchronized_mask: u64,
    ever_synchronized_pages: Arc<PageFilter>,
    device_tracker: Arc<dyn DeviceTracker>,
}

impl MemoryTrackerBase {
    #[must_use]
    pub fn new(device_tracker: Arc<dyn DeviceTracker>) -> Self {
        Self {
            top_tier: vec![NO_MANAGER; NUM_HIGH_PAGES].into_boxed_slice(),
            dirty_managers: vec![!0; NUM_HIGH_PAGES / 64].into_boxed_slice(),
            cpu_dirty_serial: 1,
            external_cpu_dirty_serial: 1,
            tracked_write_serial: 0,
            gpu_dirty_serial: 1,
            tracked_writes: [TrackedWrite::default(); TRACKED_WRITE_RING_SIZE as usize],
            manager_pool: Vec::new(),
            free_managers: VecDeque::new(),
            cached_pages: FastHashSet::default(),
            synchronized_ranges: [(0, 0); 64],
            synchronized_mask: 0,
            ever_synchronized_pages: Arc::new(PageFilter::new()),
            device_tracker,
        }
    }

    /// Returns the inclusive CPU modified range in a begin end pair
    #[must_use]
    pub fn modified_cpu_region(&mut self, query_cpu_addr: VAddr, query_size: u64) -> (u64, u64) {
        self.iterate_pairs(true, query_cpu_addr, query_size, Type::CPU)
    }

    /// Returns the inclusive GPU modified range in a begin end pair
    #[must_use]
    pub fn modified_gpu_region(&mut self, query_cpu_addr: VAddr, query_size: u64) -> (u64, u64) {
        self.iterate_pairs(false, query_cpu_addr, query_size, Type::GPU)
    }

    /// Returns true if a region has been modified from the CPU
    #[must_use]
    pub fn is_region_cpu_modified(&mut self, query_cpu_addr: VAddr, query_size: u64) -> bool {
        self.iterate_pages(true, query_cpu_addr, query_size, |manager, offset, size| {
            manager.is_region_modified(Type::CPU, offset, size)
        })
    }

    /// Returns true if every page in `[query_cpu_addr, query_cpu_addr + query_size)` has an
    /// initialized `WordManager` with neither `Type::CPU` nor `Type::Untracked` bits set.
    #[must_use]
    pub fn is_region_tracked_clean(&self, query_cpu_addr: VAddr, query_size: u64) -> bool {
        if query_size == 0 {
            return true;
        }
        let mut remaining_size = query_size;
        let mut page_index = (query_cpu_addr >> HIGHER_PAGE_BITS) as usize;
        let mut page_offset = query_cpu_addr & HIGHER_PAGE_MASK;
        while remaining_size > 0 {
            if page_index >= NUM_HIGH_PAGES {
                return false;
            }
            let manager_idx = self.top_tier[page_index];
            if manager_idx == NO_MANAGER {
                return false;
            }
            let amount = (HIGHER_PAGE_SIZE - page_offset).min(remaining_size);
            let manager = &self.manager_pool[manager_idx as usize];
            if manager.is_region_modified(Type::CPU, page_offset, amount)
                || manager.is_region_modified(Type::Untracked, page_offset, amount)
            {
                return false;
            }
            page_index += 1;
            page_offset = 0;
            remaining_size -= amount;
        }
        true
    }

    /// Returns true if a region has been modified from the GPU
    #[must_use]
    pub fn is_region_gpu_modified(&mut self, query_cpu_addr: VAddr, query_size: u64) -> bool {
        self.iterate_pages(false, query_cpu_addr, query_size, |manager, offset, size| {
            manager.is_region_modified(Type::GPU, offset, size)
        })
    }

    /// Returns true if a region has been marked as Preflushable
    #[must_use]
    pub fn is_region_preflushable(&mut self, query_cpu_addr: VAddr, query_size: u64) -> bool {
        self.iterate_pages(false, query_cpu_addr, query_size, |manager, offset, size| {
            manager.is_region_modified(Type::Preflushable, offset, size)
        })
    }

    fn change_region_state(&mut self, type_: Type, enable: bool, addr: VAddr, size: u64) {
        self.iterate_pages(true, addr, size, |manager, offset, size| {
            manager.change_region_state(type_, enable, manager.cpu_addr + offset, size);
            false
        });
    }

    /// Mark region as CPU modified, notifying the device_tracker about this change
    pub fn mark_region_as_cpu_modified(&mut self, dirty_cpu_addr: VAddr, query_size: u64) {
        self.forget_synchronized(dirty_cpu_addr, query_size);
        self.mark_managers_dirty_tracked(dirty_cpu_addr, query_size);
        self.change_region_state(Type::CPU, true, dirty_cpu_addr, query_size);
    }

    /// As `mark_region_as_cpu_modified`, for data the GPU's own engines wrote to guest memory
    /// (inline constant buffer data): the pages stay tracked, and the next upload has nothing to
    /// track again.
    pub fn mark_region_as_written_tracked(&mut self, dirty_cpu_addr: VAddr, query_size: u64) {
        self.forget_synchronized(dirty_cpu_addr, query_size);
        self.mark_managers_dirty_tracked(dirty_cpu_addr, query_size);
        self.iterate_pages(true, dirty_cpu_addr, query_size, |manager, offset, size| {
            manager.mark_written_tracked(manager.cpu_addr + offset, size);
            false
        });
    }

    /// Unmark region as CPU modified, notifying the device_tracker about this change
    pub fn unmark_region_as_cpu_modified(&mut self, dirty_cpu_addr: VAddr, query_size: u64) {
        self.ever_synchronized_pages.mark(dirty_cpu_addr, query_size);
        for (page_index, offset, size) in pages(dirty_cpu_addr, query_size) {
            let Some(manager) = self.manager(true, page_index) else { continue };
            manager.change_region_state(Type::CPU, false, manager.cpu_addr + offset, size);
            if manager.all_clean() {
                self.clear_manager_dirty(page_index);
            }
        }
    }

    /// Mark region as modified from the host GPU
    pub fn mark_region_as_gpu_modified(&mut self, dirty_cpu_addr: VAddr, query_size: u64) {
        self.gpu_dirty_serial += 1;
        self.ever_synchronized_pages.mark(dirty_cpu_addr, query_size);
        self.change_region_state(Type::GPU, true, dirty_cpu_addr, query_size);
    }

    /// Mark region as preflushable
    pub fn mark_region_as_preflushable(&mut self, dirty_cpu_addr: VAddr, query_size: u64) {
        self.ever_synchronized_pages.mark(dirty_cpu_addr, query_size);
        self.change_region_state(Type::Preflushable, true, dirty_cpu_addr, query_size);
    }

    /// Unmark region as modified from the host GPU
    pub fn unmark_region_as_gpu_modified(&mut self, dirty_cpu_addr: VAddr, query_size: u64) {
        self.gpu_dirty_serial += 1;
        self.change_region_state(Type::GPU, false, dirty_cpu_addr, query_size);
    }

    /// Unmark region as preflushable
    pub fn unmark_region_as_preflushable(&mut self, dirty_cpu_addr: VAddr, query_size: u64) {
        self.change_region_state(Type::Preflushable, false, dirty_cpu_addr, query_size);
    }

    /// Mark region as modified from the CPU
    /// but don't mark it as modified until `flush_cached_writes` is called.
    pub fn cached_cpu_write(&mut self, dirty_cpu_addr: VAddr, query_size: u64) {
        self.forget_synchronized(dirty_cpu_addr, query_size);
        self.mark_managers_dirty(dirty_cpu_addr, query_size);
        for (page_index, offset, size) in pages(dirty_cpu_addr, query_size) {
            let Some(manager) = self.manager(true, page_index) else { continue };
            manager.change_region_state(Type::CachedCPU, true, manager.cpu_addr + offset, size);
            self.cached_pages.insert(page_index as u32);
        }
    }

    /// Flushes cached CPU writes, and notify the device_tracker about the deltas
    pub fn flush_cached_writes_in(&mut self, query_cpu_addr: VAddr, query_size: u64) {
        // Each manager flushes all of its cached writes.
        let first = align_down(query_cpu_addr, HIGHER_PAGE_SIZE);
        let last = align_up(query_cpu_addr + query_size, HIGHER_PAGE_SIZE);
        self.forget_synchronized(first, last - first);
        self.mark_managers_dirty(first, last - first);
        self.iterate_pages(false, query_cpu_addr, query_size, |manager, _, _| {
            manager.flush_cached_writes();
            false
        });
    }

    pub fn flush_cached_writes(&mut self) {
        // Only the watched ranges in pages whose cached writes become CPU writes now.
        let cached_pages = std::mem::take(&mut self.cached_pages);
        for &id in &cached_pages {
            self.forget_synchronized(u64::from(id) << HIGHER_PAGE_BITS, HIGHER_PAGE_SIZE);
            self.mark_manager_dirty(id as usize);
        }
        for &id in &cached_pages {
            if let Some(manager) = self.manager(false, id as usize) {
                manager.flush_cached_writes();
            }
        }
    }

    /// A range an upload scan just cleared. Only a CPU mark or a cached-write flush sets CPU or
    /// Untracked bits again, so until one reaches its pages another scan would find and change
    /// nothing.
    pub fn watch_synchronized(&mut self, slot: u32, cpu_addr: VAddr, size: u64) {
        self.synchronized_ranges[slot as usize] =
            (align_down(cpu_addr, BYTES_PER_PAGE), align_up(cpu_addr + size, BYTES_PER_PAGE));
        self.synchronized_mask |= 1 << slot;
    }

    #[must_use]
    pub fn is_synchronized(&self, slot: u32) -> bool {
        (self.synchronized_mask >> slot) & 1 != 0
    }

    /// Call 'func' for each CPU modified range and unmark those pages as CPU modified.
    /// Returns whether any untracked page was newly tracked during the call.
    pub fn for_each_upload_range(
        &mut self,
        query_cpu_range: VAddr,
        query_size: u64,
        mut func: impl FnMut(VAddr, u64),
    ) -> bool {
        let ever_synchronized_pages = Arc::clone(&self.ever_synchronized_pages);
        let mut upload = |address, size| {
            ever_synchronized_pages.mark(address, size);
            func(address, size);
        };
        let mut batch_ranges = CollectedRanges::new();
        for (page_index, offset, size) in pages(query_cpu_range, query_size) {
            let Some(manager) = self.manager(true, page_index) else { continue };
            let begin = manager.cpu_addr + offset;
            let batch = Some(&mut batch_ranges);
            manager.for_each_modified_range(Type::CPU, true, begin, size, &mut upload, batch);
            if manager.all_clean() {
                self.clear_manager_dirty(page_index);
            }
        }
        if batch_ranges.is_empty() {
            return false;
        }
        self.apply_batch_track_ranges(&mut batch_ranges);
        true
    }

    /// Call 'func' for each range marked as Preflushable
    pub fn for_each_preflushable_range(
        &mut self,
        query_cpu_range: VAddr,
        query_size: u64,
        mut func: impl FnMut(VAddr, u64),
    ) {
        self.iterate_pages(false, query_cpu_range, query_size, |manager, offset, size| {
            let begin = manager.cpu_addr + offset;
            let type_ = Type::Preflushable;
            manager.for_each_modified_range(type_, false, begin, size, &mut func, None);
            false
        });
    }

    /// Call 'func' for each GPU modified range and unmark those pages as GPU modified
    pub fn for_each_download_range(
        &mut self,
        query_cpu_range: VAddr,
        query_size: u64,
        clear: bool,
        mut func: impl FnMut(VAddr, u64),
    ) {
        if clear {
            self.gpu_dirty_serial += 1;
        }
        self.iterate_pages(false, query_cpu_range, query_size, |manager, offset, size| {
            let begin = manager.cpu_addr + offset;
            manager.for_each_modified_range(Type::GPU, clear, begin, size, &mut func, None);
            false
        });
    }

    pub fn for_each_download_range_and_clear(
        &mut self,
        query_cpu_range: VAddr,
        query_size: u64,
        func: impl FnMut(VAddr, u64),
    ) {
        self.for_each_download_range(query_cpu_range, query_size, true, func);
    }

    /// `for_each_upload_range` without the clean words at either end of each manager's part of the
    /// range: they have nothing to find or change.
    pub fn for_each_dirty_upload_range(
        &mut self,
        query_cpu_range: VAddr,
        query_size: u64,
        mut func: impl FnMut(VAddr, u64),
    ) -> bool {
        if query_size == 0 {
            return false;
        }
        let first_page = (query_cpu_range >> HIGHER_PAGE_BITS) as usize;
        let last_page = ((query_cpu_range + query_size - 1) >> HIGHER_PAGE_BITS) as usize;
        let clamped_last = last_page.min(NUM_HIGH_PAGES - 1);
        if first_page > clamped_last {
            return false;
        }
        // Single-manager fast path (common for draws): check the single dirty bit before cloning
        // `ever_synchronized_pages` or setting up `CollectedRanges`.
        if first_page == clamped_last {
            if (self.dirty_managers[first_page >> 6] & (1u64 << (first_page & 63))) == 0 {
                return false;
            }
            let offset = query_cpu_range & HIGHER_PAGE_MASK;
            let end_in_page = HIGHER_PAGE_SIZE.min(offset + query_size);
            let fw = (offset / BYTES_PER_WORD) as usize;
            let lw = ((end_in_page - 1) / BYTES_PER_WORD) as usize;
            let mut dirty = {
                let Some(manager) = self.manager(true, first_page) else {
                    return false;
                };
                let d = manager.dirty_words(fw, lw);
                if d == 0
                    || (fw == lw && manager.is_single_word_clean(offset, end_in_page - offset))
                {
                    return false;
                }
                d
            };
            let ever_synchronized_pages = Arc::clone(&self.ever_synchronized_pages);
            let mut upload = |address, size| {
                ever_synchronized_pages.mark(address, size);
                func(address, size);
            };
            let mut batch_ranges = CollectedRanges::new();
            let manager = self.manager(true, first_page).expect("a page of the space");
            while dirty != 0 {
                let run_first = dirty.trailing_zeros();
                let run_len = (dirty >> run_first).trailing_ones();
                dirty ^= if run_len == 64 { !0 } else { ((1u64 << run_len) - 1) << run_first };
                let begin = offset.max(u64::from(run_first) * BYTES_PER_WORD);
                let end = end_in_page.min(u64::from(run_first + run_len) * BYTES_PER_WORD);
                let at = manager.cpu_addr + begin;
                let bytes = end - begin;
                manager.for_each_modified_range(
                    Type::CPU,
                    true,
                    at,
                    bytes,
                    &mut upload,
                    Some(&mut batch_ranges),
                );
            }
            if manager.all_clean() {
                self.clear_manager_dirty(first_page);
            }
            if batch_ranges.is_empty() {
                return false;
            }
            self.apply_batch_track_ranges(&mut batch_ranges);
            return true;
        }
        let mut ever_synchronized_pages: Option<Arc<PageFilter>> = None;
        let mut batch_ranges = CollectedRanges::new();
        let range_end = query_cpu_range + query_size;
        let first_word = first_page >> 6;
        let last_word = clamped_last >> 6;
        for w in first_word..=last_word {
            let mut mask = !0u64;
            if w == first_word {
                mask &= !0 << (first_page & 63);
            }
            if w == last_word {
                mask &= !0 >> (63 - (clamped_last & 63));
            }
            let mut bits = self.dirty_managers[w] & mask;
            if bits == 0 {
                continue;
            }
            let ever = ever_synchronized_pages
                .get_or_insert_with(|| Arc::clone(&self.ever_synchronized_pages));
            let mut upload = |address, size| {
                ever.mark(address, size);
                func(address, size);
            };
            while bits != 0 {
                let page_index = (w << 6) | bits.trailing_zeros() as usize;
                bits &= bits - 1;
                let page_base = (page_index as u64) << HIGHER_PAGE_BITS;
                let offset =
                    if page_index == first_page { query_cpu_range & HIGHER_PAGE_MASK } else { 0 };
                let end_in_page = HIGHER_PAGE_SIZE.min(range_end - page_base);
                let manager = self.manager(true, page_index).expect("a page of the space");
                let fw = (offset / BYTES_PER_WORD) as usize;
                let lw = ((end_in_page - 1) / BYTES_PER_WORD) as usize;
                let mut dirty = manager.dirty_words(fw, lw);
                if dirty == 0
                    || (fw == lw && manager.is_single_word_clean(offset, end_in_page - offset))
                {
                    continue;
                }
                while dirty != 0 {
                    let run_first = dirty.trailing_zeros();
                    let run_len = (dirty >> run_first).trailing_ones();
                    dirty ^= if run_len == 64 { !0 } else { ((1u64 << run_len) - 1) << run_first };
                    let begin = offset.max(u64::from(run_first) * BYTES_PER_WORD);
                    let end = end_in_page.min(u64::from(run_first + run_len) * BYTES_PER_WORD);
                    let batch = Some(&mut batch_ranges);
                    let at = manager.cpu_addr + begin;
                    let bytes = end - begin;
                    manager.for_each_modified_range(Type::CPU, true, at, bytes, &mut upload, batch);
                }
                if manager.all_clean() {
                    self.clear_manager_dirty(page_index);
                }
            }
        }
        if batch_ranges.is_empty() {
            return false;
        }
        self.apply_batch_track_ranges(&mut batch_ranges);
        true
    }

    fn apply_batch_track_ranges(&self, ranges: &mut CollectedRanges) {
        debug_assert!(
            T_DEFERRED_PAGE_CACHING.with_borrow(Option::is_none),
            "pages are tracked while a deferred page caching scope is active"
        );
        if ranges.len() > 1 {
            ranges.sort_unstable_by_key(|range| range.0);
            WordManager::coalesce_in_place(ranges);
        }
        self.device_tracker.update_pages_cached_batch(ranges, 1);
    }

    /// Whether a page of the range ever left the CPU-modified state (an upload or an unmark) or was
    /// marked GPU-modified or preflushable. Any thread, without a lock.
    #[must_use]
    pub fn is_region_ever_synchronized(&self, query_cpu_addr: VAddr, query_size: u64) -> bool {
        self.ever_synchronized_pages.any(query_cpu_addr, query_size)
    }

    /// The filter behind `is_region_ever_synchronized`, for threads that do not hold the cache.
    #[must_use]
    pub fn ever_synchronized_pages(&self) -> Arc<PageFilter> {
        Arc::clone(&self.ever_synchronized_pages)
    }

    /// Verify mode: true when the clean words of the managers over a range match a recount.
    #[must_use]
    pub fn clean_words_hold(&self, query_cpu_addr: VAddr, query_size: u64) -> bool {
        let first = (query_cpu_addr >> HIGHER_PAGE_BITS) as usize;
        let last = ((query_cpu_addr + query_size.max(1) - 1) >> HIGHER_PAGE_BITS) as usize;
        (first..=last.min(NUM_HIGH_PAGES - 1)).all(|page_index| {
            let manager = self.manager_pool.get(self.top_tier[page_index] as usize);
            manager.is_none_or(WordManager::clean_words_hold)
                && (self.is_manager_dirty(page_index)
                    || manager.is_some_and(WordManager::all_clean))
        })
    }

    #[must_use]
    pub fn cpu_dirty_serial(&self) -> u64 {
        self.cpu_dirty_serial
    }

    #[must_use]
    pub fn external_cpu_dirty_serial(&self) -> u64 {
        self.external_cpu_dirty_serial
    }

    #[must_use]
    pub fn tracked_write_serial(&self) -> u64 {
        self.tracked_write_serial
    }

    pub fn note_external_cpu_write(&mut self) {
        self.cpu_dirty_serial += 1;
        self.external_cpu_dirty_serial += 1;
    }

    pub fn note_tracked_write(&mut self, addr: VAddr, size: u64) {
        if size == 0 {
            return;
        }
        self.forget_synchronized(addr, size);
        self.push_tracked_write(addr, size);
    }

    fn push_tracked_write(&mut self, addr: VAddr, size: u64) {
        self.cpu_dirty_serial += 1;
        self.tracked_write_serial += 1;
        self.tracked_writes[(self.tracked_write_serial % TRACKED_WRITE_RING_SIZE) as usize] =
            TrackedWrite { begin: addr, end: addr + size };
    }

    #[must_use]
    pub fn clean_since(
        &self,
        saved_ext_serial: u64,
        saved_tracked_serial: u64,
        addr: VAddr,
        size: u64,
    ) -> bool {
        if self.external_cpu_dirty_serial != saved_ext_serial {
            return false;
        }
        let diff = self.tracked_write_serial.wrapping_sub(saved_tracked_serial);
        if diff == 0 || size == 0 {
            return true;
        }
        if diff > TRACKED_WRITE_RING_SIZE {
            return false;
        }
        let end = addr + size;
        (saved_tracked_serial + 1..=self.tracked_write_serial).all(|serial| {
            let write = self.tracked_writes[(serial % TRACKED_WRITE_RING_SIZE) as usize];
            !(write.begin < end && addr < write.end)
        })
    }

    #[must_use]
    pub fn gpu_dirty_serial(&self) -> u64 {
        self.gpu_dirty_serial
    }

    fn is_manager_dirty(&self, page_index: usize) -> bool {
        (self.dirty_managers[page_index >> 6] >> (page_index & 63)) & 1 != 0
    }

    fn mark_manager_dirty(&mut self, page_index: usize) {
        self.cpu_dirty_serial += 1;
        self.external_cpu_dirty_serial += 1;
        self.set_managers_dirty(page_index, page_index);
    }

    fn clear_manager_dirty(&mut self, page_index: usize) {
        if page_index < NUM_HIGH_PAGES {
            self.dirty_managers[page_index >> 6] &= !(1 << (page_index & 63));
        }
    }

    fn set_managers_dirty(&mut self, first: usize, last: usize) {
        for page in first..=last.min(NUM_HIGH_PAGES - 1) {
            self.dirty_managers[page >> 6] |= 1 << (page & 63);
        }
    }

    fn mark_managers_dirty(&mut self, addr: VAddr, size: u64) {
        if size == 0 {
            return;
        }
        self.cpu_dirty_serial += 1;
        self.external_cpu_dirty_serial += 1;
        let last = (addr + size - 1) >> HIGHER_PAGE_BITS;
        self.set_managers_dirty((addr >> HIGHER_PAGE_BITS) as usize, last as usize);
    }

    fn mark_managers_dirty_tracked(&mut self, addr: VAddr, size: u64) {
        if size == 0 {
            return;
        }
        self.push_tracked_write(addr, size);
        let last = (addr + size - 1) >> HIGHER_PAGE_BITS;
        self.set_managers_dirty((addr >> HIGHER_PAGE_BITS) as usize, last as usize);
    }

    /// The tracker marks whole pages: a write next to a range on one of its pages reaches it.
    fn forget_synchronized(&mut self, cpu_addr: VAddr, size: u64) {
        let write_begin = align_down(cpu_addr, BYTES_PER_PAGE);
        let write_end = align_up(cpu_addr + size, BYTES_PER_PAGE);
        let mut mask = self.synchronized_mask;
        while mask != 0 {
            let slot = mask.trailing_zeros();
            mask &= mask - 1;
            let (begin, end) = self.synchronized_ranges[slot as usize];
            if write_begin < end && begin < write_end {
                self.synchronized_mask &= !(1 << slot);
            }
        }
    }

    /// Calls `func` with the managers of a range until it returns true.
    fn iterate_pages(
        &mut self,
        create_region_on_fail: bool,
        cpu_address: VAddr,
        size: u64,
        mut func: impl FnMut(&mut WordManager, u64, u64) -> bool,
    ) -> bool {
        pages(cpu_address, size).any(|(page_index, offset, size)| {
            self.manager(create_region_on_fail, page_index)
                .is_some_and(|manager| func(manager, offset, size))
        })
    }

    fn iterate_pairs(
        &mut self,
        create_region_on_fail: bool,
        cpu_address: VAddr,
        size: u64,
        type_: Type,
    ) -> (u64, u64) {
        let mut begin = u64::MAX;
        let mut end = 0;
        for (page_index, offset, size) in pages(cpu_address, size) {
            let Some(manager) = self.manager(create_region_on_fail, page_index) else { continue };
            let (new_begin, new_end) = manager.modified_region(type_, offset, size);
            if new_begin != 0 || new_end != 0 {
                let base_address = (page_index as u64) << HIGHER_PAGE_BITS;
                begin = begin.min(new_begin + base_address);
                end = end.max(new_end + base_address);
            }
        }
        if begin < end { (begin, end) } else { (0, 0) }
    }

    fn manager(&mut self, create: bool, page_index: usize) -> Option<&mut WordManager> {
        let mut at = *self.top_tier.get(page_index)?;
        if at == NO_MANAGER {
            if !create {
                return None;
            }
            at = self.create_region(page_index);
        }
        Some(&mut self.manager_pool[at as usize])
    }

    fn create_region(&mut self, page_index: usize) -> u32 {
        let base_cpu_addr = (page_index as u64) << HIGHER_PAGE_BITS;
        let manager = self.get_new_manager(base_cpu_addr);
        self.top_tier[page_index] = manager;
        manager
    }

    fn get_new_manager(&mut self, base_cpu_address: VAddr) -> u32 {
        if self.free_managers.is_empty() {
            for _ in 0..MANAGER_POOL_SIZE {
                self.free_managers.push_back(self.manager_pool.len() as u32);
                self.manager_pool.push(WordManager::new(0, Arc::clone(&self.device_tracker)));
            }
        }
        let new_manager = self.free_managers.pop_front().expect("a free manager");
        self.manager_pool[new_manager as usize].cpu_addr = base_cpu_address;
        new_manager
    }
}
