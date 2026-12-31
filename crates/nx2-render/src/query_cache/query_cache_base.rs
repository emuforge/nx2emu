//! `video_core/query_cache/query_cache_base` (.h) (upstream reference).
//!
//! Functions that call back into the rasterizer in C++ get what they reach there as arguments. The locks against the fencing
//! thread are left out: it takes the rasterizer's before it calls anything here.
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use crate::cache_types::{DAddr, DEVICE_PAGEBITS, DEVICE_PAGEMASK, VAddr};
use crate::page_filter::{ActivePageFilter, PageFilter};
use crate::query_cache::query_base::QueryBase;
use crate::query_cache::query_cache_::MAX_QUERY_TYPES;
use crate::query_cache::types::QueryType;
use crate::renderer_vulkan::FastHashMap;
use crate::renderer_vulkan::vk_query_cache::{QueryCacheRuntime, QueryContext};

/// `found_query` is a copy: it is only read.
#[derive(Clone, Copy, Debug, Default)]
pub struct LookupData {
    pub address: VAddr,
    pub found_query: Option<QueryBase>,
}

/// 5 bits of the streamer's id above 27 bits of the query's.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct QueryLocation {
    pub raw: u32,
}

impl QueryLocation {
    #[must_use]
    pub const fn new(stream_id: usize, query_id: usize) -> Self {
        Self { raw: (stream_id as u32) << 27 | (query_id as u32 & 0x07FF_FFFF) }
    }
    #[must_use]
    pub const fn stream_id(self) -> usize {
        (self.raw >> 27) as usize
    }
    #[must_use]
    pub const fn query_id(self) -> usize {
        (self.raw & 0x07FF_FFFF) as usize
    }
    #[must_use]
    pub const fn unpack(self) -> (usize, usize) {
        (self.stream_id(), self.query_id())
    }
}

#[derive(Clone, Debug)]
pub(super) struct PendingPage {
    mask: [u64; 4],
    slot_counts: Box<[u16; 256]>,
    page_count: u32,
}

impl Default for PendingPage {
    fn default() -> Self {
        Self { mask: [0; 4], slot_counts: Box::new([0; 256]), page_count: 0 }
    }
}

const PENDING_SMALL_CAP: usize = 32;

struct PendingReportsState {
    small: [(DAddr, u32); PENDING_SMALL_CAP],
    small_len: usize,
    overflowed: bool,
    pending_reports: FastHashMap<DAddr, u32>,
    pending_pages: FastHashMap<DAddr, PendingPage>,
    free_pages: Vec<PendingPage>,
}

impl Default for PendingReportsState {
    fn default() -> Self {
        Self {
            small: [(0, 0); PENDING_SMALL_CAP],
            small_len: 0,
            overflowed: false,
            pending_reports: FastHashMap::default(),
            pending_pages: FastHashMap::default(),
            free_pages: Vec::new(),
        }
    }
}

/// Thread-safe tracker for query reports whose writes have not yet landed (`QueryFlushesOnBack`,
/// The upstream reference `query_cache_base.h:141-225`). An atomic total count and lock-free
/// [`ActivePageFilter`] reject non-query pages lock-free; up to 32 concurrent addresses live in
/// a flat inline table without hashing, overflowing transparently into per-page bitmasks.
#[derive(Default)]
pub struct PendingReports {
    pending_total: AtomicUsize,
    pending_page_filter: ActivePageFilter,
    state: Mutex<PendingReportsState>,
}

impl PendingReports {
    /// The pages and slots of 16 bytes that a report at `addr` reaches.
    #[inline]
    fn report_slots(addr: DAddr) -> [Option<(DAddr, usize)>; 2] {
        let slot =
            |addr: DAddr| (addr >> DEVICE_PAGEBITS, ((addr & DEVICE_PAGEMASK) >> 4) as usize);
        let (first, second) = (slot(addr), slot(addr.saturating_add(15)));
        [Some(first), (first != second).then_some(second)]
    }

    #[inline]
    fn report_pages(addr: DAddr) -> [Option<DAddr>; 2] {
        let first = addr >> DEVICE_PAGEBITS;
        let second = addr.saturating_add(15) >> DEVICE_PAGEBITS;
        [Some(first), (first != second).then_some(second)]
    }

    fn insert_overflow_page_slots(&self, state: &mut PendingReportsState, addr: DAddr) {
        let PendingReportsState { pending_pages, free_pages, .. } = state;
        for (page, slot) in Self::report_slots(addr).into_iter().flatten() {
            let entry =
                pending_pages.entry(page).or_insert_with(|| free_pages.pop().unwrap_or_default());
            entry.slot_counts[slot] += 1;
            if entry.slot_counts[slot] == 1 {
                entry.mask[slot >> 6] |= 1 << (slot & 63);
            }
            entry.page_count += 1;
            if entry.page_count == 1 {
                self.pending_page_filter.set_page(page);
            }
        }
    }

    pub fn note_pending_report(&self, addr: DAddr) {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if !state.overflowed {
            for i in 0..state.small_len {
                if state.small[i].0 == addr {
                    state.small[i].1 += 1;
                    return;
                }
            }
            if state.small_len < PENDING_SMALL_CAP {
                let len = state.small_len;
                state.small[len] = (addr, 1);
                state.small_len = len + 1;
                for page in Self::report_pages(addr).into_iter().flatten() {
                    self.pending_page_filter.set_page(page);
                }
                self.pending_total.fetch_add(1, Ordering::Release);
                return;
            }
            // Promote inline table to overflow hash maps.
            state.overflowed = true;
            let len = state.small_len;
            state.small_len = 0;
            for i in 0..len {
                let (existing_addr, existing_count) = state.small[i];
                state.pending_reports.insert(existing_addr, existing_count);
                self.insert_overflow_page_slots(&mut state, existing_addr);
            }
        }
        let count = state.pending_reports.entry(addr).or_default();
        *count += 1;
        if *count == 1 {
            self.insert_overflow_page_slots(&mut state, addr);
            self.pending_total.fetch_add(1, Ordering::Release);
        }
    }

    pub fn note_report_landed(&self, addr: DAddr) -> bool {
        if self.pending_total.load(Ordering::Acquire) == 0
            || !self.pending_page_filter.any(addr, 16)
        {
            return false;
        }
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if !state.overflowed {
            let mut found = None;
            for i in 0..state.small_len {
                if state.small[i].0 == addr {
                    found = Some(i);
                    break;
                }
            }
            let Some(idx) = found else { return false };
            state.small[idx].1 -= 1;
            if state.small[idx].1 == 0 {
                state.small_len -= 1;
                state.small[idx] = state.small[state.small_len];
                for page in Self::report_pages(addr).into_iter().flatten() {
                    let still_has_page = state.small[..state.small_len].iter().any(|&(a, _)| {
                        (a >> DEVICE_PAGEBITS) == page
                            || (a.saturating_add(15) >> DEVICE_PAGEBITS) == page
                    });
                    if !still_has_page {
                        self.pending_page_filter.clear_page(page);
                    }
                }
                self.pending_total.fetch_sub(1, Ordering::Release);
            }
            return true;
        }
        let Some(count) = state.pending_reports.get_mut(&addr) else { return false };
        *count -= 1;
        if *count == 0 {
            state.pending_reports.remove(&addr);
            let PendingReportsState { pending_pages, free_pages, .. } = &mut *state;
            for (page, slot) in Self::report_slots(addr).into_iter().flatten() {
                let Some(entry) = pending_pages.get_mut(&page) else { continue };
                entry.slot_counts[slot] -= 1;
                if entry.slot_counts[slot] == 0 {
                    entry.mask[slot >> 6] &= !(1 << (slot & 63));
                }
                entry.page_count -= 1;
                if entry.page_count == 0 {
                    self.pending_page_filter.clear_page(page);
                    if let Some(recycled) = pending_pages.remove(&page)
                        && free_pages.len() < 64
                    {
                        free_pages.push(recycled);
                    }
                }
            }
            if state.pending_reports.is_empty() {
                state.overflowed = false;
            }
            self.pending_total.fetch_sub(1, Ordering::Release);
        }
        true
    }

    /// Any thread: whether a report whose value (and timestamp, 16 bytes) reaches into `[addr, addr + size)`
    /// is still to land.
    #[must_use]
    pub fn has_pending_reports(&self, addr: DAddr, size: u64) -> bool {
        if size == 0
            || self.pending_total.load(Ordering::Acquire) == 0
            || !self.pending_page_filter.any(addr, size)
        {
            return false;
        }
        let end = addr.saturating_add(size);
        let state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if !state.overflowed {
            return state.small[..state.small_len]
                .iter()
                .any(|&(base, _)| base < end && base.saturating_add(16) > addr);
        }
        let first_page = addr >> DEVICE_PAGEBITS;
        let last_page = (end - 1) >> DEVICE_PAGEBITS;
        let page_overlaps = |page: DAddr, entry: &PendingPage| {
            let lo = if page == first_page { addr & DEVICE_PAGEMASK } else { 0 };
            let hi = if page == last_page { (end - 1) & DEVICE_PAGEMASK } else { DEVICE_PAGEMASK };
            let first_slot = lo >> 4;
            let last_slot = hi >> 4;
            let (fw, lw) = ((first_slot >> 6) as usize, (last_slot >> 6) as usize);
            (fw..=lw).any(|w| {
                let mut m = !0u64;
                if w == fw {
                    m &= !0 << (first_slot & 63);
                }
                if w == lw {
                    m &= !0 >> (63 - (last_slot & 63));
                }
                entry.mask[w] & m != 0
            })
        };
        if state.pending_pages.is_empty() {
            return false;
        }
        if last_page - first_page < state.pending_pages.len() as u64 {
            return (first_page..=last_page)
                .any(|p| state.pending_pages.get(&p).is_some_and(|entry| page_overlaps(p, entry)));
        }
        state.pending_pages.iter().any(|(&page, entry)| {
            page >= first_page && page <= last_page && page_overlaps(page, entry)
        })
    }
}

type ContentCache = FastHashMap<u64, FastHashMap<u32, QueryLocation>>;

pub struct QueryCacheBase {
    /// Device pages this cache ever registered objects on (InnerInvalidation skips the rest).
    pub page_filter: PageFilter,
    /// Device pages currently holding at least one live cached query report.
    pub active_page_filter: ActivePageFilter,
    /// Reports whose writes are still in flight (checked lock-free on `GPUBack`/`Front`).
    pub pending_reports: Arc<PendingReports>,

    pub(super) cached_queries: ContentCache,
    /// Report base -> timestamp. Query slots can be reused before WFI, so keep values independent of streamer-local query IDs.
    pub(super) pending_timestamps: FastHashMap<DAddr, u64>,
    /// Lock-free mirror of `!pending_timestamps.is_empty()` for `GPUBack` fast-path checks.
    pub(super) pending_timestamps_active: std::sync::atomic::AtomicBool,
    /// True once any non-16-byte-aligned report base has been inserted into `pending_timestamps`.
    pub(super) has_unaligned_timestamps: bool,

    // QueryCacheBaseImpl
    /// The runtime's streamers have the ids of their query types: `runtime.get_streamer_interface(..)` stands for the array of
    /// pointers.
    pub(super) streamer_mask: u64,
    pub(super) flushes_pending: VecDeque<u64>,
    pub(super) pending_unregister: Vec<QueryLocation>,
    /// `unregister_pending`'s ids to free, by streamer, kept with their capacity.
    pub(super) unregister_scratch: [Vec<usize>; MAX_QUERY_TYPES],
}

const REPORT_SIZE: u64 = 16;

impl QueryCacheBase {
    pub fn invalidate_region(&mut self, runtime: &mut QueryCacheRuntime, addr: VAddr, size: usize) {
        // Compute inline writes come by the thousand a frame, mostly where no report ever was:
        // pages never registered (page_filter) need no look under cache_mutex.
        if !self.page_filter.any(addr, size as u64) {
            return;
        }
        // A write can overlap only the timestamp, outside the normal four-byte probe.
        if self.has_pending_timestamps() {
            self.cancel_pending_timestamps(addr, size as u64, 0);
        }
        self.iterate_cache::<true>(runtime, addr, size, |runtime, location| {
            Self::invalidate_query(runtime, location);
            false
        });
    }

    /// True when the caller has to release its fences (`RequestGuestHostSync`), which is last in C++ too.
    #[must_use]
    pub fn flush_region(
        &mut self,
        runtime: &mut QueryCacheRuntime,
        context: &mut QueryContext<'_>,
        addr: VAddr,
        size: usize,
    ) -> bool {
        self.semi_flush_region(runtime, context, addr, size)
    }

    /// Writes out the finalized reports in the region. True when some still wait for host results.
    pub fn semi_flush_region(
        &mut self,
        runtime: &mut QueryCacheRuntime,
        context: &mut QueryContext<'_>,
        addr: VAddr,
        size: usize,
    ) -> bool {
        if !self.page_filter.any(addr, size as u64) {
            return false;
        }
        let mut result = false;
        // Visits every query in the range: each final value not written yet is written here.
        self.iterate_cache::<false>(runtime, addr, size, |runtime, location| {
            result |= Self::semi_flush_query_dirty(runtime, context, location);
            false
        });
        result
    }

    #[must_use]
    pub fn build_mask(types: &[QueryType]) -> u64 {
        types.iter().fold(0, |mask, query_type| mask | 1 << query_type.0)
    }

    /// Any thread: whether the cache holds a report that can still land in [addr, addr + size),
    /// written out by SemiFlushRegion or once its host result comes in: one whose value and
    /// timestamp (16 bytes from its address) reach into the range.
    #[must_use]
    pub fn holds_queries(&self, addr: VAddr, size: usize) -> bool {
        if size == 0 {
            return false;
        }
        let begin = addr.saturating_sub(REPORT_SIZE - 1);
        let end = addr + size as u64;
        if !self.page_filter.any(begin, end - begin) {
            return false;
        }
        for page in begin >> DEVICE_PAGEBITS..=(end - 1) >> DEVICE_PAGEBITS {
            let Some(contents) = self.cached_queries.get(&page) else { continue };
            let page_start = page << DEVICE_PAGEBITS;
            for &offset in contents.keys() {
                let query = page_start + u64::from(offset);
                if query >= begin && query < end {
                    return true;
                }
            }
        }
        false
    }

    /// NX2EMU_RENDER_QUERY_FLUSH_E: a report whose value is still to land, from before it is
    /// recorded until its operation wrote or discarded it.
    pub fn note_pending_report(&self, addr: DAddr) {
        self.pending_reports.note_pending_report(addr);
    }

    /// False when no report was pending there (must not happen).
    pub fn note_report_landed(&self, addr: DAddr) -> bool {
        self.pending_reports.note_report_landed(addr)
    }

    /// Any thread: whether a report whose value (and timestamp, 16 bytes) reaches into the range
    /// is still to land.
    #[must_use]
    pub fn has_pending_reports(&self, addr: DAddr, size: u64) -> bool {
        self.pending_reports.has_pending_reports(addr, size)
    }

    /// Return true when a CPU region is modified from the GPU
    pub fn is_region_gpu_modified(
        &mut self,
        runtime: &mut QueryCacheRuntime,
        addr: VAddr,
        size: usize,
    ) -> bool {
        if !self.page_filter.any(addr, size as u64) {
            return false;
        }
        let mut result = false;
        self.iterate_cache::<false>(runtime, addr, size, |runtime, location| {
            result |= Self::is_query_dirty(runtime, location);
            result
        });
        result
    }

    /// `func` returns whether to end the walk.
    pub(super) fn iterate_cache<const REMOVE_FROM_CACHE: bool>(
        &mut self,
        runtime: &mut QueryCacheRuntime,
        addr: VAddr,
        size: usize,
        mut func: impl FnMut(&mut QueryCacheRuntime, QueryLocation) -> bool,
    ) {
        let addr_begin = addr;
        let addr_end = addr_begin + size as u64;

        // A read of a few words (the macro DMA reads of reports, ~1,700 a frame at Ocarina of
        // Time's water) looks up the offsets a query overlapping it can start at, instead of
        // walking every query of the page (hundreds there). Same queries, from the same pages.
        const MAX_PROBES: u64 = 32;
        let lookback = if REMOVE_FROM_CACHE { 15 } else { 4 - 1 };
        let probe_first = addr_begin.saturating_sub(lookback);
        let overlaps = |runtime: &mut QueryCacheRuntime, base: u64, location: QueryLocation| {
            if base >= addr_end {
                return false;
            }
            if base + 4 > addr_begin {
                return true;
            }
            REMOVE_FROM_CACHE && base + 16 > addr_begin && Self::is_wide_query(runtime, location)
        };
        if addr_end > probe_first && addr_end - probe_first <= MAX_PROBES {
            for query_addr in probe_first..addr_end {
                let page = query_addr >> DEVICE_PAGEBITS;
                let Some(contents) = self.cached_queries.get_mut(&page) else { continue };
                let offset = (query_addr & DEVICE_PAGEMASK) as u32;
                let Some(&location) = contents.get(&offset) else { continue };
                if !overlaps(runtime, query_addr, location) {
                    continue;
                }
                if func(runtime, location) {
                    return;
                }
                if REMOVE_FROM_CACHE {
                    contents.remove(&offset);
                    if contents.is_empty() {
                        self.cached_queries.remove(&page);
                        self.active_page_filter.clear_page(page);
                    }
                }
            }
            return;
        }

        let page_end = addr_end >> DEVICE_PAGEBITS;
        for page in probe_first >> DEVICE_PAGEBITS..=page_end {
            let page_start = page << DEVICE_PAGEBITS;
            let Some(contents) = self.cached_queries.get_mut(&page) else { continue };
            let mut matched = false;
            for (&offset, &location) in contents.iter() {
                if !overlaps(runtime, page_start + u64::from(offset), location) {
                    continue;
                }
                matched = true;
                if func(runtime, location) {
                    return;
                }
            }
            // Only pages with a query in the range: the scan above already found none elsewhere.
            if REMOVE_FROM_CACHE && matched {
                contents.retain(|&offset, &mut location| {
                    !overlaps(runtime, page_start + u64::from(offset), location)
                });
                if contents.is_empty() {
                    self.cached_queries.remove(&page);
                    self.active_page_filter.clear_page(page);
                }
            }
        }
    }

    pub(super) fn has_pending_timestamps(&self) -> bool {
        !self.pending_timestamps.is_empty()
    }

    /// Lock-free check for `GPUBack`: whether `GPURender` currently holds any deferred timestamps.
    #[inline]
    #[must_use]
    pub fn has_pending_timestamps_atomic(&self) -> bool {
        self.pending_timestamps_active.load(Ordering::Acquire)
    }

    #[inline]
    pub(super) fn sync_pending_timestamps_active(&self) {
        self.pending_timestamps_active
            .store(!self.pending_timestamps.is_empty(), Ordering::Release);
    }

    /// Inserts or replaces a deferred report timestamp. When `cpu_addr` is 16-byte aligned and
    /// all tracked timestamps are 16-byte aligned (the common case), performs a single O(1) map
    /// update without scanning for partial overlaps.
    #[inline]
    pub(super) fn insert_pending_timestamp(&mut self, cpu_addr: DAddr, timestamp: u64) {
        if (cpu_addr & 15) == 0 && !self.has_unaligned_timestamps {
            self.pending_timestamps.insert(cpu_addr, timestamp);
            self.pending_timestamps_active.store(true, Ordering::Release);
            return;
        }
        if (cpu_addr & 15) != 0 {
            self.has_unaligned_timestamps = true;
        }
        self.pending_timestamps.entry(cpu_addr).or_insert(timestamp);
        self.pending_timestamps_active.store(true, Ordering::Release);
    }

    /// A wide report occupies [base, base + 16).
    /// Payload writes replace only the bytes they touch. Explicit invalidation
    /// retires the whole report, including the first eight bytes.
    pub(super) fn cancel_pending_timestamps(&mut self, addr: DAddr, size: u64, field_offset: u64) {
        if self.pending_timestamps.is_empty() || size == 0 {
            return;
        }
        let end = addr.saturating_add(size);
        if end <= field_offset {
            return;
        }
        // Fast O(1) path for 16-byte aligned single-report cancellations when all entries are aligned.
        if !self.has_unaligned_timestamps && (addr & 15) == 0 && size <= 16 {
            if field_offset < size {
                self.pending_timestamps.remove(&addr);
                self.sync_pending_timestamps_active();
            }
            return;
        }
        let first = addr.saturating_sub(15);
        let limit = end - field_offset;
        if first >= limit {
            return;
        }
        self.pending_timestamps.retain(|&base, _| !(base >= first && base < limit));
        self.sync_pending_timestamps_active();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pending_reports_inline_and_overflow_modes_match() {
        let pr = PendingReports::default();
        assert!(!pr.has_pending_reports(0x1000, 16));

        // Cross-page report at 0x1ff8..0x2008 spans pages 1 and 2.
        pr.note_pending_report(0x1ff8);
        pr.note_pending_report(0x1ff8);
        assert!(pr.has_pending_reports(0x1ff0, 16));
        assert!(pr.has_pending_reports(0x2000, 8));
        assert!(!pr.has_pending_reports(0x2008, 8));
        assert!(pr.note_report_landed(0x1ff8));
        assert!(pr.has_pending_reports(0x2000, 8));
        assert!(pr.note_report_landed(0x1ff8));
        assert!(!pr.has_pending_reports(0x1ff8, 16));
        assert!(!pr.has_pending_reports(0x2000, 8));
        assert!(!pr.note_report_landed(0x1ff8));

        // Promote past PENDING_SMALL_CAP (32) into overflow hash maps, then drain back to inline.
        for i in 0..40u64 {
            pr.note_pending_report(0x10_0000 + i * 0x20);
        }
        assert!(pr.has_pending_reports(0x10_0000, 4));
        assert!(pr.has_pending_reports(0x10_0000 + 39 * 0x20 + 12, 4));
        assert!(!pr.has_pending_reports(0x10_0000 + 16, 16));
        for i in 0..40u64 {
            assert!(pr.note_report_landed(0x10_0000 + i * 0x20));
        }
        assert!(!pr.has_pending_reports(0x10_0000, 0x1000));

        // After draining to zero, inline mode resumes cleanly.
        pr.note_pending_report(0x20_0040);
        assert!(pr.has_pending_reports(0x20_0044, 4));
        assert!(pr.note_report_landed(0x20_0040));
        assert!(!pr.has_pending_reports(0x20_0044, 4));
    }
}
