//! `video_core/buffer_cache/word_manager` (.h) of Lichii.
//!
//! The template's sizes are those of its one use, a 4 MiB manager. The second way of joining ranges
//! that EDEN_NX2_PERF_VERIFY compares with is not here.
//!
//! SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::cell::RefCell;
use std::sync::Arc;

use super::device_memory_manager::DeviceTracker;
use crate::cache_types::{DEVICE_PAGESIZE, VAddr};

pub const PAGES_PER_WORD: u64 = 64;
pub const BYTES_PER_PAGE: u64 = DEVICE_PAGESIZE;
pub const BYTES_PER_WORD: u64 = PAGES_PER_WORD * BYTES_PER_PAGE;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum Type {
    CPU,
    GPU,
    CachedCPU,
    Untracked,
    Preflushable,
    Max,
}

pub type CollectedRanges = Vec<(VAddr, usize)>;

struct Batch {
    tracker: Arc<dyn DeviceTracker>,
    delta: i32,
    begin: usize,
    count: usize,
}

/// Page untracking a thread applies itself once it drops the buffer cache's lock: changing a
/// page's host protection is a system call. Only untracking waits: a page protected a little longer
/// traps a write that then finds it untracked, but a page tracked late lets a write through unseen.
#[derive(Default)]
pub struct DeferredPageCaching {
    batches: Vec<Batch>,
    collected: CollectedRanges,
}

impl DeferredPageCaching {
    pub fn add(&mut self, tracker: &Arc<dyn DeviceTracker>, ranges: &[(VAddr, usize)], delta: i32) {
        let Some(&(first, _)) = ranges.first() else { return };
        if let Some(last) = self.batches.last_mut() {
            if Arc::ptr_eq(&last.tracker, tracker) && last.delta == delta && last.count != 0 {
                let prev = self.collected[last.begin + last.count - 1];
                if prev.0 + prev.1 as u64 == first {
                    for &(addr, size) in ranges {
                        let tail = &mut self.collected[last.begin + last.count - 1];
                        if tail.0 + tail.1 as u64 == addr {
                            tail.1 += size;
                        } else {
                            self.collected.push((addr, size));
                            last.count += 1;
                        }
                    }
                    return;
                }
            }
        }
        let begin = self.collected.len();
        for &(addr, size) in ranges {
            if self.collected.len() > begin {
                let prev = self.collected.last_mut().expect("a range of this batch");
                if prev.0 + prev.1 as u64 == addr {
                    prev.1 += size;
                    continue;
                }
            }
            self.collected.push((addr, size));
        }
        let count = self.collected.len() - begin;
        self.batches.push(Batch { tracker: Arc::clone(tracker), delta, begin, count });
    }

    /// In the order they were made: one page can be untracked and tracked again in between.
    pub fn apply_all(&mut self) {
        for batch in self.batches.drain(..) {
            let ranges = &self.collected[batch.begin..batch.begin + batch.count];
            batch.tracker.update_pages_cached_batch(ranges, batch.delta);
        }
        self.collected.clear();
    }

    #[must_use]
    pub fn empty(&self) -> bool {
        self.batches.is_empty()
    }
}

thread_local! {
    /// Set while the calling thread collects its page tracking changes instead of applying them.
    pub static T_DEFERRED_PAGE_CACHING: RefCell<Option<DeferredPageCaching>> =
        const { RefCell::new(None) };
}

const SIZE_BYTES: u64 = 1 << 22;
pub const NUM_WORDS: usize = SIZE_BYTES.div_ceil(BYTES_PER_WORD) as usize;
const _: () = assert!(NUM_WORDS <= 64, "clean_words holds a bit per word");

pub struct WordManager {
    heap: [u64; Type::Max as usize * NUM_WORDS],
    /// Bit per word, set while the word has no CPU and no Untracked page (`dirty_words`). Every
    /// change to those words updates it.
    clean_words: u64,
    tracker: Arc<dyn DeviceTracker>,
    pub cpu_addr: VAddr,
}

const fn at(type_: Type, index: usize) -> usize {
    NUM_WORDS * type_ as usize + index
}

const fn is_cpu(type_: Type) -> bool {
    matches!(type_, Type::CPU | Type::CachedCPU)
}

impl WordManager {
    #[must_use]
    pub fn new(cpu_addr: VAddr, tracker: Arc<dyn DeviceTracker>) -> Self {
        let mut this = Self {
            heap: [0; Type::Max as usize * NUM_WORDS],
            clean_words: 0,
            tracker,
            cpu_addr,
        };
        this.heap[at(Type::CPU, 0)..at(Type::CPU, NUM_WORDS)].fill(!0);
        this.heap[at(Type::Untracked, 0)..at(Type::Untracked, NUM_WORDS)].fill(!0);
        // Clean up tailing bits
        let last_word_size = SIZE_BYTES % BYTES_PER_WORD;
        let last_local_page = last_word_size.div_ceil(BYTES_PER_PAGE);
        let shift = (PAGES_PER_WORD - last_local_page) % PAGES_PER_WORD;
        let last_word = (!0 << shift) >> shift;
        this.heap[at(Type::CPU, NUM_WORDS - 1)] = last_word;
        this.heap[at(Type::Untracked, NUM_WORDS - 1)] = last_word;
        for index in 0..NUM_WORDS {
            this.note_clean_word(index);
        }
        this
    }

    #[must_use]
    pub fn extract_bits(word: u64, page_start: usize, page_end: usize) -> u64 {
        const NUMBER_BITS: usize = 64;
        let limit_page_end = NUMBER_BITS - page_end.min(NUMBER_BITS);
        let bits = (word >> page_start) << page_start;
        (bits << limit_page_end) >> limit_page_end
    }

    #[must_use]
    pub fn get_word_page(address: VAddr) -> (usize, usize) {
        let word_number = (address / BYTES_PER_WORD) as usize;
        let amount_pages = address % BYTES_PER_WORD;
        (word_number, (amount_pages / BYTES_PER_PAGE) as usize)
    }

    /// The words of a range and the mask of its pages in each: what the C++ calls its function with.
    fn iterate_words(offset: u64, size: u64) -> impl Iterator<Item = (usize, u64)> + use<> {
        let start = (offset as i64).max(0) as u64;
        let end = (offset.wrapping_add(size) as i64).max(0) as u64;
        let mut start_page = 0;
        let mut end_page = 0;
        let mut words = 0..0;
        if !(start >= SIZE_BYTES || end <= start) {
            let (mut start_word, page) = Self::get_word_page(start);
            start_page = page;
            let (mut end_word, page) = Self::get_word_page(end + BYTES_PER_PAGE - 1);
            end_page = page;
            start_word = start_word.min(NUM_WORDS);
            end_word = end_word.min(NUM_WORDS);
            let diff = end_word - start_word;
            end_word += (end_page + PAGES_PER_WORD as usize - 1) / PAGES_PER_WORD as usize;
            end_word = end_word.min(NUM_WORDS);
            end_page += diff * PAGES_PER_WORD as usize;
            words = start_word..end_word;
        }
        words.map(move |word_index| {
            let mask = Self::extract_bits(!0, start_page, end_page);
            start_page = 0;
            end_page = end_page.wrapping_sub(PAGES_PER_WORD as usize);
            (word_index, mask)
        })
    }

    fn iterate_pages(mut mask: u64, mut func: impl FnMut(usize, usize)) {
        let mut offset = 0;
        while mask != 0 {
            let empty_bits = mask.trailing_zeros() as usize;
            offset += empty_bits;
            mask >>= empty_bits;

            let continuous_bits = mask.trailing_ones() as usize;
            func(offset, continuous_bits);
            mask = if continuous_bits < PAGES_PER_WORD as usize { mask >> continuous_bits } else { 0 };
            offset += continuous_bits;
        }
    }

    /// `change_region_state(Type::CPU, true, ...)` leaving the pages tracked (Untracked unchanged):
    /// pages tracked now stay tracked, so clearing the bits later tracks nothing again.
    pub fn mark_written_tracked(&mut self, dirty_addr: u64, size: u64) {
        for (index, mask) in Self::iterate_words(dirty_addr.wrapping_sub(self.cpu_addr), size) {
            self.heap[at(Type::CPU, index)] |= mask;
            self.heap[at(Type::CachedCPU, index)] &= !mask;
            self.note_clean_word(index);
        }
    }

    /// Change the state of a range of pages
    pub fn change_region_state(&mut self, type_: Type, enable: bool, dirty_addr: u64, size: u64) {
        let mut ranges = CollectedRanges::new();
        for (index, mask) in Self::iterate_words(dirty_addr.wrapping_sub(self.cpu_addr), size) {
            if is_cpu(type_) {
                let untracked = self.heap[at(Type::Untracked, index)];
                self.collect_changed_ranges(!enable, index as u64, untracked, mask, &mut ranges);
            }
            if enable {
                self.heap[at(type_, index)] |= mask;
                if is_cpu(type_) {
                    self.heap[at(Type::Untracked, index)] |= mask;
                }
                if type_ == Type::CPU {
                    self.heap[at(Type::CachedCPU, index)] &= !mask;
                }
            } else {
                if type_ == Type::CPU {
                    let state = self.heap[at(type_, index)];
                    self.heap[at(Type::CachedCPU, index)] &= !(state & mask);
                }
                self.heap[at(type_, index)] &= !mask;
                if is_cpu(type_) {
                    self.heap[at(Type::Untracked, index)] &= !mask;
                }
            }
            if is_cpu(type_) {
                self.note_clean_word(index);
            }
        }
        if !ranges.is_empty() {
            self.apply_collected_ranges(&mut ranges, if enable { -1 } else { 1 });
        }
    }

    /// Loop over each page in the given range.
    /// Turn off those bits and notify the tracker if needed. Call the given function on each turned
    /// off range.
    pub fn for_each_modified_range(
        &mut self,
        type_: Type,
        clear: bool,
        query_cpu_range: VAddr,
        size: u64,
        mut func: impl FnMut(VAddr, u64),
        batch_ranges: Option<&mut CollectedRanges>,
    ) {
        let offset = query_cpu_range.wrapping_sub(self.cpu_addr);
        let cpu_addr = self.cpu_addr;
        let mut pending: Option<(usize, usize)> = None;
        let mut release = |(begin, end): (usize, usize)| {
            func(cpu_addr + begin as u64 * BYTES_PER_PAGE, (end - begin) as u64 * BYTES_PER_PAGE);
        };
        let mut local_ranges = CollectedRanges::new();
        let is_batch = batch_ranges.is_some();
        let ranges = batch_ranges.unwrap_or(&mut local_ranges);
        for (index, mut mask) in Self::iterate_words(offset, size) {
            let untracked = self.heap[at(Type::Untracked, index)];
            if type_ == Type::GPU {
                mask &= !untracked;
            }
            let word = self.heap[at(type_, index)] & mask;
            if word == 0 && (!clear || !is_cpu(type_) || untracked & mask == 0) {
                continue;
            }
            if clear {
                if is_cpu(type_) {
                    self.collect_changed_ranges(true, index as u64, untracked, mask, ranges);
                }
                self.heap[at(type_, index)] &= !mask;
                if is_cpu(type_) {
                    self.heap[at(Type::Untracked, index)] &= !mask;
                }
                if type_ == Type::CPU {
                    self.heap[at(Type::CachedCPU, index)] &= !word;
                }
                if is_cpu(type_) {
                    self.note_clean_word(index);
                }
            }
            let base_offset = index * PAGES_PER_WORD as usize;
            Self::iterate_pages(word, |pages_offset, pages_size| {
                let begin = base_offset + pages_offset;
                match &mut pending {
                    Some((_, end)) if *end == begin => *end += pages_size,
                    _ => {
                        if let Some(range) = pending.replace((begin, begin + pages_size)) {
                            release(range);
                        }
                    }
                }
            });
        }
        if let Some(range) = pending {
            release(range);
        }
        if !is_batch && !ranges.is_empty() {
            self.apply_collected_ranges(ranges, 1);
        }
    }

    /// Returns true when a region has been modified
    #[must_use]
    pub fn is_region_modified(&self, type_: Type, offset: u64, size: u64) -> bool {
        Self::iterate_words(offset, size).any(|(index, mut mask)| {
            if type_ == Type::GPU {
                mask &= !self.heap[at(Type::Untracked, index)];
            }
            self.heap[at(type_, index)] & mask != 0
        })
    }

    /// Returns a begin end pair with the inclusive modified region
    #[must_use]
    pub fn modified_region(&self, type_: Type, offset: u64, size: u64) -> (u64, u64) {
        let mut begin = u64::MAX;
        let mut end = 0;
        for (index, mut mask) in Self::iterate_words(offset, size) {
            if type_ == Type::GPU {
                mask &= !self.heap[at(Type::Untracked, index)];
            }
            let word = self.heap[at(type_, index)] & mask;
            if word != 0 {
                let local_page_begin = u64::from(word.trailing_zeros());
                let local_page_end = PAGES_PER_WORD - u64::from(word.leading_zeros());
                let page_index = index as u64 * PAGES_PER_WORD;
                begin = begin.min(page_index + local_page_begin);
                end = page_index + local_page_end;
            }
        }
        if begin < end { (begin * BYTES_PER_PAGE, end * BYTES_PER_PAGE) } else { (0, 0) }
    }

    pub fn flush_cached_writes(&mut self) {
        let mut ranges = CollectedRanges::new();
        for word_index in 0..NUM_WORDS {
            let cached_bits = self.heap[at(Type::CachedCPU, word_index)];
            let untracked = self.heap[at(Type::Untracked, word_index)];
            self.collect_changed_ranges(
                false,
                word_index as u64,
                untracked,
                cached_bits,
                &mut ranges,
            );
            self.heap[at(Type::Untracked, word_index)] |= cached_bits;
            self.heap[at(Type::CPU, word_index)] |= cached_bits;
            self.heap[at(Type::CachedCPU, word_index)] = 0;
            self.note_clean_word(word_index);
        }
        if !ranges.is_empty() {
            self.apply_collected_ranges(&mut ranges, -1);
        }
    }

    /// Notify tracker about changes in the CPU tracking state of a word in the buffer
    fn collect_changed_ranges(
        &self,
        add_to_tracker: bool,
        word_index: u64,
        current_bits: u64,
        new_bits: u64,
        out_ranges: &mut CollectedRanges,
    ) {
        let changed_bits = (if add_to_tracker { current_bits } else { !current_bits }) & new_bits;
        let addr = self.cpu_addr + word_index * BYTES_PER_WORD;
        Self::iterate_pages(changed_bits, |offset, size| {
            out_ranges.push((addr + offset as u64 * BYTES_PER_PAGE, size * BYTES_PER_PAGE as usize));
        });
    }

    fn apply_collected_ranges(&self, ranges: &mut CollectedRanges, delta: i32) {
        if ranges.is_empty() {
            return;
        }
        ranges.sort_unstable_by_key(|range| range.0);
        Self::coalesce_in_place(ranges);
        let is_deferred = T_DEFERRED_PAGE_CACHING.with_borrow_mut(|deferred| {
            let Some(deferred) = deferred else { return false };
            debug_assert!(delta < 0, "deferred page caching was asked to track pages");
            if delta < 0 {
                deferred.add(&self.tracker, ranges, delta);
            }
            delta < 0
        });
        if !is_deferred {
            self.tracker.update_pages_cached_batch(ranges, delta);
        }
        ranges.clear();
    }

    /// Merges the contiguous neighbours of sorted, disjoint runs where they lie (no copy).
    pub fn coalesce_in_place(ranges: &mut CollectedRanges) {
        ranges.dedup_by(|range, last| {
            let goes_on = last.0 + last.1 as u64 == range.0;
            if goes_on {
                last.1 += range.1;
            }
            goes_on
        });
    }

    /// Notify tracker about changes in the CPU tracking state of a word in the buffer
    pub fn notify_rasterizer(
        &self,
        add_to_tracker: bool,
        word_index: u64,
        current_bits: u64,
        new_bits: u64,
    ) {
        let changed_bits = (if add_to_tracker { current_bits } else { !current_bits }) & new_bits;
        let addr = self.cpu_addr + word_index * BYTES_PER_WORD;
        Self::iterate_pages(changed_bits, |offset, size| {
            self.tracker.update_pages_cached_count(
                addr + offset as u64 * BYTES_PER_PAGE,
                size * BYTES_PER_PAGE as usize,
                if add_to_tracker { 1 } else { -1 },
            );
        });
    }

    #[must_use]
    pub fn span(&self, type_: Type) -> &[u64] {
        &self.heap[at(type_, 0)..at(type_, NUM_WORDS)]
    }

    /// Words of [first_word, last_word] that are not clean, one bit each. A clean word has no CPU
    /// or Untracked page, so an upload over it finds and changes nothing.
    #[must_use]
    pub fn dirty_words(&self, first_word: usize, last_word: usize) -> u64 {
        let mask = (!0u64 >> (63 - (last_word - first_word))) << first_word;
        mask & !self.clean_words
    }

    #[must_use]
    pub fn all_clean(&self) -> bool {
        const ALL_MASK: u64 = if NUM_WORDS == 64 { !0 } else { (1 << NUM_WORDS) - 1 };
        self.clean_words & ALL_MASK == ALL_MASK
    }

    /// True when a range lying within one 64-page word has no CPU or Untracked page set.
    #[must_use]
    pub fn is_single_word_clean(&self, offset: u64, size: u64) -> bool {
        let word_index = (offset / BYTES_PER_WORD) as usize;
        let first_bit = (offset % BYTES_PER_WORD) / BYTES_PER_PAGE;
        let last_bit = ((offset + size - 1) % BYTES_PER_WORD) / BYTES_PER_PAGE;
        let mask = (!0u64 >> (63 - (last_bit - first_bit))) << first_bit;
        (self.heap[at(Type::CPU, word_index)] | self.heap[at(Type::Untracked, word_index)]) & mask
            == 0
    }

    /// Recounts the clean words: true when `clean_words` matches the CPU and Untracked words.
    #[must_use]
    pub fn clean_words_hold(&self) -> bool {
        (0..NUM_WORDS).all(|index| {
            let clean =
                self.heap[at(Type::CPU, index)] | self.heap[at(Type::Untracked, index)] == 0;
            (self.clean_words >> index) & 1 == u64::from(clean)
        })
    }

    fn note_clean_word(&mut self, index: usize) {
        let clean = self.heap[at(Type::CPU, index)] | self.heap[at(Type::Untracked, index)] == 0;
        self.clean_words = (self.clean_words & !(1 << index)) | (u64::from(clean) << index);
    }
}
