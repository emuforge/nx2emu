//! `video_core/page_filter` (.h) (upstream reference).
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

const PAGE_BITS: u64 = 12;
/// 2 MiB of bits.
const NUM_WORDS: u64 = (1 << (36 - PAGE_BITS)) / 64;
const NUM_PAGES: u64 = NUM_WORDS * 64;

/// The bits of `count` pages from bit `bit` on.
const fn mask_of(bit: u64, count: u64) -> u64 {
    (if count == 64 { !0 } else { (1 << count) - 1 }) << bit
}

/// The 4 KiB device pages a cache has ever registered objects on. Bits are never cleared, so a clear bit proves the cache
/// holds nothing there and an invalidation of those pages does nothing. Ranges past the 36-bit space aren't tracked: `any`
/// reports them as possibly holding objects (such as stand-in addresses of images without CPU backing).
///
/// A clone is the same filter: C++ asks the caches' filters through pointers to the caches (`SetReadRunPageFilter`).
#[derive(Clone)]
pub struct PageFilter {
    words: Arc<[AtomicU64]>,
    generation: Arc<AtomicU64>,
}

impl Default for PageFilter {
    fn default() -> Self {
        Self::new()
    }
}

impl PageFilter {
    pub fn new() -> Self {
        Self {
            words: (0..NUM_WORDS).map(|_| AtomicU64::new(0)).collect(),
            generation: Arc::default(),
        }
    }

    /// Records that the cache holds objects on [address, address + size).
    pub fn mark(&self, address: u64, size: u64) {
        let _ = self.mark_added(address, size);
    }

    /// Records [address, address + size) and returns true if any previously clear page bit was set.
    pub fn mark_added(&self, address: u64, size: u64) -> bool {
        if size == 0 {
            return false;
        }
        let first = address >> PAGE_BITS;
        let last = address.wrapping_add(size).wrapping_sub(1) >> PAGE_BITS;
        if last >= NUM_PAGES {
            return true;
        }
        let mut added = false;
        let mut page = first;
        while page <= last {
            let bit = page % 64;
            let count = (64 - bit).min(last - page + 1);
            let mask = mask_of(bit, count);
            let word = &self.words[(page / 64) as usize];
            if (word.load(Ordering::Relaxed) & mask) != mask
                && (word.fetch_or(mask, Ordering::Release) & mask) != mask
            {
                added = true;
            }
            page += count;
        }
        if added {
            self.generation.fetch_add(1, Ordering::Release);
        }
        added
    }

    /// Monotonically incremented whenever `mark` sets at least one previously clear page bit.
    pub fn generation(&self) -> u64 {
        self.generation.load(Ordering::Acquire)
    }

    /// Whether the cache may hold objects on [address, address + size).
    pub fn any(&self, address: u64, size: u64) -> bool {
        if size == 0 {
            return false;
        }
        let first = address >> PAGE_BITS;
        let last = address.wrapping_add(size).wrapping_sub(1) >> PAGE_BITS;
        if last >= NUM_PAGES {
            return true;
        }
        if self.generation.load(Ordering::Relaxed) == 0 {
            return false;
        }
        let mut page = first;
        while page <= last {
            let bit = page % 64;
            let count = (64 - bit).min(last - page + 1);
            if self.words[(page / 64) as usize].load(Ordering::Relaxed) & mask_of(bit, count) != 0 {
                return true;
            }
            page += count;
        }
        false
    }
}

/// Clearable 4 KiB device page bitmap shared between the renderer thread (writer) and the
/// split front thread (lock-free reader). Tracks only pages that currently hold live data
/// (e.g. GPU-modified images or cached query reports) so reused command-list pages do not
/// trigger false front-to-back stalls.
#[derive(Clone)]
pub struct ActivePageFilter {
    words: Arc<[AtomicU64]>,
    active_pages: Arc<AtomicU64>,
}

impl Default for ActivePageFilter {
    fn default() -> Self {
        Self::new()
    }
}

impl ActivePageFilter {
    pub fn new() -> Self {
        Self {
            words: (0..NUM_WORDS).map(|_| AtomicU64::new(0)).collect(),
            active_pages: Arc::default(),
        }
    }

    /// Marks one 4 KiB device page index (`address >> 12`) as active.
    pub fn set_page(&self, page: u64) {
        if page >= NUM_PAGES {
            return;
        }
        let bit = 1u64 << (page & 63);
        let prev = self.words[(page >> 6) as usize].fetch_or(bit, Ordering::Release);
        if prev & bit == 0 {
            self.active_pages.fetch_add(1, Ordering::Release);
        }
    }

    /// Clears one 4 KiB device page index (`address >> 12`).
    pub fn clear_page(&self, page: u64) {
        if page >= NUM_PAGES {
            return;
        }
        let bit = 1u64 << (page & 63);
        let prev = self.words[(page >> 6) as usize].fetch_and(!bit, Ordering::Release);
        if prev & bit != 0 {
            self.active_pages.fetch_sub(1, Ordering::Release);
        }
    }

    /// Sets up to 64 page bits in a single 64-page word and returns how many transitioned 0 -> 1.
    #[inline]
    fn set_word_mask(&self, word_idx: usize, mask: u64) -> u64 {
        let prev = self.words[word_idx].fetch_or(mask, Ordering::Release);
        u64::from((mask & !prev).count_ones())
    }

    /// Clears up to 64 page bits in a single 64-page word and returns how many transitioned 1 -> 0.
    #[inline]
    fn clear_word_mask(&self, word_idx: usize, mask: u64) -> u64 {
        let prev = self.words[word_idx].fetch_and(!mask, Ordering::Release);
        u64::from((mask & prev).count_ones())
    }

    #[inline]
    fn add_active_pages(&self, delta: u64) {
        if delta != 0 {
            self.active_pages.fetch_add(delta, Ordering::Release);
        }
    }

    #[inline]
    fn sub_active_pages(&self, delta: u64) {
        if delta != 0 {
            self.active_pages.fetch_sub(delta, Ordering::Release);
        }
    }

    /// Whether any active page overlaps `[address, address + size)`.
    pub fn any(&self, address: u64, size: u64) -> bool {
        if size == 0 {
            return false;
        }
        let first = address >> PAGE_BITS;
        let last = address.wrapping_add(size).wrapping_sub(1) >> PAGE_BITS;
        if last >= NUM_PAGES {
            return true;
        }
        if self.active_pages.load(Ordering::Acquire) == 0 {
            return false;
        }
        let mut page = first;
        while page <= last {
            let bit = page & 63;
            let count = (64 - bit).min(last - page + 1);
            if self.words[(page >> 6) as usize].load(Ordering::Acquire) & mask_of(bit, count) != 0 {
                return true;
            }
            page += count;
        }
        false
    }
}

/// Two-level radix 4 KiB page refcount table (100% safe Rust, 128 KiB root + 2 KiB demand-allocated
/// leaves per 4 MiB chunk) paired with [`ActivePageFilter`]. Eliminates per-page HashMap hashing
/// when tracking/untracking multi-megabyte GPU-modified render targets.
pub struct ActivePageRefCounts {
    leaves: Vec<Option<Box<[u16; 1024]>>>,
}

impl Default for ActivePageRefCounts {
    fn default() -> Self {
        Self::new()
    }
}

impl ActivePageRefCounts {
    const LEAF_BITS: u64 = 10;
    const LEAF_SIZE: usize = 1 << Self::LEAF_BITS;
    const NUM_LEAVES: usize = (NUM_PAGES as usize) >> Self::LEAF_BITS;

    pub fn new() -> Self {
        Self { leaves: vec![None; Self::NUM_LEAVES] }
    }

    pub fn add_range(&mut self, filter: &ActivePageFilter, first_page: u64, last_page: u64) {
        let end = last_page.min(NUM_PAGES - 1);
        let mut page = first_page;
        let mut added_pages = 0u64;
        while page <= end {
            let leaf_idx = (page >> Self::LEAF_BITS) as usize;
            let leaf_end_page = ((leaf_idx as u64 + 1) << Self::LEAF_BITS) - 1;
            let leaf_stop = end.min(leaf_end_page);
            let leaf =
                self.leaves[leaf_idx].get_or_insert_with(|| Box::new([0u16; Self::LEAF_SIZE]));
            while page <= leaf_stop {
                let word_idx = (page >> 6) as usize;
                let bit_start = (page & 63) as usize;
                let word_end = (((word_idx as u64) + 1) << 6) - 1;
                let chunk_stop = leaf_stop.min(word_end);
                let count = (chunk_stop - page) as usize + 1;
                let base_in_leaf = (page & (Self::LEAF_SIZE as u64 - 1)) as usize;
                let slice = &mut leaf[base_in_leaf..base_in_leaf + count];
                let mut set_mask = 0u64;
                for (i, c) in slice.iter_mut().enumerate() {
                    if *c == 0 {
                        set_mask |= 1u64 << (bit_start + i);
                    }
                    *c = c.saturating_add(1);
                }
                if set_mask != 0 {
                    added_pages += filter.set_word_mask(word_idx, set_mask);
                }
                page = chunk_stop + 1;
            }
        }
        filter.add_active_pages(added_pages);
    }

    pub fn sub_range(&mut self, filter: &ActivePageFilter, first_page: u64, last_page: u64) {
        let end = last_page.min(NUM_PAGES - 1);
        let mut page = first_page;
        let mut removed_pages = 0u64;
        while page <= end {
            let leaf_idx = (page >> Self::LEAF_BITS) as usize;
            let leaf_end_page = ((leaf_idx as u64 + 1) << Self::LEAF_BITS) - 1;
            let leaf_stop = end.min(leaf_end_page);
            if let Some(leaf) = self.leaves[leaf_idx].as_deref_mut() {
                while page <= leaf_stop {
                    let word_idx = (page >> 6) as usize;
                    let bit_start = (page & 63) as usize;
                    let word_end = (((word_idx as u64) + 1) << 6) - 1;
                    let chunk_stop = leaf_stop.min(word_end);
                    let count = (chunk_stop - page) as usize + 1;
                    let base_in_leaf = (page & (Self::LEAF_SIZE as u64 - 1)) as usize;
                    let slice = &mut leaf[base_in_leaf..base_in_leaf + count];
                    let mut clear_mask = 0u64;
                    for (i, c) in slice.iter_mut().enumerate() {
                        let v = *c;
                        if v > 0 {
                            let next = v - 1;
                            *c = next;
                            if next == 0 {
                                clear_mask |= 1u64 << (bit_start + i);
                            }
                        }
                    }
                    if clear_mask != 0 {
                        removed_pages += filter.clear_word_mask(word_idx, clear_mask);
                    }
                    page = chunk_stop + 1;
                }
            } else {
                page = leaf_stop + 1;
            }
        }
        filter.sub_active_pages(removed_pages);
    }
}

/// Single-threaded non-atomic 4 KiB device page bitmap (2 MiB).
pub struct FastPageBitmap {
    words: Box<[u64]>,
    generation: u64,
    last_marked_page: u64,
    recent_ranges: [(u64, u64); 8],
    recent_cursor: u32,
}

/// Clearable single-threaded 4 KiB page bitmap for tracking in-flight zero-copy `GPURender` reads:
/// clears in O(# touched 64-page words) on `drain_render_follower()`.
pub struct ClearablePageBitmap {
    words: Box<[u64]>,
    touched: Vec<u32>,
    active: bool,
    last_marked_page: u64,
    clear_serial: u64,
}

impl Default for ClearablePageBitmap {
    fn default() -> Self {
        Self::new()
    }
}

impl ClearablePageBitmap {
    #[must_use]
    pub fn new() -> Self {
        Self {
            words: vec![0; NUM_WORDS as usize].into_boxed_slice(),
            touched: Vec::with_capacity(256),
            active: false,
            last_marked_page: !0,
            clear_serial: 0,
        }
    }

    /// Monotonically incremented each time [`Self::clear`] resets the bitmap.
    #[inline(always)]
    #[must_use]
    pub const fn clear_serial(&self) -> u64 {
        self.clear_serial
    }

    #[inline(always)]
    #[must_use]
    pub const fn is_active(&self) -> bool {
        self.active
    }

    #[inline(always)]
    #[must_use]
    pub fn any(&self, address: u64, size: u64) -> bool {
        if !self.active || size == 0 {
            return false;
        }
        let first = address >> PAGE_BITS;
        let last = address.wrapping_add(size).wrapping_sub(1) >> PAGE_BITS;
        if last >= NUM_PAGES {
            return true;
        }
        if first == last {
            return ((self.words[(first >> 6) as usize] >> (first & 63)) & 1) != 0;
        }
        let mut page = first;
        while page <= last {
            let bit = page & 63;
            let count = (64 - bit).min(last - page + 1);
            if (self.words[(page >> 6) as usize] & mask_of(bit, count)) != 0 {
                return true;
            }
            page += count;
        }
        false
    }

    #[inline]
    pub fn mark(&mut self, address: u64, size: u64) {
        let _ = self.mark_added(address, size);
    }

    /// Marks `[address, address + size)` and returns `true` iff at least one page bit transitioned
    /// from `0` to `1` since the last `clear()`.
    #[inline]
    pub fn mark_added(&mut self, address: u64, size: u64) -> bool {
        if size == 0 {
            return false;
        }
        let first = address >> PAGE_BITS;
        let last = address.wrapping_add(size).wrapping_sub(1) >> PAGE_BITS;
        if first == last {
            if first == self.last_marked_page {
                return false;
            }
            if first < NUM_PAGES {
                let word_idx = (first >> 6) as usize;
                let prev = self.words[word_idx];
                let bit = 1u64 << (first & 63);
                self.last_marked_page = first;
                if (prev & bit) != 0 {
                    return false;
                }
                if prev == 0 {
                    self.touched.push(word_idx as u32);
                }
                self.words[word_idx] = prev | bit;
                self.active = true;
                return true;
            }
            return false;
        }
        if last >= NUM_PAGES {
            return false;
        }
        let mut added = false;
        let mut page = first;
        while page <= last {
            let bit = page & 63;
            let count = (64 - bit).min(last - page + 1);
            let word_idx = (page >> 6) as usize;
            let prev = self.words[word_idx];
            let mask = mask_of(bit, count);
            if (prev & mask) != mask {
                if prev == 0 {
                    self.touched.push(word_idx as u32);
                }
                self.words[word_idx] = prev | mask;
                added = true;
            }
            page += count;
        }
        if added {
            self.active = true;
        }
        added
    }

    #[inline]
    pub fn clear(&mut self) {
        if !self.active {
            return;
        }
        for &word_idx in &self.touched {
            self.words[word_idx as usize] = 0;
        }
        self.touched.clear();
        self.active = false;
        self.last_marked_page = !0;
        self.clear_serial = self.clear_serial.wrapping_add(1);
    }
}

impl Default for FastPageBitmap {
    fn default() -> Self {
        Self::new()
    }
}

impl FastPageBitmap {
    pub fn new() -> Self {
        Self {
            words: vec![0; NUM_WORDS as usize].into_boxed_slice(),
            generation: 0,
            last_marked_page: !0,
            recent_ranges: [(!0, 0); 8],
            recent_cursor: 0,
        }
    }

    /// Monotonically incremented whenever a previously unmarked page bit transitions `0 -> 1`.
    #[inline(always)]
    #[must_use]
    pub const fn generation(&self) -> u64 {
        self.generation
    }

    pub fn any(&self, address: u64, size: u64) -> bool {
        if size == 0 {
            return false;
        }
        let first = address >> PAGE_BITS;
        let last = address.wrapping_add(size).wrapping_sub(1) >> PAGE_BITS;
        if last >= NUM_PAGES {
            return true;
        }
        if first == last {
            return ((self.words[(first >> 6) as usize] >> (first & 63)) & 1) != 0;
        }
        let mut page = first;
        while page <= last {
            let bit = page & 63;
            let count = (64 - bit).min(last - page + 1);
            if (self.words[(page >> 6) as usize] & mask_of(bit, count)) != 0 {
                return true;
            }
            page += count;
        }
        false
    }

    #[inline(always)]
    pub fn mark(&mut self, address: u64, size: u64) {
        if size == 0 {
            return;
        }
        let first = address >> PAGE_BITS;
        let last = address.wrapping_add(size).wrapping_sub(1) >> PAGE_BITS;
        if first == last {
            if first == self.last_marked_page {
                return;
            }
            if first < NUM_PAGES {
                let word = &mut self.words[(first >> 6) as usize];
                let bit = 1u64 << (first & 63);
                self.last_marked_page = first;
                if (*word & bit) == 0 {
                    *word |= bit;
                    self.generation = self.generation.wrapping_add(1);
                }
            }
            return;
        }
        if last >= NUM_PAGES {
            return;
        }
        for &(r_first, r_last) in &self.recent_ranges {
            if first >= r_first && last <= r_last {
                return;
            }
        }
        let first_word = (first >> 6) as usize;
        let last_word = (last >> 6) as usize;
        let mut added = false;
        if first_word == last_word {
            let mask = mask_of(first & 63, last - first + 1);
            let word = &mut self.words[first_word];
            if (*word & mask) != mask {
                *word |= mask;
                added = true;
            }
        } else {
            let head_mask = !0u64 << (first & 63);
            if (self.words[first_word] & head_mask) != head_mask {
                self.words[first_word] |= head_mask;
                added = true;
            }
            if last_word > first_word + 1 {
                for word in &mut self.words[first_word + 1..last_word] {
                    if *word != !0u64 {
                        *word = !0u64;
                        added = true;
                    }
                }
            }
            let tail_bits = (last & 63) + 1;
            let tail_mask = if tail_bits == 64 { !0u64 } else { (1u64 << tail_bits) - 1 };
            if (self.words[last_word] & tail_mask) != tail_mask {
                self.words[last_word] |= tail_mask;
                added = true;
            }
        }
        if added {
            self.generation = self.generation.wrapping_add(1);
        }
        let idx = (self.recent_cursor as usize) & 7;
        self.recent_cursor = self.recent_cursor.wrapping_add(1);
        self.recent_ranges[idx] = (first, last);
    }

    #[inline(always)]
    pub fn mark_added(&mut self, address: u64, size: u64) -> bool {
        if size == 0 {
            return false;
        }
        let first = address >> PAGE_BITS;
        let last = address.wrapping_add(size).wrapping_sub(1) >> PAGE_BITS;
        if first == last {
            if first >= NUM_PAGES {
                return true;
            }
            let bit = 1 << (first & 63);
            let word = &mut self.words[(first >> 6) as usize];
            if (*word & bit) != 0 {
                return false;
            }
            *word |= bit;
            self.generation = self.generation.wrapping_add(1);
            return true;
        }
        if last >= NUM_PAGES {
            return true;
        }
        let mut added = false;
        let mut page = first;
        while page <= last {
            let bit = page & 63;
            let count = (64 - bit).min(last - page + 1);
            let mask = mask_of(bit, count);
            let word = &mut self.words[(page >> 6) as usize];
            if (*word & mask) != mask {
                *word |= mask;
                added = true;
            }
            page += count;
        }
        if added {
            self.generation = self.generation.wrapping_add(1);
        }
        added
    }
}

#[cfg(test)]
mod tests {
    use super::{ActivePageFilter, ActivePageRefCounts};

    #[test]
    fn active_page_filter_set_clear_and_range() {
        let filter = ActivePageFilter::new();
        assert!(!filter.any(0x1000, 0x4000));
        filter.set_page(2);
        assert!(!filter.any(0x1000, 0x1000));
        assert!(filter.any(0x2000, 0x100));
        assert!(filter.any(0x1f00, 0x200));
        assert!(!filter.any(0x3000, 0x1000));
        filter.set_page(65);
        assert!(filter.any(65 << 12, 16));
        filter.clear_page(2);
        assert!(!filter.any(0x2000, 0x100));
        assert!(filter.any(65 << 12, 16));
        filter.clear_page(65);
        assert!(!filter.any(0, 1 << 20));
    }

    #[test]
    fn active_page_ref_counts_word_batched_cross_leaf() {
        let filter = ActivePageFilter::new();
        let mut counts = ActivePageRefCounts::new();
        // Spans 64-page word boundaries and 1024-page leaf boundary (61..=1090).
        counts.add_range(&filter, 61, 1090);
        // Overlapping inner range (120..=1030).
        counts.add_range(&filter, 120, 1030);
        assert!(!filter.any(60 << 12, 0x1000));
        assert!(filter.any(61 << 12, 0x1000));
        assert!(filter.any(1024 << 12, 0x1000));
        assert!(filter.any(1090 << 12, 0x1000));
        assert!(!filter.any(1091 << 12, 0x1000));
        // Remove outer range: inner range must remain active while outer ends clear.
        counts.sub_range(&filter, 61, 1090);
        assert!(!filter.any(61 << 12, 59 << 12));
        assert!(filter.any(120 << 12, 0x1000));
        assert!(filter.any(1024 << 12, 0x1000));
        assert!(filter.any(1030 << 12, 0x1000));
        assert!(!filter.any(1031 << 12, 60 << 12));
        // Remove inner range: every page must be inactive and active_pages == 0.
        counts.sub_range(&filter, 120, 1030);
        assert!(!filter.any(0, 2048 << 12));
    }

    #[test]
    fn fast_page_bitmap_recent_range_and_multiword_mark() {
        let mut bm = super::FastPageBitmap::new();
        assert!(!bm.any(0x1000, 0x4000));
        // Span across multiple 64-page words (pages 5..=200).
        bm.mark(5 << 12, 196 << 12);
        let gen1 = bm.generation();
        assert!(gen1 > 0);
        assert!(!bm.any(4 << 12, 0x1000));
        assert!(bm.any(5 << 12, 0x1000));
        assert!(bm.any(100 << 12, 0x1000));
        assert!(bm.any(200 << 12, 0x1000));
        assert!(!bm.any(201 << 12, 0x1000));
        // Sub-range inside recently marked range hits the recent-range cache without bumping gen.
        bm.mark(10 << 12, 32 << 12);
        assert_eq!(bm.generation(), gen1);
    }
}
