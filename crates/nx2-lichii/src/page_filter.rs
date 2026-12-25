//! `video_core/page_filter` (.h) of Lichii.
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
            if self.words[(page >> 6) as usize].load(Ordering::Acquire) & mask_of(bit, count) != 0
            {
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
        while page <= end {
            let leaf_idx = (page >> Self::LEAF_BITS) as usize;
            let start_in_leaf = (page & (Self::LEAF_SIZE as u64 - 1)) as usize;
            let leaf_end_page = ((leaf_idx as u64 + 1) << Self::LEAF_BITS) - 1;
            let stop = end.min(leaf_end_page);
            let count = (stop - page) as usize + 1;
            let leaf =
                self.leaves[leaf_idx].get_or_insert_with(|| Box::new([0u16; Self::LEAF_SIZE]));
            for i in 0..count {
                let c = &mut leaf[start_in_leaf + i];
                if *c == 0 {
                    filter.set_page(page + i as u64);
                }
                *c = c.saturating_add(1);
            }
            page = stop + 1;
        }
    }

    pub fn sub_range(&mut self, filter: &ActivePageFilter, first_page: u64, last_page: u64) {
        let end = last_page.min(NUM_PAGES - 1);
        let mut page = first_page;
        while page <= end {
            let leaf_idx = (page >> Self::LEAF_BITS) as usize;
            let start_in_leaf = (page & (Self::LEAF_SIZE as u64 - 1)) as usize;
            let leaf_end_page = ((leaf_idx as u64 + 1) << Self::LEAF_BITS) - 1;
            let stop = end.min(leaf_end_page);
            let count = (stop - page) as usize + 1;
            if let Some(leaf) = self.leaves[leaf_idx].as_deref_mut() {
                for i in 0..count {
                    let c = &mut leaf[start_in_leaf + i];
                    if *c > 0 {
                        *c -= 1;
                        if *c == 0 {
                            filter.clear_page(page + i as u64);
                        }
                    }
                }
            }
            page = stop + 1;
        }
    }
}

/// Single-threaded non-atomic 4 KiB device page bitmap (2 MiB).
pub struct FastPageBitmap {
    words: Box<[u64]>,
    last_marked_page: u64,
}

impl Default for FastPageBitmap {
    fn default() -> Self {
        Self::new()
    }
}

impl FastPageBitmap {
    pub fn new() -> Self {
        Self { words: vec![0; NUM_WORDS as usize].into_boxed_slice(), last_marked_page: !0 }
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
                self.words[(first >> 6) as usize] |= 1 << (first & 63);
                self.last_marked_page = first;
            }
            return;
        }
        if last >= NUM_PAGES {
            return;
        }
        let mut page = first;
        while page <= last {
            let bit = page & 63;
            let count = (64 - bit).min(last - page + 1);
            self.words[(page >> 6) as usize] |= mask_of(bit, count);
            page += count;
        }
    }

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
            if first >= NUM_PAGES {
                return true;
            }
            let bit = 1 << (first & 63);
            let word = &mut self.words[(first >> 6) as usize];
            self.last_marked_page = first;
            if (*word & bit) != 0 {
                return false;
            }
            *word |= bit;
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
        added
    }
}

#[cfg(test)]
mod tests {
    use super::ActivePageFilter;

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
}
