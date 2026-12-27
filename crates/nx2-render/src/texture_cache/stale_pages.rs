//! `video_core/texture_cache/stale_pages.h` (upstream reference).
//!
//! SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::collections::BTreeMap;

use crate::cache_types::DAddr;

/// Device pages whose guest memory lost the GPU's data (TextureCache::mark_stale), one bit each.
/// `mark` and `clear` call on_run(addr, size) for every run of pages whose state they changed.
#[derive(Default)]
pub struct StalePages {
    bits: Vec<u64>,
    count: u64,
}

struct Run<'a, F: FnMut(DAddr, u64)> {
    on_run: &'a mut F,
    begin: u64,
    pages: u64,
}

impl<F: FnMut(DAddr, u64)> Run<'_, F> {
    fn add(&mut self, page: u64) {
        if self.pages == 0 {
            self.begin = page;
        }
        self.pages += 1;
    }
    fn flush(&mut self) {
        if self.pages != 0 {
            (self.on_run)(self.begin << StalePages::PAGE_BITS, self.pages << StalePages::PAGE_BITS);
            self.pages = 0;
        }
    }
}

impl StalePages {
    /// Device memory pages (Core::Memory::LICHII_PAGEBITS), not the texture cache's lookup pages.
    pub const PAGE_BITS: u64 = 12;
    pub const PAGE_SIZE: u64 = 1 << Self::PAGE_BITS;

    /// Bounds the bitmap (1 TiB of device memory); the stand-in addresses of images without CPU
    /// backing lie far past it.
    pub const MAX_PAGES: u64 = 1 << 28;

    /// Marks the pages wholly inside [addr, addr + size): a page shared with other data keeps
    /// that data's state.
    pub fn mark(&mut self, addr: DAddr, size: u64, mut on_run: impl FnMut(DAddr, u64)) {
        let first = addr.wrapping_add(Self::PAGE_SIZE - 1) >> Self::PAGE_BITS;
        let end = addr.wrapping_add(size) >> Self::PAGE_BITS;
        if end <= first || end > Self::MAX_PAGES {
            return;
        }
        if (self.bits.len() as u64) * 64 < end {
            self.bits.resize(end.div_ceil(64) as usize, 0);
        }
        let mut run = Run { on_run: &mut on_run, begin: 0, pages: 0 };
        for page in first..end {
            let word = &mut self.bits[(page / 64) as usize];
            let bit = 1u64 << (page % 64);
            if *word & bit != 0 {
                run.flush();
                continue;
            }
            *word |= bit;
            self.count += 1;
            run.add(page);
        }
        run.flush();
    }

    fn end_page(&self, addr: DAddr, size: u64) -> u64 {
        (addr.wrapping_add(size).wrapping_add(Self::PAGE_SIZE - 1) >> Self::PAGE_BITS)
            .min(self.bits.len() as u64 * 64)
    }

    /// Clears every page [addr, addr + size) touches.
    pub fn clear(&mut self, addr: DAddr, size: u64, mut on_run: impl FnMut(DAddr, u64)) {
        if self.count == 0 || size == 0 {
            return;
        }
        let mut page = addr >> Self::PAGE_BITS;
        let end = self.end_page(addr, size);
        let mut run = Run { on_run: &mut on_run, begin: 0, pages: 0 };
        while page < end {
            let word = &mut self.bits[(page / 64) as usize];
            if *word == 0 && page % 64 == 0 {
                run.flush();
                page += 64;
                continue;
            }
            let bit = 1u64 << (page % 64);
            if *word & bit != 0 {
                *word &= !bit;
                self.count -= 1;
                run.add(page);
            } else {
                run.flush();
            }
            page += 1;
        }
        run.flush();
    }

    /// Whether every page [addr, addr + size) touches is marked.
    pub fn is_all(&self, addr: DAddr, size: u64) -> bool {
        if self.count == 0 || size == 0 {
            return false;
        }
        let mut page = addr >> Self::PAGE_BITS;
        let end = addr.wrapping_add(size).wrapping_add(Self::PAGE_SIZE - 1) >> Self::PAGE_BITS;
        if end > self.bits.len() as u64 * 64 {
            return false;
        }
        while page < end {
            let word = self.bits[(page / 64) as usize];
            if page % 64 == 0 && page + 64 <= end {
                if word != !0 {
                    return false;
                }
                page += 64;
                continue;
            }
            if (word >> (page % 64)) & 1 == 0 {
                return false;
            }
            page += 1;
        }
        true
    }

    /// Whether any page [addr, addr + size) touches is marked.
    pub fn any(&self, addr: DAddr, size: u64) -> bool {
        if self.count == 0 || size == 0 {
            return false;
        }
        let first = addr >> Self::PAGE_BITS;
        let end = self.end_page(addr, size);
        (first..end).any(|page| (self.bits[(page / 64) as usize] >> (page % 64)) & 1 != 0)
    }

    pub const fn count(&self) -> u64 {
        self.count
    }
}

/// Device ranges holding native-order bytes: whole 4 KiB pages in a StalePages bitset, and
/// sub-page fragments in a sorted non-overlapping map so sub-page native writes keep provenance
/// without classifying neighboring bytes on the same page. A page's fastmem trap refcount is held
/// by either `full_pages` or `subpage_traps`, never both, so `on_run` stays balanced (+1 / -1).
#[derive(Default)]
pub struct NativeOrderRanges {
    full_pages: StalePages,
    subpage_traps: StalePages,
    subpage_ranges: BTreeMap<DAddr, DAddr>,
}

impl NativeOrderRanges {
    pub const PAGE_BITS: u64 = StalePages::PAGE_BITS;
    pub const PAGE_SIZE: u64 = StalePages::PAGE_SIZE;
    const PAGE_MASK: u64 = Self::PAGE_SIZE - 1;
    const MAX_ADDR: DAddr = StalePages::MAX_PAGES << Self::PAGE_BITS;

    pub fn mark(&mut self, addr: DAddr, size: u64, mut on_run: impl FnMut(DAddr, u64)) {
        if size == 0 || addr >= Self::MAX_ADDR {
            return;
        }
        let end = addr + size.min(Self::MAX_ADDR - addr);
        let full_first = (addr + Self::PAGE_SIZE - 1) & !Self::PAGE_MASK;
        let full_end = end & !Self::PAGE_MASK;

        if full_first < full_end {
            self.erase_subpage_range(full_first, full_end);
            self.mark_full_pages(full_first, full_end, &mut on_run);
        }
        if addr < full_first {
            self.mark_subpage(addr, end.min(full_first), &mut on_run);
        }
        if full_end < end && full_end >= full_first {
            self.mark_subpage(full_end, end, &mut on_run);
        }
    }

    pub fn clear(&mut self, addr: DAddr, size: u64, mut on_run: impl FnMut(DAddr, u64)) {
        if self.empty() || size == 0 || addr >= Self::MAX_ADDR {
            return;
        }
        let end = addr + size.min(Self::MAX_ADDR - addr);
        let first_page = addr & !Self::PAGE_MASK;
        let last_page_end = (end + Self::PAGE_SIZE - 1) & !Self::PAGE_MASK;
        let full_first = (addr + Self::PAGE_SIZE - 1) & !Self::PAGE_MASK;
        let full_end = end & !Self::PAGE_MASK;

        if full_first < full_end {
            self.erase_subpage_range(full_first, full_end);
            self.full_pages.clear(full_first, full_end - full_first, &mut on_run);
            self.subpage_traps.clear(full_first, full_end - full_first, &mut on_run);
        }
        if addr < full_first || (full_first == full_end && first_page < last_page_end) {
            let clear_end = end.min(first_page + Self::PAGE_SIZE);
            self.clear_partial_page(first_page, addr, clear_end, &mut on_run);
        }
        if full_end < end && full_end >= full_first && full_end != first_page {
            self.clear_partial_page(full_end, full_end, end, &mut on_run);
        }
    }

    pub fn any(&self, addr: DAddr, size: u64) -> bool {
        if self.empty() || size == 0 || addr > DAddr::MAX - size {
            return false;
        }
        if self.full_pages.any(addr, size) {
            return true;
        }
        if self.subpage_ranges.is_empty() {
            return false;
        }
        let end = addr + size;
        if self.subpage_ranges.range(..=addr).next_back().is_some_and(|(_, &last)| last > addr) {
            return true;
        }
        self.subpage_ranges
            .range((std::ops::Bound::Excluded(addr), std::ops::Bound::Unbounded))
            .next()
            .is_some_and(|(&first, _)| first < end)
    }

    pub fn covers(&self, addr: DAddr, size: u64) -> bool {
        if self.empty() || size == 0 || addr >= Self::MAX_ADDR || size > Self::MAX_ADDR - addr {
            return false;
        }
        let end = addr + size;
        let full_first = (addr + Self::PAGE_SIZE - 1) & !Self::PAGE_MASK;
        let full_end = end & !Self::PAGE_MASK;
        let subpage_covered = |seg_start: DAddr, seg_end: DAddr| {
            let page_addr = seg_start & !Self::PAGE_MASK;
            if self.full_pages.any(page_addr, Self::PAGE_SIZE) {
                return true;
            }
            self.subpage_ranges
                .range(..=seg_start)
                .next_back()
                .is_some_and(|(_, &range_end)| range_end >= seg_end)
        };
        if addr < full_first && !subpage_covered(addr, end.min(full_first)) {
            return false;
        }
        if full_first < full_end && !self.full_pages.is_all(full_first, full_end - full_first) {
            return false;
        }
        if full_end < end && full_end >= full_first && !subpage_covered(full_end, end) {
            return false;
        }
        true
    }

    pub fn empty(&self) -> bool {
        self.full_pages.count() == 0 && self.subpage_ranges.is_empty()
    }

    fn mark_full_pages(
        &mut self,
        full_first: DAddr,
        full_end: DAddr,
        on_run: &mut impl FnMut(DAddr, u64),
    ) {
        if self.subpage_traps.count() == 0 {
            self.full_pages.mark(full_first, full_end - full_first, on_run);
            return;
        }
        let Self { full_pages, subpage_traps, .. } = self;
        full_pages.mark(full_first, full_end - full_first, |run_addr, run_size| {
            let mut batch_start = 0;
            let mut batch_size = 0u64;
            let mut page = run_addr;
            while page < run_addr + run_size {
                let mut had_trap = false;
                subpage_traps.clear(page, Self::PAGE_SIZE, |_, _| had_trap = true);
                if had_trap {
                    if batch_size != 0 {
                        on_run(batch_start, batch_size);
                        batch_size = 0;
                    }
                } else {
                    if batch_size == 0 {
                        batch_start = page;
                    }
                    batch_size += Self::PAGE_SIZE;
                }
                page += Self::PAGE_SIZE;
            }
            if batch_size != 0 {
                on_run(batch_start, batch_size);
            }
        });
    }

    fn mark_subpage(
        &mut self,
        frag_start: DAddr,
        frag_end: DAddr,
        on_run: &mut impl FnMut(DAddr, u64),
    ) {
        if frag_start >= frag_end {
            return;
        }
        let page_addr = frag_start & !Self::PAGE_MASK;
        if (page_addr >> Self::PAGE_BITS) >= StalePages::MAX_PAGES {
            return;
        }
        if self.full_pages.any(page_addr, Self::PAGE_SIZE) {
            return;
        }
        let page_end = page_addr + Self::PAGE_SIZE;
        let mut merged_start = frag_start;
        let mut merged_end = frag_end;
        if let Some((&prev_start, &prev_end)) = self.subpage_ranges.range(..frag_start).next_back()
            && prev_start >= page_addr
            && prev_end >= merged_start
        {
            merged_start = prev_start;
            merged_end = merged_end.max(prev_end);
            self.subpage_ranges.remove(&prev_start);
        }
        while let Some((&next_start, &next_end)) = self.subpage_ranges.range(frag_start..).next()
            && next_start < page_end
            && next_start <= merged_end
        {
            merged_end = merged_end.max(next_end);
            self.subpage_ranges.remove(&next_start);
        }
        if merged_start == page_addr && merged_end == page_end {
            let mut had_trap = false;
            self.subpage_traps.clear(page_addr, Self::PAGE_SIZE, |_, _| had_trap = true);
            self.full_pages.mark(page_addr, Self::PAGE_SIZE, |run_addr, run_size| {
                if !had_trap {
                    on_run(run_addr, run_size);
                }
            });
            return;
        }
        self.subpage_ranges.entry(merged_start).or_insert(merged_end);
        self.subpage_traps.mark(page_addr, Self::PAGE_SIZE, on_run);
    }

    fn clear_partial_page(
        &mut self,
        page_addr: DAddr,
        clear_start: DAddr,
        clear_end: DAddr,
        on_run: &mut impl FnMut(DAddr, u64),
    ) {
        if clear_start >= clear_end {
            return;
        }
        let page_end = page_addr + Self::PAGE_SIZE;
        if self.full_pages.any(page_addr, Self::PAGE_SIZE) {
            self.full_pages.clear(page_addr, Self::PAGE_SIZE, |_, _| {});
            self.subpage_traps.mark(page_addr, Self::PAGE_SIZE, |_, _| {});
            if page_addr < clear_start {
                self.subpage_ranges.entry(page_addr).or_insert(clear_start);
            }
            if clear_end < page_end {
                self.subpage_ranges.entry(clear_end).or_insert(page_end);
            }
            return;
        }
        if !self.subpage_traps.any(page_addr, Self::PAGE_SIZE) {
            return;
        }
        self.erase_subpage_range(clear_start, clear_end);
        if self.subpage_ranges.range(page_addr..page_end).next().is_none() {
            self.subpage_traps.clear(page_addr, Self::PAGE_SIZE, on_run);
        }
    }

    fn erase_subpage_range(&mut self, clear_start: DAddr, clear_end: DAddr) {
        if self.subpage_ranges.is_empty() || clear_start >= clear_end {
            return;
        }
        if let Some((_, prev)) = self.subpage_ranges.range_mut(..clear_start).next_back()
            && *prev > clear_start
        {
            let prev_end = std::mem::replace(prev, clear_start);
            if prev_end > clear_end {
                self.subpage_ranges.entry(clear_end).or_insert(prev_end);
                return;
            }
        }
        while let Some((&seg_start, &seg_end)) =
            self.subpage_ranges.range(clear_start..clear_end).next()
        {
            self.subpage_ranges.remove(&seg_start);
            if seg_end > clear_end {
                self.subpage_ranges.entry(clear_end).or_insert(seg_end);
                break;
            }
        }
    }
}
