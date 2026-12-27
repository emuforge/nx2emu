//! `video_core/buffer_cache/usage_tracker` (.h) (upstream reference).
//!
//! SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
//! SPDX-License-Identifier: GPL-3.0-or-later

const BUFFER_BYTES_PER_BITSHIFT: u64 = 6;
const BUFFER_PAGE_SHIFT: u64 = 6 + BUFFER_BYTES_PER_BITSHIFT;
const BUFFER_PAGE_BYTES: u64 = 1 << BUFFER_PAGE_SHIFT;
/// 64 u64 words (256 KiB) per `dirty_blocks` bit
const BLOCK_WORDS_SHIFT: usize = 6;
const BLOCK_WORDS: usize = 1 << BLOCK_WORDS_SHIFT;
const RECENT_SLOTS: usize = 16;
const SMALL_DIRTY_PAGES: usize = 32;

#[derive(Clone, Copy)]
struct RecentEntry {
    offset: u64,
    size: u64,
    gen_: u32,
}

pub struct UsageTracker {
    pages: Vec<u64>,
    dirty_blocks: Vec<u64>,
    dirty_word_begin: usize,
    dirty_word_end: usize,
    small_dirty: [u32; SMALL_DIRTY_PAGES],
    small_dirty_count: usize,
    dirty_overflow: bool,
    /// Direct-mapped recent ranges, generation-stamped so `reset` avoids clearing the array.
    recent: [RecentEntry; RECENT_SLOTS],
    recent_gen: u32,
    /// Implicit all-ones page run [full_begin, full_end)
    full_begin: usize,
    full_end: usize,
    tracked: bool,
}

impl Default for UsageTracker {
    fn default() -> Self {
        Self {
            pages: Vec::new(),
            dirty_blocks: Vec::new(),
            dirty_word_begin: 0,
            dirty_word_end: 0,
            small_dirty: [0; SMALL_DIRTY_PAGES],
            small_dirty_count: 0,
            dirty_overflow: false,
            recent: [RecentEntry { offset: !0, size: 0, gen_: 0 }; RECENT_SLOTS],
            recent_gen: 1,
            full_begin: 0,
            full_end: 0,
            tracked: false,
        }
    }
}

/// The bits of the 64-byte blocks that a range has in the page it starts in.
fn bits_in_page(offset: u64, size: u64) -> u64 {
    let offset_in_page = offset & (BUFFER_PAGE_BYTES - 1);
    let first_bit = offset_in_page >> BUFFER_BYTES_PER_BITSHIFT;
    let bytes = size.min(BUFFER_PAGE_BYTES - offset_in_page);
    let last_bit = (offset_in_page + bytes - 1) >> BUFFER_BYTES_PER_BITSHIFT;
    let num_bits = last_bit - first_bit + 1;
    (!0 >> (64 - num_bits)) << first_bit
}

impl UsageTracker {
    #[must_use]
    pub fn new(size: usize) -> Self {
        let mut this = Self::default();
        this.ensure_size(size);
        this
    }

    pub fn ensure_size(&mut self, size: usize) {
        let num_pages = (size >> BUFFER_PAGE_SHIFT) + 1;
        if self.pages.len() < num_pages {
            self.pages.resize(num_pages, 0);
            let num_blocks = (num_pages + BLOCK_WORDS - 1) >> BLOCK_WORDS_SHIFT;
            let num_block_words = (num_blocks + 63) >> 6;
            if self.dirty_blocks.len() < num_block_words {
                self.dirty_blocks.resize(num_block_words, 0);
            }
        }
    }

    #[must_use]
    pub fn is_tracked(&self) -> bool {
        self.tracked
    }

    pub fn reset(&mut self) {
        if !self.tracked {
            return;
        }
        self.tracked = false;
        if self.dirty_overflow {
            // Clear only 64-word blocks that were actually written into pages.
            let num_pages = self.pages.len();
            for bw in self.dirty_word_begin..self.dirty_word_end {
                let mut bits = std::mem::take(&mut self.dirty_blocks[bw]);
                while bits != 0 {
                    let bit = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    let start = ((bw << 6) | bit) << BLOCK_WORDS_SHIFT;
                    let end = (start + BLOCK_WORDS).min(num_pages);
                    self.pages[start..end].fill(0);
                }
            }
            self.dirty_word_begin = 0;
            self.dirty_word_end = 0;
            self.dirty_overflow = false;
        } else {
            for &page in &self.small_dirty[..self.small_dirty_count] {
                self.pages[page as usize] = 0;
            }
        }
        self.small_dirty_count = 0;
        self.recent_gen = self.recent_gen.wrapping_add(1);
        if self.recent_gen == 0 {
            self.recent_gen = 1;
            for entry in &mut self.recent {
                entry.gen_ = 0;
            }
        }
        self.full_begin = 0;
        self.full_end = 0;
    }

    pub fn track(&mut self, offset: u64, size: u64) {
        if size == 0 {
            return;
        }
        // Tracking is idempotent until reset: skip ranges tracked just before.
        let rslot = ((offset >> 6) ^ (size >> 6)) as usize & (RECENT_SLOTS - 1);
        let entry = &mut self.recent[rslot];
        if entry.gen_ == self.recent_gen && entry.offset == offset && entry.size == size {
            return;
        }
        let page = (offset >> BUFFER_PAGE_SHIFT) as usize;
        let offset_end = offset + size;
        let last_page = ((offset_end - 1) >> BUFFER_PAGE_SHIFT) as usize;
        if self.full_end != 0 && page >= self.full_begin && last_page < self.full_end {
            return;
        }
        self.tracked = true;
        *entry = RecentEntry { offset, size, gen_: self.recent_gen };
        let page_end = (offset_end >> BUFFER_PAGE_SHIFT) as usize;
        if page_end < page || page_end >= self.pages.len() {
            return;
        }
        if page == page_end {
            self.track_page(page, offset, size);
            return;
        }
        let start_aligned = offset & (BUFFER_PAGE_BYTES - 1) == 0;
        let fill_start = if start_aligned { page } else { page + 1 };
        if !start_aligned {
            self.track_page(page, offset, size);
        }
        self.fill_pages(fill_start, page_end);
        let tail = offset_end & (BUFFER_PAGE_BYTES - 1);
        if tail != 0 {
            self.track_page(page_end, offset_end - tail, tail);
        }
    }

    #[must_use]
    pub fn is_used(&self, offset: u64, size: u64) -> bool {
        if !self.tracked || size == 0 {
            return false;
        }
        let page = (offset >> BUFFER_PAGE_SHIFT) as usize;
        let page_end = ((offset + size) >> BUFFER_PAGE_SHIFT) as usize;
        if page_end < page || page_end >= self.pages.len() {
            return false;
        }
        let last_page = ((offset + size - 1) >> BUFFER_PAGE_SHIFT) as usize;
        if self.full_begin < self.full_end && page < self.full_end && last_page >= self.full_begin {
            return true;
        }
        if self.is_page_used(page, offset, size) {
            return true;
        }
        if page + 1 < page_end && self.pages[page + 1..page_end].iter().any(|word| *word != 0) {
            return true;
        }
        let offset_end = offset + size;
        let offset_end_page_aligned = offset_end & !(BUFFER_PAGE_BYTES - 1);
        self.is_page_used(page_end, offset_end_page_aligned, offset_end - offset_end_page_aligned)
    }

    #[must_use]
    pub fn pages(&mut self) -> &[u64] {
        if self.full_begin < self.full_end {
            self.materialize_range(self.full_begin, self.full_end);
        }
        &self.pages
    }

    fn spill_small_dirty(&mut self) {
        if self.dirty_overflow {
            return;
        }
        self.dirty_overflow = true;
        for i in 0..self.small_dirty_count {
            self.mark_block_dirty(self.small_dirty[i] as usize);
        }
        self.small_dirty_count = 0;
    }

    fn mark_page_dirty(&mut self, page: usize) {
        if !self.dirty_overflow {
            if self.small_dirty_count < SMALL_DIRTY_PAGES {
                self.small_dirty[self.small_dirty_count] = page as u32;
                self.small_dirty_count += 1;
                return;
            }
            self.spill_small_dirty();
        }
        self.mark_block_dirty(page);
    }

    fn mark_block_dirty(&mut self, word_index: usize) {
        let block = word_index >> BLOCK_WORDS_SHIFT;
        let bw = block >> 6;
        self.dirty_blocks[bw] |= 1 << (block & 63);
        self.dirty_word_begin =
            if self.dirty_word_end == 0 { bw } else { self.dirty_word_begin.min(bw) };
        self.dirty_word_end = self.dirty_word_end.max(bw + 1);
    }

    fn materialize_range(&mut self, begin: usize, end: usize) {
        if begin >= end {
            return;
        }
        self.spill_small_dirty();
        self.pages[begin..end].fill(!0);
        for block in begin >> BLOCK_WORDS_SHIFT..=(end - 1) >> BLOCK_WORDS_SHIFT {
            self.mark_block_dirty(block << BLOCK_WORDS_SHIFT);
        }
    }

    fn fill_pages(&mut self, begin: usize, end: usize) {
        if begin >= end {
            return;
        }
        // Keep the widest contiguous all-ones run implicitly without touching pages. Disjoint
        // smaller runs materialize into pages.
        if self.full_end == 0 {
            self.full_begin = begin;
            self.full_end = end;
            return;
        }
        if end < self.full_begin || begin > self.full_end {
            if end - begin > self.full_end - self.full_begin {
                self.materialize_range(self.full_begin, self.full_end);
                self.full_begin = begin;
                self.full_end = end;
            } else {
                self.materialize_range(begin, end);
            }
            return;
        }
        self.full_begin = self.full_begin.min(begin);
        self.full_end = self.full_end.max(end);
    }

    fn track_page(&mut self, page: usize, offset: u64, size: u64) {
        if size == 0 || (page >= self.full_begin && page < self.full_end) {
            return;
        }
        let bits = bits_in_page(offset, size);
        let prev = self.pages[page];
        if prev & bits != bits {
            self.pages[page] = prev | bits;
            if prev == 0 {
                self.mark_page_dirty(page);
            }
        }
    }

    fn is_page_used(&self, page: usize, offset: u64, size: u64) -> bool {
        size != 0 && self.pages[page] & bits_in_page(offset, size) != 0
    }
}
