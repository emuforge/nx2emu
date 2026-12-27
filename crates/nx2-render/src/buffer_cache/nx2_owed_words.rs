//! `video_core/nx2_owed_words` (.h) (upstream reference).
//!
//! SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::collections::{BTreeMap, VecDeque};

use super::device_memory_manager::MaxwellDeviceMemoryManager;
use crate::cache_types::{DAddr, DEVICE_PAGEBITS};

/// What read a word guest memory holds a GPU-written list word's placeholder in (an owed word).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum OwedReader {
    /// A compute dispatch's constant buffer: what the macros upload them for
    ComputeUniform,
    /// A draw's constant buffer
    GraphicsUniform,
    /// Any other read of the buffer cache's copy (storage, vertex, copies, ...)
    Bind,
    /// A read that flushes first (engines, macro DMA, command lists, CPU writes)
    Flush,
    /// The guest CPU, through a read trap
    CpuRead,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Word {
    pub address: DAddr,
    /// The placeholder
    pub value: u32,
    pub tick: u64,
}

#[derive(Clone, Copy)]
struct Entry {
    value: u32,
    tick: u64,
}

const MAX_FLAT: usize = 32;

const fn page_bit(page: DAddr) -> u32 {
    (page.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 58) as u32 & 63
}

/// The words an inline upload left a list word's placeholder in, in guest memory, until the slot
/// word lands there, each with the host GPU tick after which the back can read its slot word.
/// One thread has them without the split, so there is no lock.
pub struct OwedWords {
    words: BTreeMap<DAddr, Entry>,
    min_addr: DAddr,
    max_end: DAddr,
    page_bloom: u64,
    flat_addrs: [DAddr; MAX_FLAT],
    flat_count: usize,
    /// Monotonically incremented whenever the set of owed words changes.
    serial: u64,
    /// As noted: ticks never go down
    order: VecDeque<Word>,
}

impl Default for OwedWords {
    fn default() -> Self {
        Self {
            words: BTreeMap::new(),
            min_addr: !0,
            max_end: 0,
            page_bloom: 0,
            flat_addrs: [0; MAX_FLAT],
            flat_count: 0,
            serial: 0,
            order: VecDeque::new(),
        }
    }
}

impl OwedWords {
    #[inline(always)]
    #[must_use]
    pub const fn serial(&self) -> u64 {
        self.serial
    }

    #[inline(always)]
    #[must_use]
    pub fn empty(&self) -> bool {
        self.words.is_empty()
    }

    #[inline(always)]
    fn overlapping(address: DAddr, size: u64) -> std::ops::Range<DAddr> {
        address.saturating_sub(3)..address + size
    }

    #[inline(always)]
    #[must_use]
    pub fn overlaps(&self, address: DAddr, size: u64) -> bool {
        if self.empty() || self.outside(address, size) {
            return false;
        }
        if self.flat_count <= MAX_FLAT {
            return true;
        }
        self.words.range(Self::overlapping(address, size)).next().is_some()
    }

    /// [first word, end of the last) of the words that overlap [address, +size).
    #[must_use]
    pub fn span(&self, address: DAddr, size: u64) -> Option<(DAddr, DAddr)> {
        if self.empty() || self.outside(address, size) {
            return None;
        }
        let mut range = self.words.range(Self::overlapping(address, size));
        let first = *range.next()?.0;
        let last = range.next_back().map_or(first, |(last, _)| *last);
        Some((first, last + 4))
    }

    /// `address` holds `value` from `tick` on. The caller took the words there first.
    pub fn note(&mut self, address: DAddr, value: u32, tick: u64) {
        self.words.insert(address, Entry { value, tick });
        self.update_filter();
        self.order.push_back(Word { address, value, tick });
    }

    /// Moves the words that overlap [address, +size) to `taken`.
    pub fn take(&mut self, address: DAddr, size: u64, taken: &mut Vec<Word>) {
        self.for_each(address, size, |_| false, taken);
    }

    /// Moves the words whose tick `done(tick)` says the host GPU ran to `taken`.
    pub fn take_done(&mut self, mut done: impl FnMut(u64) -> bool, taken: &mut Vec<Word>) {
        while let Some(&word) = self.order.front() {
            if !done(word.tick) {
                break;
            }
            self.order.pop_front();
            let is_there = self
                .words
                .get(&word.address)
                .is_some_and(|entry| entry.value == word.value && entry.tick == word.tick);
            if !is_there {
                continue; // Taken, or noted again since
            }
            self.words.remove(&word.address);
            self.update_filter();
            taken.push(word);
        }
    }

    /// A read of [address, +size): `keep(word)` for each word there. The ones it returns false for
    /// are no longer owed and move to `dropped`.
    pub fn for_each(
        &mut self,
        address: DAddr,
        size: u64,
        mut keep: impl FnMut(&Word) -> bool,
        dropped: &mut Vec<Word>,
    ) {
        if self.empty() || self.outside(address, size) {
            return;
        }
        let first_dropped = dropped.len();
        for (&address, entry) in self.words.range(Self::overlapping(address, size)) {
            let word = Word { address, value: entry.value, tick: entry.tick };
            if !keep(&word) {
                dropped.push(word);
            }
        }
        for word in &dropped[first_dropped..] {
            self.words.remove(&word.address);
        }
        if dropped.len() != first_dropped {
            self.update_filter();
        }
    }

    fn update_filter(&mut self) {
        self.serial = self.serial.wrapping_add(1);
        let n = self.words.len();
        let (Some((&first, _)), Some((&last, _))) =
            (self.words.first_key_value(), self.words.last_key_value())
        else {
            self.min_addr = !0;
            self.max_end = 0;
            self.page_bloom = 0;
            self.flat_count = 0;
            return;
        };
        self.min_addr = first;
        self.max_end = last + 4;
        self.page_bloom = 0;
        let mut flat = 0;
        for &addr in self.words.keys() {
            self.page_bloom |= 1 << page_bit(addr >> DEVICE_PAGEBITS);
            self.page_bloom |= 1 << page_bit((addr + 3) >> DEVICE_PAGEBITS);
            if flat < MAX_FLAT {
                self.flat_addrs[flat] = addr;
                flat += 1;
            }
        }
        self.flat_count = if n <= MAX_FLAT { flat } else { MAX_FLAT + 1 };
    }

    /// No word overlaps [address, +size): bounds, bloom filter (1-8 pages), and a search over the
    /// sorted addresses.
    #[inline(always)]
    fn outside(&self, address: DAddr, size: u64) -> bool {
        if size == 0 || address + size <= self.min_addr || address >= self.max_end {
            return true;
        }
        let end = address + size;
        let first_page = address >> DEVICE_PAGEBITS;
        let last_page = (end - 1) >> DEVICE_PAGEBITS;
        if last_page - first_page < 8
            && !(first_page..=last_page).any(|page| (self.page_bloom >> page_bit(page)) & 1 != 0)
        {
            return true;
        }
        if self.flat_count <= MAX_FLAT {
            let flat = &self.flat_addrs[..self.flat_count];
            let first = flat.partition_point(|addr| *addr < address.saturating_sub(3));
            return flat.get(first).is_none_or(|addr| *addr >= end);
        }
        false
    }
}

/// Writes `real` over the placeholder `value` at `address` of the device memory `memory`, unless something wrote the word
/// since. Atomic against the guest CPU's writes when the word is aligned.
#[must_use]
pub fn land_owed_word(
    memory: &MaxwellDeviceMemoryManager,
    address: DAddr,
    value: u32,
    real: u32,
) -> bool {
    if memory.get_pointer(address).is_none() || memory.get_pointer(address + 3).is_none() {
        return false;
    }
    if address & 3 == 0 {
        return memory.compare_and_swap_u32(address, real, value);
    }
    if memory.read_u32(address) != value {
        return false;
    }
    memory.write_u32(address, real);
    true
}
