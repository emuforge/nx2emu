//! The page bitmaps of `video_core/nx2` (.h) (upstream reference): device pages the GPU has written, and those
//! of them that command lists were read from. `g_nx2_ampere` is always set here, so it is not asked.
//!
//! SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

pub const NX2_WRITTEN_PAGE_BITS: u64 = 12;
const NUM_WORDS: usize = (1 << (36 - NX2_WRITTEN_PAGE_BITS)) / 64;

/// Device pages the GPU has written through the buffer cache (shader stores, copies), ever.
/// One bit per 4 KiB of the 36-bit device address space.
pub static G_NX2_GPU_WRITTEN_PAGES: [AtomicU64; NUM_WORDS] =
    [const { AtomicU64::new(0) }; NUM_WORDS];
pub static G_NX2_GPU_WRITTEN_GENERATION: AtomicU64 = AtomicU64::new(1);

/// GPU-written device pages command lists were read from (same layout as above).
pub static G_NX2_COMMAND_LIST_PAGES: [AtomicU64; NUM_WORDS] =
    [const { AtomicU64::new(0) }; NUM_WORDS];
/// Those of them whose lists guest memory holds: the GPU wrote none since they were flushed.
static SYNCED_COMMAND_LIST_PAGES: [AtomicU64; NUM_WORDS] = [const { AtomicU64::new(0) }; NUM_WORDS];
pub static G_NX2_HAS_COMMAND_LIST_PAGES: AtomicBool = AtomicBool::new(false);

#[must_use]
pub fn nx2_gpu_written_generation() -> u64 {
    G_NX2_GPU_WRITTEN_GENERATION.load(Ordering::Acquire)
}

pub fn nx2_mark_gpu_written(device_address: u64, size: u64) {
    if size == 0 {
        return;
    }
    let last =
        ((device_address + size - 1) >> NX2_WRITTEN_PAGE_BITS).min(NUM_WORDS as u64 * 64 - 1);
    let mut added = false;
    let mut page = device_address >> NX2_WRITTEN_PAGE_BITS;
    while page <= last {
        let first_bit = page % 64;
        let bits = (64 - first_bit).min(last - page + 1);
        let mask = (if bits == 64 { !0 } else { (1u64 << bits) - 1 }) << first_bit;
        let word = &G_NX2_GPU_WRITTEN_PAGES[(page / 64) as usize];
        if (word.load(Ordering::Relaxed) & mask) != mask
            && (word.fetch_or(mask, Ordering::Relaxed) & mask) != mask
        {
            added = true;
        }
        page += bits;
    }
    if added {
        G_NX2_GPU_WRITTEN_GENERATION.fetch_add(1, Ordering::Release);
    }
}

pub fn nx2_mark_command_list_page(device_address: u64) {
    let page = device_address >> NX2_WRITTEN_PAGE_BITS;
    let Some(word) = G_NX2_COMMAND_LIST_PAGES.get((page / 64) as usize) else {
        return;
    };
    let bit = 1u64 << (page % 64);
    if (word.load(Ordering::Relaxed) & bit) == 0 {
        word.fetch_or(bit, Ordering::Relaxed);
        G_NX2_HAS_COMMAND_LIST_PAGES.store(true, Ordering::Relaxed);
    }
}

/// Goes up with each write to the command list pages that share an entry, by the GPU or the guest.
static COMMAND_LIST_PAGE_WRITES: [AtomicU64; 4096] = [const { AtomicU64::new(0) }; 4096];

pub fn nx2_note_command_list_page_write(device_address: u64) {
    nx2_command_list_page_writes(device_address).fetch_add(1, Ordering::Release);
}

/// While this stays the same, what was read of the page is current.
#[must_use]
pub fn nx2_command_list_page_writes(device_address: u64) -> &'static AtomicU64 {
    &COMMAND_LIST_PAGE_WRITES[(device_address >> NX2_WRITTEN_PAGE_BITS) as usize % 4096]
}

/// Notes whether guest memory holds the lists of a page.
pub fn nx2_set_command_list_page_synced(device_address: u64, is_synced: bool) {
    let page = device_address >> NX2_WRITTEN_PAGE_BITS;
    let Some(word) = SYNCED_COMMAND_LIST_PAGES.get((page / 64) as usize) else { return };
    let bit = 1u64 << (page % 64);
    if (word.load(Ordering::Relaxed) & bit != 0) != is_synced {
        word.fetch_xor(bit, Ordering::Relaxed);
    }
}

/// `nx2_may_be_gpu_written`, but for command list pages that guest memory holds.
#[must_use]
pub fn nx2_may_list_page_be_newer(device_address: u64, size: u64) -> bool {
    if size == 0 {
        return false;
    }
    let last = (device_address + size - 1) >> NX2_WRITTEN_PAGE_BITS;
    if last >= NUM_WORDS as u64 * 64 {
        return true;
    }
    let has = |table: &[AtomicU64; NUM_WORDS], page: u64| {
        table[(page / 64) as usize].load(Ordering::Relaxed) >> (page % 64) & 1 != 0
    };
    (device_address >> NX2_WRITTEN_PAGE_BITS..=last)
        .any(|page| has(&G_NX2_GPU_WRITTEN_PAGES, page) && !has(&SYNCED_COMMAND_LIST_PAGES, page))
}

#[must_use]
pub fn nx2_is_command_list_page(device_address: u64) -> bool {
    let page = device_address >> NX2_WRITTEN_PAGE_BITS;
    G_NX2_COMMAND_LIST_PAGES
        .get((page / 64) as usize)
        .is_some_and(|word| (word.load(Ordering::Relaxed) >> (page % 64)) & 1 != 0)
}

/// A new emulation session starts: no page has been written by its GPU yet.
pub fn nx2_clear_gpu_written_pages() {
    for word in &G_NX2_GPU_WRITTEN_PAGES {
        word.store(0, Ordering::Relaxed);
    }
    for word in G_NX2_COMMAND_LIST_PAGES.iter().chain(&SYNCED_COMMAND_LIST_PAGES) {
        word.store(0, Ordering::Relaxed);
    }
    G_NX2_HAS_COMMAND_LIST_PAGES.store(false, Ordering::Relaxed);
    G_NX2_GPU_WRITTEN_GENERATION.fetch_add(1, Ordering::Release);
}

#[inline]
#[must_use]
pub fn nx2_is_gpu_written(device_address: u64) -> bool {
    let page = device_address >> NX2_WRITTEN_PAGE_BITS;
    G_NX2_GPU_WRITTEN_PAGES
        .get((page / 64) as usize)
        .is_some_and(|word| (word.load(Ordering::Relaxed) >> (page % 64)) & 1 != 0)
}

/// False only when no page of [device_address, device_address + size) has been GPU-written.
/// Ranges past the bitmap answer true.
#[inline]
#[must_use]
pub fn nx2_may_be_gpu_written(device_address: u64, size: u64) -> bool {
    if size == 0 {
        return false;
    }
    let first = device_address >> NX2_WRITTEN_PAGE_BITS;
    let last = device_address.wrapping_add(size).wrapping_sub(1) >> NX2_WRITTEN_PAGE_BITS;
    if last < first || last >= NUM_WORDS as u64 * 64 {
        return true;
    }
    let load = |word: u64| G_NX2_GPU_WRITTEN_PAGES[word as usize].load(Ordering::Relaxed);
    let first_word = first >> 6;
    let last_word = last >> 6;
    let first_mask = !0u64 << (first & 63);
    let last_mask = !0u64 >> (63 - (last & 63));
    if first_word == last_word {
        return (load(first_word) & (first_mask & last_mask)) != 0;
    }
    if (load(first_word) & first_mask) != 0 {
        return true;
    }
    if (first_word + 1..last_word).any(|word| load(word) != 0) {
        return true;
    }
    (load(last_word) & last_mask) != 0
}

/// `func(page)` for each command list page of [device_address, device_address + size), by page
/// number, until it returns false.
pub fn nx2_for_each_command_list_page(
    device_address: u64,
    size: u64,
    mut func: impl FnMut(u64) -> bool,
) {
    let last =
        ((device_address + size - 1) >> NX2_WRITTEN_PAGE_BITS).min(NUM_WORDS as u64 * 64 - 1);
    let mut page = device_address >> NX2_WRITTEN_PAGE_BITS;
    while page <= last {
        let word =
            G_NX2_COMMAND_LIST_PAGES[(page / 64) as usize].load(Ordering::Relaxed) >> (page % 64);
        if word == 0 {
            page = (page / 64 + 1) * 64;
            continue;
        }
        page += u64::from(word.trailing_zeros());
        if page > last || !func(page) {
            return;
        }
        page += 1;
    }
}
