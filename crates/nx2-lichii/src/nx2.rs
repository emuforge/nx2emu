//! `video_core/nx2.h` of Lichii, the state of sparse regions (nx2.h:300-503), which the texture cache asks.
//!
//! SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
//! SPDX-License-Identifier: GPL-3.0-or-later
//!
//! The state is of the process, as in C++. Until nx2:gpu says which regions there are (`nx2_add_sparse_span`,
//! `nx2_sparse_region_created`), no address lies in one.
//!
//! Left out: the handler that gives a block memory before a write (nx2.h:305-318 and 329-339, `Nx2SetSparseBacking` and
//! `Nx2BackSparseWrite`), which is between nx2:gpu and the GPU memory manager.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, MutexGuard};

static G_NX2_SPARSE_LOW: AtomicU64 = AtomicU64::new(!0);
static G_NX2_SPARSE_HIGH: AtomicU64 = AtomicU64::new(0);

/// What `Nx2SetSparseBacking` does to the span: no address is in it.
pub fn nx2_reset_sparse_span() {
    G_NX2_SPARSE_LOW.store(!0, Ordering::SeqCst);
    G_NX2_SPARSE_HIGH.store(0, Ordering::SeqCst);
}

/// Widens the span that writes are checked against (a new lazily backed region).
pub fn nx2_add_sparse_span(gpu_address: u64, size: u64) {
    G_NX2_SPARSE_LOW.fetch_min(gpu_address, Ordering::SeqCst);
    G_NX2_SPARSE_HIGH.fetch_max(gpu_address + size, Ordering::SeqCst);
}

/// The check that `Nx2InSparseRegion`, `Nx2SparseMarkWritten` and `Nx2SparseUnwritten` begin with.
fn outside_sparse_span(gpu_address: u64, size: u64) -> bool {
    size == 0
        || gpu_address + size <= G_NX2_SPARSE_LOW.load(Ordering::Relaxed)
        || gpu_address >= G_NX2_SPARSE_HIGH.load(Ordering::Relaxed)
}

/// Which blocks of each sparse region have been written (got memory), for the texture cache: an image over blocks nobody wrote
/// is all zeros and needs no device memory. Its own lock, taken last: the texture cache asks with its lock held, and nx2:gpu
/// updates it holding only its region mutex.
pub struct Nx2SparseRegionState {
    pub size: u64,
    pub block_size: u64,
    pub written: Vec<bool>,
    /// Once the game maps its own memory into the region (nx2:gpu 216): which tiles it maps. Only those hold data then
    /// (writes elsewhere are dropped, as on the console).
    pub mapped: Vec<bool>,
}

/// The granularity of the game's sparse tiles (nx2:gpu 216 maps 64 KiB pages).
pub const NX2_SPARSE_TILE_SIZE: u64 = 64 << 10;

type SparseState = BTreeMap<u64, Nx2SparseRegionState>;

static G_NX2_SPARSE_STATE: Mutex<SparseState> = Mutex::new(BTreeMap::new());

fn sparse_state() -> MutexGuard<'static, SparseState> {
    G_NX2_SPARSE_STATE.lock().expect("g_nx2_sparse_state_mutex")
}

pub fn nx2_sparse_region_created(gpu_address: u64, size: u64, block_size: u64) {
    sparse_state().insert(
        gpu_address,
        Nx2SparseRegionState {
            size,
            block_size,
            written: vec![false; size.div_ceil(block_size) as usize],
            mapped: Vec::new(),
        },
    );
}

pub fn nx2_sparse_region_destroyed(gpu_address: u64) {
    sparse_state().remove(&gpu_address);
}

/// A new emulation session: the previous game's regions are gone (nvdrv's Module clears them).
pub fn nx2_clear_sparse_regions() {
    sparse_state().clear();
}

pub fn nx2_sparse_block_written(region_address: u64, block: u64) {
    if let Some(region) = sparse_state().get_mut(&region_address) {
        region.written[block as usize] = true;
    }
}

/// True unless the block of the region at `region_address` is known to hold nothing (no write from the CPU or the GPU yet).
#[must_use]
pub fn nx2_sparse_block_is_written(region_address: u64, block: u64) -> bool {
    sparse_state()
        .get(&region_address)
        .and_then(|region| region.written.get(block as usize).copied())
        .unwrap_or(true)
}

/// The game maps its own memory over [offset, +size) of the region at `region_address` (mapped), or unmaps it there.
pub fn nx2_sparse_tiles_mapped(region_address: u64, offset: u64, size: u64, mapped: bool) {
    let mut state = sparse_state();
    let Some(region) = state.get_mut(&region_address) else {
        return;
    };
    if size == 0 {
        return;
    }
    if region.mapped.is_empty() {
        region.mapped.resize(region.size.div_ceil(NX2_SPARSE_TILE_SIZE) as usize, false);
    }
    let last = ((offset + size - 1) / NX2_SPARSE_TILE_SIZE).min(region.mapped.len() as u64 - 1);
    let mut tile = offset / NX2_SPARSE_TILE_SIZE;
    while tile <= last {
        region.mapped[tile as usize] = mapped;
        tile += 1;
    }
}

/// The region with the highest start that is not past `gpu_address`.
fn region_at(state: &SparseState, gpu_address: u64) -> Option<(u64, &Nx2SparseRegionState)> {
    state.range(..=gpu_address).next_back().map(|(start, region)| (*start, region))
}

/// The parts of [gpu_address, +size), which lies in one sparse region, that can hold data: the tiles the game maps there if it
/// maps any, otherwise the blocks written. As (offset from gpu_address, size) runs.
#[must_use]
pub fn nx2_sparse_data_ranges(gpu_address: u64, size: u64) -> Vec<(u64, u64)> {
    let mut ranges: Vec<(u64, u64)> = Vec::new();
    let state = sparse_state();
    let Some((start, region)) = region_at(&state, gpu_address) else {
        return ranges;
    };
    if size == 0 || gpu_address + size > start + region.size {
        return ranges;
    }
    let by_tile = !region.mapped.is_empty();
    let unit = if by_tile { NX2_SPARSE_TILE_SIZE } else { region.block_size };
    let present = if by_tile { &region.mapped } else { &region.written };
    let begin = gpu_address - start;
    let end = begin + size;
    let mut index = begin / unit;
    while index * unit < end && index < present.len() as u64 {
        if present[index as usize] {
            let run_begin = (index * unit).max(begin) - begin;
            let run_end = ((index + 1) * unit).min(end) - begin;
            match ranges.last_mut() {
                Some(last) if last.0 + last.1 == run_begin => last.1 += run_end - run_begin,
                _ => ranges.push((run_begin, run_end - run_begin)),
            }
        }
        index += 1;
    }
    ranges
}

/// True when [gpu_address, +size) lies in one sparse region.
#[must_use]
pub fn nx2_in_sparse_region(gpu_address: u64, size: u64) -> bool {
    if outside_sparse_span(gpu_address, size) {
        return false;
    }
    let state = sparse_state();
    region_at(&state, gpu_address)
        .is_some_and(|(start, region)| gpu_address + size <= start + region.size)
}

/// The GPU renders into [gpu_address, +size): count its blocks as written, so images made there later get memory (their
/// contents live in the host image, not in guest memory).
pub fn nx2_sparse_mark_written(gpu_address: u64, size: u64) {
    if outside_sparse_span(gpu_address, size) {
        return;
    }
    for (&start, region) in sparse_state().iter_mut() {
        let end = start + region.size;
        if gpu_address >= end || gpu_address + size <= start {
            continue;
        }
        let first = (gpu_address.max(start) - start) / region.block_size;
        let last = ((gpu_address + size).min(end) - 1 - start) / region.block_size;
        for block in first..=last {
            region.written[block as usize] = true;
        }
    }
}

/// True when [gpu_address, +size) lies in one sparse region and none of it has been written.
#[must_use]
pub fn nx2_sparse_unwritten(gpu_address: u64, size: u64) -> bool {
    if outside_sparse_span(gpu_address, size) {
        return false;
    }
    let state = sparse_state();
    let Some((start, region)) = region_at(&state, gpu_address) else {
        return false;
    };
    if gpu_address + size > start + region.size {
        return false;
    }
    let last = (gpu_address + size - 1 - start) / region.block_size;
    ((gpu_address - start) / region.block_size..=last).all(|block| !region.written[block as usize])
}
