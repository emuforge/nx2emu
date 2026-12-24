//! `video_core/nx2.h` of Lichii, the sparse regions (nx2.h:300-503): which of their blocks have been written, and which tiles
//! the game maps there.
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
//
// C++ has one of each for the process, and here [`SparseRegions`] has those of a console. The services fill it (nx2_gsv.h),
// and the renderer's texture cache asks it.
//
// In Lichii a sparse region has a range of the device's addresses, and a block gets memory behind those. Here a graphics
// address leads straight to memory, so the block's memory goes into the [`Space`], in the parts that are still sparse there.
#![allow(missing_docs, reason = "the names are those of the C++ file")]

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use nx2_types::{GpuVa, PAGE_SIZE, PAddr};

use crate::space::Space;

/// Memory of a block, or of a part of one, at a graphics address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BackedBlock {
    pub gpu_address: u64,
    pub memory: PAddr,
    pub size: u64,
}

/// `Nx2SparseBackingHandler`: gets the address and the bytes of a write, and gives the memory of all blocks that the write
/// touches and that have some.
pub type SparseBackingHandler = Arc<dyn Fn(u64, &[u8]) -> Vec<BackedBlock> + Send + Sync>;

/// Which blocks of each sparse region have been written (got memory), for the texture cache: an
/// image over blocks nobody wrote is all zeros and needs no device memory.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SparseRegionState {
    pub size: u64,
    pub block_size: u64,
    pub written: Vec<bool>,
    /// Once the game maps its own memory into the region (nx2:gpu 216): which tiles it maps.
    /// Only those hold data then (writes elsewhere are dropped, as on the console).
    pub mapped: Vec<bool>,
}

/// The granularity of the game's sparse tiles (nx2:gpu 216 maps 64 KiB pages).
pub const SPARSE_TILE_SIZE: u64 = 64 << 10;

type States = BTreeMap<u64, SparseRegionState>;

/// Switch 2 sparse regions (nx2:gpu 214, word 7 bit 0x200) get memory per block when the
/// GPU first writes there, not in full. nx2:gpu installs the handler and the span its regions cover;
/// the GPU memory manager calls [`Space::back_sparse_write`] before each write, with the bytes it writes
/// (blocks nobody wrote that only get zeros need no memory: they read zero already).
pub struct SparseRegions {
    backing: Mutex<Option<SparseBackingHandler>>,
    low: AtomicU64,
    high: AtomicU64,
    /// Its lock is taken last: the texture cache asks with its lock held, and nx2:gpu updates it holding only its
    /// region mutex.
    state: Mutex<States>,
}

impl Default for SparseRegions {
    fn default() -> Self {
        Self {
            backing: Mutex::default(),
            low: AtomicU64::new(u64::MAX),
            high: AtomicU64::new(0),
            state: Mutex::default(),
        }
    }
}

impl std::fmt::Debug for SparseRegions {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("SparseRegions").field(&*self.state()).finish()
    }
}

/// The region with the last start up to `gpu_address`.
fn region_at(states: &States, gpu_address: u64) -> Option<(u64, &SparseRegionState)> {
    states.range(..=gpu_address).next_back().map(|(start, region)| (*start, region))
}

impl SparseRegions {
    fn state(&self) -> MutexGuard<'_, States> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// `Nx2SetSparseBacking`.
    pub fn set_sparse_backing(&self, handler: Option<SparseBackingHandler>) {
        *self.backing.lock().unwrap_or_else(PoisonError::into_inner) = handler;
        self.low.store(u64::MAX, Ordering::SeqCst);
        self.high.store(0, Ordering::SeqCst);
    }

    /// `Nx2AddSparseSpan`: widens the span that writes are checked against (a new lazily backed region).
    pub fn add_sparse_span(&self, gpu_address: u64, size: u64) {
        self.low.fetch_min(gpu_address, Ordering::SeqCst);
        self.high.fetch_max(gpu_address.saturating_add(size), Ordering::SeqCst);
    }

    /// The check that comes before the locks.
    fn is_outside_span(&self, gpu_address: u64, size: u64) -> bool {
        size == 0
            || gpu_address.saturating_add(size) <= self.low.load(Ordering::Relaxed)
            || gpu_address >= self.high.load(Ordering::Relaxed)
    }

    /// `Nx2BackSparseWrite`. The caller maps what it gets: [`Space::back_sparse_write`].
    fn back_sparse_write(&self, gpu_address: u64, data: &[u8]) -> Vec<BackedBlock> {
        if self.is_outside_span(gpu_address, data.len() as u64) {
            return Vec::new();
        }
        // C++ calls it with its lock held, which is a recursive one.
        let handler = self.backing.lock().unwrap_or_else(PoisonError::into_inner).clone();
        handler.map_or_else(Vec::new, |handler| handler(gpu_address, data))
    }

    /// `Nx2SparseRegionCreated`.
    pub fn sparse_region_created(&self, gpu_address: u64, size: u64, block_size: u64) {
        let written = vec![false; size.div_ceil(block_size) as usize];
        let region = SparseRegionState { size, block_size, written, mapped: Vec::new() };
        self.state().insert(gpu_address, region);
    }

    /// `Nx2SparseRegionDestroyed`.
    pub fn sparse_region_destroyed(&self, gpu_address: u64) {
        self.state().remove(&gpu_address);
    }

    /// `Nx2ClearSparseRegions`.
    pub fn clear_sparse_regions(&self) {
        self.state().clear();
    }

    /// `Nx2SparseBlockWritten`.
    pub fn sparse_block_written(&self, region_address: u64, block: u64) {
        if let Some(region) = self.state().get_mut(&region_address) {
            region.written[block as usize] = true;
        }
    }

    /// `Nx2SparseBlockIsWritten`: true unless the block of the region at `region_address` is known to hold nothing (no write
    /// from the CPU or the GPU yet).
    #[must_use]
    pub fn sparse_block_is_written(&self, region_address: u64, block: u64) -> bool {
        let state = self.state();
        let region = state.get(&region_address);
        region.and_then(|region| region.written.get(block as usize).copied()).unwrap_or(true)
    }

    /// `Nx2SparseTilesMapped`: the game maps its own memory over [offset, +size) of the region at `region_address` (mapped),
    /// or unmaps it there.
    pub fn sparse_tiles_mapped(&self, region_address: u64, offset: u64, size: u64, mapped: bool) {
        let mut state = self.state();
        let Some(region) = state.get_mut(&region_address).filter(|_| size != 0) else { return };
        if region.mapped.is_empty() {
            region.mapped.resize(region.size.div_ceil(SPARSE_TILE_SIZE) as usize, false);
        }
        let last = ((offset + size - 1) / SPARSE_TILE_SIZE).min(region.mapped.len() as u64 - 1);
        for tile in offset / SPARSE_TILE_SIZE..=last {
            region.mapped[tile as usize] = mapped;
        }
    }

    /// `Nx2SparseDataRanges`: the parts of [gpu_address, +size), which lies in one sparse region, that can hold data: the
    /// tiles the game maps there if it maps any, otherwise the blocks written. As (offset from
    /// gpu_address, size) runs.
    #[must_use]
    pub fn sparse_data_ranges(&self, gpu_address: u64, size: u64) -> Vec<(u64, u64)> {
        let mut ranges: Vec<(u64, u64)> = Vec::new();
        let state = self.state();
        let Some((start, region)) = region_at(&state, gpu_address) else { return ranges };
        if size == 0 || gpu_address + size > start + region.size {
            return ranges;
        }
        let by_tile = !region.mapped.is_empty();
        let unit = if by_tile { SPARSE_TILE_SIZE } else { region.block_size };
        let present = if by_tile { &region.mapped } else { &region.written };
        let begin = gpu_address - start;
        let end = begin + size;
        for index in begin / unit..end.div_ceil(unit).min(present.len() as u64) {
            if !present[index as usize] {
                continue;
            }
            let run_begin = (index * unit).max(begin) - begin;
            let run_end = ((index + 1) * unit).min(end) - begin;
            match ranges.last_mut() {
                Some(last) if last.0 + last.1 == run_begin => last.1 += run_end - run_begin,
                _ => ranges.push((run_begin, run_end - run_begin)),
            }
        }
        ranges
    }

    /// `Nx2InSparseRegion`: true when [gpu_address, +size) lies in one sparse region.
    #[must_use]
    pub fn in_sparse_region(&self, gpu_address: u64, size: u64) -> bool {
        if self.is_outside_span(gpu_address, size) {
            return false;
        }
        let state = self.state();
        let region = region_at(&state, gpu_address);
        region.is_some_and(|(start, region)| gpu_address + size <= start + region.size)
    }

    /// `Nx2SparseMarkWritten`: the GPU renders into [gpu_address, +size): count its blocks as written, so images made there
    /// later get memory (their contents live in the host image, not in guest memory).
    pub fn sparse_mark_written(&self, gpu_address: u64, size: u64) {
        if self.is_outside_span(gpu_address, size) {
            return;
        }
        for (&start, region) in self.state().iter_mut() {
            let end = start + region.size;
            if gpu_address >= end || gpu_address + size <= start {
                continue;
            }
            let first = (gpu_address.max(start) - start) / region.block_size;
            let last = ((gpu_address + size).min(end) - 1 - start) / region.block_size;
            region.written[first as usize..=last as usize].fill(true);
        }
    }

    /// `Nx2SparseUnwritten`: true when [gpu_address, +size) lies in one sparse region and none of it has been written.
    #[must_use]
    pub fn sparse_unwritten(&self, gpu_address: u64, size: u64) -> bool {
        if self.is_outside_span(gpu_address, size) {
            return false;
        }
        let state = self.state();
        let Some((start, region)) = region_at(&state, gpu_address) else { return false };
        if gpu_address + size > start + region.size {
            return false;
        }
        let first = (gpu_address - start) / region.block_size;
        let last = (gpu_address + size - 1 - start) / region.block_size;
        !region.written[first as usize..=last as usize].contains(&true)
    }
}

impl Space {
    /// `Nx2BackSparseWrite`, for the GPU memory manager before each write: sparse blocks that the write touches get memory.
    /// Whoever has a copy of a space calls it for the copy, too: a block that has memory already comes again.
    pub fn back_sparse_write(&mut self, regions: &SparseRegions, at: GpuVa, data: &[u8]) {
        for block in regions.back_sparse_write(at.0, data) {
            self.back_sparse(block);
        }
    }

    /// Maps a block's memory where the space is sparse. What the game mapped over it stays.
    fn back_sparse(&mut self, block: BackedBlock) {
        let mut done = 0;
        while done < block.size {
            let at = GpuVa(block.gpu_address + done);
            let (is_sparse, left) = match self.find(at) {
                Some(found) => (found.target.is_none(), found.left),
                None => (false, PAGE_SIZE - at.page_offset()),
            };
            let size = left.min(block.size - done);
            if is_sparse {
                // `PTEKind::PITCH`
                self.map(at, block.memory.0 + done, size, 0);
            }
            done += size;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const START: u64 = 0x21_0000_0000;
    const BLOCK: u64 = 4 << 20;

    #[test]
    fn a_block_gets_memory_where_the_space_is_sparse() {
        let regions = SparseRegions::default();
        let block = BackedBlock { gpu_address: START, memory: PAddr(0x10_0000), size: 0x4000 };
        regions.set_sparse_backing(Some(Arc::new(move |_: u64, _: &[u8]| vec![block])));
        let mut space = Space::default();
        space.map_sparse(GpuVa(START), 0x4000);
        space.map(GpuVa(START + 0x1000), 0x5000, 0x1000, 6);
        // Outside of the span nobody is asked.
        space.back_sparse_write(&regions, GpuVa(START), &[1]);
        assert_eq!(space.find(GpuVa(START)).and_then(|found| found.target), None);
        regions.add_sparse_span(START, 0x4000);
        space.back_sparse_write(&regions, GpuVa(START), &[1]);
        let places = [0, 0x1000, 0x2000, 0x3000]
            .map(|offset| space.find(GpuVa(START + offset)).and_then(|found| found.target));
        assert_eq!(places, [Some(0x10_0000), Some(0x5000), Some(0x10_2000), Some(0x10_3000)]);
    }

    #[test]
    fn data_is_in_written_blocks_until_there_are_tiles() {
        let regions = SparseRegions::default();
        regions.add_sparse_span(START, 4 * BLOCK);
        regions.sparse_region_created(START, 4 * BLOCK, BLOCK);
        assert!(regions.sparse_unwritten(START, 4 * BLOCK));
        assert!(!regions.in_sparse_region(START + BLOCK, 4 * BLOCK));
        regions.sparse_block_written(START, 1);
        regions.sparse_mark_written(START + 2 * BLOCK, 1);
        let ranges = regions.sparse_data_ranges(START + BLOCK / 2, 3 * BLOCK);
        assert_eq!(ranges, [(BLOCK / 2, 2 * BLOCK)]);
        assert!(
            regions.sparse_unwritten(START, BLOCK) && !regions.sparse_unwritten(START, BLOCK + 1)
        );
        regions.sparse_tiles_mapped(START, SPARSE_TILE_SIZE, SPARSE_TILE_SIZE, true);
        let tile = (SPARSE_TILE_SIZE, SPARSE_TILE_SIZE);
        assert_eq!(regions.sparse_data_ranges(START, 4 * BLOCK), [tile]);
        regions.sparse_region_destroyed(START);
        assert!(!regions.in_sparse_region(START, BLOCK));
    }
}
