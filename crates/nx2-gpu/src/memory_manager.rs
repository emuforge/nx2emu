//! `video_core/memory_manager` (.h, .cpp) of Lichii: guest memory by graphics addresses, in order with what the renderer keeps
//! of it.
//!
//! The mappings are those of [`Space`] and [`Memory`]. A `device` address below the end of the console's memory is that place
//! in it, and the others are those of sparse regions, which can have no memory ([`crate::device_ranges`]).
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-License-Identifier: GPL-2.0-or-later
//
// Left out: the tables of pages, the TLBs, the snapshot of the mappings and the runs of big pages (memory_manager.cpp:82-350,
// 419-470, 1115-1242), which only make the same answers faster; `WriteConstantBufferData` and what belongs to it (968-1070),
// which only the split's fast draw calls; `WriteWordsCached` (943-960), which only the split calls; what is kept of writes to
// pages without memory (`WriteKept`, 893), as in `device_ranges`.

use std::ops::Range;

use nx2_types::GpuVa;

use crate::cache_types::CacheType;
use crate::gpu::{Context, Shared};
use crate::invalidation_accumulator::InvalidationAccumulator;
use crate::space::{Memory, Space};

/// An address of the graphics processor.
pub type GPUVAddr = u64;
/// An address of the device ([`crate::device_ranges`]).
pub type DAddr = u64;
/// An address of a process, which is an address of the console's memory here.
pub type VAddr = u64;

const PAGE_SIZE: u64 = 0x1000;
/// `address_space_bits`.
const ADDRESS_SPACE_SIZE: u64 = 1 << 40;

/// `PTEKind::PITCH`.
const PITCH: u8 = 0;
/// `PTEKind::PITCH_NO_SWIZZLE`.
const PITCH_NO_SWIZZLE: u8 = 0xfd;

/// `IsPitchKind`.
#[must_use]
pub const fn is_pitch_kind(kind: u8) -> bool {
    matches!(kind, PITCH | PITCH_NO_SWIZZLE)
}

/// `EntryType`, and where a mapped one leads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EntryType {
    Free,
    Reserved,
    Mapped(DAddr),
}

/// A change to an address space.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mapping {
    /// `Map`.
    Map { at: GPUVAddr, target: DAddr, size: u64, kind: u8 },
    /// `MapSparse`.
    MapSparse { at: GPUVAddr, size: u64 },
    /// `Unmap`.
    Unmap { at: GPUVAddr, size: u64 },
    /// The page kind of what is mapped.
    Kind { at: GPUVAddr, size: u64, kind: u8 },
    /// The page of syncpoint values.
    Syncpoints { at: GPUVAddr },
}

impl Mapping {
    pub fn apply(self, space: &mut Space) {
        match self {
            Self::Map { at, target, size, kind } => space.map(GpuVa(at), target, size, kind),
            Self::MapSparse { at, size } => space.map_sparse(GpuVa(at), size),
            Self::Unmap { at, size } => space.unmap(GpuVa(at), size),
            Self::Kind { at, size, kind } => space.set_kind(GpuVa(at), size, kind),
            Self::Syncpoints { at } => space.map_syncpoints(GpuVa(at)),
        }
    }
}

impl Shared {
    /// Changes an address space, and tells the renderer of it as `PageTableOp` and `Unmap` do. `false` when there is no such
    /// space.
    pub(crate) fn change_space(&mut self, number: u32, mapping: Mapping) -> bool {
        let Some(space) = self.spaces.get(&number) else { return false };
        let mut gone = Vec::new();
        if self.renderer.is_rasterizer() {
            let (at, size, entry) = match mapping {
                Mapping::Map { at, target, size, .. } => (at, size, EntryType::Mapped(target)),
                Mapping::MapSparse { at, size } => (at, size, EntryType::Reserved),
                Mapping::Unmap { at, size } => (at, size, EntryType::Free),
                Mapping::Kind { .. } | Mapping::Syncpoints { .. } => (0, 0, EntryType::Free),
            };
            let memory = MemoryManager { space: Some(space), memory: &self.memory };
            if matches!(mapping, Mapping::Unmap { .. }) {
                gone = memory.get_submapped_device_range(at, size as usize);
            }
            for (at, size) in mapping_changes(space, at, size, entry) {
                self.renderer.modify_gpu_memory(number as usize, memory, at, size);
            }
        }
        if let Some(space) = self.spaces.get_mut(&number) {
            mapping.apply(space);
            if self.renderer.is_rasterizer() {
                let memory = MemoryManager { space: Some(space), memory: &self.memory };
                self.renderer.mappings_changed(number as usize, memory);
            }
        }
        for (at, size) in gone {
            self.renderer.unmap_memory(at, size as u64);
        }
        true
    }
}

/// `NotifyMappingChanges`: the parts of a range that lead somewhere else once all of it is `entry`.
fn mapping_changes(
    space: &Space,
    at: GPUVAddr,
    size: u64,
    entry: EntryType,
) -> Vec<(GPUVAddr, u64)> {
    let mut changes: Vec<(GPUVAddr, u64)> = Vec::new();
    let mut offset = 0;
    while offset < size {
        let now = at + offset;
        let (previous, step) = match space.find(GpuVa(now)) {
            Some(found) => {
                (found.target.map_or(EntryType::Reserved, EntryType::Mapped), found.left)
            }
            None => (EntryType::Free, space.gap(GpuVa(now))),
        };
        let step = step.clamp(1, size - offset);
        let next = match entry {
            EntryType::Mapped(target) => EntryType::Mapped(target + offset),
            other => other,
        };
        if previous != next {
            match changes.last_mut().filter(|(start, size)| start + size == now) {
                Some((_, size)) => *size += step,
                None => changes.push((now, step)),
            }
        }
        offset += step;
    }
    changes
}

/// Writes of the lists that the renderer's caches were not told of yet, of one address space.
#[derive(Default)]
pub(crate) struct Caching {
    accumulator: InvalidationAccumulator,
    inline_accumulator: InvalidationAccumulator,
}

/// What [`crate::EngineState::flush_caching`] takes out for the renderer, in this order.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CachedWrites {
    /// For `InnerInvalidation`.
    pub inner: Vec<(DAddr, usize)>,
    /// For `InvalidateInlineData`.
    pub inline_data: Vec<(DAddr, usize)>,
}

impl Caching {
    /// `AccumulateInvalidation`. Only the renderer calls it in the C++, and nx2-lichii keeps such ranges itself.
    #[allow(dead_code)]
    pub fn accumulate_invalidation(&mut self, at: GPUVAddr, size: usize) {
        self.inline_accumulator.add(at, size);
    }

    /// The first half of `FlushCaching`: the ranges, which the caller gives to the renderer.
    pub fn flush(&mut self, memory: MemoryManager<'_>) -> CachedWrites {
        let mut writes = CachedWrites::default();
        for (accumulator, out) in [
            (&mut self.accumulator, &mut writes.inner),
            (&mut self.inline_accumulator, &mut writes.inline_data),
        ] {
            accumulator.invalidate_all(|at, size| {
                out.extend(memory.get_submapped_device_range(at, size));
            });
        }
        writes
    }
}

/// How a renderer that is not written after Lichii's gets a write. One that is gets them all as Lichii's does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Order {
    /// With [`crate::Renderer::inline_write`].
    List,
    /// Into memory, as part of a copy that the renderer left to the front end.
    Copy,
}

/// An address space over the console's memory. What the renderer still has to write is not in what this reads.
#[derive(Clone, Copy)]
pub struct MemoryManager<'a> {
    /// The mappings, or `None` for a channel without an address space.
    pub space: Option<&'a Space>,
    /// What they lead to.
    pub memory: &'a Memory,
}

impl MemoryManager<'_> {
    /// `IsWithinGPUAddressRange`.
    #[must_use]
    pub const fn is_within_gpu_address_range(&self, at: GPUVAddr) -> bool {
        at < ADDRESS_SPACE_SIZE
    }

    const fn is_range(at: GPUVAddr, size: usize) -> bool {
        at < ADDRESS_SPACE_SIZE && size as u64 <= ADDRESS_SPACE_SIZE - at
    }

    /// The device address, which is there for a sparse region without memory, too.
    fn find(&self, at: GPUVAddr) -> Option<(Option<DAddr>, u64, u8)> {
        self.memory.find_device(self.space?, GpuVa(at))
    }

    /// `GpuToCpuAddress`.
    #[must_use]
    pub fn gpu_to_cpu_address(&self, at: GPUVAddr) -> Option<DAddr> {
        self.find(at)?.0
    }

    /// `GpuToCpuAddress` of a range: the place of the first page of it that has memory.
    #[must_use]
    pub fn gpu_to_cpu_address_size(&self, at: GPUVAddr, size: usize) -> Option<DAddr> {
        let mut page = at & !(PAGE_SIZE - 1);
        let end = (at + size as u64).next_multiple_of(PAGE_SIZE);
        while page < end {
            if let Some(place) = self.gpu_to_cpu_address(page) {
                return Some(place);
            }
            page += self.gap(page).next_multiple_of(PAGE_SIZE);
        }
        None
    }

    /// `GpuToCpuSpan`: the place, and how many bytes up to `size` go on from there.
    #[must_use]
    pub fn gpu_to_cpu_span(&self, at: GPUVAddr, size: usize) -> (Option<DAddr>, usize) {
        let (place, left) = match self.find(at) {
            Some((place, left, _)) => (place, left),
            None => (None, PAGE_SIZE - at % PAGE_SIZE),
        };
        (place, left.min(size as u64) as usize)
    }

    /// How many bytes from `at` on have no memory, at least 1.
    fn gap(&self, at: GPUVAddr) -> u64 {
        let gap = self.space.map_or(u64::MAX - at, |space| self.memory.gap(space, GpuVa(at)));
        gap.clamp(1, ADDRESS_SPACE_SIZE)
    }

    /// Each part of a range that has memory, joined where memory goes on (`ForEachMappedDeviceRun`), and whether all of the
    /// range is mapped or sparse.
    #[must_use]
    pub fn runs(&self, at: GPUVAddr, size: usize) -> (Vec<(DAddr, Range<usize>)>, bool) {
        let size = size as u64;
        let mut runs: Vec<(DAddr, Range<usize>)> = Vec::new();
        let (mut done, mut is_mapped) = (0, true);
        while done < size {
            let left = match self.find(at.wrapping_add(done)) {
                Some((Some(place), left, _)) => {
                    let end = done + left.min(size - done);
                    match runs.last_mut() {
                        Some((start, part))
                            if part.end as u64 == done && *start + part.len() as u64 == place =>
                        {
                            part.end = end as usize;
                        }
                        _ => runs.push((place, done as usize..end as usize)),
                    }
                    left
                }
                Some((None, left, _)) => left,
                None => {
                    is_mapped = false;
                    // A sparse range can come first after it, which `gap` goes over.
                    PAGE_SIZE - at.wrapping_add(done) % PAGE_SIZE
                }
            };
            done += left.min(size - done);
        }
        (runs, is_mapped)
    }

    /// `GetSubmappedDeviceRange`: the places of a range, as far as it lies in the address space.
    #[must_use]
    pub fn get_submapped_device_range(&self, at: GPUVAddr, size: usize) -> Vec<(DAddr, usize)> {
        let size = size.min(ADDRESS_SPACE_SIZE.saturating_sub(at) as usize);
        let (runs, _) = self.runs(at, size);
        runs.into_iter().map(|(place, part)| (place, part.len())).collect()
    }

    /// `GetSubmappedRange`: the parts of a range that have memory, by their graphics addresses. One ends where memory does
    /// not go on, too.
    #[must_use]
    pub fn get_submapped_range(&self, at: GPUVAddr, size: usize) -> Vec<(GPUVAddr, usize)> {
        let size = size.min(ADDRESS_SPACE_SIZE.saturating_sub(at) as usize);
        let (runs, _) = self.runs(at, size);
        runs.into_iter().map(|(_, part)| (at + part.start as u64, part.len())).collect()
    }

    /// `MaxContinuousRange`: how much of a range goes on in memory from its start.
    #[must_use]
    pub fn max_continuous_range(&self, at: GPUVAddr, size: usize) -> usize {
        if !Self::is_range(at, size) {
            return 0;
        }
        let (runs, _) = self.runs(at, size);
        runs.first().filter(|(_, part)| part.start == 0).map_or(0, |(_, part)| part.len())
    }

    /// `IsContinuousRange`.
    #[must_use]
    pub fn is_continuous_range(&self, at: GPUVAddr, size: usize) -> bool {
        Self::is_range(at, size) && self.max_continuous_range(at, size) == size
    }

    /// `IsFullyMappedRange`. A sparse range is not mapped, as with Lichii's big pages.
    #[must_use]
    pub fn is_fully_mapped_range(&self, at: GPUVAddr, size: usize) -> bool {
        Self::is_range(at, size)
            && self.runs(at, size).0.iter().map(|(_, part)| part.len()).sum::<usize>() == size
    }

    /// `GetMemoryLayoutSize`: how far the same page kind goes on.
    #[must_use]
    pub fn get_memory_layout_size(&self, at: GPUVAddr) -> usize {
        let Some((Some(_), mut size, kind)) = self.find(at) else { return 0 };
        while let Some((Some(_), left, next)) = self.find(at + size)
            && next == kind
        {
            size += left;
        }
        size as usize
    }

    /// `GetPageKind`.
    #[must_use]
    pub fn get_page_kind(&self, at: GPUVAddr) -> u8 {
        self.space.and_then(|space| space.find(GpuVa(at))).map_or(PITCH, |found| found.kind)
    }

    /// `ReadBlockUnsafe`: memory as it is. What is not mapped or is sparse gives zero. `false` when a part is not mapped.
    pub fn read_block_unsafe(&self, at: GPUVAddr, out: &mut [u8]) -> bool {
        let Some(space) = self.space else {
            out.fill(0);
            return false;
        };
        self.memory.read(space, GpuVa(at), out)
    }

    /// `ReadWordsUnsafe`, but for the values of syncpoints.
    #[must_use]
    pub fn read_words_unsafe(&self, at: GPUVAddr, count: usize) -> Vec<u32> {
        let mut bytes = vec![0; count * 4];
        self.read_block_unsafe(at, &mut bytes);
        bytes.as_chunks::<4>().0.iter().map(|word| u32::from_le_bytes(*word)).collect()
    }

    /// `Read<u32>`.
    #[must_use]
    pub fn read_u32(&self, at: GPUVAddr) -> u32 {
        let mut bytes = [0; 4];
        self.read_block_unsafe(at, &mut bytes);
        u32::from_le_bytes(bytes)
    }

    /// `WriteBlockUnsafe`: the renderer's caches are not told. `false` when a part is not mapped.
    pub fn write_block_unsafe(&self, at: GPUVAddr, data: &[u8]) -> bool {
        self.back_sparse_write(at, data);
        self.copy_in(at, data)
    }

    /// `Nx2BackSparseWrite`: gives the pages of sparse regions that the write lands on their memory first (otherwise it is
    /// dropped). It gets the whole write, before that is split into parts.
    fn back_sparse_write(&self, at: GPUVAddr, data: &[u8]) {
        self.memory.sparse_regions.back_sparse_write(at, data);
    }

    /// The copy of `WriteBlockImpl`.
    fn copy_in(&self, at: GPUVAddr, data: &[u8]) -> bool {
        let (runs, is_mapped) = self.runs(at, data.len());
        let device = self.memory.device_memory();
        for (place, part) in runs {
            device.write_block_unsafe(place, &data[part]);
        }
        is_mapped
    }
}

/// The part of `MemoryManager` that calls the rasterizer.
impl Context<'_> {
    /// The channel's address space.
    pub(crate) fn gpu_memory(&self) -> MemoryManager<'_> {
        let Self { shared, channel } = self;
        MemoryManager { space: shared.spaces.get(&channel.space), memory: &shared.memory }
    }

    pub(crate) fn runs(&self, at: GPUVAddr, size: usize) -> Vec<(DAddr, Range<usize>)> {
        self.gpu_memory().runs(at, size).0
    }

    /// `FlushRegion`.
    pub(crate) fn flush_region(&mut self, at: GPUVAddr, size: usize, which: CacheType) {
        for (place, part) in self.runs(at, size) {
            self.shared.renderer.flush_region(place, part.len() as u64, which);
        }
    }

    /// `InvalidateRegion`.
    pub(crate) fn invalidate_region(&mut self, at: GPUVAddr, size: usize, which: CacheType) {
        for (place, part) in self.runs(at, size) {
            self.shared.renderer.invalidate_region(place, part.len() as u64, which);
        }
    }

    /// `IsMemoryDirty`.
    pub(crate) fn is_memory_dirty(&mut self, at: GPUVAddr, size: usize, which: CacheType) -> bool {
        self.runs(at, size).into_iter().any(|(place, part)| {
            self.shared.renderer.must_flush_region(place, part.len() as u64, which)
        })
    }

    /// `QueryDma::FlushPending`: the reports that are still to be written to a range come into it.
    pub(crate) fn flush_pending_queries(&mut self, source: GPUVAddr, size: usize) {
        let end = source + size as u64;
        let mut begin = source;
        while begin < end {
            let page_end = ((begin & !(PAGE_SIZE - 1)) + PAGE_SIZE).min(end);
            if let Some(device) = self.gpu_memory().gpu_to_cpu_address(begin) {
                self.shared.renderer.flush_query_results(device, page_end - begin);
            }
            begin = page_end;
        }
    }

    /// Memory as it is, with the values of syncpoints where they are. `false` when a part is not mapped.
    pub(crate) fn read_block_unsafe(&self, at: GPUVAddr, out: &mut [u8]) -> bool {
        self.gpu_memory().read_block_unsafe(at, out)
            | self.shared.syncpoint_values(self.channel.space, at, out)
    }

    /// `ReadBlock`: what the renderer has of the range is written back first. `false` when a part is not mapped.
    pub(crate) fn read_block(&mut self, at: GPUVAddr, out: &mut [u8], which: CacheType) -> bool {
        if self.shared.renderer.is_rasterizer() {
            self.flush_region(at, out.len(), which);
            return self.read_block_unsafe(at, out);
        }
        self.shared.read(self.channel.space, at, out)
    }

    /// Words with [`Context::read_block`].
    pub(crate) fn read_words(&mut self, at: GPUVAddr, count: usize) -> Option<Vec<u32>> {
        let mut bytes = vec![0; count * 4];
        self.read_block(at, &mut bytes, CacheType::ALL).then(|| crate::trace::words(&bytes))
    }

    /// `WriteBlock`.
    pub(crate) fn write_block(&mut self, at: GPUVAddr, data: &[u8], order: Order, who: &str) {
        if !self.shared.renderer.is_rasterizer() {
            return self.write_for_others(at, data, order, who);
        }
        self.gpu_memory().back_sparse_write(at, data);
        let which = CacheType::ALL;
        for (place, part) in self.runs(at, data.len()) {
            let size = part.len() as u64;
            self.shared.renderer.finish_read(place, size);
            self.shared.renderer.prepare_region_write(place, size, which);
        }
        self.write_memory(at, data, who);
        // After the copy: the buffer cache may upload the written bytes from guest memory.
        self.invalidate_region(at, data.len(), which);
    }

    /// `WriteBlockUnsafe`.
    pub(crate) fn write_block_unsafe(
        &mut self,
        at: GPUVAddr,
        data: &[u8],
        order: Order,
        who: &str,
    ) {
        if !self.shared.renderer.is_rasterizer() {
            return self.write_for_others(at, data, order, who);
        }
        self.gpu_memory().back_sparse_write(at, data);
        for (place, part) in self.runs(at, data.len()) {
            self.shared.renderer.finish_read(place, part.len() as u64);
        }
        self.write_memory(at, data, who);
    }

    /// `WriteBlockCached`: the caches are told with the next [`Context::flush_caching`].
    pub(crate) fn write_block_cached(
        &mut self,
        at: GPUVAddr,
        data: &[u8],
        order: Order,
        who: &str,
    ) {
        self.write_block_unsafe(at, data, order, who);
        if self.shared.renderer.is_rasterizer() {
            let caching = self.shared.caching.entry(self.channel.space).or_default();
            caching.accumulator.add(at, data.len());
        }
    }

    /// `CopyBlock`.
    pub(crate) fn copy_block(&mut self, to: GPUVAddr, from: GPUVAddr, size: usize, who: &str) {
        let mut data = vec![0; size];
        if !self.read_block(from, &mut data, CacheType::ALL) {
            self.shared.unknown(format!("{who} reads where nothing is mapped"));
        }
        self.write_block(to, &data, Order::Copy, who);
        if self.shared.renderer.is_rasterizer() {
            self.flush_region(to, size, CacheType::ALL);
        }
    }

    /// `FlushCaching`.
    pub(crate) fn flush_caching(&mut self) {
        let Self { shared, channel } = self;
        let Some(caching) = shared.caching.get_mut(&channel.space) else { return };
        let space = shared.spaces.get(&channel.space);
        let writes = caching.flush(MemoryManager { space, memory: &shared.memory });
        if !writes.inner.is_empty() {
            shared.renderer.inner_invalidation(&writes.inner);
        }
        if !writes.inline_data.is_empty() {
            shared.renderer.invalidate_inline_data(&writes.inline_data);
        }
    }

    fn write_memory(&mut self, at: GPUVAddr, data: &[u8], who: &str) {
        if !self.gpu_memory().copy_in(at, data) {
            self.shared.unmapped(at, who);
        }
    }

    fn write_for_others(&mut self, at: GPUVAddr, data: &[u8], order: Order, who: &str) {
        match order {
            Order::List => self.shared.write(self.channel.space, at, data, who),
            Order::Copy => self.shared.write_copy(self.channel.space, at, data, who),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use nx2_mem::PhysicalMemory;
    use nx2_types::PAddr;

    use super::*;

    #[test]
    fn a_submapped_range_ends_where_memory_jumps() {
        let memory = Memory::new(PhysicalMemory::new(0x1_0000));
        let mut space = Space::default();
        space.map(GpuVa(0x1_0000), 0x4000, 0x1000, 6);
        // Behind it in memory, too, with another kind.
        space.map(GpuVa(0x1_1000), 0x5000, 0x1000, 8);
        space.map(GpuVa(0x1_2000), 0x9000, 0x1000, 8);
        space.map(GpuVa(0x1_4000), 0xa000, 0x1000, 8);
        let memory = MemoryManager { space: Some(&space), memory: &memory };
        let ranges = memory.get_submapped_range(0x1_0800, 0x4000);
        assert_eq!(ranges, [(0x1_0800, 0x1800), (0x1_2000, 0x1000), (0x1_4000, 0x800)]);
        let places = memory.get_submapped_device_range(0x1_0800, 0x4000);
        assert_eq!(places, [(0x4800, 0x1800), (0x9000, 0x1000), (0xa000, 0x800)]);
    }

    #[test]
    fn a_write_to_a_region_asks_for_memory_first() {
        let physical = PhysicalMemory::new(0x4_0000);
        let memory = Memory::new(physical.clone());
        let device = memory.ranges.allocate(0x2000).expect("there is room");
        let mut space = Space::default();
        space.map(GpuVa(0x10_0000), device, 0x2000, 0);
        let ranges = memory.ranges.clone();
        memory.sparse_regions.set_sparse_backing(Some(Arc::new(move |at: u64, data: &[u8]| {
            assert_eq!((at, data.len()), (0x10_0ffe, 4), "the whole write");
            ranges.map(device, PAddr(0x5000), 0x1000);
            ranges.map(device + 0x1000, PAddr(0x9000), 0x1000);
        })));
        memory.sparse_regions.add_sparse_span(0x10_0000, 0x2000);
        let manager = MemoryManager { space: Some(&space), memory: &memory };
        // The device address is there before the memory is, and it goes on where memory does not.
        assert_eq!(manager.gpu_to_cpu_address(0x10_0000), Some(device));
        assert!(manager.is_continuous_range(0x10_0000, 0x2000));
        assert!(manager.write_block_unsafe(0x10_0ffe, &[1, 2, 3, 4]));
        assert_eq!(physical.read::<u16>(PAddr(0x5ffe)), 0x0201);
        assert_eq!(physical.read::<u16>(PAddr(0x9000)), 0x0403);
        assert_eq!(manager.read_u32(0x10_0ffe), 0x0403_0201);
    }
}
