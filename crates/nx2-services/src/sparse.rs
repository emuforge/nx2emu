//! `core/hle/service/nx2_gsv.h` (upstream reference), the memory of regions (`INx2GpuSession`): which blocks of a region have been
//! written, and memory for those that the graphics processor writes before the game maps tiles there.
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
//
// The reference thread that keeps memory ready (`FillReserve`, nx2_gsv.h:1291-1315, with `TakeBacking`, `BackDeferredBlocks` and
// `KeepSparseWrites`) is not here: it is there because the reference allocation waits for the kernel, which the graphics
// processor's thread must not. The system's memory has a lock of its own here, so a block takes its memory at once. What is
// written to a block while there is no memory is lost, where the upstream reference keeps it; the next write asks again.
//
// Also left out: regions that are backed whole (NX2EMU_SPARSE_LAZY=0 and NX2EMU_GPU_ONLY_LAZY=0), what is there for
// single titles (nx2_gsv.h:1129-1142), the statistics (`tile_pages`, 1626-1643) and the hints for memory that is
// not used (1746-1791). `ApplyGpuOnlyRequest`, which gets all but the maps of `is_whole_map` and what follows them, leaves out
// every map (1465-1470), and what it keeps of tiles there (1471-1510, `RegionSharing`, `OwnBackingOf`, `DropGpuOnlyTiles`,
// 1517-1580) has nothing to do.

use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::{Arc, Mutex};

use nx2_gpu::sparse_regions::SPARSE_TILE_SIZE;
use nx2_gpu::{DeviceRanges, GpuPort, SpaceId, SparseRegions};
use nx2_kernel::ipc::SystemMemory;
use nx2_types::PAddr;

use crate::framework::Journal;
use crate::saves::lock;

const SPARSE_BLOCK_SIZE: u64 = 4 << 20;

/// Memory of a block (`GpuOnlyRegion`). It goes back when this is dropped.
pub(crate) struct Backing {
    pieces: Vec<(PAddr, u64)>,
    memory: Arc<dyn SystemMemory>,
}

impl Drop for Backing {
    fn drop(&mut self) {
        self.memory.give_back(&self.pieces);
    }
}

impl Backing {
    /// Puts the memory behind the device addresses of the block.
    fn map(&self, ranges: &DeviceRanges, mut device: u64) {
        for &(memory, size) in &self.pieces {
            ranges.map(device, memory, size);
            device += size;
        }
    }
}

enum Block {
    /// `BlockEmpty`
    Empty,
    /// `BlockBacked`
    Backed(Backing),
    /// `BlockWritten`: written in a region the game maps tiles into.
    Written,
}

/// Who a region gets its memory from, and who hears that there is none.
pub(crate) struct Source {
    pub memory: Arc<dyn SystemMemory>,
    pub journal: Journal,
}

/// What a request of 216 asks for (`SparseMapRequest`), but for its range.
#[derive(Clone, Copy)]
pub(crate) struct TileRequest {
    pub memory: u32,
    pub offset: u64,
    pub no_write: bool,
    pub cacheable: bool,
    /// Wanted: the compressible kind if there is one.
    pub kind: u8,
    /// The incompressible kind.
    pub fallback_kind: u8,
}

struct SparseRegion {
    space: SpaceId,
    /// It was made without the sparse flag.
    gpu_only: bool,
    size: u64,
    /// The region's range of device addresses (`nx2_sparse_ranges` in nvhost_as_gpu.h). `None` when there was no room.
    device: Option<u64>,
    blocks: Vec<Block>,
    /// The game maps its own memory into it (216): no blocks.
    tiles: bool,
    source: Source,
}

/// What a region gives up when the game maps its first tile.
#[derive(Default)]
pub(crate) struct Released {
    /// The blocks that had memory, as device addresses and sizes.
    pub blocks: Vec<(u64, u64)>,
    pub backings: Vec<Backing>,
}

pub(crate) struct SparseMemory {
    gpu: Arc<dyn GpuPort>,
    regions: Arc<SparseRegions>,
    ranges: Arc<DeviceRanges>,
    /// By graphics address (`m_sparse_regions`). Regions are created and destroyed on the service thread and backed on
    /// the graphics processor's thread.
    sparse_regions: Mutex<BTreeMap<u64, SparseRegion>>,
}

impl Drop for SparseMemory {
    fn drop(&mut self) {
        self.regions.set_sparse_backing(None);
    }
}

impl SparseMemory {
    pub fn new(gpu: Arc<dyn GpuPort>) -> Arc<Self> {
        let (regions, ranges) = (gpu.sparse_regions(), gpu.device_ranges());
        let this = Arc::new(Self { gpu, regions, ranges, sparse_regions: Mutex::default() });
        // The regions live as long as the graphics processor, which this holds.
        let handler = Arc::downgrade(&this);
        this.regions.set_sparse_backing(Some(Arc::new(move |gpu_address: u64, data: &[u8]| {
            if let Some(this) = handler.upgrade() {
                this.back_sparse_write(gpu_address, data);
            }
        })));
        this
    }

    /// The part of `SubCreateGpuOnlyRegion` for a region that gets memory as it is written. The texture cache sees one
    /// without the sparse flag (`gpu_only`) as ordinary memory. Returns the region's range of device addresses, which the
    /// caller maps (`Nx2Sparse`, nvhost_as_gpu.cpp:382-431).
    pub fn create_region(
        &self,
        space: SpaceId,
        range: &Range<u64>,
        gpu_only: bool,
        source: Source,
    ) -> Option<u64> {
        let (start, size) = (range.start, range.end - range.start);
        let blocks = (0..size.div_ceil(SPARSE_BLOCK_SIZE)).map(|_| Block::Empty).collect();
        let device = self.ranges.allocate(size);
        if device.is_none() {
            let what = "graphics processor session 214: no device addresses are left for a region";
            source.journal.once(format!("{what} at {start:#x}: it reads as zero"));
        }
        let region = SparseRegion { space, gpu_only, size, device, blocks, tiles: false, source };
        let old = lock(&self.sparse_regions).insert(start, region);
        if let Some(old) = old {
            self.regions.sparse_region_destroyed(start);
            self.release(old);
        }
        if !gpu_only {
            self.regions.sparse_region_created(start, size, SPARSE_BLOCK_SIZE);
        }
        self.regions.add_sparse_span(start, size);
        device
    }

    /// `DestroyRegion`, behind the unmap of the range.
    pub fn destroy_region(&self, start: u64) {
        let region = lock(&self.sparse_regions).remove(&start);
        if let Some(region) = region {
            self.regions.sparse_region_destroyed(start);
            self.release(region);
        }
    }

    /// All regions of a space that goes away.
    pub fn destroy_space(&self, space: SpaceId) {
        let regions = lock(&self.sparse_regions);
        let its = regions.iter().filter(|(_, region)| region.space == space);
        let starts: Vec<_> = its.map(|(start, _)| *start).collect();
        drop(regions);
        starts.into_iter().for_each(|start| self.destroy_region(start));
    }

    /// The range of device addresses goes before the memory that was behind it.
    fn release(&self, region: SparseRegion) {
        if let Some(device) = region.device {
            self.gpu.release_range(region.space, device, region.size);
        }
        let backings = region.blocks.into_iter().filter_map(|block| match block {
            Block::Backed(backing) => Some(backing),
            Block::Empty | Block::Written => None,
        });
        self.free_backings(region.space, backings.collect());
    }

    /// `m_released_regions` and `FreeBackings`: the memory goes back when no work that was handed in before can use it.
    pub fn free_backings(&self, space: SpaceId, backings: Vec<Backing>) {
        if !backings.is_empty() {
            self.gpu.after(space, Box::new(move || drop(backings)));
        }
    }

    /// Whether a region without the sparse flag has the game's memory already (`publish`), after a map of
    /// [`SparseMemory::is_whole_map`]. It then takes all that comes, and what was drawn there goes to that memory first.
    pub fn is_published(&self, space: SpaceId, range: &Range<u64>) -> bool {
        let mut regions = lock(&self.sparse_regions);
        region_with(&mut regions, space, range)
            .is_some_and(|(_, region)| region.gpu_only && region.tiles)
    }

    /// nx2_gsv.h:1342-1351: a map over all of a region without the sparse flag, which has one block and no memory yet. It is
    /// cacheable, can be written, and wants a compressible kind. Such a region gets the game's memory.
    ///
    /// This is a guess. the upstream reference does it for one title only, and here it is done wherever a request has this shape.
    pub fn is_whole_map(&self, space: SpaceId, range: &Range<u64>, request: &TileRequest) -> bool {
        let size = range.end - range.start;
        let mut regions = lock(&self.sparse_regions);
        let Some((_, region)) = region_with(&mut regions, space, range) else { return false };
        region.gpu_only
            && !request.no_write
            && request.cacheable
            && request.kind != request.fallback_kind
            && size == region.size
            && size.is_multiple_of(SPARSE_TILE_SIZE)
            && matches!(region.blocks[..], [Block::Empty])
    }

    /// Says that a map into a region without the sparse flag is left out, once for each shape of a request.
    pub fn say_left_out(&self, space: SpaceId, range: &Range<u64>, request: &TileRequest) {
        let mut regions = lock(&self.sparse_regions);
        let Some((_, region)) = region_with(&mut regions, space, range) else { return };
        let TileRequest { no_write, cacheable, kind, fallback_kind, .. } = *request;
        region.source.journal.once(format!(
            "graphics processor session 216: a map into a region without flag 0x200 is left out: size {:#x}, kind {kind:#x}, \
             fallback kind {fallback_kind:#x}, no write {}, cacheable {}",
            range.end - range.start,
            u8::from(no_write),
            u8::from(cacheable),
        ));
    }

    /// The part of `ApplySparseMapRequest` for a map, before the tile is mapped. The caller takes the memory of the released
    /// blocks from behind their device addresses, and then frees it.
    pub fn map_tiles(&self, space: SpaceId, range: &Range<u64>) -> Released {
        let mut released = Released::default();
        let mut regions = lock(&self.sparse_regions);
        let Some((start, region)) = region_with(&mut regions, space, range) else {
            return released;
        };
        if !region.tiles {
            region.start_tiles(&mut released);
        }
        // The game's memory already holds what the tile shows: the
        // blocks count as written, so the texture cache gives the images over them memory and
        // loads them.
        let first_block = (range.start - start) / SPARSE_BLOCK_SIZE;
        let last_block = (range.end - 1 - start) / SPARSE_BLOCK_SIZE;
        for block in first_block..=last_block {
            if matches!(region.blocks[block as usize], Block::Empty) {
                region.blocks[block as usize] = Block::Written;
            }
            self.regions.sparse_block_written(start, block);
        }
        let size = range.end - range.start;
        self.regions.sparse_tiles_mapped(start, range.start - start, size, true);
        released
    }

    /// The same for an unmap.
    pub fn unmap_tiles(&self, space: SpaceId, range: &Range<u64>) {
        let mut regions = lock(&self.sparse_regions);
        if let Some((start, _)) = region_with(&mut regions, space, range) {
            let size = range.end - range.start;
            self.regions.sparse_tiles_mapped(start, range.start - start, size, false);
        }
    }

    /// `BackSparseWrite`. Runs before a write of the graphics processor that may land in a region
    /// (usually on its thread): the blocks the write touches get memory, cleared, behind the
    /// region's device pages. The mapping of the space stays as it is, so the images over the region keep
    /// their storage and only see the write.
    fn back_sparse_write(&self, gpu_address: u64, data: &[u8]) {
        let end = gpu_address.saturating_add(data.len() as u64);
        let mut regions = lock(&self.sparse_regions);
        let before = regions.range(..=gpu_address).next_back();
        let from = before.map_or(gpu_address, |(start, _)| *start);
        for (&start, region) in regions.range_mut(from..end) {
            if start + region.size <= gpu_address {
                continue;
            }
            let first = (gpu_address.max(start) - start) / SPARSE_BLOCK_SIZE;
            let last = (end.min(start + region.size) - 1 - start) / SPARSE_BLOCK_SIZE;
            for block in first..=last {
                if !matches!(region.blocks[block as usize], Block::Empty) {
                    continue;
                }
                if region.tiles {
                    // The write lands in the game's own memory (a tile it mapped) or nowhere;
                    // the texture cache only learns that the block has contents now.
                    region.blocks[block as usize] = Block::Written;
                    self.regions.sparse_block_written(start, block);
                    continue;
                }
                // Zeros over a block nobody wrote change nothing: it reads zero without
                // memory.
                let block_begin = start + block * SPARSE_BLOCK_SIZE;
                let write_begin = gpu_address.max(block_begin);
                let write_end = end.min(block_begin + SPARSE_BLOCK_SIZE).min(start + region.size);
                let written = &data[(write_begin - gpu_address) as usize..]
                    [..(write_end - write_begin) as usize];
                if written.iter().all(|byte| *byte == 0)
                    && !self.regions.sparse_block_is_written(start, block)
                {
                    continue;
                }
                region.back_block(&self.ranges, start, block);
                self.regions.sparse_block_written(start, block);
            }
        }
    }
}

/// The region of a space that has all of a range.
fn region_with<'a>(
    regions: &'a mut BTreeMap<u64, SparseRegion>,
    space: SpaceId,
    range: &Range<u64>,
) -> Option<(u64, &'a mut SparseRegion)> {
    let (&start, region) = regions.range_mut(..=range.start).next_back()?;
    (region.space == space && range.end <= start + region.size).then_some((start, region))
}

impl SparseRegion {
    /// `BackBlock` and `MapBlock`.
    fn back_block(&mut self, ranges: &DeviceRanges, start: u64, block: u64) {
        let Some(device) = self.device else { return };
        let offset = block * SPARSE_BLOCK_SIZE;
        let Source { memory, journal } = &self.source;
        let Some(pieces) = memory.take(SPARSE_BLOCK_SIZE.min(self.size - offset)) else {
            let what =
                "graphics processor session 214: no memory is left for the blocks of a region";
            journal.once(format!("{what} at {start:#x}: what is written there is lost"));
            return;
        };
        let backing = Backing { pieces, memory: memory.clone() };
        backing.map(ranges, device + offset);
        self.blocks[block as usize] = Block::Backed(backing);
    }

    /// `StartTiles`. The game maps tiles into this region itself (216): writes outside its tiles are dropped, as
    /// on the console, so it gets no more blocks, and the blocks it got before (written while no
    /// tile was mapped, which the console would have dropped) go back.
    fn start_tiles(&mut self, released: &mut Released) {
        self.tiles = true;
        // Without a range no block has memory.
        let Some(device) = self.device else { return };
        for (block, state) in (0..).zip(&mut self.blocks) {
            if !matches!(state, Block::Backed(_)) {
                continue;
            }
            let Block::Backed(backing) = std::mem::replace(state, Block::Written) else { continue };
            let offset = block * SPARSE_BLOCK_SIZE;
            released.blocks.push((device + offset, SPARSE_BLOCK_SIZE.min(self.size - offset)));
            released.backings.push(backing);
        }
    }
}
