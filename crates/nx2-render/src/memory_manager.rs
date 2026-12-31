//! `video_core/memory_manager` (.h,.cpp) (upstream reference) for the caches and the pipelines, over the memory manager of nx2-gpu.
//!
//! SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
//! SPDX-License-Identifier: GPL-3.0-or-later
//! SPDX-License-Identifier: GPL-2.0-or-later
//!
//! The front end has the mappings and changes them. The caches keep the memory manager of a channel, and their threads read
//! through it, so a [`MemoryManager`] has the same mappings once more and follows the front end's with each command.
//! This departs from C++, where all share one page table: each change is done twice. The lock is only taken for what is not in
//! the thread's TLB.
//!
//! nx2-mem gives out no pointer to guest memory: where C++ gives a host pointer or span, a device address (with a size)
//! stands for it, which is read and written through [`MemoryManager::memory`]. The rasterizer that C++ binds to the memory
//! manager is an argument, or is in a [`BoundMemoryManager`]. The writes that tell the caches are the front end's.

use crate::renderer_vulkan::FastHashMap;
use std::cell::Cell;
use std::ops::Deref;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use nx2_gpu::memory_manager::{self as front, Runs};
use nx2_gpu::space::{Memory, Space};
use nx2_gpu::{EngineState, SYNCPOINTS, SparseRegions};
use nx2_types::GpuVa;

use crate::buffer_cache::device_memory_manager::MaxwellDeviceMemoryManager;
use crate::cache_types::{CacheType, DAddr, GPUVAddr};

const ADDRESS_SPACE_BITS: u64 = 40;
const ADDRESS_SPACE_SIZE: u64 = 1 << ADDRESS_SPACE_BITS;

/// `rasterizer->FlushRegion(dev_addr, size, which)`
pub type FlushRegion<'a> = &'a mut dyn FnMut(DAddr, usize, CacheType);

/// `PageTlbEntry`, with a whole run in place of a page: where [begin, end) of an address space leads.
#[derive(Clone, Copy)]
struct TlbEntry {
    /// 0 is none.
    owner_id: u64,
    serial: u64,
    begin: GPUVAddr,
    end: GPUVAddr,
    device: DAddr,
    /// End of the contiguous same-page-kind run starting at `begin`.
    layout_end: GPUVAddr,
    /// Bit 0: `end` is the true discontinuity of device memory (`max_continuous_range` exact).
    /// Bit 1: `layout_end` is the true end of the same-kind run (`get_memory_layout_size` exact).
    flags: u8,
}

const TLB_EXACT_END: u8 = 1;
const TLB_EXACT_LAYOUT_END: u8 = 2;

/// `BigTlbSize`: 4096 direct-mapped 64 KiB slots (224 KiB in L2) to cut BTreeMap fallback misses.
const TLB_SIZE: usize = 4096;
const TLB_FIB_MUL: u64 = 0x9E37_79B9_7F4A_7C15;
const BIG_PAGE_BITS: u32 = 16;
/// How many ranges of the front end are joined to a run at most.
const MAX_JOINED: usize = 32;

thread_local! {
    static TLB: [Cell<TlbEntry>; TLB_SIZE] = const {
        [const {
            Cell::new(TlbEntry {
                owner_id: 0,
                serial: 0,
                begin: 0,
                end: 0,
                device: 0,
                layout_end: 0,
                flags: 0,
            })
        }; TLB_SIZE]
    };
}

/// `BigTlbIndex`
const fn tlb_index(gpu_addr: GPUVAddr) -> usize {
    ((gpu_addr >> BIG_PAGE_BITS).wrapping_mul(TLB_FIB_MUL) >> (64 - TLB_SIZE.trailing_zeros()))
        as usize
}

/// `unique_identifier_generator`: the TLBs know a memory manager by it.
fn next_owner_id() -> u64 {
    static LAST: AtomicU64 = AtomicU64::new(0);
    LAST.fetch_add(1, Ordering::Relaxed) + 1
}

struct Spaces {
    space: Space,
    /// In a recording, `space` leads to addresses of the device, and `memory.device` says where those are in memory.
    memory: Memory,
}

impl Spaces {
    const fn front(&self) -> front::MemoryManager<'_> {
        front::MemoryManager { space: Some(&self.space), memory: &self.memory }
    }
}

pub struct MemoryManager {
    spaces: Mutex<Spaces>,
    memory: Arc<MaxwellDeviceMemoryManager>,
    /// Those of the console, which C++ has once for the process.
    sparse_regions: Arc<SparseRegions>,
    unique_identifier: usize,
    owner_id: u64,
    /// Bumped after each page table change.
    map_serial: AtomicU64,
    /// Bumped only when an existing mapping is unmapped or overwritten.
    remap_serial: AtomicU64,
}

/// `!IsWithinGPUAddressRange(gpu_addr) || size > address_space_size - gpu_addr` is what C++ refuses.
const fn is_within_range(gpu_addr: GPUVAddr, size: usize) -> bool {
    gpu_addr < ADDRESS_SPACE_SIZE && size as u64 <= ADDRESS_SPACE_SIZE - gpu_addr
}

impl MemoryManager {
    /// `unique_identifier` is the front end's number of the address space ([`nx2_gpu::Mappings::space`]), which it gives once.
    #[must_use]
    pub fn new(
        memory: Arc<MaxwellDeviceMemoryManager>,
        sparse_regions: Arc<SparseRegions>,
        unique_identifier: usize,
    ) -> Self {
        Self::with_space(memory, sparse_regions, unique_identifier, Space::default(), None)
    }

    /// An address space that has mappings already, and for a recording the one of its device.
    #[must_use]
    pub fn with_space(
        memory: Arc<MaxwellDeviceMemoryManager>,
        sparse_regions: Arc<SparseRegions>,
        unique_identifier: usize,
        space: Space,
        device: Option<Space>,
    ) -> Self {
        let physical = memory.physical().clone();
        let ranges = memory.ranges().clone();
        let its = Memory { physical, device, ranges, sparse_regions: sparse_regions.clone() };
        let map_serial = AtomicU64::new(its.mapping_changes(&space));
        let remap_serial = AtomicU64::new(its.mapping_remaps(&space));
        let spaces = Mutex::new(Spaces { space, memory: its });
        let owner_id = next_owner_id();
        Self {
            spaces,
            memory,
            sparse_regions,
            unique_identifier,
            owner_id,
            map_serial,
            remap_serial,
        }
    }

    fn lock(&self) -> MutexGuard<'_, Spaces> {
        self.spaces.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Takes over what changed in the front end's mappings. The serial is the front end's, too.
    pub fn follow(&self, front: front::MemoryManager<'_>) {
        let Some(space) = front.space else { return };
        // Other memory behind a sparse region's device addresses is no change of the page table.
        let map_serial = front.memory.mapping_changes(space);
        let remap_serial = front.memory.mapping_remaps(space);
        if map_serial == self.map_serial() {
            return;
        }
        let mut spaces = self.lock();
        spaces.space.follow(space);
        match &front.memory.device {
            Some(device) => spaces.memory.device.get_or_insert_default().follow(device),
            None => spaces.memory.device = None,
        }
        self.remap_serial.store(remap_serial, Ordering::Release);
        self.map_serial.store(map_serial, Ordering::Release);
    }

    /// Changes the mappings where there is no front end to follow, and the serial after it.
    pub fn change(&self, f: impl FnOnce(&mut Space, &mut Option<Space>)) {
        let mut spaces = self.lock();
        let Spaces { space, memory } = &mut *spaces;
        f(space, &mut memory.device);
        self.remap_serial.store(memory.mapping_remaps(space), Ordering::Release);
        self.map_serial.store(memory.mapping_changes(space), Ordering::Release);
    }

    pub fn map(&self, gpu_addr: GPUVAddr, dev_addr: DAddr, size: usize, kind: u8) {
        self.change(|space, _| space.map(GpuVa(gpu_addr), dev_addr, size as u64, kind));
    }

    pub fn map_sparse(&self, gpu_addr: GPUVAddr, size: usize) {
        self.change(|space, _| space.map_sparse(GpuVa(gpu_addr), size as u64));
    }

    pub fn unmap(&self, gpu_addr: GPUVAddr, size: usize) {
        self.change(|space, _| space.unmap(GpuVa(gpu_addr), size as u64));
    }

    #[must_use]
    pub const fn memory(&self) -> &Arc<MaxwellDeviceMemoryManager> {
        &self.memory
    }

    /// Switch 2 lays out block-linear surfaces with the console's GOB swizzle.
    #[must_use]
    pub const fn uses_native_tiling(&self) -> bool {
        true
    }

    #[must_use]
    pub const fn get_id(&self) -> usize {
        self.unique_identifier
    }

    #[must_use]
    pub fn map_serial(&self) -> u64 {
        self.map_serial.load(Ordering::Acquire)
    }

    /// Advances only when an existing mapping is unmapped or overwritten (not on fresh maps into
    /// free GPU VA space).
    #[must_use]
    pub fn remap_serial(&self) -> u64 {
        self.remap_serial.load(Ordering::Acquire)
    }

    /// Changes whenever this address space or the device memory behind it is mapped or unmapped:
    /// a host pointer get_pointer returned is only good while it stays the same.
    #[must_use]
    pub fn host_pointer_serial(&self) -> u64 {
        self.map_serial() + self.memory.translation_generation()
    }

    /// Like [`Self::host_pointer_serial`], but only advances on GPU VA remaps/unmaps or host
    /// translation generation changes, keeping caches warm across fresh GPU VA allocations.
    #[must_use]
    pub fn remap_host_serial(&self) -> u64 {
        self.remap_serial() + self.memory.translation_generation()
    }

    #[must_use]
    pub const fn is_within_gpu_address_range(&self, gpu_addr: GPUVAddr) -> bool {
        gpu_addr < ADDRESS_SPACE_SIZE
    }

    #[must_use]
    pub fn overlaps_syncpoint_shim(&self, address: GPUVAddr, size: usize) -> bool {
        self.lock().space.syncpoints().is_some_and(|shim| {
            address < shim.0 + u64::from(SYNCPOINTS) * 4 && address + size as u64 > shim.0
        })
    }

    #[must_use]
    pub fn gpu_to_cpu_address(&self, gpu_addr: GPUVAddr) -> Option<DAddr> {
        if !self.is_within_gpu_address_range(gpu_addr) {
            return None;
        }
        Some(self.find_run(gpu_addr)?.0)
    }

    /// The device address, and how many bytes go on from there, at least up to where the page kind changes.
    #[inline]
    fn find_run(&self, gpu_addr: GPUVAddr) -> Option<(DAddr, u64)> {
        let entry = self.find_entry(gpu_addr)?;
        Some((entry.device + (gpu_addr - entry.begin), entry.end - gpu_addr))
    }

    /// Returns `(gpu_begin, gpu_end, dev_begin)` for the contiguous mapped range containing
    /// `gpu_addr`, or `None` if unmapped / out of range.
    #[inline]
    #[must_use]
    pub fn find_gpu_range(&self, gpu_addr: GPUVAddr) -> Option<(GPUVAddr, GPUVAddr, DAddr)> {
        if !self.is_within_gpu_address_range(gpu_addr) {
            return None;
        }
        let entry = self.find_entry(gpu_addr)?;
        Some((entry.begin, entry.end, entry.device))
    }

    #[inline]
    fn find_entry(&self, gpu_addr: GPUVAddr) -> Option<TlbEntry> {
        let serial = self.map_serial();
        let entry = TLB.with(|tlb| tlb[tlb_index(gpu_addr)].get());
        if entry.owner_id == self.owner_id
            && entry.serial == serial
            && (entry.begin..entry.end).contains(&gpu_addr)
        {
            if entry.device == u64::MAX {
                return None;
            }
            return Some(entry);
        }
        self.find_new_run(gpu_addr)
    }

    #[cold]
    fn find_new_run(&self, gpu_addr: GPUVAddr) -> Option<TlbEntry> {
        let spaces = self.lock();
        // The serial changes with the lock held only.
        let serial = self.map_serial();
        let front = spaces.front();
        let page_base = gpu_addr & !0xfff;
        let Some((Some(device), left0, kind0)) = front.find_span(page_base) else {
            let unmapped_end = page_base.saturating_add(0x1000);
            let entry = TlbEntry {
                owner_id: self.owner_id,
                serial,
                begin: page_base,
                end: unmapped_end,
                device: u64::MAX,
                layout_end: page_base,
                flags: TLB_EXACT_END | TLB_EXACT_LAYOUT_END,
            };
            TLB.with(|tlb| tlb[tlb_index(gpu_addr)].set(entry));
            return None;
        };
        let mut size = left0;
        let mut layout_size = left0;
        let mut same_kind = true;
        let mut flags = 0u8;
        for _ in 0..MAX_JOINED {
            match front.find_span(page_base + size) {
                Some((Some(next), next_left, next_kind)) => {
                    if next == device + size {
                        size += next_left;
                        if same_kind {
                            if next_kind == kind0 {
                                layout_size = size;
                            } else {
                                same_kind = false;
                                flags |= TLB_EXACT_LAYOUT_END;
                            }
                        }
                    } else {
                        flags |= TLB_EXACT_END;
                        if same_kind && next_kind != kind0 {
                            flags |= TLB_EXACT_LAYOUT_END;
                        }
                        break;
                    }
                }
                _ => {
                    flags |= TLB_EXACT_END;
                    if same_kind {
                        flags |= TLB_EXACT_LAYOUT_END;
                    }
                    break;
                }
            }
        }
        let end = page_base + size;
        if end > gpu_addr {
            let entry = TlbEntry {
                owner_id: self.owner_id,
                serial,
                begin: page_base,
                end,
                device,
                layout_end: page_base + layout_size,
                flags,
            };
            TLB.with(|tlb| tlb[tlb_index(gpu_addr)].set(entry));
            return Some(entry);
        }
        // Fallback when `page_base` mapped fewer bytes than `gpu_addr - page_base` (unaligned test).
        let Some((Some(device), left, _)) = front.find_span(gpu_addr) else { return None };
        let end = gpu_addr + left;
        let entry = TlbEntry {
            owner_id: self.owner_id,
            serial,
            begin: gpu_addr,
            end,
            device,
            layout_end: end,
            flags: 0,
        };
        TLB.with(|tlb| tlb[tlb_index(gpu_addr)].set(entry));
        Some(entry)
    }

    /// `GpuToCpuAddress(addr, size)`: the first page of the range that has memory.
    #[must_use]
    pub fn gpu_to_cpu_address_size(&self, addr: GPUVAddr, size: usize) -> Option<DAddr> {
        if !self.is_within_gpu_address_range(addr) {
            return None;
        }
        self.lock().front().gpu_to_cpu_address_size(addr, size)
    }

    /// Translates `gpu_addr` and returns the contiguous mapped step (up to `max_size`).
    #[must_use]
    pub fn gpu_to_cpu_span(&self, gpu_addr: GPUVAddr, max_size: usize) -> (Option<DAddr>, usize) {
        match self.find_run(gpu_addr) {
            Some((device, left)) => (Some(device), left.min(max_size as u64) as usize),
            None => self.lock().front().gpu_to_cpu_span(gpu_addr, max_size),
        }
    }

    /// `GetPointer`: the device address stands for the host pointer. It holds up to the end of the page.
    #[must_use]
    pub fn get_pointer(&self, gpu_addr: GPUVAddr) -> Option<DAddr> {
        self.gpu_to_cpu_address(gpu_addr)
    }

    /// `GetSpan`: the device address of a range that is mapped by one range of device addresses.
    #[must_use]
    pub fn get_span(&self, src_addr: GPUVAddr, size: usize) -> Option<DAddr> {
        if !self.is_continuous_range(src_addr, size) {
            return None;
        }
        self.gpu_to_cpu_address(src_addr)
    }

    /// `ForEachMappedDeviceRun`: the device address of each run and which bytes of the range it is, taken under the lock so
    /// that copies are done without it. None for a range that runs past the end of the address space.
    fn runs(&self, gpu_addr: GPUVAddr, size: usize) -> Runs {
        if size == 0 || !is_within_range(gpu_addr, size) {
            return Runs::default();
        }
        if let Some((device, left)) = self.find_run(gpu_addr)
            && left >= size as u64
        {
            return Runs::one(device, size);
        }
        self.lock().front().runs(gpu_addr, size).0
    }

    /// `Read<T>`: what is not mapped reads as zero.
    #[must_use]
    pub fn read<const N: usize>(&self, addr: GPUVAddr) -> [u8; N] {
        let mut value = [0; N];
        self.read_block_unsafe(addr, &mut value);
        value
    }

    #[must_use]
    pub fn read_u32(&self, addr: GPUVAddr) -> u32 {
        u32::from_le_bytes(self.read(addr))
    }

    #[must_use]
    pub fn read_u64(&self, addr: GPUVAddr) -> u64 {
        u64::from_le_bytes(self.read(addr))
    }

    /// ReadBlock is a full read operation over virtual GPU Memory. It flushes host GPU memory.
    pub fn read_block(
        &self,
        rasterizer: FlushRegion<'_>,
        gpu_src_addr: GPUVAddr,
        dest_buffer: &mut [u8],
        which: CacheType,
    ) {
        self.flush_region(rasterizer, gpu_src_addr, dest_buffer.len(), which);
        self.read_block_unsafe(gpu_src_addr, dest_buffer);
    }

    /// ReadBlockUnsafe does no flushing: for memory which is sure to never be represented in the host GPU, or memory
    /// managed by a cache manager. The values of syncpoints are not in it: the front end has them.
    pub fn read_block_unsafe(&self, gpu_src_addr: GPUVAddr, dest_buffer: &mut [u8]) {
        let mut done = 0;
        for (dev_addr, part) in self.runs(gpu_src_addr, dest_buffer.len()) {
            dest_buffer[done..part.start].fill(0);
            done = part.end;
            self.memory.read_block_unsafe(dev_addr, &mut dest_buffer[part]);
        }
        dest_buffer[done..].fill(0);
    }

    pub fn write_block_unsafe(&self, gpu_dest_addr: GPUVAddr, src_buffer: &[u8]) {
        self.sparse_regions.back_sparse_write(gpu_dest_addr, src_buffer);
        for (dev_addr, part) in self.runs(gpu_dest_addr, src_buffer.len()) {
            self.memory.write_block_unsafe(dev_addr, &src_buffer[part]);
        }
    }

    pub fn flush_region(
        &self,
        rasterizer: FlushRegion<'_>,
        gpu_addr: GPUVAddr,
        size: usize,
        which: CacheType,
    ) {
        for (dev_addr, part) in self.runs(gpu_addr, size) {
            rasterizer(dev_addr, part.len(), which);
        }
    }

    /// Checks if a gpu region is mapped by a single range of device addresses.
    #[must_use]
    pub fn is_continuous_range(&self, gpu_addr: GPUVAddr, size: usize) -> bool {
        is_within_range(gpu_addr, size)
            && (self.find_run(gpu_addr).is_some_and(|(_, left)| left >= size as u64)
                || self.lock().front().is_continuous_range(gpu_addr, size))
    }

    /// Checks if a gpu region is mapped entirely.
    #[must_use]
    pub fn is_fully_mapped_range(&self, gpu_addr: GPUVAddr, size: usize) -> bool {
        is_within_range(gpu_addr, size)
            && (self.find_run(gpu_addr).is_some_and(|(_, left)| left >= size as u64)
                || self.lock().front().is_fully_mapped_range(gpu_addr, size))
    }

    #[must_use]
    pub fn max_continuous_range(&self, gpu_addr: GPUVAddr, size: usize) -> usize {
        if !is_within_range(gpu_addr, size) {
            return 0;
        }
        if let Some(entry) = self.find_entry(gpu_addr) {
            let left = entry.end - gpu_addr;
            if left >= size as u64 {
                return size;
            }
            if (entry.flags & TLB_EXACT_END) != 0 {
                return left as usize;
            }
        } else {
            return 0;
        }
        self.lock().front().max_continuous_range(gpu_addr, size)
    }

    /// `GetMemoryLayoutSize`: C++ takes a largest size, too, and does not use it.
    #[must_use]
    pub fn get_memory_layout_size(&self, gpu_addr: GPUVAddr) -> usize {
        self.lock().front().get_memory_layout_size(gpu_addr)
    }

    /// `GetMemoryLayoutSize` stopped once the same-kind run reaches `cap` bytes, served from the
    /// thread-local run TLB without taking `spaces` when possible.
    #[must_use]
    pub fn get_memory_layout_size_capped(&self, gpu_addr: GPUVAddr, cap: usize) -> usize {
        if !self.is_within_gpu_address_range(gpu_addr) {
            return 0;
        }
        let Some(entry) = self.find_entry(gpu_addr) else {
            return 0;
        };
        if entry.layout_end > gpu_addr {
            let left = entry.layout_end - gpu_addr;
            if left >= cap as u64 || (entry.flags & TLB_EXACT_LAYOUT_END) != 0 {
                return left.min(usize::MAX as u64) as usize;
            }
        }
        self.lock().front().get_memory_layout_size_capped(gpu_addr, cap)
    }

    #[must_use]
    pub fn get_page_kind(&self, gpu_addr: GPUVAddr) -> u8 {
        self.lock().front().get_page_kind(gpu_addr)
    }

    /// Returns a vector with all the subranges of device addresses mapped beneath.
    /// if the region is continuous, a single pair will be returned. If it's unmapped, an empty
    /// vector will be returned;
    #[must_use]
    pub fn get_submapped_range(&self, gpu_addr: GPUVAddr, size: usize) -> Vec<(GPUVAddr, usize)> {
        let runs = self.runs(gpu_addr, size).into_iter();
        runs.map(|(_, part)| (gpu_addr + part.start as u64, part.len())).collect()
    }

    /// The device ranges [gpu_addr, gpu_addr + size) maps to (contiguous pages merged), up to the
    /// end of the address space.
    #[must_use]
    pub fn get_submapped_device_range(
        &self,
        gpu_addr: GPUVAddr,
        size: usize,
    ) -> Vec<(DAddr, usize)> {
        let size = (size as u64).min(ADDRESS_SPACE_SIZE.saturating_sub(gpu_addr)) as usize;
        let runs = self.runs(gpu_addr, size).into_iter();
        runs.map(|(dev_addr, part)| (dev_addr, part.len())).collect()
    }

    /// Whether [gpu_addr, gpu_addr + size) maps only to unbacked-zero device pages or unmapped
    /// GMMU gaps (so reading the whole range is guaranteed to yield all zeros without faulting).
    #[must_use]
    pub fn is_range_unbacked_zero(&self, gpu_addr: GPUVAddr, size: usize) -> bool {
        if size == 0 {
            return true;
        }
        if self.overlaps_syncpoint_shim(gpu_addr, size) || !is_within_range(gpu_addr, size) {
            return false;
        }
        self.get_submapped_device_range(gpu_addr, size)
            .iter()
            .all(|&(dev_addr, dev_size)| self.memory.is_range_unbacked_zero(dev_addr, dev_size))
    }

    /// Appends the device ranges backing [gpu_addr, gpu_addr + size) without copying. Unmapped GMMU gaps are skipped;
    /// returns false if the range overlaps the syncpoint shim or is out of bounds.
    #[must_use]
    pub fn collect_readable_host_spans(
        &self,
        gpu_addr: GPUVAddr,
        size: usize,
        out: &mut Vec<(DAddr, usize)>,
    ) -> bool {
        if size == 0 {
            return true;
        }
        if self.overlaps_syncpoint_shim(gpu_addr, size) || !is_within_range(gpu_addr, size) {
            return false;
        }
        out.extend(self.get_submapped_device_range(gpu_addr, size));
        true
    }
}

/// A memory manager with the rasterizer that `BindRasterizer` gave it, for as long as a lookup of a pipeline takes: the
/// shader environments keep a pointer to it, and their reads flush.
pub struct BoundMemoryManager<'a> {
    pub memory: &'a MemoryManager,
    pub rasterizer: FlushRegion<'a>,
}

impl Deref for BoundMemoryManager<'_> {
    type Target = MemoryManager;
    fn deref(&self) -> &MemoryManager {
        self.memory
    }
}

impl BoundMemoryManager<'_> {
    /// `ReadBlock` for all caches.
    pub fn read_block(&mut self, gpu_src_addr: GPUVAddr, dest_buffer: &mut [u8]) {
        self.memory.read_block(&mut *self.rasterizer, gpu_src_addr, dest_buffer, CacheType::ALL);
    }

    /// `FlushRegion` for all caches.
    pub fn flush_region(&mut self, gpu_addr: GPUVAddr, size: usize) {
        self.memory.flush_region(&mut *self.rasterizer, gpu_addr, size, CacheType::ALL);
    }
}

/// The memory managers by the front end's numbers of the address spaces. nvdrv owns them in C++.
pub struct MemoryManagers {
    memory: Arc<MaxwellDeviceMemoryManager>,
    sparse_regions: Arc<SparseRegions>,
    managers: FastHashMap<u32, Arc<MemoryManager>>,
    last: Option<(u32, Arc<MemoryManager>)>,
}

impl MemoryManagers {
    #[must_use]
    pub fn new(
        memory: Arc<MaxwellDeviceMemoryManager>,
        sparse_regions: Arc<SparseRegions>,
    ) -> Self {
        Self { memory, sparse_regions, managers: FastHashMap::default(), last: None }
    }

    /// That of a command's channel, with the mappings that hold for the command.
    pub fn get(&mut self, state: &dyn EngineState) -> Arc<MemoryManager> {
        Arc::clone(self.get_ref(state))
    }

    /// Borrowed fast path of [`Self::get`] avoiding atomic `Arc::clone`/`Arc::drop` on every draw,
    /// query report, and constant-buffer bind.
    #[inline]
    pub fn get_ref(&mut self, state: &dyn EngineState) -> &Arc<MemoryManager> {
        let space = state.mappings().space;
        if !self.last.as_ref().is_some_and(|(last_space, _)| *last_space == space) {
            let manager = self.managers.entry(space).or_insert_with(|| {
                let (memory, regions) = (self.memory.clone(), self.sparse_regions.clone());
                Arc::new(MemoryManager::new(memory, regions, space as usize))
            });
            self.last = Some((space, Arc::clone(manager)));
        }
        let manager = &self.last.as_ref().expect("populated above").1;
        if let Some(front) = state.memory_manager() {
            manager.follow(front);
        }
        manager
    }

    /// Takes over the mappings of address space `space`, which needs not be that of the bound channel: the old ones in
    /// `ModifyGPUMemory`, which comes before a change, and the new ones in [`nx2_gpu::Renderer::mappings_changed`].
    pub fn follow(&self, space: u32, front: front::MemoryManager<'_>) {
        if let Some((last_space, ref manager)) = self.last
            && last_space == space
        {
            manager.follow(front);
            return;
        }
        if let Some(manager) = self.managers.get(&space) {
            manager.follow(front);
        }
    }

    /// nvdrv closes the address space.
    pub fn close(&mut self, space: u32) {
        if self.last.as_ref().is_some_and(|(last_space, _)| *last_space == space) {
            self.last = None;
        }
        self.managers.remove(&space);
    }
}

#[cfg(test)]
mod tests {
    use nx2_gpu::device_ranges::DeviceRanges;
    use nx2_mem::PhysicalMemory;

    use super::*;

    fn managers() -> [MemoryManager; 2] {
        let physical = PhysicalMemory::new(0x100_0000);
        let ranges = Arc::new(DeviceRanges::new(physical.size()));
        let memory = Arc::new(MaxwellDeviceMemoryManager::new(physical, ranges));
        [(); 2].map(|()| MemoryManager::new(memory.clone(), Arc::default(), 1))
    }

    #[test]
    fn a_thread_forgets_a_run_when_the_mappings_change() {
        let [memory, other] = managers();
        let at = 0x4_0000_0000;
        memory.map(at, 0x10_0000, 0x2_0000, 0);
        // It goes on in memory with another page kind, and then elsewhere.
        memory.map(at + 0x2_0000, 0x12_0000, 0x1_0000, 6);
        memory.map(at + 0x3_0000, 0x50_0000, 0x1_0000, 6);
        assert_eq!(memory.gpu_to_cpu_address(at + 0x1_8000), Some(0x11_8000));
        assert_eq!(memory.gpu_to_cpu_span(at + 0x1_8000, 0x10_0000), (Some(0x11_8000), 0x1_8000));
        // A place before the one that was asked for first.
        assert_eq!(memory.gpu_to_cpu_address(at + 0x1_0010), Some(0x11_0010));
        assert!(memory.is_continuous_range(at, 0x3_0000));
        assert_eq!(memory.max_continuous_range(at, 0x4_0000), 0x3_0000);
        let places = [(0x11_0000, 0x2_0000), (0x50_0000, 0x1_0000)];
        assert_eq!(memory.get_submapped_device_range(at + 0x1_0000, 0x3_0000), places);
        // Another address space with the same number of changes.
        (0..3).for_each(|n| other.map(at, n * 0x1_0000, 0x4_0000, 0));
        assert_eq!(memory.map_serial(), other.map_serial());
        assert_eq!(other.gpu_to_cpu_address(at), Some(0x2_0000));
        assert_eq!(memory.gpu_to_cpu_address(at), Some(0x10_0000));
        memory.unmap(at, 0x2_0000);
        assert_eq!(memory.gpu_to_cpu_address(at + 0x1_0010), None);
        assert_eq!(memory.gpu_to_cpu_address(at + 0x2_0010), Some(0x12_0010));
    }

    #[test]
    fn every_way_to_ask_agrees_with_the_mappings() {
        let [memory, _] = managers();
        let mut state = 0x1234_5678_u64;
        let mut random = move |below: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state % below
        };
        const PAGES: u64 = 256;
        let at = 0x8_0000_0000;
        let mut model = [None; PAGES as usize];
        for _ in 0..3000 {
            let (first, count) = (random(PAGES), 1 + random(40));
            let count = count.min(PAGES - first);
            let target = random(8) * 0x4_0000 + first * 0x1000;
            let is_mapped = random(4) != 0;
            if is_mapped {
                memory.map(at + first * 0x1000, target, count as usize * 0x1000, random(2) as u8);
            } else {
                memory.unmap(at + first * 0x1000, count as usize * 0x1000);
            }
            for page in 0..count {
                model[(first + page) as usize] = is_mapped.then_some(target + page * 0x1000);
            }
            for _ in 0..8 {
                let start = random(PAGES * 0x1000 - 1);
                let size = 1 + random((PAGES * 0x1000 - start).min(0x3_0000));
                let mut runs: Vec<(u64, usize)> = Vec::new();
                let mut before = false;
                for byte in std::iter::once(start)
                    .chain((start / 0x1000 + 1..PAGES).map(|page| page * 0x1000))
                {
                    if byte >= start + size {
                        break;
                    }
                    let left = (0x1000 - byte % 0x1000).min(start + size - byte);
                    let place = model[(byte / 0x1000) as usize].map(|place| place + byte % 0x1000);
                    if let Some(place) = place {
                        match runs.last_mut() {
                            Some((run, size)) if before && *run + *size as u64 == place => {
                                *size += left as usize
                            }
                            _ => runs.push((place, left as usize)),
                        }
                    }
                    before = place.is_some();
                }
                let first = model[(start / 0x1000) as usize].map(|place| place + start % 0x1000);
                assert_eq!(memory.gpu_to_cpu_address(at + start), first);
                assert_eq!(memory.get_submapped_device_range(at + start, size as usize), runs);
                let most = first.map_or(0, |_| runs[0].1);
                assert_eq!(memory.max_continuous_range(at + start, size as usize), most);
                let is_all = most == size as usize;
                assert_eq!(memory.is_continuous_range(at + start, size as usize), is_all);
                let mapped: usize = runs.iter().map(|(_, size)| size).sum();
                assert_eq!(
                    memory.is_fully_mapped_range(at + start, size as usize),
                    mapped == size as usize
                );
            }
        }
    }

    #[test]
    fn remap_serial_stays_stable_on_fresh_maps_and_advances_on_overwrite_or_unmap() {
        let [memory, _] = managers();
        let initial = memory.remap_serial();
        memory.map(0x10_0000, 0x1000, 0x4000, 0);
        memory.map(0x20_0000, 0x8000, 0x4000, 0);
        assert_eq!(memory.remap_serial(), initial);
        assert!(memory.map_serial() > initial);
        // Overwriting an existing mapped region advances remap_serial.
        memory.map(0x10_1000, 0x1_0000, 0x2000, 0);
        let after_overwrite = memory.remap_serial();
        assert!(after_overwrite > initial);
        // Unmapping advances remap_serial.
        memory.unmap(0x20_0000, 0x1000);
        assert!(memory.remap_serial() > after_overwrite);
    }
}
