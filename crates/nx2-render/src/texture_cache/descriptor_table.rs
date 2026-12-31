//! `video_core/texture_cache/descriptor_table.h` (upstream reference).
//!
//! SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
//! SPDX-License-Identifier: GPL-3.0-or-later
//! SPDX-License-Identifier: GPL-2.0-or-later
//!
//! The pages it keeps are device addresses instead of host pointers (see `memory_manager`).

use crate::cache_types::{DEVICE_PAGEBITS, DEVICE_PAGEMASK, DEVICE_PAGESIZE, GPUVAddr};
use crate::common::slot_vector::SlotId;
use crate::memory_manager::MemoryManager;
use crate::textures::texture::{TICEntry, TSCEntry};

const DESCRIPTOR_SIZE: usize = 32;

/// `T` of the table: an entry of 32 bytes, as the guest stores it.
pub trait Descriptor: Copy + Default + PartialEq {
    fn from_raw(raw: [u64; 4]) -> Self;
    fn raw(&self) -> [u64; 4];
}

impl Descriptor for TICEntry {
    fn from_raw(raw: [u64; 4]) -> Self {
        Self { raw }
    }
    fn raw(&self) -> [u64; 4] {
        self.raw
    }
}

impl Descriptor for TSCEntry {
    fn from_raw(raw: [u64; 4]) -> Self {
        Self { raw }
    }
    fn raw(&self) -> [u64; 4] {
        self.raw
    }
}

fn to_bytes<T: Descriptor>(value: &T) -> [u8; DESCRIPTOR_SIZE] {
    let mut bytes = [0; DESCRIPTOR_SIZE];
    for (chunk, word) in bytes.chunks_exact_mut(8).zip(value.raw()) {
        chunk.copy_from_slice(&word.to_le_bytes());
    }
    bytes
}

fn from_bytes<T: Descriptor>(bytes: &[u8; DESCRIPTOR_SIZE]) -> T {
    let mut raw = [0; 4];
    for (word, chunk) in raw.iter_mut().zip(bytes.chunks_exact(8)) {
        *word = u64::from_le_bytes(chunk.try_into().expect("eight bytes"));
    }
    T::from_raw(raw)
}

/// Direct host pointer to a 4 KiB guest page inside `PhysicalMemory`.
#[derive(Clone, Copy, PartialEq, Eq)]
struct HostPagePtr(*const u8);

// SAFETY: `HostPagePtr` points into the immutable host mapping of `PhysicalMemory`, which
// outlives `DescriptorTable` and is never relocated across threads.
unsafe impl Send for HostPagePtr {}

#[derive(Clone, Copy, PartialEq, Eq)]
enum HostPage {
    Unresolved,
    Null,
    At(HostPagePtr),
}

#[derive(Clone, Default)]
pub struct Snapshot<T> {
    pub runs: Vec<(u32, u32)>,
    pub entries: Vec<T>,
    pub valid: bool,
    /// Pre-resolved `(host_ptr, raw_descriptor)` pairs valid while the table's host page cache
    /// stays at `(fast_gpu_addr, fast_memory, fast_host_serial, fast_translation_gen)`.
    fast_entries: Vec<(HostPagePtr, [u64; 4])>,
    fast_gpu_addr: GPUVAddr,
    fast_memory: Option<usize>,
    fast_host_serial: u64,
    fast_translation_gen: u64,
    fast_valid: bool,
}

#[derive(Default)]
pub struct DescriptorTable<T, Id = u32> {
    pub read_descriptors: Vec<u64>,
    pub descriptors: Vec<T>,
    pub bound_ids: Vec<Id>,
    pub current_gpu_addr: GPUVAddr,
    pub current_limit: u32,
    /// read_descriptors is to be cleared before the next read
    pub invalidated: bool,
    /// Bumped by every Invalidate and Refresh: the ids and descriptors read before are only good
    /// while it stays the same.
    pub changes: u64,

    host_pages: Vec<HostPage>,
    base_page: u64,
    cached_memory: Option<usize>,
    cached_host_serial: u64,
    cached_translation_gen: u64,
}

/// `Id{0}`: the null descriptor.
pub trait DescriptorId: Copy + PartialEq {
    const ZERO: Self;
}
impl DescriptorId for u32 {
    const ZERO: Self = 0;
}
impl DescriptorId for SlotId {
    const ZERO: Self = Self::new(0);
}

impl<T: Descriptor, Id: DescriptorId> DescriptorTable<T, Id> {
    pub fn capture_snapshot(&self, indices: &mut [u32], snapshot: &mut Snapshot<T>) {
        if indices.len() > 1 && !indices.is_sorted() {
            indices.sort_unstable();
        }
        snapshot.runs.clear();
        snapshot.entries.clear();
        snapshot.fast_entries.clear();
        snapshot.valid = !self.invalidated;
        snapshot.fast_gpu_addr = self.current_gpu_addr;
        snapshot.fast_memory = self.cached_memory;
        snapshot.fast_host_serial = self.cached_host_serial;
        snapshot.fast_translation_gen = self.cached_translation_gen;
        let mut fast_ok = snapshot.valid && self.cached_memory.is_some();
        let mut previous = None;
        for &index in indices.iter() {
            if previous == Some(index) {
                continue;
            }
            previous = Some(index);
            if !self.contains_index(index) {
                continue;
            }
            if !self.has_read(index) {
                snapshot.valid = false;
                snapshot.fast_valid = false;
                return;
            }
            match snapshot.runs.last_mut() {
                Some(run) if run.0 + run.1 == index => run.1 += 1,
                _ => snapshot.runs.push((index, 1)),
            }
            let desc = self.descriptors[index as usize];
            snapshot.entries.push(desc);
            if fast_ok {
                let gpu_addr = self.current_gpu_addr + u64::from(index) * DESCRIPTOR_SIZE as u64;
                let page_off = gpu_addr & DEVICE_PAGEMASK;
                let page_idx = (gpu_addr >> DEVICE_PAGEBITS).wrapping_sub(self.base_page);
                if page_off + DESCRIPTOR_SIZE as u64 <= DEVICE_PAGESIZE
                    && let Ok(idx) = usize::try_from(page_idx)
                    && let Some(&HostPage::At(page)) = self.host_pages.get(idx)
                {
                    // SAFETY: `page.0` points to a full 4 KiB guest page and `page_off + 32 <= 4096`.
                    let ptr = HostPagePtr(unsafe { page.0.add(page_off as usize) });
                    snapshot.fast_entries.push((ptr, desc.raw()));
                } else {
                    fast_ok = false;
                }
            }
        }
        snapshot.fast_valid = fast_ok;
    }

    #[inline]
    fn prepare_host_pages(&mut self, gpu_memory: &MemoryManager) {
        let host_serial = gpu_memory.host_pointer_serial();
        let mem_id = gpu_memory.get_id();
        let translation_gen = gpu_memory.memory().translation_generation();
        if host_serial != self.cached_host_serial
            || Some(mem_id) != self.cached_memory
            || translation_gen != self.cached_translation_gen
        {
            self.reset_host_page_cache(mem_id, host_serial, translation_gen);
        }
    }

    /// Resolves a single-page GPU address to a direct host pointer into `PhysicalMemory` using the
    /// per-table page cache (bypassing both GMMU and `DeviceRanges` lookups on hits).
    #[inline]
    fn resolve_page_ptr(
        &mut self,
        gpu_memory: &MemoryManager,
        gpu_addr: GPUVAddr,
    ) -> Option<*const u8> {
        let page_offset = (gpu_addr & DEVICE_PAGEMASK) as usize;
        let page_idx = (gpu_addr >> DEVICE_PAGEBITS).wrapping_sub(self.base_page);
        let mem = gpu_memory.memory();
        let resolve_host = |page_gpu: GPUVAddr| -> Option<*const u8> {
            let dev_page = gpu_memory.get_pointer(page_gpu)?;
            mem.get_direct_page_ptr(dev_page)
        };
        let Some(entry) =
            usize::try_from(page_idx).ok().and_then(|index| self.host_pages.get_mut(index))
        else {
            // SAFETY: `resolve_host` returns a full 4 KiB page pointer and `page_offset < 4096`.
            return resolve_host(gpu_addr & !DEVICE_PAGEMASK)
                .map(|p| unsafe { p.add(page_offset) });
        };
        if *entry == HostPage::Unresolved {
            *entry = resolve_host(gpu_addr & !DEVICE_PAGEMASK)
                .map_or(HostPage::Null, |p| HostPage::At(HostPagePtr(p)));
        }
        match *entry {
            // SAFETY: `page.0` points to a full 4 KiB guest page and `page_offset < 4096`.
            HostPage::At(page) => Some(unsafe { page.0.add(page_offset) }),
            _ => None,
        }
    }

    #[inline]
    pub fn matches_snapshot(&mut self, gpu_memory: &MemoryManager, snapshot: &Snapshot<T>) -> bool {
        if !snapshot.valid {
            return false;
        }
        self.prepare_host_pages(gpu_memory);
        if snapshot.fast_valid
            && snapshot.fast_gpu_addr == self.current_gpu_addr
            && snapshot.fast_memory == self.cached_memory
            && snapshot.fast_host_serial == self.cached_host_serial
            && snapshot.fast_translation_gen == self.cached_translation_gen
        {
            for &(ptr, expected) in &snapshot.fast_entries {
                // SAFETY: `ptr.0` points to 32 bytes within a valid guest page mapped at the
                // current `(cached_memory, cached_host_serial, cached_translation_gen)` epoch.
                let actual = unsafe { ptr.0.cast::<[u64; 4]>().read_unaligned() };
                if actual != expected {
                    return false;
                }
            }
            return true;
        }
        let mut entry_cursor = 0usize;
        let mut cached_page = u64::MAX;
        let mut cached_page_ptr: *const u8 = std::ptr::null();
        for &(first, count) in &snapshot.runs {
            let run_entries = &snapshot.entries[entry_cursor..entry_cursor + count as usize];
            entry_cursor += count as usize;
            let mut addr = self.current_gpu_addr + u64::from(first) * DESCRIPTOR_SIZE as u64;
            for entry in run_entries {
                let page_off = addr & DEVICE_PAGEMASK;
                if page_off + DESCRIPTOR_SIZE as u64 <= DEVICE_PAGESIZE {
                    let page = addr >> DEVICE_PAGEBITS;
                    let page_base = if page == cached_page {
                        cached_page_ptr
                    } else {
                        let Some(ptr) = self.resolve_page_ptr(gpu_memory, addr & !DEVICE_PAGEMASK)
                        else {
                            return false;
                        };
                        cached_page = page;
                        cached_page_ptr = ptr;
                        ptr
                    };
                    // SAFETY: `page_base` points to a full 4 KiB guest page and `page_off + 32 <= 4096`.
                    let actual = unsafe {
                        page_base.add(page_off as usize).cast::<[u64; 4]>().read_unaligned()
                    };
                    if actual != entry.raw() {
                        return false;
                    }
                } else {
                    let mut actual = [0u8; DESCRIPTOR_SIZE];
                    gpu_memory.read_block_unsafe(addr, &mut actual);
                    if actual != to_bytes(entry) {
                        return false;
                    }
                }
                addr += DESCRIPTOR_SIZE as u64;
            }
        }
        true
    }

    #[inline]
    pub fn synchronize(&mut self, gpu_addr: GPUVAddr, limit: u32) -> bool {
        let ret = !(self.current_gpu_addr == gpu_addr && self.current_limit == limit);
        if ret {
            self.refresh(gpu_addr, limit);
        }
        ret
    }

    pub fn invalidate(&mut self) {
        // Cleared on the next read: the texture cache invalidates every channel's tables for
        // each image it deletes, dozens of times a frame while its collector runs.
        self.invalidated = true;
        self.changes += 1;
    }

    pub fn live_bound_ids(&mut self) -> &mut [Id] {
        let count = self.bound_ids.len().min(self.current_limit as usize + 1);
        &mut self.bound_ids[..count]
    }

    #[inline(always)]
    pub fn contains_index(&self, index: u32) -> bool {
        index <= self.current_limit && (index as usize) < self.bound_ids.len()
    }

    pub fn retry(&mut self, index: u32) {
        self.read_descriptors[index as usize / 64] &= !(1u64 << (index % 64));
    }

    pub fn evict_index(&mut self, index: u32, expected: Id) -> bool {
        if index > self.current_limit
            || index as usize >= self.bound_ids.len()
            || self.bound_ids[index as usize] != expected
        {
            return false;
        }
        self.bound_ids[index as usize] = Id::ZERO;
        self.read_descriptors[index as usize >> 6] &= !(1u64 << (index & 63));
        true
    }

    pub fn prepare_read(&mut self, gpu_memory: &MemoryManager) {
        if self.invalidated {
            self.clear_read_descriptors();
            self.invalidated = false;
        }
        self.prepare_host_pages(gpu_memory);
    }

    /// The new descriptor, or `None` when it is as it was read before.
    #[inline]
    pub fn read_if_changed_prepared(
        &mut self,
        gpu_memory: &MemoryManager,
        index: u32,
    ) -> Option<T> {
        debug_assert!(self.contains_index(index));
        let gpu_addr = self.current_gpu_addr + u64::from(index) * DESCRIPTOR_SIZE as u64;
        let page_offset = gpu_addr & DEVICE_PAGEMASK;
        let one_page = page_offset + DESCRIPTOR_SIZE as u64 <= DEVICE_PAGESIZE;
        let ptr = if one_page { self.resolve_page_ptr(gpu_memory, gpu_addr) } else { None };
        let value = match ptr {
            // SAFETY: `ptr` lies within a 4 KiB guest page with `page_offset + 32 <= 4096`.
            Some(ptr) => T::from_raw(unsafe { ptr.cast::<[u64; 4]>().read_unaligned() }),
            None => from_bytes(&gpu_memory.read(gpu_addr)),
        };
        let bit = 1u64 << (index & 63);
        let word = &mut self.read_descriptors[index as usize >> 6];
        if *word & bit != 0 {
            if value == self.descriptors[index as usize] {
                return None;
            }
        } else {
            *word |= bit;
        }
        self.descriptors[index as usize] = value;
        Some(value)
    }

    pub fn read_if_changed(&mut self, gpu_memory: &MemoryManager, index: u32) -> Option<T> {
        self.prepare_read(gpu_memory);
        self.read_if_changed_prepared(gpu_memory, index)
    }

    pub fn read(&mut self, gpu_memory: &MemoryManager, index: u32) -> (T, bool) {
        if let Some(updated) = self.read_if_changed(gpu_memory, index) {
            return (updated, true);
        }
        (self.descriptors[index as usize], false)
    }

    pub fn refresh(&mut self, gpu_addr: GPUVAddr, limit: u32) {
        self.current_gpu_addr = gpu_addr;
        self.current_limit = limit;
        self.changes += 1;
        // Mario Brothership reallocates a lot of times, so use aggressive pre-alloc sizes
        // std::vector<T> by default uses quadratic growth, but that isn't even enough to satisfy brothership
        let num_descriptors = (limit.wrapping_add(0x80000) & !0x7ffff) as usize + 1;
        self.read_descriptors.resize(num_descriptors.div_ceil(64), 0);
        self.clear_read_descriptors();
        self.invalidated = false;
        //
        self.descriptors.resize(num_descriptors, T::default());
        self.bound_ids.resize(num_descriptors, Id::ZERO);
        self.base_page = gpu_addr >> DEVICE_PAGEBITS;
        let byte_span = u64::from(limit) * DESCRIPTOR_SIZE as u64 + DESCRIPTOR_SIZE as u64 - 1;
        self.host_pages.clear();
        if gpu_addr <= u64::MAX - byte_span {
            let last_page = (gpu_addr + byte_span) >> DEVICE_PAGEBITS;
            let num_pages = last_page - self.base_page + 1;
            if num_pages <= 65536 {
                self.host_pages.resize(num_pages as usize, HostPage::Unresolved);
            }
        }
        self.cached_memory = None;
        self.cached_host_serial = 0;
        self.cached_translation_gen = 0;
    }

    pub fn has_read(&self, index: u32) -> bool {
        self.read_descriptors[index as usize / 64] & (1u64 << (index % 64)) != 0
    }

    fn reset_host_page_cache(&mut self, mem_id: usize, serial: u64, translation_gen: u64) {
        self.host_pages.fill(HostPage::Unresolved);
        self.cached_memory = Some(mem_id);
        self.cached_host_serial = serial;
        self.cached_translation_gen = translation_gen;
    }

    fn clear_read_descriptors(&mut self) {
        // Reserved capacity is not addressable. A later limit increase clears its new range.
        let words = self.read_descriptors.len().min(self.current_limit as usize / 64 + 1);
        self.read_descriptors[..words].fill(0);
        let ids = self.bound_ids.len().min(self.current_limit as usize + 1);
        self.bound_ids[..ids].fill(Id::ZERO);
    }
}
