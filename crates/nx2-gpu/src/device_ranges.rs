//! `core/device_memory_manager` (.h,.inc) (upstream reference), the device addresses of the graphics processor (`Allocate`, `Free`, `Map`,
//! `Unmap`, the pages behind an address and the addresses of a page).
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-License-Identifier: GPL-2.0-or-later
//
// In the upstream reference all memory that is mapped has a range of device addresses. Here a device address below the end of the console's
// memory is that place in memory. Ranges of their own, above it, have sparse regions, the mappings of a recording, and
// memory of a game that is in several pieces: the caches take a buffer to go on in device addresses after its first page.
// A region keeps its range from 214 to 215, so the graphics address spaces and the caches see no change when memory comes behind it.
//
// Left out: `KeepWrites`, `ReadKept` and `WriteKept` (device_memory_manager.inc:548-640), `HintCold` (265-337), the processes and
// what is only there for logs (`mapping_asid_plus1`), and the runs of pages (`TrackContinuityImpl`, `CutContinuityAt`, 438-480)
// with the translations that a thread keeps, which only make the same answers faster.
#![allow(missing_docs, reason = "the names are those of the C++ file")]

use std::collections::{BTreeMap, HashMap};
use std::hash::{BuildHasherDefault, Hasher};

#[derive(Default)]
struct FastU32Hasher(u64);

impl Hasher for FastU32Hasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = self.0.wrapping_mul(0x517c_c1b7_2722_0a95).wrapping_add(u64::from(b));
        }
    }
    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.0 = u64::from(i).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }
}

type FastPageMap = HashMap<u32, Vec<u32>, BuildHasherDefault<FastU32Hasher>>;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};

use nx2_mem::{PhysicalMemory, Pod};
use nx2_types::{PAGE_SIZE, PAddr};

/// The size of the device's address space (`MaxwellDeviceTraits::device_virtual_bits`).
pub const DEVICE_SPACE: u64 = 1 << 36;
/// `Common::AlignUp(size, 0x20000)` in nvhost_as_gpu.cpp.
const ALIGNMENT: u64 = 0x2_0000;
/// Freed blocks are kept for the next allocation of the same size, up to this many bytes.
const MAX_RECYCLED_BYTES: u64 = 1 << 30;
/// Pages of a part of the table, which is made when one of them gets memory.
const PART: usize = 1024;
/// How many accesses without memory are logged.
const REPORTS: u32 = 16;

/// `compressed_physical_ptr` of each page: the number of the page in memory and one, or 0 without memory.
type Part = Box<[AtomicU32]>;

/// `DeviceMemoryManagerAllocator` and its `FlatAllocator`.
struct Allocator {
    /// Free ranges by their start, with their ends.
    free: BTreeMap<u64, u64>,
    current_linear_alloc_end: u64,
    recycled: Vec<(u64, u64)>,
    recycled_bytes: u64,
}

impl Allocator {
    fn new(first: u64) -> Self {
        let free = (first < DEVICE_SPACE).then_some((first, DEVICE_SPACE));
        Self {
            free: free.into_iter().collect(),
            current_linear_alloc_end: first,
            recycled: Vec::new(),
            recycled_bytes: 0,
        }
    }

    /// First free range of the size at or after `from`.
    fn find_free(&self, from: u64, size: u64) -> Option<u64> {
        self.free.iter().find_map(|(&start, &end)| {
            let start = start.max(from);
            (start < end && end - start >= size).then_some(start)
        })
    }

    fn allocate_new(&mut self, size: u64) -> Option<u64> {
        // Continue after the previous allocation, then look for a gap from the start of the space.
        let start = self
            .find_free(self.current_linear_alloc_end, size)
            .or_else(|| self.find_free(0, size))?;
        let (&from, &to) = self.free.range(..=start).next_back()?;
        self.free.remove(&from);
        for (from, to) in [(from, start), (start + size, to)] {
            if from < to {
                self.free.insert(from, to);
            }
        }
        self.current_linear_alloc_end = start + size;
        Some(start)
    }

    fn free_now(&mut self, mut start: u64, size: u64) {
        // Freeing the newest allocation lets the next one take its place
        if start + size == self.current_linear_alloc_end {
            self.current_linear_alloc_end = start;
        }
        let mut end = start + size;
        if let Some(after) = self.free.remove(&end) {
            end = after;
        }
        if let Some((&before, &to)) = self.free.range(..start).next_back()
            && to == start
        {
            start = before;
        }
        self.free.insert(start, end);
    }

    /// The allocator only hands out fresh space until it reaches the end of the address space,
    /// so a range freed and mapped again every frame would climb through it, and caches keyed by
    /// device address would see new memory each time. Freed blocks are kept for the next allocation
    /// of the same size instead.
    fn allocate(&mut self, size: u64) -> Option<u64> {
        if let Some(at) = self.recycled.iter().rposition(|(_, recycled)| *recycled == size) {
            self.recycled_bytes -= size;
            return Some(self.recycled.remove(at).0);
        }
        if let Some(address) = self.allocate_new(size) {
            return Some(address);
        }
        // Out of space: give the kept blocks back so the allocator can merge them.
        for (address, size) in std::mem::take(&mut self.recycled) {
            self.free_now(address, size);
        }
        self.recycled_bytes = 0;
        self.allocate_new(size)
    }

    fn free(&mut self, address: u64, size: u64) {
        self.recycled.push((address, size));
        self.recycled_bytes += size;
        while self.recycled_bytes > MAX_RECYCLED_BYTES {
            let (address, size) = self.recycled.remove(0);
            self.recycled_bytes -= size;
            self.free_now(address, size);
        }
    }
}

/// Device addresses above the console's memory, and the memory behind their pages.
pub struct DeviceRanges {
    /// The size of the console's memory.
    memory: u64,
    /// Where the ranges start.
    first: u64,
    /// The end of the highest range that there was.
    end: AtomicU64,
    parts: Box<[OnceLock<Part>]>,
    allocator: Mutex<Allocator>,
    /// Physical memory handle attached once so `map()` can replay `kept_pages` automatically.
    physical: OnceLock<PhysicalMemory>,
    /// Taken before `device_pages`. Pages retained by `keep_writes`, by page index; `None` reads zero.
    kept_pages: Mutex<HashMap<usize, Option<Box<[u8; PAGE_SIZE as usize]>>>>,
    /// Fast atomic count of entries in `kept_pages` so the mapped fast path takes no lock.
    kept_count: AtomicUsize,
    /// `compressed_device_addr`: the device pages of a page of memory. Its lock is `mapping_guard`.
    device_pages: Mutex<FastPageMap>,
    /// How many pages of memory are in `device_pages`.
    backed: AtomicUsize,
    /// `translation_generation`
    generation: AtomicU64,
}

impl std::fmt::Debug for DeviceRanges {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeviceRanges")
            .field("first", &self.first)
            .field("end", &self.end)
            .field("backed", &self.backed)
            .finish_non_exhaustive()
    }
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

impl DeviceRanges {
    /// For a console with `memory` bytes of memory.
    #[must_use]
    pub fn new(memory: u64) -> Self {
        let first = memory.next_multiple_of(ALIGNMENT);
        let pages = DEVICE_SPACE.saturating_sub(first) / PAGE_SIZE;
        Self {
            memory,
            first,
            end: AtomicU64::new(first),
            parts: (0..pages.div_ceil(PART as u64)).map(|_| OnceLock::new()).collect(),
            allocator: Mutex::new(Allocator::new(first)),
            physical: OnceLock::new(),
            kept_pages: Mutex::default(),
            kept_count: AtomicUsize::new(0),
            device_pages: Mutex::default(),
            backed: AtomicUsize::new(0),
            generation: AtomicU64::new(0),
        }
    }

    /// Attaches the console's [`PhysicalMemory`] so [`Self::map`] replays writes retained by
    /// [`Self::keep_writes`] into newly backed pages automatically.
    pub fn attach_physical(&self, physical: PhysicalMemory) {
        let _ = self.physical.set(physical);
    }

    /// `Allocate`: a range without memory, or `None` when the device's address space is full.
    #[must_use]
    pub fn allocate(&self, size: u64) -> Option<u64> {
        let size = size.checked_next_multiple_of(ALIGNMENT)?;
        let address = lock(&self.allocator).allocate(size)?;
        self.end.fetch_max(address + size, Ordering::SeqCst);
        Some(address)
    }

    /// `Free`. The range has no memory any more.
    pub fn free(&self, address: u64, size: u64) {
        lock(&self.allocator).free(address, size.next_multiple_of(ALIGNMENT));
    }

    /// The number of a page behind the start of the ranges.
    const fn page_index(&self, address: u64) -> usize {
        ((address - self.first) / PAGE_SIZE) as usize
    }

    fn entry(&self, page: usize) -> u32 {
        let part = self.parts.get(page / PART).and_then(OnceLock::get);
        part.map_or(0, |part| part[page % PART].load(Ordering::Acquire))
    }

    /// Gives a page other memory, or none.
    fn set(&self, device_pages: &mut FastPageMap, page: usize, entry: u32) {
        let part = match entry {
            0 => self.parts[page / PART].get(),
            _ => Some(
                self.parts[page / PART]
                    .get_or_init(|| (0..PART).map(|_| AtomicU32::new(0)).collect()),
            ),
        };
        let Some(part) = part else { return };
        let old = part[page % PART].swap(entry, Ordering::AcqRel);
        if old == entry {
            return;
        }
        if old != 0
            && let Some(pages) = device_pages.get_mut(&(old - 1))
        {
            pages.retain(|other| *other != page as u32);
            if pages.is_empty() {
                device_pages.remove(&(old - 1));
            }
        }
        if entry != 0 {
            device_pages.entry(entry - 1).or_default().push(page as u32);
        }
    }

    /// `KeepWrites`: retain GPU writes to unbacked pages in `[address, address + size)` until
    /// [`Self::map`] backs them with physical memory.
    pub fn keep_writes(&self, address: u64, size: u64) {
        if size == 0 || address >= DEVICE_SPACE {
            return;
        }
        let start = address.max(self.first);
        let end = address.saturating_add(size).min(DEVICE_SPACE);
        if start >= end {
            return;
        }
        let first = self.page_index(start);
        let last = self.page_index(end - 1);
        let mut kept = lock(&self.kept_pages);
        for page in first..=last {
            if self.entry(page) == 0 {
                kept.entry(page).or_insert(None);
            }
        }
        self.kept_count.store(kept.len(), Ordering::Release);
    }

    /// `ReadKept`: reads bytes from pages retained by [`Self::keep_writes`] (or physical memory if
    /// mapped concurrently). Returns `true` if any page in the range was handled.
    pub fn read_kept(&self, physical: &PhysicalMemory, mut address: u64, dest: &mut [u8]) -> bool {
        if self.kept_count.load(Ordering::Acquire) == 0 {
            return false;
        }
        let kept = lock(&self.kept_pages);
        let mut handled = false;
        let mut done = 0;
        while done < dest.len() {
            let offset = (address % PAGE_SIZE) as usize;
            let amount = ((PAGE_SIZE as usize) - offset).min(dest.len() - done);
            let dst = &mut dest[done..done + amount];
            if address < self.memory {
                handled = true;
                physical.copy_out(PAddr(address), dst);
            } else if address >= self.first && address < DEVICE_SPACE {
                let page = self.page_index(address);
                if let Some(phys_page) = self.entry(page).checked_sub(1) {
                    handled = true;
                    physical.copy_out(PAddr(u64::from(phys_page) * PAGE_SIZE + offset as u64), dst);
                } else if let Some(slot) = kept.get(&page) {
                    handled = true;
                    match slot {
                        Some(bytes) => dst.copy_from_slice(&bytes[offset..offset + amount]),
                        None => dst.fill(0),
                    }
                } else {
                    dst.fill(0);
                }
            } else {
                dst.fill(0);
            }
            address += amount as u64;
            done += amount;
        }
        handled
    }

    /// `WriteKept`: writes bytes into pages retained by [`Self::keep_writes`] (or physical memory
    /// if mapped concurrently). Returns `true` if any page in the range was handled.
    pub fn write_kept(&self, physical: &PhysicalMemory, mut address: u64, src: &[u8]) -> bool {
        if self.kept_count.load(Ordering::Acquire) == 0 {
            return false;
        }
        let mut kept = lock(&self.kept_pages);
        let mut handled = false;
        let mut done = 0;
        while done < src.len() {
            let offset = (address % PAGE_SIZE) as usize;
            let amount = ((PAGE_SIZE as usize) - offset).min(src.len() - done);
            let slice = &src[done..done + amount];
            if address < self.memory {
                handled = true;
                physical.copy_in(PAddr(address), slice);
            } else if address >= self.first && address < DEVICE_SPACE {
                let page = self.page_index(address);
                if let Some(phys_page) = self.entry(page).checked_sub(1) {
                    handled = true;
                    physical
                        .copy_in(PAddr(u64::from(phys_page) * PAGE_SIZE + offset as u64), slice);
                } else if let Some(slot) = kept.get_mut(&page) {
                    handled = true;
                    let buf = slot.get_or_insert_with(|| Box::new([0_u8; PAGE_SIZE as usize]));
                    buf[offset..offset + amount].copy_from_slice(slice);
                }
            }
            address += amount as u64;
            done += amount;
        }
        handled
    }

    /// `Map`: puts memory behind a part of a range, from now on and for every thread. Whole pages.
    /// Any writes retained by [`Self::keep_writes`] are replayed into physical memory before the
    /// mapping becomes visible.
    pub fn map(&self, address: u64, memory: PAddr, size: u64) {
        self.map_inner(self.physical.get(), address, memory, size);
    }

    /// Like [`Self::map`], using an explicit [`PhysicalMemory`] for kept-write replay.
    pub fn map_with_physical(
        &self,
        physical: &PhysicalMemory,
        address: u64,
        memory: PAddr,
        size: u64,
    ) {
        self.map_inner(Some(physical), address, memory, size);
    }

    fn map_inner(&self, physical: Option<&PhysicalMemory>, address: u64, memory: PAddr, size: u64) {
        let pages = size.div_ceil(PAGE_SIZE) as u32;
        let first = self.page_index(address);
        let first_phys = (memory.0 / PAGE_SIZE) as u32;
        // Lock order: kept_pages before device_pages (same as kept_mutex before mapping_guard).
        let mut kept = lock(&self.kept_pages);
        let mut device_pages = lock(&self.device_pages);
        let mut erased = false;
        for n in 0..pages {
            let page = first + n as usize;
            if let Some(slot) = kept.remove(&page) {
                erased = true;
                if let (Some(bytes), Some(physical)) = (slot, physical) {
                    let target = PAddr(u64::from(first_phys + n) * PAGE_SIZE);
                    physical.copy_in(target, &*bytes);
                    std::sync::atomic::fence(Ordering::Release);
                }
            }
            self.set(&mut device_pages, page, first_phys + n + 1);
        }
        if erased {
            self.kept_count.store(kept.len(), Ordering::Release);
        }
        self.backed.store(device_pages.len(), Ordering::Release);
        self.generation.fetch_add(1, Ordering::Release);
    }

    /// `AllocateFixed` and `Map`, for a device address of a recording. Gives the address that it has here.
    #[must_use]
    pub fn map_fixed(&self, device: u64, memory: PAddr, size: u64) -> u64 {
        let address = self.first + device;
        self.end.fetch_max(address + size, Ordering::SeqCst);
        self.map(address, memory, size);
        address
    }

    /// `Unmap`, without what C++ first tells the rasterizer: that is for the caller.
    pub fn unmap(&self, address: u64, size: u64) {
        let pages = size.div_ceil(PAGE_SIZE) as u32;
        let first = self.page_index(address);
        let mut kept = lock(&self.kept_pages);
        let mut device_pages = lock(&self.device_pages);
        if !kept.is_empty() {
            for n in 0..pages {
                kept.remove(&(first + n as usize));
            }
            self.kept_count.store(kept.len(), Ordering::Release);
        }
        for n in 0..pages {
            self.set(&mut device_pages, first + n as usize, 0);
        }
        self.backed.store(device_pages.len(), Ordering::Release);
        self.generation.fetch_add(1, Ordering::Release);
    }

    /// `TranslationGeneration`: changes whenever [`DeviceRanges::map`] or [`DeviceRanges::unmap`] ran.
    #[must_use]
    pub fn generation(&self) -> u64 {
        self.generation.load(Ordering::Acquire)
    }

    /// How many bytes there are from a device address to the end of memory, or to the end of all ranges. `None` for one that
    /// is in neither.
    #[must_use]
    pub fn left(&self, address: u64) -> Option<u64> {
        if address < self.memory {
            return Some(self.memory - address);
        }
        let end = self.end.load(Ordering::Acquire);
        (address >= self.first && address < end).then(|| end - address)
    }

    /// The memory behind a device address, or `None` when there is none, and how many bytes go on like this, up to `size`. It
    /// can be more than what this says.
    #[must_use]
    pub fn find(&self, address: u64, size: u64) -> (Option<PAddr>, u64) {
        if address < self.memory {
            return (Some(PAddr(address)), size.min(self.memory - address));
        }
        if address < self.first || address >= DEVICE_SPACE {
            let end = if address < self.first { self.first } else { u64::MAX };
            return (None, size.min(end - address));
        }
        let offset = address % PAGE_SIZE;
        let first = self.page_index(address);
        let entry = self.entry(first);
        // The end of its part of the table.
        let most = PART - first % PART;
        let has_part = self.parts.get(first / PART).is_some_and(|part| part.get().is_some());
        let mut pages = if has_part { 1 } else { most };
        while pages < most && (pages as u64 * PAGE_SIZE) - offset < size {
            let next = if entry == 0 { 0 } else { entry + pages as u32 };
            if self.entry(first + pages) != next {
                break;
            }
            pages += 1;
        }
        let place = entry.checked_sub(1).map(|page| PAddr(u64::from(page) * PAGE_SIZE + offset));
        (place, size.min(pages as u64 * PAGE_SIZE - offset))
    }

    /// The memory behind a device address.
    #[must_use]
    #[inline]
    pub fn place(&self, address: u64) -> Option<PAddr> {
        if address < self.memory {
            return Some(PAddr(address));
        }
        if address < self.first || address >= DEVICE_SPACE {
            return None;
        }
        let page = self.entry(self.page_index(address)).checked_sub(1)?;
        Some(PAddr(u64::from(page) * PAGE_SIZE + address % PAGE_SIZE))
    }

    /// Whether no page of the range has memory or retained unbacked writes.
    #[must_use]
    pub fn is_unbacked(&self, address: u64, size: u64) -> bool {
        let mut done = 0;
        while done < size {
            let (place, bytes) = self.find(address + done, size - done);
            if place.is_some() {
                return false;
            }
            done += bytes;
        }
        if self.kept_count.load(Ordering::Acquire) == 0 || size == 0 || address >= DEVICE_SPACE {
            return true;
        }
        let start = address.max(self.first);
        let end = address.saturating_add(size).min(DEVICE_SPACE);
        if start >= end {
            return true;
        }
        let kept = lock(&self.kept_pages);
        for page in self.page_index(start)..=self.page_index(end - 1) {
            if kept.get(&page).is_some_and(Option::is_some) {
                return false;
            }
        }
        true
    }

    /// `ApplyOpOnPAddr`: the addresses in the ranges that lead to a place in memory. The place itself is one more.
    #[must_use]
    pub fn device_addresses(&self, memory: PAddr) -> Vec<u64> {
        if self.backed.load(Ordering::Acquire) == 0 {
            return Vec::new();
        }
        let device_pages = lock(&self.device_pages);
        let pages = device_pages.get(&((memory.0 / PAGE_SIZE) as u32));
        let address = |page: &u32| self.first + u64::from(*page) * PAGE_SIZE + memory.0 % PAGE_SIZE;
        pages.into_iter().flatten().map(address).collect()
    }

    /// The parts of the ranges that lead to `size` bytes of memory: addresses and sizes.
    #[must_use]
    pub fn device_ranges_of(&self, memory: PAddr, size: u64) -> Vec<(u64, u64)> {
        let mut parts: Vec<(u64, u64)> = Vec::new();
        if self.backed.load(Ordering::Acquire) == 0 {
            return parts;
        }
        let mut done = 0;
        while done < size {
            let at = memory.0 + done;
            let count = (PAGE_SIZE - at % PAGE_SIZE).min(size - done);
            for address in self.device_addresses(PAddr(at)) {
                match parts.iter_mut().find(|(start, size)| *start + *size == address) {
                    Some((_, size)) => *size += count,
                    None => parts.push((address, count)),
                }
            }
            done += count;
        }
        parts
    }
}

/// Memory by device addresses (`MaxwellDeviceMemoryManager`). A handle that is cheap to clone.
#[derive(Clone)]
pub struct DeviceMemory {
    pub physical: PhysicalMemory,
    pub ranges: Arc<DeviceRanges>,
}

impl DeviceMemory {
    /// `ReadBlockUnsafe`. What has no memory reads as zero.
    pub fn read_block_unsafe(&self, address: u64, dest: &mut [u8]) {
        let mut unmapped = None;
        let mut done = 0;
        while done < dest.len() {
            let left = dest.len() - done;
            let (place, bytes) = self.ranges.find(address + done as u64, left as u64);
            let part = &mut dest[done..done + bytes as usize];
            match place {
                Some(place) => self.physical.copy_out(place, part),
                None => {
                    let at = address + done as u64;
                    if !self.ranges.read_kept(&self.physical, at, part) {
                        part.fill(0);
                        unmapped = unmapped.or(Some(at));
                    }
                }
            }
            done += bytes as usize;
        }
        if let Some(at) = unmapped {
            static REPORTED: AtomicU32 = AtomicU32::new(0);
            report(&REPORTED, "ReadBlock", at, address, dest.len());
        }
    }

    /// A value that lies in one page. What has no memory reads as zero.
    #[must_use]
    #[inline]
    pub fn read_in_page<T: Pod>(&self, address: u64) -> T {
        debug_assert!(address % PAGE_SIZE + size_of::<T>() as u64 <= PAGE_SIZE);
        match self.ranges.place(address) {
            Some(place) => self.physical.read(place),
            None => {
                let mut value = T::zeroed();
                self.read_block_unsafe(address, bytemuck::bytes_of_mut(&mut value));
                value
            }
        }
    }

    /// `WriteBlockUnsafe`. A write where there is no memory is lost: the graphics memory manager gives a sparse region's
    /// block some before it writes there.
    pub fn write_block_unsafe(&self, address: u64, src: &[u8]) {
        self.ranges.write_block_unsafe(&self.physical, address, src);
    }
}

impl DeviceRanges {
    /// [`DeviceMemory::write_block_unsafe`] for whoever has the two parts.
    pub fn write_block_unsafe(&self, physical: &PhysicalMemory, address: u64, src: &[u8]) {
        let mut done = 0;
        while done < src.len() {
            let left = src.len() - done;
            let (place, bytes) = self.find(address + done as u64, left as u64);
            match place {
                Some(place) => physical.copy_in(place, &src[done..done + bytes as usize]),
                None => {
                    let at = address + done as u64;
                    if !self.write_kept(physical, at, &src[done..done + bytes as usize]) {
                        static REPORTED: AtomicU32 = AtomicU32::new(0);
                        report(&REPORTED, "WriteBlock", at, address, src.len());
                    }
                }
            }
            done += bytes as usize;
        }
    }

    /// `ConstantBufferDataMatches`: whether memory has these bytes. What has no memory does not match.
    #[must_use]
    pub fn matches(&self, physical: &PhysicalMemory, address: u64, data: &[u8]) -> bool {
        let mut done = 0;
        while done < data.len() {
            let left = data.len() - done;
            let (place, bytes) = self.find(address + done as u64, left as u64);
            let part = &data[done..done + bytes as usize];
            if !place.is_some_and(|place| physical.matches(place, part)) {
                return false;
            }
            done += bytes as usize;
        }
        true
    }

    /// Whether `size` bytes at `address` are all zero in guest memory.
    #[must_use]
    pub fn is_zero(&self, physical: &PhysicalMemory, address: u64, size: u64) -> bool {
        let mut done = 0;
        while done < size {
            let (place, bytes) = self.find(address + done, size - done);
            match place {
                Some(place) => {
                    if !physical.is_zero(place, bytes as usize) {
                        return false;
                    }
                }
                None => {
                    if !self.is_unbacked(address + done, bytes) {
                        return false;
                    }
                }
            }
            done += bytes;
        }
        true
    }
}

/// `ReportUnmappedRead`, and the same for a write.
fn report(reported: &AtomicU32, what: &str, at: u64, start: u64, size: usize) {
    if reported.fetch_add(1, Ordering::Relaxed) < REPORTS {
        eprintln!(
            "graphics: Unmapped Device {what} @ {at:#x} (start address = {start:#x}, size = {size})"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MEMORY: u64 = 0x4_0000;

    #[test]
    fn a_range_keeps_its_address_while_memory_comes_and_goes_behind_it() {
        let ranges = Arc::new(DeviceRanges::new(MEMORY));
        let physical = PhysicalMemory::new(MEMORY);
        let memory = DeviceMemory { physical: physical.clone(), ranges: ranges.clone() };
        assert_eq!(ranges.left(MEMORY), None);
        let at = ranges.allocate(0x80_0000).expect("there is room");
        assert_eq!((at, ranges.left(at)), (MEMORY, Some(0x80_0000)));
        assert!(ranges.is_unbacked(at, 0x80_0000));
        // A device address below the end of memory is that place in it.
        assert_eq!(ranges.find(0x1234, 0x10), (Some(PAddr(0x1234)), 0x10));

        ranges.map(at + 0x1000, PAddr(0x3000), 0x2000);
        ranges.map(at + 0x3000, PAddr(0x9000), 0x1000);
        assert_eq!(ranges.find(at + 0x1800, 0x8000), (Some(PAddr(0x3800)), 0x1800));
        assert_eq!(ranges.find(at + 0x800, 0x8000), (None, 0x800));
        assert_eq!(ranges.device_addresses(PAddr(0x4010)), [at + 0x2010]);
        // Two pages that go on in the range, and one from another place in it.
        assert_eq!(ranges.device_ranges_of(PAddr(0x3800), 0x1000), [(at + 0x1800, 0x1000)]);
        assert_eq!(ranges.device_ranges_of(PAddr(0x9010), 0x20), [(at + 0x3010, 0x20)]);
        assert_eq!(ranges.device_ranges_of(PAddr(0x5000), 0x1000), []);
        physical.copy_in(PAddr(0x4ffe), &[1, 2]);
        physical.copy_in(PAddr(0x9000), &[3, 4]);
        let mut read = [9; 6];
        memory.read_block_unsafe(at + 0x2ffe, &mut read);
        assert_eq!(read, [1, 2, 3, 4, 0, 0]);
        memory.write_block_unsafe(at + 0x3fff, &[7, 8]);
        assert_eq!(physical.read::<u8>(PAddr(0x9fff)), 7);

        ranges.unmap(at, 0x80_0000);
        assert!(ranges.is_unbacked(at, 0x80_0000));
        assert!(ranges.device_addresses(PAddr(0x4010)).is_empty());
    }

    #[test]
    fn one_page_of_memory_is_at_many_addresses() {
        let ranges = DeviceRanges::new(MEMORY);
        let at = ranges.allocate(0x2_0000).expect("there is room");
        ranges.map(at, PAddr(0x5000), 0x1000);
        ranges.map(at + 0x7000, PAddr(0x5000), 0x1000);
        assert_eq!(ranges.device_addresses(PAddr(0x5000)), [at, at + 0x7000]);
        ranges.map(at, PAddr(0x6000), 0x1000);
        assert_eq!(ranges.device_addresses(PAddr(0x5000)), [at + 0x7000]);
    }

    #[test]
    fn a_freed_range_is_there_for_the_next_one_of_its_size() {
        let ranges = DeviceRanges::new(MEMORY);
        let [first, second] = [0x100_0000, 0x200_0000].map(|size| ranges.allocate(size));
        let (first, second) = (first.expect("room"), second.expect("room"));
        assert_eq!(second, first + 0x100_0000);
        ranges.free(first, 0x100_0000);
        assert_eq!(ranges.allocate(0x80_0000), Some(second + 0x200_0000));
        assert_eq!(ranges.allocate(0x100_0000), Some(first));
        assert_eq!(ranges.allocate(DEVICE_SPACE), None);
    }

    #[test]
    fn unbacked_writes_are_retained_and_replayed_on_map() {
        let physical = PhysicalMemory::new(MEMORY);
        let ranges = Arc::new(DeviceRanges::new(MEMORY));
        ranges.attach_physical(physical.clone());
        let memory = DeviceMemory { physical: physical.clone(), ranges: ranges.clone() };
        let at = ranges.allocate(0x2_0000).expect("room");

        ranges.keep_writes(at, 0x2000);
        assert!(ranges.is_unbacked(at, 0x2000));
        memory.write_block_unsafe(at + 0x100, &[0xde, 0xad, 0xbe, 0xef]);
        assert!(!ranges.is_unbacked(at, 0x1000));
        assert!(ranges.is_unbacked(at + 0x1000, 0x1000));

        let mut out = [0_u8; 8];
        memory.read_block_unsafe(at + 0x100, &mut out);
        assert_eq!(out, [0xde, 0xad, 0xbe, 0xef, 0, 0, 0, 0]);

        // Mapping physical backing replays the kept page before exposing the mapping.
        ranges.map(at, PAddr(0x5000), 0x1000);
        assert_eq!(physical.read::<u32>(PAddr(0x5100)), 0xefbe_adde);
        assert_eq!(ranges.kept_count.load(Ordering::Acquire), 1);

        // Unmapping clears remaining kept pages in the unmapped span.
        ranges.unmap(at, 0x2000);
        assert_eq!(ranges.kept_count.load(Ordering::Acquire), 0);
    }
}
