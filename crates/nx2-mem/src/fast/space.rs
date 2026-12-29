//! A process's address space.

use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock, PoisonError, RwLock, RwLockWriteGuard};

use bytemuck::Pod;
use nx2_types::{PAGE_SIZE, PAddr, VAddr};

use super::PhysicalMemory;
use super::host::{Access, Table, View};
#[cfg(target_os = "macos")]
use super::macos::HOST_PAGE_SIZE;
use super::track::Protection;
use crate::monitor::{Held, Mark, Monitor, Version};
use crate::types::{Atomic, Fault, FaultKind, MapError, Permission, Region};

/// Number of 4 KiB guest pages spanned by one 16 KiB Apple Silicon host page.
#[cfg(target_os = "macos")]
const GUEST_PAGES_PER_HOST: u64 = HOST_PAGE_SIZE / PAGE_SIZE;

// An entry of the table stores the 4 KiB-aligned physical page address in bits 12..40, permission
// bits in 0..4, and JIT fast-path permission bits in 62..64. 0 is not mapped.
const MAPPED: u64 = 1;
const READ: u64 = 2;
const WRITE: u64 = 4;
const EXECUTE: u64 = 8;

/// Mask for the 4 KiB-aligned physical page address stored in bits 12..40 of each table entry.
const TABLE_PADDR_MASK: u64 = 0x0000_00ff_ffff_f000;

/// Bit index in [`AddressSpace::fast_table`] entries set when direct guest loads are allowed
/// (mapped, readable, and not pending GPU read-back).
pub const TABLE_FAST_READ_BIT: u32 = 63;

/// Bit index in [`AddressSpace::fast_table`] entries set when direct guest stores are allowed
/// (mapped, writable, and neither write-watched nor pending GPU read-back).
pub const TABLE_FAST_WRITE_BIT: u32 = 62;

const TABLE_FAST_READ: u64 = 1 << TABLE_FAST_READ_BIT;
const TABLE_FAST_WRITE: u64 = 1 << TABLE_FAST_WRITE_BIT;

fn entry(physical: PAddr, permission: Permission, access: Access) -> u64 {
    let bit = |allowed, bit| if allowed { bit } else { 0 };
    let fast_read = access != Access::None;
    let fast_write = access == Access::ReadWrite;
    (physical.0 & TABLE_PADDR_MASK)
        | MAPPED
        | bit(permission.read, READ)
        | bit(permission.write, WRITE)
        | bit(permission.execute, EXECUTE)
        | bit(fast_read, TABLE_FAST_READ)
        | bit(fast_write, TABLE_FAST_WRITE)
}

/// Pages that lie one after another in main memory and were mapped the same way.
#[derive(Clone, Copy)]
struct Extent {
    pages: u64,
    physical: PAddr,
    permission: Permission,
}

/// Is told of an address and a size.
type Listener = Box<dyn Fn(VAddr, u64) + Send + Sync>;

/// By the first page.
type Extents = BTreeMap<u64, Extent>;

/// Tier ceilings (in 4 KiB pages) for the reverse physical-page index.
const SMALL_MAX_PAGES: u64 = 64;
const MED_MAX_PAGES: u64 = 4096;

/// Tiered reverse physical-page index kept incrementally in sync with virtual extents.
/// Splitting by extent length bounds backward range scans by each tier ceiling so a single
/// large heap mapping never forces a linear scan of small extents.
#[derive(Default)]
struct Places {
    small: BTreeMap<(u64, u64), Extent>,
    med: BTreeMap<(u64, u64), Extent>,
    large: BTreeMap<(u64, u64), Extent>,
}

impl Places {
    fn tier_mut(&mut self, pages: u64) -> &mut BTreeMap<(u64, u64), Extent> {
        if pages <= SMALL_MAX_PAGES {
            &mut self.small
        } else if pages <= MED_MAX_PAGES {
            &mut self.med
        } else {
            &mut self.large
        }
    }

    fn insert(&mut self, first: u64, extent: Extent) {
        self.tier_mut(extent.pages).insert((extent.physical.page_index(), first), extent);
    }

    fn remove(&mut self, first: u64, extent: Extent) {
        self.tier_mut(extent.pages).remove(&(extent.physical.page_index(), first));
    }

    fn set_permission(&mut self, first: u64, extent: Extent) {
        if let Some(slot) =
            self.tier_mut(extent.pages).get_mut(&(extent.physical.page_index(), first))
        {
            slot.permission = extent.permission;
        }
    }

    /// Calls `f` for every part of a mapped extent overlapping `pages` in physical memory.
    fn for_each_within(&self, pages: &Range<u64>, mut f: impl FnMut(u64, Extent)) {
        if pages.start >= pages.end {
            return;
        }
        let from = pages.start;
        let to = pages.end;
        let mut visit = |&(page, first): &(u64, u64), &extent: &Extent| {
            let start = page.max(from);
            let end = (page + extent.pages).min(to);
            if let Some(len) = end.checked_sub(start)
                && len != 0
            {
                let physical = PAddr(start * PAGE_SIZE);
                let part = Extent { pages: len, physical, ..extent };
                f(first + (start - page), part);
            }
        };
        for (key, extent) in self
            .small
            .range(..(to, 0))
            .rev()
            .take_while(|&(&(page, _), _)| page.saturating_add(SMALL_MAX_PAGES) > from)
        {
            visit(key, extent);
        }
        for (key, extent) in self
            .med
            .range(..(to, 0))
            .rev()
            .take_while(|&(&(page, _), _)| page.saturating_add(MED_MAX_PAGES) > from)
        {
            visit(key, extent);
        }
        for (key, extent) in self.large.range(..(to, 0)).rev() {
            visit(key, extent);
        }
    }
}

#[derive(Default)]
struct Mappings {
    by_virt: Extents,
    places: Places,
}

impl Mappings {
    fn insert(&mut self, first: u64, extent: Extent) {
        self.by_virt.insert(first, extent);
        self.places.insert(first, extent);
    }

    fn remove(&mut self, first: u64) {
        if let Some(extent) = self.by_virt.remove(&first) {
            self.places.remove(first, extent);
        }
    }

    fn set_permission(&mut self, first: u64, permission: Permission) -> Extent {
        let extent = self.by_virt.get_mut(&first).expect("an extent that was found");
        extent.permission = permission;
        let extent = *extent;
        self.places.set_permission(first, extent);
        extent
    }

    /// Splits extents so that whole ones cover `range`, and gives their first pages.
    fn cut_out(&mut self, range: &Range<u64>) -> Result<Vec<u64>, MapError> {
        let start =
            self.by_virt.range(..=range.start).next_back().map_or(range.start, |(&first, _)| first);
        let mut covered = range.start;
        for (&first, extent) in self.by_virt.range(start..range.end) {
            if first > covered {
                break;
            }
            covered = covered.max(first + extent.pages);
        }
        // An extent that ends before the range covers nothing of it.
        if covered < range.end {
            return Err(MapError::NotMapped);
        }
        for at in [range.start, range.end] {
            let Some((&first, extent)) = self.by_virt.range_mut(..at).next_back() else {
                continue;
            };
            let left = at - first;
            if left < extent.pages {
                let old = *extent;
                let physical = old.physical.add(left * PAGE_SIZE);
                let right = Extent { pages: old.pages - left, physical, ..old };
                extent.pages = left;
                let left_extent = *extent;
                self.by_virt.insert(at, right);
                self.places.remove(first, old);
                self.places.insert(first, left_extent);
                self.places.insert(at, right);
            }
        }
        Ok(self.by_virt.range(range.clone()).map(|(&first, _)| first).collect())
    }
}

pub(super) struct Inner {
    memory: PhysicalMemory,
    limit: u64,
    /// For accesses. It is changed only with the lock on `mappings`, and read without it.
    table: Table<AtomicU64>,
    mappings: RwLock<Mappings>,
    view: OnceLock<View>,
    /// Whether this address space has registered with `memory.tracker()`.
    tracker_registered: AtomicBool,
    /// Whether generated code reads `TABLE_FAST_READ`/`TABLE_FAST_WRITE` bits from `table`.
    fast_table_active: AtomicBool,
    listeners: RwLock<Vec<Listener>>,
}

/// A process's address space: a handle that is cheap to clone.
#[derive(Clone)]
pub struct AddressSpace(Arc<Inner>);

impl AddressSpace {
    /// An empty address space of 2^`bits` bytes (39 for the console's applications).
    #[must_use]
    pub fn new(memory: PhysicalMemory, bits: u32) -> Self {
        assert!(memory.size() <= (1_u64 << 40), "physical memory exceeds 40-bit table entry range");
        let limit = 1 << bits;
        Self(Arc::new(Inner {
            memory,
            limit,
            table: Table::new((limit / PAGE_SIZE) as usize),
            mappings: RwLock::default(),
            view: OnceLock::new(),
            tracker_registered: AtomicBool::new(false),
            fast_table_active: AtomicBool::new(false),
            listeners: RwLock::default(),
        }))
    }

    /// The main memory that it maps.
    #[must_use]
    pub fn memory(&self) -> &PhysicalMemory {
        &self.0.memory
    }

    /// Maps `size` bytes of main memory at `physical`. The same memory can be mapped more than once.
    pub fn map(
        &self,
        at: VAddr,
        physical: PAddr,
        size: u64,
        permission: Permission,
    ) -> Result<(), MapError> {
        let range = self.pages_of(at, size)?;
        if !physical.is_aligned(PAGE_SIZE) {
            return Err(MapError::Unaligned);
        }
        if !self.0.memory.contains(physical, size) {
            return Err(MapError::OutOfRange);
        }
        let _protection = self.0.memory.tracker().protection();
        let mut mappings = self.0.write();
        let before = mappings.by_virt.range(..range.end).next_back();
        if before.is_some_and(|(first, extent)| first + extent.pages > range.start) {
            return Err(MapError::Occupied);
        }
        let extent = Extent { pages: range.end - range.start, physical, permission };
        mappings.insert(range.start, extent);
        self.0.fill_table(range.start, extent);
        self.0.show(range.start, extent, true);
        Ok(())
    }

    /// Takes a mapping away. Every page has to be mapped.
    pub fn unmap(&self, at: VAddr, size: u64) -> Result<(), MapError> {
        let range = self.pages_of(at, size)?;
        let mut mappings = self.0.write();
        for first in mappings.cut_out(&range)? {
            mappings.remove(first);
        }
        for slot in &self.0.table[range.start as usize..range.end as usize] {
            slot.store(0, Ordering::Release);
        }
        if let Some(view) = self.0.view.get() {
            #[cfg(not(target_os = "macos"))]
            view.unmap(at.0, size);
            #[cfg(target_os = "macos")]
            {
                let start_hpage = range.start / GUEST_PAGES_PER_HOST;
                let end_hpage = range.end.div_ceil(GUEST_PAGES_PER_HOST);
                view.unmap(
                    start_hpage * HOST_PAGE_SIZE,
                    (end_hpage - start_hpage) * HOST_PAGE_SIZE,
                );
            }
        }
        drop(mappings);
        self.0.tell(at, size);
        Ok(())
    }

    /// Changes what a mapping allows. Every page has to be mapped.
    pub fn protect(&self, at: VAddr, size: u64, permission: Permission) -> Result<(), MapError> {
        let range = self.pages_of(at, size)?;
        let protection = self.0.memory.tracker().protection();
        let mut mappings = self.0.write();
        for first in mappings.cut_out(&range)? {
            let extent = mappings.set_permission(first, permission);
            self.0.fill_table(first, extent);
            self.0.show(first, extent, false);
        }
        drop(mappings);
        drop(protection);
        self.0.tell(at, size);
        Ok(())
    }

    /// The mapping that `at` is in, as far as it goes on without a break, from `at`'s page.
    #[must_use]
    pub fn region(&self, at: VAddr) -> Option<Region> {
        let at = untag(at);
        let mappings = self.0.mappings.read().expect("no panic under the lock");
        let page = at.page_index();
        let (&first, extent) = mappings.by_virt.range(..=page).next_back()?;
        if first + extent.pages <= page {
            return None;
        }
        let physical = extent.physical.add((page - first) * PAGE_SIZE);
        let mut end = first + extent.pages;
        for (&next, more) in mappings.by_virt.range(end..) {
            let follows = physical.add((next - page) * PAGE_SIZE) == more.physical;
            if next != end || !follows || more.permission != extent.permission {
                break;
            }
            end += more.pages;
        }
        let size = (end - page) * PAGE_SIZE;
        Some(Region { start: at.page(), size, physical, permission: extent.permission })
    }

    /// Where `at` is in main memory, whatever is allowed there.
    #[must_use]
    pub fn translate(&self, at: VAddr) -> Option<PAddr> {
        let at = untag(at);
        let entry = self.0.table.get(at.page_index() as usize)?.load(Ordering::Acquire);
        (entry != 0).then(|| PAddr((entry & TABLE_PADDR_MASK) | at.page_offset()))
    }

    /// The address of a fault without its top byte, when that byte is not 0 and memory is mapped there without it. Then the
    /// program relies on a processor that ignores the byte, as for a tag.
    #[must_use]
    pub fn tagged(&self, fault: Fault) -> Option<VAddr> {
        let address = VAddr(fault.address.0 & (u64::MAX >> 8));
        (address != fault.address && self.translate(address).is_some()).then_some(address)
    }

    /// Copies from guest memory, as a load of the guest would. Nothing is copied after the first fault.
    pub fn copy_out(&self, at: VAddr, out: &mut [u8]) -> Result<(), Fault> {
        self.each_page(at, out.len(), FaultKind::Read, |physical, range| {
            self.0.memory.tracker().before_guest_access(physical);
            self.0.memory.copy_out(physical, &mut out[range]);
        })
    }

    /// Copies to guest memory, as a store of the guest would. Nothing is copied after the first fault.
    pub fn copy_in(&self, at: VAddr, data: &[u8]) -> Result<(), Fault> {
        self.each_page(at, data.len(), FaultKind::Write, |physical, range| {
            self.0.memory.tracker().before_guest_access(physical);
            self.0.memory.copy_in(physical, &data[range]);
            self.0.memory.tracker().after_guest_write(physical);
        })
    }

    /// Whether `size` bytes can be accessed for `kind`, without doing it.
    #[inline]
    pub fn check(&self, at: VAddr, size: usize, kind: FaultKind) -> Result<(), Fault> {
        if in_one_page(at, size) {
            return self.find(at, kind).map(|_| ());
        }
        self.each_page(at, size, kind, |_, _| {})
    }

    /// Reads one value.
    #[inline]
    pub fn read<T: Pod>(&self, at: VAddr) -> Result<T, Fault> {
        if in_one_page(at, size_of::<T>()) {
            let physical = self.find(at, FaultKind::Read)?;
            self.0.memory.tracker().before_guest_access(physical);
            return Ok(self.0.memory.shared().load(physical.0));
        }
        let mut value = T::zeroed();
        self.copy_out(at, bytemuck::bytes_of_mut(&mut value))?;
        Ok(value)
    }

    /// Writes one value.
    #[inline]
    pub fn write<T: Pod>(&self, at: VAddr, value: T) -> Result<(), Fault> {
        if in_one_page(at, size_of::<T>()) {
            let physical = self.find(at, FaultKind::Write)?;
            self.0.memory.tracker().before_guest_access(physical);
            self.0.memory.shared().store(physical.0, value);
            self.0.memory.tracker().after_guest_write(physical);
            return Ok(());
        }
        self.copy_in(at, bytemuck::bytes_of(&value))
    }

    /// Reads instructions: the pages have to allow it.
    #[inline]
    pub fn fetch(&self, at: VAddr, out: &mut [u8]) -> Result<(), Fault> {
        if out.len() == 4 && in_one_page(at, 4) {
            let physical = self.find(at, FaultKind::Execute)?;
            out.copy_from_slice(&self.0.memory.shared().load::<[u8; 4]>(physical.0));
            return Ok(());
        }
        self.each_page(at, out.len(), FaultKind::Execute, |physical, range| {
            self.0.memory.copy_out(physical, &mut out[range]);
        })
    }

    /// Reads an 8-byte value if every byte lies within one mapped, readable, non-writable page
    /// with no pending GPU read-back (e.g. `.rodata` or RELRO `.got.plt`). Any `unmap` or
    /// `protect` of that page notifies [`Self::on_change`] listeners.
    #[inline]
    #[must_use]
    pub fn fetch_ro_u64(&self, at: VAddr) -> Option<u64> {
        let at = untag(at);
        if !in_one_page(at, 8) {
            return None;
        }
        let entry = self.0.table.get(at.page_index() as usize)?.load(Ordering::Acquire);
        const RO_FAST: u64 = MAPPED | READ | TABLE_FAST_READ;
        if (entry & (MAPPED | READ | WRITE | TABLE_FAST_READ)) != RO_FAST {
            return None;
        }
        let physical = (entry & TABLE_PADDR_MASK) | at.page_offset();
        Some(self.0.memory.shared().load::<u64>(physical))
    }

    /// Writes `new` when the value is `expected`, as one operation, and returns what was there.
    /// It worked when that is `expected`, and then all marks there have ended.
    ///
    /// Follows ARMv8.4-A `FEAT_LSE2`: 1/2/4/8-byte atomic exchanges never alignment-fault (including
    /// across 16-byte granule or 4 KiB page boundaries), while 16-byte exchanges require 16-byte alignment.
    pub fn compare_exchange<T: Atomic>(&self, at: VAddr, expected: T, new: T) -> Result<T, Fault> {
        let size = size_of::<T>();
        if size == 16 {
            return self
                .exchange(at, expected, new, |monitor, physical| Some(monitor.hold(physical)))
                .map(|found| found.expect("it does not depend on a mark"));
        }
        let memory = &self.0.memory;
        if in_one_page(at, size) {
            let physical = self.find(at, FaultKind::Write)?;
            memory.tracker().before_guest_access(physical);
            let found = memory.shared().load::<T>(physical.0);
            if found != expected {
                return Ok(found);
            }
            let (mut h0, mut h1) =
                memory.monitor().hold_range(physical, physical.add(size as u64 - 1));
            let found = memory.shared().compare_exchange(physical.0, expected, new);
            if found == expected {
                h0.written();
                if let Some(h1) = &mut h1 {
                    h1.written();
                }
                drop((h0, h1));
                memory.tracker().after_guest_write(physical);
            }
            return Ok(found);
        }
        // Unaligned 2/4/8-byte atomic crossing a 4 KiB page boundary: validate both pages first.
        let p0 = self.find(at, FaultKind::Write)?;
        let n0 = (PAGE_SIZE - p0.page_offset()) as usize;
        let p1 = self.find(at.add(n0 as u64), FaultKind::Write)?;
        memory.tracker().before_guest_access(p0);
        memory.tracker().before_guest_access(p1);
        let _guard = memory.cross_page_lock();
        let (mut h0, mut h1) = memory.monitor().hold_range(p0, p1);
        let mut found = T::zeroed();
        let found_bytes = bytemuck::bytes_of_mut(&mut found);
        memory.shared().copy_out(p0.0, &mut found_bytes[..n0]);
        memory.shared().copy_out(p1.0, &mut found_bytes[n0..size]);
        if found == expected {
            let new_bytes = bytemuck::bytes_of(&new);
            memory.shared().copy_in(p0.0, &new_bytes[..n0]);
            memory.shared().copy_in(p1.0, &new_bytes[n0..size]);
            h0.written();
            if let Some(h1) = &mut h1 {
                h1.written();
            }
            drop((h0, h1, _guard));
            memory.tracker().after_guest_write(p0);
            memory.tracker().after_guest_write(p1);
        }
        Ok(found)
    }

    /// Reads a value, and marks it for [`AddressSpace::store_exclusive`].
    pub fn load_exclusive<T: Atomic>(&self, at: VAddr) -> Result<(T, Mark), Fault> {
        if !at.is_aligned(size_of::<T>() as u64) {
            return Err(Fault { address: at, kind: FaultKind::Unaligned });
        }
        let mark = self.0.memory.monitor().mark(self.find(at, FaultKind::Read)?);
        Ok((self.read(at)?, mark))
    }

    /// Writes `new` when nothing else was written there since the mark, and says whether it did. `loaded` is what
    /// [`AddressSpace::load_exclusive`] read: a plain store of another thread is only seen by it.
    pub fn store_exclusive<T: Atomic>(
        &self,
        at: VAddr,
        mark: Mark,
        loaded: T,
        new: T,
    ) -> Result<bool, Fault> {
        let found = self.exchange(at, loaded, new, |monitor, at| monitor.hold_marked(at, mark))?;
        Ok(found == Some(loaded))
    }

    /// `hold` takes the entry of the monitor. Without one, nothing is done.
    #[inline]
    fn exchange<T: Atomic>(
        &self,
        at: VAddr,
        expected: T,
        new: T,
        hold: impl for<'a> FnOnce(&'a Monitor, PAddr) -> Option<Held<'a>>,
    ) -> Result<Option<T>, Fault> {
        if !at.is_aligned(size_of::<T>() as u64) {
            return Err(Fault { address: at, kind: FaultKind::Unaligned });
        }
        let physical = self.find(at, FaultKind::Write)?;
        let memory = &self.0.memory;
        // This can wait for the renderer, so nothing is held yet.
        memory.tracker().before_guest_access(physical);
        // Cores that wait for a lock try again and again. While it is taken they write nothing, and need no version, for
        // which the one that has the lock would have to wait. A read of 16 bytes can be in two parts.
        if size_of::<T>() <= 8 {
            let found = memory.shared().load::<T>(physical.0);
            if found != expected {
                return Ok(Some(found));
            }
        }
        let Some(mut held) = hold(memory.monitor(), physical) else { return Ok(None) };
        let found = memory.shared().compare_exchange(physical.0, expected, new);
        if found == expected {
            held.written();
            drop(held);
            memory.tracker().after_guest_write(physical);
        }
        Ok(Some(found))
    }

    /// Calls `listener` after memory is unmapped or its permission changes, before that call returns. It is for those
    /// who keep something that they made from code.
    pub fn on_change(&self, listener: impl Fn(VAddr, u64) + Send + Sync + 'static) {
        let mut all = self.0.listeners.write().unwrap_or_else(PoisonError::into_inner);
        all.push(Box::new(listener));
    }

    fn register_with_tracker(&self, protection: &mut Protection<'_>) {
        if !self.0.tracker_registered.swap(true, Ordering::AcqRel) {
            self.0.memory.tracker().add_view(protection, Arc::downgrade(&self.0));
        }
    }

    /// Where address 0 of the guest is in the host, for generated code that accesses guest memory directly.
    ///
    /// The host faults where the guest may not do the access, and also where the [`Tracker`](super::Tracker) has to be
    /// told of it. After a fault, do the access with the functions here: they tell it, or return the guest's fault.
    /// Pages that only allow execution cannot be read here. For 128 KB on both sides of it every access faults.
    ///
    /// The address is valid for as long as this address space, and only for instructions that Rust does not see.
    #[must_use]
    pub fn host_view(&self) -> *mut u8 {
        if let Some(view) = self.0.view.get() {
            return view.base();
        }
        // Under one lock, so that a change of the tracker's state comes here, or was before and is seen below.
        let tracker = self.0.memory.tracker();
        let mut protection = tracker.protection();
        self.register_with_tracker(&mut protection);
        let mappings = self.0.write();
        if self.0.view.set(View::new(self.0.limit)).is_ok() {
            #[cfg(not(target_os = "macos"))]
            for (&first, &extent) in &mappings.by_virt {
                self.0.show(first, extent, true);
            }
            #[cfg(target_os = "macos")]
            {
                let mut next_hpage = 0_u64;
                for (&first, &extent) in &mappings.by_virt {
                    let start = (first / GUEST_PAGES_PER_HOST).max(next_hpage);
                    let end = (first + extent.pages).div_ceil(GUEST_PAGES_PER_HOST);
                    if start < end {
                        self.0.sync_host_pages(start..end, true);
                        next_hpage = end;
                    }
                }
            }
        }
        self.0.view.get().expect("a view").base()
    }

    /// Pointer to the flat 4 KiB guest page table (`1 << (bits - 12)` `AtomicU64` entries) for
    /// inline software-TLB lookups in generated code.
    ///
    /// Each entry stores the 4 KiB-aligned physical page address in bits `12..40`
    /// (`entry & 0x0000_00ff_ffff_f000`), [`TABLE_FAST_READ_BIT`] (bit 63) when direct loads are
    /// allowed, and [`TABLE_FAST_WRITE_BIT`] (bit 62) when direct stores are allowed. Calling this
    /// registers the address space with [`Tracker`](super::Tracker) and synchronizes existing
    /// entries so the fast bits stay exact across write-watching and GPU read-back transitions.
    #[must_use]
    pub fn fast_table(&self) -> *const AtomicU64 {
        if !self.0.fast_table_active.load(Ordering::Acquire) {
            let tracker = self.0.memory.tracker();
            let mut protection = tracker.protection();
            let mappings = self.0.write();
            if !self.0.fast_table_active.load(Ordering::Relaxed) {
                self.register_with_tracker(&mut protection);
                for (&first, &extent) in &mappings.by_virt {
                    self.0.fill_table(first, extent);
                }
                self.0.fast_table_active.store(true, Ordering::Release);
            }
        }
        self.0.table.as_ptr()
    }

    /// Base host pointer of the single contiguous guest main memory mapping paired with
    /// [`AddressSpace::fast_table`].
    ///
    /// Valid for the lifetime of this address space, and only for instructions that Rust does not see.
    #[must_use]
    pub fn phys_base(&self) -> *mut u8 {
        self.0.memory.shared().base()
    }

    /// The versions for exclusive accesses: that of an address is at its offset in its page, divided by 16. Generated code
    /// that exchanges something has to do what [`Version`] says.
    #[must_use]
    pub fn versions(&self) -> &[Version] {
        self.0.memory.monitor().versions()
    }

    fn pages_of(&self, at: VAddr, size: u64) -> Result<Range<u64>, MapError> {
        if size == 0 || !at.is_aligned(PAGE_SIZE) || !size.is_multiple_of(PAGE_SIZE) {
            return Err(MapError::Unaligned);
        }
        match at.0.checked_add(size) {
            Some(end) if end <= self.0.limit => Ok(at.page_index()..end / PAGE_SIZE),
            _ => Err(MapError::OutOfRange),
        }
    }

    /// Where an address is in main memory, when it allows the access.
    #[inline(always)]
    fn find(&self, address: VAddr, kind: FaultKind) -> Result<PAddr, Fault> {
        let needed = match kind {
            FaultKind::Read => READ,
            FaultKind::Execute => EXECUTE,
            FaultKind::Write | FaultKind::Unaligned => WRITE,
        };
        let untagged = untag(address);
        match self.0.table.get(untagged.page_index() as usize) {
            Some(slot) => {
                let entry = slot.load(Ordering::Acquire);
                if entry & needed != 0 {
                    return Ok(PAddr((entry & TABLE_PADDR_MASK) | untagged.page_offset()));
                }
                Err(Fault { address, kind })
            }
            None => Err(Fault { address, kind }),
        }
    }

    fn each_page(
        &self,
        at: VAddr,
        size: usize,
        kind: FaultKind,
        mut f: impl FnMut(PAddr, Range<usize>),
    ) -> Result<(), Fault> {
        let mut done = 0;
        while done < size {
            let address = at.add(done as u64);
            let physical = self.find(address, kind)?;
            let count = (PAGE_SIZE - address.page_offset()).min((size - done) as u64) as usize;
            f(physical, done..done + count);
            done += count;
        }
        Ok(())
    }
}

/// Strips the ARMv8 top byte (bits 63:56) for EL0 Top-Byte Ignore (TBI0).
#[inline(always)]
fn untag(at: VAddr) -> VAddr {
    VAddr(at.0 & (u64::MAX >> 8))
}

#[inline(always)]
fn in_one_page(at: VAddr, size: usize) -> bool {
    at.page_offset() + size as u64 <= PAGE_SIZE && size != 0
}

impl Inner {
    /// The mappings, to be changed.
    fn write(&self) -> RwLockWriteGuard<'_, Mappings> {
        self.mappings.write().expect("no panic under the lock")
    }

    fn tell(&self, at: VAddr, size: u64) {
        let all = self.listeners.read().unwrap_or_else(PoisonError::into_inner);
        all.iter().for_each(|listener| listener(at, size));
    }

    fn fill_table(&self, first: u64, extent: Extent) {
        let tracker = self.memory.tracker();
        let base_page = extent.physical.page_index();
        let mut phys = extent.physical;
        for (i, slot) in
            self.table[first as usize..(first + extent.pages) as usize].iter().enumerate()
        {
            let access = tracker.access(base_page + i as u64, extent.permission);
            slot.store(entry(phys, extent.permission, access), Ordering::Release);
            phys = phys.add(PAGE_SIZE);
        }
    }

    /// Brings the view in line with an extent. The caller has the lock, and that of [`Tracker::protection`](super::Tracker).
    #[cfg(not(target_os = "macos"))]
    fn show(&self, first: u64, extent: Extent, map: bool) {
        let Some(view) = self.view.get() else { return };
        let tracker = self.memory.tracker();
        let page = extent.physical.page_index();
        let mut done = 0;
        while done < extent.pages {
            let access = tracker.access(page + done, extent.permission);
            let same = (page + done..page + extent.pages)
                .take_while(|&page| tracker.access(page, extent.permission) == access);
            // Whoever changes the state between the two looks waits for the lock, and brings the view in line then.
            let count = (same.count() as u64).max(1);
            let (at, size) = ((first + done) * PAGE_SIZE, count * PAGE_SIZE);
            if map {
                let offset = extent.physical.0 + done * PAGE_SIZE;
                view.map(at, size, self.memory.shared(), offset, access);
            } else {
                view.protect(at, size, access);
            }
            done += count;
        }
    }

    /// Brings the 16 KiB-page host view in line with an extent on Apple Silicon macOS.
    /// The caller holds `extents` and [`Tracker::protection`](super::Tracker).
    #[cfg(target_os = "macos")]
    fn show(&self, first: u64, extent: Extent, map: bool) {
        let start_hpage = first / GUEST_PAGES_PER_HOST;
        let end_hpage = (first + extent.pages).div_ceil(GUEST_PAGES_PER_HOST);
        self.sync_host_pages(start_hpage..end_hpage, map);
    }

    /// Evaluates whether 16 KiB host page `hpage` can be directly mapped into `View`: all 4
    /// constituent 4 KiB guest pages must be mapped to 4 contiguous 4 KiB physical pages starting
    /// at a 16 KiB-aligned physical address. Returns `Some((phys_base, access))` with `access` as
    /// the intersection of the 4 pages' effective permissions and tracker states, or `None` if
    /// the host page must stay anonymous `PROT_NONE`.
    #[cfg(target_os = "macos")]
    fn host_page_state(&self, hpage: u64) -> Option<(u64, Access)> {
        let v0 = (hpage * GUEST_PAGES_PER_HOST) as usize;
        if v0 + (GUEST_PAGES_PER_HOST as usize) > self.table.len() {
            return None;
        }
        let entries = [
            self.table[v0].load(Ordering::Acquire),
            self.table[v0 + 1].load(Ordering::Acquire),
            self.table[v0 + 2].load(Ordering::Acquire),
            self.table[v0 + 3].load(Ordering::Acquire),
        ];
        if entries.iter().any(|&e| e & MAPPED == 0) {
            return None;
        }
        let p0 = entries[0] & TABLE_PADDR_MASK;
        if !p0.is_multiple_of(HOST_PAGE_SIZE) {
            return None;
        }
        for (i, &e) in entries.iter().enumerate().skip(1) {
            if (e & TABLE_PADDR_MASK) != p0 + (i as u64) * PAGE_SIZE {
                return None;
            }
        }
        let tracker = self.memory.tracker();
        let mut combined = Access::ReadWrite;
        for (i, &e) in entries.iter().enumerate() {
            let perm = Permission {
                read: e & READ != 0,
                write: e & WRITE != 0,
                execute: e & EXECUTE != 0,
            };
            let page_access = tracker.access((p0 / PAGE_SIZE) + i as u64, perm);
            combined = combined.intersect(page_access);
            if combined == Access::None {
                break;
            }
        }
        Some((p0, combined))
    }

    /// Synchronizes 16 KiB host pages in `hpages` with `self.table` and the tracker.
    ///
    /// When `map` is true, eligible host pages are mapped (coalescing contiguous runs with
    /// matching physical addresses and protections). When `map` is false, only already-eligible
    /// backed host pages have their protections updated; ineligible host pages stay `PROT_NONE`.
    #[cfg(target_os = "macos")]
    fn sync_host_pages(&self, hpages: Range<u64>, map: bool) {
        let Some(view) = self.view.get() else { return };
        let mut h = hpages.start;
        while h < hpages.end {
            let Some((p0, access)) = self.host_page_state(h) else {
                h += 1;
                continue;
            };
            let mut count = 1_u64;
            while h + count < hpages.end {
                let Some((pn, next_access)) = self.host_page_state(h + count) else {
                    break;
                };
                if next_access != access {
                    break;
                }
                if map && pn != p0 + count * HOST_PAGE_SIZE {
                    break;
                }
                count += 1;
            }
            let (at, size) = (h * HOST_PAGE_SIZE, count * HOST_PAGE_SIZE);
            if map {
                view.map(at, size, self.memory.shared(), p0, access);
            } else {
                view.protect(at, size, access);
            }
            h += count;
        }
    }

    /// Allows this in the view and fast page table, where these pages of main memory are and the
    /// mapping allows it, too.
    pub(super) fn protect_view(&self, pages: Range<u64>, access: Access, tightening: bool) {
        let view = self.view.get();
        let update_table = self.fast_table_active.load(Ordering::Acquire);
        if view.is_none() && !update_table {
            return;
        }
        // A mapping that is made or changed waits for the caller's lock, and one that goes away for this one.
        let mappings = self.mappings.read().expect("no panic under the lock");
        let tracker = self.memory.tracker();
        mappings.places.for_each_within(&pages, |first, part| {
            // When tightening write-watch (`Read`), a mapping that already forbids writes needs no
            // `mprotect` syscall or fast-table rewrite (its pages already deny writes, and none in
            // this run are `SHUT` since `tighten` groups `SHUT` pages under `Access::None`).
            if tightening && access == Access::Read && !part.permission.write {
                return;
            }
            if update_table {
                let base_page = part.physical.page_index();
                let mut phys = part.physical;
                let mut changed = false;
                for (i, slot) in
                    self.table[first as usize..(first + part.pages) as usize].iter().enumerate()
                {
                    let effective = tracker.access(base_page + i as u64, part.permission);
                    let next_entry = entry(phys, part.permission, effective);
                    if slot.load(Ordering::Relaxed) != next_entry {
                        slot.store(next_entry, Ordering::Release);
                        changed = true;
                    }
                    phys = phys.add(PAGE_SIZE);
                }
                if changed {
                    std::sync::atomic::fence(Ordering::SeqCst);
                }
            }
            if let Some(view) = view {
                #[cfg(not(target_os = "macos"))]
                view.protect(
                    first * PAGE_SIZE,
                    part.pages * PAGE_SIZE,
                    access.within(part.permission),
                );
                #[cfg(target_os = "macos")]
                {
                    let _ = (view, access);
                    let start_hpage = first / GUEST_PAGES_PER_HOST;
                    let end_hpage = (first + part.pages).div_ceil(GUEST_PAGES_PER_HOST);
                    self.sync_host_pages(start_hpage..end_hpage, false);
                }
            }
        });
    }
}
