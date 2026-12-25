//! A process's address space.

use std::collections::BTreeMap;
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError, RwLock, RwLockWriteGuard};

use bytemuck::Pod;
use nx2_types::{PAGE_SIZE, PAddr, VAddr};

use super::PhysicalMemory;
use super::host::{Access, Table, View};
use crate::monitor::{Held, Mark, Monitor, Version};
use crate::types::{Atomic, Fault, FaultKind, MapError, Permission, Region};

// An entry of the table is the address of the page in main memory, with these in its low bits. 0 is not mapped.
const MAPPED: u64 = 1;
const READ: u64 = 2;
const WRITE: u64 = 4;
const EXECUTE: u64 = 8;

fn entry(physical: PAddr, permission: Permission) -> u64 {
    let bit = |allowed, bit| if allowed { bit } else { 0 };
    physical.0
        | MAPPED
        | bit(permission.read, READ)
        | bit(permission.write, WRITE)
        | bit(permission.execute, EXECUTE)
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

/// The extents in the order of their memory.
struct Places {
    /// The first page in main memory, and that of the address space.
    list: Vec<(u64, u64, Extent)>,
    /// The pages of the largest.
    longest: u64,
}

impl Places {
    fn new(extents: &Extents) -> Self {
        let mut list: Vec<_> = extents
            .iter()
            .map(|(&first, &extent)| (extent.physical.page_index(), first, extent))
            .collect();
        list.sort_unstable_by_key(|&(page, first, _)| (page, first));
        let longest = list.iter().map(|(.., extent)| extent.pages).max().unwrap_or(0);
        Self { list, longest }
    }

    /// The parts of extents that have some of these pages of main memory, each with its first page.
    fn within(&self, pages: &Range<u64>) -> impl Iterator<Item = (u64, Extent)> {
        let end = self.list.partition_point(|&(page, ..)| page < pages.end);
        let from = pages.start;
        let to = pages.end;
        let near = self.list[..end].iter().rev();
        near.take_while(move |&&(page, ..)| page + self.longest > from).filter_map(
            move |&(page, first, extent)| {
                let (start, end) = (page.max(from), (page + extent.pages).min(to));
                let physical = PAddr(start * PAGE_SIZE);
                let part = Extent { pages: end.checked_sub(start)?, physical, ..extent };
                (part.pages != 0).then_some((first + (start - page), part))
            },
        )
    }
}

pub(super) struct Inner {
    memory: PhysicalMemory,
    limit: u64,
    /// For accesses. It is changed only with the lock on `extents`, and read without it.
    table: Table<AtomicU64>,
    extents: RwLock<Extents>,
    /// The extents by where they are in main memory, once somebody asked. Every change of `extents` takes it away.
    places: Mutex<Option<Places>>,
    view: OnceLock<View>,
    listeners: RwLock<Vec<Listener>>,
}

/// A process's address space: a handle that is cheap to clone.
#[derive(Clone)]
pub struct AddressSpace(Arc<Inner>);

impl AddressSpace {
    /// An empty address space of 2^`bits` bytes (39 for the console's applications).
    #[must_use]
    pub fn new(memory: PhysicalMemory, bits: u32) -> Self {
        let limit = 1 << bits;
        Self(Arc::new(Inner {
            memory,
            limit,
            table: Table::new((limit / PAGE_SIZE) as usize),
            extents: RwLock::default(),
            places: Mutex::default(),
            view: OnceLock::new(),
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
        let mut extents = self.0.write();
        let before = extents.range(..range.end).next_back();
        if before.is_some_and(|(first, extent)| first + extent.pages > range.start) {
            return Err(MapError::Occupied);
        }
        let extent = Extent { pages: range.end - range.start, physical, permission };
        extents.insert(range.start, extent);
        self.0.fill_table(range.start, extent);
        self.0.show(range.start, extent, true);
        Ok(())
    }

    /// Takes a mapping away. Every page has to be mapped.
    pub fn unmap(&self, at: VAddr, size: u64) -> Result<(), MapError> {
        let range = self.pages_of(at, size)?;
        let mut extents = self.0.write();
        for first in cut_out(&mut extents, &range)? {
            extents.remove(&first);
        }
        for slot in &self.0.table[range.start as usize..range.end as usize] {
            slot.store(0, Ordering::Release);
        }
        if let Some(view) = self.0.view.get() {
            view.unmap(at.0, size);
        }
        drop(extents);
        self.0.tell(at, size);
        Ok(())
    }

    /// Changes what a mapping allows. Every page has to be mapped.
    pub fn protect(&self, at: VAddr, size: u64, permission: Permission) -> Result<(), MapError> {
        let range = self.pages_of(at, size)?;
        let protection = self.0.memory.tracker().protection();
        let mut extents = self.0.write();
        for first in cut_out(&mut extents, &range)? {
            let extent = extents.get_mut(&first).expect("an extent that was found");
            extent.permission = permission;
            let extent = *extent;
            self.0.fill_table(first, extent);
            self.0.show(first, extent, false);
        }
        drop(extents);
        drop(protection);
        self.0.tell(at, size);
        Ok(())
    }

    /// The mapping that `at` is in, as far as it goes on without a break, from `at`'s page.
    #[must_use]
    pub fn region(&self, at: VAddr) -> Option<Region> {
        let at = untag(at);
        let extents = self.0.extents.read().expect("no panic under the lock");
        let page = at.page_index();
        let (&first, extent) = extents.range(..=page).next_back()?;
        if first + extent.pages <= page {
            return None;
        }
        let physical = extent.physical.add((page - first) * PAGE_SIZE);
        let mut end = first + extent.pages;
        for (&next, more) in extents.range(end..) {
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
        (entry != 0).then(|| PAddr(entry & !(PAGE_SIZE - 1) | at.page_offset()))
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
        tracker.add_view(&mut protection, Arc::downgrade(&self.0));
        let extents = self.0.write();
        if self.0.view.set(View::new(self.0.limit)).is_ok() {
            for (&first, &extent) in &*extents {
                self.0.show(first, extent, true);
            }
        }
        self.0.view.get().expect("a view").base()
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
                    return Ok(PAddr(entry & !(PAGE_SIZE - 1) | untagged.page_offset()));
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

/// Splits extents so that whole ones cover `range`, and gives their first pages.
fn cut_out(extents: &mut Extents, range: &Range<u64>) -> Result<Vec<u64>, MapError> {
    let start = extents.range(..=range.start).next_back().map_or(range.start, |(&first, _)| first);
    let mut covered = range.start;
    for (&first, extent) in extents.range(start..range.end) {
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
        let Some((&first, extent)) = extents.range_mut(..at).next_back() else { continue };
        let left = at - first;
        if left < extent.pages {
            let physical = extent.physical.add(left * PAGE_SIZE);
            let right = Extent { pages: extent.pages - left, physical, ..*extent };
            extent.pages = left;
            extents.insert(at, right);
        }
    }
    Ok(extents.range(range.clone()).map(|(&first, _)| first).collect())
}

impl Inner {
    /// The extents, to be changed.
    fn write(&self) -> RwLockWriteGuard<'_, Extents> {
        let extents = self.extents.write().expect("no panic under the lock");
        *self.places.lock().unwrap_or_else(PoisonError::into_inner) = None;
        extents
    }

    fn tell(&self, at: VAddr, size: u64) {
        let all = self.listeners.read().unwrap_or_else(PoisonError::into_inner);
        all.iter().for_each(|listener| listener(at, size));
    }

    fn fill_table(&self, first: u64, extent: Extent) {
        let mut value = entry(extent.physical, extent.permission);
        for slot in &self.table[first as usize..(first + extent.pages) as usize] {
            slot.store(value, Ordering::Release);
            value += PAGE_SIZE;
        }
    }

    /// Brings the view in line with an extent. The caller has the lock, and that of [`Tracker::protection`](super::Tracker).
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

    /// Allows this in the view, where these pages of main memory are and the mapping allows it, too.
    pub(super) fn protect_view(&self, pages: Range<u64>, access: Access) {
        let Some(view) = self.view.get() else { return };
        // A mapping that is made or changed waits for the caller's lock, and one that goes away for this one.
        let extents = self.extents.read().expect("no panic under the lock");
        let mut places = self.places.lock().unwrap_or_else(PoisonError::into_inner);
        for (first, part) in places.get_or_insert_with(|| Places::new(&extents)).within(&pages) {
            view.protect(first * PAGE_SIZE, part.pages * PAGE_SIZE, access.within(part.permission));
        }
    }
}
