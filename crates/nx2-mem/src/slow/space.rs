//! A process's address space.

use std::collections::BTreeMap;
use std::sync::atomic::Ordering;
use std::sync::{Arc, RwLock};

use bytemuck::Pod;
use nx2_types::{PAGE_SIZE, PAddr, VAddr};

use super::PhysicalMemory;
use crate::monitor::{Held, Mark, Monitor};
use crate::types::{Atomic, Fault, FaultKind, MapError, Permission, Region};

struct Inner {
    memory: PhysicalMemory,
    limit: u64,
    pages: RwLock<BTreeMap<u64, (PAddr, Permission)>>,
}

/// A process's address space: a handle that is cheap to clone.
#[derive(Clone)]
pub struct AddressSpace(Arc<Inner>);

impl AddressSpace {
    /// An empty address space of 2^`bits` bytes (39 for the console's applications).
    #[must_use]
    pub fn new(memory: PhysicalMemory, bits: u32) -> Self {
        Self(Arc::new(Inner { memory, limit: 1 << bits, pages: RwLock::default() }))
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
        let mut pages = self.0.pages.write().expect("no panic under the lock");
        if pages.range(range.clone()).next().is_some() {
            return Err(MapError::Occupied);
        }
        let first = range.start;
        pages.extend(
            range.map(|page| (page, (physical.add((page - first) * PAGE_SIZE), permission))),
        );
        Ok(())
    }

    /// Takes a mapping away. Every page has to be mapped.
    pub fn unmap(&self, at: VAddr, size: u64) -> Result<(), MapError> {
        let range = self.pages_of(at, size)?;
        let mut pages = self.0.pages.write().expect("no panic under the lock");
        if pages.range(range.clone()).count() as u64 != range.end - range.start {
            return Err(MapError::NotMapped);
        }
        for page in range {
            pages.remove(&page);
        }
        Ok(())
    }

    /// Changes what a mapping allows. Every page has to be mapped.
    pub fn protect(&self, at: VAddr, size: u64, permission: Permission) -> Result<(), MapError> {
        let range = self.pages_of(at, size)?;
        let mut pages = self.0.pages.write().expect("no panic under the lock");
        if pages.range(range.clone()).count() as u64 != range.end - range.start {
            return Err(MapError::NotMapped);
        }
        for (_, entry) in pages.range_mut(range) {
            entry.1 = permission;
        }
        Ok(())
    }

    /// The mapping that `at` is in, as far as it goes on without a break, from `at`'s page.
    #[must_use]
    pub fn region(&self, at: VAddr) -> Option<Region> {
        let at = untag(at);
        let pages = self.0.pages.read().expect("no panic under the lock");
        let first = at.page_index();
        let &(physical, permission) = pages.get(&first)?;
        let count = pages
            .range(first..)
            .zip(0u64..)
            .take_while(|&((&page, &(p, allowed)), n)| {
                page == first + n && p == physical.add(n * PAGE_SIZE) && allowed == permission
            })
            .count() as u64;
        Some(Region { start: at.page(), size: count * PAGE_SIZE, physical, permission })
    }

    /// Where `at` is in main memory, whatever is allowed there.
    #[must_use]
    pub fn translate(&self, at: VAddr) -> Option<PAddr> {
        let at = untag(at);
        let pages = self.0.pages.read().expect("no panic under the lock");
        Some(pages.get(&at.page_index())?.0.add(at.page_offset()))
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
            self.0.memory.tracker().before_guest_read(physical);
            self.0.memory.copy_out(physical, &mut out[range]);
        })
    }

    /// Copies to guest memory, as a store of the guest would. Nothing is copied after the first fault.
    pub fn copy_in(&self, at: VAddr, data: &[u8]) -> Result<(), Fault> {
        self.each_page(at, data.len(), FaultKind::Write, |physical, range| {
            self.0.memory.tracker().before_guest_read(physical);
            self.0.memory.copy_in(physical, &data[range]);
            self.0.memory.tracker().after_guest_write(physical);
        })
    }

    /// Whether `size` bytes can be accessed for `kind`, without doing it.
    pub fn check(&self, at: VAddr, size: usize, kind: FaultKind) -> Result<(), Fault> {
        self.each_page(at, size, kind, |_, _| {})
    }

    /// Reads one value.
    pub fn read<T: Pod>(&self, at: VAddr) -> Result<T, Fault> {
        let mut value = T::zeroed();
        self.copy_out(at, bytemuck::bytes_of_mut(&mut value))?;
        Ok(value)
    }

    /// Writes one value.
    pub fn write<T: Pod>(&self, at: VAddr, value: T) -> Result<(), Fault> {
        self.copy_in(at, bytemuck::bytes_of(&value))
    }

    /// Reads instructions: the pages have to allow it.
    pub fn fetch(&self, at: VAddr, out: &mut [u8]) -> Result<(), Fault> {
        self.each_page(at, out.len(), FaultKind::Execute, |physical, range| {
            self.0.memory.copy_out(physical, &mut out[range]);
        })
    }

    /// Reads an 8-byte value if every byte lies within one mapped, readable, non-writable page.
    #[must_use]
    pub fn fetch_ro_u64(&self, at: VAddr) -> Option<u64> {
        let at = untag(at);
        if at.page_offset() + 8 > PAGE_SIZE {
            return None;
        }
        let region = self.region(at)?;
        if !region.permission.read || region.permission.write {
            return None;
        }
        let mut bytes = [0u8; 8];
        self.0.memory.copy_out(region.physical.add(at.page_offset()), &mut bytes);
        Some(u64::from_le_bytes(bytes))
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
        if at.page_offset() + size as u64 <= PAGE_SIZE {
            let physical = self.find(at, FaultKind::Write)?;
            memory.tracker().before_guest_read(physical);
            let (mut h0, mut h1) =
                memory.monitor().hold_range(physical, physical.add(size as u64 - 1));
            let found = if (physical.0 % 8) + size as u64 <= 8 {
                let page = memory.page_to_write(physical);
                let (word, shift) =
                    ((physical.page_offset() / 8) as usize, (physical.0 % 8) as usize);
                let mask = (u64::MAX >> (64 - 8 * size)) << (8 * shift);
                let place = |value: T| {
                    let mut bytes = [0; 8];
                    bytes[shift..][..size].copy_from_slice(bytemuck::bytes_of(&value));
                    u64::from_le_bytes(bytes)
                };
                let result = page[word].try_update(Ordering::SeqCst, Ordering::SeqCst, |old| {
                    (old & mask == place(expected)).then_some((old & !mask) | place(new))
                });
                let (Ok(old) | Err(old)) = result;
                let mut found = T::zeroed();
                bytemuck::bytes_of_mut(&mut found)
                    .copy_from_slice(&old.to_le_bytes()[shift..][..size]);
                found
            } else {
                let _one_at_a_time = memory.wide_lock();
                let found: T = memory.read(physical);
                if found == expected {
                    memory.write(physical, new);
                }
                found
            };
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
        memory.tracker().before_guest_read(p0);
        memory.tracker().before_guest_read(p1);
        let _one_at_a_time = memory.wide_lock();
        let (mut h0, mut h1) = memory.monitor().hold_range(p0, p1);
        let mut found = T::zeroed();
        let found_bytes = bytemuck::bytes_of_mut(&mut found);
        memory.copy_out(p0, &mut found_bytes[..n0]);
        memory.copy_out(p1, &mut found_bytes[n0..size]);
        if found == expected {
            let new_bytes = bytemuck::bytes_of(&new);
            memory.copy_in(p0, &new_bytes[..n0]);
            memory.copy_in(p1, &new_bytes[n0..size]);
            h0.written();
            if let Some(h1) = &mut h1 {
                h1.written();
            }
            drop((h0, h1, _one_at_a_time));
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
        self.check(at, size_of::<T>(), FaultKind::Read)?;
        let gone = Fault { address: at, kind: FaultKind::Read };
        let mark = self.0.memory.monitor().mark(self.translate(at).ok_or(gone)?);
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
    fn exchange<T: Atomic>(
        &self,
        at: VAddr,
        expected: T,
        new: T,
        hold: impl for<'a> Fn(&'a Monitor, PAddr) -> Option<Held<'a>>,
    ) -> Result<Option<T>, Fault> {
        let size = size_of::<T>();
        if !at.is_aligned(size as u64) {
            return Err(Fault { address: at, kind: FaultKind::Unaligned });
        }
        let (mut found, mut done) = (expected, false);
        self.each_page(at, size, FaultKind::Write, |physical, _| {
            let memory = &self.0.memory;
            memory.tracker().before_guest_read(physical);
            let Some(mut held) = hold(memory.monitor(), physical) else { return };
            done = true;
            if size == 16 {
                let _one_at_a_time = memory.wide_lock();
                found = memory.read(physical);
                if found == expected {
                    memory.write(physical, new);
                }
            } else {
                let page = memory.page_to_write(physical);
                let (word, shift) =
                    ((physical.page_offset() / 8) as usize, (physical.0 % 8) as usize);
                let mask = (u64::MAX >> (64 - 8 * size)) << (8 * shift);
                let place = |value: T| {
                    let mut bytes = [0; 8];
                    bytes[shift..][..size].copy_from_slice(bytemuck::bytes_of(&value));
                    u64::from_le_bytes(bytes)
                };
                let result = page[word].try_update(Ordering::SeqCst, Ordering::SeqCst, |old| {
                    (old & mask == place(expected)).then_some((old & !mask) | place(new))
                });
                let (Ok(old) | Err(old)) = result;
                bytemuck::bytes_of_mut(&mut found)
                    .copy_from_slice(&old.to_le_bytes()[shift..][..size]);
            }
            if found == expected {
                held.written();
                drop(held);
                memory.tracker().after_guest_write(physical);
            }
        })?;
        Ok(done.then_some(found))
    }

    fn pages_of(&self, at: VAddr, size: u64) -> Result<std::ops::Range<u64>, MapError> {
        if size == 0 || !at.is_aligned(PAGE_SIZE) || !size.is_multiple_of(PAGE_SIZE) {
            return Err(MapError::Unaligned);
        }
        match at.0.checked_add(size) {
            Some(end) if end <= self.0.limit => Ok(at.page_index()..end / PAGE_SIZE),
            _ => Err(MapError::OutOfRange),
        }
    }

    fn find(&self, address: VAddr, kind: FaultKind) -> Result<PAddr, Fault> {
        let untagged = untag(address);
        let entry = self
            .0
            .pages
            .read()
            .expect("no panic under the lock")
            .get(&untagged.page_index())
            .copied();
        let allowed = |p: Permission| match kind {
            FaultKind::Read => p.read,
            FaultKind::Execute => p.execute,
            FaultKind::Write | FaultKind::Unaligned => p.write,
        };
        let Some((page, _)) = entry.filter(|&(_, permission)| allowed(permission)) else {
            return Err(Fault { address, kind });
        };
        Ok(page.add(untagged.page_offset()))
    }

    fn each_page(
        &self,
        at: VAddr,
        size: usize,
        kind: FaultKind,
        mut f: impl FnMut(PAddr, std::ops::Range<usize>),
    ) -> Result<(), Fault> {
        let mut done = 0;
        while done < size {
            let address = at.add(done as u64);
            let physical = self.find(address, kind)?;
            let count = (PAGE_SIZE - physical.page_offset()).min((size - done) as u64) as usize;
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
