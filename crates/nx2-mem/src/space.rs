//! A process's address space.

use std::collections::BTreeMap;
use std::sync::atomic::Ordering;
use std::sync::{Arc, RwLock};

use bytemuck::Pod;
use nx2_types::{PAGE_SIZE, PAddr, VAddr};

use crate::physical::PhysicalMemory;

/// What a mapping allows.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Permission {
    /// Loads.
    pub read: bool,
    /// Stores.
    pub write: bool,
    /// Instruction fetches.
    pub execute: bool,
}

impl Permission {
    /// Nothing.
    pub const NONE: Self = Self { read: false, write: false, execute: false };
    /// Loads only.
    pub const R: Self = Self { read: true, write: false, execute: false };
    /// Loads and stores.
    pub const RW: Self = Self { read: true, write: true, execute: false };
    /// Loads and instruction fetches.
    pub const RX: Self = Self { read: true, write: false, execute: true };
}

/// What an access wanted to do.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FaultKind {
    /// A load.
    Read,
    /// A store or an exchange.
    Write,
    /// An instruction fetch.
    Execute,
    /// An exchange or exclusive access at an address that is not a multiple of its size.
    Unaligned,
}

/// An access that the address space does not allow.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fault {
    /// The first address that could not be used.
    pub address: VAddr,
    /// What it was for.
    pub kind: FaultKind,
}

/// A mapping that cannot be made or changed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MapError {
    /// An address or the size is not a multiple of the page size, or the size is zero.
    Unaligned,
    /// Part of it is outside of the address space or of main memory.
    OutOfRange,
    /// Part of the range is mapped already.
    Occupied,
    /// Part of the range is not mapped.
    NotMapped,
}

/// A stretch of pages that lie one after another in memory and have the same permission.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Region {
    /// The first address.
    pub start: VAddr,
    /// Bytes.
    pub size: u64,
    /// Where the first page is in main memory.
    pub physical: PAddr,
    /// What is allowed.
    pub permission: Permission,
}

/// A value that can be exchanged in one operation: 1, 2, 4, 8 or 16 bytes.
pub trait Atomic: Pod + PartialEq {}
impl Atomic for u8 {}
impl Atomic for u16 {}
impl Atomic for u32 {}
impl Atomic for u64 {}
impl Atomic for u128 {}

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
        let pages = self.0.pages.read().expect("no panic under the lock");
        Some(pages.get(&at.page_index())?.0.add(at.page_offset()))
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

    /// Writes `new` when the value is `expected`, as one operation, and returns what was there.
    /// It worked when that is `expected`.
    pub fn compare_exchange<T: Atomic>(&self, at: VAddr, expected: T, new: T) -> Result<T, Fault> {
        let size = size_of::<T>();
        if !at.is_aligned(size as u64) {
            return Err(Fault { address: at, kind: FaultKind::Unaligned });
        }
        let mut found = expected;
        self.each_page(at, size, FaultKind::Write, |physical, _| {
            let memory = &self.0.memory;
            memory.tracker().before_guest_read(physical);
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
                memory.tracker().after_guest_write(physical);
            }
        })?;
        Ok(found)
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
            let entry = self
                .0
                .pages
                .read()
                .expect("no panic under the lock")
                .get(&address.page_index())
                .copied();
            let allowed = |p: Permission| match kind {
                FaultKind::Read => p.read,
                FaultKind::Execute => p.execute,
                FaultKind::Write | FaultKind::Unaligned => p.write,
            };
            let Some((page, _)) = entry.filter(|&(_, permission)| allowed(permission)) else {
                return Err(Fault { address, kind });
            };
            let count = (PAGE_SIZE - address.page_offset()).min((size - done) as u64) as usize;
            f(page.add(address.page_offset()), done..done + count);
            done += count;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BASE: VAddr = VAddr(0x8000_0000);

    fn space() -> AddressSpace {
        AddressSpace::new(PhysicalMemory::new(1 << 20), 39)
    }

    #[test]
    fn two_mappings_of_one_page_show_the_same_memory() {
        let space = space();
        space.map(BASE, PAddr(0x3000), 0x1000, Permission::RW).unwrap();
        space.map(BASE.add(0x9000), PAddr(0x3000), 0x1000, Permission::R).unwrap();
        space.write(BASE.add(5), 0x1122_3344_5566_7788_u64).unwrap();
        assert_eq!(space.read::<u64>(BASE.add(0x9005)), Ok(0x1122_3344_5566_7788));
        assert_eq!(space.memory().read::<u8>(PAddr(0x3005)), 0x88);
    }

    #[test]
    fn a_fault_names_the_first_address_that_is_not_allowed() {
        let space = space();
        space.map(BASE, PAddr(0), 0x1000, Permission::RW).unwrap();
        space.map(BASE.add(0x1000), PAddr(0x1000), 0x1000, Permission::R).unwrap();
        let fault = |offset, kind| Fault { address: BASE.add(offset), kind };
        assert_eq!(space.write(BASE.add(0xffc), 0u64), Err(fault(0x1000, FaultKind::Write)));
        assert_eq!(space.read::<u64>(BASE.add(0x1ffc)), Err(fault(0x2000, FaultKind::Read)));
        assert_eq!(space.fetch(BASE, &mut [0; 4]), Err(fault(0, FaultKind::Execute)));
        assert_eq!(
            space.check(BASE.add(0xff8), 16, FaultKind::Write),
            Err(fault(0x1000, FaultKind::Write))
        );
        assert_eq!(space.check(BASE.add(0xff8), 16, FaultKind::Read), Ok(()));
    }

    #[test]
    fn mappings_do_not_overlap_and_only_whole_ones_go_away() {
        let space = space();
        space.map(BASE, PAddr(0), 0x3000, Permission::RW).unwrap();
        assert_eq!(
            space.map(BASE.add(0x2000), PAddr(0), 0x1000, Permission::RW),
            Err(MapError::Occupied)
        );
        assert_eq!(space.unmap(BASE, 0x4000), Err(MapError::NotMapped));
        space.protect(BASE.add(0x1000), 0x1000, Permission::R).unwrap();
        assert_eq!(space.region(BASE.add(0x10)).unwrap().size, 0x1000);
        assert_eq!(
            space.map(VAddr(1 << 39), PAddr(0), 0x1000, Permission::RW),
            Err(MapError::OutOfRange)
        );
    }

    #[test]
    fn an_exchange_changes_only_its_own_bytes_and_only_when_it_matches() {
        let space = space();
        space.map(BASE, PAddr(0), 0x1000, Permission::RW).unwrap();
        space.write(BASE, u64::MAX).unwrap();
        assert_eq!(space.compare_exchange(BASE.add(2), 0xffff_u16, 0x1234), Ok(0xffff));
        assert_eq!(space.compare_exchange(BASE.add(2), 0xffff_u16, 0), Ok(0x1234));
        assert_eq!(space.read::<u64>(BASE), Ok(0xffff_ffff_1234_ffff));
        assert_eq!(space.compare_exchange(BASE.add(16), 0_u128, 7), Ok(0));
        assert_eq!(space.read::<u128>(BASE.add(16)), Ok(7));
        let unaligned = Fault { address: BASE.add(8), kind: FaultKind::Unaligned };
        assert_eq!(space.compare_exchange(BASE.add(8), 0_u128, 0), Err(unaligned));
    }

    #[test]
    fn exchanges_of_many_threads_all_count() {
        let space = space();
        space.map(BASE, PAddr(0), 0x1000, Permission::RW).unwrap();
        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| {
                    for _ in 0..1000 {
                        let mut old = space.read::<u32>(BASE).unwrap();
                        loop {
                            let found = space.compare_exchange(BASE, old, old + 1).unwrap();
                            if found == old {
                                break;
                            }
                            old = found;
                        }
                    }
                });
            }
        });
        assert_eq!(space.read::<u32>(BASE), Ok(4000));
    }
}
