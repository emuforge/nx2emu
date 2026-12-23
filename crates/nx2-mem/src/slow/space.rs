//! A process's address space.

use std::collections::BTreeMap;
use std::sync::atomic::Ordering;
use std::sync::{Arc, RwLock};

use bytemuck::Pod;
use nx2_types::{PAGE_SIZE, PAddr, VAddr};

use super::PhysicalMemory;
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
