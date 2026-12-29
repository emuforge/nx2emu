//! The console's main memory.

use std::collections::HashMap;
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use bytemuck::Pod;
use nx2_types::{PAGE_SIZE, PAddr};

use super::Tracker;
use crate::monitor::Monitor;

const WORDS: usize = (PAGE_SIZE / 8) as usize;
pub(crate) type Page = [AtomicU64; WORDS];

struct Inner {
    size: u64,
    pages: RwLock<HashMap<u64, Arc<Page>>>,
    /// Makes 16-byte exchanges one operation. Only exchanges take it.
    pub wide: Mutex<()>,
    tracker: Tracker,
    monitor: Monitor,
}

/// The console's main memory: a handle that is cheap to clone. Pages that were never written read as zero.
///
/// An access outside of it panics: whoever takes an address from the guest checks it first
/// ([`PhysicalMemory::contains`]).
#[derive(Clone)]
pub struct PhysicalMemory(Arc<Inner>);

impl PhysicalMemory {
    /// `size` bytes of memory, a multiple of the page size.
    #[must_use]
    pub fn new(size: u64) -> Self {
        assert!(size.is_multiple_of(PAGE_SIZE), "a whole number of pages");
        Self(Arc::new(Inner {
            size,
            pages: RwLock::default(),
            wide: Mutex::default(),
            tracker: Tracker::default(),
            monitor: Monitor::new(),
        }))
    }

    /// Its size in bytes.
    #[must_use]
    pub fn size(&self) -> u64 {
        self.0.size
    }

    /// Whether `size` bytes at `address` are all inside.
    #[must_use]
    pub fn contains(&self, address: PAddr, size: u64) -> bool {
        address.0.checked_add(size).is_some_and(|end| end <= self.0.size)
    }

    /// Which pages were written, and which only the graphics card has.
    #[must_use]
    pub fn tracker(&self) -> &Tracker {
        &self.0.tracker
    }

    pub(super) fn monitor(&self) -> &Monitor {
        &self.0.monitor
    }

    /// Direct host pointer into guest main memory (not supported by the safe page-table backend).
    #[must_use]
    pub fn direct_ptr(&self, _address: PAddr, _size: usize) -> Option<*const u8> {
        None
    }

    /// Copies from guest memory. This is the graphics processor's side: it is not tracked.
    pub fn copy_out(&self, address: PAddr, out: &mut [u8]) {
        self.each_part(address, out.len(), |page, offset, range| match page {
            None => out[range].fill(0),
            Some(page) => read_page(page, offset, &mut out[range]),
        });
    }

    /// Copies to guest memory. This is the graphics processor's side: it is not tracked.
    pub fn copy_in(&self, address: PAddr, data: &[u8]) {
        assert!(self.contains(address, data.len() as u64), "{address:?} is outside of memory");
        let mut done = 0;
        while done < data.len() {
            let at = address.add(done as u64);
            let offset = at.page_offset() as usize;
            let count = (PAGE_SIZE as usize - offset).min(data.len() - done);
            write_page(&self.page_to_write(at), offset, &data[done..done + count]);
            done += count;
        }
    }

    /// Whether guest memory has these bytes. This is the graphics processor's side: it is not tracked.
    #[must_use]
    pub fn matches(&self, address: PAddr, data: &[u8]) -> bool {
        let mut found = vec![0; data.len()];
        self.copy_out(address, &mut found);
        found == data
    }

    /// Whether `size` bytes at `address` are all zero. This is the graphics processor's side: it is not tracked.
    #[must_use]
    pub fn is_zero(&self, address: PAddr, size: usize) -> bool {
        let mut all_zero = true;
        self.each_part(address, size, |page, offset, range| {
            if !all_zero {
                return;
            }
            if let Some(page) = page {
                let mut buf = [0u8; PAGE_SIZE as usize];
                read_page(page, offset, &mut buf[..range.len()]);
                if buf[..range.len()].iter().any(|&b| b != 0) {
                    all_zero = false;
                }
            }
        });
        all_zero
    }

    /// Writes `data` to guest memory only if it differs from what is already there. Returns `true`
    /// if guest memory was modified. This is the graphics processor's side: it is not tracked.
    pub fn copy_in_if_changed(&self, address: PAddr, data: &[u8]) -> bool {
        if self.matches(address, data) {
            false
        } else {
            self.copy_in(address, data);
            true
        }
    }

    /// Reads one value.
    #[must_use]
    pub fn read<T: Pod>(&self, address: PAddr) -> T {
        let mut value = T::zeroed();
        self.copy_out(address, bytemuck::bytes_of_mut(&mut value));
        value
    }

    /// Writes one value.
    pub fn write<T: Pod>(&self, address: PAddr, value: T) {
        self.copy_in(address, bytemuck::bytes_of(&value));
    }

    /// Writes `new` if there is `expected`, as one operation against the guest's accesses, and returns what was there. The
    /// address is a multiple of 4. This is the graphics processor's side: it is not tracked.
    #[must_use]
    pub fn compare_exchange(&self, address: PAddr, expected: u32, new: u32) -> u32 {
        assert!(self.contains(address, 4), "{address:?} is outside of memory");
        assert!(address.0.is_multiple_of(4), "an aligned address");
        let mut held = self.0.monitor.hold(address);
        let page = self.page_to_write(address);
        let shift = 8 * (address.0 % 8);
        let mask = u64::from(u32::MAX) << shift;
        let result = page[(address.page_offset() / 8) as usize].try_update(
            Ordering::SeqCst,
            Ordering::SeqCst,
            |old| {
                ((old >> shift) as u32 == expected)
                    .then_some((old & !mask) | u64::from(new) << shift)
            },
        );
        let (Ok(old) | Err(old)) = result;
        let found = (old >> shift) as u32;
        if found == expected {
            held.written();
        }
        found
    }

    /// Sets `size` bytes to `byte`.
    pub fn fill(&self, address: PAddr, size: u64, byte: u8) {
        let block = [byte; PAGE_SIZE as usize];
        let mut done = 0;
        while done < size {
            let at = address.add(done);
            let count = (PAGE_SIZE - at.page_offset()).min(size - done);
            self.copy_in(at, &block[..count as usize]);
            done += count;
        }
    }

    pub(crate) fn wide_lock(&self) -> std::sync::MutexGuard<'_, ()> {
        self.0.wide.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    pub(crate) fn page_to_write(&self, address: PAddr) -> Arc<Page> {
        let index = address.page_index();
        if let Some(page) = self.0.pages.read().expect("no panic under the lock").get(&index) {
            return page.clone();
        }
        let mut pages = self.0.pages.write().expect("no panic under the lock");
        pages.entry(index).or_insert_with(|| Arc::new([const { AtomicU64::new(0) }; WORDS])).clone()
    }

    fn each_part(
        &self,
        address: PAddr,
        size: usize,
        mut f: impl FnMut(Option<&Page>, usize, Range<usize>),
    ) {
        assert!(self.contains(address, size as u64), "{address:?} is outside of memory");
        let mut done = 0;
        while done < size {
            let at = address.add(done as u64);
            let offset = at.page_offset() as usize;
            let count = (PAGE_SIZE as usize - offset).min(size - done);
            let page = self
                .0
                .pages
                .read()
                .expect("no panic under the lock")
                .get(&at.page_index())
                .cloned();
            f(page.as_deref(), offset, done..done + count);
            done += count;
        }
    }
}

fn read_page(page: &Page, mut offset: usize, mut out: &mut [u8]) {
    while !out.is_empty() {
        let word = page[offset / 8].load(Ordering::Acquire).to_le_bytes();
        let count = (8 - offset % 8).min(out.len());
        let (now, rest) = out.split_at_mut(count);
        now.copy_from_slice(&word[offset % 8..][..count]);
        offset += count;
        out = rest;
    }
}

fn write_page(page: &Page, mut offset: usize, mut data: &[u8]) {
    while !data.is_empty() {
        let count = (8 - offset % 8).min(data.len());
        let (now, rest) = data.split_at(count);
        let slot = &page[offset / 8];
        if count == 8 {
            slot.store(u64::from_le_bytes(now.try_into().expect("eight bytes")), Ordering::Release);
        } else {
            let mut bytes = [0; 8];
            bytes[offset % 8..][..count].copy_from_slice(now);
            let new = u64::from_le_bytes(bytes);
            let mask = (u64::MAX >> (64 - 8 * count)) << (8 * (offset % 8));
            // Other bytes of the word can be another thread's.
            let _ = slot
                .try_update(Ordering::AcqRel, Ordering::Acquire, |old| Some((old & !mask) | new));
        }
        offset += count;
        data = rest;
    }
}
