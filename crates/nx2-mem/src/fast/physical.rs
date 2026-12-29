//! The console's main memory.

use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use bytemuck::Pod;
use nx2_types::{PAGE_SIZE, PAddr};

use super::Tracker;
use super::host::Shared;
use crate::monitor::Monitor;

/// From this size on, zeros are made by giving the pages back to the host.
const DISCARD: u64 = 0x1_0000;

struct Inner {
    shared: Shared,
    tracker: Tracker,
    monitor: Monitor,
    /// Serializes rare unaligned LSE2 atomic exchanges that cross a 4 KiB page boundary.
    cross_page: Mutex<()>,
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
            shared: Shared::new(size),
            tracker: Tracker::new(size / PAGE_SIZE),
            monitor: Monitor::new(),
            cross_page: Mutex::default(),
        }))
    }

    /// Its size in bytes.
    #[must_use]
    pub fn size(&self) -> u64 {
        self.0.shared.size()
    }

    /// Whether `size` bytes at `address` are all inside.
    #[must_use]
    pub fn contains(&self, address: PAddr, size: u64) -> bool {
        address.0.checked_add(size).is_some_and(|end| end <= self.size())
    }

    /// Which pages were written, and which only the graphics card has.
    #[must_use]
    pub fn tracker(&self) -> &Tracker {
        &self.0.tracker
    }

    pub(super) fn monitor(&self) -> &Monitor {
        &self.0.monitor
    }

    pub(super) fn cross_page_lock(&self) -> MutexGuard<'_, ()> {
        self.0.cross_page.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Copies from guest memory. This is the graphics processor's side: it is not tracked.
    #[inline]
    pub fn copy_out(&self, address: PAddr, out: &mut [u8]) {
        self.0.shared.copy_out(address.0, out);
    }

    /// Copies to guest memory. This is the graphics processor's side: it is not tracked.
    #[inline]
    pub fn copy_in(&self, address: PAddr, data: &[u8]) {
        self.0.shared.copy_in(address.0, data);
    }

    /// Whether guest memory has these bytes. This is the graphics processor's side: it is not tracked.
    #[inline]
    #[must_use]
    pub fn matches(&self, address: PAddr, data: &[u8]) -> bool {
        self.0.shared.matches(address.0, data)
    }

    /// Whether `size` bytes at `address` are all zero. This is the graphics processor's side: it is not tracked.
    #[inline]
    #[must_use]
    pub fn is_zero(&self, address: PAddr, size: usize) -> bool {
        self.0.shared.is_zero(address.0, size)
    }

    /// Writes `data` to guest memory only if it differs from what is already there. Returns `true`
    /// if guest memory was modified. This is the graphics processor's side: it is not tracked.
    #[inline]
    pub fn copy_in_if_changed(&self, address: PAddr, data: &[u8]) -> bool {
        self.0.shared.copy_in_if_changed(address.0, data)
    }

    /// Direct host pointer into guest main memory for `[address .. address + size]`, or `None` if
    /// out of bounds.
    ///
    /// The pointer stays valid for as long as this `PhysicalMemory` is alive. Callers must never
    /// create Rust slice references (`&[u8]` / `&mut [u8]`) to guest memory because guest CPU
    /// threads may write concurrently; read only via raw/SIMD/assembly loads.
    #[inline(always)]
    #[must_use]
    pub fn direct_ptr(&self, address: PAddr, size: usize) -> Option<*const u8> {
        self.0.shared.direct_ptr(address.0, size)
    }

    /// Reads one value.
    #[inline]
    #[must_use]
    pub fn read<T: Pod>(&self, address: PAddr) -> T {
        self.0.shared.load(address.0)
    }

    /// Writes one value.
    #[inline]
    pub fn write<T: Pod>(&self, address: PAddr, value: T) {
        self.0.shared.store(address.0, value);
    }

    /// Writes `new` if there is `expected`, as one operation against the guest's accesses, and returns what was there. The
    /// address is a multiple of 4. This is the graphics processor's side: it is not tracked.
    #[must_use]
    pub fn compare_exchange(&self, address: PAddr, expected: u32, new: u32) -> u32 {
        let mut held = self.0.monitor.hold(address);
        let found = self.0.shared.compare_exchange(address.0, expected, new);
        if found == expected {
            held.written();
        }
        found
    }

    /// Sets `size` bytes to `byte`.
    pub fn fill(&self, address: PAddr, size: u64, byte: u8) {
        let shared = &self.0.shared;
        let first = address.0.next_multiple_of(PAGE_SIZE);
        let end = address.0.saturating_add(size);
        let pages = (end / PAGE_SIZE * PAGE_SIZE).saturating_sub(first);
        if byte != 0 || pages < DISCARD {
            return shared.fill(address.0, size, byte);
        }
        shared.fill(address.0, first - address.0, 0);
        shared.discard(first, pages);
        shared.fill(first + pages, end - first - pages, 0);
    }

    #[inline(always)]
    pub(super) fn shared(&self) -> &Shared {
        &self.0.shared
    }
}
