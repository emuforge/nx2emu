//! The console's main memory.

use std::sync::Arc;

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

    /// Copies from guest memory. This is the graphics processor's side: it is not tracked.
    pub fn copy_out(&self, address: PAddr, out: &mut [u8]) {
        self.0.shared.copy_out(address.0, out);
    }

    /// Copies to guest memory. This is the graphics processor's side: it is not tracked.
    pub fn copy_in(&self, address: PAddr, data: &[u8]) {
        self.0.shared.copy_in(address.0, data);
    }

    /// Whether guest memory has these bytes. Like [`PhysicalMemory::copy_out`] and a comparison, without the copy.
    #[must_use]
    pub fn is_same(&self, address: PAddr, data: &[u8]) -> bool {
        self.0.shared.is_same(address.0, data)
    }

    /// Reads one value.
    #[must_use]
    pub fn read<T: Pod>(&self, address: PAddr) -> T {
        self.0.shared.load(address.0)
    }

    /// Writes one value.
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
