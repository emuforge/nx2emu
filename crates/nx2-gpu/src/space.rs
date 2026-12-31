//! Address spaces: from a graphics address to memory.

use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use nx2_mem::PhysicalMemory;
use nx2_types::{GpuVa, PAddr};

use crate::device_ranges::{DeviceMemory, DeviceRanges};
use crate::sparse_regions::SparseRegions;

/// The size of the page of syncpoint values.
pub const SYNCPOINT_PAGE: u64 = 0x1000;

/// A range that has the same page kind and goes on without a break in memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Range {
    end: u64,
    /// Where it starts in memory. `None` is sparse: reads give zero and writes go nowhere.
    target: Option<u64>,
    kind: u8,
}

/// What a graphics address is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Found {
    /// Where it is, or `None` when the range is sparse.
    pub target: Option<u64>,
    /// How many bytes go on like this, with the first.
    pub left: u64,
    /// The page kind.
    pub kind: u8,
}

/// Sentinel target for a sparse range in [`NearEntry`].
const SPARSE_TARGET: u64 = u64::MAX;
/// Sentinel target for a cached unmapped gap in [`NearEntry`].
const UNMAPPED_TARGET: u64 = u64::MAX - 1;

/// How many ranges a space keeps near. Power-of-two table indexed by 64 KiB big-page.
const NEAR: usize = 4096;

/// 32-byte half-cacheline entry for the direct-mapped `Space::find` cache (2 entries per 64-byte
/// cache line, zero cache-line splits, power-of-two indexing stride).
#[derive(Clone, Copy, Debug)]
#[repr(C, align(32))]
struct NearEntry {
    start: u64,
    end: u64,
    /// Device target start, or [`SPARSE_TARGET`] for sparse ranges.
    target: u64,
    changes: u32,
    kind: u8,
}

const _: () = assert!(std::mem::size_of::<NearEntry>() == 32);

impl NearEntry {
    const EMPTY: Self =
        Self { start: 0, end: 0, target: SPARSE_TARGET, changes: u32::MAX, kind: 0 };
}

/// The ranges that were found last, each with the change that it was found at and its start. Many draws ask for the same
/// few.
struct Near(Box<[Cell<NearEntry>]>);

impl Default for Near {
    fn default() -> Self {
        Self(vec![Cell::new(NearEntry::EMPTY); NEAR].into())
    }
}

impl Clone for Near {
    /// A copy finds its own.
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl std::fmt::Debug for Near {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Near")
    }
}

/// A change of the mappings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Change {
    /// A range with memory, or a sparse one.
    Put {
        at: GpuVa,
        size: u64,
        target: Option<u64>,
        kind: u8,
    },
    Unmap {
        at: GpuVa,
        size: u64,
    },
    Kind {
        at: GpuVa,
        size: u64,
        kind: u8,
    },
}

/// How many changes a space remembers at least.
const REMEMBERED: usize = 1 << 14;

/// Another one for each space that is made.
fn next_id() -> u64 {
    static LAST: AtomicU64 = AtomicU64::new(0);
    LAST.fetch_add(1, Ordering::Relaxed)
}

/// Immutable point-in-time snapshot of a [`Space`]'s address ranges for background command-list
/// snapshot copying (`SnapshotCopier`), avoiding cloning `log` or the 128 KiB `Near` cache.
#[derive(Clone, Debug)]
pub struct SpaceSnapshot {
    ranges: BTreeMap<u64, Range>,
}

impl SpaceSnapshot {
    /// Looks up `at` in the immutable interval map.
    #[must_use]
    pub fn find(&self, at: GpuVa) -> Option<Found> {
        let (&start, &range) = self.ranges.range(..=at.0).next_back()?;
        (range.end > at.0).then(|| Found {
            target: range.target.map(|target| target + (at.0 - start)),
            left: range.end - at.0,
            kind: range.kind,
        })
    }
}

/// The mappings of one address space. They are kept as ranges, so the size of a page does not matter.
#[derive(Debug)]
pub struct Space {
    /// A copy has the same.
    id: u64,
    ranges: BTreeMap<u64, Range>,
    syncpoints: Option<GpuVa>,
    /// Goes up with each change.
    changes: u64,
    /// Goes up only when an existing mapping is unmapped or overwritten, not on pure new maps
    /// into free space.
    remaps: u64,
    /// The last of them.
    log: Vec<Change>,
    /// 8-entry L1 MRU cache over whole contiguous `Range` intervals so scanning across pages of
    /// hot multi-MiB GPU heaps (command lists, CBs, semaphores, QMDs) never touches `near` or `BTreeMap`.
    mru: [Cell<NearEntry>; 8],
    mru_next: Cell<u8>,
    near: Near,
    /// Cached immutable snapshot of `ranges`, invalidated automatically when `changes` advances.
    cached_snapshot: RefCell<Option<(u64, Arc<SpaceSnapshot>)>>,
}

impl Clone for Space {
    fn clone(&self) -> Self {
        Self {
            id: self.id,
            ranges: self.ranges.clone(),
            syncpoints: self.syncpoints,
            changes: self.changes,
            remaps: self.remaps,
            log: self.log.clone(),
            mru: [const { Cell::new(NearEntry::EMPTY) }; 8],
            mru_next: Cell::new(0),
            near: self.near.clone(),
            cached_snapshot: RefCell::new(None),
        }
    }
}

impl Default for Space {
    fn default() -> Self {
        Self {
            id: next_id(),
            ranges: BTreeMap::new(),
            syncpoints: None,
            changes: 0,
            remaps: 0,
            log: Vec::new(),
            mru: [const { Cell::new(NearEntry::EMPTY) }; 8],
            mru_next: Cell::new(0),
            near: Near::default(),
            cached_snapshot: RefCell::new(None),
        }
    }
}

impl Space {
    /// Returns a cheap `Arc` snapshot of this space's current mappings, rebuilding only when
    /// mappings have changed since the last snapshot.
    #[must_use]
    pub fn snapshot(&self) -> Arc<SpaceSnapshot> {
        let mut cache = self.cached_snapshot.borrow_mut();
        if let Some((serial, snap)) = cache.as_ref()
            && *serial == self.changes
        {
            return Arc::clone(snap);
        }
        let snap = Arc::new(SpaceSnapshot { ranges: self.ranges.clone() });
        *cache = Some((self.changes, Arc::clone(&snap)));
        snap
    }
    /// Which space this is, or is a copy of.
    pub(crate) const fn id(&self) -> u64 {
        self.id
    }

    /// How often it changed.
    pub(crate) const fn changes(&self) -> u64 {
        self.changes
    }

    /// How often an existing mapping was unmapped or overwritten.
    #[must_use]
    pub const fn remaps(&self) -> u64 {
        self.remaps
    }

    /// The changes after the first `changes`, or `None` when they are forgotten.
    pub(crate) fn since(&self, changes: u64) -> Option<&[Change]> {
        let count = usize::try_from(self.changes.checked_sub(changes)?).ok()?;
        self.log.get(self.log.len().checked_sub(count)?..)
    }

    /// Does a change of another space here, too.
    pub(crate) fn change(&mut self, change: Change) {
        match change {
            Change::Put { at, size, target, kind } => self.put(at, size, target, kind),
            Change::Unmap { at, size } => self.unmap(at, size),
            Change::Kind { at, size, kind } => self.set_kind(at, size, kind),
        }
    }

    /// Has the mappings of `other` after this, by its changes when it still knows them.
    pub fn follow(&mut self, other: &Self) {
        if (self.id, self.changes) == (other.id, other.changes) {
            return;
        }
        match other.since(self.changes).filter(|_| self.id == other.id) {
            Some(changes) => changes.iter().for_each(|change| self.change(*change)),
            None => *self = other.clone(),
        }
        self.syncpoints = other.syncpoints;
    }

    fn note(&mut self, change: Change) {
        self.changes += 1;
        self.mru = [const { Cell::new(NearEntry::EMPTY) }; 8];
        if self.changes as u32 == 0 {
            self.near = Near::default();
        }
        if self.log.len() >= REMEMBERED * 2 {
            self.log.drain(..REMEMBERED);
        }
        self.log.push(change);
    }

    /// Puts the page of syncpoint values at `at`, in place of the one that was there. It is a sparse range in itself, so
    /// that writes go nowhere.
    pub fn map_syncpoints(&mut self, at: GpuVa) {
        if let Some(old) = self.syncpoints.replace(at) {
            self.unmap(old, SYNCPOINT_PAGE);
        }
        self.map_sparse(at, SYNCPOINT_PAGE);
    }

    /// Where the values of the syncpoints are.
    #[must_use]
    pub const fn syncpoints(&self) -> Option<GpuVa> {
        self.syncpoints
    }

    /// Cuts a range in two at `at`, so that one starts there.
    fn cut(&mut self, at: u64) {
        let Some((&start, range)) = self.ranges.range_mut(..at).next_back() else { return };
        if range.end > at {
            let mut second = *range;
            range.end = at;
            second.target = second.target.map(|target| target + (at - start));
            self.ranges.insert(at, second);
        }
    }

    fn clear(&mut self, at: u64, size: u64) -> (u64, bool) {
        let end = at.saturating_add(size);
        self.cut(at);
        self.cut(end);
        let mut overwritten_mapped = false;
        while let Some((&start, &range)) = self.ranges.range(at..end).next() {
            if range.target.is_some() {
                overwritten_mapped = true;
            }
            self.ranges.remove(&start);
        }
        (end, overwritten_mapped)
    }

    fn put(&mut self, at: GpuVa, size: u64, target: Option<u64>, kind: u8) {
        if size == 0 {
            return;
        }
        self.note(Change::Put { at, size, target, kind });
        let (end, overwritten_mapped) = self.clear(at.0, size);
        if target.is_none() || overwritten_mapped {
            self.remaps += 1;
        }
        // Neighbours that go on in memory become one range.
        if let Some((&start, range)) = self.ranges.range_mut(..at.0).next_back()
            && (range.end, range.kind) == (at.0, kind)
            && range.target.map(|target| target + (at.0 - start)) == target
        {
            range.end = end;
            return;
        }
        self.ranges.insert(at.0, Range { end, target, kind });
    }

    /// Maps `size` bytes at `target`, over whatever was there.
    pub fn map(&mut self, at: GpuVa, target: u64, size: u64, kind: u8) {
        self.put(at, size, Some(target), kind);
    }

    /// Makes a range sparse, over whatever was there.
    pub fn map_sparse(&mut self, at: GpuVa, size: u64) {
        self.put(at, size, None, 0);
    }

    /// Takes a range away.
    pub fn unmap(&mut self, at: GpuVa, size: u64) {
        self.note(Change::Unmap { at, size });
        let _ = self.clear(at.0, size);
        self.remaps += 1;
    }

    /// Changes the page kind of what is mapped in a range.
    pub fn set_kind(&mut self, at: GpuVa, size: u64, kind: u8) {
        self.note(Change::Kind { at, size, kind });
        let end = at.0.saturating_add(size);
        self.cut(at.0);
        self.cut(end);
        for (_, range) in self.ranges.range_mut(at.0..end) {
            if range.target.is_some() {
                range.kind = kind;
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn find_entry_slow(&self, at: GpuVa, changes: u32) -> NearEntry {
        let near = &self.near.0[((at.0 >> 16) ^ (at.0 >> 28)) as usize & (NEAR - 1)];
        let mut entry = near.get();
        if entry.changes != changes || at.0 < entry.start || at.0 >= entry.end {
            let prev = self.ranges.range(..=at.0).next_back();
            match prev {
                Some((&start, &range)) if range.end > at.0 => {
                    entry = NearEntry {
                        start,
                        end: range.end,
                        target: range.target.unwrap_or(SPARSE_TARGET),
                        changes,
                        kind: range.kind,
                    };
                }
                other => {
                    let gap_start = other.map_or(0, |(_, r)| r.end);
                    let gap_end = self
                        .ranges
                        .range((std::ops::Bound::Excluded(at.0), std::ops::Bound::Unbounded))
                        .next()
                        .map_or(u64::MAX, |(&s, _)| s);
                    entry = NearEntry {
                        start: gap_start,
                        end: gap_end,
                        target: UNMAPPED_TARGET,
                        changes,
                        kind: 0,
                    };
                }
            }
            near.set(entry);
        }
        let next = self.mru_next.get();
        let idx = 1 + (usize::from(next) % 7);
        self.mru_next.set(next.wrapping_add(1));
        let prev0 = self.mru[0].get();
        self.mru[idx].set(prev0);
        self.mru[0].set(entry);
        entry
    }

    #[inline(always)]
    fn lookup_entry(&self, at: GpuVa) -> NearEntry {
        let e0 = self.mru[0].get();
        if at.0 >= e0.start && at.0 < e0.end {
            return e0;
        }
        for i in 1..self.mru.len() {
            let entry = self.mru[i].get();
            if at.0 >= entry.start && at.0 < entry.end {
                self.mru[i].set(e0);
                self.mru[0].set(entry);
                return entry;
            }
        }
        self.find_entry_slow(at, self.changes as u32)
    }

    /// What is at an address.
    #[must_use]
    #[inline]
    pub fn find(&self, at: GpuVa) -> Option<Found> {
        let entry = self.lookup_entry(at);
        (entry.target != UNMAPPED_TARGET && entry.end > at.0).then(|| Found {
            target: (entry.target != SPARSE_TARGET).then(|| entry.target + (at.0 - entry.start)),
            left: entry.end - at.0,
            kind: entry.kind,
        })
    }

    /// Returns `(gpu_start, gpu_end, dev_start)` for the contiguous mapped non-sparse range
    /// containing `at`, or `None` if `at` is unmapped or sparse.
    #[must_use]
    #[inline]
    pub fn find_range(&self, at: GpuVa) -> Option<(u64, u64, u64)> {
        let entry = self.lookup_entry(at);
        (entry.target != UNMAPPED_TARGET && entry.target != SPARSE_TARGET && entry.end > at.0)
            .then_some((entry.start, entry.end, entry.target))
    }

    /// How many bytes from `at` on lead nowhere, up to the next range that has a target.
    #[must_use]
    pub fn gap(&self, at: GpuVa) -> u64 {
        if self.find(at).is_some_and(|found| found.target.is_some()) {
            return 0;
        }
        let next = self.ranges.range(at.0..).find(|(_, range)| range.target.is_some());
        next.map_or(u64::MAX, |(&start, _)| start) - at.0
    }

    /// Whether all of a range has memory or is sparse.
    #[must_use]
    pub fn covers(&self, at: GpuVa, size: u64) -> bool {
        let mut done = 0;
        while done < size {
            let Some(found) = self.find(at.add(done)) else { return false };
            done += found.left;
        }
        true
    }

    /// How many ranges there are, and how many bytes of them have memory.
    #[must_use]
    pub fn size(&self) -> (usize, u64) {
        let mapped = self.ranges.iter().filter(|(_, range)| range.target.is_some());
        (self.ranges.len(), mapped.map(|(start, range)| range.end - start).sum())
    }
}

/// Memory as the graphics processor's address spaces lead to it.
///
/// Spaces lead to addresses of the device. One below the end of memory is that place in memory, and the others are those of
/// sparse regions, which [`Memory::ranges`] has memory for.
#[derive(Clone)]
pub struct Memory {
    /// The console's memory.
    pub physical: PhysicalMemory,
    /// In a recording, spaces lead to other addresses of the device, and this says where those are in memory. In a console
    /// that runs there is none.
    pub device: Option<Space>,
    /// The memory behind the device addresses of sparse regions.
    pub ranges: Arc<DeviceRanges>,
    /// What is told of a write before it is done, so that a block of a sparse region has memory for it.
    pub sparse_regions: Arc<SparseRegions>,
}

impl Memory {
    /// Without sparse regions.
    #[must_use]
    pub fn new(physical: PhysicalMemory) -> Self {
        let ranges = Arc::new(DeviceRanges::new(physical.size()));
        ranges.attach_physical(physical.clone());
        Self { physical, device: None, ranges, sparse_regions: Arc::default() }
    }

    /// Memory by the device addresses of [`Memory::find_device`].
    #[must_use]
    pub fn device_memory(&self) -> DeviceMemory {
        DeviceMemory { physical: self.physical.clone(), ranges: self.ranges.clone() }
    }

    /// Goes up with each change of the memory that a space leads to.
    #[must_use]
    #[inline]
    pub fn changes(&self, space: &Space) -> u64 {
        self.mapping_changes(space) + self.ranges.generation()
    }

    /// Goes up with each change of the device addresses that a space leads to. Other memory behind a sparse region is none.
    #[must_use]
    #[inline]
    pub fn mapping_changes(&self, space: &Space) -> u64 {
        space.changes + self.device.as_ref().map_or(0, |device| device.changes)
    }

    /// Goes up only when existing device mappings in `space` (or its device space) are unmapped
    /// or overwritten, staying unchanged when new mappings are added to free regions.
    #[must_use]
    #[inline]
    pub fn mapping_remaps(&self, space: &Space) -> u64 {
        space.remaps + self.device.as_ref().map_or(0, |device| device.remaps)
    }

    /// The device address of `at`, how many bytes go on from there, and the page kind. The address is `None` for a sparse
    /// range. That of a sparse region is there whether it has memory or not.
    #[inline]
    #[must_use]
    pub fn find_device(&self, space: &Space, at: GpuVa) -> Option<(Option<u64>, u64, u8)> {
        let found = space.find(at)?;
        let Some(target) = found.target else { return Some((None, found.left, found.kind)) };
        let (address, left) = match &self.device {
            None => (target, found.left),
            Some(device) => {
                let device = device.find(GpuVa(target))?;
                (device.target?, device.left.min(found.left))
            }
        };
        Some((Some(address), left.min(self.ranges.left(address)?), found.kind))
    }

    /// Where `at` is in memory, how many bytes go on from there, and the page kind. The place is `None` for a sparse
    /// range, and where a sparse region has no memory.
    #[must_use]
    pub fn find(&self, space: &Space, at: GpuVa) -> Option<(Option<PAddr>, u64, u8)> {
        self.find_part(space, at, u64::MAX)
    }

    /// The same for the first `size` bytes, for which there is less to look at.
    fn find_part(&self, space: &Space, at: GpuVa, size: u64) -> Option<(Option<PAddr>, u64, u8)> {
        let (address, left, kind) = self.find_device(space, at)?;
        let Some(address) = address else { return Some((None, left, kind)) };
        let (place, left) = self.ranges.find(address, left.min(size));
        Some((place, left, kind))
    }

    /// How many bytes from `at` on have no memory. 0 when there is some at `at`.
    #[must_use]
    pub fn gap(&self, space: &Space, at: GpuVa) -> u64 {
        if self.find(space, at).is_some_and(|(place, ..)| place.is_some()) {
            return 0;
        }
        match (space.find(at), &self.device) {
            (Some(Found { target: Some(target), left, .. }), Some(device)) => {
                // Without a gap in the device either, its place is behind the end of memory.
                match device.gap(GpuVa(target)) {
                    0 => device.find(GpuVa(target)).map_or(left, |found| found.left.min(left)),
                    gap => gap.min(left),
                }
            }
            (Some(Found { target: Some(target), left, .. }), None) => {
                match self.ranges.left(target) {
                    Some(inside) => self.ranges.find(target, left.min(inside)).1,
                    None => left,
                }
            }
            _ => space.gap(at),
        }
    }

    /// Reads. Sparse parts give zero. `false` when a part is not mapped, which gives zero too.
    #[inline]
    pub fn read(&self, space: &Space, at: GpuVa, out: &mut [u8]) -> bool {
        let len = out.len() as u64;
        if self.device.is_none()
            && let Some(found) = space.find(at)
            && let Some(target) = found.target
            && found.left >= len
            && target.saturating_add(len) <= self.physical.size()
        {
            self.physical.copy_out(PAddr(target), out);
            return true;
        }
        self.read_slow(space, at, out)
    }

    #[cold]
    fn read_slow(&self, space: &Space, at: GpuVa, out: &mut [u8]) -> bool {
        let (mut done, mut all) = (0, true);
        while done < out.len() {
            let rest = &mut out[done..];
            let size = rest.len() as u64;
            let current = at.add(done as u64);
            let (device_addr, place, left) = match self.find_device(space, current) {
                Some((Some(device), left, _)) => {
                    let (place, bytes) = self.ranges.find(device, left.min(size));
                    (Some(device), place, bytes)
                }
                Some((None, left, _)) => (None, None, left),
                None => {
                    all = false;
                    (None, None, 4096 - current.page_offset())
                }
            };
            let count = usize::try_from(left).map_or(rest.len(), |left| left.min(rest.len()));
            match place {
                Some(place) => self.physical.copy_out(place, &mut rest[..count]),
                None => {
                    let handled = device_addr.is_some_and(|device| {
                        self.ranges.read_kept(&self.physical, device, &mut rest[..count])
                    });
                    if !handled {
                        rest[..count].fill(0);
                    }
                }
            }
            done += count;
        }
        all
    }

    /// Reads through an immutable [`SpaceSnapshot`] (and optional device [`SpaceSnapshot`]) on a
    /// background worker thread (`SnapshotCopier`). Sparse parts give zero; returns `false` if any
    /// byte is unmapped.
    pub fn read_snapshot(
        &self,
        space: &SpaceSnapshot,
        device_space: Option<&SpaceSnapshot>,
        at: GpuVa,
        out: &mut [u8],
    ) -> bool {
        let (mut done, mut all) = (0, true);
        while done < out.len() {
            let rest = &mut out[done..];
            let size = rest.len() as u64;
            let current = at.add(done as u64);
            let found = space.find(current).and_then(|found| match found.target {
                None => Some((None, found.left)),
                Some(target) => {
                    let (address, left) = match device_space {
                        None => (target, found.left),
                        Some(dev) => {
                            let dev = dev.find(GpuVa(target))?;
                            (dev.target?, dev.left.min(found.left))
                        }
                    };
                    Some((Some(address), left.min(self.ranges.left(address)?)))
                }
            });
            let (device_addr, place, left) = match found {
                Some((Some(device), left)) => {
                    let (place, bytes) = self.ranges.find(device, left.min(size));
                    (Some(device), place, bytes)
                }
                Some((None, left)) => (None, None, left),
                None => {
                    all = false;
                    (None, None, 4096 - current.page_offset())
                }
            };
            let count = usize::try_from(left).map_or(rest.len(), |left| left.min(rest.len()));
            match place {
                Some(place) => self.physical.copy_out(place, &mut rest[..count]),
                None => {
                    let handled = device_addr.is_some_and(|device| {
                        self.ranges.read_kept(&self.physical, device, &mut rest[..count])
                    });
                    if !handled {
                        rest[..count].fill(0);
                    }
                }
            }
            done += count;
        }
        all
    }

    /// Calls `f` with each part of a range that has memory: its place, and which bytes of the range it is. `false` when
    /// a part is not mapped.
    pub fn parts(
        &self,
        space: &Space,
        at: GpuVa,
        size: usize,
        mut f: impl FnMut(PAddr, std::ops::Range<usize>),
    ) -> bool {
        let mut done = 0;
        while done < size {
            let rest = (size - done) as u64;
            let Some((place, left, _)) = self.find_part(space, at.add(done as u64), rest) else {
                return false;
            };
            let count = usize::try_from(left).map_or(size - done, |left| left.min(size - done));
            if let Some(place) = place {
                f(place, done..done + count);
            }
            done += count;
        }
        true
    }

    /// One word, or `None` where nothing is mapped.
    #[must_use]
    #[inline]
    pub fn word(&self, space: &Space, at: GpuVa) -> Option<u32> {
        if self.device.is_none()
            && let Some(found) = space.find(at)
            && let Some(target) = found.target
            && found.left >= 4
            && target.saturating_add(4) <= self.physical.size()
        {
            return Some(self.physical.read::<u32>(PAddr(target)));
        }
        let mut word = [0; 4];
        self.read(space, at, &mut word).then(|| u32::from_le_bytes(word))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_change_of_a_mapping_is_counted() {
        let physical = PhysicalMemory::new(0x1_0000);
        let mut memory = Memory { device: Some(Space::default()), ..Memory::new(physical) };
        let mut space = Space::default();
        let mut last = memory.changes(&space);
        let mut changed = |memory: &Memory, space: &Space| {
            let now = memory.changes(space);
            assert!(now > last, "{now} after {last}");
            last = now;
        };
        space.map(GpuVa(0x1_0000), 0x8000, 0x4000, 6);
        changed(&memory, &space);
        // It goes on where the first ends, so both become one range.
        space.map(GpuVa(0x1_4000), 0xc000, 0x1000, 6);
        changed(&memory, &space);
        space.set_kind(GpuVa(0x1_0000), 0x1000, 9);
        changed(&memory, &space);
        space.map_sparse(GpuVa(0x2_0000), 0x1000);
        changed(&memory, &space);
        space.unmap(GpuVa(0x1_0000), 0x1000);
        changed(&memory, &space);
        memory.device.as_mut().unwrap().map(GpuVa(0x8000), 0, 0x1000, 0);
        changed(&memory, &space);
    }

    #[test]
    fn one_memory_is_at_two_addresses_with_other_page_kinds() {
        let physical = PhysicalMemory::new(0x1000);
        physical.write(PAddr(0x10), 7u32);
        let memory = Memory::new(physical);
        let mut space = Space::default();
        space.map(GpuVa(0x1_0000), 0, 0x1000, 6);
        space.map(GpuVa(0x5_0000), 0, 0x1000, 8);
        for (at, kind) in [(0x1_0010, 6), (0x5_0010, 8)] {
            assert_eq!(memory.word(&space, GpuVa(at)), Some(7));
            assert_eq!(memory.find(&space, GpuVa(at)), Some((Some(PAddr(0x10)), 0xff0, kind)));
        }
    }

    #[test]
    fn a_follower_has_the_same_mappings_after_each_change() {
        let mut space = Space::default();
        space.map(GpuVa(0x1_0000), 0x8000, 0x4000, 6);
        let mut follower = Space::default();
        follower.follow(&space);
        assert_eq!((follower.id, &follower.ranges), (space.id, &space.ranges));
        space.unmap(GpuVa(0x1_1000), 0x1000);
        space.map_syncpoints(GpuVa(0x5_0000));
        follower.follow(&space);
        assert_eq!((follower.changes, &follower.ranges), (space.changes, &space.ranges));
        assert_eq!(follower.syncpoints(), Some(GpuVa(0x5_0000)));
    }

    #[test]
    fn a_mapping_over_another_leaves_the_parts_around_it() {
        let mut space = Space::default();
        space.map(GpuVa(0x1_0000), 0x8000, 0x4000, 6);
        space.map(GpuVa(0x1_1000), 0x2_0000, 0x1000, 0);
        let find = |space: &Space, at| space.find(GpuVa(at));
        assert_eq!(find(&space, 0x1_0ffc), Some(Found { target: Some(0x8ffc), left: 4, kind: 6 }));
        assert_eq!(
            find(&space, 0x1_1000),
            Some(Found { target: Some(0x2_0000), left: 0x1000, kind: 0 })
        );
        assert_eq!(
            find(&space, 0x1_2000),
            Some(Found { target: Some(0xa000), left: 0x2000, kind: 6 })
        );
        space.set_kind(GpuVa(0x1_3000), 0x1000, 9);
        assert_eq!(find(&space, 0x1_2000).unwrap().left, 0x1000);
        assert_eq!(find(&space, 0x1_3000).unwrap().kind, 9);
        space.unmap(GpuVa(0x1_0800), 0x1000);
        assert_eq!(find(&space, 0x1_0800), None);
        assert!(space.covers(GpuVa(0x1_1800), 0x2800) && !space.covers(GpuVa(0x1_1000), 0x1000));
        assert_eq!(find(&space, 0x1_4000), None);
    }

    #[test]
    fn neighbours_that_go_on_in_memory_are_one_range() {
        let mut space = Space::default();
        space.map(GpuVa(0x1000), 0x5000, 0x1000, 0);
        space.map(GpuVa(0x2000), 0x6000, 0x1000, 0);
        assert_eq!(space.size(), (1, 0x2000));
        space.map(GpuVa(0x3000), 0x9000, 0x1000, 0);
        assert_eq!(space.size().0, 2);
    }

    #[test]
    fn a_read_across_ranges_gives_zero_where_it_is_sparse() {
        let physical = PhysicalMemory::new(0x1_0000);
        physical.copy_in(PAddr(0x3ffc), &[1, 2, 3, 4]);
        physical.copy_in(PAddr(0x8000), &[5, 6, 7, 8]);
        let mut device = Space::default();
        device.map(GpuVa(0x70_0000), 0x3000, 0x1000, 0);
        device.map(GpuVa(0x71_0000), 0x8000, 0x1000, 0);
        let mut space = Space::default();
        space.map(GpuVa(0x1000), 0x70_0000, 0x1000, 0);
        space.map_sparse(GpuVa(0x2000), 0x1000);
        space.map(GpuVa(0x3000), 0x71_0000, 0x1000, 0);
        let memory = Memory { device: Some(device), ..Memory::new(physical) };
        let mut out = vec![0xff; 0x1008];
        assert!(memory.read(&space, GpuVa(0x1ffc), &mut out));
        assert_eq!((&out[..4], &out[0x1004..]), (&[1, 2, 3, 4][..], &[5, 6, 7, 8][..]));
        assert!(out[4..0x1004].iter().all(|byte| *byte == 0));
        assert!(!memory.read(&space, GpuVa(0x3ffc), &mut [0; 8]));
    }

    #[test]
    fn a_gap_goes_on_to_the_next_memory() {
        let physical = PhysicalMemory::new(0x1_0000);
        let mut device = Space::default();
        device.map(GpuVa(0x70_0000), 0x3000, 0x1000, 0);
        device.map(GpuVa(0x70_3000), 0xf000, 0x2000, 0);
        let mut space = Space::default();
        space.map_sparse(GpuVa(0x1000), 0x1000);
        // The first page of it has no device memory, nor have the third and the fourth, and the last one is behind the end
        // of memory.
        space.map(GpuVa(0x40_0000), 0x6f_f000, 0x6000, 0);
        let mut memory = Memory { device: Some(device), ..Memory::new(physical) };
        for at in (0..0x40_8000).step_by(0x800) {
            let at = GpuVa(at);
            let gap = memory.gap(&space, at);
            let has = |more: u64| matches!(memory.find(&space, at.add(more)), Some((Some(_), ..)));
            assert_eq!(gap == 0, has(0), "{at:?}");
            for more in (0..gap.min(0x9000)).step_by(0x800) {
                assert!(!has(more), "{at:?} and {more:#x} more");
            }
        }
        assert_eq!(memory.gap(&space, GpuVa(0x800)), 0x40_0000 - 0x800);
        assert_eq!(memory.gap(&space, GpuVa(0x40_6000)), u64::MAX - 0x40_6000);
        memory.device = None;
        assert_eq!(memory.gap(&space, GpuVa(0x40_1000)), 0x5000);
    }
    #[test]
    fn a_region_has_one_device_address_with_memory_or_without() {
        let physical = PhysicalMemory::new(0x4_0000);
        physical.write(PAddr(0x7000), 5u32);
        let memory = Memory::new(physical);
        let mut space = Space::default();
        let region = memory.ranges.allocate(0x4000).expect("there is room");
        space.map(GpuVa(0x10_0000), region, 0x4000, 0);
        let at = GpuVa(0x10_1000);
        let seen = |memory: &Memory| {
            (memory.find_device(&space, at), memory.word(&space, at), memory.gap(&space, at))
        };
        let device = Some((Some(region + 0x1000), 0x3000, 0));
        assert_eq!(seen(&memory), (device, Some(0), 0x3000));
        assert_eq!(memory.find(&space, at), Some((None, 0x3000, 0)));
        let before = (memory.mapping_changes(&space), memory.changes(&space));
        memory.ranges.map(region + 0x1000, PAddr(0x7000), 0x1000);
        assert_eq!(seen(&memory), (device, Some(5), 0));
        assert_eq!(memory.find(&space, at), Some((Some(PAddr(0x7000)), 0x1000, 0)));
        assert_eq!(memory.mapping_changes(&space), before.0);
        assert!(memory.changes(&space) > before.1);
    }

    #[test]
    fn remaps_advance_only_on_overwrite_sparse_or_unmap() {
        let mut space = Space::default();
        assert_eq!(space.remaps(), 0);
        // Fresh maps into free space advance `changes` but not `remaps`.
        space.map(GpuVa(0x10_0000), 0x1000, 0x1_0000, 0);
        space.map(GpuVa(0x20_0000), 0x2_0000, 0x1_0000, 0);
        assert_eq!(space.remaps(), 0);
        assert_eq!(space.changes(), 2);
        // Overwriting an existing mapped region advances `remaps`.
        space.map(GpuVa(0x10_4000), 0x4_0000, 0x4000, 0);
        assert_eq!(space.remaps(), 1);
        // Unmapping advances `remaps`.
        space.unmap(GpuVa(0x20_0000), 0x1000);
        assert_eq!(space.remaps(), 2);
        // Mapping sparse advances `remaps`.
        space.map_sparse(GpuVa(0x30_0000), 0x1000);
        assert_eq!(space.remaps(), 3);
    }
}
