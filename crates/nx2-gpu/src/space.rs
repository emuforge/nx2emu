//! Address spaces: from a graphics address to memory.

use std::cell::Cell;
use std::collections::BTreeMap;

use nx2_mem::PhysicalMemory;
use nx2_types::{GpuVa, PAddr};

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

/// How many ranges a space keeps near. Neighbours of 64 KiB have different places.
const NEAR: usize = 1024;

/// The ranges that were found last, each with the change that it was found at and its start. Many draws ask for the same
/// few.
struct Near(Box<[Cell<(u64, u64, Range)>]>);

impl Default for Near {
    fn default() -> Self {
        let none = (u64::MAX, 0, Range { end: 0, target: None, kind: 0 });
        Self(vec![Cell::new(none); NEAR].into())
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

/// The mappings of one address space. They are kept as ranges, so the size of a page does not matter.
#[derive(Clone, Debug, Default)]
pub struct Space {
    ranges: BTreeMap<u64, Range>,
    syncpoints: Option<GpuVa>,
    /// Goes up with each change.
    changes: u64,
    near: Near,
}

impl Space {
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

    fn clear(&mut self, at: u64, size: u64) -> u64 {
        self.changes += 1;
        let end = at.saturating_add(size);
        self.cut(at);
        self.cut(end);
        while let Some((&start, _)) = self.ranges.range(at..end).next() {
            self.ranges.remove(&start);
        }
        end
    }

    fn put(&mut self, at: GpuVa, size: u64, target: Option<u64>, kind: u8) {
        if size == 0 {
            return;
        }
        let end = self.clear(at.0, size);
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
        self.clear(at.0, size);
    }

    /// Changes the page kind of what is mapped in a range.
    pub fn set_kind(&mut self, at: GpuVa, size: u64, kind: u8) {
        self.changes += 1;
        let end = at.0.saturating_add(size);
        self.cut(at.0);
        self.cut(end);
        for (_, range) in self.ranges.range_mut(at.0..end) {
            if range.target.is_some() {
                range.kind = kind;
            }
        }
    }

    /// What is at an address.
    #[must_use]
    pub fn find(&self, at: GpuVa) -> Option<Found> {
        let near = &self.near.0[(at.0 >> 16) as usize % NEAR];
        let (mut changes, mut start, mut range) = near.get();
        if changes != self.changes || !(start..range.end).contains(&at.0) {
            let found = self.ranges.range(..=at.0).next_back()?;
            (changes, start, range) = (self.changes, *found.0, *found.1);
            near.set((changes, start, range));
        }
        (range.end > at.0).then(|| Found {
            target: range.target.map(|target| target + (at.0 - start)),
            left: range.end - at.0,
            kind: range.kind,
        })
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
pub struct Memory {
    /// The console's memory.
    pub physical: PhysicalMemory,
    /// In a recording, spaces lead to addresses of the device, and this says where those are in memory. In a console
    /// that runs there is none: spaces lead to memory.
    pub device: Option<Space>,
}

impl Memory {
    /// Goes up with each change of what a space leads to.
    #[must_use]
    pub fn changes(&self, space: &Space) -> u64 {
        space.changes + self.device.as_ref().map_or(0, |device| device.changes)
    }

    /// Where `at` is in memory, how many bytes go on from there, and the page kind. The place is `None` for a sparse
    /// range.
    #[must_use]
    pub fn find(&self, space: &Space, at: GpuVa) -> Option<(Option<PAddr>, u64, u8)> {
        let found = space.find(at)?;
        let Some(target) = found.target else { return Some((None, found.left, found.kind)) };
        let (physical, left) = match &self.device {
            None => (target, found.left),
            Some(device) => {
                let device = device.find(GpuVa(target))?;
                (device.target?, device.left.min(found.left))
            }
        };
        let left = left.min(self.physical.size().checked_sub(physical)?);
        (left > 0).then_some((Some(PAddr(physical)), left, found.kind))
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
            (Some(Found { target: Some(_), left, .. }), None) => left,
            _ => space.gap(at),
        }
    }

    /// Reads. Sparse parts give zero. `false` when a part is not mapped, which gives zero too.
    pub fn read(&self, space: &Space, at: GpuVa, out: &mut [u8]) -> bool {
        let (mut done, mut all) = (0, true);
        while done < out.len() {
            let rest = &mut out[done..];
            let (place, left) = match self.find(space, at.add(done as u64)) {
                Some((place, left, _)) => (place, left),
                None => {
                    all = false;
                    (None, 4096 - at.add(done as u64).page_offset())
                }
            };
            let count = usize::try_from(left).map_or(rest.len(), |left| left.min(rest.len()));
            match place {
                Some(place) => self.physical.copy_out(place, &mut rest[..count]),
                None => rest[..count].fill(0),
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
            let Some((place, left, _)) = self.find(space, at.add(done as u64)) else {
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
    pub fn word(&self, space: &Space, at: GpuVa) -> Option<u32> {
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
        let mut memory = Memory { physical, device: Some(Space::default()) };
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
        let memory = Memory { physical, device: None };
        let mut space = Space::default();
        space.map(GpuVa(0x1_0000), 0, 0x1000, 6);
        space.map(GpuVa(0x5_0000), 0, 0x1000, 8);
        for (at, kind) in [(0x1_0010, 6), (0x5_0010, 8)] {
            assert_eq!(memory.word(&space, GpuVa(at)), Some(7));
            assert_eq!(memory.find(&space, GpuVa(at)), Some((Some(PAddr(0x10)), 0xff0, kind)));
        }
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
        let memory = Memory { physical, device: Some(device) };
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
        let mut memory = Memory { physical, device: Some(device) };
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
}
