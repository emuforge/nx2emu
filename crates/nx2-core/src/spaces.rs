//! Graphics address spaces as tables of ranges, for the stand-in of the graphics processor.

use std::collections::BTreeMap;

use nx2_gpu::{MapFlags, SYNCPOINTS};
use nx2_types::{GpuVa, PAddr};

/// A page of the graphics processor. The syncpoint values have one.
const PAGE: u64 = 0x1000;

/// What a range of addresses is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum What {
    /// Main memory, with its page kind.
    Memory { physical: PAddr, kind: u8 },
    /// Reads give zero.
    Sparse,
    /// The values of the syncpoints.
    Syncpoints,
}

impl What {
    /// The same, further on.
    fn after(self, bytes: u64) -> Self {
        match self {
            Self::Memory { physical, kind } => Self::Memory { physical: physical.add(bytes), kind },
            other => other,
        }
    }
}

/// One address space.
#[derive(Default)]
pub struct Space(BTreeMap<u64, (u64, What)>);

impl Space {
    /// Cuts the range that goes across `at`.
    fn cut(&mut self, at: u64) {
        let Some((&start, &(end, what))) = self.0.range(..at).next_back() else { return };
        if end > at {
            self.0.insert(start, (at, what));
            self.0.insert(at, (end, what.after(at - start)));
        }
    }

    fn put(&mut self, at: GpuVa, size: u64, what: Option<What>) {
        let end = at.0.saturating_add(size);
        self.cut(at.0);
        self.cut(end);
        self.0.retain(|start, _| !(at.0..end).contains(start));
        if let Some(what) = what.filter(|_| at.0 < end) {
            self.0.insert(at.0, (end, what));
        }
    }

    pub fn map(&mut self, at: GpuVa, physical: PAddr, size: u64, flags: MapFlags) {
        let memory = What::Memory { physical, kind: flags.kind };
        self.put(at, size, Some(if flags.sparse { What::Sparse } else { memory }));
    }

    pub fn unmap(&mut self, at: GpuVa, size: u64, sparse: bool) {
        self.put(at, size, sparse.then_some(What::Sparse));
    }

    pub fn map_syncpoints(&mut self, at: GpuVa) {
        self.0.retain(|_, (_, what)| *what != What::Syncpoints);
        self.put(at, PAGE, Some(What::Syncpoints));
    }

    pub fn set_kind(&mut self, at: GpuVa, size: u64, new: u8) {
        let end = at.0.saturating_add(size);
        self.cut(at.0);
        self.cut(end);
        for (_, (_, what)) in self.0.range_mut(at.0..end) {
            if let What::Memory { kind, .. } = what {
                *kind = new;
            }
        }
    }

    /// The first page of a range of two pages of memory, for an address in the second.
    pub fn first_of_two(&self, at: GpuVa) -> Option<GpuVa> {
        let (&start, &(end, what)) = self.0.range(..=at.0).next_back()?;
        let two = end - start == 2 * PAGE && matches!(what, What::Memory { .. });
        (two && (start + PAGE..end).contains(&at.0)).then(|| GpuVa(at.0 - PAGE))
    }

    /// What is at an address.
    pub fn find(&self, at: GpuVa) -> Option<What> {
        let (&start, &(end, what)) = self.0.range(..=at.0).next_back()?;
        (at.0 < end).then(|| what.after(at.0 - start))
    }

    /// The word at an address. `memory` and `value` read main memory and a syncpoint.
    pub fn word(
        &self,
        at: GpuVa,
        memory: impl Fn(PAddr) -> u32,
        value: impl Fn(u32) -> u32,
    ) -> Option<u32> {
        Some(match self.find(at)? {
            What::Memory { physical, .. } => memory(physical),
            What::Sparse => 0,
            What::Syncpoints => {
                let id = (at.0 % PAGE / 4) as u32;
                if id < SYNCPOINTS { value(id) } else { 0 }
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_mapping_goes_over_what_was_there() {
        let memory = |at, kind| Some(What::Memory { physical: PAddr(at), kind });
        let flags = |kind, sparse| MapFlags { kind, sparse };
        let mut space = Space::default();
        space.map(GpuVa(0x1_0000), PAddr(0x10_0000), 0x4_0000, flags(0, false));
        space.map(GpuVa(0x2_0000), PAddr(0x90_0000), 0x1_0000, flags(6, false));
        let find = |space: &Space, at| space.find(GpuVa(at));
        assert_eq!(find(&space, 0xffff), None);
        assert_eq!(find(&space, 0x1_ffff), memory(0x10_ffff, 0));
        assert_eq!(find(&space, 0x2_0004), memory(0x90_0004, 6));
        // The end of the first one goes on where it would have been.
        assert_eq!(find(&space, 0x3_0008), memory(0x12_0008, 0));
        assert_eq!(find(&space, 0x5_0000), None);
        space.set_kind(GpuVa(0x2_8000), 0x1_0000, 9);
        assert_eq!(find(&space, 0x2_7fff), memory(0x90_7fff, 6));
        assert_eq!(find(&space, 0x2_8000), memory(0x90_8000, 9));
        assert_eq!(find(&space, 0x3_7fff), memory(0x12_7fff, 9));
        assert_eq!(find(&space, 0x3_8000), memory(0x12_8000, 0));
        space.unmap(GpuVa(0x2_0000), 0x1_0000, true);
        space.unmap(GpuVa(0x3_0000), 0x1_0000, false);
        assert_eq!(find(&space, 0x2_8000), Some(What::Sparse));
        assert_eq!(find(&space, 0x3_0000), None);
        assert_eq!(find(&space, 0x4_0000), memory(0x13_0000, 0));
        space.map(GpuVa(0), PAddr(0), 0x10_0000, flags(0, true));
        assert_eq!(find(&space, 0x4_0000), Some(What::Sparse));
    }

    #[test]
    fn the_page_of_syncpoints_has_their_values() {
        let mut space = Space::default();
        let word = |space: &Space, at| space.word(GpuVa(at), |at| at.0 as u32, |id| id + 1000);
        space.map_syncpoints(GpuVa(0x2000));
        space.map(GpuVa(0x3000), PAddr(0x40), 0x1000, MapFlags::default());
        assert_eq!(word(&space, 0x2000 + 7 * 4), Some(1007));
        assert_eq!(word(&space, 0x2ffc), Some(0));
        assert_eq!(word(&space, 0x3004), Some(0x44));
        // There is one such page.
        space.map_syncpoints(GpuVa(0x8000));
        assert_eq!((word(&space, 0x2000), word(&space, 0x8004)), (None, Some(1001)));
    }
}
