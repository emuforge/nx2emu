//! What the kernel knows of each stretch of a process's address space, beside where it is.

use std::collections::BTreeMap;
use std::ops::Range;

use nx2_mem::Permission;
use nx2_types::VAddr;

/// What memory is used for, with what may be done to it. The numbers are the reference (`k_memory_block.h`): the program
/// sees the low 8 bits, and the others are flags.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct State(u32);

impl State {
    pub const FREE: Self = Self(0);
    pub const CODE: Self = Self(0x04dc_7e03);
    pub const CODE_DATA: Self = Self(0x0ffe_bd04);
    /// The heap, and what `MapPhysicalMemory` maps.
    pub const NORMAL: Self = Self(0x077e_bd05);
    pub const STACK: Self = Self(0x045c_3c0b);
    pub const THREAD_LOCAL: Self = Self(0x0400_000c);
    /// Shared memory of a service.
    pub const SHARED: Self = Self(0x0440_2006);
    /// Dynamically mapped code (e.g. NRO via `MapProcessCodeMemory`).
    pub const ALIAS_CODE: Self = Self(0x04dc_7e0e);
    /// Writable dynamically mapped code data.
    pub const ALIAS_CODE_DATA: Self = Self(0x0ffe_bd0f);
    /// Transfer memory mapped by `MapTransferMemory`.
    pub const TRANSFERRED: Self = Self(0x05c0_200f);
    /// Code memory mapped by `ControlCodeMemory(Map)`.
    pub const CODE_OUT: Self = Self(0x0040_0013);
    /// Generated code memory mapped by `ControlCodeMemory(MapToOwner)`.
    pub const GENERATED_CODE: Self = Self(0x04dc_7e14);
    /// What is behind the end of the address space.
    pub const INACCESSIBLE: Self = Self(0x10);

    pub const CAN_REPROTECT: u32 = 1 << 8;
    pub const CAN_ALIAS: u32 = 1 << 15;
    pub const CAN_TRANSFER: u32 = 1 << 17;
    pub const CAN_CHANGE_ATTRIBUTE: u32 = 1 << 24;
    pub const CAN_LOCK_PERMISSION: u32 = 1 << 27;

    /// The number that the program sees.
    pub const fn number(self) -> u32 {
        self.0 & 0xff
    }
    pub const fn has(self, flags: u32) -> bool {
        self.0 & flags == flags
    }
}

/// Attributes of memory, as the program sees them.
pub mod attribute {
    /// Its content is mapped elsewhere.
    pub const LOCKED: u32 = 1;
    /// A device uses it.
    pub const DEVICE_SHARED: u32 = 4;
    pub const UNCACHED: u32 = 8;
    pub const PERMISSION_LOCKED: u32 = 16;
    /// The graphics processor may use it (Switch 2).
    pub const GPU: u32 = 32;
}

/// What is the same for a whole block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Block {
    pub state: State,
    pub permission: Permission,
    pub attribute: u32,
}

impl Block {
    pub const FREE: Self = Self::new(State::FREE, Permission::NONE);

    pub const fn new(state: State, permission: Permission) -> Self {
        Self { state, permission, attribute: 0 }
    }
}

/// All blocks of an address space, without gaps. Neighbours differ.
pub struct Blocks {
    starts: BTreeMap<u64, Block>,
    end: u64,
}

impl Blocks {
    /// Free memory up to `end`.
    pub fn new(end: u64) -> Self {
        Self { starts: BTreeMap::from([(0, Block::FREE)]), end }
    }

    /// The block that `at` is in, and where it is. Nothing behind the end.
    pub fn find(&self, at: VAddr) -> Option<(Range<u64>, Block)> {
        if at.0 >= self.end {
            return None;
        }
        let (&start, &block) = self.starts.range(..=at.0).next_back()?;
        let end = self.starts.range(at.0 + 1..).next().map_or(self.end, |(&next, _)| next);
        Some((start..end, block))
    }

    /// The blocks of a range, cut at its ends. The range has to be inside of the address space.
    pub fn within(&self, range: Range<u64>) -> impl Iterator<Item = (Range<u64>, Block)> {
        let mut at = range.start;
        std::iter::from_fn(move || {
            let (whole, block) = (at < range.end).then(|| self.find(VAddr(at)))??;
            let part = at..whole.end.min(range.end);
            at = part.end;
            Some((part, block))
        })
    }

    /// Changes all blocks of a range.
    pub fn update(&mut self, range: Range<u64>, change: impl Fn(&mut Block)) {
        for cut in [range.start, range.end] {
            if let Some((whole, block)) = self.find(VAddr(cut)).filter(|(b, _)| b.start != cut) {
                debug_assert!(whole.contains(&cut));
                self.starts.insert(cut, block);
            }
        }
        self.starts.range_mut(range.clone()).for_each(|(_, block)| change(block));
        // What became the same as its neighbour goes together with it.
        let before = self.starts.range(..range.start).next_back().map_or(0, |(&start, _)| start);
        let mut last = None;
        let same: Vec<u64> = (self.starts.range(before..=range.end))
            .filter(|&(_, &block)| last.replace(block) == Some(block))
            .map(|(&start, _)| start)
            .collect();
        for start in same {
            self.starts.remove(&start);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocks_are_cut_and_go_together_again() {
        let mut blocks = Blocks::new(0x10000);
        let stack = Block::new(State::STACK, Permission::RW);
        blocks.update(0x2000..0x4000, |b| *b = stack);
        blocks.update(0x4000..0x5000, |b| *b = stack);
        assert_eq!(blocks.find(VAddr(0x4fff)), Some((0x2000..0x5000, stack)));
        assert_eq!(blocks.find(VAddr(0x5000)), Some((0x5000..0x10000, Block::FREE)));
        assert_eq!(blocks.find(VAddr(0x10000)), None);
        blocks.update(0x3000..0x4000, |b| b.attribute = attribute::GPU);
        assert_eq!(blocks.within(0x1000..0x4800).count(), 4);
        blocks.update(0..0x10000, |b| *b = Block::FREE);
        assert_eq!(blocks.find(VAddr(0x3000)), Some((0..0x10000, Block::FREE)));
    }
}
