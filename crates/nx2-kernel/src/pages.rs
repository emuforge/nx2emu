//! Which pages of main memory are free.

use std::collections::BTreeMap;

use nx2_mem::PhysicalMemory;
use nx2_types::PAddr;

/// A part of main memory that pages are taken from. They are zero when they are given out.
pub struct Pool {
    memory: PhysicalMemory,
    /// From here on, nothing was ever used, so it is zero.
    fresh: u64,
    end: u64,
    /// Used before: start and size.
    returned: BTreeMap<u64, u64>,
}

impl Pool {
    pub const fn new(memory: PhysicalMemory, start: u64, end: u64) -> Self {
        Self { memory, fresh: start, end, returned: BTreeMap::new() }
    }

    pub fn free(&self) -> u64 {
        self.end - self.fresh + self.returned.values().sum::<u64>()
    }

    /// Takes `size` bytes, in as few pieces as there are. Nothing when there is not enough.
    pub fn take(&mut self, size: u64) -> Option<Vec<(PAddr, u64)>> {
        if size > self.free() {
            return None;
        }
        let mut pieces = Vec::new();
        let mut left = size;
        while left > 0 {
            let Some((start, all)) = self.returned.pop_first() else { break };
            let part = all.min(left);
            if part < all {
                self.returned.insert(start + part, all - part);
            }
            self.memory.fill(PAddr(start), part, 0);
            pieces.push((PAddr(start), part));
            left -= part;
        }
        if left > 0 {
            pieces.push((PAddr(self.fresh), left));
            self.fresh += left;
        }
        Some(pieces)
    }

    pub fn give_back(&mut self, start: PAddr, size: u64) {
        let (mut start, mut size) = (start.0, size);
        if let Some(next) = self.returned.remove(&(start + size)) {
            size += next;
        }
        if let Some((&before, &its)) = self.returned.range(..start).next_back()
            && before + its == start
        {
            (start, size) = (before, its + size);
        }
        self.returned.insert(start, size);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pages_come_back_as_zeros() {
        let memory = PhysicalMemory::new(0x10000);
        let mut pool = Pool::new(memory.clone(), 0x1000, 0x5000);
        assert_eq!(pool.take(0x3000), Some(vec![(PAddr(0x1000), 0x3000)]));
        memory.write(PAddr(0x2000), 7u32);
        for at in [0x1000, 0x3000, 0x2000] {
            pool.give_back(PAddr(at), 0x1000);
        }
        assert_eq!(pool.take(0x5000), None);
        let all = vec![(PAddr(0x1000), 0x3000), (PAddr(0x4000), 0x1000)];
        assert_eq!(pool.take(0x4000), Some(all));
        assert_eq!(memory.read::<u32>(PAddr(0x2000)), 0);
        assert_eq!(pool.free(), 0);
    }
}
