//! What the work that the back has still to do writes to memory, so that the front waits for this work alone before it reads
//! (`GpuSplit::NoteWrite`, `WaitForWrites`, `NoteSemaphoreWrite`, `NotePlacedWriter` in `video_core/gpu_split` of Lichii).
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Different from the C++: when a release of a fence has reached memory is not followed (`TrackFencedWrite`). A front that has
// to know waits for the back, and then asks its caches.

use std::collections::HashMap;

use crate::memory_manager::DAddr;

/// `WriteGranuleBits`, `WriteSlotBits`, `MaxNotedBytes`.
const FINE: (u32, u32, u64) = (8, 14, 0x4000);
/// `CoarseGranuleBits`, `CoarseSlotBits`, `MaxCoarseNotedBytes`.
const COARSE: (u32, u32, u64) = (16, 12, 16 << 20);
/// `WriteWays`.
const WAYS: usize = 4;
/// Notes of semaphores are cleared of what is done when there are more.
const SEMAPHORES: usize = 4096;

/// `WriteSet`: granules of memory that share a place in the table, each with the position of its last write.
#[derive(Clone, Copy, Default)]
struct WriteSet {
    positions: [u64; WAYS],
    granules: [u64; WAYS],
    /// The last position of the writes that the set has no place for any more.
    evicted: u64,
}

impl WriteSet {
    /// `NoteSetWrite`.
    fn note(&mut self, granule: u64, position: u64) {
        let known =
            (0..WAYS).find(|&way| self.positions[way] != 0 && self.granules[way] == granule);
        let way = known.unwrap_or_else(|| {
            let oldest = (0..WAYS).min_by_key(|&way| self.positions[way]).unwrap_or_default();
            self.evicted = self.evicted.max(self.positions[oldest]);
            (self.positions[oldest], self.granules[oldest]) = (0, granule);
            oldest
        });
        self.positions[way] = self.positions[way].max(position);
    }

    /// `SetTarget`.
    fn target(&self, granule: u64) -> u64 {
        let known =
            (0..WAYS).find(|&way| self.positions[way] != 0 && self.granules[way] == granule);
        known.map_or(self.evicted, |way| self.positions[way])
    }
}

struct Table {
    sets: Vec<WriteSet>,
    granule_bits: u32,
    slot_bits: u32,
}

impl Table {
    fn new((granule_bits, slot_bits, _): (u32, u32, u64)) -> Self {
        Self { sets: vec![WriteSet::default(); 1 << slot_bits], granule_bits, slot_bits }
    }

    const fn slot(&self, granule: u64) -> usize {
        (granule.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> (64 - self.slot_bits)) as usize
    }

    fn note(&mut self, at: DAddr, size: u64, position: u64) {
        for granule in at >> self.granule_bits..=(at + size - 1) >> self.granule_bits {
            let slot = self.slot(granule);
            self.sets[slot].note(granule, position);
        }
    }

    fn target(&self, at: DAddr, size: u64) -> u64 {
        let granules = at >> self.granule_bits..=(at + size - 1) >> self.granule_bits;
        granules.map(|granule| self.sets[self.slot(granule)].target(granule)).max().unwrap_or(0)
    }
}

/// `QueuedSemaphoreWrite`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SemaphoreWrite {
    /// The word has the value, or memory has a newer one, at the earliest when the back ran this.
    pub position: u64,
    /// `None` when the front cannot tell.
    pub payload: Option<u32>,
}

/// Positions are those of [`super::ring::Front`], behind the entry that writes.
pub(crate) struct Writes {
    fine: Table,
    coarse: Table,
    /// `last_any_write`: the last work that can write anywhere.
    anywhere: u64,
    /// `last_writer_position`, `synced_writer_position`: compute work and copies whose place is not known, and those of them
    /// that came before the last wait.
    writer: u64,
    synced_writer: u64,
    /// `last_sync_position`.
    sync: u64,
    semaphores: HashMap<DAddr, SemaphoreWrite>,
}

impl Default for Writes {
    fn default() -> Self {
        Self {
            fine: Table::new(FINE),
            coarse: Table::new(COARSE),
            anywhere: 0,
            writer: 0,
            synced_writer: 0,
            sync: 0,
            semaphores: HashMap::new(),
        }
    }
}

impl Writes {
    /// `NoteWrite`: a write to a known place.
    pub fn note(&mut self, at: DAddr, size: u64, position: u64) {
        match size {
            0 => {}
            _ if size <= FINE.2 => self.fine.note(at, size, position),
            _ if size <= COARSE.2 => self.coarse.note(at, size, position),
            _ => self.note_anywhere(position),
        }
    }

    /// `NoteAnyWrite`, `NoteUnplacedWrite`, `NoteCacheWrite`.
    pub fn note_anywhere(&mut self, position: u64) {
        self.anywhere = self.anywhere.max(position);
    }

    /// `NoteWriter`: compute work or a copy, which can write command lists.
    pub fn note_writer(&mut self, position: u64) {
        self.writer = self.writer.max(position);
        self.note_anywhere(position);
    }

    /// `NoteSync`: what comes after this is fetched when the work before it is done.
    pub const fn note_sync(&mut self, position: u64) {
        (self.sync, self.synced_writer) = (position, self.writer);
    }

    /// `WritesTarget`: once the back ran this, all that was sent and can write the range has done so.
    pub fn target(&self, at: DAddr, size: u64) -> u64 {
        if size == 0 {
            return 0;
        }
        self.anywhere.max(self.fine.target(at, size)).max(self.coarse.target(at, size))
    }

    /// `WaitForSyncedListWrites`: the same for a command list, which only waits for writers before the last wait.
    pub fn list_target(&self, at: DAddr, size: u64) -> u64 {
        if size == 0 {
            return 0;
        }
        let placed = self.fine.target(at, size).max(self.coarse.target(at, size));
        self.synced_writer.max(placed.min(self.sync))
    }

    /// `NoteSemaphoreWrite`. `ran` says how far the back is.
    pub fn note_semaphore(&mut self, at: DAddr, write: SemaphoreWrite, ran: u64) {
        if self.semaphores.len() >= SEMAPHORES {
            self.semaphores.retain(|_, write| write.position > ran);
        }
        self.semaphores.insert(at, write);
        self.note(at, 4, write.position);
    }

    /// `QueuedSemaphoreWriteAt`: the last release of a word that the front knows of.
    pub fn semaphore(&self, at: DAddr) -> Option<SemaphoreWrite> {
        self.semaphores.get(&at).copied()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_read_never_misses_a_write_whatever_shares_its_place() {
        let mut writes = Writes::default();
        let mut model = HashMap::<u64, u64>::new();
        let mut random = 1_u64;
        let mut next = |limit: u64| {
            random = random.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (random >> 33) % limit
        };
        for position in 1..200_000 {
            // More granules than the table has places for.
            let (at, size) = (next(0x20_0000) * 0x100 + next(0x100), 1 + next(0x300));
            writes.note(at, size, position);
            for granule in at >> 8..=(at + size - 1) >> 8 {
                model.insert(granule, position);
            }
            let read = next(0x20_0000);
            let expected = model.get(&read).copied().unwrap_or(0);
            assert!(writes.target(read * 0x100, 0x100) >= expected);
            assert!(writes.target(at, size) == position);
        }
    }

    #[test]
    fn large_writes_and_those_without_a_place_count_everywhere_they_can_be() {
        let mut writes = Writes::default();
        writes.note(0x10_0000, 0x10_0000, 5);
        assert_eq!((writes.target(0x18_0000, 4), writes.target(0x90_0000, 4)), (5, 0));
        writes.note(0, 0x1000_0000, 6);
        assert_eq!(writes.target(0x9000_0000, 4), 6);
        writes.note_writer(7);
        assert_eq!(writes.target(0x9000_0000, 4), 7);
    }

    #[test]
    fn a_list_waits_only_for_what_came_before_the_last_wait() {
        let mut writes = Writes::default();
        writes.note_writer(3);
        assert_eq!(writes.list_target(0x1000, 4), 0);
        writes.note_sync(4);
        writes.note_writer(9);
        assert_eq!(writes.list_target(0x1000, 4), 3);
        writes.note(0x1000, 4, 10);
        assert_eq!(writes.list_target(0x1000, 4), 4);
    }
}
