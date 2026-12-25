//! What the work that the back has still to do writes to memory, so that the front waits for this work alone before it reads
//! (`GpuSplit::NoteWrite`, `WaitForWrites`, `NoteSemaphoreWrite`, `NotePlacedWriter` in `video_core/gpu_split` of Lichii).
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

use std::collections::HashMap;

use crate::memory_manager::DAddr;
use crate::port::SYNCPOINTS;

/// `WriteGranuleBits`, `WriteSlotBits`, `MaxNotedBytes`.
const FINE: (u32, u32, u64) = (8, 14, 0x4000);
/// `CoarseGranuleBits`, `CoarseSlotBits`, `MaxCoarseNotedBytes`.
const COARSE: (u32, u32, u64) = (16, 12, 16 << 20);
/// The same for the places of launches ([`Writes::note_place`]) that are too large for [`FINE`].
const PAGES: (u32, u32, u64) = (12, 12, 1 << 20);
/// Huge places (> 1 MiB, up to 256 MiB) tracked in an O(1) 1 MiB granule table instead of an O(N) scan.
const HUGE_PLACES: (u32, u32, u64) = (20, 10, 256 << 20);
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
        if size == 0 {
            return;
        }
        for granule in at >> self.granule_bits..=(at + size - 1) >> self.granule_bits {
            let slot = self.slot(granule);
            self.sets[slot].note(granule, position);
        }
    }

    fn target(&self, at: DAddr, size: u64) -> u64 {
        if size == 0 {
            return 0;
        }
        let granules = at >> self.granule_bits..=(at + size - 1) >> self.granule_bits;
        granules.map(|granule| self.sets[self.slot(granule)].target(granule)).max().unwrap_or(0)
    }
}

/// When a semaphore release lands in guest memory (`GpuSplit::Landing`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Landing {
    /// Lands when the back runs the release entry.
    Back,
    /// Lands only after a host GPU fence / query completes.
    Fenced,
}

/// `QueuedSemaphoreWrite`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SemaphoreWrite {
    /// The word has the value, or memory has a newer one, at the earliest when the back ran this.
    pub position: u64,
    /// Payload written (valid when `known` is true).
    pub payload: u32,
    /// Whether `payload` is known by the front.
    pub known: bool,
    /// Whether the final word is at least `payload` (e.g. QMD max reduction) rather than exact.
    pub at_least: bool,
    /// Whether the release is fenced (`Landing::Fenced`).
    pub fenced: bool,
}

/// Positions are those of [`super::ring::Front`], behind the entry that writes.
pub(crate) struct Writes {
    fine: Table,
    coarse: Table,
    /// Separate table for semaphore releases (`NoteSemaphoreRelease`) so one release leaves
    /// neighboring words in the same granule clear for `other_target`.
    semaphore_granules: Table,
    /// `last_any_write`: the last work that can write anywhere, through the caches or not.
    anywhere: u64,
    /// `last_unplaced_write`: the last that can write memory anywhere, and not through the caches.
    unplaced: u64,
    /// `last_mapping_change`: the last entry that may change GPU address mappings (`NoteAnyWrite`).
    last_mapping_change: u64,
    /// `unnoted_releases_landed`: entry position after the last entry that may release words the
    /// front did not note (e.g. an unreadable QMD signal).
    unnoted_releases: u64,
    /// `syncpoint_writes`: last entry position that incremented each syncpoint.
    syncpoint_writes: [u64; SYNCPOINTS as usize],
    /// `placed_writers`: ranges that launches/copies write through the caches, O(1) across three
    /// granule tiers (256 B, 4 KiB, 1 MiB) so `launch_target` never scans a HashMap.
    fine_places: Table,
    page_places: Table,
    huge_places: Table,
    /// `last_writer_position`, `synced_writer_position`: compute work and copies whose place is not known, and those of them
    /// that came before the last wait.
    writer: u64,
    synced_writer: u64,
    /// `last_sync_position`.
    sync: u64,
    semaphores: HashMap<DAddr, SemaphoreWrite>,
    mirror_semaphores: HashMap<DAddr, SemaphoreWrite>,
}

impl Default for Writes {
    fn default() -> Self {
        Self {
            fine: Table::new(FINE),
            coarse: Table::new(COARSE),
            semaphore_granules: Table::new(FINE),
            anywhere: 0,
            unplaced: 0,
            last_mapping_change: 0,
            unnoted_releases: 0,
            syncpoint_writes: [0; SYNCPOINTS as usize],
            fine_places: Table::new(FINE),
            page_places: Table::new(PAGES),
            huge_places: Table::new(HUGE_PLACES),
            writer: 0,
            synced_writer: 0,
            sync: 0,
            semaphores: HashMap::new(),
            mirror_semaphores: HashMap::new(),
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
            _ => {
                self.note_anywhere(position);
                self.note_place(at, size, position, 0);
            }
        }
    }

    /// `NoteSemaphoreRelease`: placed apart from general writes so neighboring words in the same
    /// 256-byte granule stay clear for [`Self::other_target`].
    pub fn note_semaphore_range(&mut self, at: DAddr, size: u64, position: u64) {
        match size {
            0 => {}
            _ if size <= FINE.2 => self.semaphore_granules.note(at, size, position),
            _ => self.note(at, size, position),
        }
    }

    /// `NoteCacheWrite`: draws and launches.
    pub fn note_caches(&mut self, position: u64) {
        self.anywhere = self.anywhere.max(position);
    }

    /// `NoteUnplacedWrite`.
    pub fn note_anywhere(&mut self, position: u64) {
        self.unplaced = self.unplaced.max(position);
        self.note_caches(position);
    }

    /// `NoteAnyWrite`: mapping changes that may also write anywhere.
    pub fn note_mapping_change(&mut self, position: u64) {
        self.note_anywhere(position);
        self.last_mapping_change = self.last_mapping_change.max(position);
    }

    /// `LastMappingChange`.
    pub const fn last_mapping_change(&self) -> u64 {
        self.last_mapping_change
    }

    /// `NoteUnnotedReleases`.
    pub fn note_unnoted_releases(&mut self, position: u64) {
        self.unnoted_releases = self.unnoted_releases.max(position);
    }

    /// `UnnotedReleasesLanded`.
    pub const fn unnoted_releases_landed(&self, ran: u64) -> bool {
        ran >= self.unnoted_releases
    }

    /// `NoteSyncpointIncrement`.
    pub fn note_syncpoint_increment(&mut self, id: u32, position: u64) {
        if let Some(slot) = self.syncpoint_writes.get_mut(id as usize) {
            *slot = (*slot).max(position);
        }
    }

    /// `SyncpointIncrementLanded`.
    pub fn syncpoint_increment_landed(&self, id: u32, ran: u64) -> bool {
        self.syncpoint_writes.get(id as usize).is_some_and(|&pos| ran >= pos)
    }

    /// `NoteWriter`: compute work or a copy, which can write command lists.
    pub fn note_writer(&mut self, position: u64) {
        self.writer = self.writer.max(position);
    }

    /// `NotePlacedWriter`: what can write command lists in one range. O(1) across three granule
    /// tiers (256 B, 4 KiB, 1 MiB); writes larger than 256 MiB fall back to [`Self::note_writer`].
    pub fn note_place(&mut self, at: DAddr, size: u64, position: u64, _ran: u64) {
        match size {
            0 => {}
            _ if size <= FINE.2 => self.fine_places.note(at, size, position),
            _ if size <= PAGES.2 => self.page_places.note(at, size, position),
            _ if size <= HUGE_PLACES.2 => self.huge_places.note(at, size, position),
            _ => self.note_writer(position),
        }
    }

    /// `NoteSync`: what comes after this is fetched when the work before it is done.
    pub const fn note_sync(&mut self, position: u64) {
        if position > self.sync {
            self.sync = position;
        }
        if self.writer > self.synced_writer {
            self.synced_writer = self.writer;
        }
    }

    /// `WritesTarget`: once the back ran this, all that was sent and can write the range has done so.
    pub fn target(&self, at: DAddr, size: u64) -> u64 {
        if size == 0 {
            return 0;
        }
        self.anywhere.max(self.placed(at, size))
    }

    fn placed(&self, at: DAddr, size: u64) -> u64 {
        self.fine
            .target(at, size)
            .max(self.coarse.target(at, size))
            .max(self.semaphore_granules.target(at, size))
    }

    /// `OtherWritesTarget`: memory writes to `[at, at + size)` excluding semaphore releases placed
    /// by [`Self::note_semaphore_range`].
    pub fn other_target(&self, at: DAddr, size: u64) -> u64 {
        if size == 0 {
            return 0;
        }
        self.unplaced.max(self.fine.target(at, size)).max(self.coarse.target(at, size))
    }

    /// `MemoryWritesTarget`: the same without what goes through the caches.
    pub fn memory_target(&self, at: DAddr, size: u64) -> u64 {
        if size == 0 {
            return 0;
        }
        self.unplaced.max(self.placed(at, size))
    }

    /// `WaitForSyncedListWrites`: the same for a command list, which only waits for writers before the last wait.
    pub fn list_target(&self, at: DAddr, size: u64) -> u64 {
        if size == 0 {
            return 0;
        }
        let placed = self.placed(at, size).max(self.launch_target(at, size));
        self.synced_writer.max(placed.min(self.sync))
    }

    /// The last launch or large write that has the range among its places. O(1).
    fn launch_target(&self, at: DAddr, size: u64) -> u64 {
        self.fine_places
            .target(at, size)
            .max(self.page_places.target(at, size))
            .max(self.huge_places.target(at, size))
    }

    /// Last compute launch or copy that can write `[at, at + size)` (placed or unplaced),
    /// excluding 3D draws (`self.anywhere`).
    pub fn writer_target(&self, at: DAddr, size: u64) -> u64 {
        if size == 0 {
            return 0;
        }
        self.writer.max(self.launch_target(at, size))
    }

    /// Whether launches that came before the last wait, and that the back did not all do, are all that a list still waits for.
    pub fn is_launch_target(&self, at: DAddr, size: u64, ran: u64) -> bool {
        let other = self.synced_writer.max(self.placed(at, size).min(self.sync));
        other <= ran && self.launch_target(at, size).min(self.sync) > ran
    }

    /// `InMemory`: whether `write` has landed in guest memory (ran on back, and if fenced, its
    /// fence operation has also completed).
    #[inline]
    pub const fn in_memory(write: SemaphoreWrite, ran: u64, fenced_landed: u64) -> bool {
        write.position <= ran && (!write.fenced || write.position <= fenced_landed)
    }

    fn insert_semaphore(
        map: &mut HashMap<DAddr, SemaphoreWrite>,
        at: DAddr,
        write: SemaphoreWrite,
        ran: u64,
        fenced_landed: u64,
    ) {
        let at = at & !3;
        if map.len() >= SEMAPHORES {
            map.retain(|_, w| !Self::in_memory(*w, ran, fenced_landed));
        }
        if let Some(prev) = map.get(&at).copied()
            && !write.fenced
            && prev.fenced
            && !Self::in_memory(prev, ran, fenced_landed)
        {
            // An earlier fenced release may land after an immediate write: mark unknown/fenced.
            map.insert(
                at,
                SemaphoreWrite {
                    position: write.position,
                    payload: write.payload,
                    known: false,
                    at_least: false,
                    fenced: true,
                },
            );
            return;
        }
        map.insert(at, write);
    }

    /// `NoteSemaphoreWrite`. `ran` and `fenced_landed` say how far the back and its fences are.
    pub fn note_semaphore(
        &mut self,
        at: DAddr,
        write: SemaphoreWrite,
        ran: u64,
        fenced_landed: u64,
    ) {
        Self::insert_semaphore(&mut self.semaphores, at, write, ran, fenced_landed);
        self.note_semaphore_range(at & !3, 4, write.position);
    }

    /// `NoteMirrorSemaphoreWrite`.
    pub fn note_mirror_semaphore(
        &mut self,
        at: DAddr,
        write: SemaphoreWrite,
        ran: u64,
        fenced_landed: u64,
    ) {
        Self::insert_semaphore(&mut self.mirror_semaphores, at, write, ran, fenced_landed);
        self.note_semaphore_range(at & !3, 4, write.position);
    }

    /// `NoteUnknownWrites`: notes each 4-byte word in `[at, at + size)` as unknown.
    pub fn note_unknown_writes(
        &mut self,
        at: DAddr,
        size: u64,
        position: u64,
        landing: Landing,
        mirror: bool,
        (ran, fenced_landed): (u64, u64),
    ) {
        let write = SemaphoreWrite {
            position,
            payload: 0,
            known: false,
            at_least: false,
            fenced: landing == Landing::Fenced,
        };
        let mut offset = 0;
        while offset < size {
            if mirror {
                self.note_mirror_semaphore(at + offset, write, ran, fenced_landed);
            } else {
                self.note_semaphore(at + offset, write, ran, fenced_landed);
            }
            offset += 4;
        }
    }

    /// `QueuedSemaphoreWriteAt`: the last direct release of a word that has NOT landed in memory yet.
    pub fn semaphore(&self, at: DAddr, ran: u64, fenced_landed: u64) -> Option<SemaphoreWrite> {
        let w = self.semaphores.get(&(at & !3)).copied()?;
        (!Self::in_memory(w, ran, fenced_landed)).then_some(w)
    }

    /// `QueuedMirrorSemaphoreWriteAt`: the last mirror release of a word that has NOT landed yet.
    pub fn mirror_semaphore(
        &self,
        at: DAddr,
        ran: u64,
        fenced_landed: u64,
    ) -> Option<SemaphoreWrite> {
        let w = self.mirror_semaphores.get(&(at & !3)).copied()?;
        (!Self::in_memory(w, ran, fenced_landed)).then_some(w)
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
        assert_eq!(writes.target(0x9000_0000, 4), 6);
        writes.note_caches(8);
        assert_eq!((writes.target(0x90, 4), writes.memory_target(0x90, 4)), (8, 6));
        // A list in it waits for it, too, and no other.
        writes.note_sync(9);
        assert_eq!((writes.list_target(0xfff_fff0, 4), writes.list_target(0x9000_0000, 4)), (7, 7));
        let mut writes = Writes::default();
        writes.note(0, 0x1000_0000, 6);
        writes.note_sync(9);
        assert_eq!((writes.list_target(0xfff_fff0, 4), writes.list_target(0x9000_0000, 4)), (6, 0));
    }

    #[test]
    fn a_launch_holds_up_lists_where_it_writes_alone() {
        let mut writes = Writes::default();
        writes.note_place(0x1000, 0x100, 3, 0);
        writes.note_sync(4);
        assert_eq!((writes.list_target(0x10f0, 0x20), writes.list_target(0x1100, 4)), (3, 0));
        assert_eq!(writes.memory_target(0x1000, 4), 0);
        let is_launch = |writes: &Writes, ran| writes.is_launch_target(0x1000, 4, ran);
        assert_eq!((is_launch(&writes, 2), is_launch(&writes, 3)), (true, false));
        writes.note(0x1000, 4, 4);
        assert!(!is_launch(&writes, 2));
        // Huge range (> 256 MiB) falls back to unplaced writer.
        let mut writes = Writes::default();
        writes.note_place(0, HUGE_PLACES.2 + 0x1000, 7000, 0);
        writes.note_sync(9999);
        assert_eq!(writes.list_target(0x9000_0000, 4), 7000);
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

    #[test]
    fn semaphore_release_does_not_clobber_other_writes_target_in_same_granule() {
        let mut writes = Writes::default();
        let w = SemaphoreWrite {
            position: 10,
            payload: 5,
            known: true,
            at_least: false,
            fenced: false,
        };
        writes.note_semaphore(0x1000, w, 0, 0);
        assert_eq!(writes.memory_target(0x1004, 4), 10);
        assert_eq!(writes.other_target(0x1004, 4), 0);
        assert!(writes.semaphore(0x1000, 9, 9).is_some());
        assert!(writes.semaphore(0x1000, 10, 10).is_none());
    }

    #[test]
    fn fenced_semaphore_clears_once_fences_land() {
        let mut writes = Writes::default();
        let w =
            SemaphoreWrite { position: 20, payload: 7, known: true, at_least: false, fenced: true };
        writes.note_semaphore(0x2000, w, 0, 0);
        // Still queued before back runs it.
        assert!(writes.semaphore(0x2000, 19, 0).is_some());
        // Still pending after back runs it, until fences land.
        assert!(writes.semaphore(0x2000, 20, 19).is_some());
        // Cleared once both back and fences reach position 20.
        assert!(writes.semaphore(0x2000, 20, 20).is_none());
        // A later unfenced write does not become unknown once the earlier fenced write landed.
        let w2 = SemaphoreWrite {
            position: 30,
            payload: 8,
            known: true,
            at_least: false,
            fenced: false,
        };
        writes.note_semaphore(0x2000, w2, 20, 20);
        let q = writes.semaphore(0x2000, 25, 20).unwrap();
        assert!(q.known);
        assert!(!q.fenced);
        assert_eq!(q.payload, 8);
    }
}
