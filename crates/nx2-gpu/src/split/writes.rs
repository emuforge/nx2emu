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
/// `MaxPlacedWriters`: circular ring capacity for in-flight placed compute/copy writers.
const PLACED_WRITERS: usize = 2048;
const PLACED_WRITERS_MASK: usize = PLACED_WRITERS - 1;
/// Direct-mapped 4 KiB page max-position prefilter for `placed_writers` (O(1) non-overlap reject).
const PLACED_PAGE_SLOTS: usize = 1024;
const PLACED_PAGE_MASK: usize = PLACED_PAGE_SLOTS - 1;
/// Ranges larger than 64 KiB stamp `placed_large_pos` instead of walking >16 page slots.
const PLACED_HINT_MAX_BYTES: u64 = 64 * 1024;
/// `WriteWays`.
const WAYS: usize = 4;

#[inline]
const fn placed_page_slot(page: u64) -> usize {
    (page.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 54) as usize & PLACED_PAGE_MASK
}
/// Notes of semaphores are cleared of what is done when there are more.
const SEMAPHORES: usize = 4096;

/// `PlacedWriter` (`gpu_split.h:1825`): an in-flight compute/copy destination range `[begin, end)`
/// written at split ring `position`.
#[derive(Clone, Copy, Default)]
struct PlacedWriter {
    begin: DAddr,
    end: DAddr,
    position: u64,
}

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
    /// `placed_writers` (`gpu_split.cpp:1201-1287`): exact in-flight compute/copy destination
    /// ranges ordered by `position`. Pruned in O(1) amortized from `placed_head` once executed.
    placed_writers: Box<[PlacedWriter; PLACED_WRITERS]>,
    placed_head: u64,
    placed_tail: u64,
    /// Upper index (exclusive) in `placed_writers` of entries with `position <= self.sync`.
    placed_synced_tail: u64,
    /// O(1) 4 KiB page max-position prefilter over `placed_writers` (zero false negatives; any
    /// slot `> floor` falls through to exact reverse scan of `placed_writers`).
    placed_page_max: Box<[u64; PLACED_PAGE_SLOTS]>,
    /// Latest `position` of any placed writer whose size exceeded [`PLACED_HINT_MAX_BYTES`].
    placed_large_pos: u64,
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
            placed_writers: Box::new([PlacedWriter::default(); PLACED_WRITERS]),
            placed_head: 0,
            placed_tail: 0,
            placed_synced_tail: 0,
            placed_page_max: Box::new([0; PLACED_PAGE_SLOTS]),
            placed_large_pos: 0,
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

    /// Ring position of the latest queued increment for syncpoint `id`.
    #[inline]
    pub fn syncpoint_write_position(&self, id: u32) -> Option<u64> {
        self.syncpoint_writes.get(id as usize).copied()
    }

    /// `NoteWriter`: compute work or a copy, which can write command lists.
    pub fn note_writer(&mut self, position: u64) {
        self.writer = self.writer.max(position);
    }

    #[inline]
    fn stamp_placed_hint(&mut self, begin: DAddr, end: DAddr, position: u64) {
        let size = end.saturating_sub(begin);
        if size == 0 {
            return;
        }
        if size <= PLACED_HINT_MAX_BYTES {
            let first = begin >> 12;
            let last = (end - 1) >> 12;
            for page in first..=last {
                let slot = placed_page_slot(page);
                if position > self.placed_page_max[slot] {
                    self.placed_page_max[slot] = position;
                }
            }
        } else if position > self.placed_large_pos {
            self.placed_large_pos = position;
        }
    }

    /// `NotePlacedWriter` (`gpu_split.cpp:1201-1246`): records an exact compute/copy destination
    /// range `[at, at + size)` in the circular in-flight ring, coalescing same-epoch writes and
    /// pruning completed entries (`<= ran`).
    pub fn note_place(&mut self, at: DAddr, size: u64, position: u64, ran: u64) {
        if size == 0 {
            return;
        }
        let Some(end) = at.checked_add(size) else {
            return self.note_writer(position);
        };
        if self.placed_head != self.placed_tail {
            let back =
                &mut self.placed_writers[((self.placed_tail - 1) as usize) & PLACED_WRITERS_MASK];
            if back.position == position && at <= back.end && back.begin <= end {
                back.begin = back.begin.min(at);
                back.end = back.end.max(end);
                self.stamp_placed_hint(at, end, position);
                return;
            }
            if back.position > self.sync && at >= back.begin && end <= back.end {
                let (b_begin, b_end) = (back.begin, back.end);
                let new_pos = back.position.max(position);
                back.position = new_pos;
                self.stamp_placed_hint(b_begin, b_end, new_pos);
                return;
            }
        }
        self.prune_placed(ran);
        if self.placed_tail - self.placed_head == PLACED_WRITERS as u64 {
            let evicted =
                self.placed_writers[(self.placed_head as usize) & PLACED_WRITERS_MASK].position;
            self.placed_head += 1;
            if self.placed_synced_tail < self.placed_head {
                self.placed_synced_tail = self.placed_head;
            }
            self.writer = self.writer.max(evicted);
            if evicted <= self.sync {
                self.synced_writer = self.synced_writer.max(evicted);
            }
        }
        self.placed_writers[(self.placed_tail as usize) & PLACED_WRITERS_MASK] =
            PlacedWriter { begin: at, end, position };
        self.placed_tail += 1;
        if position <= self.sync && self.placed_synced_tail + 1 == self.placed_tail {
            self.placed_synced_tail = self.placed_tail;
        }
        self.stamp_placed_hint(at, end, position);
    }

    #[inline]
    fn prune_placed(&mut self, ran: u64) {
        while self.placed_head != self.placed_tail
            && self.placed_writers[(self.placed_head as usize) & PLACED_WRITERS_MASK].position
                <= ran
        {
            self.placed_head += 1;
        }
        if self.placed_synced_tail < self.placed_head {
            self.placed_synced_tail = self.placed_head;
        }
    }

    /// `SyncedWritersPending`: fast check for whether any synced compute/copy writer is still
    /// ahead of `ran`, letting `front_list` skip per-range lookups completely when false.
    #[inline]
    pub fn has_synced_writers_pending(&self, ran: u64) -> bool {
        self.sync > ran && (self.synced_writer > ran || self.placed_head < self.placed_synced_tail)
    }

    /// `PlacedWritersTarget` (`gpu_split.cpp:1260-1287`): latest in-flight placed writer with
    /// `floor < position <= max_position` overlapping `[at, at + size)`. Uses an O(1) 4 KiB page
    /// max-position prefilter and reverse early-exit scan since entries are ordered by `position`.
    #[inline]
    fn placed_writers_target(
        &self,
        at: DAddr,
        size: u64,
        max_position: u64,
        floor: u64,
        upper: u64,
    ) -> u64 {
        if self.placed_head >= upper || size == 0 || max_position <= floor {
            return 0;
        }
        let end = at.saturating_add(size);
        // O(1) non-overlap reject when no >64 KiB placed write is ahead of `floor`.
        if size <= PLACED_HINT_MAX_BYTES && self.placed_large_pos <= floor {
            let first = at >> 12;
            let last = (end - 1) >> 12;
            let mut hint = 0u64;
            for page in first..=last {
                hint = hint.max(self.placed_page_max[placed_page_slot(page)]);
            }
            if hint <= floor {
                return 0;
            }
        }
        // Entries are ordered by increasing `position`: scanning backwards returns on the very
        // first overlap and stops as soon as `w.position <= floor`.
        let mut i = upper;
        while i > self.placed_head {
            i -= 1;
            let w = self.placed_writers[(i as usize) & PLACED_WRITERS_MASK];
            if w.position <= floor {
                break;
            }
            if w.position > max_position {
                continue;
            }
            if w.begin < end && at < w.end {
                return w.position;
            }
        }
        0
    }

    /// `NoteSync`: what comes after this is fetched when the work before it is done.
    pub fn note_sync(&mut self, position: u64) {
        if position > self.sync {
            self.sync = position;
        }
        if self.writer > self.synced_writer {
            self.synced_writer = self.writer;
        }
        if self.placed_synced_tail < self.placed_head {
            self.placed_synced_tail = self.placed_head;
        }
        while self.placed_synced_tail < self.placed_tail
            && self.placed_writers[(self.placed_synced_tail as usize) & PLACED_WRITERS_MASK]
                .position
                <= self.sync
        {
            self.placed_synced_tail += 1;
        }
    }

    /// Last host sync position (`last_sync_position` for `GpuSplit::WaitForSync`).
    #[inline]
    pub const fn sync_position(&self) -> u64 {
        self.sync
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

    /// `WaitForSyncedListWrites` (`gpu_split.cpp:1297-1309`): target position a command list at
    /// `[at, at + size)` must wait for, checking only synced unplaced writers and exact in-flight
    /// placed writers (never `fine`/`coarse`/`semaphore_granules` false positives).
    #[inline]
    pub fn list_target(&mut self, at: DAddr, size: u64, ran: u64) -> u64 {
        if size == 0 || self.sync <= ran {
            return 0;
        }
        self.prune_placed(ran);
        let floor = self.synced_writer.max(ran);
        let placed = if floor >= self.sync {
            0
        } else {
            self.placed_writers_target(at, size, self.sync, floor, self.placed_synced_tail)
        };
        self.synced_writer.max(placed)
    }

    /// Last compute launch or copy that can write `[at, at + size)` (placed or unplaced),
    /// excluding 3D draws (`self.anywhere`).
    #[inline]
    pub fn writer_target(&self, at: DAddr, size: u64, ran: u64) -> u64 {
        if size == 0 {
            return 0;
        }
        let floor = self.writer.max(ran);
        self.writer.max(self.placed_writers_target(at, size, u64::MAX, floor, self.placed_tail))
    }

    /// Whether launches that came before the last wait, and that the back did not all do, are all that a list still waits for.
    pub fn is_launch_target(&self, at: DAddr, size: u64, ran: u64) -> bool {
        if self.synced_writer > ran || self.sync <= ran {
            return false;
        }
        let other = self.other_target(at, size).min(self.sync);
        other <= ran
            && self.placed_writers_target(at, size, self.sync, ran, self.placed_synced_tail) > ran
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
        assert_eq!(
            (writes.list_target(0xfff_fff0, 4, 0), writes.list_target(0x9000_0000, 4, 0)),
            (7, 7)
        );
        let mut writes = Writes::default();
        writes.note(0, 0x1000_0000, 6);
        writes.note_sync(9);
        assert_eq!(
            (writes.list_target(0xfff_fff0, 4, 0), writes.list_target(0x9000_0000, 4, 0)),
            (6, 0)
        );
    }

    #[test]
    fn a_launch_holds_up_lists_where_it_writes_alone() {
        let mut writes = Writes::default();
        writes.note_place(0x1000, 0x100, 3, 0);
        writes.note_sync(4);
        assert_eq!((writes.list_target(0x10f0, 0x20, 0), writes.list_target(0x1100, 4, 0)), (3, 0));
        assert_eq!(writes.memory_target(0x1000, 4), 0);
        let is_launch = |writes: &Writes, ran| writes.is_launch_target(0x1000, 4, ran);
        assert_eq!((is_launch(&writes, 2), is_launch(&writes, 3)), (true, false));
        writes.note(0x1000, 4, 4);
        assert!(!is_launch(&writes, 2));
        // Unrelated fine/coarse/semaphore writes never cause false-positive list waits.
        let mut writes = Writes::default();
        writes.note(0x2000, 0x10000, 5);
        writes.note_semaphore_range(0x2000, 4, 6);
        writes.note_sync(7);
        assert_eq!(writes.list_target(0x2000, 0x100, 0), 0);
        // Large placed range (> 256 MiB) stays exact without colliding with disjoint addresses.
        let mut writes = Writes::default();
        writes.note_place(0, (256 << 20) + 0x1000, 7000, 0);
        writes.note_sync(9999);
        assert_eq!(writes.list_target(0x1000, 4, 0), 7000);
        assert_eq!(writes.list_target(0x9000_0000, 4, 0), 0);
        // Eviction past PLACED_WRITERS safely falls back to synced_writer.
        let mut writes = Writes::default();
        for i in 0..=(PLACED_WRITERS as u64) {
            writes.note_place((i + 1) * 0x10_0000, 0x1000, i + 1, 0);
        }
        writes.note_sync(PLACED_WRITERS as u64 + 10);
        assert_eq!(writes.list_target(0x9999_0000, 4, 0), 1);
    }

    #[test]
    fn a_list_waits_only_for_what_came_before_the_last_wait() {
        let mut writes = Writes::default();
        writes.note_writer(3);
        assert_eq!(writes.list_target(0x1000, 4, 0), 0);
        writes.note_sync(4);
        writes.note_writer(9);
        assert_eq!(writes.list_target(0x1000, 4, 0), 3);
        writes.note_place(0x1000, 4, 10, 0);
        assert_eq!(writes.list_target(0x1000, 4, 0), 3);
        // Once the back passes the sync position, list_target returns 0 immediately.
        assert_eq!(writes.list_target(0x1000, 4, 4), 0);
    }

    #[test]
    fn placed_prefilter_and_reverse_scan_handle_post_sync_and_coalesced_writes() {
        let mut writes = Writes::default();
        // Synced write on page 0x10_0000, then post-sync writes on other pages.
        writes.note_place(0x10_0000, 0x200, 5, 0);
        writes.note_place(0x20_0000, 0x400, 7, 0);
        writes.note_sync(10);
        assert!(writes.has_synced_writers_pending(0));
        // Unrelated page rejects in O(1) via placed_page_max.
        assert_eq!(writes.list_target(0x30_0000, 0x100, 0), 0);
        // Overlapping synced pages return exact positions.
        assert_eq!(writes.list_target(0x10_0100, 0x100, 0), 5);
        assert_eq!(writes.list_target(0x20_0300, 0x100, 0), 7);
        // Once ran passes 7, both synced writers prune away and post-sync writes do not trigger
        // `has_synced_writers_pending`.
        writes.note_place(0x40_0000, 0x200, 15, 7);
        assert!(!writes.has_synced_writers_pending(7));
        assert_eq!(writes.writer_target(0x40_0100, 0x100, 7), 15);
        // Coalesced post-sync sub-range updates position and hint cleanly.
        writes.note_place(0x40_0080, 0x40, 20, 7);
        assert_eq!(writes.writer_target(0x40_0000, 0x40, 7), 20);
        assert_eq!(writes.writer_target(0x50_0000, 0x40, 7), 0);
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
