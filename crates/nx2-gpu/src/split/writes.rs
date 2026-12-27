//! What the work that the back has still to do writes to memory, so that the front waits for this work alone before it reads
//! (`GpuSplit::NoteWrite`, `WaitForWrites`, `NoteSemaphoreWrite`, `NotePlacedWriter` in `video_core/gpu_split` (upstream reference)).
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

use crate::memory_manager::DAddr;
use crate::port::SYNCPOINTS;

/// Fast non-cryptographic multiply-shift hasher for `DAddr` keys in hot semaphore tracking maps.
#[derive(Default)]
struct FastU64Hasher(u64);

impl Hasher for FastU64Hasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = self.0;
        for &b in bytes {
            h = h.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ u64::from(b);
        }
        self.0 = h;
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        let x = i.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        self.0 = x ^ (x >> 32);
    }
}

type SemaphoreMap = HashMap<DAddr, SemaphoreWrite, BuildHasherDefault<FastU64Hasher>>;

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
    #[inline(always)]
    fn note(&mut self, granule: u64, position: u64) {
        if self.positions[0] != 0 && self.granules[0] == granule {
            self.positions[0] = self.positions[0].max(position);
            return;
        }
        if self.positions[1] != 0 && self.granules[1] == granule {
            self.positions[1] = self.positions[1].max(position);
            return;
        }
        if self.positions[2] != 0 && self.granules[2] == granule {
            self.positions[2] = self.positions[2].max(position);
            return;
        }
        if self.positions[3] != 0 && self.granules[3] == granule {
            self.positions[3] = self.positions[3].max(position);
            return;
        }
        let mut oldest = 0usize;
        let mut oldest_pos = self.positions[0];
        if self.positions[1] < oldest_pos {
            oldest = 1;
            oldest_pos = self.positions[1];
        }
        if self.positions[2] < oldest_pos {
            oldest = 2;
            oldest_pos = self.positions[2];
        }
        if self.positions[3] < oldest_pos {
            oldest = 3;
            oldest_pos = self.positions[3];
        }
        self.evicted = self.evicted.max(oldest_pos);
        self.granules[oldest] = granule;
        self.positions[oldest] = position;
    }

    /// `SetTarget`.
    #[inline(always)]
    fn target(&self, granule: u64) -> u64 {
        if self.positions[0] != 0 && self.granules[0] == granule {
            return self.positions[0];
        }
        if self.positions[1] != 0 && self.granules[1] == granule {
            return self.positions[1];
        }
        if self.positions[2] != 0 && self.granules[2] == granule {
            return self.positions[2];
        }
        if self.positions[3] != 0 && self.granules[3] == granule {
            return self.positions[3];
        }
        self.evicted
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

    #[inline(always)]
    const fn slot(&self, granule: u64) -> usize {
        (granule.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> (64 - self.slot_bits)) as usize
    }

    #[inline(always)]
    fn note(&mut self, at: DAddr, size: u64, position: u64) {
        if size == 0 {
            return;
        }
        let g0 = at >> self.granule_bits;
        let g1 = (at + size - 1) >> self.granule_bits;
        if g0 == g1 {
            let slot = self.slot(g0);
            self.sets[slot].note(g0, position);
            return;
        }
        for granule in g0..=g1 {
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
    /// `last_shim_write`: the last entry that incremented a syncpoint (macros can read the
    /// syncpoint shim via DMA).
    last_shim_write: u64,
    /// `last_noted_write`: latest position of any write noted in `fine`, `coarse`,
    /// `semaphore_granules`, or `unplaced` (O(1) answer for reads > `FINE.2`).
    last_noted_write: u64,
    /// `last_other_write`: latest position of any non-semaphore write (`fine`, `coarse`,
    /// `unplaced`), for O(1) `other_target` on reads > `FINE.2`.
    last_other_write: u64,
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
    /// Last single-granule `fine` note `(granule, position)` to skip repeated per-word notes
    /// within the same 256-byte granule at the same coalesced ring position (`CONST_BUFFER_DATA`).
    last_fine_granule: u64,
    last_fine_pos: u64,
    semaphores: SemaphoreMap,
    semaphores_limit: usize,
    semaphores_max_fenced: u64,
    mirror_semaphores: SemaphoreMap,
    mirror_semaphores_limit: usize,
    mirror_semaphores_max_fenced: u64,
    /// 16-byte-aligned unknown fenced reports (`ZPassPixelCount64` etc.): stores one `u64`
    /// position per 16-byte report instead of 4 `SemaphoreWrite` entries in `semaphores`.
    wide_fenced: HashMap<DAddr, u64, BuildHasherDefault<FastU64Hasher>>,
    wide_fenced_limit: usize,
    wide_fenced_max: u64,
}

impl Default for Writes {
    fn default() -> Self {
        Self {
            fine: Table::new(FINE),
            coarse: Table::new(COARSE),
            semaphore_granules: Table::new(FINE),
            anywhere: 0,
            unplaced: 0,
            last_shim_write: 0,
            last_noted_write: 0,
            last_other_write: 0,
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
            last_fine_granule: u64::MAX,
            last_fine_pos: 0,
            semaphores: SemaphoreMap::default(),
            semaphores_limit: SEMAPHORES,
            semaphores_max_fenced: 0,
            mirror_semaphores: SemaphoreMap::default(),
            mirror_semaphores_limit: SEMAPHORES,
            mirror_semaphores_max_fenced: 0,
            wide_fenced: HashMap::default(),
            wide_fenced_limit: SEMAPHORES,
            wide_fenced_max: 0,
        }
    }
}

impl Writes {
    /// `NoteWrite`: a write to a known place.
    pub fn note(&mut self, at: DAddr, size: u64, position: u64) {
        if size == 0 {
            return;
        }
        self.last_noted_write = self.last_noted_write.max(position);
        self.last_other_write = self.last_other_write.max(position);
        if at.checked_add(size).is_none() || size > COARSE.2 {
            self.note_anywhere(position);
        } else if size <= FINE.2 {
            let g0 = at >> FINE.0;
            let g1 = (at + size - 1) >> FINE.0;
            if g0 == g1 && g0 == self.last_fine_granule && position <= self.last_fine_pos {
                return;
            }
            self.fine.note(at, size, position);
            if g0 == g1 {
                self.last_fine_granule = g0;
                self.last_fine_pos = position;
            }
        } else {
            self.coarse.note(at, size, position);
        }
    }

    /// `NoteSemaphoreRelease`: placed apart from general writes so neighboring words in the same
    /// 256-byte granule stay clear for [`Self::other_target`].
    pub fn note_semaphore_range(&mut self, at: DAddr, size: u64, position: u64) {
        if size == 0 {
            return;
        }
        self.last_noted_write = self.last_noted_write.max(position);
        if at.checked_add(size).is_none() || size > FINE.2 {
            self.note(at, size, position);
        } else {
            self.semaphore_granules.note(at, size, position);
        }
    }

    /// `NoteShimWrite`: syncpoint increment visible through the syncpoint shim page.
    pub fn note_shim_write(&mut self, position: u64) {
        self.last_shim_write = self.last_shim_write.max(position);
    }

    /// Latest queued syncpoint shim write position.
    #[inline]
    pub const fn last_shim_write(&self) -> u64 {
        self.last_shim_write
    }

    /// `last_any_write`: latest queued entry that can write anywhere (caches or unplaced).
    #[inline]
    pub const fn last_any_write(&self) -> u64 {
        self.anywhere
    }

    /// `NoteCacheWrite`: draws and launches.
    pub fn note_caches(&mut self, position: u64) {
        self.anywhere = self.anywhere.max(position);
    }

    /// `NoteUnplacedWrite`.
    pub fn note_anywhere(&mut self, position: u64) {
        self.unplaced = self.unplaced.max(position);
        self.last_noted_write = self.last_noted_write.max(position);
        self.last_other_write = self.last_other_write.max(position);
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

    /// `NotePlacedWriter` (`gpu_split.cpp:1201-1246`): records an in-flight compute/copy
    /// destination range aligned to 4 KiB pages (matching `Nx2MarkGpuWritten` / `Nx2ReadListCopy`
    /// page granularity) in the circular ring, coalescing same-epoch writes and pruning completed
    /// entries (`<= ran`).
    pub fn note_place(&mut self, at: DAddr, size: u64, position: u64, ran: u64) {
        if size == 0 {
            return;
        }
        let begin = at & !0xfff;
        let Some(end) = at.checked_add(size).and_then(|e| e.checked_add(0xfff)).map(|e| e & !0xfff)
        else {
            return self.note_writer(position);
        };
        if self.placed_head != self.placed_tail {
            let back =
                &mut self.placed_writers[((self.placed_tail - 1) as usize) & PLACED_WRITERS_MASK];
            if back.position == position && begin <= back.end && back.begin <= end {
                back.begin = back.begin.min(begin);
                back.end = back.end.max(end);
                self.stamp_placed_hint(begin, end, position);
                return;
            }
            if back.position > self.sync && begin >= back.begin && end <= back.end {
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
            PlacedWriter { begin, end, position };
        self.placed_tail += 1;
        if position <= self.sync && self.placed_synced_tail + 1 == self.placed_tail {
            self.placed_synced_tail = self.placed_tail;
        }
        self.stamp_placed_hint(begin, end, position);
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
        let begin = at & !0xfff;
        let end = at.saturating_add(size).saturating_add(0xfff) & !0xfff;
        if end <= begin {
            return 0;
        }
        // O(1) non-overlap reject when no >64 KiB placed write is ahead of `floor`.
        if end - begin <= PLACED_HINT_MAX_BYTES && self.placed_large_pos <= floor {
            let first = begin >> 12;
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
            if w.begin < end && begin < w.end {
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
        let synced_unplaced = self.writer.min(self.sync);
        if synced_unplaced > self.synced_writer {
            self.synced_writer = synced_unplaced;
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
        let base = self.anywhere.max(self.last_shim_write);
        if size > FINE.2 || at.checked_add(size).is_none() {
            return base.max(self.last_noted_write);
        }
        base.max(self.placed(at, size))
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
        if size > FINE.2 || at.checked_add(size).is_none() {
            return self.unplaced.max(self.last_other_write);
        }
        self.unplaced.max(self.fine.target(at, size)).max(self.coarse.target(at, size))
    }

    /// `MemoryWritesTarget`: the same without what goes through the caches.
    pub fn memory_target(&self, at: DAddr, size: u64) -> u64 {
        if size == 0 {
            return 0;
        }
        if size > FINE.2 || at.checked_add(size).is_none() {
            return self.unplaced.max(self.last_noted_write);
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
        let synced_unplaced = self.synced_writer.min(self.sync);
        let floor = synced_unplaced.max(ran);
        let placed = if floor >= self.sync {
            0
        } else {
            self.placed_writers_target(at, size, self.sync, floor, self.placed_synced_tail)
        };
        synced_unplaced.max(placed)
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

    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::too_many_arguments)]
    fn insert_semaphore(
        map: &mut SemaphoreMap,
        limit: &mut usize,
        map_max_fenced: &mut u64,
        other: &SemaphoreMap,
        other_max_fenced: u64,
        wide_fenced: &HashMap<DAddr, u64, BuildHasherDefault<FastU64Hasher>>,
        wide_fenced_max: u64,
        at: DAddr,
        write: SemaphoreWrite,
        ran: u64,
        fenced_landed: u64,
    ) {
        let word = at & !3;
        if map.len() >= *limit {
            // Adaptive threshold (upstream `gpu_split.cpp:731-741`): avoids O(N^2) full-map scans
            // on every insert when more than `SEMAPHORES` fenced writes remain in flight.
            map.retain(|_, w| !Self::in_memory(*w, ran, fenced_landed));
            *limit = SEMAPHORES.max(map.len().saturating_mul(2));
        }
        if write.fenced {
            *map_max_fenced = (*map_max_fenced).max(write.position);
            map.insert(word, write);
            return;
        }
        let other_has_fenced = other_max_fenced > fenced_landed
            && !other.is_empty()
            && other
                .get(&word)
                .copied()
                .is_some_and(|prev| prev.fenced && !Self::in_memory(prev, ran, fenced_landed));
        let wide_has_fenced = wide_fenced_max > fenced_landed
            && !wide_fenced.is_empty()
            && wide_fenced.get(&(word & !15)).is_some_and(|&pos| pos > fenced_landed);
        if other_has_fenced || wide_has_fenced {
            *map_max_fenced = (*map_max_fenced).max(write.position);
            map.insert(
                word,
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
        if *map_max_fenced <= fenced_landed {
            map.insert(word, write);
            return;
        }
        match map.entry(word) {
            std::collections::hash_map::Entry::Occupied(mut entry) => {
                let prev = *entry.get();
                if prev.fenced && !Self::in_memory(prev, ran, fenced_landed) {
                    *map_max_fenced = (*map_max_fenced).max(write.position);
                    entry.insert(SemaphoreWrite {
                        position: write.position,
                        payload: write.payload,
                        known: false,
                        at_least: false,
                        fenced: true,
                    });
                } else {
                    entry.insert(write);
                }
            }
            std::collections::hash_map::Entry::Vacant(entry) => {
                entry.insert(write);
            }
        }
    }

    /// Fast path for 16-byte-aligned unknown fenced reports (`ZPassPixelCount64` etc., non-mirror):
    /// records one `u64` entry per 16-byte report and marks `semaphore_granules` once instead of
    /// 4 separate `SemaphoreWrite` inserts.
    #[inline]
    pub fn note_wide_unknown_fenced(&mut self, at: DAddr, position: u64, fenced_landed: u64) {
        debug_assert!(at.is_multiple_of(16));
        if self.wide_fenced.len() >= self.wide_fenced_limit {
            self.wide_fenced.retain(|_, &mut pos| pos > fenced_landed);
            self.wide_fenced_limit = SEMAPHORES.max(self.wide_fenced.len().saturating_mul(2));
        }
        self.wide_fenced_max = self.wide_fenced_max.max(position);
        self.wide_fenced.insert(at, position);
        self.note_semaphore_range(at, 16, position);
    }

    /// `NoteSemaphoreWrite`. `ran` and `fenced_landed` say how far the back and its fences are.
    pub fn note_semaphore(
        &mut self,
        at: DAddr,
        write: SemaphoreWrite,
        ran: u64,
        fenced_landed: u64,
    ) {
        if !at.is_multiple_of(4) {
            let word = at & !3;
            let unknown = SemaphoreWrite { known: false, at_least: false, payload: 0, ..write };
            Self::insert_semaphore(
                &mut self.semaphores,
                &mut self.semaphores_limit,
                &mut self.semaphores_max_fenced,
                &self.mirror_semaphores,
                self.mirror_semaphores_max_fenced,
                &self.wide_fenced,
                self.wide_fenced_max,
                word,
                unknown,
                ran,
                fenced_landed,
            );
            Self::insert_semaphore(
                &mut self.semaphores,
                &mut self.semaphores_limit,
                &mut self.semaphores_max_fenced,
                &self.mirror_semaphores,
                self.mirror_semaphores_max_fenced,
                &self.wide_fenced,
                self.wide_fenced_max,
                word + 4,
                unknown,
                ran,
                fenced_landed,
            );
            self.note_semaphore_range(word, 8, write.position);
            return;
        }
        Self::insert_semaphore(
            &mut self.semaphores,
            &mut self.semaphores_limit,
            &mut self.semaphores_max_fenced,
            &self.mirror_semaphores,
            self.mirror_semaphores_max_fenced,
            &self.wide_fenced,
            self.wide_fenced_max,
            at,
            write,
            ran,
            fenced_landed,
        );
        self.note_semaphore_range(at, 4, write.position);
    }

    /// `NoteMirrorSemaphoreWrite`.
    pub fn note_mirror_semaphore(
        &mut self,
        at: DAddr,
        write: SemaphoreWrite,
        ran: u64,
        fenced_landed: u64,
    ) {
        if !at.is_multiple_of(4) {
            let word = at & !3;
            let unknown = SemaphoreWrite { known: false, at_least: false, payload: 0, ..write };
            Self::insert_semaphore(
                &mut self.mirror_semaphores,
                &mut self.mirror_semaphores_limit,
                &mut self.mirror_semaphores_max_fenced,
                &self.semaphores,
                self.semaphores_max_fenced,
                &self.wide_fenced,
                self.wide_fenced_max,
                word,
                unknown,
                ran,
                fenced_landed,
            );
            Self::insert_semaphore(
                &mut self.mirror_semaphores,
                &mut self.mirror_semaphores_limit,
                &mut self.mirror_semaphores_max_fenced,
                &self.semaphores,
                self.semaphores_max_fenced,
                &self.wide_fenced,
                self.wide_fenced_max,
                word + 4,
                unknown,
                ran,
                fenced_landed,
            );
            self.note_semaphore_range(word, 8, write.position);
            return;
        }
        Self::insert_semaphore(
            &mut self.mirror_semaphores,
            &mut self.mirror_semaphores_limit,
            &mut self.mirror_semaphores_max_fenced,
            &self.semaphores,
            self.semaphores_max_fenced,
            &self.wide_fenced,
            self.wide_fenced_max,
            at,
            write,
            ran,
            fenced_landed,
        );
        self.note_semaphore_range(at, 4, write.position);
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
        let direct = self
            .semaphores
            .get(&(at & !3))
            .copied()
            .filter(|&w| !Self::in_memory(w, ran, fenced_landed));
        let wide = if self.wide_fenced_max > fenced_landed {
            self.wide_fenced.get(&(at & !15)).copied().filter(|&pos| pos > fenced_landed).map(
                |position| SemaphoreWrite {
                    position,
                    payload: 0,
                    known: false,
                    at_least: false,
                    fenced: true,
                },
            )
        } else {
            None
        };
        match (direct, wide) {
            (Some(a), Some(b)) => Some(if b.position >= a.position { b } else { a }),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        }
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
        // NoteWrite > 16 MiB notes unplaced memory writes; NotePlacedWriter tracks command-list
        // writers separately (upstream `gpu_split.cpp:1089`).
        let mut writes = Writes::default();
        writes.note(0, 0x1000_0000, 6);
        writes.note_place(0, 0x1000_0000, 6, 0);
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
        // Placed writers are 4 KiB page-aligned (upstream `gpu_split.cpp:1205, 1273`), so any
        // offset on page 0x1000 overlaps while page 0x2000 does not.
        assert_eq!((writes.list_target(0x10f0, 0x20, 0), writes.list_target(0x2000, 4, 0)), (3, 0));
        assert_eq!(writes.list_target(0x1100, 4, 0), 3);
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

    #[test]
    fn shim_writes_cross_map_fenced_collisions_and_unaligned_semaphores() {
        let mut writes = Writes::default();
        writes.note_shim_write(12);
        assert_eq!(writes.target(0x5000, 4), 12);
        assert_eq!(writes.memory_target(0x5000, 4), 0);

        // Cross-map fenced collision: a pending fenced mirror release makes a subsequent unfenced
        // direct write on the same word unknown and fenced.
        let fenced_mirror =
            SemaphoreWrite { position: 20, payload: 5, known: true, at_least: false, fenced: true };
        let direct_unfenced = SemaphoreWrite {
            position: 25,
            payload: 6,
            known: true,
            at_least: false,
            fenced: false,
        };
        writes.note_mirror_semaphore(0x3000, fenced_mirror, 0, 0);
        writes.note_semaphore(0x3000, direct_unfenced, 20, 10);
        let q = writes.semaphore(0x3000, 20, 10).unwrap();
        assert!(!q.known);
        assert!(q.fenced);

        // Unaligned semaphore release marks both covering 4-byte words unknown.
        let aligned_w = SemaphoreWrite {
            position: 30,
            payload: 9,
            known: true,
            at_least: false,
            fenced: false,
        };
        writes.note_semaphore(0x4002, aligned_w, 0, 0);
        assert!(!writes.semaphore(0x4000, 0, 0).unwrap().known);
        assert!(!writes.semaphore(0x4004, 0, 0).unwrap().known);
    }

    #[test]
    fn semaphore_cleanup_threshold_adapts_and_reclaims() {
        let mut writes = Writes::default();
        // Insert more than SEMAPHORES unlanded fenced writes: limit doubles instead of scanning
        // every insert at a fixed 4096 cap.
        for i in 0..(SEMAPHORES + 32) {
            let w = SemaphoreWrite {
                position: (i + 1) as u64,
                payload: i as u32,
                known: true,
                at_least: false,
                fenced: true,
            };
            writes.note_semaphore(0x10_0000 + (i as u64) * 4, w, (i + 1) as u64, 0);
        }
        assert!(writes.semaphores_limit >= SEMAPHORES * 2);
        assert_eq!(writes.semaphores.len(), SEMAPHORES + 32);

        // Once fences land and the next cleanup triggers, landed entries are reclaimed and the
        // threshold drops back to the base floor.
        let limit = writes.semaphores_limit;
        let landed = (limit + 1) as u64;
        for i in (SEMAPHORES + 32)..=limit {
            let w = SemaphoreWrite {
                position: (i + 1) as u64,
                payload: i as u32,
                known: true,
                at_least: false,
                fenced: true,
            };
            writes.note_semaphore(0x10_0000 + (i as u64) * 4, w, landed, landed);
        }
        assert_eq!(writes.semaphores_limit, SEMAPHORES);
        assert!(writes.semaphores.len() <= 2);
    }
}
