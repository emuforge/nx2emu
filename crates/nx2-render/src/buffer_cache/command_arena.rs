//! `video_core/buffer_cache/command_arena` (.h) (upstream reference).
//!
//! SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
//! SPDX-License-Identifier: GPL-3.0-or-later

use std::mem::{MaybeUninit, align_of, size_of};
use std::sync::atomic::{AtomicU64, Ordering};

/// Commands recorded by value, played in order later (NX2EMU_BUFFER_ARENA). Each record is a
/// header, a trivially copyable body and an optional array, 8-byte aligned. `clear` keeps the
/// storage, so a steady stream of records allocates nothing.
#[derive(Default)]
pub struct CommandArena {
    /// Words, so that a record is 8-byte aligned; a body can have padding.
    data: Vec<MaybeUninit<u64>>,
    records: usize,
}

#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct Header {
    pub kind: u16,
    /// Elements of the trailing array
    pub count: u16,
    /// Whole record, header included
    pub bytes: u32,
}

/// A record in an arena.
#[derive(Clone, Copy)]
pub struct Record<'a>(&'a [MaybeUninit<u64>]);

const ALIGN: usize = 8;

const fn array_offset<T, E>() -> usize {
    (size_of::<Header>() + size_of::<T>()).next_multiple_of(align_of::<E>())
}

impl CommandArena {
    pub fn push<T: Copy + 'static>(&mut self, kind: u16, body: &T) {
        self.push_array::<T, u8>(kind, body, &[]);
    }

    pub fn push_array<T: Copy + 'static, E: Copy + 'static>(
        &mut self,
        kind: u16,
        body: &T,
        array: &[E],
    ) {
        const { assert!(align_of::<T>() <= ALIGN && align_of::<E>() <= ALIGN) };
        assert!(array.len() <= 0xffff);
        let array_offset = array_offset::<T, E>();
        let bytes = (array_offset + size_of_val(array)).next_multiple_of(ALIGN);
        let start = self.data.len();
        self.data.resize(start + bytes / ALIGN, MaybeUninit::uninit());
        let header = Header { kind, count: array.len() as u16, bytes: bytes as u32 };
        let record = self.data[start..].as_mut_ptr().cast::<u8>();
        // SAFETY: the record has room for the header, the body and the array at these offsets, and
        // every one of them is aligned to at most the 8 bytes that the record is.
        unsafe {
            record.cast::<Header>().write(header);
            record.add(size_of::<Header>()).cast::<T>().write_unaligned(*body);
            let to = record.add(array_offset).cast::<E>();
            to.copy_from_nonoverlapping(array.as_ptr(), array.len());
        }
        self.records += 1;
    }

    /// Calls visit(kind, record) in recording order; `Record::body` and `Record::array` read one.
    pub fn for_each(&self, mut visit: impl FnMut(u16, Record<'_>)) {
        let mut rest = self.data.as_slice();
        while !rest.is_empty() {
            let header = Record(rest).header();
            let (record, next) = rest.split_at(header.bytes as usize / ALIGN);
            visit(header.kind, Record(record));
            rest = next;
        }
    }

    #[must_use]
    pub fn empty(&self) -> bool {
        self.data.is_empty()
    }

    #[must_use]
    pub fn records(&self) -> usize {
        self.records
    }

    #[must_use]
    pub fn bytes(&self) -> usize {
        self.data.len() * ALIGN
    }

    pub fn clear(&mut self) {
        self.data.clear();
        self.records = 0;
    }

    pub fn swap(&mut self, other: &mut Self) {
        std::mem::swap(self, other);
    }
}

impl<'a> Record<'a> {
    fn header(self) -> Header {
        // SAFETY: `push_array` wrote a header at the start of the record.
        unsafe { self.0.as_ptr().cast::<Header>().read() }
    }

    /// `T` is the body's type that the record was pushed with.
    #[must_use]
    pub fn body<T: Copy + 'static>(self) -> T {
        assert!(size_of::<Header>() + size_of::<T>() <= size_of_val(self.0));
        // SAFETY: it is in the record, where `push_array` wrote a `T`.
        unsafe {
            self.0.as_ptr().cast::<u8>().add(size_of::<Header>()).cast::<T>().read_unaligned()
        }
    }

    /// `T` and `E` are the types that the record was pushed with.
    #[must_use]
    pub fn array<T: Copy + 'static, E: Copy + 'static>(self) -> &'a [E] {
        let count = self.header().count as usize;
        let offset = array_offset::<T, E>();
        assert!(offset + count * size_of::<E>() <= size_of_val(self.0));
        // SAFETY: it is in the record, where `push_array` wrote `count` of `E`, aligned.
        unsafe {
            std::slice::from_raw_parts(self.0.as_ptr().cast::<u8>().add(offset).cast::<E>(), count)
        }
    }
}

/// The buffer side's clock. The recording thread stamps what it records with `now()`; whoever plays
/// the commands maps that stamp to the scheduler tick they go in (`map`). A stamp is free once it is
/// mapped and its tick is complete. One thread maps, any thread reads.
pub struct ArenaClock {
    next: AtomicU64,
    mapped: AtomicU64,
    // Only the mapping thread touches these.
    last_edge_tick: AtomicU64,
    edge_max_stamp: AtomicU64,
    max_tick: AtomicU64,
    out_of_order_maps: AtomicU64,
    ticks: Box<[AtomicU64]>,
    /// The first stamp of each tick, in map order. Edges below `edge_floor` were dropped by an
    /// out-of-order map.
    edges: AtomicU64,
    edge_floor: AtomicU64,
    edge_stamps: Box<[AtomicU64]>,
    edge_ticks: Box<[AtomicU64]>,
}

fn zeros(count: u64) -> Box<[AtomicU64]> {
    (0..count).map(|_| AtomicU64::new(0)).collect()
}

impl Default for ArenaClock {
    fn default() -> Self {
        Self {
            next: AtomicU64::new(1),
            mapped: AtomicU64::new(0),
            last_edge_tick: AtomicU64::new(Self::NO_EDGE_TICK),
            edge_max_stamp: AtomicU64::new(0),
            max_tick: AtomicU64::new(0),
            out_of_order_maps: AtomicU64::new(0),
            ticks: zeros(Self::WINDOW),
            edges: AtomicU64::new(0),
            edge_floor: AtomicU64::new(0),
            edge_stamps: zeros(Self::EDGE_WINDOW),
            edge_ticks: zeros(Self::EDGE_WINDOW),
        }
    }
}

impl ArenaClock {
    pub const WINDOW: u64 = 4096;
    /// Ticks whose first stamp is kept. A tick can take more than `WINDOW` stamps.
    pub const EDGE_WINDOW: u64 = 4096;
    const NO_EDGE_TICK: u64 = !0;
    /// Edges the mapping thread may add during one search before the search answers `bound`.
    const EDGE_SLACK: u64 = 64;

    /// The stamp of the commands recorded now, played at the next map.
    #[must_use]
    pub fn now(&self) -> u64 {
        self.next.load(Ordering::Acquire)
    }

    /// Ends the batch stamped `now()`, for a player that maps it later: what is recorded after it
    /// gets the next stamp. Returns the batch's stamp.
    pub fn close(&self) -> u64 {
        let stamp = self.next.load(Ordering::Relaxed);
        self.next.store(stamp + 1, Ordering::Release);
        stamp
    }

    /// The batch `stamp` goes in tick. Batches are mapped in order, and ticks never decrease.
    pub fn map_stamp(&self, stamp: u64, tick: u64) {
        // A tick below one mapped before would let a stamp answer earlier than it went in: map it
        // at the highest tick seen instead.
        let tick = tick.max(self.max_tick.load(Ordering::Relaxed));
        self.max_tick.store(tick, Ordering::Relaxed);
        self.ticks[(stamp % Self::WINDOW) as usize].store(tick, Ordering::Relaxed);
        // stamp != 0: stamps start at 1, and edge_max_stamp + 1 wraps to 0 past the last one.
        if stamp == self.edge_max_stamp.load(Ordering::Relaxed).wrapping_add(1) && stamp != 0 {
            self.edge_max_stamp.store(stamp, Ordering::Relaxed);
            if tick != self.last_edge_tick.load(Ordering::Relaxed) {
                self.add_edge(stamp, tick);
            }
        } else {
            self.map_off_order(stamp, tick);
        }
        self.mapped.store(stamp, Ordering::Release);
    }

    /// Extends the most recently mapped stamp's tick when the same unlent draw ended up recording
    /// into a later Vulkan submission (for example after `update_render_targets` flushed).
    pub fn extend_latest_stamp(&self, stamp: u64, tick: u64) {
        if self.mapped.load(Ordering::Relaxed) == stamp {
            let tick = tick.max(self.max_tick.load(Ordering::Relaxed));
            self.max_tick.store(tick, Ordering::Relaxed);
            self.ticks[(stamp % Self::WINDOW) as usize].store(tick, Ordering::Relaxed);
        }
    }

    /// The commands stamped `now()` go in tick, mapped before the next stamp opens.
    pub fn map(&self, tick: u64) {
        let stamp = self.next.load(Ordering::Relaxed);
        self.map_stamp(stamp, tick);
        self.next.store(stamp + 1, Ordering::Release);
    }

    /// Whether the host GPU completed a stamp; tick_done(tick) answers for a tick.
    #[must_use]
    pub fn is_free(&self, stamp: u64, tick_done: impl FnOnce(u64) -> bool) -> bool {
        self.tick_of(stamp).is_some_and(tick_done)
    }

    /// Maps of a stamp at or below the highest one mapped before: repeats or late (must be 0).
    #[must_use]
    pub fn out_of_order_maps(&self) -> u64 {
        self.out_of_order_maps.load(Ordering::Relaxed)
    }

    #[must_use]
    pub fn mapped(&self) -> u64 {
        self.mapped.load(Ordering::Acquire)
    }

    /// Reads the tick for a stamp known to be <= `last_mapped` (from a prior `mapped()`).
    #[must_use]
    pub fn tick_at(&self, stamp: u64, last_mapped: u64) -> u64 {
        if last_mapped - stamp > Self::WINDOW - 2 {
            return self.old_tick(stamp, last_mapped);
        }
        self.ticks[(stamp % Self::WINDOW) as usize].load(Ordering::Relaxed)
    }

    /// The tick a stamp went in, or a later one; None while it is not mapped.
    #[must_use]
    pub fn tick_of(&self, stamp: u64) -> Option<u64> {
        let last = self.mapped.load(Ordering::Acquire);
        (stamp <= last).then(|| self.tick_at(stamp, last))
    }

    fn add_edge(&self, stamp: u64, tick: u64) {
        // Release: a reader that sees an overwritten edge also sees `edges` past it.
        let edge = self.edges.load(Ordering::Relaxed);
        let at = (edge % Self::EDGE_WINDOW) as usize;
        self.edge_stamps[at].store(stamp, Ordering::Release);
        self.edge_ticks[at].store(tick, Ordering::Release);
        self.edges.store(edge + 1, Ordering::Release);
        self.last_edge_tick.store(tick, Ordering::Relaxed);
    }

    #[cold]
    fn map_off_order(&self, stamp: u64, tick: u64) {
        let edge_max_stamp = self.edge_max_stamp.load(Ordering::Relaxed);
        if stamp <= edge_max_stamp {
            // Out of order: a repeat, or a stamp skipped by an earlier map (must not happen).
            // Counted, and kept late for readers that see this map: every slot below this tick is
            // raised, and every edge kept so far is dropped.
            let maps = self.out_of_order_maps.load(Ordering::Relaxed);
            self.out_of_order_maps.store(maps + 1, Ordering::Relaxed);
            self.raise_slots(0, Self::WINDOW, tick);
            self.edge_floor.store(self.edges.load(Ordering::Relaxed), Ordering::Release);
            self.last_edge_tick.store(Self::NO_EDGE_TICK, Ordering::Relaxed);
            return;
        }
        // Stamps skipped here read as mapped from now on, and their slots can answer for older
        // stamps: give them this tick, which is never earlier than theirs.
        let first = edge_max_stamp + 1;
        let skipped = (stamp - first).min(Self::WINDOW - 1);
        self.raise_slots(stamp - skipped, skipped, tick);
        self.edge_max_stamp.store(stamp, Ordering::Relaxed);
        if tick != self.last_edge_tick.load(Ordering::Relaxed) {
            self.add_edge(first, tick);
        }
    }

    /// Raises the slots of `count` stamps from `first` to at least `tick`; never lowers one.
    fn raise_slots(&self, first: u64, count: u64, tick: u64) {
        for stamp in first..first + count {
            let slot = &self.ticks[(stamp % Self::WINDOW) as usize];
            if slot.load(Ordering::Relaxed) < tick {
                slot.store(tick, Ordering::Relaxed);
            }
        }
    }

    /// The tick of a stamp older than the window, or a later one: the tick of the last edge at or
    /// before it, at most the oldest tick the window keeps.
    #[cold]
    fn old_tick(&self, stamp: u64, last: u64) -> u64 {
        let oldest = (last - (Self::WINDOW - 2)) % Self::WINDOW;
        let bound = self.ticks[oldest as usize].load(Ordering::Relaxed);
        let count = self.edges.load(Ordering::Acquire);
        let kept_from = self.edge_floor.load(Ordering::Acquire);
        // All but the oldest EDGE_SLACK edges: the mapping thread overwrites the oldest ones first.
        let depth = Self::EDGE_WINDOW - Self::EDGE_SLACK;
        let first = count.saturating_sub(depth).max(kept_from);
        let stamp_at = |edge: u64| {
            self.edge_stamps[(edge % Self::EDGE_WINDOW) as usize].load(Ordering::Acquire)
        };
        let mut lo = first;
        let mut hi = count;
        if lo >= hi || stamp_at(lo) > stamp {
            return bound;
        }
        while hi - lo > 1 {
            let mid = lo + (hi - lo) / 2;
            if stamp_at(mid) <= stamp {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let tick = self.edge_ticks[(lo % Self::EDGE_WINDOW) as usize].load(Ordering::Acquire);
        // The mapping thread reached the searched edges, or dropped them, meanwhile: what was read
        // may be mixed.
        if self.edges.load(Ordering::Acquire) >= first + Self::EDGE_WINDOW
            || self.edge_floor.load(Ordering::Acquire) != kept_from
        {
            return bound;
        }
        bound.min(tick)
    }
}
