//! Which pages of main memory are free.

use std::collections::{BTreeMap, HashMap};
use std::ops::Bound;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use nx2_mem::PhysicalMemory;
use nx2_types::{PAGE_SIZE, PAddr};

#[derive(Default)]
struct HoldsState {
    by_id: HashMap<u64, Vec<(u64, u64)>>,
    /// Piecewise-constant active hold count: `counts[x]` is the count on `[x, next_key)`.
    /// Adjacent entries always differ, and outside `[first_key, last_key)` the count is 0.
    counts: BTreeMap<u64, u32>,
}

impl HoldsState {
    fn split_at(&mut self, x: u64) {
        if !self.counts.contains_key(&x) {
            let current = self.counts.range(..x).next_back().map_or(0, |(_, &c)| c);
            self.counts.insert(x, current);
        }
    }

    fn cleanup(&mut self, x: u64) {
        if let Some(&count) = self.counts.get(&x) {
            let prev = self.counts.range(..x).next_back().map_or(0, |(_, &c)| c);
            if prev == count {
                self.counts.remove(&x);
            }
        }
    }

    fn add_range(&mut self, from: u64, to: u64) {
        if from >= to {
            return;
        }
        self.split_at(from);
        self.split_at(to);
        for (_, count) in self.counts.range_mut(from..to) {
            *count += 1;
        }
        self.cleanup(from);
        self.cleanup(to);
    }

    fn sub_range(&mut self, from: u64, to: u64) {
        if from >= to {
            return;
        }
        self.split_at(from);
        self.split_at(to);
        for (_, count) in self.counts.range_mut(from..to) {
            *count = count.checked_sub(1).expect("hold refcount underflow");
        }
        self.cleanup(from);
        self.cleanup(to);
    }

    /// Cuts `[start, end)` into maximally coalesced held and unheld sub-ranges in O(log N + K).
    fn cut_with(&self, start: u64, end: u64, mut f: impl FnMut(bool, u64, u64)) {
        if start >= end {
            return;
        }
        if self.counts.is_empty() {
            f(false, start, end);
            return;
        }
        let mut cur_held = self.counts.range(..=start).next_back().is_some_and(|(_, &c)| c > 0);
        let mut at = start;
        for (&x, &c) in self.counts.range((Bound::Excluded(start), Bound::Excluded(end))) {
            let next_held = c > 0;
            if next_held != cur_held {
                f(cur_held, at, x);
                at = x;
                cur_held = next_held;
            }
        }
        if at < end {
            f(cur_held, at, end);
        }
    }
}

/// Pages that something still uses after the program gave them back, as the graphics processor does until its work is done.
/// It has a lock of its own, so that a hold can end on any thread without the kernel's.
#[derive(Default)]
pub struct Holds {
    state: Mutex<HoldsState>,
    next: AtomicU64,
    /// How many have ended.
    ended: AtomicU64,
}

/// Keeps its pages until it is dropped.
struct Hold {
    number: u64,
    holds: Arc<Holds>,
}

impl Drop for Hold {
    fn drop(&mut self) {
        let mut state = self.holds.state();
        if let Some(ranges) = state.by_id.remove(&self.number) {
            for (from, to) in ranges {
                state.sub_range(from, to);
            }
        }
        drop(state);
        self.holds.ended.fetch_add(1, Ordering::Release);
    }
}

impl Holds {
    fn state(&self) -> MutexGuard<'_, HoldsState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Holds pages, also those that others hold.
    pub fn hold(self: &Arc<Self>, pieces: &[(PAddr, u64)]) -> Box<dyn Send + Sync> {
        // Whole pages, as that is what pools give out.
        let ranges: Vec<(u64, u64)> = pieces
            .iter()
            .filter_map(|&(start, size)| {
                let first = start.0 - start.page_offset();
                let end = (start.0 + size).next_multiple_of(PAGE_SIZE);
                (end > first).then_some((first, end))
            })
            .collect();
        if ranges.is_empty() {
            return Box::new(());
        }
        let number = self.next.fetch_add(1, Ordering::Relaxed);
        let mut state = self.state();
        for &(from, to) in &ranges {
            state.add_range(from, to);
        }
        state.by_id.insert(number, ranges);
        drop(state);
        Box::new(Hold { number, holds: self.clone() })
    }
}

/// A part of main memory that pages are taken from. They are zero when they are given out.
pub struct Pool {
    memory: PhysicalMemory,
    /// From here on, nothing was ever used, so it is zero.
    fresh: u64,
    end: u64,
    /// Used before: start and size.
    returned: BTreeMap<u64, u64>,
    /// Given back while they were held: start and end. They are not free yet.
    waiting: Vec<(u64, u64)>,
    holds: Arc<Holds>,
    /// How many holds had ended when `waiting` was looked at.
    seen: u64,
}

impl Pool {
    pub const fn new(memory: PhysicalMemory, start: u64, end: u64, holds: Arc<Holds>) -> Self {
        Self {
            memory,
            fresh: start,
            end,
            returned: BTreeMap::new(),
            waiting: Vec::new(),
            holds,
            seen: 0,
        }
    }

    /// Takes back the pages whose last hold ended.
    fn look(&mut self) {
        let ended = self.holds.ended.load(Ordering::Acquire);
        if ended != self.seen {
            self.seen = ended;
            if !self.waiting.is_empty() {
                let waiting = std::mem::take(&mut self.waiting);
                let state = self.holds.state();
                for (start, end) in waiting {
                    state.cut_with(start, end, |held, from, to| {
                        if held {
                            self.waiting.push((from, to));
                        } else {
                            Self::put_returned(&mut self.returned, PAddr(from), to - from);
                        }
                    });
                }
            }
        }
    }

    /// How much can be taken now. Pages that are held are not free.
    pub fn free(&mut self) -> u64 {
        self.look();
        self.end - self.fresh + self.returned.values().sum::<u64>()
    }

    /// Takes `size` bytes, in as few pieces as there are. Nothing when there is not enough.
    pub fn take(&mut self, size: u64) -> Option<Vec<(PAddr, u64)>> {
        self.take_with_phase(size, None)
    }

    /// Like [`Self::take`], but on 16 KiB-page hosts aligns larger fresh allocations to `phase`
    /// modulo 16 KiB (`VAddr % 16 KiB`) so guest mappings coalesce into 16 KiB fastmem host pages.
    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    pub fn take_aligned(&mut self, size: u64, phase: u64) -> Option<Vec<(PAddr, u64)>> {
        #[cfg(target_os = "macos")]
        {
            self.take_with_phase(size, (size >= 16_384).then_some(phase & (16_384 - 1)))
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = phase;
            self.take_with_phase(size, None)
        }
    }

    fn take_with_phase(&mut self, size: u64, phase: Option<u64>) -> Option<Vec<(PAddr, u64)>> {
        if size > self.free() {
            return None;
        }
        let mut pieces = Vec::new();
        let mut left = size;
        if let Some(target_phase) = phase {
            // Prefer fresh memory aligned to `target_phase` mod 16 KiB so interior 16 KiB host
            // pages stay contiguous and aligned for macOS fastmem; return any 4..12 KiB alignment
            // padding to `self.returned` so zero physical memory is wasted.
            let rem = self.fresh & (16_384 - 1);
            let pad = (target_phase + 16_384 - rem) & (16_384 - 1);
            if self.fresh + pad + left <= self.end {
                if pad > 0 {
                    let gap = self.fresh;
                    self.fresh += pad;
                    self.put(PAddr(gap), pad);
                }
                pieces.push((PAddr(self.fresh), left));
                self.fresh += left;
                return Some(pieces);
            }
            // Also check `returned` for an already-aligned contiguous block of the right phase.
            if let Some((&start, &all)) = self
                .returned
                .iter()
                .find(|&(&start, &all)| (start & (16_384 - 1)) == target_phase && all >= left)
            {
                self.returned.remove(&start);
                if left < all {
                    self.returned.insert(start + left, all - left);
                }
                self.memory.fill(PAddr(start), left, 0);
                pieces.push((PAddr(start), left));
                return Some(pieces);
            }
        }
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

    /// Gives pages back. Those that are held are free when the last hold ends.
    pub fn give_back(&mut self, start: PAddr, size: u64) {
        let state = self.holds.state();
        state.cut_with(start.0, start.0 + size, |held, from, to| {
            if held {
                self.waiting.push((from, to));
            } else {
                Self::put_returned(&mut self.returned, PAddr(from), to - from);
            }
        });
    }

    fn put(&mut self, start: PAddr, size: u64) {
        Self::put_returned(&mut self.returned, start, size);
    }

    fn put_returned(returned: &mut BTreeMap<u64, u64>, start: PAddr, size: u64) {
        let (mut start, mut size) = (start.0, size);
        if let Some(next) = returned.remove(&(start + size)) {
            size += next;
        }
        if let Some((&before, &its)) = returned.range(..start).next_back()
            && before + its == start
        {
            (start, size) = (before, its + size);
        }
        returned.insert(start, size);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pages_come_back_as_zeros() {
        let memory = PhysicalMemory::new(0x10000);
        let mut pool = Pool::new(memory.clone(), 0x1000, 0x5000, Arc::default());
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

    #[test]
    fn a_page_is_free_when_it_was_given_back_and_no_hold_is_left() {
        let memory = PhysicalMemory::new(0x10000);
        let holds = Arc::new(Holds::default());
        let mut pool = Pool::new(memory.clone(), 0, 0x4000, holds.clone());
        pool.take(0x4000).unwrap();
        memory.write(PAddr(0x1008), 7u32);
        // Two holds that overlap in the page at 0x1000, the second with a part of a page.
        let first = holds.hold(&[(PAddr(0), 0x2000)]);
        let second = holds.hold(&[(PAddr(0x1800), 0x900), (PAddr(0x3000), 0x1000)]);
        pool.give_back(PAddr(0), 0x3000);
        assert_eq!(pool.free(), 0);
        std::thread::spawn(move || drop(first)).join().unwrap();
        assert_eq!(pool.free(), 0x1000);
        assert_eq!(pool.take(0x2000), None);
        assert_eq!(pool.take(0x1000), Some(vec![(PAddr(0), 0x1000)]));
        assert_eq!(memory.read::<u32>(PAddr(0x1008)), 7);
        // The other order: the page at 0x3000 is given back after its hold ended.
        drop(second);
        assert_eq!(pool.free(), 0x2000);
        pool.give_back(PAddr(0x3000), 0x1000);
        assert_eq!(pool.take(0x3000), Some(vec![(PAddr(0x1000), 0x3000)]));
        assert_eq!(memory.read::<u32>(PAddr(0x1008)), 0);
    }

    /// Holds end on other threads while pages are taken and given back: each page is there in the end, once.
    #[test]
    fn no_page_is_lost_or_given_out_twice() {
        const PAGES: u64 = 64;
        let holds = Arc::new(Holds::default());
        let memory = PhysicalMemory::new(PAGES * PAGE_SIZE);
        let mut pool = Pool::new(memory.clone(), 0, PAGES * PAGE_SIZE, holds.clone());
        let (send, receive) = std::sync::mpsc::channel::<(Box<dyn Send + Sync>, PAddr, u64)>();
        std::thread::scope(|scope| {
            let read = memory.clone();
            scope.spawn(move || {
                for (hold, page, mark) in receive {
                    // Nobody has cleared or written it since.
                    assert_eq!(read.read::<u64>(page), mark);
                    drop(hold);
                }
            });
            for mark in 1..20_000u64 {
                let Some(pieces) = pool.take(PAGE_SIZE * (mark % 5 + 1)) else {
                    std::thread::yield_now();
                    continue;
                };
                for &(start, size) in &pieces {
                    for page in (start.0..start.0 + size).step_by(PAGE_SIZE as usize) {
                        assert_eq!(memory.read::<u64>(PAddr(page)), 0);
                        memory.write(PAddr(page), mark);
                    }
                }
                send.send((holds.hold(&pieces[..1]), pieces[0].0, mark)).unwrap();
                pieces.iter().for_each(|&(start, size)| pool.give_back(start, size));
            }
            drop(send);
        });
        assert_eq!(pool.free(), PAGES * PAGE_SIZE);
        let all: u64 = pool.take(PAGES * PAGE_SIZE).unwrap().iter().map(|(_, size)| size).sum();
        assert_eq!(all, PAGES * PAGE_SIZE);
    }

    #[test]
    fn indexed_holds_coalesce_overlapping_ranges_and_clear_on_drop() {
        let holds = Arc::new(Holds::default());
        let cut = |start: u64, end: u64| {
            let mut out = Vec::new();
            holds.state().cut_with(start, end, |held, from, to| out.push((held, from, to)));
            out
        };

        assert_eq!(cut(0, 0x8000), vec![(false, 0, 0x8000)]);

        let a = holds.hold(&[(PAddr(0x1000), 0x3000)]); // [0x1000, 0x4000)
        let b = holds.hold(&[(PAddr(0x2000), 0x3000), (PAddr(0x5000), 0x1000)]); // [0x2000, 0x6000)
        let c = holds.hold(&[(PAddr(0x2000), 0x1000)]); // nested [0x2000, 0x3000)
        assert_eq!(
            cut(0, 0x8000),
            vec![(false, 0, 0x1000), (true, 0x1000, 0x6000), (false, 0x6000, 0x8000)]
        );
        assert_eq!(cut(0x2000, 0x5000), vec![(true, 0x2000, 0x5000)]);

        drop(c);
        assert_eq!(
            cut(0, 0x8000),
            vec![(false, 0, 0x1000), (true, 0x1000, 0x6000), (false, 0x6000, 0x8000)]
        );

        drop(a);
        assert_eq!(
            cut(0, 0x8000),
            vec![(false, 0, 0x2000), (true, 0x2000, 0x6000), (false, 0x6000, 0x8000)]
        );

        drop(b);
        assert_eq!(cut(0, 0x8000), vec![(false, 0, 0x8000)]);
        assert!(holds.state().counts.is_empty());
        assert!(holds.state().by_id.is_empty());
    }
}
