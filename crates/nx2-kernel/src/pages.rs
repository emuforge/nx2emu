//! Which pages of main memory are free.

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use nx2_mem::PhysicalMemory;
use nx2_types::{PAGE_SIZE, PAddr};

/// Pages that something still uses after the program gave them back, as the graphics processor does until its work is done.
/// It has a lock of its own, so that a hold can end on any thread without the kernel's.
#[derive(Default)]
pub struct Holds {
    all: Mutex<HashMap<u64, Vec<(PAddr, u64)>>>,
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
        self.holds.all().remove(&self.number);
        self.holds.ended.fetch_add(1, Ordering::Release);
    }
}

impl Holds {
    fn all(&self) -> MutexGuard<'_, HashMap<u64, Vec<(PAddr, u64)>>> {
        self.all.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Holds pages, also those that others hold.
    pub fn hold(self: &Arc<Self>, pieces: &[(PAddr, u64)]) -> Box<dyn Send + Sync> {
        let number = self.next.fetch_add(1, Ordering::Relaxed);
        // Whole pages, as that is what pools give out.
        let whole = |&(start, size): &(PAddr, u64)| {
            let first = start.0 - start.page_offset();
            (PAddr(first), (start.0 + size).next_multiple_of(PAGE_SIZE) - first)
        };
        self.all().insert(number, pieces.iter().map(whole).collect());
        Box::new(Hold { number, holds: self.clone() })
    }

    /// Cuts a stretch into those parts that are held and those that are not.
    fn cut(&self, start: u64, end: u64) -> Vec<(bool, u64, u64)> {
        let mut held: Vec<_> = (self.all().values().flatten())
            .map(|&(at, size)| (at.0.max(start), (at.0 + size).min(end)))
            .filter(|(from, to)| from < to)
            .collect();
        held.sort_unstable();
        let (mut parts, mut at) = (Vec::new(), start);
        for (from, to) in held {
            if from > at {
                parts.push((false, at, from));
            }
            let from = from.max(at);
            if to > from {
                parts.push((true, from, to));
                at = to;
            }
        }
        if at < end {
            parts.push((false, at, end));
        }
        parts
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
            for (start, end) in std::mem::take(&mut self.waiting) {
                self.give_back(PAddr(start), end - start);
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
        for (held, start, end) in self.holds.cut(start.0, start.0 + size) {
            if held {
                self.waiting.push((start, end));
            } else {
                self.put(PAddr(start), end - start);
            }
        }
    }

    fn put(&mut self, start: PAddr, size: u64) {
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
}
