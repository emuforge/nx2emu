//! `video_core/nx2.h` (upstream reference), the part about semaphores: releases that are written a second time, and the channels that wait
//! for a value.
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
//
// C++ has one of each for the process, and here [`Semaphores`] has those of a console. Left out:
// - the pages that the card wrote and those with command lists (nx2.h:46-161), which are with the buffer cache:
//   `Renderer::may_be_gpu_written` asks it;
// - the sparse regions (300-503), which are in `sparse_regions`;
// - `Nx2PendingWake` (511-578) and `WordStored` (672-692), as the front end's thread looks again by itself after a time.
#![allow(missing_docs, reason = "the names are those of the C++ file")]

use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering, fence};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use crate::device_ranges::DeviceMemory;
use crate::memory_manager::{DAddr, GPUVAddr};
use crate::sparse_regions::SparseRegions;

/// `GpuSemaphoreOperation::AcquireEqual`.
pub const ACQUIRE_EQUAL: u32 = 1;
/// `GpuSemaphoreOperation::WriteLong`.
pub const WRITE_LONG: u32 = 2;
/// `GpuSemaphoreOperation::AcquireGequal`.
pub const ACQUIRE_GEQUAL: u32 = 4;
/// `GpuSemaphoreOperation::AcquireMask`.
pub const ACQUIRE_MASK: u32 = 8;

const MAX_DIRECT_WORDS: usize = 1024;
/// One per channel suspended at once.
pub const MAX_WAITERS: usize = 64;

/// `PendingAcquire::Matches`.
#[must_use]
pub const fn matches(operation: u32, value: u32, current: u32) -> bool {
    match operation {
        ACQUIRE_EQUAL => current == value,
        ACQUIRE_GEQUAL => current >= value,
        ACQUIRE_MASK => current & value != 0,
        _ => true,
    }
}

#[derive(Default)]
struct FastU64Hasher(u64);

impl Hasher for FastU64Hasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0 ^ u64::from(b)).wrapping_mul(0x517c_c1b7_2722_0a95);
        }
    }
    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = i.wrapping_mul(0x517c_c1b7_2722_0a95);
    }
}

type FastHashMap<K, V> = HashMap<K, V, BuildHasherDefault<FastU64Hasher>>;
type FastHashSet<K> = HashSet<K, BuildHasherDefault<FastU64Hasher>>;

#[derive(Clone, Copy)]
struct Word {
    value: u32,
    guest: u32,
}

#[derive(Default)]
struct MirrorShadow {
    direct_words: FastHashSet<u64>,
    direct_gpu_words: FastHashSet<GPUVAddr>,
    words: FastHashMap<u64, Word>,
}

struct Slot {
    owner: i32,
    address: DAddr,
    value: u32,
    operation: u32,
    seen: Option<u32>,
    latched: bool,
}

/// `g_nx2_semaphore_regions`, `Nx2MirrorShadow` and `Nx2SemaphoreWaiters`. A renderer that writes reports to memory itself
/// calls [`Semaphores::note_direct_release`], [`Semaphores::diverts`], [`Semaphores::set`] and [`Semaphores::on_write`] where
/// The reference query cache does.
///
/// NVN2 queues release their progress values into the second page of a two-page GPU-accessible
/// region and GPU acquires read the same offsets in the first page (the CPU polls the second).
/// Something on the console copies one into the other; until that is known, the puller mirrors
/// releases that land in a second page.
///
/// Some first-page words also get direct releases of their own counter (a queue's fence at
/// offset 0). A mirrored release into such a word would show the guest CPU another counter's
/// progress, so its waits end before the work they wait for has run. Mirrored releases into
/// those words go to a table instead, and only GPU acquires read it. Words only the mirror
/// writes keep getting guest memory writes. Keyed by device word address.
pub struct Semaphores {
    /// Where regions start.
    regions: Mutex<FastHashSet<GPUVAddr>>,
    shadow: Mutex<MirrorShadow>,
    has_direct_gpu_words: AtomicBool,
    waiters: Mutex<Vec<Slot>>,
    /// Releases that the back of the split gave to the card and that are not in memory yet, by the word's address: the last
    /// value, and how many there are.
    promises: Mutex<FastHashMap<DAddr, (u32, u32)>>,
    /// Wakes the thread with the channels.
    waker: Mutex<Option<Arc<dyn Fn() + Send + Sync>>>,
    /// It was woken, and did not look yet.
    is_woken: AtomicBool,
    /// Earliest host GPU tick a front channel is waiting for (`Nx2PendingWake::wanted_tick`), or
    /// `u64::MAX` when no channel waits on a GPU tick.
    wanted_gpu_tick: AtomicU64,
}

impl Default for Semaphores {
    fn default() -> Self {
        Self {
            regions: Mutex::default(),
            shadow: Mutex::default(),
            has_direct_gpu_words: AtomicBool::new(false),
            waiters: Mutex::default(),
            promises: Mutex::default(),
            waker: Mutex::default(),
            is_woken: AtomicBool::new(false),
            wanted_gpu_tick: AtomicU64::new(u64::MAX),
        }
    }
}

fn lock<T>(it: &Mutex<T>) -> MutexGuard<'_, T> {
    it.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Semaphores {
    /// `Nx2AddSemaphoreRegion`.
    pub fn add_semaphore_region(&self, start: GPUVAddr) {
        lock(&self.regions).insert(start);
    }

    /// `Nx2RemoveSemaphoreRegion`: the region's memory was destroyed, stop mirroring into it.
    pub fn remove_semaphore_region(&self, start: GPUVAddr) {
        lock(&self.regions).remove(&start);
        let mut shadow = lock(&self.shadow);
        shadow.direct_gpu_words.retain(|&word| (word & !0xfff) != start);
        if shadow.direct_gpu_words.is_empty() {
            self.has_direct_gpu_words.store(false, Ordering::Release);
        }
    }

    /// `Nx2ClearSemaphoreRegions`.
    pub fn clear_semaphore_regions(&self) {
        lock(&self.regions).clear();
        *lock(&self.shadow) = MirrorShadow::default();
        self.has_direct_gpu_words.store(false, Ordering::Release);
    }

    pub(crate) fn in_semaphore_first_page(&self, address: GPUVAddr) -> bool {
        lock(&self.regions).contains(&(address & !0xfff))
    }

    /// `Nx2SemaphoreMirror`: the address in the first page that mirrors a release at `address`.
    #[must_use]
    pub fn semaphore_mirror(&self, address: GPUVAddr) -> Option<GPUVAddr> {
        let start = (address & !0xfff).checked_sub(0x1000)?;
        lock(&self.regions).contains(&start).then(|| address - 0x1000)
    }

    /// `NoteDirectRelease`: a release that is not the mirror's landed at `gpu_address` (`device_address`).
    pub fn note_direct_release(&self, device_address: DAddr, gpu_address: GPUVAddr) {
        if !self.in_semaphore_first_page(gpu_address) {
            return;
        }
        let word = device_address & !3;
        let gpu_word = gpu_address & !3;
        let mut shadow = lock(&self.shadow);
        if shadow.direct_words.len() < MAX_DIRECT_WORDS {
            shadow.direct_words.insert(word);
        }
        if shadow.direct_gpu_words.len() < MAX_DIRECT_WORDS {
            shadow.direct_gpu_words.insert(gpu_word);
            self.has_direct_gpu_words.store(true, Ordering::Release);
        }
        shadow.words.remove(&word);
    }

    /// `Nx2DirectReleaseWords::Contains`: whether a first-page GPU word has received a direct
    /// release of its own counter and therefore suppresses mirrored releases (upstream `nx2.h:208`).
    #[inline]
    #[must_use]
    pub fn is_direct_release_word(&self, gpu_address: GPUVAddr) -> bool {
        if !self.has_direct_gpu_words.load(Ordering::Acquire) {
            return false;
        }
        lock(&self.shadow).direct_gpu_words.contains(&(gpu_address & !3))
    }

    /// `NoteCombinedRelease`: a direct release that combines with the word it lands on (a QMD max or reduction) took guest
    /// memory from `guest_before` to `guest_after`. While the word holds a mirrored value, GPU acquires
    /// see `combine(mirrored)`, what the word would hold without the shadow. Returns what they see.
    pub fn note_combined_release(
        &self,
        device_address: DAddr,
        gpu_address: GPUVAddr,
        guest_before: u32,
        guest_after: u32,
        combine: impl FnOnce(u32) -> u32,
    ) -> u32 {
        let mirrored = self.read(device_address, guest_before);
        self.note_direct_release(device_address, gpu_address);
        let Some(mirrored) = mirrored else { return guest_after };
        let seen = combine(mirrored);
        self.set(device_address, seen, guest_after);
        seen
    }

    /// `Diverts`: whether a mirrored release into this word goes to the table instead of guest memory.
    #[must_use]
    pub fn diverts(&self, device_address: DAddr) -> bool {
        lock(&self.shadow).direct_words.contains(&(device_address & !3))
    }

    /// `Set`. `guest` is what guest memory holds at the word now.
    pub fn set(&self, device_address: DAddr, value: u32, guest: u32) {
        lock(&self.shadow).words.insert(device_address & !3, Word { value, guest });
    }

    /// `Read`: the mirrored value of a word whose guest memory holds `guest`, or none. Once the guest word
    /// changed (a direct release or a CPU write), it is newer than the mirrored value.
    #[must_use]
    pub fn read(&self, device_address: DAddr, guest: u32) -> Option<u32> {
        let word = device_address & !3;
        let mut shadow = lock(&self.shadow);
        let found = *shadow.words.get(&word)?;
        if found.guest != guest {
            shadow.words.remove(&word);
            return None;
        }
        Some(found.value)
    }

    /// `Nx2SemaphoreWaiters::Add`: `false`, and nothing is latched for `owner`, when [`MAX_WAITERS`] others wait already.
    #[must_use]
    pub fn add(&self, owner: i32, address: DAddr, value: u32, operation: u32) -> bool {
        self.add_with_seen(owner, address, value, operation, None)
    }

    /// `Nx2SemaphoreWaiters::Add` with the initial guest memory word observed at suspend time so
    /// [`Self::word_stored`] immediately detects any subsequent guest CPU store.
    #[must_use]
    pub(crate) fn add_with_seen(
        &self,
        owner: i32,
        address: DAddr,
        value: u32,
        operation: u32,
        seen: Option<u32>,
    ) -> bool {
        let address = address & !3;
        let mut waiters = lock(&self.waiters);
        waiters.retain(|slot| slot.owner != owner);
        if waiters.len() >= MAX_WAITERS {
            return false;
        }
        waiters.push(Slot { owner, address, value, operation, seen, latched: false });
        true
    }

    /// `Nx2SemaphoreWaiters::Remove`.
    pub fn remove(&self, owner: i32) {
        lock(&self.waiters).retain(|slot| slot.owner != owner);
    }

    /// `Nx2SemaphoreWaiters::Latched`.
    #[must_use]
    pub fn latched(&self, owner: i32) -> bool {
        lock(&self.waiters).iter().any(|slot| slot.owner == owner && slot.latched)
    }

    /// `Nx2SemaphoreWaiters::HasWaiters`: whether any channel is suspended on a semaphore word.
    #[must_use]
    pub fn has_waiters(&self) -> bool {
        !lock(&self.waiters).is_empty()
    }

    /// `Nx2SemaphoreWaiters::WordStored` (`nx2.h:655-672`): checks whether guest memory at any
    /// watched waiter's device word changed since it was added or last checked. Does NOT latch
    /// waiters (only GPU writes via `on_write` latch, so stale guest memory behind a GPU-written
    /// or queued semaphore can never cause a premature resume).
    #[must_use]
    pub fn word_stored(&self, memory: &DeviceMemory) -> bool {
        let mut waiters = lock(&self.waiters);
        let mut stored = false;
        for slot in waiters.iter_mut() {
            let current: u32 = memory.read_in_page(slot.address);
            match slot.seen {
                Some(prev) if prev != current => {
                    slot.seen = Some(current);
                    stored = true;
                }
                None => {
                    slot.seen = Some(current);
                }
                Some(_) => {}
            }
        }
        stored
    }

    /// Whether any waiter is already latched and ready to resume immediately.
    #[must_use]
    pub fn any_latched(&self) -> bool {
        lock(&self.waiters).iter().any(|slot| slot.latched)
    }

    /// `Nx2PendingWake::WaitForGpuTick`: registers `tick` as the earliest host GPU tick a front
    /// channel is waiting for so [`Self::on_gpu_tick`] wakes the front thread immediately.
    #[inline]
    pub fn wait_for_gpu_tick(&self, tick: u64) {
        let mut wanted = self.wanted_gpu_tick.load(Ordering::SeqCst);
        while tick < wanted {
            match self.wanted_gpu_tick.compare_exchange_weak(
                wanted,
                tick,
                Ordering::SeqCst,
                Ordering::SeqCst,
            ) {
                Ok(_) => return,
                Err(cur) => wanted = cur,
            }
        }
    }

    /// `Nx2PendingWake::OnGpuTick`: called by the renderer's `MasterSemaphore` when the host GPU
    /// advances past `tick`; wakes the front thread immediately if any channel was waiting for
    /// `<= tick`.
    #[inline]
    pub fn on_gpu_tick(&self, tick: u64) {
        fence(Ordering::SeqCst);
        let mut wanted = self.wanted_gpu_tick.load(Ordering::SeqCst);
        while tick >= wanted {
            match self.wanted_gpu_tick.compare_exchange_weak(
                wanted,
                u64::MAX,
                Ordering::SeqCst,
                Ordering::SeqCst,
            ) {
                Ok(_) => {
                    self.wake();
                    return;
                }
                Err(cur) => wanted = cur,
            }
        }
    }

    /// `Nx2SemaphoreWaiters::OnWrite`: a GPU write of `value` to the word at `device_address`.
    ///
    /// Releases are written in bursts when fences signal, and waiters go on only between command
    /// lists, so an acquire-equal could miss its value. Writes latch the waiters they satisfy.
    pub fn on_write(&self, device_address: DAddr, value: u32) {
        let device_address = device_address & !3;
        self.latch(device_address, value, |_| true);
        let mut promises = lock(&self.promises);
        if let Some((_, count)) = promises.get_mut(&device_address) {
            *count -= 1;
            if *count == 0 {
                promises.remove(&device_address);
            }
        }
    }

    fn latch(&self, address: DAddr, value: u32, is_meant: impl Fn(u32) -> bool) {
        let mut has_latched = false;
        for slot in lock(&self.waiters).iter_mut() {
            if slot.address == address
                && !slot.latched
                && is_meant(slot.operation)
                && matches(slot.operation, slot.value, value)
            {
                (slot.latched, has_latched) = (true, true);
            }
        }
        if has_latched {
            self.wake();
        }
    }

    /// The card writes a value of at least `value` once it has done the work so far. A channel that waits for no more than
    /// that goes on: its work comes behind the release for the card, too.
    pub(crate) fn promise(&self, device_address: DAddr, value: u32) {
        let device_address = device_address & !3;
        let mut promises = lock(&self.promises);
        let promise = promises.entry(device_address).or_default();
        *promise = (value, promise.1 + 1);
        drop(promises);
        self.latch(device_address, value, |operation| operation == ACQUIRE_GEQUAL);
    }

    /// The last value that is promised for a word and not in memory yet.
    pub(crate) fn promised(&self, device_address: DAddr) -> Option<u32> {
        lock(&self.promises).get(&(device_address & !3)).map(|&(value, _)| value)
    }

    /// Who [`Self::wake`] calls.
    pub(crate) fn set_waker(&self, waker: Arc<dyn Fn() + Send + Sync>) {
        *lock(&self.waker) = Some(waker);
    }

    /// Something that a channel or a present can wait for is there.
    pub(crate) fn wake(&self) {
        if !self.is_woken.swap(true, Ordering::SeqCst)
            && let Some(waker) = &*lock(&self.waker)
        {
            waker();
        }
    }

    /// From now on [`Self::wake`] calls again. What came before is seen by whoever looks after this.
    pub(crate) fn hear(&self) {
        self.is_woken.store(false, Ordering::SeqCst);
    }

    /// The fence of `ProcessNativeReportSemaphore` (kepler_compute.cpp:134-137): updates the word
    /// and notifies any waiting channels so `ACQUIRE_EQUAL` waiters cannot miss a compute reduction.
    pub(crate) fn reduce(&self, word: &GuestWord, combine: impl FnOnce(u32) -> u32) {
        let value = combine(word.read());
        word.write(value);
        self.on_write(word.device_address, value);
    }

    /// A release that combines with the word in memory: what the fences of `ProcessNativeMethod` do for a QMD's
    /// (kepler_compute.cpp:505-519, 543-556).
    pub(crate) fn combine(&self, word: &GuestWord, combine: impl Fn(u32) -> u32) {
        let guest = word.read();
        let value = combine(guest);
        word.write(value);
        let seen = self.note_combined_release(
            word.device_address,
            word.gpu_address,
            guest,
            value,
            combine,
        );
        self.on_write(word.device_address, seen);
    }
}

/// A word that a fence changes: `MemoryManager::Read<u32>` and `Write<u32>` (memory_manager.cpp:490-560), with the addresses
/// looked up before.
pub(crate) struct GuestWord {
    pub memory: DeviceMemory,
    pub sparse_regions: Arc<SparseRegions>,
    pub device_address: DAddr,
    pub gpu_address: GPUVAddr,
}

impl GuestWord {
    fn read(&self) -> u32 {
        let mut word = [0; 4];
        self.memory.read_block_unsafe(self.device_address, &mut word);
        u32::from_le_bytes(word)
    }

    fn write(&self, value: u32) {
        let word = value.to_le_bytes();
        // A Switch 2 sparse block nobody wrote yet gets its memory now.
        if self.memory.ranges.find(self.device_address, 4).0.is_none() {
            self.sparse_regions.back_sparse_write(self.gpu_address, &word);
        }
        self.memory.write_block_unsafe(self.device_address, &word);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_word_with_a_counter_of_its_own_keeps_the_mirrored_one_apart() {
        let semaphores = Semaphores::default();
        semaphores.add_semaphore_region(0x1_0000);
        assert_eq!(semaphores.semaphore_mirror(0x1_1010), Some(0x1_0010));
        assert_eq!(semaphores.semaphore_mirror(0x1_0010), None);
        assert!(!semaphores.diverts(0x40));
        semaphores.note_direct_release(0x40, 0x1_0040);
        assert!(semaphores.diverts(0x40));
        semaphores.set(0x40, 7, 1);
        assert_eq!(semaphores.read(0x40, 1), Some(7));
        assert_eq!(semaphores.note_combined_release(0x40, 0x1_0040, 1, 5, |now| now.max(5)), 7);
        // The word in memory changed, which is newer.
        assert_eq!(semaphores.read(0x40, 6), None);
        assert_eq!(semaphores.read(0x40, 5), None);
    }

    #[test]
    fn a_value_that_was_there_for_a_moment_counts() {
        let semaphores = Semaphores::default();
        assert!(semaphores.add(1, 0x40, 5, ACQUIRE_EQUAL));
        semaphores.on_write(0x40, 4);
        semaphores.on_write(0x44, 5);
        assert!(!semaphores.latched(1));
        semaphores.on_write(0x40, 5);
        semaphores.on_write(0x40, 6);
        assert!(semaphores.latched(1) && !semaphores.latched(2));
        semaphores.remove(1);
        assert!(!semaphores.latched(1));
    }

    #[test]
    fn a_promise_is_enough_for_who_waits_for_less_and_goes_with_the_last_write() {
        let semaphores = Semaphores::default();
        assert!(semaphores.add(1, 0x40, 5, ACQUIRE_GEQUAL));
        assert!(semaphores.add(2, 0x40, 7, ACQUIRE_EQUAL));
        assert!(semaphores.add(3, 0x40, 8, ACQUIRE_GEQUAL));
        semaphores.promise(0x40, 6);
        semaphores.promise(0x40, 7);
        assert_eq!([1, 2, 3].map(|owner| semaphores.latched(owner)), [true, false, false]);
        assert_eq!(semaphores.promised(0x40), Some(7));
        semaphores.on_write(0x40, 6);
        assert_eq!(semaphores.promised(0x40), Some(7));
        semaphores.on_write(0x40, 7);
        assert_eq!((semaphores.promised(0x40), semaphores.latched(2)), (None, true));
    }

    #[test]
    fn word_stored_detects_guest_change_without_falsely_latching() {
        use crate::device_ranges::DeviceRanges;
        use nx2_mem::PhysicalMemory;
        use nx2_types::PAddr;

        let memory = PhysicalMemory::new(0x4000);
        let ranges = Arc::new(DeviceRanges::new(memory.size()));
        let device_memory = DeviceMemory { physical: memory.clone(), ranges };
        let semaphores = Semaphores::default();
        memory.write(PAddr(0x100), 0x4a3u32);
        assert!(semaphores.add_with_seen(6, 0x100, 0x4a4, ACQUIRE_EQUAL, Some(0x4a3)));
        assert!(!semaphores.word_stored(&device_memory));
        assert!(!semaphores.any_latched());

        // Guest CPU store changes the word: word_stored wakes front without falsely latching.
        memory.write(PAddr(0x100), 0x4a4u32);
        assert!(semaphores.word_stored(&device_memory));
        assert!(!semaphores.latched(6));
        assert!(!semaphores.any_latched());
        // Unchanged word does not re-trigger.
        assert!(!semaphores.word_stored(&device_memory));
    }

    #[test]
    fn on_gpu_tick_wakes_front_when_tick_reaches_wanted() {
        let wakes = Arc::new(AtomicU64::new(0));
        let wakes_cb = wakes.clone();
        let semaphores = Semaphores::default();
        semaphores.set_waker(Arc::new(move || {
            wakes_cb.fetch_add(1, Ordering::Relaxed);
        }));
        semaphores.wait_for_gpu_tick(10);
        semaphores.wait_for_gpu_tick(7);
        semaphores.on_gpu_tick(6);
        assert_eq!(wakes.load(Ordering::Relaxed), 0);
        semaphores.on_gpu_tick(7);
        assert_eq!(wakes.load(Ordering::Relaxed), 1);
        // Already cleared after waking.
        semaphores.on_gpu_tick(20);
        assert_eq!(wakes.load(Ordering::Relaxed), 1);
    }
}
