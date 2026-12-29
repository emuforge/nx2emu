//! `video_core/nx2_render_follower.h` (upstream reference): lock-free SPSC packet ring from GPU back (E) to
//! GPURender (R), with preallocated slots, cache-line isolated atomics, spin-then-park wakeups,
//! and synchronous `lend` execution in `#![forbid(unsafe_code)]` Rust.
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::time::{Duration, Instant};

/// Default engine-side micro-handoff before parking (`1 us`, bounded pause with no `Instant::now`).
pub const DEFAULT_SPIN: Duration = Duration::from_micros(1);
/// Default render-side spin before parking (`0` = park immediately when the ring is empty so an
/// idle or producer-paced `GPURender` burns 0% CPU spinning and leaves full turbo/thermal headroom
/// for `draws` and guest CPU threads).
pub const DEFAULT_RENDER_SPIN: Duration = Duration::ZERO;
/// Default ring slot count (power of two).
pub const DEFAULT_SLOTS: usize = 1024;
/// Number of batched packets accumulated before waking a sleeping `GPURender` mid-batch.
const BATCH_WAKE_THRESHOLD: u64 = 4;

/// Entry passed to [`Receiver::play_next`]'s handler callback.
pub enum Entry<'a, P, L> {
    /// An asynchronous posted packet (mutable reference to the reusable ring slot).
    Packet(&'a mut P),
    /// A synchronous lent operation.
    Lent(L),
}

/// Kind of entry played by [`Receiver::play_next`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// A posted asynchronous packet.
    Packet,
    /// A synchronous lent operation.
    Lent,
    /// Shutdown sentinel posted by [`Sender::stop`].
    Stop,
    /// External wake flag fired while idle.
    Wake,
}

/// Cache-line padded wrapper so producer/consumer atomics never false-share.
#[repr(align(128))]
struct CachePadded<T>(T);

/// External wake signal that can outlive [`Sender::stop`] so any thread can wake GPURender safely.
#[repr(align(128))]
pub struct WakeSignal {
    wake: AtomicU32,
    sleeping: AtomicBool,
    lock: Mutex<()>,
    cv: Condvar,
}

impl Default for WakeSignal {
    fn default() -> Self {
        Self::new()
    }
}

impl WakeSignal {
    /// Creates a new wake signal.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            wake: AtomicU32::new(0),
            sleeping: AtomicBool::new(false),
            lock: Mutex::new(()),
            cv: Condvar::new(),
        }
    }

    /// Wakes a parked sleeper if it is currently sleeping. Zero mutex overhead on the hot path,
    /// and deduplicates concurrent wakeups while the sleeper is still waking in the kernel.
    #[inline]
    pub fn notify_if_sleeping(&self) {
        if self.sleeping.load(Ordering::SeqCst) {
            let _guard = self.lock.lock().unwrap_or_else(PoisonError::into_inner);
            if self.sleeping.swap(false, Ordering::Relaxed) {
                self.wake.fetch_add(1, Ordering::Relaxed);
                self.cv.notify_one();
            }
        }
    }

    /// Parks until `ready()` becomes true.
    fn park_until(&self, mut ready: impl FnMut() -> bool) {
        let mut guard = self.lock.lock().unwrap_or_else(PoisonError::into_inner);
        loop {
            self.sleeping.store(true, Ordering::SeqCst);
            if ready() {
                break;
            }
            guard = self.cv.wait(guard).unwrap_or_else(PoisonError::into_inner);
        }
        self.sleeping.store(false, Ordering::Relaxed);
    }

    /// Parks once if `ready()` is still false after marking sleeping, waking early on `timeout`
    /// when a deferred flush deadline is pending so the consumer can never sleep past it.
    fn park_once_unless(&self, timeout: Option<Duration>, mut ready: impl FnMut() -> bool) {
        let mut guard = self.lock.lock().unwrap_or_else(PoisonError::into_inner);
        self.sleeping.store(true, Ordering::SeqCst);
        let deadline = timeout.map(|dur| Instant::now() + dur);
        while self.sleeping.load(Ordering::Relaxed) && !ready() {
            if let Some(deadline) = deadline {
                let remaining = deadline.saturating_duration_since(Instant::now());
                if remaining.is_zero() {
                    break;
                }
                let (next_guard, result) =
                    self.cv.wait_timeout(guard, remaining).unwrap_or_else(PoisonError::into_inner);
                guard = next_guard;
                if result.timed_out() {
                    break;
                }
            } else {
                guard = self.cv.wait(guard).unwrap_or_else(PoisonError::into_inner);
            }
        }
        self.sleeping.store(false, Ordering::Relaxed);
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Waited {
    No,
    Polled,
    Parked,
}

#[repr(align(64))]
struct Slot<P, L> {
    kind: Kind,
    number: u64,
    position: u64,
    packet: P,
    lent: Option<L>,
}

struct Shared<P, L> {
    capacity: usize,
    mask: usize,
    engine_spin: Duration,
    render_spin: Duration,
    ahead: bool,
    slots: Box<[Mutex<Slot<P, L>>]>,
    /// Ring position of packet `n` at `n & mask`: lock-free read by [`Sender::floor`] / [`Receiver::floor`].
    positions: Box<[AtomicU64]>,
    /// Producer-side published slot / packet count (`write == pushed`).
    sent: CachePadded<AtomicU64>,
    /// Consumer-side completed & freed packet count (`read_at == played`).
    played: CachePadded<AtomicU64>,
    /// Wake signal for GPURender (either internal or bound externally).
    r_wake: Arc<WakeSignal>,
    /// Wake signal for GPUBack (engine).
    e_wake: WakeSignal,
}

impl<P, L> Shared<P, L> {
    #[inline]
    fn floor(&self) -> u64 {
        let done = self.played.0.load(Ordering::Acquire);
        let count = self.sent.0.load(Ordering::Acquire);
        if done < count {
            self.positions[((done + 1) as usize) & self.mask].load(Ordering::Relaxed)
        } else {
            u64::MAX
        }
    }

    #[inline]
    fn played(&self) -> u64 {
        self.played.0.load(Ordering::Acquire)
    }

    #[inline]
    fn wake_render(&self) {
        self.r_wake.notify_if_sleeping();
    }

    #[inline]
    fn wake_engine(&self) {
        self.e_wake.notify_if_sleeping();
    }
}

/// Configuration for [`follower`].
#[derive(Clone)]
pub struct Config {
    /// Engine spin duration before parking.
    pub engine_spin: Duration,
    /// Render spin duration before parking.
    pub render_spin: Duration,
    /// Whether E may post while earlier packets are still unplayed.
    pub ahead: bool,
    /// Number of ring slots (rounded up to a power of two, at least 4).
    pub slots: usize,
    /// Optional external wake signal that outlives `stop()`.
    pub render_wake: Option<Arc<WakeSignal>>,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            engine_spin: DEFAULT_SPIN,
            render_spin: DEFAULT_RENDER_SPIN,
            ahead: true,
            slots: DEFAULT_SLOTS,
            render_wake: None,
        }
    }
}

/// Creates a connected `(`[`Sender`]`, `[`Receiver`]`)` SPSC render follower pair.
#[must_use]
pub fn follower<P: Default + Send, L: Send>(config: Config) -> (Sender<P, L>, Receiver<P, L>) {
    let capacity = config.slots.max(4).next_power_of_two();
    let slots = (0..capacity)
        .map(|_| {
            Mutex::new(Slot {
                kind: Kind::Packet,
                number: 0,
                position: u64::MAX,
                packet: P::default(),
                lent: None,
            })
        })
        .collect::<Vec<_>>()
        .into_boxed_slice();
    let positions =
        (0..capacity).map(|_| AtomicU64::new(u64::MAX)).collect::<Vec<_>>().into_boxed_slice();
    let r_wake = config.render_wake.unwrap_or_else(|| Arc::new(WakeSignal::new()));
    let shared = Arc::new(Shared {
        capacity,
        mask: capacity - 1,
        engine_spin: config.engine_spin,
        render_spin: config.render_spin,
        ahead: config.ahead,
        slots,
        positions,
        sent: CachePadded(AtomicU64::new(0)),
        played: CachePadded(AtomicU64::new(0)),
        r_wake,
        e_wake: WakeSignal::new(),
    });
    let sender = Sender {
        shared: shared.clone(),
        write: 0,
        freed_cache: 0,
        pushed: 0,
        woke_at: 0,
        wake_threshold: BATCH_WAKE_THRESHOLD.min((capacity as u64 / 4).max(1)),
        in_batch: false,
        max_depth: 0,
        room_waits: 0,
    };
    let receiver = Receiver { shared, read_at: 0, sent_cache: 0, lent: 0, out_of_order: 0 };
    (sender, receiver)
}

/// GPU back (E) end of the render follower ring.
pub struct Sender<P, L> {
    shared: Arc<Shared<P, L>>,
    write: u64,
    freed_cache: u64,
    pushed: u64,
    woke_at: u64,
    wake_threshold: u64,
    in_batch: bool,
    max_depth: u64,
    room_waits: u64,
}

/// GPURender (R) end of the render follower ring.
pub struct Receiver<P, L> {
    shared: Arc<Shared<P, L>>,
    read_at: u64,
    sent_cache: u64,
    lent: u64,
    out_of_order: u64,
}

#[inline]
fn poll_until(mut ready: impl FnMut() -> bool, duration: Duration) -> bool {
    if duration.is_zero() {
        return ready();
    }
    // Bounded micro-handoff without calling `Instant::now()` (avoids vDSO overhead and CPU burn).
    for _ in 0..64 {
        if ready() {
            return true;
        }
        std::hint::spin_loop();
    }
    if duration <= Duration::from_micros(1) {
        return ready();
    }
    let deadline = Instant::now() + duration;
    loop {
        for _ in 0..128 {
            if ready() {
                return true;
            }
            std::hint::spin_loop();
        }
        if Instant::now() >= deadline {
            return ready();
        }
    }
}

impl<P, L> Sender<P, L> {
    /// Marks the start of a contiguous producer batch: asynchronous packets publish with `Release`
    /// and wake a sleeping `GPURender` in mini-batches of `BATCH_WAKE_THRESHOLD` (or on
    /// [`Self::end_batch`] / [`Self::flush_wake`] / [`Self::lend`] / [`Self::stop`]).
    #[inline]
    pub fn begin_batch(&mut self) {
        self.in_batch = true;
    }

    /// Marks the end of a producer batch and wakes `GPURender` if any packets remain un-woken.
    #[inline]
    pub fn end_batch(&mut self) {
        self.in_batch = false;
        self.flush_wake();
    }

    /// Publishes any pending batched packets with a `SeqCst` Dekker barrier and wakes `GPURender`
    /// if it is currently sleeping.
    #[inline]
    pub fn flush_wake(&mut self) {
        if self.write != self.woke_at {
            self.woke_at = self.write;
            self.shared.sent.0.store(self.write, Ordering::SeqCst);
            self.shared.wake_render();
        }
    }

    /// Whether GPURender still has unplayed packets.
    #[must_use]
    #[inline]
    pub fn pending(&self) -> bool {
        self.pushed != self.shared.played.0.load(Ordering::Acquire)
    }

    /// Waits until GPURender played every posted packet. Returns whether E parked.
    pub fn wait(&self) -> bool {
        if self.write != self.woke_at {
            self.shared.sent.0.store(self.write, Ordering::SeqCst);
            self.shared.wake_render();
        }
        self.engine_wait(|| self.shared.played.0.load(Ordering::Acquire) == self.pushed)
            == Waited::Parked
    }

    /// Populates the next preallocated slot in-place via `init` and commits it at `position`.
    /// Returns whether E had to wait for room or for an earlier packet.
    #[inline]
    pub fn emplace(&mut self, position: u64, init: impl FnOnce(&mut P)) -> bool {
        let waited = self.reserve();
        let idx = (self.write as usize) & self.shared.mask;
        let number = self.pushed + 1;
        {
            let mut slot = self.shared.slots[idx].lock().unwrap_or_else(PoisonError::into_inner);
            slot.kind = Kind::Packet;
            slot.number = number;
            slot.position = position;
            init(&mut slot.packet);
        }
        self.commit(number, position, false);
        waited
    }

    /// Posts a packet value at `position`. Returns whether E had to wait.
    pub fn post(&mut self, position: u64, packet: P) -> bool {
        self.emplace(position, move |slot| *slot = packet)
    }

    /// Runs `lent` synchronously on GPURender once all earlier packets are played, waiting until
    /// `on_lent(lent)` completes and drops `lent`. Returns whether E parked.
    pub fn lend(&mut self, position: u64, lent: L) -> bool {
        let _ = self.reserve();
        let idx = (self.write as usize) & self.shared.mask;
        let number = self.pushed + 1;
        {
            let mut slot = self.shared.slots[idx].lock().unwrap_or_else(PoisonError::into_inner);
            slot.kind = Kind::Lent;
            slot.number = number;
            slot.position = position;
            slot.lent = Some(lent);
        }
        self.commit(number, position, true);
        self.engine_wait(|| self.shared.played.0.load(Ordering::Acquire) >= number)
            == Waited::Parked
    }

    /// Posts the stop sentinel so [`Receiver::play_next`] returns [`Kind::Stop`].
    pub fn stop(&mut self) {
        let _ = self.reserve();
        let idx = (self.write as usize) & self.shared.mask;
        let number = self.pushed + 1;
        {
            let mut slot = self.shared.slots[idx].lock().unwrap_or_else(PoisonError::into_inner);
            slot.kind = Kind::Stop;
            slot.number = number;
            slot.position = u64::MAX;
            slot.lent = None;
        }
        self.commit(number, u64::MAX, true);
    }

    /// The ring position of the oldest packet R has not finished, or `u64::MAX` when idle.
    #[must_use]
    #[inline]
    pub fn floor(&self) -> u64 {
        self.shared.floor()
    }

    /// Number of the last packet posted.
    #[must_use]
    #[inline]
    pub const fn pushed(&self) -> u64 {
        self.pushed
    }

    /// Number of the last packet finished by R.
    #[must_use]
    #[inline]
    pub fn played(&self) -> u64 {
        self.shared.played()
    }

    /// Maximum observed queue depth.
    #[must_use]
    #[inline]
    pub const fn max_depth(&self) -> u64 {
        self.max_depth
    }

    /// Number of times E waited for ring space.
    #[must_use]
    #[inline]
    pub const fn room_waits(&self) -> u64 {
        self.room_waits
    }

    /// Accesses the render wake signal.
    #[must_use]
    pub fn render_wake(&self) -> &Arc<WakeSignal> {
        &self.shared.r_wake
    }

    #[inline]
    fn reserve(&mut self) -> bool {
        let mut waited = false;
        if !self.shared.ahead {
            self.flush_wake();
            waited |= self
                .engine_wait(|| self.shared.played.0.load(Ordering::Acquire) == self.pushed)
                != Waited::No;
        }
        if self.write - self.freed_cache >= self.shared.capacity as u64 {
            self.flush_wake();
            let shared = &self.shared;
            let write = self.write;
            let capacity = shared.capacity as u64;
            let mut freed_cache = self.freed_cache;
            let wait_result = self.engine_wait(|| {
                freed_cache = shared.played.0.load(Ordering::Acquire);
                write - freed_cache < capacity
            });
            self.freed_cache = freed_cache;
            if wait_result != Waited::No {
                self.room_waits += 1;
                waited = true;
            }
        }
        waited
    }

    #[inline]
    fn commit(&mut self, number: u64, position: u64, force_wake: bool) {
        self.pushed = number;
        self.shared.positions[(number as usize) & self.shared.mask]
            .store(position, Ordering::Relaxed);
        self.write += 1;
        if (number & 63) == 0 {
            let depth = number - self.shared.played.0.load(Ordering::Relaxed);
            if depth > self.max_depth {
                self.max_depth = depth;
            }
        }
        // Always publish `sent` with at least Release so `floor()` stays exact and an already-awake
        // GPURender sees new packets immediately; upgrade to SeqCst + wake_render when outside a
        // batch, on synchronous control packets, or every `wake_threshold` batched packets.
        if force_wake || !self.in_batch || self.write - self.woke_at >= self.wake_threshold {
            self.woke_at = self.write;
            self.shared.sent.0.store(self.write, Ordering::SeqCst);
            self.shared.wake_render();
        } else {
            self.shared.sent.0.store(self.write, Ordering::Release);
        }
    }

    fn engine_wait(&self, mut ready: impl FnMut() -> bool) -> Waited {
        if ready() {
            return Waited::No;
        }
        let t0 = crate::perf_counters::enabled().then(Instant::now);
        let res = if poll_until(&mut ready, self.shared.engine_spin) {
            Waited::Polled
        } else {
            self.shared.e_wake.park_until(ready);
            Waited::Parked
        };
        if let Some(t0) = t0 {
            crate::perf_counters::WAITS
                .follower_engine_wait_us
                .add(t0.elapsed().as_micros() as u64);
            crate::perf_counters::WAITS.follower_engine_wait_cnt.inc();
        }
        res
    }
}

impl<P, L> Receiver<P, L> {
    /// Takes the next entry (waiting for one), plays it with `on_entry`, and retires it.
    /// Returns its [`Kind`].
    pub fn play_next(
        &mut self,
        wake_flag: Option<&AtomicBool>,
        mut before_sleep: impl FnMut() -> Option<Duration>,
        mut on_entry: impl FnMut(Entry<'_, P, L>),
    ) -> Kind {
        loop {
            if wake_flag.is_some_and(|flag| flag.load(Ordering::Acquire)) {
                return Kind::Wake;
            }
            if self.read_at == self.sent_cache {
                let sent = self.shared.sent.0.load(Ordering::Acquire);
                if sent == self.read_at {
                    let t0 = crate::perf_counters::enabled().then(Instant::now);
                    let woke = self.render_wait(wake_flag, &mut before_sleep);
                    if let Some(t0) = t0 {
                        crate::perf_counters::WAITS
                            .follower_render_wait_us
                            .add(t0.elapsed().as_micros() as u64);
                        crate::perf_counters::WAITS.follower_render_wait_cnt.inc();
                    }
                    if woke {
                        return Kind::Wake;
                    }
                    continue;
                }
                self.sent_cache = sent;
            }
            let idx = (self.read_at as usize) & self.shared.mask;
            let (kind, number) = {
                let mut slot =
                    self.shared.slots[idx].lock().unwrap_or_else(PoisonError::into_inner);
                let kind = slot.kind;
                let number = slot.number;
                if number != self.read_at + 1 {
                    self.out_of_order += 1;
                }
                match kind {
                    Kind::Packet => on_entry(Entry::Packet(&mut slot.packet)),
                    Kind::Lent => {
                        self.lent += 1;
                        if let Some(lent) = slot.lent.take() {
                            on_entry(Entry::Lent(lent));
                        }
                    }
                    Kind::Stop | Kind::Wake => {}
                }
                (kind, number)
            };
            self.read_at += 1;
            // Mid-burst packets only need Release to publish slot progress; use SeqCst + wake_engine
            // when draining the last cached entry, every 16 packets (for ring-full backpressure),
            // or for synchronous Lent/Stop entries.
            if kind != Kind::Packet || self.read_at == self.sent_cache || (self.read_at & 15) == 0 {
                self.shared.played.0.store(number, Ordering::SeqCst);
                self.shared.wake_engine();
            } else {
                self.shared.played.0.store(number, Ordering::Release);
            }
            return kind;
        }
    }

    /// Ring position of the oldest unfinished packet, or `u64::MAX` when idle.
    #[must_use]
    #[inline]
    pub fn floor(&self) -> u64 {
        self.shared.floor()
    }

    /// Number of the last packet finished.
    #[must_use]
    #[inline]
    pub fn played(&self) -> u64 {
        self.shared.played()
    }

    /// Count of lent operations executed.
    #[must_use]
    #[inline]
    pub const fn lent_count(&self) -> u64 {
        self.lent
    }

    /// Must be 0: count of packets received out of sequence.
    #[must_use]
    #[inline]
    pub const fn out_of_order(&self) -> u64 {
        self.out_of_order
    }

    fn render_wait(
        &self,
        wake_flag: Option<&AtomicBool>,
        before_sleep: &mut impl FnMut() -> Option<Duration>,
    ) -> bool {
        let is_ready = || {
            self.shared.sent.0.load(Ordering::Relaxed) != self.read_at
                || wake_flag.is_some_and(|flag| flag.load(Ordering::Relaxed))
        };
        if poll_until(is_ready, self.shared.render_spin) {
            return wake_flag.is_some_and(|flag| flag.load(Ordering::Acquire))
                && self.shared.sent.0.load(Ordering::Acquire) == self.read_at;
        }
        let timeout = before_sleep();
        if timeout == Some(Duration::ZERO) {
            return wake_flag.is_some_and(|flag| flag.load(Ordering::Acquire))
                && self.shared.sent.0.load(Ordering::Acquire) == self.read_at;
        }
        self.shared.r_wake.park_once_unless(timeout, || {
            self.shared.sent.0.load(Ordering::SeqCst) != self.read_at
                || wake_flag.is_some_and(|flag| flag.load(Ordering::SeqCst))
        });
        wake_flag.is_some_and(|flag| flag.load(Ordering::Acquire))
            && self.shared.sent.0.load(Ordering::Acquire) == self.read_at
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn follower_plays_packets_and_lent_calls_in_order() {
        let (mut tx, mut rx) =
            follower::<Vec<u32>, u32>(Config { slots: 16, ahead: true, ..Config::default() });
        let worker = std::thread::spawn(move || {
            let mut log = Vec::new();
            loop {
                let kind = rx.play_next(
                    None,
                    || None,
                    |entry| match entry {
                        Entry::Packet(pkt) => log.extend_from_slice(pkt),
                        Entry::Lent(val) => log.push(val),
                    },
                );
                if kind == Kind::Stop {
                    break;
                }
            }
            assert_eq!(rx.out_of_order(), 0);
            assert_eq!(rx.lent_count(), 2);
            log
        });

        let mut expected = Vec::new();
        for i in 0..100_u32 {
            tx.emplace(u64::from(i) + 1, |slot| {
                slot.clear();
                slot.push(i);
            });
            expected.push(i);
            if i == 30 || i == 75 {
                let marker = 10_000 + i;
                tx.lend(u64::from(i) + 1, marker);
                expected.push(marker);
                assert!(!tx.pending());
            }
        }
        tx.wait();
        assert_eq!(tx.floor(), u64::MAX);
        tx.stop();
        assert_eq!(worker.join().unwrap(), expected);
    }

    #[test]
    fn follower_handles_full_ring_bursts_and_sync_mode_without_lost_wakeups() {
        for ahead in [true, false] {
            let (mut tx, mut rx) = follower::<u32, u32>(Config {
                slots: 8,
                ahead,
                engine_spin: Duration::ZERO,
                render_spin: Duration::ZERO,
                render_wake: None,
            });
            let worker = std::thread::spawn(move || {
                let mut sum = 0_u64;
                loop {
                    let kind = rx.play_next(
                        None,
                        || None,
                        |entry| match entry {
                            Entry::Packet(val) => sum += u64::from(*val),
                            Entry::Lent(val) => sum += u64::from(val),
                        },
                    );
                    if kind == Kind::Stop {
                        break;
                    }
                }
                assert_eq!(rx.out_of_order(), 0);
                sum
            });

            let mut expected = 0_u64;
            for i in 1..=200_u32 {
                tx.post(u64::from(i), i);
                expected += u64::from(i);
                if i % 37 == 0 {
                    tx.lend(u64::from(i), i * 10);
                    expected += u64::from(i * 10);
                }
            }
            tx.wait();
            tx.stop();
            assert_eq!(worker.join().unwrap(), expected);
        }
    }

    #[test]
    fn follower_batched_wakes_deliver_all_packets_without_spinning_or_deadlock() {
        let (mut tx, mut rx) =
            follower::<u32, u32>(Config { slots: 16, ahead: true, ..Config::default() });
        let worker = std::thread::spawn(move || {
            let mut sum = 0_u64;
            let mut count = 0_u64;
            loop {
                let kind = rx.play_next(
                    None,
                    || None,
                    |entry| match entry {
                        Entry::Packet(val) => {
                            sum += u64::from(*val);
                            count += 1;
                        }
                        Entry::Lent(val) => {
                            sum += u64::from(val);
                            count += 1;
                        }
                    },
                );
                if kind == Kind::Stop {
                    break;
                }
            }
            assert_eq!(rx.out_of_order(), 0);
            (sum, count)
        });

        let mut expected_sum = 0_u64;
        let mut expected_count = 0_u64;
        for batch in 0..40_u32 {
            tx.begin_batch();
            // Mix small (1..3) and large (20+) batches, plus mid-batch wait and lend.
            let len = if batch % 5 == 0 { 24 } else { (batch % 4) + 1 };
            for i in 0..len {
                let v = batch * 100 + i + 1;
                tx.post(u64::from(v), v);
                expected_sum += u64::from(v);
                expected_count += 1;
                if batch % 7 == 0 && i == 1 {
                    tx.wait();
                }
                if batch % 9 == 0 && i == 0 {
                    tx.lend(u64::from(v), 777);
                    expected_sum += 777;
                    expected_count += 1;
                }
            }
            tx.end_batch();
            if batch % 3 == 0 {
                std::thread::sleep(Duration::from_micros(50));
            }
        }
        tx.wait();
        tx.stop();
        assert_eq!(worker.join().unwrap(), (expected_sum, expected_count));
    }

    #[test]
    fn follower_before_sleep_timeout_wakes_for_deferred_flush() {
        let (mut tx, mut rx) =
            follower::<u32, u32>(Config { slots: 8, ahead: true, ..Config::default() });
        let flushed = Arc::new(AtomicBool::new(false));
        let flushed_worker = Arc::clone(&flushed);
        let worker = std::thread::spawn(move || {
            let due_at: std::cell::Cell<Option<Instant>> = std::cell::Cell::new(None);
            loop {
                let kind = rx.play_next(
                    None,
                    || {
                        let deadline = due_at.get()?;
                        let rem = deadline.saturating_duration_since(Instant::now());
                        if rem.is_zero() {
                            flushed_worker.store(true, Ordering::Release);
                            due_at.set(None);
                            None
                        } else {
                            Some(rem)
                        }
                    },
                    |entry| {
                        if let Entry::Packet(_) = entry {
                            due_at.set(Some(Instant::now() + Duration::from_millis(2)));
                        }
                    },
                );
                if kind == Kind::Stop {
                    break;
                }
            }
        });

        tx.post(1, 42);
        let start = Instant::now();
        while !flushed.load(Ordering::Acquire) {
            assert!(
                start.elapsed() < Duration::from_secs(1),
                "GPURender stayed parked past deferred flush deadline"
            );
            std::thread::sleep(Duration::from_millis(1));
        }
        tx.stop();
        worker.join().unwrap();
    }
}
