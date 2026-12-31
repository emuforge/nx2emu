//! `video_core/native_qmd.h` (upstream reference): which compute launches can start. A launch is described by 64 words in memory, its
//! QMD (version 3.0).
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Left out: the attempts of the split's front (native_qmd.h:60-119, 157-176), which `split/launches.rs` does without, and the
// traces.

use std::collections::{HashMap, VecDeque};
use std::hash::{BuildHasherDefault, Hasher};

/// Fast multiplicative `u64` hasher for GPU VA keys in [`NativeQmdScheduler`].
#[derive(Default)]
pub struct FastU64Hasher(u64);

impl Hasher for FastU64Hasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = self.0;
        for &b in bytes {
            h = (h ^ u64::from(b)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        }
        self.0 = h;
    }

    #[inline]
    fn write_u64(&mut self, value: u64) {
        self.0 = (self.0 ^ value).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }
}

/// Fast `HashMap` keyed by GPU address for QMD states.
pub type QmdStateMap = HashMap<u64, State, BuildHasherDefault<FastU64Hasher>>;

/// The words of a QMD.
pub type Descriptor = [u32; 64];

/// Release slots (address low, flags | address high, payload). NVN2 patches a third one at
/// word 52 for queue syncs (e.g. a compute queue releasing a semaphore another queue waits on).
const RELEASE_SLOTS: [usize; 3] = [24, 28, 52];
/// How many requests one signal can lead to.
const PENDING: usize = 256;
/// How many QMDs are kept.
const STATES: usize = 4096;

/// What is kept of a QMD.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct State {
    /// How many launches it waits for.
    pub dependencies: i32,
    /// Changes that came before it was loaded.
    pub deferred: i32,
    /// Its count was read from memory.
    pub loaded: bool,
    /// It was told to start.
    pub scheduled: bool,
    /// It ran.
    pub completed: bool,
}

/// What [`NativeQmdScheduler::signal`] calls: `read`, `release` and `dispatch` of the C++ file.
pub trait Host {
    /// The words of a QMD, or `None` when it is not mapped.
    fn read(&mut self, address: u64) -> Option<Descriptor>;
    /// Starts one, whose grid is not empty. `false` when it can't be run.
    fn dispatch(&mut self, qmd: &Descriptor) -> bool;
    /// One with an empty grid completes.
    fn empty(&mut self) {}
    /// Writes a release, after all work before it. `false` when its destination is not mapped.
    fn release(&mut self, address: u64, payload: u32, flags: u32) -> bool;
}

/// QMD V03_00 release flags: 7:0 address high, 19 membar, 22:20 reduction op, 23 enable,
/// 25:24 reduction format, 26 reduction enable, 28:27 non-blocking interrupt, 29 64-bit
/// payload, 31:30 structure size (0 four words with timestamp, 1 one word, 2 two words).
const fn is_decodable_release(flags: u32) -> bool {
    let size = flags >> 30;
    if flags & 1 << 29 != 0 {
        return false;
    }
    if flags & 1 << 26 != 0 {
        return size == 1 && flags >> 24 & 3 < 2;
    }
    size <= 1
}

/// Whether a grid has work.
const fn has_work(qmd: &Descriptor) -> bool {
    qmd[12] != 0 && qmd[13] & 0xffff != 0 && qmd[14] & 0xffff != 0
}

const fn is_supported(qmd: &Descriptor) -> bool {
    qmd[18] & 0xff == 0x30 && qmd[4] & 0x100 == 0
}

/// `NativeQmdScheduler`.
///
/// One table for every channel: a QMD's dependency counter is state of the QMD itself, and one can be
/// scheduled on one channel while another decrements it.
#[derive(Clone, Debug, Default)]
pub struct NativeQmdScheduler {
    /// By graphics address.
    pub states: QmdStateMap,
    /// Undo log active during `begin_attempt` .. `commit_attempt` / `rollback_attempt`.
    undo: Vec<(u64, Option<State>)>,
    attempting: bool,
}

impl NativeQmdScheduler {
    /// Starts a speculative scheduling attempt whose mutations can be undone by
    /// [`Self::rollback_attempt`] in O(touched) time.
    pub fn begin_attempt(&mut self) {
        self.undo.clear();
        self.attempting = true;
    }

    /// Reverts all mutations made to [`Self::states`] since [`Self::begin_attempt`].
    pub fn rollback_attempt(&mut self) {
        if !self.attempting {
            return;
        }
        for (addr, prev) in self.undo.drain(..).rev() {
            match prev {
                Some(state) => {
                    self.states.insert(addr, state);
                }
                None => {
                    self.states.remove(&addr);
                }
            }
        }
        self.attempting = false;
    }

    /// Commits all mutations made since [`Self::begin_attempt`].
    pub fn commit_attempt(&mut self) {
        self.undo.clear();
        self.attempting = false;
    }

    fn record_before_mutate(&mut self, address: u64) {
        if self.attempting {
            let prev = self.states.get(&address).copied();
            self.undo.push((address, prev));
        }
    }

    /// Does an action (`SEND_SIGNALING_PCAS2_B`) on the QMD at `address`, and gives what went wrong.
    pub fn signal(
        &mut self,
        address: u64,
        argument: u32,
        host: &mut dyn Host,
    ) -> Option<&'static str> {
        let mut error = None;
        let mut pending = VecDeque::from([(address, argument & 15, (argument >> 14 & 0x3ff) + 1)]);
        let mut count = 1;
        while let Some((address, action, delta)) = pending.pop_front() {
            if self.states.len() >= STATES && !self.states.contains_key(&address) {
                // Finished QMDs with nothing deferred are only history, drop them instead of stalling.
                if self.attempting {
                    let removed: Vec<(u64, State)> = self
                        .states
                        .iter()
                        .filter(|(_, s)| s.completed && s.deferred == 0)
                        .map(|(&k, &v)| (k, v))
                        .collect();
                    for (k, v) in removed {
                        self.undo.push((k, Some(v)));
                        self.states.remove(&k);
                    }
                } else {
                    self.states.retain(|_, state| !state.completed || state.deferred != 0);
                }
                if self.states.len() >= STATES {
                    return Some("QMD cache limit");
                }
            }
            self.record_before_mutate(address);
            let state = self.states.entry(address).or_default();
            match action {
                2 | 3 => {
                    if action == 3 || !state.loaded {
                        let Some(qmd) = host.read(address) else { return Some("unmapped QMD") };
                        if !is_supported(&qmd) {
                            return Some("unsupported QMD version or queue");
                        }
                        state.dependencies = (qmd[4] >> 14 & 0xffff) as i32 + state.deferred;
                        state.deferred = 0;
                        state.loaded = true;
                        state.completed = false;
                    }
                    state.scheduled = true;
                }
                7 | 12 => {
                    let delta = delta.cast_signed();
                    let delta = if action == 7 { -delta } else { delta };
                    if !state.loaded || state.completed {
                        state.deferred += delta;
                        continue;
                    }
                    state.dependencies += delta;
                }
                0 | 1 => continue,
                _ => return Some("unsupported PCAS action"),
            }
            if !state.loaded || !state.scheduled || state.completed || state.dependencies > 0 {
                continue;
            }
            if state.dependencies < 0 {
                return Some("QMD dependency underflow");
            }
            // The SDK patches release payloads while a scheduled QMD is
            // waiting for its remaining dependencies. Fetch them at execution.
            let Some(qmd) = host.read(address) else { return Some("unmapped QMD") };
            if !is_supported(&qmd) {
                return Some("unsupported QMD version or queue");
            }
            // A program that can't be run is skipped, but the QMD still completes: its releases
            // are what other queues and the CPU wait on (the console never fails a launch).
            if !has_work(&qmd) {
                host.empty();
            } else if !host.dispatch(&qmd) {
                error = Some("native shader dispatch required");
            }
            state.completed = true;
            for base in RELEASE_SLOTS {
                let flags = qmd[base + 1];
                if flags & 1 << 23 == 0 {
                    continue;
                }
                // Skip only this slot: the others are what other queues and the CPU wait on.
                if !is_decodable_release(flags) {
                    error = error.or(Some("unsupported QMD release format"));
                    continue;
                }
                let destination = u64::from(flags & 0xff) << 32 | u64::from(qmd[base]);
                if !host.release(destination, qmd[base + 2], flags) {
                    return Some("unmapped QMD release");
                }
            }
            if qmd[16] & 1 != 0 {
                let action = match qmd[16] >> 1 & 7 {
                    4 => 7,
                    3 => 3,
                    1 => 2,
                    _ => return Some("unsupported dependent QMD action"),
                };
                if count == PENDING {
                    return Some("QMD chain limit");
                }
                count += 1;
                pending.push_back((u64::from(qmd[15]) << 8, action, 1));
            }
            if qmd[16] & 1 << 5 != 0 {
                return Some("second dependent QMD unsupported");
            }
        }
        error
    }
}

/// `ReduceSemaphore`: semaphore reduction ops (ADD, MIN, MAX, INC, DEC, AND, OR, XOR) shared by QMD releases and the
/// compute report semaphore.
#[must_use]
pub fn reduce_semaphore(op: u32, is_signed: bool, value: u32, payload: u32) -> u32 {
    reduce(op & 7, is_signed, value.into(), payload.into(), false) as u32
}

/// Puts a payload together with the value in memory, as the classes number the ways.
#[must_use]
pub fn reduce(way: u32, signed: bool, value: u64, payload: u64, wide: bool) -> u64 {
    let sign = |value: u64| if wide { value as i64 } else { i64::from(value as u32 as i32) };
    let result = match way {
        0 => value.wrapping_add(payload),
        1 if signed => sign(value).min(sign(payload)) as u64,
        1 => value.min(payload),
        2 if signed => sign(value).max(sign(payload)) as u64,
        2 => value.max(payload),
        3 if value >= payload => 0,
        3 => value + 1,
        4 if value == 0 || value > payload => payload,
        4 => value - 1,
        5 => value & payload,
        6 => value | payload,
        _ => value ^ payload,
    };
    if wide { result } else { result & 0xffff_ffff }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Default)]
    struct Log {
        memory: HashMap<u64, Descriptor>,
        launched: Vec<u32>,
        released: Vec<(u64, u32, u32)>,
    }
    impl Host for Log {
        fn read(&mut self, address: u64) -> Option<Descriptor> {
            self.memory.get(&address).copied()
        }
        fn dispatch(&mut self, qmd: &Descriptor) -> bool {
            self.launched.push(qmd[0]);
            true
        }
        fn release(&mut self, address: u64, payload: u32, flags: u32) -> bool {
            self.released.push((address, payload, flags >> 30));
            address != 0
        }
    }

    fn qmd(name: u32, dependencies: u32) -> Descriptor {
        let mut words = [0; 64];
        words[0] = name;
        words[4] = dependencies << 14;
        words[18] = 0x30;
        (words[12], words[13], words[14]) = (1, 1, 1);
        words
    }

    #[test]
    fn a_launch_waits_for_what_it_depends_on_also_when_that_came_first() {
        let mut log = Log { memory: [(0x100, qmd(5, 2))].into(), ..Log::default() };
        let mut launches = NativeQmdScheduler::default();
        assert_eq!(launches.signal(0x100, 7, &mut log), None);
        assert_eq!(launches.signal(0x100, 3, &mut log), None);
        assert!(log.launched.is_empty());
        assert_eq!(launches.signal(0x100, 7, &mut log), None);
        assert_eq!(log.launched, [5]);
    }

    #[test]
    fn a_launch_releases_and_starts_the_next() {
        let mut first = qmd(1, 0);
        (first[24], first[25], first[26]) = (0x40, 1 << 23 | 1 << 30 | 1 << 19 | 2, 9);
        (first[15], first[16]) = (2, 1 | 3 << 1);
        let mut second = qmd(2, 0);
        second[12] = 0;
        (second[52], second[53], second[54]) = (0x80, 1 << 23, 3);
        let mut log = Log { memory: [(0x100, first), (0x200, second)].into(), ..Log::default() };
        assert_eq!(NativeQmdScheduler::default().signal(0x100, 3, &mut log), None);
        assert_eq!(log.launched, [1]);
        assert_eq!(log.released, [(0x2_0000_0040, 9, 1), (0x80, 3, 0)]);
    }

    #[test]
    fn what_goes_wrong_is_said() {
        let mut log = Log::default();
        let mut launches = NativeQmdScheduler::default();
        assert_eq!(launches.signal(0x100, 3, &mut log), Some("unmapped QMD"));
        assert_eq!(launches.signal(0x100, 9, &mut log), Some("unsupported PCAS action"));
        // A release that is not understood does not keep the others.
        let mut words = qmd(1, 0);
        (words[24], words[25]) = (0x40, 1 << 23 | 1 << 29);
        (words[28], words[29], words[30]) = (0x80, 1 << 23 | 1 << 30, 7);
        log.memory.insert(0x100, words);
        assert_eq!(launches.signal(0x100, 3, &mut log), Some("unsupported QMD release format"));
        assert_eq!(log.released, [(0x80, 7, 1)]);
    }

    #[test]
    fn values_go_together_with_and_without_a_sign() {
        assert_eq!(reduce(2, false, 5, 0xffff_ffff, false), 0xffff_ffff);
        assert_eq!(reduce(2, true, 5, 0xffff_ffff, false), 5);
        assert_eq!(reduce(0, false, 0xffff_ffff, 2, false), 1);
        assert_eq!(reduce(0, false, 0xffff_ffff, 2, true), 0x1_0000_0001);
        assert_eq!((reduce(3, false, 4, 4, false), reduce(4, false, 0, 4, false)), (0, 4));
    }
}
