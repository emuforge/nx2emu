//! Compute launches: which of them can start. A launch is described by 64 words in memory, its QMD (version 3.0). It
//! starts when it was scheduled and nothing that it depends on is left, and it can schedule another one when it is done.
//!
//! After Lichii's `native_qmd.h`. What each action does to the counter is what it found by watching games.

use std::collections::{HashMap, VecDeque};

/// The words of a QMD.
pub type Words = [u32; 64];

/// Where a QMD has its releases: address, flags with the upper address, payload. The third place is a guess of
/// Lichii's from what games write there.
const RELEASES: [usize; 3] = [24, 28, 52];

/// What is kept of a QMD, by its address.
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

/// A value to write when a launch is done.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Release {
    /// The graphics address.
    pub address: u64,
    /// The payload.
    pub payload: u32,
    /// 16 bytes with the time, not 4.
    pub long: bool,
    /// How it goes together with the value in memory, and whether both have a sign.
    pub reduction: Option<(u32, bool)>,
}

/// What launches do outside.
pub trait Host {
    /// The words of a QMD, or `None` when it is not mapped.
    fn read(&mut self, address: u64) -> Option<Words>;
    /// Starts one. Without work its size is zero.
    fn launch(&mut self, words: &Words, work: bool);
    /// Writes a release, after all work before it.
    fn release(&mut self, release: Release);
    /// Something that is not understood.
    fn unknown(&mut self, what: String);
}

/// All QMDs that were seen. The channels share them, as one can schedule what another counts down.
#[derive(Clone, Debug, Default)]
pub struct Launches {
    /// By graphics address.
    pub states: HashMap<u64, State>,
}

impl Launches {
    /// Does an action (`SEND_SIGNALING_PCAS2_B`) on the QMD at `address`.
    pub fn signal(&mut self, address: u64, argument: u32, host: &mut dyn Host) {
        let mut todo = VecDeque::from([(address, argument & 15, (argument >> 14 & 0x3ff) + 1)]);
        while let Some((address, action, count)) = todo.pop_front() {
            if self.states.len() >= 4096 {
                self.states.retain(|_, state| !state.completed || state.deferred != 0);
            }
            let state = self.states.entry(address).or_default();
            match action {
                2 | 3 => {
                    if action == 3 || !state.loaded {
                        let Some(words) = read(host, address) else { return };
                        *state = State {
                            dependencies: (words[4] >> 14 & 0xffff) as i32 + state.deferred,
                            loaded: true,
                            ..State::default()
                        };
                    }
                    state.scheduled = true;
                }
                7 | 12 => {
                    let change = if action == 7 { -(count as i32) } else { count as i32 };
                    if !state.loaded || state.completed {
                        state.deferred += change;
                        continue;
                    }
                    state.dependencies += change;
                }
                // Nothing, and forgetting a copy that is not kept here.
                0 | 1 => continue,
                _ => {
                    host.unknown(format!("PCAS action {action} for a compute launch"));
                    return;
                }
            }
            if !state.loaded || !state.scheduled || state.completed || state.dependencies > 0 {
                continue;
            }
            if state.dependencies < 0 {
                host.unknown("a compute launch with fewer dependencies than none".into());
                return;
            }
            state.completed = true;
            // Its words can change while it waits, so they are read when it starts.
            let Some(words) = read(host, address) else { return };
            host.launch(
                &words,
                words[12] != 0 && words[13] & 0xffff != 0 && words[14] & 0xffff != 0,
            );
            for base in RELEASES {
                if words[base + 1] >> 23 & 1 == 1 {
                    release(host, [words[base], words[base + 1], words[base + 2]]);
                }
            }
            if words[16] & 1 == 1 {
                match words[16] >> 1 & 7 {
                    4 => todo.push_back((u64::from(words[15]) << 8, 7, 1)),
                    3 => todo.push_back((u64::from(words[15]) << 8, 3, 1)),
                    1 => todo.push_back((u64::from(words[15]) << 8, 2, 1)),
                    action => host.unknown(format!("action {action} for the next compute launch")),
                }
            }
            if words[16] >> 5 & 1 == 1 {
                host.unknown("a second next compute launch".into());
            }
        }
    }
}

fn read(host: &mut dyn Host, address: u64) -> Option<Words> {
    let Some(words) = host.read(address) else {
        host.unknown("a compute launch where nothing is mapped".into());
        return None;
    };
    if words[18] & 0xff != 0x30 || words[4] >> 8 & 1 == 1 {
        host.unknown(format!("a compute launch of version {:#x}", words[18] & 0xff));
        return None;
    }
    Some(words)
}

fn release(host: &mut dyn Host, [low, flags, payload]: [u32; 3]) {
    let (size, reduction, format) = (flags >> 30, flags >> 26 & 1 == 1, flags >> 24 & 3);
    if flags >> 29 & 1 == 1 || size > 1 || reduction && (size != 1 || format > 1) {
        return host.unknown(format!("a compute launch's release with flags {:#x}", flags >> 19));
    }
    host.release(Release {
        address: u64::from(flags & 0xff) << 32 | u64::from(low),
        payload,
        long: size == 0,
        reduction: match (reduction, size, flags >> 19 & 1) {
            (true, ..) => Some((flags >> 20 & 7, format == 1)),
            // Lichii's guess, from what games wait for: with bit 19 the value never goes back.
            (false, 1, 1) => Some((2, false)),
            _ => None,
        },
    });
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
        memory: HashMap<u64, Words>,
        launched: Vec<u32>,
        released: Vec<Release>,
        unknown: Vec<String>,
    }
    impl Host for Log {
        fn read(&mut self, address: u64) -> Option<Words> {
            self.memory.get(&address).copied()
        }
        fn launch(&mut self, words: &Words, work: bool) {
            if work {
                self.launched.push(words[0]);
            }
        }
        fn release(&mut self, release: Release) {
            self.released.push(release);
        }
        fn unknown(&mut self, what: String) {
            self.unknown.push(what);
        }
    }

    fn qmd(name: u32, dependencies: u32) -> Words {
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
        let mut launches = Launches::default();
        launches.signal(0x100, 7, &mut log);
        launches.signal(0x100, 3, &mut log);
        assert!(log.launched.is_empty());
        launches.signal(0x100, 7, &mut log);
        assert_eq!((log.launched, log.unknown.len()), (vec![5], 0));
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
        Launches::default().signal(0x100, 3, &mut log);
        assert_eq!(log.launched, [1]);
        let release =
            |address, payload, long, reduction| Release { address, payload, long, reduction };
        assert_eq!(
            log.released,
            [release(0x2_0000_0040, 9, false, Some((2, false))), release(0x80, 3, true, None)]
        );
    }

    #[test]
    fn what_is_not_known_is_said() {
        let mut log = Log::default();
        Launches::default().signal(0x100, 3, &mut log);
        Launches::default().signal(0x100, 9, &mut log);
        assert_eq!(log.unknown.len(), 2);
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
