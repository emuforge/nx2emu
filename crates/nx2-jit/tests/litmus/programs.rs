//! Small programs whose threads could see each other's writes in a surprising order.
//!
//! Which of these results Arm allows is read from Arm's own model, `aarch64.cat` in herdtools7
//! (<https://github.com/herd/herdtools7>), whose rules are section B2.3 of the Arm Architecture Reference Manual. The
//! names in brackets are the rules there.
//!
//! X0 and X1 are the addresses of two numbers, x and y, that are 0 at the start and far apart. Results are in X4 and X5.

use std::hint::spin_loop;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

/// The results of all threads, and x and y at the end.
pub type Results = [[u64; 2]; 5];

pub struct Litmus {
    pub name: &'static str,
    pub threads: &'static [&'static [u32]],
    /// Whether the surprising result was there.
    pub shows: fn(&Results) -> bool,
    /// Whether Arm allows it.
    pub allowed: bool,
}

const MP: fn(&Results) -> bool = |r| r[1] == [1, 0];
const SB: fn(&Results) -> bool = |r| r[0][0] == 0 && r[1][0] == 0;
const LB: fn(&Results) -> bool = |r| r[0][0] == 1 && r[1][0] == 1;
const IRIW: fn(&Results) -> bool = |r| r[2] == [1, 0] && r[3] == [1, 0];
/// Four threads that each add one to x.
const LOST: fn(&Results) -> bool = |r| r[4][0] != 4;

// mov x6, #1; ldadd x6, x4, [x0]
const ADD: &[u32] = &[0xd2800026, 0xf8260004];

// ldxr x6, [x0]; add x6, x6, #1; stxr w7, x6, [x0]; cbnz w7, #-12
const EXCLUSIVE_ADD: &[u32] = &[0xc85f7c06, 0x910004c6, 0xc8077c06, 0x35ffffa7];

// ldr x6, [x0]; mov x8, x6; add x7, x6, #1; cas x8, x7, [x0]; cmp x8, x6; b.ne #-20
const CAS_ADD: &[u32] = &[0xf9400006, 0xaa0603e8, 0x910004c7, 0xc8a87c07, 0xeb06011f, 0x54ffff61];

// mov w6, #1; ldaxr w7, [x1]; cbnz w7, #-4; stxr w7, w6, [x1]; cbnz w7, #-12
// ldr x4, [x0]; add x4, x4, #1; str x4, [x0]; stlr wzr, [x1]
const LOCKED_ADD: &[u32] = &[
    0x52800026, 0x885ffc27, 0x35ffffe7, 0x88077c26, 0x35ffffa7, 0xf9400004, 0x91000484, 0xf9000004,
    0x889ffc3f,
];

/// Marks x, says so in y, waits for a 2 there, and then stores to x. X5 is 0 when that worked.
///
/// mov x6, #1; ldxr x4, [x0]; stlr x6, [x1]; ldar x7, [x1]; cmp x7, #2; b.ne #-8; stxr w5, x6, [x0]
const WAITS: &[u32] =
    &[0xd2800026, 0xc85f7c04, 0xc89ffc26, 0xc8dffc27, 0xf10008ff, 0x54ffffc1, 0xc8057c06];

pub const ALL: &[Litmus] = &[
    // Message passing: x is the message, and y says that it is there.
    Litmus {
        name: "MP",
        threads: &[
            // mov x6, #1; str x6, [x0]; str x6, [x1]
            &[0xd2800026, 0xf9000006, 0xf9000026],
            // ldr x4, [x1]; ldr x5, [x0]
            &[0xf9400024, 0xf9400005],
        ],
        shows: MP,
        allowed: true,
    },
    Litmus {
        name: "MP, DMB ISH and DMB ISHLD (bob)",
        threads: &[
            // mov x6, #1; str x6, [x0]; dmb ish; str x6, [x1]
            &[0xd2800026, 0xf9000006, 0xd5033bbf, 0xf9000026],
            // ldr x4, [x1]; dmb ishld; ldr x5, [x0]
            &[0xf9400024, 0xd50339bf, 0xf9400005],
        ],
        shows: MP,
        allowed: false,
    },
    Litmus {
        name: "MP, DMB ISHST and an address that depends (bob, dob)",
        threads: &[
            // mov x6, #1; str x6, [x0]; dmb ishst; str x6, [x1]
            &[0xd2800026, 0xf9000006, 0xd5033abf, 0xf9000026],
            // ldr x4, [x1]; eor x6, x4, x4; ldr x5, [x0, x6]
            &[0xf9400024, 0xca040086, 0xf8666805],
        ],
        shows: MP,
        allowed: false,
    },
    Litmus {
        name: "MP, STLR and LDAR (bob)",
        threads: &[
            // mov x6, #1; str x6, [x0]; stlr x6, [x1]
            &[0xd2800026, 0xf9000006, 0xc89ffc26],
            // ldar x4, [x1]; ldr x5, [x0]
            &[0xc8dffc24, 0xf9400005],
        ],
        shows: MP,
        allowed: false,
    },
    Litmus {
        name: "MP, STLR and LDAPR (bob)",
        threads: &[
            // mov x6, #1; str x6, [x0]; stlr x6, [x1]
            &[0xd2800026, 0xf9000006, 0xc89ffc26],
            // ldapr x4, [x1]; ldr x5, [x0]
            &[0xf8bfc024, 0xf9400005],
        ],
        shows: MP,
        allowed: false,
    },
    // Store buffering: each writes one number and reads the other.
    Litmus {
        name: "SB",
        threads: &[
            // mov x6, #1; str x6, [x0]; ldr x4, [x1]
            &[0xd2800026, 0xf9000006, 0xf9400024],
            // mov x6, #1; str x6, [x1]; ldr x4, [x0]
            &[0xd2800026, 0xf9000026, 0xf9400004],
        ],
        shows: SB,
        allowed: true,
    },
    Litmus {
        name: "SB, DMB ISH (bob)",
        threads: &[
            // mov x6, #1; str x6, [x0]; dmb ish; ldr x4, [x1]
            &[0xd2800026, 0xf9000006, 0xd5033bbf, 0xf9400024],
            // mov x6, #1; str x6, [x1]; dmb ish; ldr x4, [x0]
            &[0xd2800026, 0xf9000026, 0xd5033bbf, 0xf9400004],
        ],
        shows: SB,
        allowed: false,
    },
    Litmus {
        name: "SB, STLR and LDAR (bob)",
        threads: &[
            // mov x6, #1; stlr x6, [x0]; ldar x4, [x1]
            &[0xd2800026, 0xc89ffc06, 0xc8dffc24],
            // mov x6, #1; stlr x6, [x1]; ldar x4, [x0]
            &[0xd2800026, 0xc89ffc26, 0xc8dffc04],
        ],
        shows: SB,
        allowed: false,
    },
    Litmus {
        name: "SB, STLR and LDAPR",
        threads: &[
            // mov x6, #1; stlr x6, [x0]; ldapr x4, [x1]
            &[0xd2800026, 0xc89ffc06, 0xf8bfc024],
            // mov x6, #1; stlr x6, [x1]; ldapr x4, [x0]
            &[0xd2800026, 0xc89ffc26, 0xf8bfc004],
        ],
        shows: SB,
        allowed: true,
    },
    Litmus {
        name: "SB, SWPAL and a plain load (bob)",
        threads: &[
            // mov x6, #1; swpal x6, x7, [x0]; ldr x4, [x1]
            &[0xd2800026, 0xf8e68007, 0xf9400024],
            // mov x6, #1; swpal x6, x7, [x1]; ldr x4, [x0]
            &[0xd2800026, 0xf8e68027, 0xf9400004],
        ],
        shows: SB,
        allowed: false,
    },
    Litmus {
        name: "SB, LDAXR, STLXR and a plain load",
        threads: &[
            // mov x6, #1; ldaxr x7, [x0]; stlxr w8, x6, [x0]; cbnz w8, #-8; ldr x4, [x1]
            &[0xd2800026, 0xc85ffc07, 0xc808fc06, 0x35ffffc8, 0xf9400024],
            // mov x6, #1; ldaxr x7, [x1]; stlxr w8, x6, [x1]; cbnz w8, #-8; ldr x4, [x0]
            &[0xd2800026, 0xc85ffc27, 0xc808fc26, 0x35ffffc8, 0xf9400004],
        ],
        shows: SB,
        allowed: true,
    },
    // Load buffering: each reads one number and then writes the other.
    Litmus {
        name: "LB",
        threads: &[
            // mov x6, #1; ldr x4, [x0]; str x6, [x1]
            &[0xd2800026, 0xf9400004, 0xf9000026],
            // mov x6, #1; ldr x4, [x1]; str x6, [x0]
            &[0xd2800026, 0xf9400024, 0xf9000006],
        ],
        shows: LB,
        allowed: true,
    },
    Litmus {
        name: "LB, DMB ISH (bob)",
        threads: &[
            // mov x6, #1; ldr x4, [x0]; dmb ish; str x6, [x1]
            &[0xd2800026, 0xf9400004, 0xd5033bbf, 0xf9000026],
            // mov x6, #1; ldr x4, [x1]; dmb ish; str x6, [x0]
            &[0xd2800026, 0xf9400024, 0xd5033bbf, 0xf9000006],
        ],
        shows: LB,
        allowed: false,
    },
    Litmus {
        name: "LB, LDAR (bob)",
        threads: &[
            // mov x6, #1; ldar x4, [x0]; str x6, [x1]
            &[0xd2800026, 0xc8dffc04, 0xf9000026],
            // mov x6, #1; ldar x4, [x1]; str x6, [x0]
            &[0xd2800026, 0xc8dffc24, 0xf9000006],
        ],
        shows: LB,
        allowed: false,
    },
    Litmus {
        name: "LB, data that depends (dob)",
        threads: &[
            // ldr x4, [x0]; eor x6, x4, x4; add x6, x6, #1; str x6, [x1]
            &[0xf9400004, 0xca040086, 0x910004c6, 0xf9000026],
            // ldr x4, [x1]; eor x6, x4, x4; add x6, x6, #1; str x6, [x0]
            &[0xf9400024, 0xca040086, 0x910004c6, 0xf9000006],
        ],
        shows: LB,
        allowed: false,
    },
    // Two threads that write both numbers in turn.
    Litmus {
        name: "2+2W, DMB ISHST (bob)",
        threads: &[
            // mov x6, #1; mov x7, #2; str x6, [x0]; dmb ishst; str x7, [x1]
            &[0xd2800026, 0xd2800047, 0xf9000006, 0xd5033abf, 0xf9000027],
            // mov x6, #1; mov x7, #2; str x6, [x1]; dmb ishst; str x7, [x0]
            &[0xd2800026, 0xd2800047, 0xf9000026, 0xd5033abf, 0xf9000007],
        ],
        shows: |r| r[4] == [1, 1],
        allowed: false,
    },
    Litmus {
        name: "R, DMB ISH (bob)",
        threads: &[
            // mov x6, #1; str x6, [x0]; dmb ish; str x6, [x1]
            &[0xd2800026, 0xf9000006, 0xd5033bbf, 0xf9000026],
            // mov x7, #2; str x7, [x1]; dmb ish; ldr x4, [x0]
            &[0xd2800047, 0xf9000027, 0xd5033bbf, 0xf9400004],
        ],
        shows: |r| r[4][1] == 2 && r[1][0] == 0,
        allowed: false,
    },
    Litmus {
        name: "two loads of one number (internal)",
        threads: &[
            // mov x6, #1; str x6, [x0]
            &[0xd2800026, 0xf9000006], // ldr x4, [x0]; ldr x5, [x0]
            &[0xf9400004, 0xf9400005],
        ],
        shows: MP,
        allowed: false,
    },
    // Three and four threads: all see one order of the writes.
    Litmus {
        name: "WRC, data and an address that depend (dob)",
        threads: &[
            // mov x6, #1; str x6, [x0]
            &[0xd2800026, 0xf9000006],
            // ldr x4, [x0]; str x4, [x1]
            &[0xf9400004, 0xf9000024],
            // ldr x4, [x1]; eor x6, x4, x4; ldr x5, [x0, x6]
            &[0xf9400024, 0xca040086, 0xf8666805],
        ],
        shows: |r| r[2] == [1, 0],
        allowed: false,
    },
    Litmus {
        name: "IRIW",
        threads: &[
            // mov x6, #1; str x6, [x0]
            &[0xd2800026, 0xf9000006],
            // mov x6, #1; str x6, [x1]
            &[0xd2800026, 0xf9000026],
            // ldr x4, [x0]; ldr x5, [x1]
            &[0xf9400004, 0xf9400025],
            // ldr x4, [x1]; ldr x5, [x0]
            &[0xf9400024, 0xf9400005],
        ],
        shows: IRIW,
        allowed: true,
    },
    Litmus {
        name: "IRIW, LDAR (bob)",
        threads: &[
            // mov x6, #1; str x6, [x0]
            &[0xd2800026, 0xf9000006],
            // mov x6, #1; str x6, [x1]
            &[0xd2800026, 0xf9000026],
            // ldar x4, [x0]; ldr x5, [x1]
            &[0xc8dffc04, 0xf9400025],
            // ldar x4, [x1]; ldr x5, [x0]
            &[0xc8dffc24, 0xf9400005],
        ],
        shows: IRIW,
        allowed: false,
    },
    // Nothing that is added gets lost.
    Litmus { name: "LDADD (atomic)", threads: &[ADD; 4], shows: LOST, allowed: false },
    Litmus {
        name: "LDXR and STXR (atomic)",
        threads: &[EXCLUSIVE_ADD; 4],
        shows: LOST,
        allowed: false,
    },
    Litmus { name: "CAS (atomic)", threads: &[CAS_ADD; 4], shows: LOST, allowed: false },
    Litmus {
        name: "a lock of LDAXR, STXR and STLR around plain accesses",
        threads: &[LOCKED_ADD; 4],
        shows: LOST,
        allowed: false,
    },
    // The second thread marks x. The first one writes there and leaves the 0 that was there.
    Litmus {
        name: "ABA, both with STXR (atomic)",
        threads: &[
            // mov x7, #2; mov x8, #3; ldar x6, [x1]; cbz x6, #-4;
            // ldxr x5, [x0]; stxr w5, x8, [x0]; cbnz w5, #-8; ldxr x5, [x0]; stxr w5, xzr, [x0]; cbnz w5, #-8;
            // stlr x7, [x1]
            &[
                0xd2800047, 0xd2800068, 0xc8dffc26, 0xb4ffffe6, 0xc85f7c05, 0xc8057c08, 0x35ffffc5,
                0xc85f7c05, 0xc8057c1f, 0x35ffffc5, 0xc89ffc27,
            ],
            WAITS,
        ],
        shows: |r| r[1][1] == 0,
        allowed: false,
    },
    Litmus {
        name: "ABA, both with CAS (atomic)",
        threads: &[
            // mov x7, #2; mov x8, #3; ldar x6, [x1]; cbz x6, #-4;
            // mov x5, #0; cas x5, x8, [x0]; cas x8, xzr, [x0];
            // stlr x7, [x1]
            &[
                0xd2800047, 0xd2800068, 0xc8dffc26, 0xb4ffffe6, 0xd2800005, 0xc8a57c08, 0xc8a87c1f,
                0xc89ffc27,
            ],
            WAITS,
        ],
        shows: |r| r[1][1] == 0,
        allowed: false,
    },
    Litmus {
        name: "ABA, both with SWP (atomic)",
        threads: &[
            // mov x7, #2; mov x8, #3; ldar x6, [x1]; cbz x6, #-4;
            // swp x8, x5, [x0]; swp xzr, x5, [x0];
            // stlr x7, [x1]
            &[0xd2800047, 0xd2800068, 0xc8dffc26, 0xb4ffffe6, 0xf8288005, 0xf83f8005, 0xc89ffc27],
            WAITS,
        ],
        shows: |r| r[1][1] == 0,
        allowed: false,
    },
    Litmus {
        name: "STXR after a SWP of the same value (atomic)",
        threads: &[
            // mov x7, #2; mov x8, #3; ldar x6, [x1]; cbz x6, #-4;
            // swp xzr, x5, [x0];
            // stlr x7, [x1]
            &[0xd2800047, 0xd2800068, 0xc8dffc26, 0xb4ffffe6, 0xf83f8005, 0xc89ffc27],
            WAITS,
        ],
        shows: |r| r[1][1] == 0,
        allowed: false,
    },
    Litmus {
        name: "STXR after a CAS of the same value (atomic)",
        threads: &[
            // mov x7, #2; mov x8, #3; ldar x6, [x1]; cbz x6, #-4;
            // mov x5, #0; cas x5, xzr, [x0];
            // stlr x7, [x1]
            &[0xd2800047, 0xd2800068, 0xc8dffc26, 0xb4ffffe6, 0xd2800005, 0xc8a57c1f, 0xc89ffc27],
            WAITS,
        ],
        shows: |r| r[1][1] == 0,
        allowed: false,
    },
    Litmus {
        name: "STXR after LDADD of 0 (atomic)",
        threads: &[
            // mov x7, #2; mov x8, #3; ldar x6, [x1]; cbz x6, #-4;
            // ldadd xzr, x5, [x0];
            // stlr x7, [x1]
            &[0xd2800047, 0xd2800068, 0xc8dffc26, 0xb4ffffe6, 0xf83f0005, 0xc89ffc27],
            WAITS,
        ],
        shows: |r| r[1][1] == 0,
        allowed: false,
    },
    Litmus {
        name: SAME_VALUE,
        threads: &[
            // mov x7, #2; ldar x6, [x1]; cbz x6, #-4; str xzr, [x0]; stlr x7, [x1]
            &[0xd2800047, 0xc8dffc26, 0xb4ffffe6, 0xf900001f, 0xc89ffc27],
            WAITS,
        ],
        shows: |r| r[1][1] == 0,
        allowed: false,
    },
];

/// Another thread stores the value that is there already, between LDXR and STXR, and STXR works all the same.
pub const SAME_VALUE: &str = "STXR after a store of the same value (atomic)";

/// Runs a program many times, and gives how often it ran and how often the surprising result was there.
///
/// `thread` makes what runs one of its threads and gives its results. `numbers` reads x and y, and `clear` sets them to 0.
pub fn run<T: FnMut() -> [u64; 2]>(
    litmus: &Litmus,
    rounds: u64,
    limit: Duration,
    thread: impl Fn(usize) -> T + Sync,
    numbers: impl Fn() -> [u64; 2],
    clear: impl Fn(),
) -> (u64, u64) {
    let count = litmus.threads.len();
    let (round, ready) = (AtomicU64::new(0), AtomicUsize::new(0));
    let stop = AtomicBool::new(false);
    let results: [[AtomicU64; 2]; 4] = Default::default();
    let wait = |until: &dyn Fn() -> bool| {
        let mut turns = 0;
        while !until() {
            turns += 1;
            if turns % 4096 == 0 {
                std::thread::yield_now();
            }
            spin_loop();
        }
    };
    std::thread::scope(|scope| {
        for n in 0..count {
            let (thread, round, ready, stop, results, wait) =
                (&thread, &round, &ready, &stop, &results, &wait);
            scope.spawn(move || {
                let mut body = thread(n);
                let mut random = n as u64 + 1;
                for now in 1.. {
                    ready.fetch_add(1, Ordering::SeqCst);
                    wait(&|| round.load(Ordering::SeqCst) >= now);
                    if stop.load(Ordering::SeqCst) {
                        return;
                    }
                    // The threads do not always start in the same order.
                    random = random.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(n as u64 + 1);
                    for _ in 0..random >> 59 {
                        spin_loop();
                    }
                    for (slot, value) in results[n].iter().zip(body()) {
                        slot.store(value, Ordering::Relaxed);
                    }
                }
            });
        }
        let (start, mut shown, mut done) = (Instant::now(), 0, 0);
        loop {
            wait(&|| ready.load(Ordering::SeqCst) == count);
            if done > 0 {
                let mut all = [[0; 2]; 5];
                for (to, from) in all.iter_mut().zip(&results) {
                    *to = from.each_ref().map(|slot| slot.load(Ordering::Relaxed));
                }
                all[4] = numbers();
                shown += u64::from((litmus.shows)(&all));
            }
            clear();
            ready.store(0, Ordering::SeqCst);
            if done == rounds || done % 256 == 0 && start.elapsed() >= limit {
                stop.store(true, Ordering::SeqCst);
                round.fetch_add(1, Ordering::SeqCst);
                return (done, shown);
            }
            done += 1;
            round.fetch_add(1, Ordering::SeqCst);
        }
    })
}
