//! Waits. The random programs end only when every wake-up arrived, and their sums are known beforehand.

use super::*;

/// The thread's own handle, in a lock's word.
pub const TAG: u32 = 12;
/// Where the shared values are.
pub const SHARED: u64 = BSS + 0x400;
pub const HANDLES: u64 = BSS + 0x800;

pub const B: u32 = 0x1400_0000;
const EQUAL: u32 = 0x5400_0000;
pub const NOT_EQUAL: u32 = 0x5400_0001;
const LESS: u32 = 0x5400_000b;

pub const fn if_zero(register: u32) -> u32 {
    0x3400_0000 | register
}
pub const fn if_not_zero(register: u32) -> u32 {
    0x3500_0000 | register
}

pub struct Random(pub u64);
impl Random {
    pub fn below(&mut self, end: u64) -> u64 {
        self.0 =
            self.0.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) % end
    }
}

impl Program {
    /// [`Program::set`] in as few instructions as there are parts.
    pub fn put(&mut self, register: u32, value: u64) -> &mut Self {
        if value >> 16 == u64::MAX >> 16 {
            return self.word(0x9280_0000 | (!value as u32 & 0xffff) << 5 | register);
        }
        self.word(0xd280_0000 | (value as u32 & 0xffff) << 5 | register);
        for part in 1..4 {
            let bits = (value >> (part * 16)) as u32 & 0xffff;
            if bits != 0 {
                self.word(0xf280_0000 | part << 21 | bits << 5 | register);
            }
        }
        self
    }
    fn arguments(&mut self, values: &[u64]) -> &mut Self {
        for (register, &value) in values.iter().enumerate() {
            self.put(register as u32, value);
        }
        self
    }
    pub fn ask(&mut self, number: u32, arguments: &[u64]) -> &mut Self {
        self.arguments(arguments).svc(number)
    }
    /// A branch to an address.
    pub fn branch(&mut self, kind: u32, to: u64) -> &mut Self {
        let at = self.0.len();
        self.word(kind);
        self.aim(at, to);
        self
    }
    /// A branch whose place is not known yet.
    pub fn hole(&mut self, kind: u32) -> usize {
        self.word(kind);
        self.0.len() - 1
    }
    fn aim(&mut self, at: usize, to: u64) {
        let offset = (to.wrapping_sub(CODE_START + at as u64 * 4) >> 2) as u32;
        self.0[at] |= if self.0[at] == B { offset & 0x3ff_ffff } else { (offset & 0x7_ffff) << 5 };
    }
    /// Lets a branch come here.
    pub fn fill(&mut self, at: usize) {
        self.aim(at, self.here());
    }
    pub fn load_word(&mut self, to: u32, from: u32) -> &mut Self {
        self.word(0xb940_0000 | from << 5 | to)
    }
    pub fn store_word(&mut self, value: u32, at: u32) -> &mut Self {
        self.word(0xb900_0000 | at << 5 | value)
    }
    /// `ADD Xto, Xfrom, #value`.
    pub fn add(&mut self, to: u32, from: u32, value: u32) -> &mut Self {
        self.word(0x9100_0000 | value << 10 | from << 5 | to)
    }
    pub fn subtract(&mut self, to: u32, from: u32, value: u32) -> &mut Self {
        self.word(0xd100_0000 | value << 10 | from << 5 | to)
    }
    /// `CMP Wa, Wb`.
    pub fn compare(&mut self, a: u32, b: u32) -> &mut Self {
        self.word(0x6b00_001f | b << 16 | a << 5)
    }
    /// `LDAXR Wto, [Xat]` and `STLXR Wfailed, Wvalue, [Xat]`.
    fn load_exclusive(&mut self, to: u32, at: u32) -> &mut Self {
        self.word(0x885f_fc00 | at << 5 | to)
    }
    fn store_exclusive(&mut self, failed: u32, value: u32, at: u32) -> &mut Self {
        self.word(0x8800_fc00 | failed << 16 | at << 5 | value)
    }
    /// Adds to a value in memory as one step. X10 is the new one.
    pub fn add_shared(&mut self, at: u64, value: u32) -> &mut Self {
        self.put(9, at);
        let again = self.here();
        self.load_exclusive(10, 9).add(10, 10, value).store_exclusive(13, 10, 9);
        self.branch(if_not_zero(13), again)
    }

    /// Takes the lock at an address, as the SDK's locks do it: the kernel is only asked when another has it.
    fn lock(&mut self, at: u64) -> &mut Self {
        self.put(11, at);
        let again = self.here();
        self.load_exclusive(14, 11);
        let taken = self.hole(if_not_zero(14));
        self.store_exclusive(13, TAG, 11).branch(if_not_zero(13), again);
        let done = self.hole(B);
        self.fill(taken);
        // ORR W15, W14, #0x40000000: somebody waits.
        self.word(0x3202_0000 | 14 << 5 | 15).store_exclusive(13, 15, 11);
        self.branch(if_not_zero(13), again);
        // AND W0, W14, #0xbfffffff.
        self.word(0x1201_7800 | 14 << 5).copy(1, 11).copy(2, TAG).svc(0x1a);
        self.load_word(14, 11).word(0x1201_7800 | 14 << 5 | 14).compare(14, TAG);
        self.branch(NOT_EQUAL, again);
        self.fill(done);
        self
    }
    fn unlock(&mut self, at: u64) -> &mut Self {
        self.put(11, at);
        let again = self.here();
        self.load_exclusive(14, 11).compare(14, TAG);
        let others = self.hole(NOT_EQUAL);
        self.store_exclusive(13, 31, 11).branch(if_not_zero(13), again);
        let done = self.hole(B);
        self.fill(others);
        self.copy(0, 11).svc(0x1b);
        self.fill(done);
        self
    }

    /// Something that changes who runs when.
    pub fn disturb(&mut self, random: &mut Random) -> &mut Self {
        match random.below(7) {
            0 => self.ask(0xb, &[random.below(60_000) + 1]),
            kind @ 1..=2 => self.ask(0xb, &[0u64.wrapping_sub(kind - 1)]),
            3 => self.ask(0xd, &[0xffff_8000, 28 + random.below(32)]),
            4 => self.ask(0xf, &[0xffff_8000, u32::MAX.into(), random.below(63) + 1]),
            _ => self,
        }
    }

    /// Goes back to `again` until X20 has counted to `rounds`, and ends the thread.
    pub fn rounds(&mut self, again: u64, rounds: u32) {
        self.add(20, 20, 1).subtract(10, 20, rounds).branch(0xb500_000a, again).svc(0xa);
    }

    /// Starts `count` threads at `entry`, which get their number, and waits until each has ended.
    pub fn start_all(&mut self, random: &mut Random, entry: impl Fn(u64) -> u64, count: u64) {
        self.ask(0xd, &[0xffff_8000, 28]);
        for number in 0..count {
            let (priority, core) = (29 + random.below(30), random.below(6));
            self.ask(8, &[0, entry(number), number, 0, priority, core]);
            self.put(9, HANDLES + number * 4).store_word(1, 9).copy(0, 1).svc(9);
        }
        for number in 0..count {
            self.ask(0x18, &[0, HANDLES + number * 4, 1, u64::MAX]).put(9, HANDLES + number * 4);
            self.load_word(0, 9).svc(0x16);
        }
    }
}

/// The start of a thread: its number in X19, its rounds in X20, and its handle in [`TAG`].
pub fn thread(program: &mut Program) -> u64 {
    let entry = program.here();
    program.copy(19, 0).put(20, 0).word(0xd53b_d069).word(0xb941_1000 | 9 << 5 | TAG);
    entry
}

/// Runs a program that has to end by itself, and gives its results.
fn ends<const N: usize>(program: &mut Program, what: &str) -> [u64; N] {
    ends_with(Test::new(program.svc(7), true), what)
}

pub fn ends_with<const N: usize>(mut test: Test, what: &str) -> [u64; N] {
    let (stop, ended) = (AtomicBool::new(false), AtomicBool::new(false));
    let start = Instant::now();
    let why = std::thread::scope(|scope| {
        scope.spawn(|| {
            while !ended.load(Ordering::Relaxed) && start.elapsed() < Duration::from_secs(20) {
                std::thread::sleep(Duration::from_millis(2));
            }
            stop.store(true, Ordering::Relaxed);
        });
        let why = test.kernel.run(&stop);
        ended.store(true, Ordering::Relaxed);
        why
    });
    if why != Some(Stopped::Exited) {
        let log = test.log.lock().unwrap();
        panic!("{what}: {why:?}\n{:#?}", &log[log.len().saturating_sub(60)..]);
    }
    test.results()
}

pub fn save_shared(program: &mut Program, at: u64) {
    program.put(9, at).word(0xb940_0000 | 9 << 5 | 10).save(10);
}

/// Each thread adds to a value that only the lock protects.
#[test]
fn a_lock_has_one_owner_and_reaches_all() {
    for seed in 0..24 {
        let mut random = Random(seed);
        let (lock, value) = (SHARED, SHARED + 8);
        let mut program = Program::new();
        let skip = program.hole(B);
        let entry = thread(&mut program);
        let again = program.here();
        for _ in 0..4 {
            program.disturb(&mut random).lock(lock).put(21, value).load_word(22, 21);
            program.disturb(&mut random).add(22, 22, 1).store_word(22, 21).unlock(lock);
        }
        program.rounds(again, 25);
        program.fill(skip);
        program.start_all(&mut random, |_| entry, 16);
        save_shared(&mut program, value);
        save_shared(&mut program, lock);
        assert_eq!(ends(&mut program, &format!("seed {seed}")), [1600, 0]);
    }
}

/// Some threads put into a store with four places, and others take out, with two condition variables. Every second wait has
/// a time limit.
#[test]
fn a_condition_variable_loses_no_wake_up() {
    for seed in 0..24 {
        let mut random = Random(seed + 100);
        let (lock, filled) = (SHARED, SHARED + 4);
        let (room, stock) = (SHARED + 8, SHARED + 12);
        let sums = [SHARED + 16, SHARED + 20];
        let mut program = Program::new();
        let skip = program.hole(B);
        let entries = [(room, stock, 4u64, 1u32), (stock, room, 0, u32::MAX)].map(
            |(wait_on, signal, full, step)| {
                let entry = thread(&mut program);
                let again = program.here();
                for n in 0..2 {
                    program.disturb(&mut random).lock(lock);
                    let look = program.here();
                    program.put(21, filled).load_word(22, 21).put(23, full).compare(22, 23);
                    let go = program.hole(NOT_EQUAL);
                    let time = if n == 0 { u64::MAX } else { random.below(200_000) };
                    program.arguments(&[lock, wait_on]).copy(2, TAG).put(3, time).svc(0x1c);
                    // Without the lock when the time was over: it has to be taken again.
                    let has_it = program.hole(if_zero(0));
                    program.lock(lock);
                    program.fill(has_it);
                    program.branch(B, look);
                    program.fill(go);
                    program.put(23, step.into()).word(0x0b17_02d6).store_word(22, 21);
                    program.unlock(lock).ask(0x1d, &[signal, 1]);
                    program.add_shared(sums[usize::from(step != 1)], 1);
                }
                program.rounds(again, 40);
                entry
            },
        );
        program.fill(skip);
        // As many put in as take out.
        program.start_all(&mut random, |number| entries[(number % 2) as usize], 12);
        for at in [filled, sums[0], sums[1], lock] {
            save_shared(&mut program, at);
        }
        assert_eq!(ends(&mut program, &format!("seed {seed}")), [0, 480, 480, 0]);
    }
}

/// All threads meet in each round. The last one lets the others go on.
#[test]
fn an_address_loses_no_wake_up() {
    for seed in 0..24 {
        let mut random = Random(seed + 200);
        let (round, here) = (SHARED, SHARED + 4);
        let mut program = Program::new();
        let skip = program.hole(B);
        let entry = thread(&mut program);
        let again = program.here();
        program.disturb(&mut random).put(21, round).load_word(22, 21).add_shared(here, 1);
        program.put(9, 14).compare(10, 9);
        let last = program.hole(EQUAL);
        let wait = program.here();
        // WaitIfEqual, until the round is another one.
        let time = if seed % 3 == 0 { 50_000 } else { u64::MAX };
        program.arguments(&[round, 2]).copy(2, 22).put(3, time).svc(0x34);
        program.load_word(10, 21).compare(10, 22).branch(EQUAL, wait);
        let done = program.hole(B);
        program.fill(last);
        program.disturb(&mut random).put(9, here).store_word(31, 9);
        program.arguments(&[round, 1]).copy(2, 22).put(3, 0).svc(0x35);
        let good = program.hole(if_zero(0));
        program.ask(0x26, &[0, 0, 0]);
        program.fill(good);
        program.fill(done);
        program.rounds(again, 40);
        program.fill(skip);
        program.start_all(&mut random, |_| entry, 14);
        save_shared(&mut program, round);
        assert_eq!(ends(&mut program, &format!("seed {seed}")), [40]);
    }
}

/// Three rings of three threads, each with one signal that goes round: each thread waits for its event and signals the next
/// one's. An event has no count, so two signals in a ring could become one.
#[test]
fn an_event_loses_no_wake_up() {
    const THREADS: u64 = 9;
    let (signals, waits) = (SHARED + 0x80, SHARED + 0x100);
    for seed in 0..24 {
        let mut random = Random(seed + 300);
        let mut program = Program::new();
        let skip = program.hole(B);
        let entry = thread(&mut program);
        // The addresses of its own handle to wait with and the next one's to signal with.
        program.put(21, waits).word(0x8b13_0ab5).add(23, 19, 3).put(9, THREADS).compare(23, 9);
        let inside = program.hole(LESS);
        program.subtract(23, 23, THREADS as u32);
        program.fill(inside);
        program.put(22, signals).word(0x8b17_0ad6);
        let again = program.here();
        let wait = program.here();
        let time = if seed % 2 == 0 { u64::MAX } else { random.below(100_000) };
        program.put(0, 0).copy(1, 21).put(2, 1).put(3, time).svc(0x18);
        program.branch(if_not_zero(0), wait);
        program.load_word(0, 21).svc(0x17).disturb(&mut random).add_shared(SHARED, 1);
        program.load_word(0, 22).svc(0x11);
        program.rounds(again, 60);
        program.fill(skip);
        for n in 0..THREADS {
            program.svc(0x45).put(9, signals + n * 4).store_word(1, 9);
            program.put(9, waits + n * 4).store_word(2, 9);
        }
        for n in 0..3 {
            program.put(9, signals + n * 4).load_word(0, 9).svc(0x11);
        }
        program.start_all(&mut random, |_| entry, THREADS);
        save_shared(&mut program, SHARED);
        assert_eq!(ends(&mut program, &format!("seed {seed}")), [THREADS * 60]);
    }
}

#[test]
fn waits_say_why_they_end() {
    let kernel = |description: u32| u64::from(ResultCode::new(1, description).0);
    let mut program = Program::new();
    program.svc(0x45).copy(20, 1).copy(21, 2).put(9, SHARED).store_word(21, 9);
    let wait = |program: &mut Program, count: u64, time: u64| {
        program.ask(0x18, &[0, SHARED, count, time]).save(0);
    };
    wait(&mut program, 1, 0);
    wait(&mut program, 1, 100_000);
    wait(&mut program, 65, 0);
    program.copy(0, 21).svc(0x17).save(0);
    // The end that waits cannot signal.
    program.copy(0, 21).svc(0x11).save(0);
    program.copy(0, 20).svc(0x11).save(0);
    wait(&mut program, 1, 0);
    program.save(1).copy(0, 21).svc(0x17).save(0);
    program.ask(0x19, &[0xffff_8000]).save(0);
    wait(&mut program, 1, u64::MAX);
    wait(&mut program, 1, 0);
    // A handle that is closed.
    program.copy(0, 21).svc(0x16);
    wait(&mut program, 1, 0);
    let got: [u64; 13] = results(&mut program);
    let (timed_out, cancelled) = (kernel(117), kernel(118));
    assert_eq!(got[..5], [timed_out, timed_out, kernel(119), kernel(125), kernel(114)]);
    assert_eq!(got[5..10], [0, 0, 0, 0, 0]);
    assert_eq!(got[10..], [cancelled, timed_out, kernel(114)]);
}

#[test]
fn an_address_is_changed_as_asked() {
    let kernel = |description: u32| u64::from(ResultCode::new(1, description).0);
    let mut program = Program::new();
    let wait = |program: &mut Program, kind: u64, value: u64| {
        program.ask(0x34, &[SHARED, kind, value, 0]).save(0);
        save_shared(program, SHARED);
    };
    let signal = |program: &mut Program, kind: u64, value: u64, count: u64| {
        program.ask(0x35, &[SHARED, kind, value, count]).save(0);
        save_shared(program, SHARED);
    };
    program.put(9, SHARED).put(10, 5).store_word(10, 9);
    wait(&mut program, 0, 5);
    wait(&mut program, 0, 6);
    wait(&mut program, 1, 5);
    wait(&mut program, 1, 6);
    wait(&mut program, 2, 4);
    wait(&mut program, 3, 4);
    wait(&mut program, 4, 4);
    signal(&mut program, 1, 9, 0);
    signal(&mut program, 1, 4, 0);
    // Nobody waits.
    signal(&mut program, 2, 5, 1);
    let got: [u64; 20] = results(&mut program);
    let (no, over) = (kernel(125), kernel(117));
    assert_eq!(got[..8], [no, 5, over, 5, no, 5, over, 4]);
    assert_eq!(got[8..14], [over, 4, over, 4, kernel(120), 4]);
    assert_eq!(got[14..], [no, 4, 0, 5, 0, 6]);
}

/// A thread with a low priority has the lock that an urgent one wants, and runs before one between them meanwhile.
#[test]
fn an_owner_is_as_urgent_as_those_that_wait() {
    let (lock, order) = (SHARED, SHARED + 0x20);
    let mut program = Program::new();
    let skip = program.hole(B);
    let note = |program: &mut Program, number: u64| {
        program.put(9, order).load(10, 9).put(13, number).store(13, 10);
        program.add(10, 10, 8).store(10, 9);
    };
    let priority = |program: &mut Program| {
        program.ask(0xc, &[0, 0xffff_8000]).put(9, order).load(10, 9).store(1, 10);
        program.add(10, 10, 8).store(10, 9);
    };
    let owner = thread(&mut program);
    program.lock(lock).ask(0xb, &[20_000_000]);
    // The two others are there now: the urgent one waits, and the one between could run.
    priority(&mut program);
    program.unlock(lock);
    priority(&mut program);
    program.svc(0xa);
    let urgent = thread(&mut program);
    program.ask(0xb, &[5_000_000]).lock(lock);
    note(&mut program, 1);
    program.unlock(lock).svc(0xa);
    let between = thread(&mut program);
    program.ask(0xb, &[20_500_000]);
    note(&mut program, 2);
    program.svc(0xa);
    program.fill(skip);
    program.put(9, order).put(10, RESULTS).store(10, 9).ask(0xd, &[0xffff_8000, 28]);
    for (number, entry, priority) in [(0u64, owner, 50), (1, urgent, 30), (2, between, 40)] {
        program.ask(8, &[0, entry, number, 0, priority, 3]);
        program.put(9, HANDLES + number * 4).store_word(1, 9).copy(0, 1).svc(9);
    }
    for number in 0..3 {
        program.ask(0x18, &[0, HANDLES + number * 4, 1, u64::MAX]);
    }
    let got: [u64; 4] = ends(&mut program, "priorities");
    assert_eq!(got[..2], [30, 1]);
    assert!(got[2..] == [2, 50] || got[2..] == [50, 2], "{got:?}");
}

/// A thread that asked not to be interrupted keeps its core from a more urgent one, until it says that it is done.
#[test]
fn a_thread_that_must_not_be_interrupted_keeps_its_core() {
    // STRH and LDRH of the count and the flag in the thread's storage, which X25 has.
    let (count, flag) = (0x7900_0000 | 0x80 << 10 | 25 << 5, 0x7940_0000 | 0x81 << 10 | 25 << 5);
    let mut program = Program::new();
    let skip = program.hole(B);
    let entry = program.here();
    program.ask(0xb, &[1_000_000]).put(9, SHARED).put(10, 1).store_word(10, 9).svc(0xa);
    program.fill(skip);
    program.word(0xd53b_d060 | 25).put(24, 1).word(count | 24);
    program.ask(8, &[0, entry, 0, 0, 30, 0]).copy(0, 1).svc(9);
    // Until the flag is there, or for too long.
    program.put(23, 50_000_000);
    let again = program.here();
    program.word(flag | 22);
    let seen = program.hole(if_not_zero(22));
    program.subtract(23, 23, 1).branch(0xb500_0000 | 23, again);
    program.fill(seen);
    program.save(22).put(23, 1_000_000);
    let again = program.here();
    program.subtract(23, 23, 1).branch(0xb500_0000 | 23, again);
    save_shared(&mut program, SHARED);
    program.word(count | 31).svc(0x36);
    save_shared(&mut program, SHARED);
    program.word(flag | 22).save(22);
    assert_eq!(ends(&mut program, "pinned"), [1, 0, 1, 0]);
}
