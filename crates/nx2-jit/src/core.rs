//! A core: runs generated code, and gives everything else to the interpreter.

use std::cell::Cell;
use std::sync::atomic::Ordering::{Relaxed, Release};
use std::sync::{Arc, LazyLock};

use nx2_cpu::{
    Cpu, Decoder, Exit, Halt, Interpreter, Op, ThreadContext, arithmetic, atomic_access, decode,
    patterns,
};
use nx2_mem::{AddressSpace, Version};
use nx2_types::{Clock, VAddr};

use crate::cache::{Cache, Table};
use crate::fault::{self, Running};
use crate::trace::{Trace, Usual};
use crate::translate::{
    ATOMIC, EXIT_ATOMIC, EXIT_BRK, EXIT_FAULT, EXIT_GO_ON, EXIT_LATE, EXIT_LINK, EXIT_OFTEN,
    EXIT_SOFT_FAULT, EXIT_SVC, LONGEST, can,
};
use crate::{Counts, check, translate};

/// No exception traps, and denormal numbers are kept.
const MXCSR: u64 = 0x1f80;

/// How many instructions generated code does before it comes back. Each can be a call that never returns, which takes 16 bytes
/// of the host's stack until then.
const AT_ONCE: u64 = 0x1_0000;

pub struct Core {
    pub space: AddressSpace,
    clock: Arc<dyn Clock>,
    pub cache: Arc<Cache>,
    table: Arc<Table>,
    pub interpreter: Interpreter,
    halt: Halt,
    decoder: Decoder,
    pub counts: Arc<Counts>,
    check: bool,
}

/// MXCSR for generated code. The modes 1 and 2 of rounding are the other way around in FPCR.
/// When flush-to-zero is set, FTZ (bit 15) and DAZ (bit 6) flush subnormal inputs and outputs
/// directly in hardware without trapping on denormal operands.
fn control(fpcr: u32) -> u64 {
    let rounding = [0, 2, 1, 3][(fpcr >> 22 & 3) as usize] << 13;
    let small = if fpcr >> 24 & 1 == 1 { 0x8040 } else { 0 };
    MXCSR | rounding | small
}

/// All operations, by their numbers.
static OPERATIONS: LazyLock<Vec<Op>> = LazyLock::new(|| {
    let mut all: Vec<Op> = patterns().map(|(op, ..)| op).collect();
    all.sort_by_key(|&op| op as usize);
    all.dedup();
    assert!(all.iter().enumerate().all(|(n, &op)| op as usize == n), "each has a pattern");
    all
});

/// An [`Outside`](crate::translate::Outside).
unsafe extern "C" fn outside(t: *mut ThreadContext, counts: *const Counts, op: usize, word: u32) {
    // SAFETY: generated code gives what it got from `run_code`, which has both while the code runs.
    let (t, counts) = unsafe { (&mut *t, &*counts) };
    counts.interpreted[op].fetch_add(1, Relaxed);
    assert!(arithmetic(t, OPERATIONS[op], word), "{:?} is no arithmetic", OPERATIONS[op]);
}

/// An [`Atomic`](crate::translate::Atomic).
unsafe extern "C" fn atomic(
    t: *mut ThreadContext,
    core: *const Core,
    word: u32,
    kind: usize,
) -> u32 {
    // SAFETY: generated code gives what it got from `run_code`, which has both while the code runs.
    let (t, core) = unsafe { (&mut *t, &*core) };
    core.counts.interpreted[ATOMIC[kind] as usize].fetch_add(1, Relaxed);
    atomic_access(&core.space, t, ATOMIC[kind], word).is_err().into()
}

/// A [`Ticks`](crate::translate::Ticks).
unsafe extern "C" fn ticks(core: *const Core) -> u64 {
    // SAFETY: generated code gets `core` from `run_code`, which keeps `self` alive while the code runs.
    unsafe { (*core).clock.ticks() }
}

/// How generated code came back.
pub enum Back {
    /// To go on at PC, and the link that can go there from now on.
    GoOn(Option<u32>),
    /// The block at PC has more instructions than may still be done.
    Late,
    /// The instruction at PC faulted. Nothing of it was done.
    Fault,
    Exit(Exit),
}

impl Core {
    pub fn new(
        space: AddressSpace,
        clock: Arc<dyn Clock>,
        cache: Arc<Cache>,
        counts: Arc<Counts>,
        check: bool,
    ) -> Self {
        fault::catch();
        let table = cache.table();
        table.arithmetic(outside, &counts);
        table.ticks(ticks, clock.fast_clock_addr());
        Self {
            interpreter: Interpreter::new(space.clone(), Arc::clone(&clock)),
            clock,
            table,
            space,
            cache,
            halt: Halt::default(),
            decoder: Decoder::new(),
            counts,
            check,
        }
    }

    pub fn halted(&self) -> bool {
        self.halt.take()
    }

    /// The core is in no generated code, and no link's number is of use any more.
    pub fn leave(&self) {
        self.table.leave();
    }

    pub fn word(&self, pc: u64) -> Option<u32> {
        let mut word = [0; 4];
        self.space.fetch(VAddr(pc), &mut word).ok()?;
        Some(u32::from_le_bytes(word))
    }

    /// The instructions of the block at `pc`. Without any, the first one is for the interpreter.
    pub fn trace(&self, pc: u64, usual: &Usual) -> Trace {
        // An exclusive store works only once, and counter reads advance in wall time between
        // the interpreter and generated code in checking mode.
        let once = |op, word| {
            matches!(op, Op::Ldxr | Op::Ldxp | Op::Stxr | Op::Stxp)
                || (op == Op::Mrs && translate::is_counter_mrs(word))
        };
        Trace::new(
            pc,
            |at| self.word(at),
            |at| self.space.fetch_ro_u64(VAddr(at)),
            |op, word| !(self.check && once(op, word)),
            self.check,
            usual,
        )
    }

    /// Runs from the block at PC on, which is there or can be made, and takes what it does from `budget`.
    pub fn run_code(&self, t: &mut ThreadContext, budget: &mut u64, link: Option<u32>) -> Back {
        self.table.atomic(atomic, self);
        let found = if link.is_none() { self.table.find(t.pc) } else { None };
        let running = Running {
            stack: self.table.stack(),
            code: self.cache.code(),
            back: self.cache.back,
            stopped: Cell::new(None),
        };
        fault::with(&running, || self.run_code_inner(t, budget, found, link, &running))
    }

    fn run_code_inner(
        &self,
        t: &mut ThreadContext,
        budget: &mut u64,
        found: Option<usize>,
        link: Option<u32>,
        running: &Running<'_>,
    ) -> Back {
        let pc = t.pc;
        let given = (*budget).min(AT_ONCE);
        self.table.budget().store(given, Relaxed);
        self.table.control().store(control(t.fpcr), Relaxed);
        let code = found.unwrap_or_else(|| {
            self.cache.block(&self.table, pc, link, |usual| self.trace(pc, usual))
        });
        // The physical memory base is that of `self.space`, which lives as long as `self`.
        let view = self.space.phys_base();
        running.stopped.set(None);
        // SAFETY: the code was just found or made, the core has been inside since, `fault::with`
        // registered `running` for this thread, and `new` installed the signal handler.
        let exit = unsafe { self.cache.enter(t, view, &self.table, code) };
        let stopped = running.stopped.take();
        *budget -= given - self.table.budget().load(Relaxed);
        // Invalid, division by zero, overflow, underflow and inexact, in the order of both. A denormal operand is not one of them.
        let flags = self.table.control().load(Relaxed) as u32;
        t.fpsr |= flags & 1 | flags >> 1 & 0x1e;
        let number = (exit >> 8) as u32;
        match exit & 0xff {
            // The core stays inside, so that the link's number keeps its meaning.
            EXIT_LINK => return Back::GoOn(Some(number)),
            EXIT_FAULT => {
                let stopped = stopped.expect("the handler has set it");
                let (place, pc, length) = self.cache.place(stopped.code);
                if place.exchanges {
                    // SAFETY: the code has it there, and the space, which has the versions, lives as long as `self`.
                    let version = unsafe { &*(stopped.rcx as *const Version) };
                    version.0.fetch_sub(1, Release);
                }
                place.restore(t, &stopped);
                t.pc = pc;
                let can_look =
                    |word| decode(word).is_some_and(|op| translate::operands(op, word).is_some());
                if stopped.small && !place.small && self.word(pc).is_some_and(can_look) {
                    self.cache.small(stopped.code, pc);
                }
                // The block has counted all of its instructions at its start.
                *budget += length as u64 - u64::from(place.index);
            }
            EXIT_ATOMIC => *budget += u64::from((number >> 8) - (number & 0xff)),
            _ => {}
        }
        self.table.leave();
        match exit & 0xff {
            EXIT_GO_ON => Back::GoOn(None),
            EXIT_SVC => Back::Exit(Exit::Svc(number as u16)),
            EXIT_BRK => Back::Exit(Exit::Breakpoint(number as u16)),
            EXIT_LATE => Back::Late,
            EXIT_OFTEN => {
                self.cache.often(t.pc);
                Back::GoOn(None)
            }
            EXIT_FAULT | EXIT_ATOMIC | EXIT_SOFT_FAULT => {
                self.counts.faults.fetch_add(1, Relaxed);
                let bucket =
                    if (exit & 0xff) == EXIT_SOFT_FAULT { (number as usize).min(4) } else { 0 };
                self.counts.soft_faults[bucket].fetch_add(1, Relaxed);
                Back::Fault
            }
            other => unreachable!("generated code does not return {other}"),
        }
    }

    /// Does one instruction with the interpreter.
    pub fn interpret(&mut self, t: &mut ThreadContext) -> Exit {
        let op = self.word(t.pc).and_then(|word| Some((self.decoder.decode(word)?, word)));
        if let Some((op, _)) = op {
            self.counts.interpreted[op as usize].fetch_add(1, Relaxed);
        }
        let exit = self.interpreter.run(t, 1);
        if let Some((Op::IcIvau, word)) = op {
            let at = t.x.get(word as usize & 31).copied().unwrap_or(0);
            self.cache.invalidate(at & !63, 64);
        }
        exit
    }

    fn run_blocks(&mut self, t: &mut ThreadContext, budget: &mut u64) -> Exit {
        self.table.atomic(atomic, self);
        let table = Arc::clone(&self.table);
        let running = Running {
            stack: table.stack(),
            code: self.cache.code(),
            back: self.cache.back,
            stopped: Cell::new(None),
        };
        fault::with(&running, || {
            let mut link = None;
            let all = *budget;
            while *budget > 0 && !self.halt.take() {
                // Fast path: if the target PC is already in this core's dispatch table and we are
                // not patching a pending link, skip `AddressSpace::fetch` + `Decoder::decode`.
                let found = if link.is_none() { self.table.find(t.pc) } else { None };
                let translated = found.is_some() || {
                    let word = self.word(t.pc);
                    word.is_some_and(|word| {
                        self.decoder.decode(word).is_some_and(|op| can(op, word))
                    })
                };
                let mut count = 1;
                if translated {
                    match self.run_code_inner(t, budget, found, link.take(), &running) {
                        Back::GoOn(next) => {
                            link = next;
                            continue;
                        }
                        Back::Exit(exit) => return exit,
                        Back::Late if *budget >= LONGEST as u64 => continue,
                        // Up to LONGEST-1 instructions early: the interpreter would take much longer.
                        Back::Late if *budget < all => break,
                        Back::Late => count = *budget,
                        // The interpreter tells the tracker, or gives the guest's fault.
                        Back::Fault => {}
                    }
                } else {
                    link = None;
                    self.table.leave();
                }
                for _ in 0..count {
                    *budget -= 1;
                    let exit = self.interpret(t);
                    if exit != Exit::Preempted {
                        return exit;
                    }
                }
            }
            Exit::Preempted
        })
    }
}

impl Cpu for Core {
    fn run(&mut self, t: &mut ThreadContext, budget: u64) -> Exit {
        let exit = if self.check {
            check::run(self, t, budget)
        } else {
            let mut left = budget;
            let exit = self.run_blocks(t, &mut left);
            self.counts.instructions.fetch_add(budget - left, Relaxed);
            exit
        };
        self.table.leave();
        exit
    }

    fn halt(&self) -> Halt {
        self.halt.clone()
    }

    fn invalidate(&mut self, start: VAddr, size: u64) {
        self.cache.invalidate(start.0, size);
    }
}

#[cfg(all(test, target_arch = "x86_64", target_os = "linux"))]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::Ordering;

    use nx2_cpu::{Exit, ThreadContext};
    use nx2_mem::{AddressSpace, Permission, PhysicalMemory};
    use nx2_types::{Clock, PAGE_SIZE, PAddr, VAddr};

    use crate::tsc::{self, FastClock};
    use crate::{Jit, Options};

    struct TestFastClock {
        fast: Box<FastClock>,
    }

    impl Clock for TestFastClock {
        fn ticks(&self) -> u64 {
            match self.fast.paused.load(Ordering::Acquire) {
                u64::MAX => tsc::fast_ticks()
                    .unwrap_or(0)
                    .saturating_sub(self.fast.sub_ticks.load(Ordering::Relaxed)),
                paused => paused,
            }
        }
        fn unix_seconds(&self) -> i64 {
            0
        }
        fn fast_clock_addr(&self) -> usize {
            std::ptr::from_ref(&*self.fast) as usize
        }
    }

    #[test]
    fn jit_cntpct_fast_clock_matches_running_and_paused_states() {
        let Some(((base_tsc, mult), start_ticks)) = tsc::params().zip(tsc::fast_ticks()) else {
            return;
        };
        let clock = Arc::new(TestFastClock {
            fast: Box::new(FastClock::new_paused(base_tsc, mult, start_ticks)),
        });
        let phys = PhysicalMemory::new(PAGE_SIZE * 2);
        let space = AddressSpace::new(phys.clone(), 39);
        let pc = VAddr(0x1_0000);
        space
            .map(pc, PAddr(0), PAGE_SIZE, Permission { read: true, write: false, execute: true })
            .unwrap();
        // MRS X0, CNTPCT_EL0; SVC #0
        phys.write(PAddr(0), 0xd53b_e020_u32);
        phys.write(PAddr(4), 0xd400_0001_u32);

        let jit = Jit::new(Options::default()).expect("x86-64 linux jit supported");
        let mut core = jit.core(&space, clock.clone());

        // Paused at 12345: fast path must fall back to Clock::ticks().
        clock.fast.paused.store(12_345, Ordering::Release);
        let mut ctx = ThreadContext { pc: pc.0, ..ThreadContext::default() };
        ctx.x[1] = 0x1122_3344_5566_7788;
        ctx.x[2] = 0x99aa_bbcc_ddee_ff00;
        assert_eq!(core.run(&mut ctx, 10), Exit::Svc(0));
        assert_eq!(ctx.x[0], 12_345);
        assert_eq!(ctx.x[1], 0x1122_3344_5566_7788);
        assert_eq!(ctx.x[2], 0x99aa_bbcc_ddee_ff00);

        // Running: inline RDTSC path must track Clock::ticks() monotonically.
        clock.fast.paused.store(u64::MAX, Ordering::Release);
        let before = clock.ticks();
        ctx.pc = pc.0;
        ctx.x[0] = 0;
        assert_eq!(core.run(&mut ctx, 10), Exit::Svc(0));
        let after = clock.ticks();
        assert!(
            ctx.x[0] >= before && ctx.x[0] <= after + 10_000,
            "inline rdtsc ticks {} outside [{before}, {after}]",
            ctx.x[0]
        );
        assert_eq!(ctx.x[1], 0x1122_3344_5566_7788);
        assert_eq!(ctx.x[2], 0x99aa_bbcc_ddee_ff00);
    }

    #[test]
    fn jit_cross_page_contiguous_avoids_faults_and_non_contiguous_falls_back() {
        struct ZeroClock;
        impl Clock for ZeroClock {
            fn ticks(&self) -> u64 {
                0
            }
            fn unix_seconds(&self) -> i64 {
                0
            }
        }

        let phys = PhysicalMemory::new(PAGE_SIZE * 6);
        let space = AddressSpace::new(phys.clone(), 39);
        let code_va = VAddr(0x1_0000);
        // Contiguous physical pages: va 0x2_0000..0x2_2000 -> pa 0x1000..0x3000.
        let contig_va = VAddr(0x2_0000);
        // Non-contiguous physical pages: va 0x3_0000 -> pa 0x4000, va 0x3_1000 -> pa 0x3000.
        let split_va = VAddr(0x3_0000);
        let rw = Permission { read: true, write: true, execute: false };
        space
            .map(
                code_va,
                PAddr(0),
                PAGE_SIZE,
                Permission { read: true, write: false, execute: true },
            )
            .unwrap();
        space.map(contig_va, PAddr(PAGE_SIZE), PAGE_SIZE * 2, rw).unwrap();
        space.map(split_va, PAddr(PAGE_SIZE * 4), PAGE_SIZE, rw).unwrap();
        space.map(VAddr(split_va.0 + PAGE_SIZE), PAddr(PAGE_SIZE * 3), PAGE_SIZE, rw).unwrap();

        // STP X1, X2, [X0]; LDP X3, X4, [X0]; SVC #0
        phys.write(PAddr(0), 0xa900_0801_u32);
        phys.write(PAddr(4), 0xa940_1003_u32);
        phys.write(PAddr(8), 0xd400_0001_u32);

        let jit = Jit::new(Options::default()).expect("x86-64 linux jit supported");
        let counts = jit.counts();
        let mut core = jit.core(&space, Arc::new(ZeroClock));

        // 1. Contiguous cross-4K-page STP + LDP at 0x2_0ff8 must incur ZERO soft faults.
        let mut ctx = ThreadContext { pc: code_va.0, ..ThreadContext::default() };
        ctx.x[0] = contig_va.0 + PAGE_SIZE - 8;
        ctx.x[1] = 0xdead_beef_cafe_babe;
        ctx.x[2] = 0x0123_4567_89ab_cdef;
        assert_eq!(core.run(&mut ctx, 20), Exit::Svc(0));
        assert_eq!(ctx.x[3], 0xdead_beef_cafe_babe);
        assert_eq!(ctx.x[4], 0x0123_4567_89ab_cdef);
        assert_eq!(counts.faults(), 0, "contiguous cross-page access should not fault");

        // 2. Non-contiguous cross-4K-page STP + LDP at 0x3_0ff8 must fall back cleanly.
        ctx.pc = code_va.0;
        ctx.x[0] = split_va.0 + PAGE_SIZE - 8;
        ctx.x[1] = 0x1111_2222_3333_4444;
        ctx.x[2] = 0x5555_6666_7777_8888;
        ctx.x[3] = 0;
        ctx.x[4] = 0;
        assert_eq!(core.run(&mut ctx, 20), Exit::Svc(0));
        assert_eq!(ctx.x[3], 0x1111_2222_3333_4444);
        assert_eq!(ctx.x[4], 0x5555_6666_7777_8888);
        assert_eq!(counts.faults(), 2, "non-contiguous cross-page STP + LDP must fault");
    }

    #[test]
    fn jit_coalesced_same_base_prologue_epilogue_and_partial_fault() {
        struct ZeroClock;
        impl Clock for ZeroClock {
            fn ticks(&self) -> u64 {
                0
            }
            fn unix_seconds(&self) -> i64 {
                0
            }
        }

        let phys = PhysicalMemory::new(PAGE_SIZE * 4);
        let space = AddressSpace::new(phys.clone(), 39);
        let code_va = VAddr(0x1_0000);
        let data_va = VAddr(0x2_0000);
        let rw = Permission { read: true, write: true, execute: false };
        space
            .map(
                code_va,
                PAddr(0),
                PAGE_SIZE,
                Permission { read: true, write: false, execute: true },
            )
            .unwrap();
        // Map only 1 page at data_va (0x2_1000 is unmapped).
        space.map(data_va, PAddr(PAGE_SIZE), PAGE_SIZE, rw).unwrap();

        // Block 1 (at 0x1_0000): pre-indexed STP prologue + arithmetic + reload + reverse LDP epilogue.
        //   STP X1, X2, [SP, #-32]!     (0xa9be_0bf1 -> wait: X1=1, X2=2, SP=31, imm7=-4 -> 0xa9be0be1)
        //   STP X3, X4, [SP, #16]       (0xa901_13e3)
        //   ADD X5, X1, X2              (0x8b02_0025) -- clobbers flags/intervening op
        //   LDR X6, [SP, #24]           (0xf940_0fe6) -- reload_rcx from WORD_SCRATCH
        //   LDP X7, X8, [SP, #16]       (0xa941_23e7)
        //   LDP X9, X10, [SP], #32      (0xa8c2_2be9)
        //   SVC #0                      (0xd400_0001)
        let prog1: [u32; 7] = [
            0xa9be_0be1,
            0xa901_13e3,
            0x8b02_0025,
            0xf940_0fe6,
            0xa941_23e7,
            0xa8c2_2be9,
            0xd400_0001,
        ];
        for (i, &w) in prog1.iter().enumerate() {
            phys.write(PAddr((i * 4) as u64), w);
        }

        // Block 2 (at 0x1_0100): STR X1, [X0, #0]; STR X2, [X0, #8]; SVC #0
        // When X0 = data_va + PAGE_SIZE - 8, first store succeeds and second faults at 0x1_0104.
        let prog2: [u32; 3] = [0xf900_0001, 0xf900_0402, 0xd400_0001];
        for (i, &w) in prog2.iter().enumerate() {
            phys.write(PAddr(0x100 + (i * 4) as u64), w);
        }

        let jit = Jit::new(Options::default()).expect("x86-64 linux jit supported");
        let mut core = jit.core(&space, Arc::new(ZeroClock));

        // Test Block 1: prologue/epilogue + interleaved ADD + reverse LDP.
        let mut ctx =
            ThreadContext { pc: code_va.0, sp: data_va.0 + 0x200, ..ThreadContext::default() };
        ctx.x[1] = 0x1111_2222_3333_4444;
        ctx.x[2] = 0x2222_3333_4444_5555;
        ctx.x[3] = 0x3333_4444_5555_6666;
        ctx.x[4] = 0x4444_5555_6666_7777;
        assert_eq!(core.run(&mut ctx, 40), Exit::Svc(0));
        assert_eq!(ctx.sp, data_va.0 + 0x200);
        assert_eq!(ctx.x[5], ctx.x[1] + ctx.x[2]);
        assert_eq!(ctx.x[6], ctx.x[4]);
        assert_eq!(ctx.x[7], ctx.x[3]);
        assert_eq!(ctx.x[8], ctx.x[4]);
        assert_eq!(ctx.x[9], ctx.x[1]);
        assert_eq!(ctx.x[10], ctx.x[2]);

        // Test Block 2: partial cross-page into unmapped page must commit STR #1 and fault at STR #2.
        let mut ctx2 = ThreadContext { pc: code_va.0 + 0x100, ..ThreadContext::default() };
        ctx2.x[0] = data_va.0 + PAGE_SIZE - 8;
        ctx2.x[1] = 0xaaaa_bbbb_cccc_dddd;
        ctx2.x[2] = 0x9999_8888_7777_6666;
        let exit = core.run(&mut ctx2, 20);
        assert!(matches!(exit, Exit::MemoryFault(_)), "expected data abort fault, got {exit:?}");
        assert_eq!(ctx2.pc, code_va.0 + 0x104, "fault must land precisely on second store");
        assert_eq!(
            phys.read::<u64>(PAddr(PAGE_SIZE + PAGE_SIZE - 8)),
            0xaaaa_bbbb_cccc_dddd,
            "first store must have committed before second store faulted"
        );
    }
}
