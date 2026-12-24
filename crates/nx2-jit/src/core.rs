//! A core: runs generated code, and gives everything else to the interpreter.

use std::cell::Cell;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Arc, LazyLock};

use nx2_cpu::{
    Cpu, Decoder, Exit, Halt, Interpreter, Op, ThreadContext, arithmetic, atomic_access, patterns,
};
use nx2_mem::AddressSpace;
use nx2_types::{Clock, VAddr};

use crate::cache::{Cache, Table};
use crate::fault::{self, Running};
use crate::translate::{
    ADDRESS_BITS, ATOMIC, EXIT_ATOMIC, EXIT_BRK, EXIT_FAULT, EXIT_GO_ON, EXIT_LATE, EXIT_LINK,
    EXIT_SVC, LONGEST, can, ends_a_block, supported,
};
use crate::{Counts, check};

/// No exception traps, and denormal numbers are kept.
const MXCSR: u64 = 0x1f80;

pub struct Core {
    pub space: AddressSpace,
    pub cache: Arc<Cache>,
    table: Arc<Table>,
    pub interpreter: Interpreter,
    halt: Halt,
    decoder: Decoder,
    pub counts: Arc<Counts>,
    check: bool,
}

/// The bits of MXCSR for the rounding of FPCR, whose modes 1 and 2 are the other way around.
fn rounding(fpcr: u32) -> u64 {
    [0, 2, 1, 3][(fpcr >> 22 & 3) as usize] << 13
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
    space: *const AddressSpace,
    word: u32,
    kind: usize,
) -> u32 {
    // SAFETY: generated code gives what it got from `run_code`, which has both while the code runs.
    let (t, space) = unsafe { (&mut *t, &*space) };
    atomic_access(space, t, ATOMIC[kind], word).is_err().into()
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
        Self {
            interpreter: Interpreter::new(space.clone(), clock),
            table: cache.table(),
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

    fn word(&self, pc: u64) -> Option<u32> {
        let mut word = [0; 4];
        self.space.fetch(VAddr(pc), &mut word).ok()?;
        Some(u32::from_le_bytes(word))
    }

    /// The instructions of the block at `pc`. Without any, the first one is for the interpreter.
    pub fn words(&self, pc: u64) -> Vec<u32> {
        let mut words = Vec::new();
        while words.len() < LONGEST {
            let Some(word) = self.word(pc.wrapping_add(4 * words.len() as u64)) else { break };
            let Some(op) = supported(word) else { break };
            // An exclusive store works only once, and the mode that checks does everything twice.
            if self.check && matches!(op, Op::Ldxr | Op::Ldxp | Op::Stxr | Op::Stxp) {
                break;
            }
            words.push(word);
            if ends_a_block(op) {
                break;
            }
        }
        words
    }

    /// Runs from the block at PC on, which is there or can be made, and takes what it does from `budget`.
    pub fn run_code(&self, t: &mut ThreadContext, budget: &mut u64, link: Option<u32>) -> Back {
        let pc = t.pc;
        // Generated code takes it for a signed number.
        let given = (*budget).min(i64::MAX as u64);
        self.table.budget().store(given, Relaxed);
        self.table.control().store(MXCSR | rounding(t.fpcr), Relaxed);
        self.table.arithmetic(outside, &self.counts);
        self.table.atomic(atomic, &self.space);
        let found = if link.is_none() { self.table.find(pc) } else { None };
        let code =
            found.unwrap_or_else(|| self.cache.block(&self.table, pc, link, || self.words(pc)));
        // The view is that of `self.space`, which lives as long as `self`.
        let view = self.space.host_view().wrapping_add(ADDRESS_BITS as usize);
        let running = Running {
            stack: self.table.stack(),
            code: self.cache.code(),
            back: self.cache.back,
            stopped: Cell::new(None),
        };
        let (exit, stopped) = fault::with(&running, || {
            // SAFETY: the code was just found or made, the core has been inside since, and `new` has put the handler there.
            unsafe { self.cache.enter(t, view, &self.table, code) }
        });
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
                let (place, block, words) = self.cache.place(stopped.code);
                place.restore(t, &stopped.pool, stopped.flags);
                t.pc = block + 4 * u64::from(place.index);
                // The block has counted all of its instructions at its start.
                *budget += words as u64 - u64::from(place.index);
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
            EXIT_FAULT | EXIT_ATOMIC => {
                self.counts.faults.fetch_add(1, Relaxed);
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
        let mut link = None;
        while *budget > 0 && !self.halt.take() {
            // What comes after a link or a lookup that found nothing can be for the interpreter.
            let word = self.word(t.pc);
            let translated =
                word.is_some_and(|word| self.decoder.decode(word).is_some_and(|op| can(op, word)));
            let mut count = 1;
            if translated {
                match self.run_code(t, budget, link.take()) {
                    Back::GoOn(next) => {
                        link = next;
                        continue;
                    }
                    Back::Exit(exit) => return exit,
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
