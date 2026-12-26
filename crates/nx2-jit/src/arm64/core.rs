//! Execution core for the ARM64-on-ARM64 passthrough JIT.

use std::cell::Cell;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Arc, PoisonError};

use nx2_cpu::{Cpu, Decoder, Exit, Halt, Interpreter, Op, ThreadContext, decode};
use nx2_mem::AddressSpace;
use nx2_types::{Clock, VAddr};

use super::cache::{Cache, Table};
use super::fault::{self, Running};
#[cfg(target_os = "macos")]
use super::translate::EXIT_MEM_MISS;
use super::translate::{
    EXIT_BRK, EXIT_FAULT, EXIT_GO_ON, EXIT_LATE, EXIT_LINK, EXIT_SVC, LONGEST, Trace, bit, bits,
    can, sign_extend, structure_size,
};
use crate::Counts;

/// Maximum instructions executed per entry into generated code (bounds invalidation latency).
const AT_ONCE: u64 = 0x1_0000;

/// Architectural FPSR bits (`QC` + exception sticky flags).
const FPSR_BITS: u32 = 0x0800_009f;

/// Number of retries in checking mode when concurrent memory writes race.
const CHECK_TRIES: usize = 5;

pub struct Core {
    space: AddressSpace,
    cache: Arc<Cache>,
    table: Arc<Table>,
    interpreter: Interpreter,
    halt: Halt,
    decoder: Decoder,
    counts: Arc<Counts>,
    check: bool,
}

enum Back {
    GoOn(Option<u32>),
    Late,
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

    fn word(&self, pc: u64) -> Option<u32> {
        let mut bytes = [0; 4];
        self.space.fetch(VAddr(pc), &mut bytes).ok()?;
        Some(u32::from_le_bytes(bytes))
    }

    fn build_trace(&self, pc: u64) -> Trace {
        Trace::build(pc, |at| self.word(at), self.cache.features())
    }

    fn run_code(&self, t: &mut ThreadContext, budget: &mut u64, link: Option<u32>) -> Back {
        let pc = t.pc;
        let given = (*budget).min(AT_ONCE);
        let found = if link.is_none() { self.table.find(pc) } else { None };
        let code = found
            .unwrap_or_else(|| self.cache.block(&self.table, pc, link, || self.build_trace(pc)));
        #[cfg(target_os = "macos")]
        let view = {
            self.table.fast_table().store(self.space.fast_table() as u64, Relaxed);
            self.space.phys_base()
        };
        #[cfg(not(target_os = "macos"))]
        let view = self.space.host_view();
        let running = Running {
            host_sp: self.table.host_sp(),
            host_fp: self.table.host_fp(),
            code: self.cache.code_range(),
            exit: self.cache.exit,
            stopped: Cell::new(None),
        };
        let (exit, stopped) = fault::with(&running, || {
            // SAFETY: `code` is in `self.cache`, `self.table.inside` is held, `view` lives as long
            // as `self.space`, and `fault::catch()` + `fault::with()` are active.
            unsafe { self.cache.enter(t, view, &self.table, given, code) }
        });
        t.fpsr &= FPSR_BITS;
        let remaining = self.table.budget().load(Relaxed);
        *budget -= given.saturating_sub(remaining);

        let payload = (exit >> 8) as u32;
        match exit & 0xff {
            EXIT_LINK => return Back::GoOn(Some(payload)),
            EXIT_FAULT => {
                let stopped = stopped.expect("fault handler recorded stopped PC");
                let (guest_pc, step_index, length) = self.cache.place(stopped.code);
                t.pc = guest_pc;
                // Block prologue subtracted `length`; only `step_index` instructions completed.
                *budget += (length - usize::from(step_index)) as u64;
            }
            #[cfg(target_os = "macos")]
            EXIT_MEM_MISS => {
                let step_index = (payload & 0xff) as usize;
                let length = ((payload >> 8) & 0xff) as usize;
                *budget += (length - step_index) as u64;
            }
            _ => {}
        }
        self.table.leave();
        match exit & 0xff {
            EXIT_GO_ON => Back::GoOn(None),
            EXIT_SVC => Back::Exit(Exit::Svc(payload as u16)),
            EXIT_BRK => Back::Exit(Exit::Breakpoint(payload as u16)),
            EXIT_LATE => Back::Late,
            EXIT_FAULT => {
                self.counts.faults.fetch_add(1, Relaxed);
                Back::Fault
            }
            #[cfg(target_os = "macos")]
            EXIT_MEM_MISS => {
                self.counts.faults.fetch_add(1, Relaxed);
                Back::Fault
            }
            other => unreachable!("ARM64 JIT returned unexpected exit code {other}"),
        }
    }

    fn interpret(&mut self, t: &mut ThreadContext) -> Exit {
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
        let all = *budget;
        let features = self.cache.features();
        while *budget > 0 && !self.halt.take() {
            let word = self.word(t.pc);
            let translated =
                word.is_some_and(|w| self.decoder.decode(w).is_some_and(|op| can(op, w, features)));
            let mut count = 1;
            if translated {
                match self.run_code(t, budget, link.take()) {
                    Back::GoOn(next) => {
                        link = next;
                        continue;
                    }
                    Back::Exit(exit) => return exit,
                    Back::Late if *budget >= LONGEST as u64 => continue,
                    Back::Late if *budget < all => break,
                    Back::Late => count = *budget,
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

    fn run_checked(&mut self, t: &mut ThreadContext, mut budget: u64) -> Exit {
        let cache = Arc::clone(&self.cache);
        while budget > 0 && !self.halt.take() {
            let _turn = cache.turn.lock().unwrap_or_else(PoisonError::into_inner);
            let trace = self.build_trace(t.pc);
            let (exit, done) = if trace.steps.is_empty() || trace.steps.len() as u64 > budget {
                (self.interpret(t), 1)
            } else {
                self.check_block(t, &trace)
            };
            budget -= done;
            if exit != Exit::Preempted {
                return exit;
            }
        }
        Exit::Preempted
    }

    fn check_block(&mut self, t: &mut ThreadContext, trace: &Trace) -> (Exit, u64) {
        let mut wrong = Vec::new();
        for _ in 0..CHECK_TRIES {
            let expected = self.interpret_trace(t, trace);
            let mut now = t.clone();
            let (exit, done) = self.run_generated_exact(&mut now, expected.done);
            wrong = self.compare_state(&expected, exit, &now, done);
            if wrong.is_empty() {
                self.counts.checked.fetch_add(1, Relaxed);
                *t = expected.context;
                return (expected.exit, expected.done);
            }
            self.revert_stores(&expected.stores);
        }
        let names: Vec<_> = trace.steps.iter().map(|s| s.op).collect();
        panic!("ARM64 JIT block at {:#x} differs in {}: {names:?}", t.pc, wrong.join(", "));
    }

    fn run_generated_exact(&mut self, t: &mut ThreadContext, wanted: u64) -> (Option<Exit>, u64) {
        let mut done = 0;
        while done < wanted {
            let given = wanted - done;
            let mut left = given;
            let back = self.run_code(t, &mut left, None);
            self.table.leave();
            done += given - left;
            match back {
                Back::GoOn(_) => {}
                Back::Exit(exit) => return (Some(exit), done),
                Back::Late => {
                    while done < wanted {
                        done += 1;
                        let exit = self.interpreter.run(t, 1);
                        if exit != Exit::Preempted {
                            return (Some(exit), done);
                        }
                    }
                }
                Back::Fault => {
                    done += 1;
                    let exit = self.interpreter.run(t, 1);
                    if exit != Exit::Preempted {
                        return (Some(exit), done);
                    }
                }
            }
        }
        (Some(Exit::Preempted), done)
    }

    fn interpret_trace(&mut self, t: &ThreadContext, trace: &Trace) -> Expected {
        let (mut ctx, mut exit, mut done) = (t.clone(), Exit::Preempted, 0);
        let mut stores = Vec::new();
        for step in &trace.steps {
            if ctx.pc != step.pc {
                break;
            }
            if let Some((at, size)) = stored_range(&ctx, step.word) {
                let mut before = vec![0; size];
                if self.space.copy_out(VAddr(at), &mut before).is_ok() {
                    stores.push(Store { at: VAddr(at), before, after: vec![0; size] });
                }
            }
            done += 1;
            exit = self.interpreter.run(&mut ctx, 1);
            if exit != Exit::Preempted {
                break;
            }
        }
        for store in &mut stores {
            self.space.copy_out(store.at, &mut store.after).expect("store target readable");
        }
        self.revert_stores(&stores);
        Expected { context: ctx, exit, done, stores }
    }

    fn revert_stores(&self, stores: &[Store]) {
        for store in stores.iter().rev() {
            let _ = self.space.copy_in(store.at, &store.before);
        }
    }

    fn compare_state(
        &self,
        expected: &Expected,
        exit: Option<Exit>,
        now: &ThreadContext,
        done: u64,
    ) -> Vec<&'static str> {
        let mem_ok = expected.stores.iter().all(|store| {
            let mut cur = vec![0; store.after.len()];
            self.space.copy_out(store.at, &mut cur).is_ok() && cur == store.after
        });
        let exp = &expected.context;
        [
            ("the exit", exit == Some(expected.exit)),
            ("the count", done == expected.done),
            ("PC", now.pc == exp.pc),
            ("X", now.x == exp.x),
            ("SP", now.sp == exp.sp),
            ("NZCV", now.nzcv == exp.nzcv),
            ("V", now.v == exp.v),
            ("FPSR", now.fpsr == exp.fpsr),
            ("memory", mem_ok),
        ]
        .into_iter()
        .filter_map(|(what, same)| (!same).then_some(what))
        .collect()
    }
}

struct Store {
    at: VAddr,
    before: Vec<u8>,
    after: Vec<u8>,
}

struct Expected {
    context: ThreadContext,
    exit: Exit,
    done: u64,
    stores: Vec<Store>,
}

impl Cpu for Core {
    fn run(&mut self, t: &mut ThreadContext, budget: u64) -> Exit {
        let exit = if self.check {
            self.run_checked(t, budget)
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

fn stored_range(t: &ThreadContext, word: u32) -> Option<(u64, usize)> {
    let x = |n: u32| t.x.get(n as usize).copied();
    let base = x(bits(word, 5, 5)).unwrap_or(t.sp);
    let op = decode(word)?;
    let vector = matches!(
        op,
        Op::LdStSimdIndexed | Op::LdStSimdReg | Op::LdStSimdUnscaled | Op::LdStSimdUnsigned
    );
    let scale = bits(word, 30, 2) | if vector { bits(word, 23, 1) << 2 } else { 0 };
    let single = 1_u64 << scale;
    let load = bit(word, 22) || !vector && bit(word, 23);
    let (offset, size) = match op {
        Op::LdStUnsigned | Op::LdStSimdUnsigned if !load => {
            (u64::from(bits(word, 10, 12)) * single, single)
        }
        Op::LdStUnscaled | Op::LdStSimdUnscaled if !load => {
            (sign_extend(bits(word, 12, 9), 9) as u64, single)
        }
        Op::LdStIndexed | Op::LdStSimdIndexed if !load => {
            let change = sign_extend(bits(word, 12, 9), 9) as u64;
            (if bit(word, 11) { change } else { 0 }, single)
        }
        Op::LdStReg | Op::LdStSimdReg if !load => {
            let index = x(bits(word, 16, 5)).unwrap_or(0);
            let index = match bits(word, 13, 3) {
                2 => index & 0xffff_ffff,
                6 => index as i32 as u64,
                _ => index,
            };
            (index << if bit(word, 12) { scale } else { 0 }, single)
        }
        Op::Pair if !bit(word, 22) => {
            let size = if bits(word, 30, 2) == 2 { 8 } else { 4 };
            let offset = (sign_extend(bits(word, 15, 7), 7) * size) as u64;
            (if bits(word, 23, 2) == 1 { 0 } else { offset }, 2 * size as u64)
        }
        Op::PairSimd if !bit(word, 22) => {
            let size = 4 << bits(word, 30, 2);
            let offset = (sign_extend(bits(word, 15, 7), 7) * size) as u64;
            (if bits(word, 23, 2) == 1 { 0 } else { offset }, 2 * size as u64)
        }
        Op::Structures | Op::StructureElement if !bit(word, 22) => {
            (0, u64::from(structure_size(op, word)))
        }
        Op::Stlr => (0, single),
        _ => return None,
    };
    Some((base.wrapping_add(offset), size as usize))
}
