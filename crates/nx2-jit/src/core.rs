//! A core: runs generated code, and gives everything else to the interpreter.

use std::cell::Cell;
use std::sync::Arc;
use std::sync::atomic::Ordering::Relaxed;

use nx2_cpu::{Cpu, Exit, Halt, Interpreter, Op, ThreadContext, decode};
use nx2_mem::AddressSpace;
use nx2_types::{Clock, VAddr};

use crate::cache::{Cache, Table};
use crate::fault::{self, Running};
use crate::translate::{
    ADDRESS_BITS, EXIT_BRK, EXIT_FAULT, EXIT_GO_ON, EXIT_LATE, EXIT_LINK, EXIT_SVC, LONGEST,
    REG_BUDGET, REG_NZCV, REG_PC, REG_SP, REG_TPIDR, Registers, ends_a_block, supported,
};
use crate::{Counts, check};

pub struct Core {
    pub space: AddressSpace,
    pub cache: Arc<Cache>,
    table: Arc<Table>,
    pub interpreter: Interpreter,
    halt: Halt,
    pub counts: Arc<Counts>,
    check: bool,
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
            words.push(word);
            if ends_a_block(op) {
                break;
            }
        }
        words
    }

    /// Runs from the block at PC on, which is there or can be made.
    pub fn run_code(&self, registers: &mut Registers, link: Option<u32>) -> Back {
        let pc = registers[REG_PC];
        let found = if link.is_none() { self.table.find(pc) } else { None };
        let code =
            found.unwrap_or_else(|| self.cache.block(&self.table, pc, link, || self.words(pc)));
        // The view is that of `self.space`, which lives as long as `self`.
        let view = self.space.host_view().wrapping_add(ADDRESS_BITS as usize);
        let running = Running {
            registers: &raw const *registers,
            code: self.cache.code(),
            back: self.cache.back,
            stopped: Cell::new(None),
        };
        let (exit, stopped) = fault::with(&running, || {
            // SAFETY: the code was just found or made, the core has been inside since, and `new` has put the handler there.
            unsafe { self.cache.enter(registers, view, &self.table, code) }
        });
        let number = (exit >> 8) as u32;
        match exit & 0xff {
            // The core stays inside, so that the link's number keeps its meaning.
            EXIT_LINK => return Back::GoOn(Some(number)),
            EXIT_FAULT => {
                let stopped = stopped.expect("the handler has set it");
                let (place, block, words) = self.cache.place(stopped.code);
                place.restore(registers, &stopped.pool, stopped.flags);
                registers[REG_PC] = block + 4 * u64::from(place.index);
                // The block has counted all of its instructions at its start.
                registers[REG_BUDGET] += words as u64 - u64::from(place.index);
            }
            _ => {}
        }
        self.table.leave();
        match exit & 0xff {
            EXIT_GO_ON => Back::GoOn(None),
            EXIT_SVC => Back::Exit(Exit::Svc(number as u16)),
            EXIT_BRK => Back::Exit(Exit::Breakpoint(number as u16)),
            EXIT_LATE => Back::Late,
            EXIT_FAULT => {
                self.counts.faults.fetch_add(1, Relaxed);
                Back::Fault
            }
            other => unreachable!("generated code does not return {other}"),
        }
    }

    /// Does one instruction with the interpreter.
    pub fn interpret(&mut self, t: &mut ThreadContext) -> Exit {
        let op = self.word(t.pc).and_then(|word| Some((decode(word)?, word)));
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

    fn run_blocks(&mut self, t: &mut ThreadContext, mut budget: u64) -> Exit {
        let mut registers = registers_of(t);
        let mut link = None;
        while budget > 0 && !self.halt.take() {
            // What comes after a link or a lookup that found nothing can be for the interpreter.
            let translated =
                self.word(registers[REG_PC]).is_some_and(|word| supported(word).is_some());
            let mut count = 1;
            if translated {
                // Generated code takes it for a signed number.
                let given = budget.min(i64::MAX as u64);
                registers[REG_BUDGET] = given;
                let back = self.run_code(&mut registers, link.take());
                budget -= given - registers[REG_BUDGET];
                match back {
                    Back::GoOn(next) => {
                        link = next;
                        continue;
                    }
                    Back::Exit(exit) => {
                        into_context(&registers, t);
                        return exit;
                    }
                    Back::Late => count = registers[REG_BUDGET],
                    // The interpreter tells the tracker, or gives the guest's fault.
                    Back::Fault => {}
                }
            } else {
                link = None;
                self.table.leave();
            }
            into_context(&registers, t);
            for _ in 0..count {
                budget -= 1;
                let exit = self.interpret(t);
                if exit != Exit::Preempted {
                    return exit;
                }
            }
            registers = registers_of(t);
        }
        into_context(&registers, t);
        Exit::Preempted
    }
}

impl Cpu for Core {
    fn run(&mut self, t: &mut ThreadContext, budget: u64) -> Exit {
        let exit =
            if self.check { check::run(self, t, budget) } else { self.run_blocks(t, budget) };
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

pub fn registers_of(t: &ThreadContext) -> Registers {
    let mut registers = [0; 38];
    registers[..31].copy_from_slice(&t.x);
    registers[REG_SP] = t.sp;
    registers[REG_PC] = t.pc;
    registers[REG_NZCV] = t.nzcv.into();
    registers[REG_TPIDR] = t.tpidr_el0;
    registers[REG_TPIDR + 1] = t.tpidrro_el0;
    registers
}

pub fn into_context(registers: &Registers, t: &mut ThreadContext) {
    t.x.copy_from_slice(&registers[..31]);
    (t.sp, t.pc, t.nzcv) = (registers[REG_SP], registers[REG_PC], registers[REG_NZCV] as u32);
}
