//! Which instructions go into one block: those that follow each other when the program runs, across jumps.

use std::collections::{BTreeMap, BTreeSet};

use nx2_cpu::{Op, decode};

use crate::translate::{LONGEST, bit, bits, can_fault, sign_extend, supported};

/// Conditional jumps in one block. Behind many of them it is seldom reached.
pub const JUMPS: usize = 8;
/// How far a jump's target is looked at for whether it needs the flags.
const AHEAD: usize = 8;

/// What earlier runs have shown.
#[derive(Default)]
pub struct Usual {
    /// Which way conditional jumps mostly go, by their addresses: whether they are taken.
    pub taken: BTreeMap<u64, bool>,
    /// The instructions that had small operands which are to be zero.
    pub small: BTreeSet<u64>,
}

#[derive(Clone, Copy)]
pub struct Step {
    pub pc: u64,
    pub word: u32,
    pub op: Op,
    /// Whether the guest's flags are needed where a conditional jump leaves the block.
    pub flags: bool,
    /// The block goes on where the conditional jump goes, and is left when it is not taken.
    pub follows: bool,
    /// See [`Usual::small`].
    pub small: bool,
}

/// The instructions of a block.
#[derive(Clone, Default)]
pub struct Trace {
    pub steps: Vec<Step>,
    /// Whether the guest's flags are needed behind it.
    pub flags: bool,
    /// The code that it depends on: addresses, and bytes.
    pub parts: Vec<(u64, u64)>,
    /// It has a conditional jump of which nobody knows yet which way it mostly goes.
    pub unknown: bool,
    /// The flags are always needed.
    pub exact: bool,
}

/// Where a jump goes whose target is in its word, and whether it has a condition.
pub fn jump(step: &Step) -> Option<(u64, bool)> {
    let word = step.word;
    let to = |field, size| step.pc.wrapping_add_signed(sign_extend(field, size) << 2);
    match step.op {
        Op::B => Some((to(bits(word, 0, 26), 26), false)),
        Op::BCond => Some((to(bits(word, 5, 19), 19), bits(word, 0, 4) < 14)),
        Op::Cbz => Some((to(bits(word, 5, 19), 19), true)),
        Op::Tbz => Some((to(bits(word, 5, 14), 14), true)),
        _ => None,
    }
}

/// Whether an instruction can write X30, by all fields that name a register.
fn may_write_link(word: u32) -> bool {
    [0, 5, 10, 16].into_iter().any(|field| bits(word, field, 5) >= 29)
}

pub fn reads_flags(op: Op) -> bool {
    matches!(op, Op::AdcSbc | Op::BCond | Op::CondCmp | Op::CondSel | Op::Fccmp | Op::Fcsel)
}

pub fn writes_flags(op: Op, word: u32) -> bool {
    match op {
        Op::AdcSbc | Op::AddSubImm | Op::AddSubShift | Op::AddSubExt => bit(word, 29),
        Op::LogicImm | Op::LogicShift => bits(word, 29, 2) == 3,
        _ => matches!(op, Op::CondCmp | Op::Fccmp | Op::Fcmp),
    }
}

impl Trace {
    /// The block at `pc`, along the `usual` way. `word` reads the program, and `allowed` can leave an instruction out. With
    /// `exact`, the flags are always needed.
    pub fn new(
        pc: u64,
        word: impl Fn(u64) -> Option<u32>,
        allowed: impl Fn(Op, u32) -> bool,
        exact: bool,
        usual: &Usual,
    ) -> Self {
        let mut trace = Self { exact, ..Self::default() };
        let (mut at, mut jumps, mut link) = (pc, 0, None);
        while trace.steps.len() < LONGEST {
            let Some(word_here) = word(at) else { break };
            let Some(op) = supported(word_here).filter(|&op| allowed(op, word_here)) else {
                break;
            };
            let mut step = Step {
                pc: at,
                word: word_here,
                op,
                flags: true,
                follows: false,
                small: usual.small.contains(&at),
            };
            trace.depends(at, 4);
            let next = at.wrapping_add(4);
            let known = |target: u64| trace.steps.iter().any(|s| s.pc == target) || target == at;
            at = match (op, jump(&step)) {
                (_, Some((target, false))) => {
                    if op == Op::B && bit(word_here, 31) {
                        link = Some(next);
                    }
                    let end = known(target);
                    trace.steps.push(step);
                    if end {
                        at = target;
                        break;
                    }
                    target
                }
                (_, Some((target, true))) => {
                    let taken = usual.taken.get(&at).copied();
                    // One to the start of the block makes it a loop.
                    let again = target == pc && taken != Some(false);
                    step.follows = taken == Some(true) && !again;
                    let (way, out) = if step.follows { (target, next) } else { (next, target) };
                    let end = step.follows && known(way);
                    trace.unknown |= taken.is_none() && !again;
                    step.flags = exact || trace.needs_flags(out, &word);
                    trace.steps.push(step);
                    jumps += 1;
                    // One back is mostly taken, and what is behind it seldom reached.
                    if again || end || jumps == JUMPS || taken.is_none() && target <= at {
                        at = way;
                        break;
                    }
                    way
                }
                // RET to a call in this block.
                (Op::BranchReg, _) if bits(word_here, 21, 2) == 2 && link.is_some() => {
                    let returns = !bit(word_here, 11) && bits(word_here, 5, 5) == 30;
                    trace.steps.push(step);
                    let Some(target) = link.take().filter(|_| returns) else {
                        trace.flags = true;
                        return trace;
                    };
                    target
                }
                (Op::BranchReg | Op::Svc | Op::Brk, _) => {
                    trace.steps.push(step);
                    trace.flags = true;
                    return trace;
                }
                _ => {
                    trace.steps.push(step);
                    if may_write_link(word_here) {
                        link = None;
                    }
                    next
                }
            };
        }
        trace.flags = exact || trace.needs_flags(at, &word);
        trace
    }

    fn depends(&mut self, at: u64, size: u64) {
        match self.parts.last_mut() {
            Some((start, length)) if *start + *length == at => *length += size,
            _ => self.parts.push((at, size)),
        }
    }

    /// Whether the flags can be read from `at` on before they are written.
    fn needs_flags(&mut self, at: u64, word: impl Fn(u64) -> Option<u32>) -> bool {
        for n in 0..AHEAD {
            let at = at.wrapping_add(4 * n as u64);
            let Some(word) = word(at) else { return true };
            // What is not translated can do anything with them.
            let Some(op) = decode(word).filter(|_| supported(word).is_some()) else { return true };
            // An access can fault, and then they are seen.
            if reads_flags(op) || can_fault(op) || crate::translate::ends_a_block(op) {
                return true;
            }
            self.parts.push((at, 4));
            if writes_flags(op, word) {
                return false;
            }
        }
        true
    }
}
