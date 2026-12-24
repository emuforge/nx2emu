//! Runs each block in the interpreter and as generated code, and stops at the first difference.
//!
//! The interpreter goes first and its stores are taken back, so only one core of the console runs at a time here.

use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Arc, PoisonError};

use nx2_cpu::{Cpu, Exit, Op, ThreadContext, decode};
use nx2_types::VAddr;

use crate::core::{Back, Core, registers_of};
use crate::translate::{REG_BUDGET, REG_NZCV, REG_PC, REG_SP, Registers, bit, bits, sign_extend};

/// The kernel and the graphics processor can write to memory between the two runs. Then the next try is the same in both.
const TRIES: usize = 5;

struct Store {
    at: VAddr,
    before: Vec<u8>,
    after: Vec<u8>,
}

/// What the interpreter made of a block.
struct Expected {
    context: ThreadContext,
    exit: Exit,
    /// Instructions, with the one that ended it.
    done: u64,
    stores: Vec<Store>,
}

pub fn run(core: &mut Core, t: &mut ThreadContext, mut budget: u64) -> Exit {
    let cache = Arc::clone(&core.cache);
    while budget > 0 && !core.halted() {
        let _turn = cache.turn.lock().unwrap_or_else(PoisonError::into_inner);
        let words = core.words(t.pc);
        let (exit, done) = if words.is_empty() || words.len() as u64 > budget {
            (core.interpret(t), 1)
        } else {
            block(core, t, &words)
        };
        budget -= done;
        if exit != Exit::Preempted {
            return exit;
        }
    }
    Exit::Preempted
}

fn block(core: &mut Core, t: &mut ThreadContext, words: &[u32]) -> (Exit, u64) {
    let mut wrong = Vec::new();
    for _ in 0..TRIES {
        let expected = interpret(core, t, words);
        let mut registers = registers_of(t);
        registers[REG_BUDGET] = words.len() as u64;
        let back = core.run_code(&mut registers, None);
        core.leave();
        wrong = differences(core, &expected, &back, &registers, words.len() as u64);
        if wrong.is_empty() {
            core.counts.checked.fetch_add(1, Relaxed);
            *t = expected.context;
            return (expected.exit, expected.done);
        }
        take_back(core, &expected.stores);
    }
    let names: Vec<_> = words.iter().filter_map(|&word| decode(word)).collect();
    panic!("the block at {:#x} differs in {}: {names:?}", t.pc, wrong.join(", "));
}

fn interpret(core: &mut Core, t: &ThreadContext, words: &[u32]) -> Expected {
    let (mut context, mut exit, mut done) = (t.clone(), Exit::Preempted, 0);
    let mut stores = Vec::new();
    for &word in words {
        if let Some((at, size)) = stored(&context, word) {
            let (at, mut before) = (VAddr(at), vec![0; size]);
            // One that faults stores nothing.
            if core.space.copy_out(at, &mut before).is_ok() {
                stores.push(Store { at, before, after: vec![0; size] });
            }
        }
        done += 1;
        exit = core.interpreter.run(&mut context, 1);
        if exit != Exit::Preempted {
            break;
        }
    }
    for store in &mut stores {
        core.space.copy_out(store.at, &mut store.after).expect("it was just read");
    }
    take_back(core, &stores);
    Expected { context, exit, done, stores }
}

fn take_back(core: &Core, stores: &[Store]) {
    for store in stores.iter().rev() {
        // One that has faulted has changed nothing, and faults here too.
        let _ = core.space.copy_in(store.at, &store.before);
    }
}

fn differences(
    core: &Core,
    expected: &Expected,
    back: &Back,
    registers: &Registers,
    count: u64,
) -> Vec<&'static str> {
    let same_exit = match (back, expected.exit) {
        (Back::GoOn(_) | Back::Late, Exit::Preempted) | (Back::Fault, Exit::MemoryFault(_)) => true,
        (Back::Exit(exit), other) => *exit == other,
        _ => false,
    };
    // An instruction that faults is not done yet.
    let left = count - expected.done + u64::from(matches!(back, Back::Fault));
    let stores = || {
        expected.stores.iter().all(|store| {
            let mut now = vec![0; store.after.len()];
            core.space.copy_out(store.at, &mut now).is_ok() && now == store.after
        })
    };
    let t = &expected.context;
    [
        ("the exit", same_exit),
        ("the count", registers[REG_BUDGET] == left),
        ("PC", registers[REG_PC] == t.pc),
        ("X", registers[..31] == t.x),
        ("SP", registers[REG_SP] == t.sp),
        ("NZCV", registers[REG_NZCV] == u64::from(t.nzcv)),
        ("memory", stores()),
    ]
    .into_iter()
    .filter_map(|(what, same)| (!same).then_some(what))
    .collect()
}

/// Where a translated instruction stores, and how many bytes.
fn stored(t: &ThreadContext, word: u32) -> Option<(u64, usize)> {
    let x = |n: u32| t.x.get(n as usize).copied();
    let base = x(bits(word, 5, 5)).unwrap_or(t.sp);
    let single = 1 << bits(word, 30, 2);
    let load = bits(word, 22, 2) != 0;
    let (offset, size) = match decode(word)? {
        Op::LdStUnsigned if !load => (u64::from(bits(word, 10, 12)) * single, single),
        Op::LdStUnscaled if !load => (sign_extend(bits(word, 12, 9), 9) as u64, single),
        Op::LdStIndexed if !load => {
            let change = sign_extend(bits(word, 12, 9), 9) as u64;
            (if bit(word, 11) { change } else { 0 }, single)
        }
        Op::LdStReg if !load => {
            let index = x(bits(word, 16, 5)).unwrap_or(0);
            let index = match bits(word, 13, 3) {
                2 => index & 0xffff_ffff,
                6 => index as i32 as u64,
                _ => index,
            };
            (index << if bit(word, 12) { bits(word, 30, 2) } else { 0 }, single)
        }
        Op::Pair if !bit(word, 22) => {
            let size = if bits(word, 30, 2) == 2 { 8 } else { 4 };
            let offset = (sign_extend(bits(word, 15, 7), 7) * size) as u64;
            (if bits(word, 23, 2) == 1 { 0 } else { offset }, 2 * size as u64)
        }
        Op::Stlr => (0, single),
        _ => return None,
    };
    Some((base.wrapping_add(offset), size as usize))
}
