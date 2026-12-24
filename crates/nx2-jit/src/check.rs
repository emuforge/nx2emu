//! Runs each block in the interpreter and as generated code, and stops at the first difference.
//!
//! The interpreter goes first and its stores are taken back, so only one core of the console runs at a time here.

use std::sync::atomic::Ordering::Relaxed;
use std::sync::{Arc, PoisonError};

use nx2_cpu::{Cpu, Exit, Op, ThreadContext, decode};
use nx2_types::VAddr;

use crate::core::{Back, Core};
use crate::trace::Trace;
use crate::translate::{bit, bits, is_vector, sign_extend, structure_size};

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
        let trace = cache.trace(t.pc, |usual| core.trace(t.pc, usual));
        let (exit, done) = if trace.steps.is_empty() || trace.steps.len() as u64 > budget {
            (core.interpret(t), 1)
        } else {
            block(core, t, &trace)
        };
        budget -= done;
        if exit != Exit::Preempted {
            return exit;
        }
    }
    Exit::Preempted
}

fn block(core: &mut Core, t: &mut ThreadContext, trace: &Trace) -> (Exit, u64) {
    let mut wrong = Vec::new();
    for _ in 0..TRIES {
        let expected = interpret(core, t, trace);
        let mut now = t.clone();
        let (exit, done) = generated(core, &mut now, trace.steps.len() as u64, expected.done);
        wrong = differences(core, &expected, exit, &now, done);
        if wrong.is_empty() {
            core.counts.checked.fetch_add(1, Relaxed);
            *t = expected.context;
            return (expected.exit, expected.done);
        }
        take_back(core, &expected.stores);
    }
    let names: Vec<_> = trace.steps.iter().map(|step| step.op).collect();
    panic!("the block at {:#x} differs in {}: {names:?}", t.pc, wrong.join(", "));
}

/// Runs generated code from a block of `length` instructions on, until `wanted` are done. Links are never set here, so it
/// comes back after each block. Without an exit, it handed over an access that the interpreter can do.
fn generated(
    core: &mut Core,
    t: &mut ThreadContext,
    length: u64,
    wanted: u64,
) -> (Option<Exit>, u64) {
    let (mut done, mut given) = (0, length);
    while done < wanted {
        let mut left = given;
        let back = core.run_code(t, &mut left, None);
        core.leave();
        done += given - left;
        let count = match back {
            Back::GoOn(_) => 0,
            Back::Exit(exit) => return (Some(exit), done),
            Back::Late => wanted.saturating_sub(done),
            Back::Fault => 1,
        };
        for _ in 0..count {
            done += 1;
            let arithmetic = core.word(t.pc).and_then(decode).is_some_and(is_vector);
            let exit = core.interpreter.run(t, 1);
            if exit != Exit::Preempted {
                return (Some(exit), done);
            }
            if matches!(back, Back::Fault) && !arithmetic {
                return (None, done);
            }
        }
        given = wanted.saturating_sub(done);
    }
    (Some(Exit::Preempted), done)
}

fn interpret(core: &mut Core, t: &ThreadContext, trace: &Trace) -> Expected {
    let (mut context, mut exit, mut done) = (t.clone(), Exit::Preempted, 0);
    let mut stores = Vec::new();
    for step in &trace.steps {
        if context.pc != step.pc {
            break;
        }
        if let Some((at, size)) = stored(&context, step.word) {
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
    exit: Option<Exit>,
    now: &ThreadContext,
    done: u64,
) -> Vec<&'static str> {
    let stores = || {
        expected.stores.iter().all(|store| {
            let mut now = vec![0; store.after.len()];
            core.space.copy_out(store.at, &mut now).is_ok() && now == store.after
        })
    };
    let t = &expected.context;
    [
        ("the exit", exit == Some(expected.exit)),
        ("the count", done == expected.done),
        ("PC", now.pc == t.pc),
        ("X", now.x == t.x),
        ("SP", now.sp == t.sp),
        ("NZCV", now.nzcv == t.nzcv),
        ("V", now.v == t.v),
        ("FPSR", (now.fpsr ^ t.fpsr) & !crate::unsure_flags(t.fpcr, t.fpsr) == 0),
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
    let op = decode(word)?;
    let vector = matches!(
        op,
        Op::LdStSimdIndexed | Op::LdStSimdReg | Op::LdStSimdUnscaled | Op::LdStSimdUnsigned
    );
    let scale = bits(word, 30, 2) | if vector { bits(word, 23, 1) << 2 } else { 0 };
    let single = 1 << scale;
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
        Op::Stlr | Op::Cas | Op::AtomicOp => (0, single),
        Op::Casp => (0, if bit(word, 30) { 16 } else { 8 }),
        _ => return None,
    };
    Some((base.wrapping_add(offset), size as usize))
}
