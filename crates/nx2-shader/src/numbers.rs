//! What is known of a number before a program runs.

use crate::ir::{Input, Op, Program, Value};

/// How far back the instructions are followed.
const DEPTH: u32 = 8;

fn constant(program: &Program, value: Value) -> Option<u32> {
    match program.op(value) {
        Op::Const(number) => Some(number),
        _ => None,
    }
}

/// A sum as what is not known, if there is that, and a number.
pub(crate) fn split(program: &Program, mut value: Value) -> (Option<Value>, u32) {
    let mut sum = 0_u32;
    loop {
        if let Some(number) = constant(program, value) {
            return (None, sum.wrapping_add(number));
        }
        let &[a, b] = program.arguments(value) else { return (Some(value), sum) };
        match (program.op(value), constant(program, a), constant(program, b)) {
            (Op::Add, _, Some(number)) => (value, sum) = (a, sum.wrapping_add(number)),
            (Op::Add, Some(number), _) => (value, sum) = (b, sum.wrapping_add(number)),
            _ => return (Some(value), sum),
        }
    }
}

/// How many of the lowest bits are zero for certain.
pub(crate) fn low_zeros(program: &Program, value: Value) -> u32 {
    fn of(program: &Program, value: Value, depth: u32) -> u32 {
        if let Some(number) = constant(program, value) {
            return number.trailing_zeros();
        }
        if depth == 0 {
            return 0;
        }
        let arguments = program.arguments(value);
        let part = |at: usize| of(program, arguments[at], depth - 1);
        match program.op(value) {
            Op::ShiftLeft => constant(program, arguments[1]).map_or(0, |by| (part(0) + by).min(32)),
            Op::Mul => (part(0) + part(1)).min(32),
            Op::And => part(0).max(part(1)),
            Op::Add | Op::Sub | Op::Or | Op::Xor => part(0).min(part(1)),
            Op::Select => part(1).min(part(2)),
            _ => 0,
        }
    }
    of(program, value, DEPTH)
}

/// The largest number that a value can be, as far as that is known. `sizes` is the workgroup's.
pub(crate) fn most(program: &Program, value: Value, sizes: [u32; 3]) -> u32 {
    fn of(program: &Program, value: Value, sizes: [u32; 3], depth: u32) -> u32 {
        if let Some(number) = constant(program, value) {
            return number;
        }
        if depth == 0 {
            return u32::MAX;
        }
        let arguments = program.arguments(value);
        let part = |at: usize| of(program, arguments[at], sizes, depth - 1);
        let by = || constant(program, arguments[1]).filter(|&by| by < 32);
        let known = match program.op(value) {
            Op::Input(Input::Local(axis)) => sizes[usize::from(axis)].checked_sub(1),
            Op::Input(Input::Lane) => Some(31),
            Op::And | Op::Min { signed: false } => Some(part(0).min(part(1))),
            Op::Or | Op::Xor => Some(u32::MAX >> (part(0) | part(1)).leading_zeros().min(31)),
            Op::Add => part(0).checked_add(part(1)),
            Op::Mul => part(0).checked_mul(part(1)),
            Op::ShiftLeft => by().and_then(|by| part(0).checked_mul(1 << by)),
            Op::ShiftRight { signed: false } => by().map(|by| part(0) >> by),
            Op::Select => Some(part(1).max(part(2))),
            Op::Load { bytes: bytes @ 1..=2, signed: false, .. } => Some((1 << (8 * bytes)) - 1),
            _ => None,
        };
        known.unwrap_or(u32::MAX)
    }
    of(program, value, sizes, DEPTH)
}
