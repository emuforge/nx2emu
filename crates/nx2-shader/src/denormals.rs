//! Where nobody can see whether a denormal float is flushed to zero.
//!
//! Hosts have one mode for a whole module, and the console says it for each instruction. A program that differs only where it
//! cannot be seen gets the mode, as flushing with integer instructions takes several of them for each source and result.

use crate::Stage;
use crate::ir::{Between, Function, Op, Program, Sampling, Value};

/// The pixel's place and its 1/w, as places of attributes.
const POSITION: std::ops::RangeInclusive<u8> = 28..=31;
const SIGN: u32 = 0x8000_0000;

/// What is known of a program's values.
pub(crate) struct Denormals {
    /// The value is never a denormal, or comes from the host's interpolation, which is not exact: there zero is as right.
    never: Vec<bool>,
    /// Something can tell the value from the one with denormals flushed.
    seen: Vec<bool>,
}

impl Denormals {
    pub(crate) fn new(program: &Program, stage: Stage) -> Self {
        let order: Vec<Value> =
            program.blocks.iter().flat_map(|block| block.instructions.iter().copied()).collect();
        let mut never = vec![true; program.instructions.len()];
        let mut seen = vec![false; program.instructions.len()];
        loop {
            let mut changed = false;
            for &value in &order {
                if never[value.index()] && !stays(program, stage, value, &never) {
                    never[value.index()] = false;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        loop {
            let mut changed = false;
            for &user in order.iter().rev() {
                for (place, &argument) in program.arguments(user).iter().enumerate() {
                    if !seen[argument.index()] && sees(program, user, place, &seen) {
                        seen[argument.index()] = true;
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
        Self { never, seen }
    }

    pub(crate) fn never(&self, value: Value) -> bool {
        self.never[value.index()]
    }

    /// Whether an instruction that keeps denormals does the same when it flushes them.
    pub(crate) fn may_flush(&self, program: &Program, value: Value) -> bool {
        // The turns and the exponent of a denormal give what those of zero give.
        let of_zero = matches!(
            program.op(value),
            Op::FloatFunction { function: Function::Cos | Function::Exp2, .. }
        );
        let sources = of_zero || program.arguments(value).iter().all(|&source| self.never(source));
        sources && (program.op(value).is_truth() || self.never(value) || !self.seen[value.index()])
    }
}

/// The value whose sign alone is changed.
pub(crate) fn unsigned(program: &Program, value: Value) -> Option<Value> {
    let mask = match program.op(value) {
        Op::And => !SIGN,
        Op::Or | Op::Xor => SIGN,
        _ => return None,
    };
    let &[a, b] = program.arguments(value) else { return None };
    let is_mask = |value| program.op(value) == Op::Const(mask);
    if is_mask(b) {
        Some(a)
    } else if is_mask(a) {
        Some(b)
    } else {
        None
    }
}

fn stays(program: &Program, stage: Stage, value: Value, never: &[bool]) -> bool {
    let arguments = program.arguments(value);
    let all = |values: &[Value]| values.iter().all(|value| never[value.index()]);
    let op = program.op(value);
    let interpolated = |value: Value| match program.op(value) {
        Op::Attribute { place, between, .. } => {
            stage == Stage::Fragment && (between != Between::Flat || POSITION.contains(&place))
        }
        _ => false,
    };
    match op {
        Op::Const(bits) => bits & 0x7f80_0000 != 0 || bits & !SIGN == 0,
        Op::ToFloat { .. } | Op::FloatRound { .. } | Op::UnpackHalf { .. } => true,
        Op::FloatFunction {
            function: Function::Cos | Function::Log2 | Function::ReciprocalRoot | Function::Root,
            ..
        } => true,
        Op::FloatMin { flush: false }
        | Op::FloatMax { flush: false }
        | Op::Phi { truth: false } => all(arguments),
        // A whole number times a normal one is zero or no smaller than that.
        Op::FloatMul { flush: false } => {
            let is_whole = |value: Value| matches!(program.op(value), Op::ToFloat { .. });
            let is_normal = |value: Value| matches!(program.op(value), Op::Const(bits) if bits & 0x7f80_0000 != 0);
            is_whole(arguments[0]) && is_normal(arguments[1])
                || is_whole(arguments[1]) && is_normal(arguments[0])
                || arguments.iter().all(|&value| interpolated(value))
        }
        Op::Quad(_) => all(&arguments[..1]),
        Op::Select => all(&arguments[1..]),
        Op::Attribute { .. } => interpolated(value),
        _ if op.flushes() == Some(true) => true,
        _ => unsigned(program, value).is_some_and(|value| never[value.index()]),
    }
}

/// Whether an instruction gives something else for a source that is flushed. One that keeps denormals does not count here:
/// [`Denormals::may_flush`] asks for its sources.
fn sees(program: &Program, user: Value, place: usize, seen: &[bool]) -> bool {
    let op = program.op(user);
    match op {
        Op::Phi { truth: false } => seen[user.index()],
        Op::Select => place != 0 && seen[user.index()],
        Op::ToInteger { .. } | Op::NotANumber => false,
        // Samplers count in parts of a texel, and in 256th parts of a level.
        Op::Sample { texture, how, .. } => {
            how == Sampling::Texel || program.textures[usize::from(texture)].depth
        }
        _ if op.flushes().is_some() => false,
        _ if unsigned(program, user) == Some(program.arguments(user)[place]) => seen[user.index()],
        _ => true,
    }
}
