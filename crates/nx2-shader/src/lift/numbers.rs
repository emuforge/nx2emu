//! Floats of 16 bits, rounding other than to the nearest, special registers and shuffles.
//!
//! A half is worked with as a float of 32 bits, which holds each exactly. Packing one is done with integers, as Vulkan
//! leaves the rounding of its own conversion open.

use super::{Code, Error, Field, Lift, unsupported};
use crate::Stage;
use crate::denormals::unsigned;
use crate::ir::{Function, Input, Op, Rounding, Value};
use crate::{ir, isa::Instruction};

const SIGN: u32 = 0x8000_0000;
const INFINITY: u32 = 0x7f80_0000;

impl Lift {
    pub(super) fn with(&mut self, op: Op, value: Value, number: u32) -> Value {
        let number = self.number(number);
        self.emit(op, &[value, number])
    }

    fn right(&mut self, value: Value, by: u32) -> Value {
        self.with(Op::ShiftRight { signed: false }, value, by)
    }

    /// A special register's value, or `None` for one that is not known here.
    pub(super) fn special(&mut self, index: i64) -> Option<Value> {
        if matches!(index, 32..=39) && !self.counts_lanes() {
            return None;
        }
        match index {
            18 => return Some(self.emit(Op::Input(Input::YDirection), &[])),
            19 => {
                return Some(if self.stage == Stage::Fragment {
                    self.emit(Op::Input(Input::HelperInvocation), &[])
                } else {
                    self.number(0)
                });
            }
            132 => return Some(self.number(0x0001_0100)),
            255 => return Some(self.number(0)),
            _ => {}
        }
        let lane = self.emit(Op::Input(Input::Lane), &[]);
        Some(match index {
            0 => lane,
            // All three places in the workgroup: 16, 10 and 6 bits.
            32 => {
                let [x, y, z] = [0, 1, 2].map(|axis| self.emit(Op::Input(Input::Local(axis)), &[]));
                let y = self.with(Op::ShiftLeft, y, 16);
                let z = self.with(Op::ShiftLeft, z, 26);
                let xy = self.emit(Op::Or, &[x, y]);
                self.emit(Op::Or, &[xy, z])
            }
            33..=35 => self.emit(Op::Input(Input::Local((index - 33) as u8)), &[]),
            37..=39 => self.emit(Op::Input(Input::Group((index - 37) as u8)), &[]),
            // The lanes that are this one, before it, up to it, behind it, and from it.
            56..=60 => {
                let one = self.number(1);
                let equal = self.emit(Op::ShiftLeft, &[one, lane]);
                let less = self.emit(Op::Sub, &[equal, one]);
                let most = self.emit(Op::Or, &[equal, less]);
                match index {
                    56 => equal,
                    57 => less,
                    58 => most,
                    59 => self.emit(Op::Not, &[most]),
                    _ => self.emit(Op::Not, &[less]),
                }
            }
            _ => return None,
        })
    }

    /// A lane reads another's register, by the rules of PTX's `shfl`. The limit has the last lane in its lowest 5 bits
    /// and in bits 8 to 12 a mask, which splits the lanes into groups. Out of its group, a lane reads itself.
    pub(super) fn shuffle(&mut self, instruction: &Instruction) -> Result<(), Error> {
        let value = self.plain(instruction, Field::A, 0)?;
        let mut operand = |field| match instruction.source(field) {
            Some(_) => self.plain(instruction, field, 0),
            None => Ok(self.number(instruction.value(field).unwrap_or_default() as u32)),
        };
        let (by, limit) = (operand(Field::Lane)?, operand(Field::Limit)?);
        if !self.counts_lanes() {
            return self.shuffle_quad(instruction, value, by, limit);
        }
        let by = self.with(Op::And, by, 31);
        let end = self.with(Op::And, limit, 31);
        let mask = self.right(limit, 8);
        let mask = self.with(Op::And, mask, 31);
        let rest = self.with(Op::Xor, mask, 31);
        let lane = self.emit(Op::Input(Input::Lane), &[]);
        let first = self.emit(Op::And, &[lane, mask]);
        let end = self.emit(Op::And, &[end, rest]);
        let last = self.emit(Op::Or, &[first, end]);
        let (from, outside) = match instruction.named(Field::Operation) {
            Some("UP") => {
                let from = self.emit(Op::Sub, &[lane, by]);
                (from, [from, last])
            }
            Some("DOWN") => {
                let from = self.emit(Op::Add, &[lane, by]);
                (from, [last, from])
            }
            Some("BFLY") => {
                let from = self.emit(Op::Xor, &[lane, by]);
                (from, [last, from])
            }
            _ => {
                let by = self.emit(Op::And, &[by, rest]);
                let from = self.emit(Op::Or, &[first, by]);
                (from, [last, from])
            }
        };
        // Mostly the two numbers say that no lane reads outside.
        let numbers = self.program.constant(by).zip(self.program.constant(limit));
        let stays = match instruction.named(Field::Operation) {
            Some("BFLY") => numbers.is_some_and(|(by, limit)| {
                let mask = limit >> 8 & 31;
                (0..32).all(|lane| lane ^ by <= (lane & mask | limit & !mask & 31))
            }),
            Some("IDX") => self.program.constant(limit).is_some_and(|limit| {
                let rest = !(limit >> 8) & 31;
                limit & rest == rest
            }),
            _ => false,
        };
        let (from, inside) = if stays {
            (from, self.truth(true))
        } else {
            let outside = self.emit(Op::Less { signed: true }, &outside);
            let from = self.emit(Op::Select, &[outside, lane, from]);
            (from, self.emit(Op::Invert, &[outside]))
        };
        let guard = self.guard;
        let value = self.emit(Op::Shuffle, &[value, from, guard]);
        self.write_predicate(instruction, Field::PredicateOut, inside);
        self.write(instruction, &[value])
    }

    /// A denormal as zero, where the instruction says so.
    pub(super) fn flushed(&mut self, value: Value, flush: bool) -> Value {
        if !flush {
            return value;
        }
        let zero = self.number(SIGN);
        self.emit(Op::FloatAdd { flush }, &[value, zero])
    }

    /// The next float away from zero, or towards it.
    fn next(&mut self, value: Value, away: Value) -> Value {
        let more = self.with(Op::Add, value, 1);
        let less = self.with(Op::Add, value, !0);
        self.emit(Op::Select, &[away, more, less])
    }

    /// Turns what was rounded to the nearest into another rounding. `error` is what the nearest lacks, with its sign.
    /// Where finite numbers gave infinity, a rounding towards zero stops at the largest number.
    fn directed(
        &mut self,
        nearest: Value,
        error: Value,
        rounding: Rounding,
        finite: Value,
    ) -> Value {
        let exact = Op::FloatLess { flush: false };
        let (zero, no) = (self.number(0), self.truth(false));
        let above = self.emit(exact, &[zero, error]);
        let below = self.emit(exact, &[error, zero]);
        let sign = self.with(Op::And, nearest, SIGN);
        let negative = self.with(Op::Equal, sign, SIGN);
        let positive = self.emit(Op::Invert, &[negative]);
        let (up, down) = match rounding {
            Rounding::Up => (above, no),
            Rounding::Down => (no, below),
            _ => (self.emit(Op::Both, &[above, negative]), self.emit(Op::Both, &[below, positive])),
        };
        let away = self.emit(Op::SelectBool, &[up, positive, negative]);
        let moved = self.next(nearest, away);
        let moves = self.emit(Op::Either, &[up, down]);
        let result = self.emit(Op::Select, &[moves, moved, nearest]);
        let size = self.with(Op::And, nearest, !SIGN);
        let infinite = self.with(Op::Equal, size, INFINITY);
        let over = self.emit(Op::Both, &[infinite, finite]);
        let stops = match rounding {
            Rounding::Up => negative,
            Rounding::Down => positive,
            _ => self.truth(true),
        };
        let over = self.emit(Op::Both, &[over, stops]);
        let largest = self.with(Op::Or, sign, INFINITY - 1);
        self.emit(Op::Select, &[over, largest, result])
    }

    fn are_finite(&mut self, values: [Value; 2]) -> Value {
        let [a, b] = values.map(|value| {
            let exponent = self.with(Op::And, value, INFINITY);
            let special = self.with(Op::Equal, exponent, INFINITY);
            self.emit(Op::Invert, &[special])
        });
        self.emit(Op::Both, &[a, b])
    }

    /// Keeps the instruction that gives a result with a directed rounding when it is rounded to the nearest.
    fn or_nearest(&mut self, result: Value, op: Op, arguments: &[Value]) -> Value {
        if result.index() + 1 == self.program.instructions.len() {
            let nearest = Value(self.program.instructions.len() as u32);
            let instruction = ir::Instruction { op, arguments: arguments.to_vec() };
            self.program.instructions.push(instruction);
            self.directed.push((result, nearest));
        }
        result
    }

    /// Rounds to the nearest what only sines and cosines read. Hosts bring the turns to their own unit first, which costs more
    /// than the last bit.
    pub(super) fn round_simply(&mut self) {
        if self.directed.is_empty() {
            return;
        }
        let mut exact = vec![false; self.program.instructions.len()];
        let program = &self.program;
        let order: Vec<Value> =
            program.blocks.iter().flat_map(|block| block.instructions.iter().copied()).collect();
        let mut changed = true;
        while std::mem::take(&mut changed) {
            for &user in order.iter().rev() {
                let passes = match program.op(user) {
                    Op::FloatFunction { function: Function::Sin | Function::Cos, .. } => continue,
                    Op::Select | Op::Phi { .. } | Op::And | Op::Or | Op::Xor => {
                        !exact[user.index()]
                    }
                    _ => false,
                };
                for (place, &argument) in program.arguments(user).iter().enumerate() {
                    let passes = passes
                        && (program.op(user) != Op::Select || place != 0)
                        && (!matches!(program.op(user), Op::And | Op::Or | Op::Xor)
                            || unsigned(program, user) == Some(argument));
                    if !passes && !std::mem::replace(&mut exact[argument.index()], true) {
                        changed = true;
                    }
                }
            }
        }
        for (result, nearest) in std::mem::take(&mut self.directed) {
            if !exact[result.index()] {
                let instruction = self.program.instructions[nearest.index()].clone();
                self.program.instructions[result.index()] = instruction;
            }
        }
        self.program.clean();
    }

    /// Lets the operations of which nothing is known flush denormals where the program's others do.
    pub(super) fn settle_denormals(&mut self) {
        let program = &mut self.program;
        let mut values = program.blocks.iter().flat_map(|block| &block.instructions);
        if values.any(|&value| program.op(value).flushes() == Some(true)) {
            for value in std::mem::take(&mut self.unsaid) {
                program.instructions[value.index()].op.set_flush();
            }
        }
    }

    pub(super) fn sum_rounded(&mut self, a: Value, b: Value, to: Rounding, flush: bool) -> Value {
        // Nothing is lost with a zero. Down, only what is no zero or -0 plus 0 differs in its sign from the nearest.
        let is = |value: Value, number: u32| self.program.op(value) == Op::Const(number);
        let (zero, minus) = (is(a, 0) || is(b, 0), is(a, SIGN) || is(b, SIGN));
        if self.exact && to == Rounding::Down && zero {
            let other = if is(b, 0) { a } else { b };
            return self.with(Op::FloatAdd { flush }, other, SIGN);
        }
        let is_exact = to != Rounding::Down && (zero || minus);
        if to == Rounding::Even || is_exact || !self.exact {
            return self.emit(Op::FloatAdd { flush }, &[a, b]);
        }
        let (a, b) = (self.flushed(a, flush), self.flushed(b, flush));
        let (sum, error) = self.sum_and_error(a, b);
        let finite = self.are_finite([a, b]);
        let result = self.directed(sum, error, to, finite);
        // Down, a sum that is nothing is -0, unless both are 0.
        let result = if to == Rounding::Down {
            let size = self.with(Op::And, sum, !SIGN);
            let is_zero = self.with(Op::Equal, size, 0);
            let signs = self.emit(Op::Or, &[a, b]);
            let zero = self.with(Op::And, signs, SIGN);
            self.emit(Op::Select, &[is_zero, zero, result])
        } else {
            result
        };
        let result = self.flushed(result, flush);
        self.or_nearest(result, Op::FloatAdd { flush }, &[a, b])
    }

    /// The nearest sum, and exactly what it lacks (Knuth's two-sum).
    fn sum_and_error(&mut self, a: Value, b: Value) -> (Value, Value) {
        let add = Op::FloatAdd { flush: false };
        let minus = |lift: &mut Self, a: Value, b: Value| {
            let b = lift.with(Op::Xor, b, SIGN);
            lift.emit(add, &[a, b])
        };
        let sum = self.emit(add, &[a, b]);
        let of_b = minus(self, sum, a);
        let of_a = minus(self, sum, of_b);
        let (rest_a, rest_b) = (minus(self, a, of_a), minus(self, b, of_b));
        (sum, self.emit(add, &[rest_a, rest_b]))
    }

    /// A product that is rounded towards zero, where denormals are zero. A result that the nearest puts too far from zero goes one
    /// float back. Not a number and infinities from infinite factors stay.
    fn product_cut(&mut self, a: Value, b: Value) -> Value {
        let (mul, fused) = (Op::FloatMul { flush: true }, Op::FloatFused { flush: true });
        let product = self.emit(mul, &[a, b]);
        // What a product below 2^-79 lacks can be a denormal. Its factors are below 2^48, so they can grow by 2^64.
        let size = self.with(Op::And, product, !SIGN);
        let small = self.with(Op::Less { signed: false }, size, 49 << 23);
        let (one, large) = (self.number(0x3f80_0000), self.number(0x5f80_0000));
        let scale = self.emit(Op::Select, &[small, large, one]);
        let grown = self.emit(mul, &[a, scale]);
        let minus = self.with(Op::Xor, product, SIGN);
        let minus = self.emit(mul, &[minus, scale]);
        let error = self.emit(fused, &[grown, b, minus]);
        let sign = self.with(Op::And, product, SIGN);
        let more = self.emit(Op::Xor, &[error, sign]);
        let too_far = self.with(Op::FloatLess { flush: true }, more, 0);
        let less = self.with(Op::Add, product, !0);
        let result = self.emit(Op::Select, &[too_far, less, product]);
        let result = self.flushed(result, true);
        self.or_nearest(result, mul, &[a, b])
    }

    pub(super) fn product_rounded(
        &mut self,
        a: Value,
        b: Value,
        to: Rounding,
        flush: bool,
    ) -> Value {
        if to == Rounding::Even || !self.exact {
            return self.emit(Op::FloatMul { flush }, &[a, b]);
        }
        if flush && to == Rounding::Zero {
            return self.product_cut(a, b);
        }
        let (a, b) = (self.flushed(a, flush), self.flushed(b, flush));
        let exact = Op::FloatMul { flush: false };
        let product = self.emit(exact, &[a, b]);
        // For a small product the smaller factor grows by 2^64 first, so that what is lacking is not too small itself.
        let [size_a, size_b, size] = [a, b, product].map(|value| self.with(Op::And, value, !SIGN));
        let small = self.with(Op::Less { signed: false }, size, 0x3000_0000);
        let a_is_smaller = self.emit(Op::Less { signed: false }, &[size_a, size_b]);
        let smaller = self.emit(Op::Select, &[a_is_smaller, a, b]);
        let other = self.emit(Op::Select, &[a_is_smaller, b, a]);
        let (one, large) = (self.number(0x3f80_0000), self.number(0x5f80_0000));
        let scale = self.emit(Op::Select, &[small, large, one]);
        let smaller = self.emit(exact, &[smaller, scale]);
        let minus = self.with(Op::Xor, product, SIGN);
        let minus = self.emit(exact, &[minus, scale]);
        let error = self.emit(Op::FloatFused { flush: false }, &[smaller, other, minus]);
        // Where nothing is left of the product, all of it is lacking.
        let sign = self.with(Op::And, product, SIGN);
        let least = self.with(Op::Or, sign, 1);
        let none = self.with(Op::Equal, size, 0);
        let zeros = [size_a, size_b].map(|size| self.with(Op::Equal, size, 0));
        let zero = self.any(&zeros);
        let some = self.emit(Op::Invert, &[zero]);
        let vanished = self.emit(Op::Both, &[none, some]);
        let error = self.emit(Op::Select, &[vanished, least, error]);
        let finite = self.are_finite([a, b]);
        let result = self.directed(product, error, to, finite);
        let result = self.flushed(result, flush);
        self.or_nearest(result, Op::FloatMul { flush }, &[a, b])
    }

    /// A product and a sum, rounded once. What the nearest lacks is found as in Boldo and Muller, "Exact and Approximated Error
    /// of the FMA". It is not exact where the product's lower half is too small for a float, which is below about 2^-102, or
    /// where the product alone is too large for one.
    pub(super) fn fused_rounded(&mut self, terms: [Value; 3], to: Rounding, flush: bool) -> Value {
        if to == Rounding::Even || !self.exact {
            return self.emit(Op::FloatFused { flush }, &terms);
        }
        let [a, b, c] = terms.map(|term| self.flushed(term, flush));
        let (fused, add) = (Op::FloatFused { flush: false }, Op::FloatAdd { flush: false });
        let nearest = self.emit(fused, &[a, b, c]);
        let high = self.emit(Op::FloatMul { flush: false }, &[a, b]);
        let minus = self.with(Op::Xor, high, SIGN);
        let low = self.emit(fused, &[a, b, minus]);
        let (sum, rest) = self.sum_and_error(c, low);
        let (sum, more) = self.sum_and_error(high, sum);
        let minus = self.with(Op::Xor, nearest, SIGN);
        let error = self.emit(add, &[sum, minus]);
        let error = self.emit(add, &[error, more]);
        let error = self.emit(add, &[error, rest]);
        let factors = self.are_finite([a, b]);
        let last = self.are_finite([c, c]);
        let finite = self.emit(Op::Both, &[factors, last]);
        let result = self.directed(nearest, error, to, finite);
        let result = self.flushed(result, flush);
        self.or_nearest(result, Op::FloatFused { flush }, &[a, b, c])
    }

    /// A whole number as a float.
    pub(super) fn whole_rounded(&mut self, x: Value, signed: bool, to: Rounding) -> Value {
        if to == Rounding::Even || !self.exact {
            return self.emit(Op::ToFloat { signed }, &[x]);
        }
        let sign = if signed { self.with(Op::And, x, SIGN) } else { self.number(0) };
        let negative = self.with(Op::Equal, sign, SIGN);
        let zero = self.number(0);
        let minus = self.emit(Op::Sub, &[zero, x]);
        let size = self.emit(Op::Select, &[negative, minus, x]);
        // The bits that a float has no place for: all but 24 from the highest one on.
        let highest = self.emit(Op::HighestBit { signed: false }, &[size]);
        let least = self.with(Op::Max { signed: true }, highest, 23);
        let drop = self.with(Op::Sub, least, 23);
        let ones = self.number(!0);
        let mask = self.emit(Op::ShiftLeft, &[ones, drop]);
        let kept = self.emit(Op::And, &[size, mask]);
        let exact = self.emit(Op::Equal, &[kept, size]);
        let lacks = self.emit(Op::Invert, &[exact]);
        let float = self.emit(Op::ToFloat { signed: false }, &[kept]);
        let away = match to {
            Rounding::Up => self.emit(Op::Invert, &[negative]),
            Rounding::Down => negative,
            _ => self.truth(false),
        };
        let away = self.emit(Op::Both, &[lacks, away]);
        let more = self.with(Op::Add, float, 1);
        let float = self.emit(Op::Select, &[away, more, float]);
        self.emit(Op::Or, &[float, sign])
    }

    /// The lowest 16 bits, a half, as a float of 32 bits.
    fn unpack(&mut self, value: Value, flush: bool) -> Value {
        let sign = self.with(Op::And, value, 0x8000);
        let sign = self.with(Op::ShiftLeft, sign, 16);
        let size = self.with(Op::And, value, 0x7fff);
        let normal = self.with(Op::ShiftLeft, size, 13);
        let normal = self.with(Op::Add, normal, 112 << 23);
        // Infinity and what is not a number have the highest exponent on both sides.
        let special = self.with(Op::Add, normal, 112 << 23);
        let is_special = self.number(0x7bff);
        let is_special = self.emit(Op::Less { signed: false }, &[is_special, size]);
        let small = if flush {
            self.number(0)
        } else {
            let whole = self.emit(Op::ToFloat { signed: false }, &[size]);
            self.with(Op::FloatMul { flush: false }, whole, 0x3380_0000)
        };
        let is_small = self.with(Op::Less { signed: false }, size, 0x400);
        let float = self.emit(Op::Select, &[is_special, special, normal]);
        let float = self.emit(Op::Select, &[is_small, small, float]);
        self.emit(Op::Or, &[float, sign])
    }

    /// A float of 32 bits as a half in the lowest 16.
    pub(super) fn pack(&mut self, value: Value, to: Rounding) -> Value {
        if !self.exact && to == Rounding::Even {
            let zero = self.number(0);
            return self.emit(Op::PackHalf2, &[value, zero]);
        }
        let below = Op::Less { signed: false };
        let one = self.number(1);
        let top = self.right(value, 16);
        let sign = self.with(Op::And, top, 0x8000);
        let size = self.with(Op::And, value, !SIGN);
        // Normal: a smaller exponent, and 13 bits less. Denormal: the whole number in units of 2^-24.
        let exponent = self.right(size, 23);
        let rebased = self.with(Op::Sub, size, 112 << 23);
        let digits = self.with(Op::And, size, 0x007f_ffff);
        let digits = self.with(Op::Or, digits, 0x0080_0000);
        let limit = self.number(126);
        let drop = self.emit(Op::Sub, &[limit, exponent]);
        // Beyond 25 nothing is left but that there was something.
        let drop = self.with(Op::Min { signed: false }, drop, 25);
        let is_normal = self.number(112);
        let is_normal = self.emit(below, &[is_normal, exponent]);
        let thirteen = self.number(13);
        let digits = self.emit(Op::Select, &[is_normal, rebased, digits]);
        let drop = self.emit(Op::Select, &[is_normal, thirteen, drop]);
        let kept = self.emit(Op::ShiftRight { signed: false }, &[digits, drop]);
        let back = self.emit(Op::ShiftLeft, &[kept, drop]);
        let rest = self.emit(Op::Sub, &[digits, back]);
        // Zero has no first digit, though it got one above.
        let is_zero = self.with(Op::Equal, size, 0);
        let is_exact = self.with(Op::Equal, rest, 0);
        let is_exact = self.emit(Op::Either, &[is_exact, is_zero]);
        let negative = self.with(Op::Equal, sign, 0x8000);
        let up = match to {
            Rounding::Even => {
                let less = self.emit(Op::Sub, &[drop, one]);
                let middle = self.emit(Op::ShiftLeft, &[one, less]);
                let more = self.emit(below, &[middle, rest]);
                let equal = self.emit(Op::Equal, &[middle, rest]);
                let odd = self.with(Op::And, kept, 1);
                let odd = self.with(Op::Equal, odd, 1);
                let equal = self.emit(Op::Both, &[equal, odd]);
                self.emit(Op::Either, &[more, equal])
            }
            Rounding::Up | Rounding::Down => {
                let lacks = self.emit(Op::Invert, &[is_exact]);
                let toward = if to == Rounding::Down {
                    negative
                } else {
                    self.emit(Op::Invert, &[negative])
                };
                self.emit(Op::Both, &[lacks, toward])
            }
            Rounding::Zero => self.truth(false),
        };
        let more = self.one_if(up);
        let half = self.emit(Op::Add, &[kept, more]);
        // From 2^16 on.
        let infinity = self.number(0x7c00);
        let largest = self.number(0x7bff);
        let over = match to {
            Rounding::Even => infinity,
            Rounding::Zero => largest,
            Rounding::Up => self.emit(Op::Select, &[negative, largest, infinity]),
            Rounding::Down => self.emit(Op::Select, &[negative, infinity, largest]),
        };
        let fits = self.with(below, size, 143 << 23);
        let half = self.emit(Op::Select, &[fits, half, over]);
        let finite = self.with(below, size, INFINITY);
        let half = self.emit(Op::Select, &[finite, half, infinity]);
        let limit = self.number(INFINITY);
        let nan = self.emit(below, &[limit, size]);
        let not_a_number = self.number(0x7e00);
        let half = self.emit(Op::Or, &[half, sign]);
        // Without its sign, as nothing says what sign that gets.
        self.emit(Op::Select, &[nan, not_a_number, half])
    }

    /// One half of a source as a float. `lane` is which of the two results it is for.
    pub(super) fn half(
        &mut self,
        instruction: &Instruction,
        field: Field,
        lane: u32,
        flush: bool,
    ) -> Result<Value, Error> {
        let source =
            instruction.source(field).ok_or_else(|| unsupported(self.offset, instruction))?;
        // For pairs: 0 is each its own, 1 a float of 32 bits, 2 and 3 the low or the high one for both. A conversion
        // has only the low and the high one.
        let single = matches!(instruction.op(), Code::F2f | Code::F2i);
        let mut value = if !single && source.part == 1 {
            let raw = self.plain(instruction, field, 0)?;
            self.flushed(raw, flush)
        } else {
            let high = match (single, source.part) {
                (false, 0) => lane == 1,
                (true, part @ (0 | 1)) => part == 1,
                (false, part @ (2 | 3)) => part == 3,
                _ => return Err(unsupported(self.offset, instruction)),
            };
            let word = self.plain(instruction, field, 0)?;
            if !self.exact {
                let mut unpacked = self.emit(Op::UnpackHalf { high }, &[word]);
                if flush {
                    let mag = self.with(Op::And, unpacked, !SIGN);
                    let small = self.with(Op::Less { signed: false }, mag, 0x3880_0000);
                    let sign = self.with(Op::And, unpacked, SIGN);
                    unpacked = self.emit(Op::Select, &[small, sign, unpacked]);
                }
                unpacked
            } else {
                let word = if high { self.right(word, 16) } else { word };
                self.unpack(word, flush)
            }
        };
        if source.absolute {
            value = self.with(Op::And, value, !SIGN);
        }
        if source.negate {
            value = self.with(Op::Xor, value, SIGN);
        }
        Ok(value)
    }

    /// Two halves at once. With `F32_OUT` the low one's result is a float of 32 bits.
    pub(super) fn halves(&mut self, instruction: &Instruction) -> Result<(), Error> {
        let other = [Field::Bfloat, Field::Nan, Field::XorSign];
        if other.iter().any(|&field| instruction.flag(field)) {
            return Err(unsupported(self.offset, instruction));
        }
        let relu = instruction.flag(Field::Relu);
        let swap_negate = instruction.flag(Field::SwapNegate);
        let relu_pred = if relu {
            let raw = instruction.value(Field::PredicateIn).unwrap_or(7) as u8;
            Some(self.read(crate::isa::Predicate {
                index: raw & 7,
                negate: raw & 8 != 0,
                uniform: false,
            }))
        } else {
            None
        };
        let zero_wins = instruction.flag(Field::ZeroWins);
        let flush = instruction.flag(Field::FlushDenormals) || zero_wins;
        let wide = instruction.flag(Field::Wide);
        let plain = Op::FloatMul { flush: false };
        let pack_pair_fast = !wide && !self.exact && !flush && relu_pred.is_none();
        let mut results = Vec::new();
        for lane in 0..if wide { 1 } else { 2 } {
            let a = self.half(instruction, Field::A, lane, flush)?;
            let b_lane = if swap_negate { 1 - lane } else { lane };
            let mut b = self.half(instruction, Field::B, b_lane, flush)?;
            if swap_negate && lane == 0 {
                b = self.with(Op::Xor, b, SIGN);
            }
            let zero = self.number(0);
            let either_zero = |lift: &mut Self| {
                let zeros = [a, b].map(|x| lift.emit(Op::FloatEqual { flush: false }, &[x, zero]));
                lift.any(&zeros)
            };
            // Rounding a sum or a product to 24 bits and then to 11 gives the same as once.
            let mut value = match instruction.op() {
                Code::Hadd2 => self.emit(Op::FloatAdd { flush: false }, &[a, b]),
                Code::Hmul2 => {
                    let value = self.emit(plain, &[a, b]);
                    let none = either_zero(self);
                    if zero_wins { self.emit(Op::Select, &[none, zero, value]) } else { value }
                }
                Code::Hfma2 => {
                    let c = self.half(instruction, Field::C, lane, flush)?;
                    if !self.exact {
                        if zero_wins {
                            let product = self.emit(plain, &[a, b]);
                            let none = either_zero(self);
                            let product = self.emit(Op::Select, &[none, zero, product]);
                            self.emit(Op::FloatAdd { flush: false }, &[product, c])
                        } else {
                            self.emit(Op::FloatFused { flush: false }, &[a, b, c])
                        }
                    } else {
                        // The product is exact. The sum keeps in its last bit that it is not, for the second rounding.
                        let product = self.emit(plain, &[a, b]);
                        let none = either_zero(self);
                        let product = if zero_wins {
                            self.emit(Op::Select, &[none, zero, product])
                        } else {
                            product
                        };
                        let (sum, error) = self.sum_and_error(product, c);
                        if wide { sum } else { self.odd(sum, error) }
                    }
                }
                _ => {
                    let least = self.predicate(instruction, Field::PredicateIn);
                    let min = self.emit(Op::FloatMin { flush: false }, &[a, b]);
                    let max = self.emit(Op::FloatMax { flush: false }, &[a, b]);
                    self.emit(Op::Select, &[least, min, max])
                }
            };
            if instruction.flag(Field::Saturate) {
                let one = self.number(0x3f80_0000);
                value = self.emit(Op::FloatMax { flush: false }, &[value, zero]);
                value = self.emit(Op::FloatMin { flush: false }, &[value, one]);
            }
            if !wide && !pack_pair_fast {
                value = self.pack(value, Rounding::Even);
                if flush {
                    let size = self.with(Op::And, value, 0x7fff);
                    let small = self.with(Op::Less { signed: false }, size, 0x400);
                    let sign = self.with(Op::And, value, 0x8000);
                    value = self.emit(Op::Select, &[small, sign, value]);
                }
                if let Some(apply_relu) = relu_pred {
                    // Clamp negative binary16 to +0.0, preserve +inf, canonicalize NaN to 0x7fff.
                    let mag = self.with(Op::And, value, 0x7fff);
                    let exp_inf = self.number(0x7c00);
                    let is_nan = self.emit(Op::Less { signed: false }, &[exp_inf, mag]);
                    let is_neg = self.with(Op::And, value, 0x8000);
                    let neg_zero = self.with(Op::Equal, is_neg, 0);
                    let clamped = self.emit(Op::Select, &[neg_zero, value, zero]);
                    let canon_nan = self.number(0x7fff);
                    let relued = self.emit(Op::Select, &[is_nan, canon_nan, clamped]);
                    value = self.emit(Op::Select, &[apply_relu, relued, value]);
                }
            }
            results.push(value);
        }
        let value = if let [low, high] = results[..] {
            if pack_pair_fast {
                self.emit(Op::PackHalf2, &[low, high])
            } else {
                let high = self.with(Op::ShiftLeft, high, 16);
                self.emit(Op::Or, &[low, high])
            }
        } else {
            results[0]
        };
        self.write(instruction, &[value])
    }

    /// `HSET2`: packed half comparisons written into the destination register as 16-bit masks
    /// (`0xffff`/`0x0000`) or FP16 `1.0`/`0.0` (`0x3c00`/`0x0000` with `BF`).
    pub(super) fn set_halves(&mut self, instruction: &Instruction) -> Result<(), Error> {
        if instruction.flag(Field::Bfloat) {
            return Err(unsupported(self.offset, instruction));
        }
        let flush = instruction.flag(Field::FlushDenormals);
        let one = self.number(if instruction.flag(Field::FloatResult) { 0x3c00 } else { 0xffff });
        let zero = self.number(0);
        let mut results = [zero; 2];
        for (lane, out) in results.iter_mut().enumerate() {
            let a = self.half(instruction, Field::A, lane as u32, flush)?;
            let b = self.half(instruction, Field::B, lane as u32, flush)?;
            let cmp = self.compare(instruction, a, b, false);
            let combined = self.combine(instruction, cmp);
            *out = self.emit(Op::Select, &[combined, one, zero]);
        }
        let high = self.with(Op::ShiftLeft, results[1], 16);
        let packed = self.emit(Op::Or, &[results[0], high]);
        self.write(instruction, &[packed])
    }

    /// Rounds to odd: a sum that lacks something gets an odd last bit, on the side where the exact sum is.
    fn odd(&mut self, sum: Value, error: Value) -> Value {
        let exact = Op::FloatLess { flush: false };
        let zero = self.number(0);
        let above = self.emit(exact, &[zero, error]);
        let below = self.emit(exact, &[error, zero]);
        let lacks = self.emit(Op::Either, &[above, below]);
        let last = self.with(Op::And, sum, 1);
        let even = self.with(Op::Equal, last, 0);
        let moves = self.emit(Op::Both, &[lacks, even]);
        let negative = self.with(Op::Less { signed: true }, sum, 0);
        let away = self.emit(Op::Differ, &[above, negative]);
        let moved = self.next(sum, away);
        self.emit(Op::Select, &[moves, moved, sum])
    }

    pub(super) fn compare_halves(&mut self, instruction: &Instruction) -> Result<(), Error> {
        if instruction.flag(Field::Bfloat) {
            return Err(unsupported(self.offset, instruction));
        }
        let flush = instruction.flag(Field::FlushDenormals);
        let mut results = Vec::new();
        for lane in 0..2 {
            let a = self.half(instruction, Field::A, lane, flush)?;
            let b = self.half(instruction, Field::B, lane, flush)?;
            results.push(self.compare(instruction, a, b, false));
        }
        if instruction.flag(Field::Horizontal) {
            let both = self.emit(Op::Both, &[results[0], results[1]]);
            self.compared(instruction, both);
            return Ok(());
        }
        for (field, value) in [Field::PredicateOut, Field::PredicateOut2].into_iter().zip(results) {
            let value = self.combine(instruction, value);
            self.write_predicate(instruction, field, value);
        }
        Ok(())
    }
}
