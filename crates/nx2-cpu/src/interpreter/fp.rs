//! Floating-point instructions, scalar and vector.

use super::simd::get;
use super::{bit, bits, condition, sign_extend};
use crate::float::{Comparison, Float, Format, Rounding, reciprocal, reciprocal_root};
use crate::{Op, ThreadContext};
use Format::{Double, Half, Single};

/// The format in bits 22 and 23 of a scalar instruction.
fn scalar_format(word: u32) -> Format {
    [Single, Double, Half, Half][bits(word, 22, 2) as usize]
}

fn compare_flags(comparison: Comparison) -> u32 {
    (match comparison {
        Comparison::Equal => 0b0110,
        Comparison::Less => 0b1000,
        Comparison::Greater => 0b0010,
        Comparison::Unordered => 0b0011,
    }) << 28
}

fn negate(f: Format, value: u64) -> u64 {
    value ^ 1 << (f.size() - 1)
}

fn absolute(f: Format, value: u64) -> u64 {
    value & !(1 << (f.size() - 1))
}

/// A signed or unsigned integer of `size` bits as a number.
fn integer(value: u64, size: u32, unsigned: bool) -> i128 {
    if unsigned {
        (value & u64::MAX >> (64 - size)).into()
    } else {
        (sign_extend(value, size) as i64).into()
    }
}

/// An operation on one number.
fn unary(fp: &mut Float, op: Op, word: u32, f: Format, a: u64) -> Option<u64> {
    let unsigned = bit(word, 29);
    let to_integer = |fp: &mut Float, mode| fp.fixed_of(f, a, f.size(), 0, unsigned, mode);
    // Comparisons with zero.
    let zero = |fp: &mut Float, strict, holds: fn(Comparison) -> bool| {
        if holds(fp.compare(f, a, 0, strict)) { u64::MAX >> (64 - f.size()) } else { 0 }
    };
    let current = fp.mode();
    Some(match op {
        Op::Frintn => fp.round_to_integer(f, a, Rounding::Even, false),
        Op::Frintp => fp.round_to_integer(f, a, Rounding::Up, false),
        Op::Frintm => fp.round_to_integer(f, a, Rounding::Down, false),
        Op::Frintz => fp.round_to_integer(f, a, Rounding::Zero, false),
        Op::Frinta => fp.round_to_integer(f, a, Rounding::Away, false),
        Op::Frintx => fp.round_to_integer(f, a, current, true),
        Op::Frinti => fp.round_to_integer(f, a, current, false),
        Op::Fcvtns => to_integer(fp, Rounding::Even),
        Op::Fcvtps => to_integer(fp, Rounding::Up),
        Op::Fcvtms => to_integer(fp, Rounding::Down),
        Op::Fcvtzs => to_integer(fp, Rounding::Zero),
        Op::Fcvtas => to_integer(fp, Rounding::Away),
        Op::Cvtf => fp.of_fixed(f, integer(a, f.size(), unsigned), 0),
        Op::Frecpe => fp.reciprocal_estimate(f, a),
        Op::Frsqrte => fp.root_estimate(f, a),
        Op::Frecpx => fp.reciprocal_exponent(f, a),
        Op::Fsqrt => fp.sqrt(f, a),
        Op::FcmgtZero => zero(fp, true, |c| c == Comparison::Greater),
        Op::FcmgeZero => zero(fp, true, |c| matches!(c, Comparison::Greater | Comparison::Equal)),
        Op::FcmeqZero => zero(fp, false, |c| c == Comparison::Equal),
        Op::FcmleZero => zero(fp, true, |c| matches!(c, Comparison::Less | Comparison::Equal)),
        Op::FcmltZero => zero(fp, true, |c| c == Comparison::Less),
        Op::Fabs => absolute(f, a),
        Op::Fneg => negate(f, a),
        _ => return None,
    })
}

/// An operation on two numbers, and on what was in the result's place.
fn binary(fp: &mut Float, op: Op, f: Format, a: u64, b: u64, d: u64) -> Option<u64> {
    let truth = |holds| if holds { u64::MAX >> (64 - f.size()) } else { 0 };
    let at_least = |c| matches!(c, Comparison::Greater | Comparison::Equal);
    Some(match op {
        Op::Fadd | Op::FaddPair | Op::FaddpScalar => fp.add(f, a, b),
        Op::Fsub => fp.sub(f, a, b),
        Op::Fabd => absolute(f, fp.sub(f, a, b)),
        Op::Fmul => fp.mul(f, a, b),
        Op::Fmulx => fp.mul_extended(f, a, b),
        Op::Fdiv => fp.div(f, a, b),
        Op::Fmla => fp.mul_add(f, d, a, b),
        Op::Fmls => fp.mul_add(f, d, negate(f, a), b),
        Op::Fmax | Op::FmaxPair => fp.extreme(f, a, b, false, false),
        Op::Fmin | Op::FminPair => fp.extreme(f, a, b, true, false),
        Op::Fmaxnm | Op::FmaxnmPair => fp.extreme(f, a, b, false, true),
        Op::Fminnm | Op::FminnmPair => fp.extreme(f, a, b, true, true),
        Op::Frecps => fp.step(f, a, b, false),
        Op::Frsqrts => fp.step(f, a, b, true),
        Op::Fcmeq => truth(fp.compare(f, a, b, false) == Comparison::Equal),
        Op::Fcmge => truth(at_least(fp.compare(f, a, b, true))),
        Op::Fcmgt => truth(fp.compare(f, a, b, true) == Comparison::Greater),
        Op::Facge => truth(at_least(fp.compare(f, absolute(f, a), absolute(f, b), true))),
        Op::Facgt => {
            truth(fp.compare(f, absolute(f, a), absolute(f, b), true) == Comparison::Greater)
        }
        _ => return None,
    })
}

/// Joins the numbers of a register as FMAXV does: the results of both halves, again and again.
fn reduce(v: u128, f: Format, from: u32, count: u32, g: &mut impl FnMut(u64, u64) -> u64) -> u64 {
    if count == 1 {
        return get(v, f.size(), from);
    }
    let half = count / 2;
    let low = reduce(v, f, from, half, g);
    let high = reduce(v, f, from + half, half, g);
    g(low, high)
}

/// The number of FMOV with a constant.
fn constant(f: Format, byte: u32) -> u64 {
    let (sign, exponent) = (u64::from(byte >> 7), i64::from(byte >> 4 & 7));
    // The exponent is from -3 to 4, and four bits of the fraction follow.
    let exponent = if exponent & 4 != 0 { exponent - 7 } else { exponent + 1 };
    let (fraction, bias) = match f {
        Half => (10, 15),
        Single => (23, 127),
        Double => (52, 1023),
    };
    sign << (f.size() - 1)
        | ((exponent + bias) as u64) << fraction
        | u64::from(byte & 15) << (fraction - 4)
}

/// Instructions with a general register, scalars and flags.
fn scalar(t: &mut ThreadContext, fp: &mut Float, op: Op, word: u32) -> bool {
    let f = scalar_format(word);
    let size = f.size();
    let (d, n, m) = (bits(word, 0, 5), bits(word, 5, 5), bits(word, 16, 5));
    let read = |t: &ThreadContext, r: u32| get(t.v[r as usize], size, 0);
    let (a, b) = (read(t, n), read(t, m));
    let general = if bit(word, 31) { 64 } else { 32 };
    let unsigned = bit(word, 16);
    let fraction = 64 - bits(word, 10, 6);
    let value = match op {
        Op::FmovReg => a,
        Op::FabsScalar => absolute(f, a),
        Op::FnegScalar => negate(f, a),
        Op::FsqrtScalar => fp.sqrt(f, a),
        Op::Fcvt => {
            let to = [Single, Double, Half, Half][bits(word, 15, 2) as usize];
            fp.convert(f, to, a, fp.mode())
        }
        Op::FrintScalar => {
            let kind = bits(word, 15, 3);
            let mode = match kind {
                0 => Rounding::Even,
                1 => Rounding::Up,
                2 => Rounding::Down,
                3 => Rounding::Zero,
                4 => Rounding::Away,
                _ => fp.mode(),
            };
            fp.round_to_integer(f, a, mode, kind == 6)
        }
        Op::FmulScalar => fp.mul(f, a, b),
        Op::FnmulScalar => negate(f, fp.mul(f, a, b)),
        Op::FdivScalar => fp.div(f, a, b),
        Op::FaddScalar => fp.add(f, a, b),
        Op::FsubScalar => fp.sub(f, a, b),
        Op::FmaxScalar => fp.extreme(f, a, b, false, false),
        Op::FminScalar => fp.extreme(f, a, b, true, false),
        Op::FmaxnmScalar => fp.extreme(f, a, b, false, true),
        Op::FminnmScalar => fp.extreme(f, a, b, true, true),
        Op::FmaddScalar => {
            let (all, product) = (bit(word, 21), bit(word, 15) != bit(word, 21));
            let c = read(t, bits(word, 10, 5));
            let c = if all { negate(f, c) } else { c };
            fp.mul_add(f, c, if product { negate(f, a) } else { a }, b)
        }
        Op::Fcmp => {
            let b = if bit(word, 3) { 0 } else { b };
            t.nzcv = compare_flags(fp.compare(f, a, b, bit(word, 4)));
            return true;
        }
        Op::Fccmp => {
            t.nzcv = if condition(t, bits(word, 12, 4)) {
                compare_flags(fp.compare(f, a, b, bit(word, 4)))
            } else {
                bits(word, 0, 4) << 28
            };
            return true;
        }
        Op::Fcsel => {
            if condition(t, bits(word, 12, 4)) {
                a
            } else {
                b
            }
        }
        Op::FmovImm => constant(f, bits(word, 13, 8)),
        Op::FcvtInt | Op::FcvtFixed => {
            let mode = if op == Op::FcvtFixed {
                Rounding::Zero
            } else if bit(word, 18) {
                Rounding::Away
            } else {
                [Rounding::Even, Rounding::Up, Rounding::Down, Rounding::Zero]
                    [bits(word, 19, 2) as usize]
            };
            let fraction = if op == Op::FcvtFixed { fraction } else { 0 };
            t.set_x(d, fp.fixed_of(f, a, general, fraction, unsigned, mode));
            return true;
        }
        Op::CvtfInt | Op::CvtfFixed => {
            let fraction = if op == Op::CvtfFixed { fraction } else { 0 };
            fp.of_fixed(f, integer(t.x(n), general, unsigned), fraction)
        }
        Op::FmovGen => {
            let upper = bits(word, 22, 2) == 2;
            let place = u32::from(upper);
            let size = if upper { 64 } else { size };
            if !unsigned {
                t.set_x(d, get(t.v[n as usize], size, place));
                return true;
            }
            if upper {
                let low = t.v[d as usize] & u128::from(u64::MAX);
                t.v[d as usize] = low | u128::from(t.x(n)) << 64;
                return true;
            }
            t.x(n) & u64::MAX >> (64 - size)
        }
        _ => return false,
    };
    t.v[d as usize] = value.into();
    true
}

/// Does `op` when it is one of the operations here, and says whether it was.
pub fn execute(t: &mut ThreadContext, op: Op, word: u32) -> bool {
    let mut fp = Float::new(t.fpcr);
    let done = scalar(t, &mut fp, op, word) || vector(t, &mut fp, op, word);
    t.fpsr |= fp.flags;
    done
}

fn vector(t: &mut ThreadContext, fp: &mut Float, op: Op, word: u32) -> bool {
    let one = bit(word, 28) && bit(word, 30);
    let whole = bit(word, 30) && !one;
    let lanes = |size| if one { 1 } else { (if whole { 128 } else { 64 }) / size };
    let d = bits(word, 0, 5) as usize;
    let (n, mut m) = (t.v[bits(word, 5, 5) as usize], t.v[bits(word, 16, 5) as usize]);
    let old = t.v[d];
    let or_double = |half| {
        if half {
            Half
        } else if bit(word, 22) {
            Double
        } else {
            Single
        }
    };
    let mut result = 0_u128;
    let mut put = |f: Format, lane: u32, value: u64| {
        result |= u128::from(value) << (f.size() * lane);
    };
    match op {
        Op::FcvtFixedVector | Op::CvtfFixedVector => {
            // The top bit that is set says how large the elements are.
            let number = bits(word, 16, 7);
            let f = [Half, Single, Double][number.ilog2() as usize - 4];
            let (size, fraction, unsigned) = (f.size(), 2 * f.size() - number, bit(word, 29));
            for lane in 0..lanes(size) {
                let a = get(n, size, lane);
                put(
                    f,
                    lane,
                    if op == Op::FcvtFixedVector {
                        fp.fixed_of(f, a, size, fraction, unsigned, Rounding::Zero)
                    } else {
                        fp.of_fixed(f, integer(a, size, unsigned), fraction)
                    },
                );
            }
        }
        Op::Fcvtn | Op::Fcvtl | Op::Fcvtxn => {
            let (narrow, wide) = if bit(word, 22) { (Single, Double) } else { (Half, Single) };
            let count = if one { 1 } else { 64 / narrow.size() };
            let upper = if whole { count } else { 0 };
            for lane in 0..count {
                if op == Op::Fcvtl {
                    let a = get(n, narrow.size(), upper + lane);
                    put(wide, lane, fp.convert(narrow, wide, a, fp.mode()));
                } else {
                    let mode = if op == Op::Fcvtxn { Rounding::Odd } else { fp.mode() };
                    let a = get(n, wide.size(), lane);
                    put(narrow, upper + lane, fp.convert(wide, narrow, a, mode));
                }
            }
            if whole && op != Op::Fcvtl {
                result |= old & u128::from(u64::MAX);
            }
        }
        Op::RecipEstimateInt => {
            for lane in 0..lanes(32) {
                let a = get(n, 32, lane) as u32;
                let estimate = match bit(word, 29) {
                    false if a >> 31 == 1 => reciprocal(a >> 23) << 23,
                    true if a >> 30 != 0 => reciprocal_root(a >> 23) << 23,
                    _ => u32::MAX,
                };
                put(Single, lane, estimate.into());
            }
        }
        Op::FmaxnmAcross | Op::FmaxAcross => {
            let f = if bit(word, 29) { Single } else { Half };
            let (min, number) = (bit(word, 23), op == Op::FmaxnmAcross);
            let mut join = |a, b| fp.extreme(f, a, b, min, number);
            let value = reduce(n, f, 0, lanes(f.size()), &mut join);
            put(f, 0, value);
        }
        Op::FmaxnmpScalar | Op::FmaxpScalar | Op::FaddpScalar => {
            let f = or_double(!bit(word, 29));
            let (a, b) = (get(n, f.size(), 0), get(n, f.size(), 1));
            put(
                f,
                0,
                if op == Op::FaddpScalar {
                    fp.add(f, a, b)
                } else {
                    fp.extreme(f, a, b, bit(word, 23), op == Op::FmaxnmpScalar)
                },
            );
        }
        Op::FmlaFmlsElement | Op::FmulElement | Op::FmulxElement => {
            let (high, low, register) = (bits(word, 11, 1), bits(word, 21, 1), bits(word, 16, 5));
            let (f, register, index) = match bits(word, 22, 2) {
                0 => (Half, register & 15, high << 2 | low << 1 | register >> 4),
                2 => (Single, register, high << 1 | low),
                _ => (Double, register, high),
            };
            m = t.v[register as usize];
            let b = get(m, f.size(), index);
            let same = match op {
                Op::FmulElement => Op::Fmul,
                Op::FmulxElement => Op::Fmulx,
                _ if bit(word, 14) => Op::Fmls,
                _ => Op::Fmla,
            };
            for lane in 0..lanes(f.size()) {
                let (a, d) = (get(n, f.size(), lane), get(old, f.size(), lane));
                let Some(value) = binary(fp, same, f, a, b, d) else { return false };
                put(f, lane, value);
            }
        }
        _ if bits(word, 10, 2) == 2 => {
            // Two registers: bit 20 is set in half precision.
            let f = or_double(bit(word, 20));
            for lane in 0..lanes(f.size()) {
                let Some(value) = unary(fp, op, word, f, get(n, f.size(), lane)) else {
                    return false;
                };
                put(f, lane, value);
            }
        }
        _ => {
            // Three registers: bit 21 is clear in half precision.
            let f = or_double(!bit(word, 21));
            let (size, lanes) = (f.size(), lanes(f.size()));
            let pairs = matches!(
                op,
                Op::FaddPair | Op::FmaxPair | Op::FminPair | Op::FmaxnmPair | Op::FminnmPair
            );
            for lane in 0..lanes {
                let (a, b) = if !pairs {
                    (get(n, size, lane), get(m, size, lane))
                } else {
                    let (v, at) =
                        if lane < lanes / 2 { (n, 2 * lane) } else { (m, 2 * lane - lanes) };
                    (get(v, size, at), get(v, size, at + 1))
                };
                let Some(value) = binary(fp, op, f, a, b, get(old, size, lane)) else {
                    return false;
                };
                put(f, lane, value);
            }
        }
    }
    t.v[d] = result;
    true
}
