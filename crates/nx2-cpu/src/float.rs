//! Floating point as the processor does it, after the pseudocode of the Arm manual: every rounding mode, NaNs, flushing
//! of small numbers, and the flags. Numbers are their bits, in half, single or double precision.

/// Invalid operation, division by zero, overflow, underflow, not exact, and an input that was flushed: bits of FPSR.
const INVALID: u32 = 1;
const DIVISION: u32 = 1 << 1;
const OVERFLOW: u32 = 1 << 2;
const UNDERFLOW: u32 = 1 << 3;
const INEXACT: u32 = 1 << 4;
const FLUSHED: u32 = 1 << 7;

/// A precision.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    Half,
    Single,
    Double,
}

impl Format {
    /// Bits of a number.
    pub const fn size(self) -> u32 {
        match self {
            Self::Half => 16,
            Self::Single => 32,
            Self::Double => 64,
        }
    }
    /// Bits of the fraction.
    const fn fraction(self) -> u32 {
        match self {
            Self::Half => 10,
            Self::Single => 23,
            Self::Double => 52,
        }
    }
    const fn exponent(self) -> u32 {
        self.size() - 1 - self.fraction()
    }
    const fn bias(self) -> i32 {
        (1 << (self.exponent() - 1)) - 1
    }
    const fn max_exponent(self) -> u64 {
        (1 << self.exponent()) - 1
    }
    const fn sign(self, negative: bool) -> u64 {
        (negative as u64) << (self.size() - 1)
    }
    const fn infinity(self, negative: bool) -> u64 {
        self.sign(negative) | self.max_exponent() << self.fraction()
    }
    const fn quiet(self) -> u64 {
        1 << (self.fraction() - 1)
    }
    const fn default_nan(self) -> u64 {
        self.infinity(false) | self.quiet()
    }
    /// 1.5 or 2 to a power, as FRECPS and FRSQRTS need them.
    const fn small(self, exponent: i32, half: bool) -> u64 {
        ((self.bias() + exponent) as u64) << self.fraction() | if half { self.quiet() } else { 0 }
    }
}

/// How a number is made to fit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rounding {
    /// To the nearest, and to the even one of two.
    Even,
    /// Towards plus infinity.
    Up,
    /// Towards minus infinity.
    Down,
    Zero,
    /// To the nearest, and away from zero of two.
    Away,
    /// To zero, with the lowest bit set when something was lost.
    Odd,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Number {
    Zero,
    /// `mantissa` * 2^`exponent`. The lowest bit also stands for all that was lost below it.
    Finite {
        exponent: i32,
        mantissa: u128,
    },
    Infinity,
    Nan {
        signaling: bool,
    },
}
use Number::{Finite, Infinity, Nan, Zero};

type Signed = (bool, Number);

/// Whether a number is above (or away from) another, or cannot be compared.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Comparison {
    Less,
    Equal,
    Greater,
    Unordered,
}

/// FPCR, and the flags that operations raise.
pub struct Float {
    fpcr: u32,
    pub flags: u32,
    /// Half precision without infinity and NaN, which only conversions know.
    alternative_half: bool,
}

/// `value` >> `by`, with the lowest bit set when one was lost.
fn shift_right(value: u128, by: u32) -> u128 {
    if by == 0 {
        value
    } else if by > 127 {
        u128::from(value != 0)
    } else {
        value >> by | u128::from(value << (128 - by) != 0)
    }
}

/// The highest bit of a number that is not zero, as a power of two.
fn magnitude(exponent: i32, mantissa: u128) -> i32 {
    exponent + mantissa.ilog2() as i32
}

/// `mantissa` / 2^`by` as an integer, and whether something was lost.
fn round_off(mantissa: u128, by: i32, negative: bool, mode: Rounding) -> (u128, bool) {
    if by <= 0 {
        return (mantissa << -by, false);
    }
    // Two bits below the integer say all about the rest.
    let quarters = if by >= 2 { shift_right(mantissa, by as u32 - 2) } else { mantissa << 1 };
    let (integer, rest) = (quarters >> 2, quarters & 3);
    let up = match mode {
        Rounding::Even => rest == 3 || rest == 2 && integer & 1 == 1,
        Rounding::Away => rest >= 2,
        Rounding::Up => rest != 0 && !negative,
        Rounding::Down => rest != 0 && negative,
        Rounding::Zero => false,
        Rounding::Odd => rest != 0 && integer & 1 == 0,
    };
    (integer + u128::from(up), rest != 0)
}

impl Float {
    pub fn new(fpcr: u32) -> Self {
        Self { fpcr, flags: 0, alternative_half: false }
    }

    /// The rounding that FPCR asks for.
    pub fn mode(&self) -> Rounding {
        [Rounding::Even, Rounding::Up, Rounding::Down, Rounding::Zero]
            [(self.fpcr >> 22 & 3) as usize]
    }

    /// Whether FPCR has numbers below the normal ones replaced by zero.
    fn flushes(&self, f: Format) -> bool {
        self.fpcr >> (if f == Format::Half { 19 } else { 24 }) & 1 == 1
    }

    fn unpack(&mut self, f: Format, bits: u64) -> Signed {
        let negative = bits >> (f.size() - 1) & 1 == 1;
        let fraction = bits & ((1 << f.fraction()) - 1);
        let exponent = bits >> f.fraction() & f.max_exponent();
        let lowest = 1 - f.bias() - f.fraction() as i32;
        let number = if exponent == f.max_exponent() {
            if fraction == 0 { Infinity } else { Nan { signaling: fraction & f.quiet() == 0 } }
        } else if exponent == 0 {
            if fraction == 0 {
                Zero
            } else if self.flushes(f) {
                if f != Format::Half {
                    self.flags |= FLUSHED;
                }
                Zero
            } else {
                Finite { exponent: lowest, mantissa: fraction.into() }
            }
        } else {
            let mantissa = u128::from(fraction | 1 << f.fraction());
            Finite { exponent: lowest + exponent as i32 - 1, mantissa }
        };
        (negative, number)
    }

    fn invalid(&mut self, f: Format) -> u64 {
        self.flags |= INVALID;
        f.default_nan()
    }

    /// The result of an operation when one of its operands is a NaN: the first signaling one, or else the first.
    fn nan(&mut self, f: Format, operands: &[(u64, Signed)]) -> Option<u64> {
        let find = |wanted| {
            operands
                .iter()
                .find(|(_, (_, n))| *n == Nan { signaling: wanted })
                .map(|(bits, _)| *bits)
        };
        let bits = if let Some(bits) = find(true) {
            self.flags |= INVALID;
            bits
        } else {
            find(false)?
        };
        Some(if self.fpcr >> 25 & 1 == 1 { f.default_nan() } else { bits | f.quiet() })
    }

    /// Makes a number from its exact value.
    fn round(
        &mut self,
        f: Format,
        negative: bool,
        exponent: i32,
        mantissa: u128,
        mode: Rounding,
    ) -> u64 {
        if mantissa == 0 {
            return f.sign(negative);
        }
        let magnitude = magnitude(exponent, mantissa);
        let least = 1 - f.bias();
        if self.flushes(f) && magnitude < least {
            self.flags |= UNDERFLOW;
            return f.sign(negative);
        }
        let place = magnitude.max(least);
        let (integer, lost) =
            round_off(mantissa, place - f.fraction() as i32 - exponent, negative, mode);
        // The integer has the leading one of normal numbers, which counts the exponent up, as a carry does.
        let bits = u128::from((place - least) as u64) * (1 << f.fraction()) + integer;
        let alternative = f == Format::Half && self.alternative_half;
        if alternative && bits >= 1 << 15 {
            self.flags |= INVALID;
            return f.sign(negative) | 0x7fff;
        }
        if lost {
            self.flags |= INEXACT | if magnitude < least { UNDERFLOW } else { 0 };
        }
        if !alternative && bits >> f.fraction() >= f.max_exponent().into() {
            self.flags |= OVERFLOW | INEXACT;
            return self.too_large(f, negative, mode);
        }
        f.sign(negative) | bits as u64
    }

    fn too_large(&self, f: Format, negative: bool, mode: Rounding) -> u64 {
        let infinite = match mode {
            Rounding::Even | Rounding::Away => true,
            Rounding::Up => !negative,
            Rounding::Down => negative,
            Rounding::Zero | Rounding::Odd => false,
        };
        f.infinity(negative) - u64::from(!infinite)
    }

    /// The sum of two numbers that are not NaN or infinite.
    fn sum(&mut self, f: Format, a: Signed, b: Signed) -> u64 {
        let mode = self.mode();
        let (a, b) = match (a, b) {
            ((sign, Zero), (other, Zero)) => {
                return f.sign(if sign == other { sign } else { mode == Rounding::Down });
            }
            ((sign, Finite { exponent, mantissa }), (_, Zero))
            | ((_, Zero), (sign, Finite { exponent, mantissa })) => {
                return self.round(f, sign, exponent, mantissa, mode);
            }
            (
                (a_sign, Finite { exponent: a, mantissa: am }),
                (b_sign, Finite { exponent: b, mantissa: bm }),
            ) => ((a_sign, a, am), (b_sign, b, bm)),
            _ => unreachable!("NaNs and infinities were handled before"),
        };
        let (large, small) =
            if magnitude(a.1, a.2) >= magnitude(b.1, b.2) { (a, b) } else { (b, a) };
        // With the larger one's highest bit at 124 a sum fits, and what the smaller one loses is far below the result.
        let place = |(sign, exponent, mantissa): (bool, i32, u128)| {
            let up = mantissa.leading_zeros() - 3;
            (sign, exponent - up as i32, mantissa << up)
        };
        let (large, small) = (place(large), place(small));
        let shifted = shift_right(small.2, (large.1 - small.1) as u32);
        if large.0 == small.0 {
            self.round(f, large.0, large.1, large.2 + shifted, mode)
        } else if large.2 == shifted {
            f.sign(mode == Rounding::Down)
        } else {
            let negative = large.0 != (large.2 < shifted);
            self.round(f, negative, large.1, large.2.abs_diff(shifted), mode)
        }
    }

    pub fn add(&mut self, f: Format, a: u64, b: u64) -> u64 {
        let (x, y) = (self.unpack(f, a), self.unpack(f, b));
        if let Some(nan) = self.nan(f, &[(a, x), (b, y)]) {
            return nan;
        }
        match (x, y) {
            ((s, Infinity), (t, Infinity)) if s != t => self.invalid(f),
            ((s, Infinity), _) | (_, (s, Infinity)) => f.infinity(s),
            _ => self.sum(f, x, y),
        }
    }

    pub fn sub(&mut self, f: Format, a: u64, b: u64) -> u64 {
        let (x, mut y) = (self.unpack(f, a), self.unpack(f, b));
        if let Some(nan) = self.nan(f, &[(a, x), (b, y)]) {
            return nan;
        }
        y.0 = !y.0;
        match (x, y) {
            ((s, Infinity), (t, Infinity)) if s != t => self.invalid(f),
            ((s, Infinity), _) | (_, (s, Infinity)) => f.infinity(s),
            _ => self.sum(f, x, y),
        }
    }

    /// A product that is exact, or `None` for infinity times zero.
    fn product((s, x): Signed, (t, y): Signed) -> Option<Signed> {
        let number = match (x, y) {
            (Infinity, Zero) | (Zero, Infinity) => return None,
            (Infinity, _) | (_, Infinity) => Infinity,
            (Finite { exponent: a, mantissa: am }, Finite { exponent: b, mantissa: bm }) => {
                Finite { exponent: a + b, mantissa: am * bm }
            }
            _ => Zero,
        };
        Some((s != t, number))
    }

    fn finish(&mut self, f: Format, (negative, number): Signed) -> u64 {
        match number {
            Zero => f.sign(negative),
            Finite { exponent, mantissa } => {
                self.round(f, negative, exponent, mantissa, self.mode())
            }
            _ => f.infinity(negative),
        }
    }

    pub fn mul(&mut self, f: Format, a: u64, b: u64) -> u64 {
        let (x, y) = (self.unpack(f, a), self.unpack(f, b));
        if let Some(nan) = self.nan(f, &[(a, x), (b, y)]) {
            return nan;
        }
        match Self::product(x, y) {
            Some(product) => self.finish(f, product),
            None => self.invalid(f),
        }
    }

    /// FMULX: infinity times zero is 2.
    pub fn mul_extended(&mut self, f: Format, a: u64, b: u64) -> u64 {
        let (x, y) = (self.unpack(f, a), self.unpack(f, b));
        if let Some(nan) = self.nan(f, &[(a, x), (b, y)]) {
            return nan;
        }
        match Self::product(x, y) {
            Some(product) => self.finish(f, product),
            None => f.sign(x.0 != y.0) | f.small(1, false),
        }
    }

    pub fn div(&mut self, f: Format, a: u64, b: u64) -> u64 {
        let (x, y) = (self.unpack(f, a), self.unpack(f, b));
        if let Some(nan) = self.nan(f, &[(a, x), (b, y)]) {
            return nan;
        }
        let negative = x.0 != y.0;
        match (x.1, y.1) {
            (Infinity, Infinity) | (Zero, Zero) => self.invalid(f),
            (Infinity, _) => f.infinity(negative),
            (_, Zero) => {
                self.flags |= DIVISION;
                f.infinity(negative)
            }
            (Finite { exponent: a, mantissa: am }, Finite { exponent: b, mantissa: bm }) => {
                let up = am.leading_zeros();
                let (quotient, rest) = ((am << up) / bm, (am << up) % bm);
                let mantissa = quotient | u128::from(rest != 0);
                self.round(f, negative, a - up as i32 - b, mantissa, self.mode())
            }
            _ => f.sign(negative),
        }
    }

    pub fn sqrt(&mut self, f: Format, a: u64) -> u64 {
        let x = self.unpack(f, a);
        if let Some(nan) = self.nan(f, &[(a, x)]) {
            return nan;
        }
        match x {
            (negative, Zero) => f.sign(negative),
            (true, _) => self.invalid(f),
            (_, Finite { exponent, mantissa }) => {
                let up = mantissa.leading_zeros() & !1;
                let up = if (exponent - up as i32) % 2 == 0 { up } else { up - 1 };
                let value = mantissa << up;
                let root = value.isqrt();
                let sticky = u128::from(root * root != value);
                // One place more, so that what was lost is not taken for a bit of the root.
                let mantissa = root << 1 | sticky;
                self.round(f, false, (exponent - up as i32) / 2 - 1, mantissa, self.mode())
            }
            _ => f.infinity(false),
        }
    }

    /// `a` + `n` * `m`, rounded once.
    pub fn mul_add(&mut self, f: Format, a: u64, n: u64, m: u64) -> u64 {
        let (z, x, y) = (self.unpack(f, a), self.unpack(f, n), self.unpack(f, m));
        let product = Self::product(x, y);
        let nan = self.nan(f, &[(a, z), (n, x), (m, y)]);
        let Some(product) = product.filter(|_| nan.is_none()) else {
            let numbers = !matches!(x.1, Nan { .. }) && !matches!(y.1, Nan { .. });
            // Infinity times zero is invalid even when a quiet NaN would be added to it.
            return match (nan, z.1) {
                (Some(_), Nan { signaling: false }) if numbers && product.is_none() => {
                    self.invalid(f)
                }
                (Some(nan), _) => nan,
                (None, _) => self.invalid(f),
            };
        };
        match (z, product) {
            ((s, Infinity), (t, Infinity)) if s != t => self.invalid(f),
            ((s, Infinity), _) | (_, (s, Infinity)) => f.infinity(s),
            _ => self.sum(f, z, product),
        }
    }

    /// FRECPS, 2 - `a` * `b`, and FRSQRTS, (3 - `a` * `b`) / 2, rounded once.
    pub fn step(&mut self, f: Format, a: u64, b: u64, root: bool) -> u64 {
        let a = a ^ f.sign(true);
        let (x, y) = (self.unpack(f, a), self.unpack(f, b));
        if let Some(nan) = self.nan(f, &[(a, x), (b, y)]) {
            return nan;
        }
        let halved = i32::from(root);
        match Self::product(x, y) {
            None => f.small(1 - halved, root),
            Some((negative, Infinity)) => f.infinity(negative),
            Some((negative, number)) => {
                let number = match number {
                    Finite { exponent, mantissa } => {
                        Finite { exponent: exponent - halved, mantissa }
                    }
                    other => other,
                };
                let constant = Finite { exponent: -halved, mantissa: if root { 3 } else { 2 } };
                self.sum(f, (false, constant), (negative, number))
            }
        }
    }

    fn order((s, x): Signed, (t, y): Signed) -> Comparison {
        use std::cmp::Ordering;
        let size = |n| match n {
            Zero => (0, 0, 0),
            // From the highest bit down, and the mantissas are short enough to be put there.
            Finite { exponent, mantissa } => {
                (1, magnitude(exponent, mantissa), mantissa << mantissa.leading_zeros())
            }
            _ => (2, 0, 0),
        };
        let order = match (s, t) {
            _ if x == Zero && y == Zero => Ordering::Equal,
            (false, false) => size(x).cmp(&size(y)),
            (true, true) => size(y).cmp(&size(x)),
            (false, true) => Ordering::Greater,
            (true, false) => Ordering::Less,
        };
        match order {
            Ordering::Less => Comparison::Less,
            Ordering::Equal => Comparison::Equal,
            Ordering::Greater => Comparison::Greater,
        }
    }

    /// Compares two numbers. Any NaN is invalid when `strict`, and otherwise only a signaling one.
    pub fn compare(&mut self, f: Format, a: u64, b: u64, strict: bool) -> Comparison {
        let (x, y) = (self.unpack(f, a), self.unpack(f, b));
        let is_nan = |n: Signed| matches!(n.1, Nan { .. });
        if is_nan(x) || is_nan(y) {
            let signaling = Nan { signaling: true };
            if strict || x.1 == signaling || y.1 == signaling {
                self.flags |= INVALID;
            }
            return Comparison::Unordered;
        }
        Self::order(x, y)
    }

    /// FMAX, FMIN, and FMAXNM and FMINNM (`number`), which prefer a number to a quiet NaN.
    pub fn extreme(&mut self, f: Format, mut a: u64, mut b: u64, min: bool, number: bool) -> u64 {
        let quiet =
            |f: Format, v: u64| v & f.infinity(false) == f.infinity(false) && v & f.quiet() != 0;
        if number {
            match (quiet(f, a), quiet(f, b)) {
                (true, false) => a = f.infinity(!min),
                (false, true) => b = f.infinity(!min),
                _ => {}
            }
        }
        let (x, y) = (self.unpack(f, a), self.unpack(f, b));
        if let Some(nan) = self.nan(f, &[(a, x), (b, y)]) {
            return nan;
        }
        if x.1 == Zero && y.1 == Zero {
            return f.sign(if min { x.0 || y.0 } else { x.0 && y.0 });
        }
        let first = Self::order(x, y) == if min { Comparison::Less } else { Comparison::Greater };
        let (bits, chosen) = if first { (a, x) } else { (b, y) };
        if chosen.1 == Zero { f.sign(chosen.0) } else { bits }
    }

    /// Rounds to an integer in the same format.
    pub fn round_to_integer(&mut self, f: Format, a: u64, mode: Rounding, exact: bool) -> u64 {
        let x = self.unpack(f, a);
        if let Some(nan) = self.nan(f, &[(a, x)]) {
            return nan;
        }
        match x {
            (negative, Zero) => f.sign(negative),
            (negative, Finite { exponent, mantissa }) if exponent < 0 => {
                let (integer, lost) = round_off(mantissa, -exponent, negative, mode);
                if lost && exact {
                    self.flags |= INEXACT;
                }
                let flags = self.flags;
                let result = self.round(f, negative, 0, integer, Rounding::Zero);
                self.flags = flags;
                result
            }
            _ => a,
        }
    }

    /// To an integer of `size` bits with `fraction` of them behind the point.
    pub fn fixed_of(
        &mut self,
        f: Format,
        a: u64,
        size: u32,
        fraction: u32,
        unsigned: bool,
        mode: Rounding,
    ) -> u64 {
        let (negative, number) = self.unpack(f, a);
        let (low, high) = if unsigned {
            (0, (1 << size) - 1)
        } else {
            (-1_i128 << (size - 1), (1 << (size - 1)) - 1)
        };
        let mask = u64::MAX >> (64 - size);
        let (value, lost) = match number {
            Zero => (0, false),
            Nan { .. } => {
                self.flags |= INVALID;
                return 0;
            }
            Finite { exponent, mantissa }
                if magnitude(exponent, mantissa) + (fraction as i32) < 66 =>
            {
                let (integer, lost) =
                    round_off(mantissa, -(exponent + fraction as i32), negative, mode);
                (if negative { -(integer as i128) } else { integer as i128 }, lost)
            }
            _ => (if negative { i128::MIN } else { i128::MAX }, false),
        };
        let result = value.clamp(low, high);
        if result != value {
            self.flags |= INVALID;
        } else if lost {
            self.flags |= INEXACT;
        }
        result as u64 & mask
    }

    /// From an integer with `fraction` bits behind the point.
    pub fn of_fixed(&mut self, f: Format, value: i128, fraction: u32) -> u64 {
        self.round(f, value < 0, -(fraction as i32), value.unsigned_abs(), self.mode())
    }

    /// From one precision to another.
    pub fn convert(&mut self, from: Format, to: Format, a: u64, mode: Rounding) -> u64 {
        // Flushing of half precision does not count here, and the alternative format has no NaN and no infinity.
        let (fpcr, half) = (self.fpcr, Format::Half);
        self.fpcr &= !(1 << 19);
        let alternative = fpcr >> 26 & 1 == 1;
        self.alternative_half = alternative;
        let x = if alternative && from == half && a >> 10 & 31 == 31 {
            let mantissa = u128::from(a & 0x3ff | 1 << 10);
            (a >> 15 & 1 == 1, Finite { exponent: 6, mantissa })
        } else {
            self.unpack(from, a)
        };
        let (negative, number) = x;
        let result = match number {
            Nan { signaling } => {
                let lost = alternative && to == half;
                if signaling || lost {
                    self.flags |= INVALID;
                }
                if lost {
                    to.sign(negative)
                } else if fpcr >> 25 & 1 == 1 {
                    to.default_nan()
                } else {
                    let payload = (a & ((1 << from.fraction()) - 1)) << (52 - from.fraction());
                    to.infinity(negative) | to.quiet() | payload >> (52 - to.fraction())
                }
            }
            Infinity if alternative && to == half => {
                self.flags |= INVALID;
                to.sign(negative) | 0x7fff
            }
            Infinity => to.infinity(negative),
            Zero => to.sign(negative),
            Finite { exponent, mantissa } => self.round(to, negative, exponent, mantissa, mode),
        };
        self.fpcr = fpcr;
        self.alternative_half = false;
        result
    }

    /// FRECPE: 1 / `a` with eight bits.
    pub fn reciprocal_estimate(&mut self, f: Format, a: u64) -> u64 {
        let x = self.unpack(f, a);
        if let Some(nan) = self.nan(f, &[(a, x)]) {
            return nan;
        }
        let (negative, number) = x;
        let Finite { exponent, mantissa } = number else {
            return if number == Infinity {
                f.sign(negative)
            } else {
                self.flags |= DIVISION;
                f.infinity(negative)
            };
        };
        let magnitude = magnitude(exponent, mantissa);
        if magnitude < -f.bias() - 1 {
            self.flags |= OVERFLOW | INEXACT;
            return self.too_large(f, negative, self.mode());
        }
        if self.flushes(f) && magnitude >= f.bias() - 1 {
            self.flags |= UNDERFLOW;
            return f.sign(negative);
        }
        // The leading one and eight bits after it.
        let scaled = (mantissa << mantissa.leading_zeros() >> 119) as u32;
        let estimate = u64::from(reciprocal(scaled) & 0xff | 0x100) << 44;
        // 1 / 1.x is below one, and so the exponent is one less.
        let result = -magnitude - 1 + f.bias();
        let fraction = match result {
            0 => estimate >> 1,
            -1 => estimate >> 2,
            _ => estimate & !(1 << 52),
        };
        f.sign(negative) | (result.max(0) as u64) << f.fraction() | fraction >> (52 - f.fraction())
    }

    /// FRSQRTE: 1 / the root of `a` with eight bits.
    pub fn root_estimate(&mut self, f: Format, a: u64) -> u64 {
        let x = self.unpack(f, a);
        if let Some(nan) = self.nan(f, &[(a, x)]) {
            return nan;
        }
        match x {
            (negative, Zero) => {
                self.flags |= DIVISION;
                f.infinity(negative)
            }
            (true, _) => self.invalid(f),
            (_, Finite { exponent, mantissa }) => {
                let magnitude = magnitude(exponent, mantissa);
                let top = (mantissa << mantissa.leading_zeros() >> 119) as u32;
                // Between 1/4 and 1, so that the rest of the exponent is even.
                let scaled = if (magnitude + f.bias()) % 2 == 0 { top } else { top >> 1 };
                let estimate = u64::from(reciprocal_root(scaled) & 0xff) << 44;
                let result = (3 * f.bias() - 1 - (magnitude + f.bias())) >> 1;
                (result as u64) << f.fraction() | estimate >> (52 - f.fraction())
            }
            _ => 0,
        }
    }

    /// FRECPX: the exponent turned over, and no fraction.
    pub fn reciprocal_exponent(&mut self, f: Format, a: u64) -> u64 {
        let x = self.unpack(f, a);
        if let Some(nan) = self.nan(f, &[(a, x)]) {
            return nan;
        }
        let exponent = a >> f.fraction() & f.max_exponent();
        let exponent =
            if exponent == 0 { f.max_exponent() - 1 } else { !exponent & f.max_exponent() };
        a & f.sign(true) | exponent << f.fraction()
    }
}

/// Precomputed `reciprocal_root` lookup table for `a` in `128..512`.
const RECIP_ROOT_TABLE: [u16; 384] = {
    let mut table = [0u16; 384];
    let mut idx = 0usize;
    while idx < 384 {
        let a = (idx + 128) as u64;
        let scaled = if a < 256 { 2 * a + 1 } else { ((a >> 1 << 1) + 1) * 2 };
        let mut b = 512u64;
        while scaled * (b + 1) * (b + 1) < 1 << 28 {
            b += 1;
        }
        table[idx] = ((b as u32).div_ceil(2)) as u16;
        idx += 1;
    }
    table
};

/// The estimate of 1 / x: `a` is x * 512 for x from 1/2 to 1, and the result is from 256 to 511.
#[must_use]
pub const fn reciprocal(a: u32) -> u32 {
    ((1_u32 << 19) / (2 * a + 1)).div_ceil(2)
}

/// The estimate of 1 / the root of x: `a` is x * 512 for x from 1/4 to 1, and the result is from 256 to 511.
#[must_use]
pub const fn reciprocal_root(a: u32) -> u32 {
    RECIP_ROOT_TABLE[(a - 128) as usize] as u32
}
