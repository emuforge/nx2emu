//! Integer operations on vectors, after the pseudocode of the Arm manual. An element is an `i128`, so that no sum or
//! product overflows before the operation says what happens to it.

use super::{bit, bits};
use crate::{Op, ThreadContext};

/// QC in FPSR: something was saturated.
const SATURATED: u32 = 1 << 27;

const fn ones(size: u32) -> u128 {
    u128::MAX >> (128 - size)
}

/// Element `n` of `size` bits, without a sign.
pub fn get(v: u128, size: u32, n: u32) -> u64 {
    (v >> (size * n) & ones(size)) as u64
}

/// Element `n` as a number.
fn int(v: u128, size: u32, n: u32, unsigned: bool) -> i128 {
    let value = i128::from(get(v, size, n));
    if unsigned || value >> (size - 1) == 0 { value } else { value - (1 << size) }
}

/// Puts the low bits of `value` into element `n`, which has to be zero.
fn put(v: &mut u128, size: u32, n: u32, value: i128) {
    *v |= (value as u128 & ones(size)) << (size * n);
}

fn saturate(value: i128, size: u32, unsigned: bool, saturated: &mut bool) -> i128 {
    let (low, high) =
        if unsigned { (0, (1 << size) - 1) } else { (-1 << (size - 1), (1 << (size - 1)) - 1) };
    let result = value.clamp(low, high);
    *saturated |= result != value;
    result
}

/// To the left by `by`, or to the right when it is negative. Wide enough that it can be saturated after.
fn shift(value: i128, by: i32, size: u32, round: bool) -> i128 {
    if by >= size as i32 {
        value.signum() << 64
    } else if by >= 0 {
        value << by
    } else {
        // Elements have at most 64 bits, so nothing changes from there on.
        let by = by.unsigned_abs().min(100);
        (value + if round { 1 << (by - 1) } else { 0 }) >> by
    }
}

fn polynomial_product(a: u64, b: u64) -> u128 {
    (0..64).filter(|n| b >> n & 1 == 1).fold(0, |sum, n| sum ^ u128::from(a) << n)
}

fn truth(value: bool) -> i128 {
    -i128::from(value)
}

/// The operands of an instruction, and where its elements are.
struct Fields {
    d: usize,
    n: u128,
    m: u128,
    old: u128,
    /// U: mostly "without a sign".
    u: bool,
    /// Q in a vector instruction: the whole register, or the upper half for narrow elements.
    q: bool,
    scalar: bool,
    /// Bits of an element.
    size: u32,
}

impl Fields {
    fn new(t: &ThreadContext, word: u32) -> Self {
        let scalar = bit(word, 28) && bit(word, 30);
        let d = bits(word, 0, 5) as usize;
        Self {
            d,
            n: t.v[bits(word, 5, 5) as usize],
            m: t.v[bits(word, 16, 5) as usize],
            old: t.v[d],
            u: bit(word, 29),
            q: bit(word, 30) && !scalar,
            scalar,
            size: 8 << bits(word, 22, 2),
        }
    }

    /// How many elements of `size` bits there are.
    fn lanes(&self, size: u32) -> u32 {
        if self.scalar { 1 } else { (if self.q { 128 } else { 64 }) / size }
    }

    /// Makes each element from those of the two operands and what was there.
    fn each(&self, unsigned: bool, mut f: impl FnMut(i128, i128, i128) -> i128) -> u128 {
        let mut result = 0;
        for n in 0..self.lanes(self.size) {
            let [a, b, d] = [self.n, self.m, self.old].map(|v| int(v, self.size, n, unsigned));
            put(&mut result, self.size, n, f(a, b, d));
        }
        result
    }

    /// Makes each element from two next to each other, first of one operand and then of the other.
    fn pairs(&self, f: impl Fn(i128, i128) -> i128) -> u128 {
        let mut result = 0;
        let lanes = self.lanes(self.size);
        for n in 0..lanes {
            let (v, n_in) = if n < lanes / 2 { (self.n, 2 * n) } else { (self.m, 2 * n - lanes) };
            let [a, b] = [n_in, n_in + 1].map(|n| int(v, self.size, n, self.u));
            put(&mut result, self.size, n, f(a, b));
        }
        result
    }

    /// Makes elements of twice the size from half of the operands' elements.
    fn long(&self, unsigned: bool, mut f: impl FnMut(i128, i128, i128) -> i128) -> u128 {
        let mut result = 0;
        let lanes = if self.scalar { 1 } else { 64 / self.size };
        let first = if self.q { lanes } else { 0 };
        for n in 0..lanes {
            let [a, b] = [self.n, self.m].map(|v| int(v, self.size, first + n, unsigned));
            let d = int(self.old, 2 * self.size, n, unsigned);
            put(&mut result, 2 * self.size, n, f(a, b, d));
        }
        result
    }

    /// Makes half of the elements from elements of twice the size.
    fn narrow(&self, unsigned: bool, mut f: impl FnMut(i128, i128) -> i128) -> u128 {
        let lanes = if self.scalar { 1 } else { 64 / self.size };
        let (mut result, first) = if self.q { (self.old & ones(64), lanes) } else { (0, 0) };
        for n in 0..lanes {
            let [a, b] = [self.n, self.m].map(|v| int(v, 2 * self.size, n, unsigned));
            put(&mut result, self.size, first + n, f(a, b));
        }
        result
    }

    /// Sets the second operand to one element of a register, everywhere.
    fn by_element(&mut self, t: &ThreadContext, word: u32) {
        let (high, low, m) = (bits(word, 11, 1), bits(word, 21, 1), bits(word, 16, 5));
        let (register, index) = if self.size == 16 {
            (m & 15, high << 2 | low << 1 | m >> 4)
        } else {
            (m, high << 1 | low)
        };
        let element = get(t.v[register as usize], self.size, index).into();
        self.m = 0;
        for n in 0..128 / self.size {
            put(&mut self.m, self.size, n, element);
        }
    }
}

/// The constant of MOVI, MVNI, ORR, BIC and FMOV.
fn modified_immediate(word: u32) -> u64 {
    let byte = u64::from(bits(word, 16, 3) << 5 | bits(word, 5, 5));
    let (mode, op) = (bits(word, 12, 4), bit(word, 29));
    let twice = |v: u64| v | v << 32;
    let four = |v: u64| twice(v | v << 16);
    // The sign, the exponent's top bit and its copies, and six bits more.
    let float = |copies: u32, rest: u32| {
        let exponent = byte >> 6 & 1;
        let upper = (exponent ^ 1) << copies | (exponent * ((1 << copies) - 1));
        ((byte >> 7) << (copies + 1) | upper) << (6 + rest) | (byte & 0x3f) << rest
    };
    let value = match mode {
        0..=7 => twice(byte << (8 * (mode >> 1))),
        8..=11 => four(byte << (8 * (mode >> 1 & 1))),
        12 => twice(byte << 8 | 0xff),
        13 => twice(byte << 16 | 0xffff),
        14 if op => (0..8).filter(|n| byte >> n & 1 == 1).map(|n| 0xff << (8 * n)).sum(),
        14 => four(byte | byte << 8),
        _ if bit(word, 11) => four(float(2, 6)),
        _ if op => float(8, 48),
        _ => twice(float(5, 19)),
    };
    if op && mode < 14 { !value } else { value }
}

/// Does `op` when it is one of the operations here, and says whether it was.
pub fn execute(t: &mut ThreadContext, op: Op, word: u32) -> bool {
    let mut f = Fields::new(t, word);
    let (u, size) = (f.u, f.size);
    let mut saturated = false;
    let q = &mut saturated;
    let result = match op {
        Op::Hadd => f.each(u, |a, b, _| (a + b) >> 1),
        Op::Rhadd => f.each(u, |a, b, _| (a + b + 1) >> 1),
        Op::Hsub => f.each(u, |a, b, _| (a - b) >> 1),
        Op::Qadd => f.each(u, |a, b, _| saturate(a + b, size, u, q)),
        Op::Qsub => f.each(u, |a, b, _| saturate(a - b, size, u, q)),
        Op::Cmgt => f.each(u, |a, b, _| truth(a > b)),
        Op::Cmge => f.each(u, |a, b, _| truth(a >= b)),
        Op::Shl => f.each(u, |a, b, _| shift(a, (b as i8).into(), size, false)),
        Op::Rshl => f.each(u, |a, b, _| shift(a, (b as i8).into(), size, true)),
        Op::Qshl => {
            f.each(u, |a, b, _| saturate(shift(a, (b as i8).into(), size, false), size, u, q))
        }
        Op::Qrshl => {
            f.each(u, |a, b, _| saturate(shift(a, (b as i8).into(), size, true), size, u, q))
        }
        Op::MaxInt => f.each(u, |a, b, _| a.max(b)),
        Op::MinInt => f.each(u, |a, b, _| a.min(b)),
        Op::Abd => f.each(u, |a, b, _| (a - b).abs()),
        Op::Aba => f.each(u, |a, b, d| d + (a - b).abs()),
        Op::AddSub => f.each(u, |a, b, _| if u { a - b } else { a + b }),
        Op::CmtstCmeq => f.each(u, |a, b, _| truth(if u { a == b } else { a & b != 0 })),
        Op::MlaMls => f.each(true, |a, b, d| if u { d - a * b } else { d + a * b }),
        Op::Mul => f.each(false, |a, b, _| a * b),
        Op::Pmul => f.each(true, |a, b, _| polynomial_product(a as u64, b as u64) as i128),
        Op::AddPair => f.pairs(|a, b| a + b),
        Op::MaxPair => f.pairs(i128::max),
        Op::MinPair => f.pairs(i128::min),
        Op::Logic => {
            let (n, m, d) = (f.n, f.m, f.old);
            let value = match (u, bits(word, 22, 2)) {
                (false, 0) => n & m,
                (false, 1) => n & !m,
                (false, 2) => n | m,
                (false, _) => n | !m,
                (true, 0) => n ^ m,
                (true, 1) => m ^ (m ^ n) & d,
                (true, 2) => d ^ (d ^ n) & m,
                (true, _) => d ^ (d ^ n) & !m,
            };
            value & ones(if f.q { 128 } else { 64 })
        }
        Op::Qdmulh | Op::QdmulhElement => {
            let round = if op == Op::Qdmulh {
                u
            } else {
                f.by_element(t, word);
                bit(word, 12)
            };
            let half = if round { 1 << (size - 1) } else { 0 };
            f.each(false, |a, b, _| saturate((2 * a * b + half) >> size, size, false, q))
        }
        Op::Qrdmlah | Op::QrdmlahElement => {
            let subtract = if op == Op::Qrdmlah {
                bit(word, 11)
            } else {
                f.by_element(t, word);
                bit(word, 13)
            };
            f.each(false, |a, b, d| {
                let product = if subtract { -2 * a * b } else { 2 * a * b };
                saturate(((d << size) + product + (1 << (size - 1))) >> size, size, false, q)
            })
        }
        Op::Dot | Op::DotElement => {
            f.size = 32;
            if op == Op::DotElement {
                f.by_element(t, word);
            }
            let mut result = 0;
            for n in 0..f.lanes(32) {
                let sum =
                    (4 * n..4 * n + 4).map(|n| int(f.n, 8, n, u) * int(f.m, 8, n, u)).sum::<i128>();
                put(&mut result, 32, n, int(f.old, 32, n, true) + sum);
            }
            result
        }

        Op::AddSubLong => f.long(u, |a, b, _| if bit(word, 13) { a - b } else { a + b }),
        Op::AddSubWide => {
            let wide = f.n;
            let mut n = 0;
            f.long(u, |_, b, _| {
                let a = int(wide, 2 * size, n, u);
                n += 1;
                if bit(word, 13) { a - b } else { a + b }
            })
        }
        Op::AddSubHighNarrow => {
            let half = if u { 1 << (size - 1) } else { 0 };
            f.narrow(true, |a, b| ((if bit(word, 13) { a - b } else { a + b }) + half) >> size)
        }
        Op::AbalAbdl => f.long(u, |a, b, d| (a - b).abs() + if bit(word, 13) { 0 } else { d }),
        Op::MlalMlsl | Op::MlalMlslElement => {
            let subtract = if op == Op::MlalMlsl {
                bit(word, 13)
            } else {
                f.by_element(t, word);
                bit(word, 14)
            };
            f.long(u, |a, b, d| if subtract { d - a * b } else { d + a * b })
        }
        Op::Mull => f.long(u, |a, b, _| a * b),
        Op::MullElement => {
            f.by_element(t, word);
            f.long(u, |a, b, _| a * b)
        }
        Op::Qdmlal | Op::QdmlalElement => {
            let subtract = if op == Op::Qdmlal {
                bit(word, 13)
            } else {
                f.by_element(t, word);
                bit(word, 14)
            };
            f.long(false, |a, b, d| {
                let product = saturate(2 * a * b, 2 * size, false, q);
                saturate(if subtract { d - product } else { d + product }, 2 * size, false, q)
            })
        }
        Op::Qdmull | Op::QdmullElement => {
            if op == Op::QdmullElement {
                f.by_element(t, word);
            }
            f.long(false, |a, b, _| saturate(2 * a * b, 2 * size, false, q))
        }
        Op::Pmull if size == 64 => {
            let half = u32::from(f.q);
            polynomial_product(get(f.n, 64, half), get(f.m, 64, half))
        }
        Op::Pmull => f.long(true, |a, b, _| polynomial_product(a as u64, b as u64) as i128),
        Op::MlaMlsElement => {
            f.by_element(t, word);
            f.each(true, |a, b, d| if bit(word, 14) { d - a * b } else { d + a * b })
        }
        Op::MulElement => {
            f.by_element(t, word);
            f.each(true, |a, b, _| a * b)
        }

        Op::Rev64 | Op::Rev32Vector | Op::Rev16Vector => {
            let group = match op {
                Op::Rev64 => 64,
                Op::Rev32Vector => 32,
                _ => 16,
            } / size;
            let mut result = 0;
            for n in 0..f.lanes(size) {
                put(&mut result, size, n ^ (group - 1), get(f.n, size, n).into());
            }
            result
        }
        Op::AddLongPair | Op::AdalpPair => {
            let mut result = 0;
            for n in 0..f.lanes(2 * size) {
                let sum = int(f.n, size, 2 * n, u) + int(f.n, size, 2 * n + 1, u);
                let old = if op == Op::AdalpPair { int(f.old, 2 * size, n, u) } else { 0 };
                put(&mut result, 2 * size, n, old + sum);
            }
            result
        }
        // One of the two numbers has a sign, and the result is of the other kind for USQADD.
        Op::QaddOther => {
            let mut result = 0;
            for n in 0..f.lanes(size) {
                let sum = int(f.n, size, n, !u) + int(f.old, size, n, u);
                put(&mut result, size, n, saturate(sum, size, u, q));
            }
            result
        }
        Op::ClsClz => f.each(true, |a, _, _| {
            let top = 64 - size;
            let value = (a as u64) << top;
            i128::from(if u {
                value.leading_zeros().min(size)
            } else {
                ((value ^ (value as i64 >> 63) as u64).leading_zeros()).min(size) - 1
            })
        }),
        Op::Cnt => f.each(true, |a, _, _| a.count_ones().into()),
        Op::Not => !f.n & ones(if f.q { 128 } else { 64 }),
        Op::RbitVector => {
            f.size = 8;
            f.each(true, |a, _, _| (a as u8).reverse_bits().into())
        }
        Op::QabsQneg => {
            f.each(false, |a, _, _| saturate(if u { -a } else { a.abs() }, size, false, q))
        }
        Op::AbsNeg => f.each(false, |a, _, _| if u { -a } else { a.abs() }),
        Op::CmgtCmgeZero => f.each(false, |a, _, _| truth(if u { a >= 0 } else { a > 0 })),
        Op::CmeqCmleZero => f.each(false, |a, _, _| truth(if u { a <= 0 } else { a == 0 })),
        Op::CmltZero => f.each(false, |a, _, _| truth(a < 0)),
        Op::Xtn => f.narrow(true, |a, _| a),
        Op::Qxtn => f.narrow(u, |a, _| saturate(a, size, u, q)),
        Op::Qxtun => f.narrow(false, |a, _| saturate(a, size, true, q)),
        Op::Shll => f.long(true, |a, _, _| a << size),
        Op::AddLongAcross | Op::AddAcross | Op::MaxAcross | Op::MinAcross => {
            let all = (0..f.lanes(size)).map(|n| int(f.n, size, n, u));
            let (value, size) = match op {
                Op::AddLongAcross => (all.sum(), 2 * size),
                Op::AddAcross => (all.sum(), size),
                Op::MaxAcross => (all.max().unwrap_or(0), size),
                _ => (all.min().unwrap_or(0), size),
            };
            let mut result = 0;
            put(&mut result, size, 0, value);
            result
        }
        Op::AddpScalar => get(f.n, 64, 0).wrapping_add(get(f.n, 64, 1)).into(),

        Op::DupElement | Op::DupScalar | Op::DupGeneral => {
            let place = bits(word, 16, 5);
            f.size = 8 << place.trailing_zeros();
            let value = if op == Op::DupGeneral {
                t.x(bits(word, 5, 5))
            } else {
                get(f.n, f.size, place >> (place.trailing_zeros() + 1))
            };
            f.each(true, |_, _, _| value.into())
        }
        Op::Smov | Op::Umov => {
            let place = bits(word, 16, 5);
            let size = 8 << place.trailing_zeros();
            let value = int(f.n, size, place >> (place.trailing_zeros() + 1), op == Op::Umov);
            let mask = if f.q { u64::MAX } else { 0xffff_ffff };
            t.set_x(f.d as u32, value as u64 & mask);
            return true;
        }
        Op::InsGeneral | Op::InsElement => {
            let place = bits(word, 16, 5);
            let scale = place.trailing_zeros();
            let size = 8 << scale;
            let value = if op == Op::InsGeneral {
                t.x(bits(word, 5, 5))
            } else {
                get(f.n, size, bits(word, 11, 4) >> scale)
            };
            let to = place >> (scale + 1);
            let mut result = f.old & !(ones(size) << (size * to));
            put(&mut result, size, to, value.into());
            result
        }
        Op::Ext => {
            let by = 8 * bits(word, 11, 4);
            if f.q {
                f.n >> by | f.m.checked_shl(128 - by).unwrap_or(0)
            } else {
                (f.n & ones(64) | f.m << 64) >> by & ones(64)
            }
        }
        Op::Table => {
            f.size = 8;
            let count = bits(word, 13, 2) + 1;
            let first = bits(word, 5, 5);
            let keep = bit(word, 12);
            let mut result = 0;
            for n in 0..f.lanes(8) {
                let index = get(f.m, 8, n) as u32;
                let value = if index < 16 * count {
                    get(t.v[((first + index / 16) % 32) as usize], 8, index % 16)
                } else if keep {
                    get(f.old, 8, n)
                } else {
                    0
                };
                put(&mut result, 8, n, value.into());
            }
            result
        }
        Op::Uzp | Op::Trn | Op::Zip => {
            let (part, lanes) = (bits(word, 14, 1), f.lanes(size));
            let mut result = 0;
            for n in 0..lanes {
                let (second, from) = match op {
                    Op::Uzp => (2 * n >= lanes, (2 * n) % lanes + part),
                    Op::Trn => (n % 2 == 1, n / 2 * 2 + part),
                    _ => (n % 2 == 1, n / 2 + part * lanes / 2),
                };
                let source = if second { f.m } else { f.n };
                put(&mut result, size, n, get(source, size, from).into());
            }
            result
        }
        Op::ModifiedImm => {
            let value = u128::from(modified_immediate(word));
            let value = if f.q { value | value << 64 } else { value };
            let mode = bits(word, 12, 4);
            let old = f.old & ones(if f.q { 128 } else { 64 });
            match (mode < 12 && mode & 1 == 1, u) {
                (false, _) => value,
                (true, false) => old | value,
                (true, true) => old & value,
            }
        }

        Op::ShrImm
        | Op::SraImm
        | Op::RshrImm
        | Op::RsraImm
        | Op::Sri
        | Op::ShlSli
        | Op::Qshlu
        | Op::QshlImm
        | Op::Shrn
        | Op::Qshrun
        | Op::Qshrn
        | Op::Shll2 => {
            let number = bits(word, 16, 7);
            // The top bit that is set says how large the elements are.
            let size = 1 << number.ilog2();
            f.size = size;
            let (right, left) = (-((2 * size).wrapping_sub(number) as i32), number - size);
            let shifted = |a, round| shift(a, right, 2 * size, round);
            match op {
                Op::ShrImm => f.each(u, |a, _, _| shifted(a, false)),
                Op::SraImm => f.each(u, |a, _, d| d + shifted(a, false)),
                Op::RshrImm => f.each(u, |a, _, _| shifted(a, true)),
                Op::RsraImm => f.each(u, |a, _, d| d + shifted(a, true)),
                Op::Sri => f.each(true, |a, _, d| {
                    let kept = ((1 << size) - 1) ^ shifted((1 << size) - 1, false);
                    d & kept | shifted(a, false)
                }),
                Op::ShlSli => {
                    f.each(true, |a, _, d| a << left | if u { d & ((1 << left) - 1) } else { 0 })
                }
                Op::Qshlu => f.each(false, |a, _, _| saturate(a << left, size, true, q)),
                Op::QshlImm => f.each(u, |a, _, _| saturate(a << left, size, u, q)),
                Op::Shrn => f.narrow(true, |a, _| shifted(a, bit(word, 11))),
                Op::Qshrun => {
                    f.narrow(false, |a, _| saturate(shifted(a, bit(word, 11)), size, true, q))
                }
                Op::Qshrn => f.narrow(u, |a, _| saturate(shifted(a, bit(word, 11)), size, u, q)),
                _ => f.long(u, |a, _, _| a << left),
            }
        }
        _ => return false,
    };
    if saturated {
        t.fpsr |= SATURATED;
    }
    t.v[f.d] = result;
    true
}
