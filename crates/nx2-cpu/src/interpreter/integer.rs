//! Data processing on X and W registers, after the pseudocode of the Arm manual.

use super::{bit, bits, condition, sign_extend};
use crate::{Op, ThreadContext};

const N: u32 = 1 << 31;
const Z: u32 = 1 << 30;
const C: u32 = 1 << 29;
const V: u32 = 1 << 28;

/// `a` + `b` + `carry` in 64 or 32 bits, and its flags.
pub fn add_with_carry(a: u64, b: u64, carry: bool, wide: bool) -> (u64, u32) {
    let size = if wide { 64 } else { 32 };
    let (a, b) = (truncate(a, wide), truncate(b, wide));
    let unsigned = u128::from(a) + u128::from(b) + u128::from(carry);
    let signed = i128::from(sign_extend(a, size) as i64)
        + i128::from(sign_extend(b, size) as i64)
        + i128::from(carry);
    let result = truncate(unsigned as u64, wide);
    let mut flags = sign_and_zero(result, wide);
    if unsigned >> size != 0 {
        flags |= C;
    }
    if i128::from(sign_extend(result, size) as i64) != signed {
        flags |= V;
    }
    (result, flags)
}

fn sign_and_zero(result: u64, wide: bool) -> u32 {
    let negative = result >> (if wide { 63 } else { 31 }) & 1 == 1;
    (if negative { N } else { 0 }) | (if result == 0 { Z } else { 0 })
}

fn truncate(value: u64, wide: bool) -> u64 {
    if wide { value } else { value & 0xffff_ffff }
}

/// LSL, LSR, ASR or ROR by less than the size.
fn shift(value: u64, kind: u32, by: u32, wide: bool) -> u64 {
    if wide {
        match kind {
            0 => value << by,
            1 => value >> by,
            2 => (value as i64 >> by) as u64,
            _ => value.rotate_right(by),
        }
    } else {
        let value = value as u32;
        u64::from(match kind {
            0 => value << by,
            1 => value >> by,
            2 => (value as i32 >> by) as u32,
            _ => value.rotate_right(by),
        })
    }
}

/// UXTB to SXTX of a register, then a shift to the left.
pub fn extend(value: u64, option: u32, by: u32) -> u64 {
    let size = 8 << (option & 3);
    let value =
        if option & 4 != 0 { sign_extend(value, size) } else { value & (u64::MAX >> (64 - size)) };
    value << by
}

/// The mask of a logical immediate.
fn bit_mask(word: u32) -> u64 {
    let (n, rotate, ones) = (bits(word, 22, 1), bits(word, 16, 6), bits(word, 10, 6));
    let length = 31 - (n << 6 | (!ones & 0x3f)).leading_zeros();
    let size = 1 << length;
    let (ones, rotate) = (ones & (size - 1), rotate & (size - 1));
    let element = u64::MAX >> (63 - ones);
    let mut mask = element;
    let mut filled = size;
    while filled < 64 {
        mask |= mask << filled;
        filled *= 2;
    }
    // Each copy of the element is turned by itself, and turning them all at once does the same.
    mask.rotate_right(rotate)
}

/// The bits of the first operand that SBFM, BFM and UBFM move, and how they fill the rest.
fn bitfield(word: u32, wide: bool, source: u64, old: u64) -> u64 {
    let size = if wide { 64 } else { 32 };
    let (r, s) = (bits(word, 16, 6), bits(word, 10, 6));
    let (length, from, to) = if s >= r { (s - r + 1, r, 0) } else { (s + 1, 0, size - r) };
    let ones = u64::MAX >> (64 - length);
    let field = source >> from & ones;
    match bits(word, 29, 2) {
        0 => sign_extend(field, length) << to,
        1 => old & !(ones << to) | field << to,
        _ => field << to,
    }
}

fn crc32(mut crc: u32, value: u64, bytes: u32, castagnoli: bool) -> u32 {
    let polynomial = if castagnoli { 0x82f6_3b78 } else { 0xedb8_8320 };
    for n in 0..8 * bytes {
        let feed = (crc ^ (value >> n) as u32) & 1;
        crc = crc >> 1 ^ if feed == 1 { polynomial } else { 0 };
    }
    crc
}

/// Does `op` when it is one of the operations here, and says whether it was.
#[inline(always)] // Most instructions are here, and a call costs 4% of all time.
pub fn execute(t: &mut ThreadContext, op: Op, word: u32) -> bool {
    let wide = bit(word, 31);
    let size = if wide { 64 } else { 32 };
    let (d, n, m) = (bits(word, 0, 5), bits(word, 5, 5), bits(word, 16, 5));
    let value = match op {
        Op::Adr => {
            // Bit 31 says that it is ADRP, and the address has 64 bits in both.
            let offset = sign_extend(u64::from(bits(word, 5, 19) << 2 | bits(word, 29, 2)), 21);
            let address = if wide {
                (t.pc & !0xfff).wrapping_add(offset << 12)
            } else {
                t.pc.wrapping_add(offset)
            };
            t.set_x(d, address);
            return true;
        }
        Op::AddSubImm | Op::AddSubShift | Op::AddSubExt => {
            let (a, b) = match op {
                Op::AddSubImm => {
                    (t.x_or_sp(n), u64::from(bits(word, 10, 12)) << (12 * bits(word, 22, 1)))
                }
                Op::AddSubShift => {
                    (t.x(n), shift(t.x(m), bits(word, 22, 2), bits(word, 10, 6), wide))
                }
                _ => (t.x_or_sp(n), extend(t.x(m), bits(word, 13, 3), bits(word, 10, 3))),
            };
            let subtract = bit(word, 30);
            let (result, flags) = add_with_carry(a, if subtract { !b } else { b }, subtract, wide);
            if bit(word, 29) {
                t.nzcv = flags;
            } else if op != Op::AddSubShift {
                t.set_x_or_sp(d, result);
                return true;
            }
            result
        }
        Op::AdcSbc => {
            let b = if bit(word, 30) { !t.x(m) } else { t.x(m) };
            let (result, flags) = add_with_carry(t.x(n), b, t.nzcv & C != 0, wide);
            if bit(word, 29) {
                t.nzcv = flags;
            }
            result
        }
        Op::LogicImm | Op::LogicShift => {
            let a = t.x(n);
            let mut b = if op == Op::LogicImm {
                bit_mask(word)
            } else {
                shift(t.x(m), bits(word, 22, 2), bits(word, 10, 6), wide)
            };
            if op == Op::LogicShift && bit(word, 21) {
                b = !b;
            }
            let opcode = bits(word, 29, 2);
            let result = truncate(
                match opcode {
                    1 => a | b,
                    2 => a ^ b,
                    _ => a & b,
                },
                wide,
            );
            if opcode == 3 {
                t.nzcv = sign_and_zero(result, wide);
            } else if op == Op::LogicImm {
                t.set_x_or_sp(d, result);
                return true;
            }
            result
        }
        Op::MovWide => {
            let by = 16 * bits(word, 21, 2);
            let value = u64::from(bits(word, 5, 16)) << by;
            match bits(word, 29, 2) {
                0 => !value,
                2 => value,
                _ => t.x(d) & !(0xffff << by) | value,
            }
        }
        Op::Bitfield => bitfield(word, wide, truncate(t.x(n), wide), t.x(d)),
        Op::Extr => {
            let by = bits(word, 10, 6);
            let both =
                u128::from(truncate(t.x(n), wide)) << size | u128::from(truncate(t.x(m), wide));
            (both >> by) as u64
        }
        Op::Rmif => {
            let flags = t.x(n).rotate_right(bits(word, 15, 6)) as u32 & bits(word, 0, 4);
            t.nzcv = t.nzcv & !(bits(word, 0, 4) << 28) | flags << 28;
            return true;
        }
        Op::Setf => {
            let top = if bit(word, 14) { 15 } else { 7 };
            let value = t.x(n) as u32;
            let mut flags = t.nzcv & C;
            if value >> top & 1 == 1 {
                flags |= N;
            }
            if value & ((2 << top) - 1) == 0 {
                flags |= Z;
            }
            if (value >> (top + 1) ^ value >> top) & 1 == 1 {
                flags |= V;
            }
            t.nzcv = flags;
            return true;
        }
        Op::Cfinv => {
            t.nzcv ^= C;
            return true;
        }
        Op::Xaflag | Op::Axflag => {
            let (z, c, v) = (t.nzcv & Z != 0, t.nzcv & C != 0, t.nzcv & V != 0);
            let flags = if op == Op::Xaflag {
                [!c && !z, z && c, c || z, !c && z]
            } else {
                [false, z || v, c && !v, false]
            };
            t.nzcv =
                [N, Z, C, V].iter().zip(flags).filter(|(_, set)| *set).map(|(flag, _)| flag).sum();
            return true;
        }
        Op::CondCmp => {
            t.nzcv = if condition(t, bits(word, 12, 4)) {
                let b = if bit(word, 11) { u64::from(m) } else { t.x(m) };
                let subtract = bit(word, 30);
                add_with_carry(t.x(n), if subtract { !b } else { b }, subtract, wide).1
            } else {
                bits(word, 0, 4) << 28
            };
            return true;
        }
        Op::CondSel => {
            if condition(t, bits(word, 12, 4)) {
                t.x(n)
            } else {
                let value = if bit(word, 30) { !t.x(m) } else { t.x(m) };
                value.wrapping_add(u64::from(bit(word, 10)))
            }
        }
        Op::Div => {
            let (a, b) = (truncate(t.x(n), wide), truncate(t.x(m), wide));
            if b == 0 {
                0
            } else if bit(word, 10) {
                (sign_extend(a, size) as i64).wrapping_div(sign_extend(b, size) as i64) as u64
            } else {
                a / b
            }
        }
        Op::ShiftReg => shift(t.x(n), bits(word, 10, 2), t.x(m) as u32 % size, wide),
        Op::Crc32 => u64::from(crc32(t.x(n) as u32, t.x(m), 1 << bits(word, 10, 2), bit(word, 12))),
        Op::Rbit => t.x(n).reverse_bits() >> (64 - size),
        Op::Rev => {
            // 1, 2 or 3 for groups of two, four or eight bytes.
            let (value, group) = (t.x(n).to_le_bytes(), 1 << bits(word, 10, 2));
            u64::from_le_bytes(std::array::from_fn(|n| value[n ^ (group - 1)]))
        }
        Op::Clz => u64::from(truncate(t.x(n), wide).leading_zeros() - (64 - size)),
        Op::Cls => {
            let value = sign_extend(truncate(t.x(n), wide), size);
            u64::from((value ^ (value as i64 >> 63) as u64).leading_zeros() - (64 - size) - 1)
        }
        // Pointer authentication is off, as in the base: a pointer is never changed.
        Op::Pac => t.x(d),
        // A guess, and the base's: any value will do that is the same each time.
        Op::Pacga => (t.x(n) ^ t.x_or_sp(m)) & 0xffff_ffff_0000_0000,
        Op::Madd | Op::MaddLong => {
            let (mut a, mut b) = (t.x(n), t.x(m));
            if op == Op::MaddLong {
                (a, b) = if bit(word, 23) {
                    (a & 0xffff_ffff, b & 0xffff_ffff)
                } else {
                    (sign_extend(a, 32), sign_extend(b, 32))
                };
            }
            let (product, c) = (a.wrapping_mul(b), t.x(bits(word, 10, 5)));
            if bit(word, 15) { c.wrapping_sub(product) } else { c.wrapping_add(product) }
        }
        Op::MulHigh => {
            if bit(word, 23) {
                ((u128::from(t.x(n)) * u128::from(t.x(m))) >> 64) as u64
            } else {
                ((i128::from(t.x(n) as i64) * i128::from(t.x(m) as i64)) >> 64) as u64
            }
        }
        // Memory tags are 0, as in the base.
        Op::AddgSubg => {
            let offset = u64::from(bits(word, 16, 6)) << 4;
            let base = t.x_or_sp(n);
            let result =
                if bit(word, 30) { base.wrapping_sub(offset) } else { base.wrapping_add(offset) };
            t.set_x_or_sp(d, untagged(result));
            return true;
        }
        Op::Irg => {
            t.set_x_or_sp(d, untagged(t.x_or_sp(n)));
            return true;
        }
        Op::Gmi => t.x(m) | 1 << (t.x_or_sp(n) >> 56 & 0xf),
        Op::Subp => {
            let (a, b) = (sign_extend(t.x_or_sp(n), 56), sign_extend(t.x_or_sp(m), 56));
            let (result, flags) = add_with_carry(a, !b, true, true);
            if bit(word, 29) {
                t.nzcv = flags;
            }
            result
        }
        _ => return false,
    };
    t.set_x(d, truncate(value, wide));
    true
}

/// A pointer with the tag 0.
pub fn untagged(pointer: u64) -> u64 {
    pointer & !(0xf << 56)
}
