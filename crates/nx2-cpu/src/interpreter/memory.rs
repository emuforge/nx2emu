//! Loads, stores and atomic operations.

use std::num::NonZeroU8;
use std::sync::atomic::{Ordering, fence};

use nx2_mem::{AddressSpace, Atomic, Fault, FaultKind};
use nx2_types::{PAGE_SIZE, VAddr};

use super::integer::{extend, untagged};
use super::{Interpreter, bit, bits, sign_extend};
use crate::{Exclusive, Exit, Op, ThreadContext};

impl From<Fault> for Exit {
    fn from(fault: Fault) -> Self {
        Self::MemoryFault(fault)
    }
}

/// Where a pre- or post-indexed access goes, and what the base register is after it.
fn indexed(base: u64, offset: u64, before: bool) -> (u64, u64) {
    let after = base.wrapping_add(offset);
    (if before { after } else { base }, after)
}

fn aligned(address: u64, size: usize) -> Result<(), Exit> {
    if address.is_multiple_of(size as u64) {
        Ok(())
    } else {
        Err(Fault { address: VAddr(address), kind: FaultKind::Unaligned }.into())
    }
}

/// Puts an ordered access in one order with all others.
fn ordered<T>(ordered: bool, access: impl FnOnce() -> T) -> T {
    if ordered {
        fence(Ordering::SeqCst);
    }
    let result = access();
    if ordered {
        fence(Ordering::SeqCst);
    }
    result
}

fn load(space: &AddressSpace, address: u64, size: usize) -> Result<u128, Exit> {
    let mut bytes = [0; 16];
    space.copy_out(VAddr(address), &mut bytes[..size])?;
    Ok(u128::from_le_bytes(bytes))
}

fn exchange(
    space: &AddressSpace,
    address: u64,
    size: usize,
    old: u128,
    new: u128,
) -> Result<u128, Exit> {
    let at = VAddr(address);
    Ok(match size {
        1 => space.compare_exchange(at, old as u8, new as u8)?.into(),
        2 => space.compare_exchange(at, old as u16, new as u16)?.into(),
        4 => space.compare_exchange(at, old as u32, new as u32)?.into(),
        8 => space.compare_exchange(at, old as u64, new as u64)?.into(),
        _ => space.compare_exchange(at, old, new)?,
    })
}

fn mark(space: &AddressSpace, address: u64, size: usize) -> Result<Exclusive, Exit> {
    fn load<T: Atomic + Into<u128>>(space: &AddressSpace, at: u64) -> Result<Exclusive, Exit> {
        let (value, mark) = space.load_exclusive::<T>(VAddr(at))?;
        let size = NonZeroU8::new(size_of::<T>() as u8).expect("a number has bytes");
        Ok(Exclusive { address: at, size, value: value.into(), mark })
    }
    match size {
        1 => load::<u8>(space, address),
        2 => load::<u16>(space, address),
        4 => load::<u32>(space, address),
        8 => load::<u64>(space, address),
        _ => load::<u128>(space, address),
    }
}

fn store_marked(space: &AddressSpace, marked: Exclusive, new: u128) -> Result<bool, Exit> {
    let Exclusive { address, size, value: old, mark } = marked;
    let at = VAddr(address);
    Ok(match size.get() {
        1 => space.store_exclusive(at, mark, old as u8, new as u8)?,
        2 => space.store_exclusive(at, mark, old as u16, new as u16)?,
        4 => space.store_exclusive(at, mark, old as u32, new as u32)?,
        8 => space.store_exclusive(at, mark, old as u64, new as u64)?,
        _ => space.store_exclusive(at, mark, old, new)?,
    })
}

/// LDXR, STXR and their pairs. `size` is of all that is marked.
fn exclusive(space: &AddressSpace, t: &mut ThreadContext, op: Op, word: u32) -> Result<(), Exit> {
    let pair = matches!(op, Op::Ldxp | Op::Stxp);
    let one = 1 << bits(word, 30, 2);
    let size = if pair { 2 * one } else { one };
    let (first, second) = (bits(word, 0, 5), bits(word, 10, 5));
    let (n, status) = (bits(word, 5, 5), bits(word, 16, 5));
    let address = t.x_or_sp(n);
    let order = bit(word, 15);
    let half = 8 * one as u32;
    if matches!(op, Op::Ldxr | Op::Ldxp) {
        if pair && first == second {
            return Err(Exit::Undefined(word));
        }
        aligned(address, size)?;
        let marked = ordered(order, || mark(space, address, size))?;
        t.exclusive = Some(marked);
        let value = marked.value;
        let mask = u64::MAX >> (64 - half);
        t.set_x(first, value as u64 & mask);
        if pair {
            t.set_x(second, (value >> half) as u64 & mask);
        }
        return Ok(());
    }
    if status == first || pair && status == second || n != 31 && status == n {
        return Err(Exit::Undefined(word));
    }
    aligned(address, size)?;
    let mask = u128::MAX >> (128 - half);
    let mut value = u128::from(t.x(first)) & mask;
    if pair {
        value |= (u128::from(t.x(second)) & mask) << half;
    }
    let marked = t.exclusive.filter(|e| e.address == address && usize::from(e.size.get()) == size);
    let done = match marked {
        Some(marked) => ordered(order, || store_marked(space, marked, value))?,
        None => false,
    };
    t.exclusive = None;
    t.set_x(status, u64::from(!done));
    Ok(())
}

fn compare_and_swap(
    space: &AddressSpace,
    t: &mut ThreadContext,
    op: Op,
    word: u32,
) -> Result<(), Exit> {
    let (s, n, register) = (bits(word, 16, 5), bits(word, 5, 5), bits(word, 0, 5));
    let order = bit(word, 22) || bit(word, 15);
    let address = t.x_or_sp(n);
    if op == Op::Cas {
        let size = 1 << bits(word, 30, 2);
        let mask = u64::MAX >> (64 - 8 * size as u32);
        let (old, new) = (t.x(s) & mask, t.x(register) & mask);
        let found = ordered(order, || exchange(space, address, size, old.into(), new.into()))?;
        t.set_x(s, found as u64);
        return Ok(());
    }
    let half: u32 = if bit(word, 30) { 64 } else { 32 };
    let mask = u128::MAX >> (128 - half);
    let both =
        |t: &ThreadContext, r| u128::from(t.x(r)) & mask | (u128::from(t.x(r + 1)) & mask) << half;
    let (old, new) = (both(t, s), both(t, register));
    let found = ordered(order, || exchange(space, address, half as usize / 4, old, new))?;
    t.set_x(s, (found & mask) as u64);
    t.set_x(s + 1, (found >> half) as u64);
    Ok(())
}

fn atomic(space: &AddressSpace, t: &mut ThreadContext, word: u32) -> Result<(), Exit> {
    let size = 1 << bits(word, 30, 2);
    let width = 8 * size as u32;
    let mask = u64::MAX >> (64 - width);
    let operand = t.x(bits(word, 16, 5)) & mask;
    let address = t.x_or_sp(bits(word, 5, 5));
    let signed = |value| sign_extend(value, width) as i64;
    let new = |old: u64| match bits(word, 12, 4) {
        0 => old.wrapping_add(operand) & mask,
        1 => old & !operand,
        2 => old ^ operand,
        3 => old | operand,
        4 => {
            if signed(old) > signed(operand) {
                old
            } else {
                operand
            }
        }
        5 => {
            if signed(old) < signed(operand) {
                old
            } else {
                operand
            }
        }
        6 => old.max(operand),
        7 => old.min(operand),
        _ => operand,
    };
    // ARMv8.4-A FEAT_LSE2: LSE atomic read-modify-write instructions do not alignment-fault.
    let mut old = load(space, address, size)? as u64;
    loop {
        let found = ordered(bits(word, 22, 2) != 0, || {
            exchange(space, address, size, old.into(), new(old).into())
        })? as u64;
        if found == old {
            break;
        }
        old = found;
    }
    t.set_x(bits(word, 0, 5), old);
    Ok(())
}

/// Does an exclusive access, or one that reads and writes in one step.
///
/// # Errors
/// What the instruction ends with when it cannot be done. Then nothing has changed.
///
/// # Panics
/// `op` is another operation.
pub fn atomic_access(
    space: &AddressSpace,
    t: &mut ThreadContext,
    op: Op,
    word: u32,
) -> Result<(), Exit> {
    match op {
        Op::Ldxr | Op::Ldxp | Op::Stxr | Op::Stxp => exclusive(space, t, op, word),
        Op::Cas | Op::Casp => compare_and_swap(space, t, op, word),
        Op::AtomicOp => atomic(space, t, word),
        _ => panic!("{op:?} is no such access"),
    }
}

impl Interpreter {
    fn load(&self, address: u64, size: usize) -> Result<u128, Exit> {
        load(&self.space, address, size)
    }

    fn store(&self, address: u64, size: usize, value: u128) -> Result<(), Exit> {
        self.store_bytes(address, &value.to_le_bytes()[..size])
    }

    /// Stores all, or nothing when a page does not allow it.
    fn store_bytes(&self, address: u64, bytes: &[u8]) -> Result<(), Exit> {
        if address % PAGE_SIZE + bytes.len() as u64 > PAGE_SIZE {
            self.space.check(VAddr(address), bytes.len(), FaultKind::Write)?;
        }
        Ok(self.space.copy_in(VAddr(address), bytes)?)
    }

    /// The access of a load or store of one X or W register.
    fn transfer(&self, t: &mut ThreadContext, word: u32, address: u64) -> Result<(), Exit> {
        let (register, size) = (bits(word, 0, 5), 1 << bits(word, 30, 2));
        match bits(word, 22, 2) {
            0 => self.store(address, size, t.x(register).into())?,
            kind => {
                let value = self.load(address, size)? as u64;
                let signed = sign_extend(value, 8 * size as u32);
                t.set_x(register, [value, signed, signed & 0xffff_ffff][kind as usize - 1]);
            }
        }
        Ok(())
    }

    /// The access of a load or store of one vector register.
    fn transfer_simd(&self, t: &mut ThreadContext, word: u32, address: u64) -> Result<(), Exit> {
        let register = bits(word, 0, 5) as usize;
        let size = 1 << (bits(word, 23, 1) << 2 | bits(word, 30, 2));
        if bit(word, 22) {
            t.v[register] = self.load(address, size)?;
        } else {
            self.store(address, size, t.v[register])?;
        }
        Ok(())
    }

    fn pair(&self, t: &mut ThreadContext, op: Op, word: u32) -> Result<(), Exit> {
        let simd = op == Op::PairSimd;
        let signed = !simd && bits(word, 30, 2) == 1;
        let size: usize = match bits(word, 30, 2) {
            kind if simd => 4 << kind,
            2 => 8,
            _ => 4,
        };
        let (first, second, n) = (bits(word, 0, 5), bits(word, 10, 5), bits(word, 5, 5));
        let (load, mode) = (bit(word, 22), bits(word, 23, 2));
        let write_back = mode & 1 == 1;
        // What the processor does with these is not fixed, and no compiler makes them.
        if load && first == second || !simd && write_back && n != 31 && (n == first || n == second)
        {
            return Err(Exit::Undefined(word));
        }
        let offset = sign_extend(bits(word, 15, 7).into(), 7).wrapping_mul(size as u64);
        let (address, after) = indexed(t.x_or_sp(n), offset, mode != 1);
        let mut bytes = [0; 32];
        if load {
            self.space.copy_out(VAddr(address), &mut bytes[..2 * size])?;
            for (register, at) in [(first, 0), (second, size)] {
                let mut value = [0; 16];
                value[..size].copy_from_slice(&bytes[at..][..size]);
                let value = u128::from_le_bytes(value);
                match (simd, signed) {
                    (true, _) => t.v[register as usize] = value,
                    (_, true) => t.set_x(register, sign_extend(value as u64, 32)),
                    _ => t.set_x(register, value as u64),
                }
            }
        } else {
            for (register, at) in [(first, 0), (second, size)] {
                let value = if simd { t.v[register as usize] } else { u128::from(t.x(register)) };
                bytes[at..][..size].copy_from_slice(&value.to_le_bytes()[..size]);
            }
            self.store_bytes(address, &bytes[..2 * size])?;
        }
        if write_back {
            t.set_x_or_sp(n, after);
        }
        Ok(())
    }

    /// LD1 to LD4 and ST1 to ST4 of whole registers.
    fn structures(&self, t: &mut ThreadContext, word: u32) -> Result<(), Exit> {
        let (repeat, registers) = match bits(word, 12, 4) {
            0b0000 => (1, 4),
            0b0010 => (4, 1),
            0b0100 => (1, 3),
            0b0110 => (3, 1),
            0b0111 => (1, 1),
            0b1000 => (1, 2),
            _ => (2, 1),
        };
        let whole = if bit(word, 30) { 16 } else { 8 };
        let size = 1 << bits(word, 10, 2);
        let total = whole * repeat * registers;
        let (first, n) = (bits(word, 0, 5) as usize, bits(word, 5, 5));
        let address = t.x_or_sp(n);
        let mut bytes = [0; 64];
        let load = bit(word, 22);
        if load {
            self.space.copy_out(VAddr(address), &mut bytes[..total])?;
        }
        let mut at = 0;
        for r in 0..repeat {
            for element in 0..whole / size {
                for s in 0..registers {
                    let register = &mut t.v[(first + r + s) % 32];
                    let mut value = register.to_le_bytes();
                    if load {
                        if element == 0 {
                            value = [0; 16];
                        }
                        value[element * size..][..size].copy_from_slice(&bytes[at..][..size]);
                        *register = u128::from_le_bytes(value);
                    } else {
                        bytes[at..][..size].copy_from_slice(&value[element * size..][..size]);
                    }
                    at += size;
                }
            }
        }
        if !load {
            self.store_bytes(address, &bytes[..total])?;
        }
        Self::after_structure(t, word, total);
        Ok(())
    }

    /// LD1 to LD4 and ST1 to ST4 of one element, and LD1R to LD4R.
    fn structure_element(&self, t: &mut ThreadContext, word: u32) -> Result<(), Exit> {
        let registers = (bits(word, 13, 1) << 1 | bits(word, 21, 1)) as usize + 1;
        let q = bits(word, 30, 1);
        // The element's number has as many bits as its size leaves of Q, S and size.
        let place = q << 3 | bits(word, 10, 3);
        let (scale, index) = match bits(word, 14, 2) {
            0 => (0, place),
            1 => (1, place >> 1),
            2 if bit(word, 10) => (3, place >> 3),
            2 => (2, place >> 2),
            _ => (bits(word, 10, 2), 0),
        };
        let replicate = bits(word, 14, 2) == 3;
        let (size, index) = (1 << scale, index as usize);
        let total = size * registers;
        let address = t.x_or_sp(bits(word, 5, 5));
        let mut bytes = [0; 32];
        let load = bit(word, 22);
        if load {
            self.space.copy_out(VAddr(address), &mut bytes[..total])?;
        }
        for (s, part) in bytes[..total].chunks_exact_mut(size).enumerate() {
            let register = &mut t.v[(bits(word, 0, 5) as usize + s) % 32];
            let mut value = register.to_le_bytes();
            if replicate {
                value = [0; 16];
                let whole = if q == 1 { 16 } else { 8 };
                value[..whole].chunks_exact_mut(size).for_each(|lane| lane.copy_from_slice(part));
            } else if load {
                value[index * size..][..size].copy_from_slice(part);
            } else {
                part.copy_from_slice(&value[index * size..][..size]);
            }
            if load {
                *register = u128::from_le_bytes(value);
            }
        }
        if !load {
            self.store_bytes(address, &bytes[..total])?;
        }
        Self::after_structure(t, word, total);
        Ok(())
    }

    fn after_structure(t: &mut ThreadContext, word: u32, total: usize) {
        if bit(word, 23) {
            let (n, m) = (bits(word, 5, 5), bits(word, 16, 5));
            let offset = if m == 31 { total as u64 } else { t.x(m) };
            t.set_x_or_sp(n, t.x_or_sp(n).wrapping_add(offset));
        }
    }

    /// Does `op` when it is one of the operations here, and says whether it was.
    pub(super) fn access(&self, t: &mut ThreadContext, op: Op, word: u32) -> Result<bool, Exit> {
        let (register, n) = (bits(word, 0, 5), bits(word, 5, 5));
        let imm9 = sign_extend(bits(word, 12, 9).into(), 9);
        let literal = t.pc.wrapping_add(sign_extend(bits(word, 5, 19).into(), 19) << 2);
        match op {
            Op::Ldxr | Op::Ldxp | Op::Stxr | Op::Stxp | Op::Cas | Op::Casp | Op::AtomicOp => {
                atomic_access(&self.space, t, op, word)?;
            }
            Op::Ldar => {
                // ARMv8.4-A FEAT_LSE2: LDAR/LDAPR do not alignment-fault when SCTLR_EL1.A == 0.
                let (address, size) = (t.x_or_sp(n), 1 << bits(word, 30, 2));
                let value = ordered(true, || self.load(address, size))?;
                t.set_x(register, value as u64);
            }
            Op::Stlr => {
                // ARMv8.4-A FEAT_LSE2: STLR does not alignment-fault when SCTLR_EL1.A == 0.
                let (address, size) = (t.x_or_sp(n), 1 << bits(word, 30, 2));
                ordered(true, || self.store(address, size, t.x(register).into()))?;
            }
            Op::Ldra => {
                let write_back = bit(word, 11);
                if write_back && n == register && n != 31 {
                    return Err(Exit::Undefined(word));
                }
                let offset = u64::from(bits(word, 22, 1) << 9 | bits(word, 12, 9));
                let address = t.x_or_sp(n).wrapping_add(sign_extend(offset, 10) << 3);
                let value = self.load(address, 8)? as u64;
                if write_back {
                    t.set_x_or_sp(n, address);
                }
                t.set_x(register, value);
            }
            Op::LdrLit => {
                let value = match bits(word, 30, 2) {
                    0 => self.load(literal, 4)? as u64,
                    1 => self.load(literal, 8)? as u64,
                    _ => sign_extend(self.load(literal, 4)? as u64, 32),
                };
                t.set_x(register, value);
            }
            Op::LdrLitSimd => {
                t.v[register as usize] = self.load(literal, 4 << bits(word, 30, 2))?;
            }
            Op::Prfm => {}
            Op::Pair | Op::PairSimd => self.pair(t, op, word)?,
            Op::LdStUnscaled => self.transfer(t, word, t.x_or_sp(n).wrapping_add(imm9))?,
            Op::LdStSimdUnscaled => {
                self.transfer_simd(t, word, t.x_or_sp(n).wrapping_add(imm9))?;
            }
            Op::LdStIndexed | Op::LdStSimdIndexed => {
                let (address, after) = indexed(t.x_or_sp(n), imm9, bit(word, 11));
                if op == Op::LdStSimdIndexed {
                    self.transfer_simd(t, word, address)?;
                } else if n == register && n != 31 {
                    return Err(Exit::Undefined(word));
                } else {
                    self.transfer(t, word, address)?;
                }
                t.set_x_or_sp(n, after);
            }
            Op::LdStReg | Op::LdStSimdReg => {
                let mut scale = bits(word, 30, 2);
                if op == Op::LdStSimdReg {
                    scale |= bits(word, 23, 1) << 2;
                }
                let by = if bit(word, 12) { scale } else { 0 };
                let offset = extend(t.x(bits(word, 16, 5)), bits(word, 13, 3), by);
                let address = t.x_or_sp(n).wrapping_add(offset);
                if op == Op::LdStReg {
                    self.transfer(t, word, address)?;
                } else {
                    self.transfer_simd(t, word, address)?;
                }
            }
            Op::LdStUnsigned => {
                let offset = u64::from(bits(word, 10, 12)) << bits(word, 30, 2);
                self.transfer(t, word, t.x_or_sp(n).wrapping_add(offset))?;
            }
            Op::LdStSimdUnsigned => {
                let scale = bits(word, 23, 1) << 2 | bits(word, 30, 2);
                let offset = u64::from(bits(word, 10, 12)) << scale;
                self.transfer_simd(t, word, t.x_or_sp(n).wrapping_add(offset))?;
            }
            Op::Structures => self.structures(t, word)?,
            Op::StructureElement => self.structure_element(t, word)?,
            Op::DcZva => {
                self.store_bytes(t.x(register) & !63, &[0; 64])?;
            }
            Op::DcClean => self.space.check(VAddr(t.x(register)), 1, FaultKind::Read)?,
            // Memory tags are 0, and storing one only needs a page that can be written.
            Op::Stg => {
                let (kind, mode) = (bits(word, 22, 2), bits(word, 10, 2));
                let (address, after) = indexed(t.x_or_sp(n), imm9 << 4, mode != 1);
                let size = if kind >= 2 { 32 } else { 16 };
                aligned(address, 16)?;
                if kind & 1 == 1 {
                    self.store_bytes(address, &[0; 32][..size])?;
                } else {
                    self.space.check(VAddr(address), size, FaultKind::Write)?;
                }
                if mode != 2 {
                    t.set_x_or_sp(n, after);
                }
            }
            Op::Ldg => {
                let address = t.x_or_sp(n).wrapping_add(imm9 << 4) & !15;
                self.space.check(VAddr(address), 16, FaultKind::Read)?;
                t.set_x(register, untagged(t.x(register)));
            }
            Op::Stgp => {
                let mode = bits(word, 23, 2);
                let offset = sign_extend(bits(word, 15, 7).into(), 7) << 4;
                let (address, after) = indexed(t.x_or_sp(n), offset, mode != 1);
                aligned(address, 16)?;
                let value = u128::from(t.x(register)) | u128::from(t.x(bits(word, 10, 5))) << 64;
                self.store(address, 16, value)?;
                if mode != 2 {
                    t.set_x_or_sp(n, after);
                }
            }
            _ => return Ok(false),
        }
        Ok(true)
    }
}
