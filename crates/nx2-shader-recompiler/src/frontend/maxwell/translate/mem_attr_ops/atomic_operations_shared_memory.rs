//! Maxwell shared memory atomic translators (`ATOMS`, `ATOMS_cas`).
//!
//! Ported 1:1 from the upstream reference
//! `shader_recompiler/frontend/maxwell/translate/impl/atomic_operations_shared_memory.cpp`.

use crate::environment::Environment;
use crate::exception::throw_not_implemented;
use crate::frontend::ir::{IREmitter, Reg, U32, U32U64, Value};
use crate::frontend::maxwell::translate::{TranslatorVisitor, bit, bits, sbits};

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum AtomOp {
    Add,
    Min,
    Max,
    Inc,
    Dec,
    And,
    Or,
    Xor,
    Exch,
    Unknown(u64),
}

impl AtomOp {
    #[inline]
    const fn from_u64(raw: u64) -> Self {
        match raw {
            0 => Self::Add,
            1 => Self::Min,
            2 => Self::Max,
            3 => Self::Inc,
            4 => Self::Dec,
            5 => Self::And,
            6 => Self::Or,
            7 => Self::Xor,
            8 => Self::Exch,
            other => Self::Unknown(other),
        }
    }

    #[inline]
    const fn raw(self) -> u64 {
        match self {
            Self::Add => 0,
            Self::Min => 1,
            Self::Max => 2,
            Self::Inc => 3,
            Self::Dec => 4,
            Self::And => 5,
            Self::Or => 6,
            Self::Xor => 7,
            Self::Exch => 8,
            Self::Unknown(v) => v,
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum AtomsSize {
    U32,
    S32,
    U64,
    Unknown,
}

impl AtomsSize {
    #[inline]
    const fn from_u64(raw: u64) -> Self {
        match raw {
            0 => Self::U32,
            1 => Self::S32,
            2 => Self::U64,
            _ => Self::Unknown,
        }
    }
}

fn apply_atoms_op(
    ir: &mut IREmitter<'_>,
    offset: U32,
    op_b: U32U64,
    op: AtomOp,
    is_signed: bool,
) -> U32U64 {
    match op {
        AtomOp::Add => ir.shared_atomic_iadd(offset, op_b),
        AtomOp::Min => ir.shared_atomic_imin(offset, op_b, is_signed),
        AtomOp::Max => ir.shared_atomic_imax(offset, op_b, is_signed),
        AtomOp::Inc => ir.shared_atomic_inc(offset, op_b),
        AtomOp::Dec => ir.shared_atomic_dec(offset, op_b),
        AtomOp::And => ir.shared_atomic_and(offset, op_b),
        AtomOp::Or => ir.shared_atomic_or(offset, op_b),
        AtomOp::Xor => ir.shared_atomic_xor(offset, op_b),
        AtomOp::Exch => ir.shared_atomic_exchange(offset, op_b),
        AtomOp::Unknown(raw) => throw_not_implemented(format!("Integer Atoms Operation {raw}")),
    }
}

fn atoms_offset<E: Environment + ?Sized>(v: &mut TranslatorVisitor<'_, '_, E>, insn: u64) -> U32 {
    let offset_reg = Reg::from_u32(bits(insn, 8, 8) as u32);
    let absolute_offset = bits(insn, 30, 22);
    let relative_offset = sbits(insn, 30, 22);

    if offset_reg == Reg::RZ {
        v.ir.imm32((absolute_offset << 2) as u32)
    } else {
        let relative = (relative_offset << 2) as i32;
        let base = v.x(offset_reg);
        let imm = v.ir.imm32_i32(relative);
        v.ir.iadd(base, imm)
    }
}

fn store_result<E: Environment + ?Sized>(
    v: &mut TranslatorVisitor<'_, '_, E>,
    dest_reg: Reg,
    result: Value,
    size: AtomsSize,
) {
    match size {
        AtomsSize::U32 | AtomsSize::S32 => v.set_x(dest_reg, result),
        AtomsSize::U64 => v.set_l(dest_reg, result),
        AtomsSize::Unknown => {}
    }
}

#[allow(non_snake_case)]
impl<'a, 'b, E: Environment + ?Sized> TranslatorVisitor<'a, 'b, E> {
    pub fn ATOMS(&mut self, insn: u64) {
        let dest_reg = Reg::from_u32(bits(insn, 0, 8) as u32);
        let src_reg_b = Reg::from_u32(bits(insn, 20, 8) as u32);
        let size = AtomsSize::from_u64(bits(insn, 28, 2));
        let op = AtomOp::from_u64(bits(insn, 52, 4));

        let size_64 = size == AtomsSize::U64;
        if size_64 && op != AtomOp::Exch {
            throw_not_implemented(format!("64-bit Atoms Operation {}", op.raw()));
        }
        let is_signed = size == AtomsSize::S32;
        let offset = atoms_offset(self, insn);

        let op_b = if size_64 { self.l(src_reg_b) } else { self.x(src_reg_b) };
        let result = apply_atoms_op(&mut self.ir, offset, op_b, op, is_signed);
        store_result(self, dest_reg, result, size);
    }

    /// `ATOMS.CAS Rd, [Ra + imm], Rb`: if the shared word equals `Rb`, store `Rb + 1`; `Rd` gets the old word.
    pub fn ATOMS_cas(&mut self, insn: u64) {
        let dest_reg = Reg::from_u32(bits(insn, 0, 8) as u32);
        let compare_reg = Reg::from_u32(bits(insn, 20, 8) as u32);
        let is_64 = bit(insn, 52);
        if is_64 {
            throw_not_implemented("64-bit ATOMS.CAS");
        }
        let value_reg = if compare_reg == Reg::R254 { Reg::RZ } else { compare_reg.offset(1) };
        let offset = atoms_offset(self, insn);
        let cmp = self.x(compare_reg);
        let val = self.x(value_reg);
        let result = self.ir.shared_atomic_compare_exchange(offset, cmp, val);
        self.set_x(dest_reg, result);
    }
}
