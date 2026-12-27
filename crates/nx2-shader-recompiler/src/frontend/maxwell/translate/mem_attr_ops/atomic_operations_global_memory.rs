//! Maxwell global memory atomic and reduction translators (`ATOM`, `ATOM_cas`, `RED`).
//!
//! Ported 1:1 from the upstream reference
//! `shader_recompiler/frontend/maxwell/translate/impl/atomic_operations_global_memory.cpp`.

use crate::environment::Environment;
use crate::exception::throw_not_implemented;
use crate::frontend::ir::{FmzMode, FpControl, FpRounding, IREmitter, Reg, U32U64, U64, Value};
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
    SafeAdd,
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
            9 => Self::SafeAdd,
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
            Self::SafeAdd => 9,
            Self::Unknown(v) => v,
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum AtomSize {
    U32,
    S32,
    U64,
    F32,
    F16x2,
    S64,
    Unknown(u64),
}

impl AtomSize {
    #[inline]
    const fn from_u64(raw: u64) -> Self {
        match raw {
            0 => Self::U32,
            1 => Self::S32,
            2 => Self::U64,
            3 => Self::F32,
            4 => Self::F16x2,
            5 => Self::S64,
            other => Self::Unknown(other),
        }
    }
}

fn apply_integer_atom_op(
    ir: &mut IREmitter<'_>,
    offset: U64,
    op_b: U32U64,
    op: AtomOp,
    size: AtomSize,
) -> U32U64 {
    let is_signed = matches!(size, AtomSize::S64 | AtomSize::S32);
    match op {
        AtomOp::Add => ir.global_atomic_iadd(offset, op_b),
        AtomOp::Min => ir.global_atomic_imin(offset, op_b, is_signed),
        AtomOp::Max => ir.global_atomic_imax(offset, op_b, is_signed),
        AtomOp::Inc => ir.global_atomic_inc(offset, op_b),
        AtomOp::Dec => ir.global_atomic_dec(offset, op_b),
        AtomOp::And => ir.global_atomic_and(offset, op_b),
        AtomOp::Or => ir.global_atomic_or(offset, op_b),
        AtomOp::Xor => ir.global_atomic_xor(offset, op_b),
        AtomOp::Exch => ir.global_atomic_exchange(offset, op_b),
        _ => throw_not_implemented(format!("Integer Atom Operation {}", op.raw())),
    }
}

fn apply_fp_atom_op(
    ir: &mut IREmitter<'_>,
    offset: U64,
    op_b: Value,
    op: AtomOp,
    size: AtomSize,
) -> Value {
    const F16_CONTROL: FpControl =
        FpControl { no_contraction: false, rounding: FpRounding::RN, fmz_mode: FmzMode::DontCare };
    const F32_CONTROL: FpControl =
        FpControl { no_contraction: false, rounding: FpRounding::RN, fmz_mode: FmzMode::FTZ };
    match op {
        AtomOp::Add => {
            if size == AtomSize::F32 {
                ir.global_atomic_f32_add(offset, op_b, F32_CONTROL)
            } else {
                ir.global_atomic_f16x2_add(offset, op_b, F16_CONTROL)
            }
        }
        AtomOp::Min => ir.global_atomic_f16x2_min(offset, op_b, F16_CONTROL),
        AtomOp::Max => ir.global_atomic_f16x2_max(offset, op_b, F16_CONTROL),
        _ => throw_not_implemented(format!("FP Atom Operation {}", op.raw())),
    }
}

fn atom_offset<E: Environment + ?Sized>(v: &mut TranslatorVisitor<'_, '_, E>, insn: u64) -> U64 {
    let addr_reg = Reg::from_u32(bits(insn, 8, 8) as u32);
    let addr_offset_signed = sbits(insn, 28, 20);
    let rz_addr_offset = bits(insn, 28, 20);
    let e = bit(insn, 48);

    let address = if !e {
        let base = v.x(addr_reg);
        v.ir.uconvert(64, base)
    } else {
        v.l(addr_reg)
    };
    let addr_offset = if addr_reg == Reg::RZ {
        // When RZ is used, the address is an absolute address.
        rz_addr_offset
    } else {
        addr_offset_signed as u64
    };
    let imm = v.ir.imm64(addr_offset);
    v.ir.iadd(address, imm)
}

// INC, DEC for S32/U64 does nothing.
// ADD, INC, DEC for S64 does nothing.
// Only ADD does something for F32.
// Only ADD, MIN and MAX does something for F16x2.
const fn atom_op_not_applicable(size: AtomSize, op: AtomOp) -> bool {
    match size {
        AtomSize::S32 | AtomSize::U64 => matches!(op, AtomOp::Inc | AtomOp::Dec),
        AtomSize::S64 => matches!(op, AtomOp::Add | AtomOp::Inc | AtomOp::Dec),
        AtomSize::F32 => !matches!(op, AtomOp::Add),
        AtomSize::F16x2 => !matches!(op, AtomOp::Add | AtomOp::Min | AtomOp::Max),
        _ => false,
    }
}

fn load_global(ir: &mut IREmitter<'_>, offset: U64, size: AtomSize) -> U32U64 {
    match size {
        AtomSize::U32 | AtomSize::S32 | AtomSize::F32 | AtomSize::F16x2 => {
            ir.load_global_32(offset, false)
        }
        AtomSize::U64 | AtomSize::S64 => {
            let loaded = ir.load_global_64(offset, false);
            ir.pack_uint_2x32(loaded)
        }
        AtomSize::Unknown(raw) => throw_not_implemented(format!("Atom Size {raw}")),
    }
}

fn store_result<E: Environment + ?Sized>(
    v: &mut TranslatorVisitor<'_, '_, E>,
    dest_reg: Reg,
    result: Value,
    size: AtomSize,
) {
    match size {
        AtomSize::U32 | AtomSize::S32 | AtomSize::F16x2 => v.set_x(dest_reg, result),
        AtomSize::U64 | AtomSize::S64 => v.set_l(dest_reg, result),
        AtomSize::F32 => v.set_f(dest_reg, result),
        AtomSize::Unknown(_) => {}
    }
}

fn apply_atom_op<E: Environment + ?Sized>(
    v: &mut TranslatorVisitor<'_, '_, E>,
    operand_reg: Reg,
    offset: U64,
    size: AtomSize,
    op: AtomOp,
) -> Value {
    match size {
        AtomSize::U32 | AtomSize::S32 => {
            let op_b = v.x(operand_reg);
            apply_integer_atom_op(&mut v.ir, offset, op_b, op, size)
        }
        AtomSize::U64 | AtomSize::S64 => {
            let op_b = v.l(operand_reg);
            apply_integer_atom_op(&mut v.ir, offset, op_b, op, size)
        }
        AtomSize::F32 => {
            let op_b = v.f(operand_reg);
            apply_fp_atom_op(&mut v.ir, offset, op_b, op, size)
        }
        AtomSize::F16x2 => {
            let raw = v.x(operand_reg);
            let op_b = v.ir.unpack_float_2x16(raw);
            apply_fp_atom_op(&mut v.ir, offset, op_b, op, size)
        }
        AtomSize::Unknown(raw) => throw_not_implemented(format!("Atom Size {raw}")),
    }
}

fn global_atomic<E: Environment + ?Sized>(
    v: &mut TranslatorVisitor<'_, '_, E>,
    dest_reg: Reg,
    operand_reg: Reg,
    offset: U64,
    size: AtomSize,
    op: AtomOp,
    write_dest: bool,
) {
    let result = if atom_op_not_applicable(size, op) {
        load_global(&mut v.ir, offset, size)
    } else {
        apply_atom_op(v, operand_reg, offset, size, op)
    };
    if write_dest {
        store_result(v, dest_reg, result, size);
    }
}

#[allow(non_snake_case)]
impl<'a, 'b, E: Environment + ?Sized> TranslatorVisitor<'a, 'b, E> {
    pub fn ATOM(&mut self, insn: u64) {
        let dest_reg = Reg::from_u32(bits(insn, 0, 8) as u32);
        let operand_reg = Reg::from_u32(bits(insn, 20, 8) as u32);
        let size = AtomSize::from_u64(bits(insn, 49, 3));
        let op = AtomOp::from_u64(bits(insn, 52, 4));
        let offset = atom_offset(self, insn);
        global_atomic(self, dest_reg, operand_reg, offset, size, op, true);
    }

    /// `ATOM.CAS Rd, [Ra + imm], Rb`: if the word equals `Rb`, store `Rb + 1`; `Rd` gets the old word.
    pub fn ATOM_cas(&mut self, insn: u64) {
        let dest_reg = Reg::from_u32(bits(insn, 0, 8) as u32);
        let compare_reg = Reg::from_u32(bits(insn, 20, 8) as u32);
        let size = bits(insn, 49, 3);
        if size != 0 {
            throw_not_implemented(format!("ATOM.CAS size {size}"));
        }
        let offset = atom_offset(self, insn);
        // The register after R254 is RZ; Reg::offset refuses to step onto it.
        let value_reg = if compare_reg == Reg::R254 { Reg::RZ } else { compare_reg.offset(1) };
        let cmp = self.x(compare_reg);
        let val = self.x(value_reg);
        let result = self.ir.global_atomic_compare_exchange(offset, cmp, val);
        self.set_x(dest_reg, result);
    }

    pub fn RED(&mut self, insn: u64) {
        let operand_reg = Reg::from_u32(bits(insn, 0, 8) as u32);
        let size = AtomSize::from_u64(bits(insn, 20, 3));
        let op = AtomOp::from_u64(bits(insn, 23, 3));
        let offset = atom_offset(self, insn);
        global_atomic(self, Reg::RZ, operand_reg, offset, size, op, true);
    }
}
