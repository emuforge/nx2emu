//! Maxwell `IADD3` (three-input integer add) instruction translator.
//!
//! Ported 1:1 from the upstream reference `shader_recompiler/frontend/maxwell/translate/impl/integer_add_three_input.cpp`.

use crate::environment::Environment;
use crate::exception::throw_not_implemented;
use crate::frontend::ir::{IREmitter, Reg, U32};
use crate::frontend::maxwell::translate::{TranslatorVisitor, bit, bits};

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Shift {
    None,
    Right,
    Left,
    Invalid,
}

impl Shift {
    const fn from_u64(raw: u64) -> Self {
        match raw & 3 {
            0 => Self::None,
            1 => Self::Right,
            2 => Self::Left,
            _ => Self::Invalid,
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Half {
    All,
    Lower,
    Upper,
    Invalid,
}

impl Half {
    const fn from_u64(raw: u64) -> Self {
        match raw & 3 {
            0 => Self::All,
            1 => Self::Lower,
            2 => Self::Upper,
            _ => Self::Invalid,
        }
    }
}

fn integer_half(ir: &mut IREmitter<'_>, value: U32, half: Half) -> U32 {
    let is_signed = false;
    match half {
        Half::All => value,
        Half::Lower => {
            let offset = ir.imm32(0);
            let count = ir.imm32(16);
            ir.bit_field_extract(value, offset, count, is_signed)
        }
        Half::Upper => {
            let offset = ir.imm32(16);
            let count = ir.imm32(16);
            ir.bit_field_extract(value, offset, count, is_signed)
        }
        Half::Invalid => throw_not_implemented("Invalid half"),
    }
}

fn integer_shift(ir: &mut IREmitter<'_>, value: U32, shift: Shift) -> U32 {
    match shift {
        Shift::None => value,
        Shift::Right => {
            // 33-bit RS IADD3 edge case
            let edge_case = ir.get_carry_from_op(value);
            let shift_amt = ir.imm32(16);
            let shifted = ir.shift_right_logical(value, shift_amt);
            let hi_bit = ir.imm32(0x1_0000);
            let with_carry = ir.iadd(shifted, hi_bit);
            ir.select(edge_case, with_carry, shifted)
        }
        Shift::Left => {
            let shift_amt = ir.imm32(16);
            ir.shift_left_logical(value, shift_amt)
        }
        Shift::Invalid => throw_not_implemented("Invalid shift"),
    }
}

fn iadd3<E: Environment + ?Sized>(
    v: &mut TranslatorVisitor<'_, '_, E>,
    insn: u64,
    mut op_a: U32,
    mut op_b: U32,
    mut op_c: U32,
    shift: Shift,
) {
    let dest_reg = Reg::from_u32(bits(insn, 0, 8) as u32);
    let cc = bit(insn, 47);
    let x = bit(insn, 48);
    let neg_c = bit(insn, 49);
    let neg_b = bit(insn, 50);
    let neg_a = bit(insn, 51);

    if neg_a {
        op_a = v.ir.ineg(op_a);
    }
    if neg_b {
        op_b = v.ir.ineg(op_b);
    }
    if neg_c {
        op_c = v.ir.ineg(op_c);
    }
    let mut lhs_1 = v.ir.iadd(op_a, op_b);
    if x {
        if shift == Shift::Right {
            throw_not_implemented("IADD3 X+RS");
        }
        let c_flag = v.ir.get_c_flag();
        let one = v.ir.imm32(1);
        let zero = v.ir.imm32(0);
        let carry = v.ir.select(c_flag, one, zero);
        lhs_1 = v.ir.iadd(lhs_1, carry);
    }
    let lhs_2 = integer_shift(&mut v.ir, lhs_1, shift);
    let result = v.ir.iadd(lhs_2, op_c);

    v.set_x(dest_reg, result);
    if cc {
        if x {
            throw_not_implemented("IADD3 X+CC");
        }
        let z = v.ir.get_zero_from_op(result);
        v.set_z_flag(z);
        let s = v.ir.get_sign_from_op(result);
        v.set_s_flag(s);
        let c = v.ir.get_carry_from_op(result);
        v.set_c_flag(c);
        let of_1 = v.ir.iless_than(lhs_1, op_a, false);
        let of_res = v.ir.get_overflow_from_op(result);
        let of = v.ir.logical_or(of_res, of_1);
        v.set_o_flag(of);
    }
}

#[allow(non_snake_case)]
impl<'a, 'b, E: Environment + ?Sized> TranslatorVisitor<'a, 'b, E> {
    pub fn IADD3_reg(&mut self, insn: u64) {
        let shift = Shift::from_u64(bits(insn, 37, 2));
        let half_a = Half::from_u64(bits(insn, 35, 2));
        let half_b = Half::from_u64(bits(insn, 33, 2));
        let half_c = Half::from_u64(bits(insn, 31, 2));

        let raw_a = self.get_reg8(insn);
        let op_a = integer_half(&mut self.ir, raw_a, half_a);
        let raw_b = self.get_reg20(insn);
        let op_b = integer_half(&mut self.ir, raw_b, half_b);
        let raw_c = self.get_reg39(insn);
        let op_c = integer_half(&mut self.ir, raw_c, half_c);
        iadd3(self, insn, op_a, op_b, op_c, shift);
    }

    pub fn IADD3_cbuf(&mut self, insn: u64) {
        let op_a = self.get_reg8(insn);
        let op_b = self.get_cbuf(insn);
        let op_c = self.get_reg39(insn);
        iadd3(self, insn, op_a, op_b, op_c, Shift::None);
    }

    pub fn IADD3_imm(&mut self, insn: u64) {
        let op_a = self.get_reg8(insn);
        let op_b = self.get_imm20(insn);
        let op_c = self.get_reg39(insn);
        iadd3(self, insn, op_a, op_b, op_c, Shift::None);
    }
}
