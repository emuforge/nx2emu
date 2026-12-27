//! Maxwell `ISCADD` and `ISCADD32I` (integer scaled add) instruction translators.
//!
//! Ported 1:1 from the upstream reference `shader_recompiler/frontend/maxwell/translate/impl/integer_scaled_add.cpp`.

use crate::environment::Environment;
use crate::frontend::ir::{Reg, U32};
use crate::frontend::maxwell::translate::{TranslatorVisitor, bit, bits};

fn iscadd_impl<E: Environment + ?Sized>(
    v: &mut TranslatorVisitor<'_, '_, E>,
    insn: u64,
    mut op_b: U32,
    cc: bool,
    neg_a: bool,
    neg_b: bool,
    scale_imm: u64,
) {
    let dest_reg = Reg::from_u32(bits(insn, 0, 8) as u32);
    let op_a_reg = Reg::from_u32(bits(insn, 8, 8) as u32);

    let po = neg_a && neg_b;
    let mut op_a = v.x(op_a_reg);
    if po {
        // When PO is present, add one
        let one = v.ir.imm32(1);
        op_b = v.ir.iadd(op_b, one);
    } else {
        // When PO is not present, the bits are interpreted as negation
        if neg_a {
            op_a = v.ir.ineg(op_a);
        }
        if neg_b {
            op_b = v.ir.ineg(op_b);
        }
    }
    // With the operands already processed, scale A
    let scale = v.ir.imm32(scale_imm as u32);
    let scaled_a = v.ir.shift_left_logical(op_a, scale);

    let result = v.ir.iadd(scaled_a, op_b);
    v.set_x(dest_reg, result);

    if cc {
        let z = v.ir.get_zero_from_op(result);
        v.set_z_flag(z);
        let s = v.ir.get_sign_from_op(result);
        v.set_s_flag(s);
        let carry = v.ir.get_carry_from_op(result);
        let overflow = v.ir.get_overflow_from_op(result);
        let c_flag = if po {
            let carry_b = v.ir.get_carry_from_op(op_b);
            v.ir.logical_or(carry, carry_b)
        } else {
            carry
        };
        let o_flag = if po {
            let overflow_b = v.ir.get_overflow_from_op(op_b);
            v.ir.logical_or(overflow, overflow_b)
        } else {
            overflow
        };
        v.set_c_flag(c_flag);
        v.set_o_flag(o_flag);
    }
}

fn iscadd<E: Environment + ?Sized>(v: &mut TranslatorVisitor<'_, '_, E>, insn: u64, op_b: U32) {
    let scale = bits(insn, 39, 5);
    let cc = bit(insn, 47);
    let neg_b = bit(insn, 48);
    let neg_a = bit(insn, 49);

    iscadd_impl(v, insn, op_b, cc, neg_a, neg_b, scale);
}

#[allow(non_snake_case)]
impl<'a, 'b, E: Environment + ?Sized> TranslatorVisitor<'a, 'b, E> {
    pub fn ISCADD_reg(&mut self, insn: u64) {
        let op_b = self.get_reg20(insn);
        iscadd(self, insn, op_b);
    }

    pub fn ISCADD_cbuf(&mut self, insn: u64) {
        let op_b = self.get_cbuf(insn);
        iscadd(self, insn, op_b);
    }

    pub fn ISCADD_imm(&mut self, insn: u64) {
        let op_b = self.get_imm20(insn);
        iscadd(self, insn, op_b);
    }

    pub fn ISCADD32I(&mut self, insn: u64) {
        let cc = bit(insn, 52);
        let scale = bits(insn, 53, 5);
        let op_b = self.get_imm32(insn);
        iscadd_impl(self, insn, op_b, cc, false, false, scale);
    }
}
