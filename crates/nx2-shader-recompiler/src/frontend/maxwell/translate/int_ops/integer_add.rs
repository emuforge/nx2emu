//! Maxwell `IADD` and `IADD32I` (integer add) instruction translators.
//!
//! Ported 1:1 from the upstream reference `shader_recompiler/frontend/maxwell/translate/impl/integer_add.cpp`.

use crate::environment::Environment;
use crate::exception::throw_not_implemented;
use crate::frontend::ir::{Reg, U32};
use crate::frontend::maxwell::translate::{TranslatorVisitor, bit, bits};

fn iadd_impl<E: Environment + ?Sized>(
    v: &mut TranslatorVisitor<'_, '_, E>,
    insn: u64,
    op_b: U32,
    neg_a: bool,
    po: bool,
    sat: bool,
    x: bool,
    cc: bool,
) {
    let dest_reg = Reg::from_u32(bits(insn, 0, 8) as u32);
    let src_a = Reg::from_u32(bits(insn, 8, 8) as u32);

    if sat {
        throw_not_implemented("IADD SAT");
    }
    if x && po {
        throw_not_implemented("IADD X+PO");
    }
    // Operand A is always read from here, negated if needed
    let mut op_a = v.x(src_a);
    if neg_a {
        op_a = v.ir.ineg(op_a);
    }
    // Add both operands
    let mut result = v.ir.iadd(op_a, op_b);
    if x {
        let c_flag = v.ir.get_c_flag();
        let one = v.ir.imm32(1);
        let zero = v.ir.imm32(0);
        let carry = v.ir.select(c_flag, one, zero);
        result = v.ir.iadd(result, carry);
    }
    if po {
        // .PO adds one to the result
        let one = v.ir.imm32(1);
        result = v.ir.iadd(result, one);
    }
    if cc {
        // Store flags
        if po {
            throw_not_implemented("IADD CC+PO");
        }
        if x {
            throw_not_implemented("IADD X+CC");
        }
        let z = v.ir.get_zero_from_op(result);
        v.set_z_flag(z);
        let s = v.ir.get_sign_from_op(result);
        v.set_s_flag(s);
        let c = v.ir.get_carry_from_op(result);
        v.set_c_flag(c);
        let o = v.ir.get_overflow_from_op(result);
        v.set_o_flag(o);
    }
    // Store result
    v.set_x(dest_reg, result);
}

fn iadd<E: Environment + ?Sized>(v: &mut TranslatorVisitor<'_, '_, E>, insn: u64, mut op_b: U32) {
    let x = bit(insn, 43);
    let cc = bit(insn, 47);
    let three_for_po = bits(insn, 48, 2);
    let neg_b = bit(insn, 48);
    let neg_a = bit(insn, 49);
    let sat = bit(insn, 50);

    let po = three_for_po == 3;
    if !po && neg_b {
        op_b = v.ir.ineg(op_b);
    }
    iadd_impl(v, insn, op_b, neg_a, po, sat, x, cc);
}

#[allow(non_snake_case)]
impl<'a, 'b, E: Environment + ?Sized> TranslatorVisitor<'a, 'b, E> {
    pub fn IADD_reg(&mut self, insn: u64) {
        let op_b = self.get_reg20(insn);
        iadd(self, insn, op_b);
    }

    pub fn IADD_cbuf(&mut self, insn: u64) {
        let op_b = self.get_cbuf(insn);
        iadd(self, insn, op_b);
    }

    pub fn IADD_imm(&mut self, insn: u64) {
        let op_b = self.get_imm20(insn);
        iadd(self, insn, op_b);
    }

    pub fn IADD32I(&mut self, insn: u64) {
        let cc = bit(insn, 52);
        let x = bit(insn, 53);
        let sat = bit(insn, 54);
        let three_for_po = bits(insn, 55, 2);
        let neg_a_bit = bit(insn, 56);

        let po = three_for_po == 3;
        let neg_a = !po && neg_a_bit;
        let op_b = self.get_imm32(insn);
        iadd_impl(self, insn, op_b, neg_a, po, sat, x, cc);
    }
}
