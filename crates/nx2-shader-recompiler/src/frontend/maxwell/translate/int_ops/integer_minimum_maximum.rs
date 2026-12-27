//! Maxwell `IMNMX` (integer minimum / maximum) instruction translator.
//!
//! Ported 1:1 from the upstream reference `shader_recompiler/frontend/maxwell/translate/impl/integer_minimum_maximum.cpp`.

use crate::environment::Environment;
use crate::exception::throw_not_implemented;
use crate::frontend::ir::{Pred, Reg, U32};
use crate::frontend::maxwell::translate::{TranslatorVisitor, bit, bits};

fn imnmx<E: Environment + ?Sized>(v: &mut TranslatorVisitor<'_, '_, E>, insn: u64, op_b: U32) {
    let dest_reg = Reg::from_u32(bits(insn, 0, 8) as u32);
    let src_reg = Reg::from_u32(bits(insn, 8, 8) as u32);
    let pred_idx = Pred::from_u32(bits(insn, 39, 3) as u32);
    let neg_pred = bit(insn, 42);
    let mode = bits(insn, 43, 2);
    let cc = bit(insn, 47);
    let is_signed = bit(insn, 48);

    if cc {
        throw_not_implemented("IMNMX CC");
    }
    if mode != 0 {
        throw_not_implemented("IMNMX.MODE");
    }

    let pred = v.ir.get_pred(pred_idx, false);
    let op_a = v.x(src_reg);
    let (mut min, mut max) = if is_signed {
        (v.ir.smin(op_a, op_b), v.ir.smax(op_a, op_b))
    } else {
        (v.ir.umin(op_a, op_b), v.ir.umax(op_a, op_b))
    };
    if neg_pred {
        std::mem::swap(&mut min, &mut max);
    }

    let result = v.ir.select(pred, min, max);
    v.set_x(dest_reg, result);
}

#[allow(non_snake_case)]
impl<'a, 'b, E: Environment + ?Sized> TranslatorVisitor<'a, 'b, E> {
    pub fn IMNMX_reg(&mut self, insn: u64) {
        let op_b = self.get_reg20(insn);
        imnmx(self, insn, op_b);
    }

    pub fn IMNMX_cbuf(&mut self, insn: u64) {
        let op_b = self.get_cbuf(insn);
        imnmx(self, insn, op_b);
    }

    pub fn IMNMX_imm(&mut self, insn: u64) {
        let op_b = self.get_imm20(insn);
        imnmx(self, insn, op_b);
    }
}
