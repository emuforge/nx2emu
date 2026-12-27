//! Maxwell `SEL` (select source with predicate) instruction translator.
//!
//! Ported 1:1 from the upstream reference `shader_recompiler/frontend/maxwell/translate/impl/select_source_with_predicate.cpp`.

use crate::environment::Environment;
use crate::frontend::ir::{Pred, Reg, U32};
use crate::frontend::maxwell::translate::{TranslatorVisitor, bit, bits};

fn sel<E: Environment + ?Sized>(v: &mut TranslatorVisitor<'_, '_, E>, insn: u64, src: U32) {
    let dest_reg = Reg::from_u32(bits(insn, 0, 8) as u32);
    let src_reg = Reg::from_u32(bits(insn, 8, 8) as u32);
    let pred_idx = Pred::from_u32(bits(insn, 39, 3) as u32);
    let neg_pred = bit(insn, 42);

    let pred = v.ir.get_pred(pred_idx, false);
    let mut op_a = v.x(src_reg);
    let mut op_b = src;
    if neg_pred {
        std::mem::swap(&mut op_a, &mut op_b);
    }
    let result = v.ir.select(pred, op_a, op_b);

    v.set_x(dest_reg, result);
}

#[allow(non_snake_case)]
impl<'a, 'b, E: Environment + ?Sized> TranslatorVisitor<'a, 'b, E> {
    pub fn SEL_reg(&mut self, insn: u64) {
        let src = self.get_reg20(insn);
        sel(self, insn, src);
    }

    pub fn SEL_cbuf(&mut self, insn: u64) {
        let src = self.get_cbuf(insn);
        sel(self, insn, src);
    }

    pub fn SEL_imm(&mut self, insn: u64) {
        let src = self.get_imm20(insn);
        sel(self, insn, src);
    }
}
