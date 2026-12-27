//! Maxwell `POPC` (integer population count) instruction translator.
//!
//! Ported 1:1 from the upstream reference `shader_recompiler/frontend/maxwell/translate/impl/integer_popcount.cpp`.

use crate::environment::Environment;
use crate::frontend::ir::{Reg, U32};
use crate::frontend::maxwell::translate::{TranslatorVisitor, bit, bits};

fn popc<E: Environment + ?Sized>(v: &mut TranslatorVisitor<'_, '_, E>, insn: u64, src: U32) {
    let dest_reg = Reg::from_u32(bits(insn, 0, 8) as u32);
    let tilde = bit(insn, 40);

    let operand = if !tilde { src } else { v.ir.bitwise_not(src) };
    let result = v.ir.bit_count(operand);
    v.set_x(dest_reg, result);
}

#[allow(non_snake_case)]
impl<'a, 'b, E: Environment + ?Sized> TranslatorVisitor<'a, 'b, E> {
    pub fn POPC_reg(&mut self, insn: u64) {
        let src = self.get_reg20(insn);
        popc(self, insn, src);
    }

    pub fn POPC_cbuf(&mut self, insn: u64) {
        let src = self.get_cbuf(insn);
        popc(self, insn, src);
    }

    pub fn POPC_imm(&mut self, insn: u64) {
        let src = self.get_imm20(insn);
        popc(self, insn, src);
    }
}
