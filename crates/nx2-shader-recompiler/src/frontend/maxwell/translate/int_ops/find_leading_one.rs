//! Maxwell `FLO` (find leading one) instruction translator.
//!
//! Ported 1:1 from the upstream reference `shader_recompiler/frontend/maxwell/translate/impl/find_leading_one.cpp`.

use crate::environment::Environment;
use crate::exception::throw_not_implemented;
use crate::frontend::ir::{Reg, U32};
use crate::frontend::maxwell::translate::{TranslatorVisitor, bit, bits};

fn flo<E: Environment + ?Sized>(v: &mut TranslatorVisitor<'_, '_, E>, insn: u64, mut src: U32) {
    let dest_reg = Reg::from_u32(bits(insn, 0, 8) as u32);
    let tilde = bit(insn, 40);
    let shift = bit(insn, 41);
    let cc = bit(insn, 47);
    let is_signed = bit(insn, 48);

    if cc {
        throw_not_implemented("CC");
    }
    if tilde {
        src = v.ir.bitwise_not(src);
    }
    let mut result = if is_signed { v.ir.find_s_msb(src) } else { v.ir.find_u_msb(src) };
    if shift {
        let neg_one = v.ir.imm32_i32(-1);
        let not_found = v.ir.iequal(result, neg_one);
        let mask = v.ir.imm32(31);
        let xored = v.ir.bitwise_xor(result, mask);
        result = v.ir.select(not_found, result, xored);
    }
    v.set_x(dest_reg, result);
}

#[allow(non_snake_case)]
impl<'a, 'b, E: Environment + ?Sized> TranslatorVisitor<'a, 'b, E> {
    pub fn FLO_reg(&mut self, insn: u64) {
        let src = self.get_reg20(insn);
        flo(self, insn, src);
    }

    pub fn FLO_cbuf(&mut self, insn: u64) {
        let src = self.get_cbuf(insn);
        flo(self, insn, src);
    }

    pub fn FLO_imm(&mut self, insn: u64) {
        let src = self.get_imm20(insn);
        flo(self, insn, src);
    }
}
