//! Maxwell `BFE` (bitfield extract) instruction translator.
//!
//! Ported 1:1 from the upstream reference `shader_recompiler/frontend/maxwell/translate/impl/bitfield_extract.cpp`.

use crate::environment::Environment;
use crate::frontend::ir::{Reg, U32};
use crate::frontend::maxwell::translate::{TranslatorVisitor, bit, bits};

fn bfe<E: Environment + ?Sized>(v: &mut TranslatorVisitor<'_, '_, E>, insn: u64, src: U32) {
    let dest_reg = Reg::from_u32(bits(insn, 0, 8) as u32);
    let offset_reg = Reg::from_u32(bits(insn, 8, 8) as u32);
    let brev = bit(insn, 40);
    let cc = bit(insn, 47);
    let is_signed = bit(insn, 48);

    let zero_imm = v.ir.imm32(0);
    let eight_imm = v.ir.imm32(8);
    let offset = v.ir.bit_field_extract(src, zero_imm, eight_imm, false);
    let count = v.ir.bit_field_extract(src, eight_imm, eight_imm, false);

    // Common constants
    let zero = v.ir.imm32(0);
    let max_size = v.ir.imm32(32);
    // Edge case conditions
    let zero_count = v.ir.iequal(count, zero);
    let replicate = v.ir.igreater_than_equal(offset, max_size, false);
    // Only the bits of the field below bit 32 are extracted, sign-extended from bit 31 when they
    // reach it: SPIR-V leaves a field past the word undefined.
    let safe_offset = v.ir.select(replicate, max_size, offset);
    let remaining_size = v.ir.isub(max_size, safe_offset);
    let exceed_count = v.ir.igreater_than(count, remaining_size, false);
    let safe_count = v.ir.select(exceed_count, remaining_size, count);

    let mut base = v.x(offset_reg);
    if brev {
        base = v.ir.bit_reverse(base);
    }
    let mut result = v.ir.bit_field_extract(base, safe_offset, safe_count, is_signed);
    if is_signed {
        let is_negative = v.ir.iless_than(base, zero, true);
        let neg_one = v.ir.imm32_i32(-1);
        let replicated_bit = v.ir.select(is_negative, neg_one, zero);
        // Replicate condition
        result = v.ir.select(replicate, replicated_bit, result);
    }
    // Zero count condition
    result = v.ir.select(zero_count, zero, result);

    v.set_x(dest_reg, result);

    if cc {
        let z = v.ir.iequal(result, zero);
        v.set_z_flag(z);
        let s = v.ir.iless_than(result, zero, true);
        v.set_s_flag(s);
        v.reset_c_flag();
        v.reset_o_flag();
    }
}

#[allow(non_snake_case)]
impl<'a, 'b, E: Environment + ?Sized> TranslatorVisitor<'a, 'b, E> {
    pub fn BFE_reg(&mut self, insn: u64) {
        let src = self.get_reg20(insn);
        bfe(self, insn, src);
    }

    pub fn BFE_cbuf(&mut self, insn: u64) {
        let src = self.get_cbuf(insn);
        bfe(self, insn, src);
    }

    pub fn BFE_imm(&mut self, insn: u64) {
        let src = self.get_imm20(insn);
        bfe(self, insn, src);
    }
}
