//! Maxwell `BFI` (bitfield insert) instruction translator.
//!
//! Ported 1:1 from the upstream reference `shader_recompiler/frontend/maxwell/translate/impl/bitfield_insert.cpp`.

use crate::environment::Environment;
use crate::frontend::ir::{Reg, U32};
use crate::frontend::maxwell::translate::{TranslatorVisitor, bit, bits};

fn bfi<E: Environment + ?Sized>(
    v: &mut TranslatorVisitor<'_, '_, E>,
    insn: u64,
    src_a: U32,
    base: U32,
) {
    let dest_reg = Reg::from_u32(bits(insn, 0, 8) as u32);
    let insert_reg = Reg::from_u32(bits(insn, 8, 8) as u32);
    let cc = bit(insn, 47);

    let zero = v.ir.imm32(0);
    let eight = v.ir.imm32(8);
    let offset = v.ir.bit_field_extract(src_a, zero, eight, false);
    let unsafe_count = v.ir.bit_field_extract(src_a, eight, eight, false);
    let max_size = v.ir.imm32(32);

    // Edge case conditions
    let exceed_offset = v.ir.igreater_than_equal(offset, max_size, false);
    let remaining_size = v.ir.isub(max_size, offset);
    let exceed_count = v.ir.igreater_than(unsafe_count, remaining_size, false);
    let safe_count = v.ir.select(exceed_count, remaining_size, unsafe_count);

    let insert = v.x(insert_reg);
    let mut result = v.ir.bit_field_insert(base, insert, offset, safe_count);

    result = v.ir.select(exceed_offset, base, result);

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
    pub fn BFI_reg(&mut self, insn: u64) {
        let src_a = self.get_reg20(insn);
        let base = self.get_reg39(insn);
        bfi(self, insn, src_a, base);
    }

    pub fn BFI_rc(&mut self, insn: u64) {
        let src_a = self.get_reg39(insn);
        let base = self.get_cbuf(insn);
        bfi(self, insn, src_a, base);
    }

    pub fn BFI_cr(&mut self, insn: u64) {
        let src_a = self.get_cbuf(insn);
        let base = self.get_reg39(insn);
        bfi(self, insn, src_a, base);
    }

    pub fn BFI_imm(&mut self, insn: u64) {
        let src_a = self.get_imm20(insn);
        let base = self.get_reg39(insn);
        bfi(self, insn, src_a, base);
    }
}
