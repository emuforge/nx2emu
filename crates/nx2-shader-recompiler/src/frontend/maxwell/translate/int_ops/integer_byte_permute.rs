//! Maxwell `PRMT` (integer byte permute) instruction translator.
//!
//! Ported 1:1 from the upstream reference `shader_recompiler/frontend/maxwell/translate/impl/integer_byte_permute.cpp`.

use crate::environment::Environment;
use crate::exception::throw_not_implemented;
use crate::frontend::ir::{Reg, U32};
use crate::frontend::maxwell::translate::{TranslatorVisitor, bits};

fn prmt<E: Environment + ?Sized>(
    v: &mut TranslatorVisitor<'_, '_, E>,
    insn: u64,
    selector: U32,
    src_c: U32,
) {
    let dest_reg = Reg::from_u32(bits(insn, 0, 8) as u32);
    let src_a_reg = Reg::from_u32(bits(insn, 8, 8) as u32);
    let mode = bits(insn, 48, 3);
    if mode != 0 {
        throw_not_implemented(format!("PRMT mode {mode}"));
    }
    let src_a = v.x(src_a_reg);
    let mut result = v.ir.imm32(0);
    for byte in 0..4u32 {
        let nibble_offset = v.ir.imm32(byte * 4);
        let four = v.ir.imm32(4);
        let nibble = v.ir.bit_field_extract(selector, nibble_offset, four, false);
        let seven = v.ir.imm32(7);
        let index = v.ir.bitwise_and(nibble, seven);
        let lt_four = v.ir.iless_than(index, four, false);
        let source = v.ir.select(lt_four, src_a, src_c);
        let three = v.ir.imm32(3);
        let index_mod = v.ir.bitwise_and(index, three);
        let offset = v.ir.shift_left_logical(index_mod, three);
        let eight = v.ir.imm32(8);
        let value = v.ir.bit_field_extract(source, offset, eight, false);
        let sign_offset = v.ir.iadd(offset, seven);
        let one = v.ir.imm32(1);
        let sign = v.ir.bit_field_extract(source, sign_offset, one, true);
        let nibble_sign_bit = v.ir.bitwise_and(nibble, eight);
        let zero = v.ir.imm32(0);
        let replicate = v.ir.inot_equal(nibble_sign_bit, zero);
        let picked = v.ir.select(replicate, sign, value);
        let dst_offset = v.ir.imm32(byte * 8);
        result = v.ir.bit_field_insert(result, picked, dst_offset, eight);
    }
    v.set_x(dest_reg, result);
}

#[allow(non_snake_case)]
impl<'a, 'b, E: Environment + ?Sized> TranslatorVisitor<'a, 'b, E> {
    pub fn PRMT_reg(&mut self, insn: u64) {
        let selector = self.get_reg20(insn);
        let src_c = self.get_reg39(insn);
        prmt(self, insn, selector, src_c);
    }

    pub fn PRMT_rc(&mut self, insn: u64) {
        let selector = self.get_reg39(insn);
        let src_c = self.get_cbuf(insn);
        prmt(self, insn, selector, src_c);
    }

    pub fn PRMT_cr(&mut self, insn: u64) {
        let selector = self.get_cbuf(insn);
        let src_c = self.get_reg39(insn);
        prmt(self, insn, selector, src_c);
    }

    pub fn PRMT_imm(&mut self, insn: u64) {
        let selector = self.get_imm20(insn);
        let src_c = self.get_reg39(insn);
        prmt(self, insn, selector, src_c);
    }
}
