//! Maxwell `LEA` (load effective address) instruction translator.
//!
//! Ported 1:1 from the upstream reference `shader_recompiler/frontend/maxwell/translate/impl/load_effective_address.cpp`.

use crate::environment::Environment;
use crate::exception::throw_not_implemented;
use crate::frontend::ir::{Pred, Reg, U32};
use crate::frontend::maxwell::translate::{TranslatorVisitor, bit, bits};

fn lea_hi<E: Environment + ?Sized>(
    v: &mut TranslatorVisitor<'_, '_, E>,
    insn: u64,
    base: U32,
    offset_hi: U32,
    scale: u64,
    neg: bool,
    x: bool,
) {
    let dest_reg = Reg::from_u32(bits(insn, 0, 8) as u32);
    let offset_lo_reg = Reg::from_u32(bits(insn, 8, 8) as u32);
    let cc = bit(insn, 47);
    let pred = Pred::from_u32(bits(insn, 48, 3) as u32);

    if x {
        throw_not_implemented("LEA.HI X");
    }
    if pred != Pred::PT {
        throw_not_implemented("LEA.HI Pred");
    }
    if cc {
        throw_not_implemented("LEA.HI CC");
    }

    let offset_lo = v.x(offset_lo_reg);
    let pair = v.ir.composite_construct_2(offset_lo, offset_hi);
    let packed_offset = v.ir.pack_uint_2x32(pair);
    let offset = if neg { v.ir.ineg(packed_offset) } else { packed_offset };

    let hi_scale = 32 - (scale as i32);
    let shift = v.ir.imm32_i32(hi_scale);
    let scaled_offset = v.ir.shift_right_logical(offset, shift);
    let unpacked = v.ir.unpack_uint_2x32(scaled_offset);
    let scaled_offset_w0 = v.ir.composite_extract(unpacked, 0);

    let result = v.ir.iadd(base, scaled_offset_w0);
    v.set_x(dest_reg, result);
}

fn lea_lo<E: Environment + ?Sized>(v: &mut TranslatorVisitor<'_, '_, E>, insn: u64, base: U32) {
    let dest_reg = Reg::from_u32(bits(insn, 0, 8) as u32);
    let offset_lo_reg = Reg::from_u32(bits(insn, 8, 8) as u32);
    let scale = bits(insn, 39, 5) as i32;
    let neg = bit(insn, 45);
    let x = bit(insn, 46);
    let cc = bit(insn, 47);
    let pred = Pred::from_u32(bits(insn, 48, 3) as u32);

    if x {
        throw_not_implemented("LEA.LO X");
    }
    if pred != Pred::PT {
        throw_not_implemented("LEA.LO Pred");
    }
    if cc {
        throw_not_implemented("LEA.LO CC");
    }

    let offset_lo = v.x(offset_lo_reg);
    let offset = if neg { v.ir.ineg(offset_lo) } else { offset_lo };
    let shift = v.ir.imm32_i32(scale);
    let scaled_offset = v.ir.shift_left_logical(offset, shift);

    let result = v.ir.iadd(base, scaled_offset);
    v.set_x(dest_reg, result);
}

#[allow(non_snake_case)]
impl<'a, 'b, E: Environment + ?Sized> TranslatorVisitor<'a, 'b, E> {
    pub fn LEA_hi_reg(&mut self, insn: u64) {
        let scale = bits(insn, 28, 5);
        let neg = bit(insn, 37);
        let x = bit(insn, 38);

        let base = self.get_reg20(insn);
        let offset_hi = self.get_reg39(insn);
        lea_hi(self, insn, base, offset_hi, scale, neg, x);
    }

    pub fn LEA_hi_cbuf(&mut self, insn: u64) {
        let scale = bits(insn, 51, 5);
        let neg = bit(insn, 56);
        let x = bit(insn, 57);

        let base = self.get_cbuf(insn);
        let offset_hi = self.get_reg39(insn);
        lea_hi(self, insn, base, offset_hi, scale, neg, x);
    }

    pub fn LEA_lo_reg(&mut self, insn: u64) {
        let base = self.get_reg20(insn);
        lea_lo(self, insn, base);
    }

    pub fn LEA_lo_cbuf(&mut self, insn: u64) {
        let base = self.get_cbuf(insn);
        lea_lo(self, insn, base);
    }

    pub fn LEA_lo_imm(&mut self, insn: u64) {
        let base = self.get_imm20(insn);
        lea_lo(self, insn, base);
    }
}
