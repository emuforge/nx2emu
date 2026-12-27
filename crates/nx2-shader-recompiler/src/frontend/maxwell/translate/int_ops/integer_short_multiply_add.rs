//! Maxwell `XMAD` (integer short multiply-add) instruction translator.
//!
//! Ported 1:1 from the upstream reference `shader_recompiler/frontend/maxwell/translate/impl/integer_short_multiply_add.cpp`.

use crate::environment::Environment;
use crate::exception::throw_not_implemented;
use crate::frontend::ir::{Reg, U32};
use crate::frontend::maxwell::translate::{TranslatorVisitor, bit, bits};

#[allow(clippy::upper_case_acronyms)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum SelectMode {
    Default,
    CLO,
    CHI,
    CSFU,
    CBCC,
    Unknown(u64),
}

impl SelectMode {
    const fn from_u64(raw: u64) -> Self {
        match raw {
            0 => Self::Default,
            1 => Self::CLO,
            2 => Self::CHI,
            3 => Self::CSFU,
            4 => Self::CBCC,
            other => Self::Unknown(other),
        }
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Half {
    /// Least-significant bits (15:0).
    H0,
    /// Most-significant bits (31:16).
    H1,
}

impl Half {
    const fn from_bool(high: bool) -> Self {
        if high { Self::H1 } else { Self::H0 }
    }
}

fn extract_half<E: Environment + ?Sized>(
    v: &mut TranslatorVisitor<'_, '_, E>,
    src: U32,
    half: Half,
    is_signed: bool,
) -> U32 {
    let offset = v.ir.imm32(if half == Half::H1 { 16 } else { 0 });
    let count = v.ir.imm32(16);
    v.ir.bit_field_extract(src, offset, count, is_signed)
}

fn xmad<E: Environment + ?Sized>(
    v: &mut TranslatorVisitor<'_, '_, E>,
    insn: u64,
    src_b: U32,
    src_c: U32,
    select_mode: SelectMode,
    half_b: Half,
    psl: bool,
    mrg: bool,
    x: bool,
) {
    let dest_reg = Reg::from_u32(bits(insn, 0, 8) as u32);
    let src_reg_a = Reg::from_u32(bits(insn, 8, 8) as u32);
    let cc = bit(insn, 47);
    let is_a_signed = bit(insn, 48);
    let is_b_signed = bit(insn, 49);
    let half_a = Half::from_bool(bit(insn, 53));

    if x {
        throw_not_implemented("XMAD X");
    }
    let src_a = v.x(src_reg_a);
    let op_a = extract_half(v, src_a, half_a, is_a_signed);
    let op_b = extract_half(v, src_b, half_b, is_b_signed);

    let mut product = v.ir.imul(op_a, op_b);
    if psl {
        // .PSL shifts the product 16 bits
        let shift = v.ir.imm32(16);
        product = v.ir.shift_left_logical(product, shift);
    }
    let op_c = match select_mode {
        SelectMode::Default => src_c,
        SelectMode::CLO => extract_half(v, src_c, Half::H0, false),
        SelectMode::CHI => extract_half(v, src_c, Half::H1, false),
        SelectMode::CBCC => {
            let shift = v.ir.imm32(16);
            let shifted_b = v.ir.shift_left_logical(src_b, shift);
            v.ir.iadd(shifted_b, src_c)
        }
        SelectMode::CSFU => throw_not_implemented("XMAD CSFU"),
        SelectMode::Unknown(raw) => {
            throw_not_implemented(format!("Invalid XMAD select mode {raw}"))
        }
    };
    let mut result = v.ir.iadd(product, op_c);
    if mrg {
        // .MRG inserts src_b [15:0] into result's [31:16].
        let lsb_b = extract_half(v, src_b, Half::H0, false);
        let sixteen = v.ir.imm32(16);
        result = v.ir.bit_field_insert(result, lsb_b, sixteen, sixteen);
    }
    if cc {
        throw_not_implemented("XMAD CC");
    }
    // Store result
    v.set_x(dest_reg, result);
}

#[allow(non_snake_case)]
impl<'a, 'b, E: Environment + ?Sized> TranslatorVisitor<'a, 'b, E> {
    pub fn XMAD_reg(&mut self, insn: u64) {
        let half_b = Half::from_bool(bit(insn, 35));
        let psl = bit(insn, 36);
        let mrg = bit(insn, 37);
        let x = bit(insn, 38);
        let select_mode = SelectMode::from_u64(bits(insn, 50, 3));

        let src_b = self.get_reg20(insn);
        let src_c = self.get_reg39(insn);
        xmad(self, insn, src_b, src_c, select_mode, half_b, psl, mrg, x);
    }

    pub fn XMAD_rc(&mut self, insn: u64) {
        let select_mode = SelectMode::from_u64(bits(insn, 50, 2));
        let half_b = Half::from_bool(bit(insn, 52));
        let x = bit(insn, 54);

        let src_b = self.get_reg39(insn);
        let src_c = self.get_cbuf(insn);
        xmad(self, insn, src_b, src_c, select_mode, half_b, false, false, x);
    }

    pub fn XMAD_cr(&mut self, insn: u64) {
        let select_mode = SelectMode::from_u64(bits(insn, 50, 2));
        let half_b = Half::from_bool(bit(insn, 52));
        let x = bit(insn, 54);
        let psl = bit(insn, 55);
        let mrg = bit(insn, 56);

        let src_b = self.get_cbuf(insn);
        let src_c = self.get_reg39(insn);
        xmad(self, insn, src_b, src_c, select_mode, half_b, psl, mrg, x);
    }

    pub fn XMAD_imm(&mut self, insn: u64) {
        let src_b_imm = bits(insn, 20, 16) as u32;
        let psl = bit(insn, 36);
        let mrg = bit(insn, 37);
        let x = bit(insn, 38);
        let select_mode = SelectMode::from_u64(bits(insn, 50, 3));

        let src_b = self.ir.imm32(src_b_imm);
        let src_c = self.get_reg39(insn);
        xmad(self, insn, src_b, src_c, select_mode, Half::H0, psl, mrg, x);
    }
}
