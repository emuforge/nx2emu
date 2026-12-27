//! Maxwell `I2I` (integer-to-integer conversion) instruction translator.
//!
//! Ported 1:1 from the upstream reference `shader_recompiler/frontend/maxwell/translate/impl/integer_to_integer_conversion.cpp`.

use crate::environment::Environment;
use crate::exception::throw_not_implemented;
use crate::frontend::ir::{IREmitter, Reg, U32};
use crate::frontend::maxwell::translate::{TranslatorVisitor, bit, bits};

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum IntegerWidth {
    Byte,
    Short,
    Word,
    Invalid(u64),
}

impl IntegerWidth {
    const fn from_u64(raw: u64) -> Self {
        match raw & 3 {
            0 => Self::Byte,
            1 => Self::Short,
            2 => Self::Word,
            other => Self::Invalid(other),
        }
    }
}

fn width_size(ir: &mut IREmitter<'_>, width: IntegerWidth) -> U32 {
    match width {
        IntegerWidth::Byte => ir.imm32(8),
        IntegerWidth::Short => ir.imm32(16),
        IntegerWidth::Word => ir.imm32(32),
        IntegerWidth::Invalid(raw) => throw_not_implemented(format!("Invalid width {raw}")),
    }
}

fn convert_integer(ir: &mut IREmitter<'_>, src: U32, dst_width: IntegerWidth) -> U32 {
    let zero = ir.imm32(0);
    let count = width_size(ir, dst_width);
    ir.bit_field_extract(src, zero, count, false)
}

fn saturate_integer(
    ir: &mut IREmitter<'_>,
    src: U32,
    dst_width: IntegerWidth,
    dst_signed: bool,
    src_signed: bool,
) -> U32 {
    let zero = ir.imm32(0);
    let (min, max) = match dst_width {
        IntegerWidth::Byte => {
            let min = if dst_signed && src_signed { ir.imm32(0xffff_ff80) } else { zero };
            let max = if dst_signed { ir.imm32(0x7f) } else { ir.imm32(0xff) };
            (min, max)
        }
        IntegerWidth::Short => {
            let min = if dst_signed && src_signed { ir.imm32(0xffff_8000) } else { zero };
            let max = if dst_signed { ir.imm32(0x7fff) } else { ir.imm32(0xffff) };
            (min, max)
        }
        IntegerWidth::Word => {
            let min = if dst_signed && src_signed { ir.imm32(0x8000_0000) } else { zero };
            let max = if dst_signed { ir.imm32(0x7fff_ffff) } else { ir.imm32(0xffff_ffff) };
            (min, max)
        }
        IntegerWidth::Invalid(raw) => throw_not_implemented(format!("Invalid width {raw}")),
    };
    let value = if !dst_signed && src_signed { ir.smax(zero, src) } else { src };
    if dst_signed && src_signed { ir.sclamp(value, min, max) } else { ir.uclamp(value, min, max) }
}

fn i2i<E: Environment + ?Sized>(v: &mut TranslatorVisitor<'_, '_, E>, insn: u64, src_a: U32) {
    let dest_reg = Reg::from_u32(bits(insn, 0, 8) as u32);
    let dst_fmt = IntegerWidth::from_u64(bits(insn, 8, 2));
    let src_fmt = IntegerWidth::from_u64(bits(insn, 10, 2));
    let dst_fmt_sign = bit(insn, 12);
    let src_fmt_sign = bit(insn, 13);
    let selector = bits(insn, 41, 3);
    let neg = bit(insn, 45);
    let cc = bit(insn, 47);
    let abs = bit(insn, 49);
    let sat = bit(insn, 50);

    if src_fmt == IntegerWidth::Short && (selector == 1 || selector == 3) {
        throw_not_implemented(format!(
            "16-bit source format incompatible with selector {selector}"
        ));
    }
    if src_fmt == IntegerWidth::Word && selector != 0 {
        throw_not_implemented(format!(
            "32-bit source format incompatible with selector {selector}"
        ));
    }

    let offset = v.ir.imm32_i32((selector as i32) * 8);
    let count = width_size(&mut v.ir, src_fmt);

    let mut src_values = v.ir.bit_field_extract(src_a, offset, count, src_fmt_sign);
    if abs {
        src_values = v.ir.iabs(src_values);
    }
    if neg {
        src_values = v.ir.ineg(src_values);
    }
    let result = if sat {
        saturate_integer(&mut v.ir, src_values, dst_fmt, dst_fmt_sign, src_fmt_sign)
    } else {
        convert_integer(&mut v.ir, src_values, dst_fmt)
    };

    v.set_x(dest_reg, result);
    if cc {
        let z = v.ir.get_zero_from_op(result);
        v.set_z_flag(z);
        let s = v.ir.get_sign_from_op(result);
        v.set_s_flag(s);
        v.reset_c_flag();
        v.reset_o_flag();
    }
}

#[allow(non_snake_case)]
impl<'a, 'b, E: Environment + ?Sized> TranslatorVisitor<'a, 'b, E> {
    pub fn I2I_reg(&mut self, insn: u64) {
        let src_a = self.get_reg20(insn);
        i2i(self, insn, src_a);
    }

    pub fn I2I_cbuf(&mut self, insn: u64) {
        let src_a = self.get_cbuf(insn);
        i2i(self, insn, src_a);
    }

    pub fn I2I_imm(&mut self, insn: u64) {
        let src_a = self.get_imm20(insn);
        i2i(self, insn, src_a);
    }
}
