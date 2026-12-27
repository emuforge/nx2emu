//! Maxwell `SHR` (integer shift right) instruction translator.
//!
//! Ported 1:1 from the upstream reference `shader_recompiler/frontend/maxwell/translate/impl/integer_shift_right.cpp`.

use crate::environment::Environment;
use crate::exception::throw_not_implemented;
use crate::frontend::ir::{Reg, U32};
use crate::frontend::maxwell::translate::{TranslatorVisitor, bit, bits};

fn shr<E: Environment + ?Sized>(v: &mut TranslatorVisitor<'_, '_, E>, insn: u64, shift: U32) {
    let dest_reg = Reg::from_u32(bits(insn, 0, 8) as u32);
    let src_reg_a = Reg::from_u32(bits(insn, 8, 8) as u32);
    let is_wrapped = bit(insn, 39);
    let brev = bit(insn, 40);
    let xmode = bit(insn, 43);
    let cc = bit(insn, 47);
    let is_signed = bit(insn, 48);

    if xmode {
        throw_not_implemented("SHR.XMODE");
    }
    if cc {
        throw_not_implemented("SHR.CC");
    }

    let mut base = v.x(src_reg_a);
    if brev {
        base = v.ir.bit_reverse(base);
    }
    let safe_shift = if !is_wrapped {
        shift
    } else {
        let mask = v.ir.imm32(31);
        v.ir.bitwise_and(shift, mask)
    };
    let mut result = if is_signed {
        v.ir.shift_right_arithmetic(base, safe_shift)
    } else {
        v.ir.shift_right_logical(base, safe_shift)
    };

    if !is_wrapped {
        let zero = v.ir.imm32(0);
        let safe_bits = v.ir.imm32(32);

        let is_safe = v.ir.iless_than(shift, safe_bits, false);
        let clamped_value = if is_signed {
            let thirty_one = v.ir.imm32(31);
            v.ir.shift_right_arithmetic(base, thirty_one)
        } else {
            zero
        };
        result = v.ir.select(is_safe, result, clamped_value);
    }
    v.set_x(dest_reg, result);
}

#[allow(non_snake_case)]
impl<'a, 'b, E: Environment + ?Sized> TranslatorVisitor<'a, 'b, E> {
    pub fn SHR_reg(&mut self, insn: u64) {
        let shift = self.get_reg20(insn);
        shr(self, insn, shift);
    }

    pub fn SHR_cbuf(&mut self, insn: u64) {
        let shift = self.get_cbuf(insn);
        shr(self, insn, shift);
    }

    pub fn SHR_imm(&mut self, insn: u64) {
        let shift = self.get_imm20(insn);
        shr(self, insn, shift);
    }
}
