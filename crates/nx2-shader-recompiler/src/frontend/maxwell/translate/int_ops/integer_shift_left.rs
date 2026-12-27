//! Maxwell `SHL` (integer shift left) instruction translator.
//!
//! Ported 1:1 from the upstream reference `shader_recompiler/frontend/maxwell/translate/impl/integer_shift_left.cpp`.

use crate::environment::Environment;
use crate::exception::throw_not_implemented;
use crate::frontend::ir::{Reg, U32};
use crate::frontend::maxwell::translate::{TranslatorVisitor, bit, bits};

fn shl<E: Environment + ?Sized>(
    v: &mut TranslatorVisitor<'_, '_, E>,
    insn: u64,
    unsafe_shift: U32,
) {
    let dest_reg = Reg::from_u32(bits(insn, 0, 8) as u32);
    let src_reg_a = Reg::from_u32(bits(insn, 8, 8) as u32);
    let w = bit(insn, 39);
    let x = bit(insn, 43);
    let cc = bit(insn, 47);

    if x {
        throw_not_implemented("SHL.X");
    }
    if cc {
        throw_not_implemented("SHL.CC");
    }
    let base = v.x(src_reg_a);
    let result = if w {
        // When .W is set, the shift value is wrapped.
        let mask = v.ir.imm32(31);
        let shift = v.ir.bitwise_and(unsafe_shift, mask);
        v.ir.shift_left_logical(base, shift)
    } else {
        // When .W is not set, the shift value is clamped between 0 and 32,
        // where a shift of 32 or greater evaluates to 0.
        let thirty_two = v.ir.imm32(32);
        let is_safe = v.ir.iless_than(unsafe_shift, thirty_two, false);
        let unsafe_result = v.ir.shift_left_logical(base, unsafe_shift);
        let zero = v.ir.imm32(0);
        v.ir.select(is_safe, unsafe_result, zero)
    };
    v.set_x(dest_reg, result);
}

#[allow(non_snake_case)]
impl<'a, 'b, E: Environment + ?Sized> TranslatorVisitor<'a, 'b, E> {
    pub fn SHL_reg(&mut self, insn: u64) {
        let shift = self.get_reg20(insn);
        shl(self, insn, shift);
    }

    pub fn SHL_cbuf(&mut self, insn: u64) {
        let shift = self.get_cbuf(insn);
        shl(self, insn, shift);
    }

    pub fn SHL_imm(&mut self, insn: u64) {
        let shift = self.get_imm20(insn);
        shl(self, insn, shift);
    }
}
