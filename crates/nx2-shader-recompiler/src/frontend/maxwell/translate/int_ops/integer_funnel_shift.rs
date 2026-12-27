//! Maxwell `SHF` (integer funnel shift) instruction translator.
//!
//! Ported 1:1 from the upstream reference `shader_recompiler/frontend/maxwell/translate/impl/integer_funnel_shift.cpp`.

use crate::environment::Environment;
use crate::exception::throw_not_implemented;
use crate::frontend::ir::{IREmitter, Reg, U32, U64};
use crate::frontend::maxwell::translate::{TranslatorVisitor, bit, bits};

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum MaxShift {
    U32,
    Undefined,
    U64,
    S64,
}

impl MaxShift {
    const fn from_u64(raw: u64) -> Self {
        match raw & 3 {
            0 => Self::U32,
            1 => Self::Undefined,
            2 => Self::U64,
            _ => Self::S64,
        }
    }
}

fn packed_shift(
    ir: &mut IREmitter<'_>,
    packed_int: U64,
    safe_shift: U32,
    right_shift: bool,
    is_signed: bool,
) -> U64 {
    if !right_shift {
        return ir.shift_left_logical(packed_int, safe_shift);
    }
    if is_signed {
        return ir.shift_right_arithmetic(packed_int, safe_shift);
    }
    ir.shift_right_logical(packed_int, safe_shift)
}

fn shf<E: Environment + ?Sized>(
    v: &mut TranslatorVisitor<'_, '_, E>,
    insn: u64,
    shift: U32,
    high_bits: U32,
    right_shift: bool,
) {
    let dest_reg = Reg::from_u32(bits(insn, 0, 8) as u32);
    let lo_bits_reg = Reg::from_u32(bits(insn, 8, 8) as u32);
    let max_shift_mode = MaxShift::from_u64(bits(insn, 37, 2));
    let cc = bit(insn, 47);
    let x_mode = bits(insn, 48, 2);
    let wrap = bit(insn, 50);

    if cc {
        throw_not_implemented("SHF CC");
    }
    if x_mode != 0 {
        throw_not_implemented("SHF X Mode");
    }
    if max_shift_mode == MaxShift::Undefined {
        throw_not_implemented("SHF Use of undefined MaxShift value");
    }
    let low_bits = v.x(lo_bits_reg);
    let pair = v.ir.composite_construct_2(low_bits, high_bits);
    let packed_int = v.ir.pack_uint_2x32(pair);
    let max_shift = if max_shift_mode == MaxShift::U32 { v.ir.imm32(32) } else { v.ir.imm32(63) };
    let wrap_mask = v.ir.imm32(if max_shift_mode == MaxShift::U32 { 31 } else { 63 });
    let safe_shift =
        if wrap { v.ir.bitwise_and(shift, wrap_mask) } else { v.ir.umin(shift, max_shift) };

    let is_signed = max_shift_mode == MaxShift::S64;
    let shifted_value = packed_shift(&mut v.ir, packed_int, safe_shift, right_shift, is_signed);
    let unpacked_value = v.ir.unpack_uint_2x32(shifted_value);

    let result = v.ir.composite_extract(unpacked_value, usize::from(!right_shift));
    v.set_x(dest_reg, result);
}

#[allow(non_snake_case)]
impl<'a, 'b, E: Environment + ?Sized> TranslatorVisitor<'a, 'b, E> {
    pub fn SHF_l_reg(&mut self, insn: u64) {
        let shift = self.get_reg20(insn);
        let high_bits = self.get_reg39(insn);
        shf(self, insn, shift, high_bits, false);
    }

    pub fn SHF_l_imm(&mut self, insn: u64) {
        let shift = self.get_imm20(insn);
        let high_bits = self.get_reg39(insn);
        shf(self, insn, shift, high_bits, false);
    }

    pub fn SHF_r_reg(&mut self, insn: u64) {
        let shift = self.get_reg20(insn);
        let high_bits = self.get_reg39(insn);
        shf(self, insn, shift, high_bits, true);
    }

    pub fn SHF_r_imm(&mut self, insn: u64) {
        let shift = self.get_imm20(insn);
        let high_bits = self.get_reg39(insn);
        shf(self, insn, shift, high_bits, true);
    }
}
