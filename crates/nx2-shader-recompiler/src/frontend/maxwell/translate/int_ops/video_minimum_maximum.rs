//! Maxwell `VMNMX` (video minimum / maximum) instruction translator.
//!
//! Ported 1:1 from the upstream reference `shader_recompiler/frontend/maxwell/translate/impl/video_minimum_maximum.cpp`.

use crate::environment::Environment;
use crate::exception::throw_not_implemented;
use crate::frontend::ir::{IREmitter, Reg, U32};
use crate::frontend::maxwell::translate::video_helper::{
    VideoWidth, extract_video_operand_value, get_video_source_width,
};
use crate::frontend::maxwell::translate::{TranslatorVisitor, bit, bits};

fn apply_video_min_max_op(
    ir: &mut IREmitter<'_>,
    lhs: U32,
    rhs: U32,
    op: u64,
    is_signed: bool,
) -> U32 {
    match op {
        5 => ir.imin(lhs, rhs, is_signed),
        6 => ir.imax(lhs, rhs, is_signed),
        other => throw_not_implemented(format!("VMNMX op {other}")),
    }
}

#[allow(non_snake_case)]
impl<'a, 'b, E: Environment + ?Sized> TranslatorVisitor<'a, 'b, E> {
    pub fn VMNMX(&mut self, insn: u64) {
        let dest_reg = Reg::from_u32(bits(insn, 0, 8) as u32);
        let src_b_imm = bits(insn, 20, 16) as u32;
        let src_b_selector = bits(insn, 28, 2) as u32;
        let src_b_width = VideoWidth::from_u64(bits(insn, 29, 2));
        let src_a_selector = bits(insn, 36, 2) as u32;
        let src_a_width = VideoWidth::from_u64(bits(insn, 37, 2));
        let cc = bit(insn, 47);
        let src_a_signed = bit(insn, 48);
        let src_b_signed = bit(insn, 49);
        let is_src_b_reg = bit(insn, 50);
        let op = bits(insn, 51, 3);
        let dest_sign = bit(insn, 54);
        let sat = bit(insn, 55);
        let mx = bit(insn, 56);

        if cc {
            throw_not_implemented("VMNMX CC");
        }
        if sat {
            throw_not_implemented("VMNMX SAT");
        }

        let is_b_imm = !is_src_b_reg;
        let src_a = self.get_reg8(insn);
        let src_b = if is_b_imm { self.ir.imm32(src_b_imm) } else { self.get_reg20(insn) };
        let src_c = self.get_reg39(insn);

        let a_width = src_a_width;
        let b_width = get_video_source_width(src_b_width, is_b_imm);

        let a_selector = src_a_selector;
        // Immediate values cannot have a selector
        let b_selector = if is_b_imm { 0u32 } else { src_b_selector };

        let op_a =
            extract_video_operand_value(&mut self.ir, src_a, a_width, a_selector, src_a_signed);
        let op_b =
            extract_video_operand_value(&mut self.ir, src_b, b_width, b_selector, src_b_signed);

        // First operation's sign is only dependent on operand b's sign
        let op_1_signed = src_b_signed;

        let lhs = if mx {
            self.ir.imax(op_a, op_b, op_1_signed)
        } else {
            self.ir.imin(op_a, op_b, op_1_signed)
        };
        let result = apply_video_min_max_op(&mut self.ir, lhs, src_c, op, dest_sign);
        self.set_x(dest_reg, result);
    }
}
