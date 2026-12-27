//! Maxwell `MOV` and `MOV32I` (move register) instruction translators.
//!
//! Ported 1:1 from the upstream reference `shader_recompiler/frontend/maxwell/translate/impl/move_register.cpp`,
//! including Switch 2 native high-register bank copy encoding in `MOV_reg`.

use crate::environment::Environment;
use crate::exception::throw_not_implemented;
use crate::frontend::ir::{Reg, U32};
use crate::frontend::maxwell::translate::{TranslatorVisitor, bits};

fn mov<E: Environment + ?Sized>(
    v: &mut TranslatorVisitor<'_, '_, E>,
    insn: u64,
    src: U32,
    is_mov32i: bool,
) {
    let dest_reg = Reg::from_u32(bits(insn, 0, 8) as u32);
    let mask = if is_mov32i { bits(insn, 12, 4) } else { bits(insn, 39, 4) };
    if mask != 0xf && mask != 0x1 {
        // Masked MOV is stubbed matching upstream warning and early return.
        return;
    }
    v.set_x(dest_reg, src);
}

#[allow(non_snake_case)]
impl<'a, 'b, E: Environment + ?Sized> TranslatorVisitor<'a, 'b, E> {
    pub fn MOV_reg(&mut self, insn: u64) {
        // Native register copy (lowered native programs only): a MOV with an empty write mask and
        // 0b1010 in bits 44-47, never emitted by Maxwell compilers. Bits 8-9 / 10-11 select the
        // destination / source bank of 256 registers.
        if self.env.has_native_instructions()
            && ((insn >> 39) & 15) == 0
            && ((insn >> 44) & 15) == 10
        {
            let destination_bank = ((insn >> 8) & 3) as u32;
            let source_bank = ((insn >> 10) & 3) as u32;
            if destination_bank > 2 || source_bank > 2 {
                throw_not_implemented("Invalid native register copy bank");
            }
            let destination = Reg::from_u32((insn & 255) as u32 + destination_bank * 256);
            let source = Reg::from_u32(((insn >> 20) & 255) as u32 + source_bank * 256);
            let value = self.x(source);
            self.set_x(destination, value);
            return;
        }
        let src = self.get_reg20(insn);
        mov(self, insn, src, false);
    }

    pub fn MOV_cbuf(&mut self, insn: u64) {
        let src = self.get_cbuf(insn);
        mov(self, insn, src, false);
    }

    pub fn MOV_imm(&mut self, insn: u64) {
        let src = self.get_imm20(insn);
        mov(self, insn, src, false);
    }

    pub fn MOV32I(&mut self, insn: u64) {
        let src = self.get_imm32(insn);
        mov(self, insn, src, true);
    }
}
