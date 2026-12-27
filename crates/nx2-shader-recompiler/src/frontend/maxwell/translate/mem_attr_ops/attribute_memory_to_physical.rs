//! Maxwell attribute memory logical-to-physical address translator (`AL2P`).
//!
//! Ported 1:1 from the upstream reference
//! `shader_recompiler/frontend/maxwell/translate/impl/attribute_memory_to_physical.cpp`.

use crate::environment::Environment;
use crate::exception::throw_not_implemented;
use crate::frontend::ir::Reg;
use crate::frontend::maxwell::translate::{TranslatorVisitor, bits, sbits};

#[allow(non_snake_case)]
impl<'a, 'b, E: Environment + ?Sized> TranslatorVisitor<'a, 'b, E> {
    pub fn AL2P(&mut self, insn: u64) {
        let result_register = Reg::from_u32(bits(insn, 0, 8) as u32);
        let indexing_register = Reg::from_u32(bits(insn, 8, 8) as u32);
        let offset = sbits(insn, 20, 11);
        let bitsize = bits(insn, 47, 2);
        if bitsize != 0 {
            throw_not_implemented(format!("BitSize {bitsize}"));
        }
        let converted_offset = self.ir.imm32(offset as u32);
        let index = self.x(indexing_register);
        let result = self.ir.iadd(index, converted_offset);
        self.set_x(result_register, result);
    }
}
