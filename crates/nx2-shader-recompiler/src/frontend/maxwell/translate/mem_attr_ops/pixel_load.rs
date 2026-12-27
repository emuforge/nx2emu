//! Maxwell pixel load translator (`PIXLD`).
//!
//! Ported 1:1 from the upstream reference
//! `shader_recompiler/frontend/maxwell/translate/impl/pixel_load.cpp`.

use crate::environment::Environment;
use crate::exception::throw_not_implemented;
use crate::frontend::ir::{Pred, Reg};
use crate::frontend::maxwell::translate::{TranslatorVisitor, bits, sbits};

const PIXLD_MODE_MY_INDEX: u64 = 5;

#[allow(non_snake_case)]
impl<'a, 'b, E: Environment + ?Sized> TranslatorVisitor<'a, 'b, E> {
    pub fn PIXLD(&mut self, insn: u64) {
        let mode = bits(insn, 31, 3);
        let dest_reg = Reg::from_u32(bits(insn, 0, 8) as u32);
        let addr_reg = Reg::from_u32(bits(insn, 8, 8) as u32);
        let addr_offset = sbits(insn, 20, 8);
        let dest_pred = Pred::from_u32(bits(insn, 45, 3) as u32);

        if dest_pred != Pred::PT {
            throw_not_implemented("Destination predicate");
        }
        if addr_reg != Reg::RZ || addr_offset != 0 {
            throw_not_implemented("Non-zero source register");
        }
        match mode {
            PIXLD_MODE_MY_INDEX => {
                let sample_id = self.ir.sample_id();
                self.set_x(dest_reg, sample_id);
            }
            _ => throw_not_implemented(format!("Mode {mode}")),
        }
    }
}
