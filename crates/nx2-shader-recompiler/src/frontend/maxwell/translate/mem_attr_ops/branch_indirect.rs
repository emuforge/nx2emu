//! Maxwell indirect branch translators (`BRX`, `JMX`).
//!
//! Ported 1:1 from the upstream reference
//! `shader_recompiler/frontend/maxwell/translate/impl/branch_indirect.cpp`.

use crate::environment::Environment;
use crate::exception::throw_not_implemented;
use crate::frontend::maxwell::translate::{TranslatorVisitor, bit};

fn check(insn: u64) {
    let cbuf_mode = bit(insn, 5);
    let lmt = bit(insn, 6);
    if cbuf_mode {
        throw_not_implemented("Constant buffer mode");
    }
    if lmt {
        throw_not_implemented("LMT");
    }
}

#[allow(non_snake_case)]
impl<'a, 'b, E: Environment + ?Sized> TranslatorVisitor<'a, 'b, E> {
    pub fn BRX(&mut self, insn: u64) {
        check(insn);
    }

    pub fn JMX(&mut self, insn: u64) {
        check(insn);
    }
}
