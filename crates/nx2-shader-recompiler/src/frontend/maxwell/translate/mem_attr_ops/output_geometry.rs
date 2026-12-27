//! Maxwell geometry shader output translators (`OUT_reg`, `OUT_cbuf`, `OUT_imm`).
//!
//! Ported 1:1 from the upstream reference
//! `shader_recompiler/frontend/maxwell/translate/impl/output_geometry.cpp`.

use crate::environment::Environment;
use crate::frontend::ir::{Reg, U32};
use crate::frontend::maxwell::translate::{TranslatorVisitor, bit, bits};

fn out_common<E: Environment + ?Sized>(
    v: &mut TranslatorVisitor<'_, '_, E>,
    insn: u64,
    stream_index: U32,
) {
    let dest_reg = Reg::from_u32(bits(insn, 0, 8) as u32);
    let emit = bit(insn, 39);
    let cut = bit(insn, 40);

    let mask = v.ir.imm32(0b11);
    let stream_index = v.ir.bitwise_and(stream_index, mask);

    if emit {
        v.ir.emit_vertex(stream_index);
    }
    if cut {
        v.ir.end_primitive(stream_index);
    }
    // Host does not need the output register, write 0 to avoid undefined reads.
    let zero = v.ir.imm32(0);
    v.set_x(dest_reg, zero);
}

#[allow(non_snake_case)]
impl<'a, 'b, E: Environment + ?Sized> TranslatorVisitor<'a, 'b, E> {
    pub fn OUT_reg(&mut self, insn: u64) {
        let stream = self.get_reg20(insn);
        out_common(self, insn, stream);
    }

    pub fn OUT_cbuf(&mut self, insn: u64) {
        let stream = self.get_cbuf(insn);
        out_common(self, insn, stream);
    }

    pub fn OUT_imm(&mut self, insn: u64) {
        let stream = self.get_imm20(insn);
        out_common(self, insn, stream);
    }
}
