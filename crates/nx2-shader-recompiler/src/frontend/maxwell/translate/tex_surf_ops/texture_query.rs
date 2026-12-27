//! Maxwell texture query translators (`TXQ`, `TXQ_b`).
//!
//! Ported 1:1 from the upstream reference `frontend/maxwell/translate/impl/texture_query.cpp`.

use crate::environment::Environment;
use crate::exception::throw_not_implemented;
use crate::frontend::ir::{Reg, U32, Value};
use crate::frontend::maxwell::translate::{TranslatorVisitor, bit, bits};

const MODE_DIMENSION: u64 = 1;

fn query<E: Environment + ?Sized>(
    v: &mut TranslatorVisitor<'_, '_, E>,
    handle: U32,
    mode: u64,
    src_reg: Reg,
    mask: u64,
) -> Value {
    match mode {
        MODE_DIMENSION => {
            let needs_num_mips = ((mask >> 3) & 1) != 0;
            let skip_mips = v.ir.imm1(!needs_num_mips);
            let lod = v.x(src_reg);
            v.ir.image_query_dimension(handle, lod, skip_mips)
        }
        _ => throw_not_implemented(format!("Mode {mode}")),
    }
}

fn translate_txq<E: Environment + ?Sized>(
    v: &mut TranslatorVisitor<'_, '_, E>,
    insn: u64,
    cbuf_offset: Option<u32>,
) {
    let _nodep = bit(insn, 49);
    let mut dest_reg = Reg::from_u32(bits(insn, 0, 8) as u32);
    let mut src_reg = Reg::from_u32(bits(insn, 8, 8) as u32);
    let mode = bits(insn, 22, 3);
    let mask = bits(insn, 31, 4);

    let handle = match cbuf_offset {
        Some(offset) => v.ir.imm32(offset),
        None => {
            let h = v.x(src_reg);
            src_reg = src_reg.offset(1);
            h
        }
    };
    let queried = query(v, handle, mode, src_reg, mask);
    for element in 0..4usize {
        if ((mask >> element) & 1) == 0 {
            continue;
        }
        let val = v.ir.composite_extract(queried, element);
        v.set_x(dest_reg, val);
        dest_reg = dest_reg.offset(1);
    }
}

#[allow(non_snake_case)]
impl<'a, 'b, E: Environment + ?Sized> TranslatorVisitor<'a, 'b, E> {
    pub fn TXQ(&mut self, insn: u64) {
        let cbuf_offset = (bits(insn, 36, 13) as u32) * 4;
        translate_txq(self, insn, Some(cbuf_offset));
    }

    pub fn TXQ_b(&mut self, insn: u64) {
        translate_txq(self, insn, None);
    }
}
