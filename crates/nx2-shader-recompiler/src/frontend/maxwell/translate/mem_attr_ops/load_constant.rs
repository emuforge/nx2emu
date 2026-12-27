//! Maxwell constant buffer load translator (`LDC`).
//!
//! Ported 1:1 from the upstream reference
//! `shader_recompiler/frontend/maxwell/translate/impl/load_constant.cpp`.

use crate::environment::Environment;
use crate::exception::throw_not_implemented;
use crate::frontend::ir::{IREmitter, U32};
use crate::frontend::maxwell::translate::TranslatorVisitor;
use crate::frontend::maxwell::translate::load_constant_encoding::{LdcEncoding, LdcMode, LdcSize};

fn slot(
    ir: &mut IREmitter<'_>,
    mode: LdcMode,
    imm_index: U32,
    reg: U32,
    imm_offset: U32,
) -> (U32, U32) {
    match mode {
        LdcMode::Default => (imm_index, ir.iadd(reg, imm_offset)),
        LdcMode::IS => {
            // Segmented addressing mode: Ra + imm_offset points into a flat mapping of constant
            // buffer address space.
            let address = ir.iadd(reg, imm_offset);
            let c16 = ir.imm32(16);
            let c0 = ir.imm32(0);
            let index = ir.bit_field_extract(address, c16, c16, false);
            let offset = ir.bit_field_extract(address, c0, c16, false);
            (ir.iadd(index, imm_index), offset)
        }
        LdcMode::IL | LdcMode::ISL => throw_not_implemented(format!("Mode {mode:?}")),
    }
}

#[allow(non_snake_case)]
impl<'a, 'b, E: Environment + ?Sized> TranslatorVisitor<'a, 'b, E> {
    pub fn LDC(&mut self, insn: u64) {
        let ldc = LdcEncoding::new(insn);
        // The bank field has five bits, but a stage has 18 constant buffers. In segmented mode
        // the register adds to the bank, so a bank past the last is out of bounds in both modes.
        if ldc.index() >= 18 {
            throw_not_implemented(format!("Out of bounds constant buffer binding {}", ldc.index()));
        }
        let imm_index = self.ir.imm32(ldc.index() as u32);
        let reg = self.x(ldc.src_reg());
        let imm = self.ir.imm32_i32(ldc.offset() as i32);
        let (index, offset) = slot(&mut self.ir, ldc.mode(), imm_index, reg, imm);
        match ldc.size() {
            LdcSize::U8 => {
                let val = self.ir.get_cbuf_sized(index, offset, 8, false);
                self.set_x(ldc.dest_reg(), val);
            }
            LdcSize::S8 => {
                let val = self.ir.get_cbuf_sized(index, offset, 8, true);
                self.set_x(ldc.dest_reg(), val);
            }
            LdcSize::U16 => {
                let val = self.ir.get_cbuf_sized(index, offset, 16, false);
                self.set_x(ldc.dest_reg(), val);
            }
            LdcSize::S16 => {
                let val = self.ir.get_cbuf_sized(index, offset, 16, true);
                self.set_x(ldc.dest_reg(), val);
            }
            LdcSize::B32 => {
                let val = self.ir.get_cbuf_sized(index, offset, 32, false);
                self.set_x(ldc.dest_reg(), val);
            }
            LdcSize::B64 => {
                if !ldc.dest_reg().is_aligned(2) {
                    throw_not_implemented("Unaligned destination register");
                }
                let vector = self.ir.get_cbuf_sized(index, offset, 64, false);
                for i in 0..2 {
                    let elem = self.ir.composite_extract(vector, i);
                    self.set_x(ldc.dest_reg().offset(i as i32), elem);
                }
            }
            LdcSize::Invalid6 | LdcSize::Invalid7 => {
                throw_not_implemented(format!("Invalid size {}", ldc.size() as u64));
            }
        }
    }
}
