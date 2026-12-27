//! Maxwell `R2P` (move register to predicate or condition code) instruction translator.
//!
//! Ported 1:1 from the upstream reference `shader_recompiler/frontend/maxwell/translate/impl/move_register_to_predicate.cpp`.

use crate::environment::Environment;
use crate::exception::throw_logic_error;
use crate::frontend::ir::{IREmitter, Pred, Reg, U1, U32};
use crate::frontend::maxwell::translate::{TranslatorVisitor, bit, bits};

fn set_flag(ir: &mut IREmitter<'_>, inv_mask_bit: U1, src_bit: U1, index: u32) {
    match index {
        0 => {
            let cur = ir.get_z_flag();
            let val = ir.select(inv_mask_bit, cur, src_bit);
            ir.set_z_flag(val);
        }
        1 => {
            let cur = ir.get_s_flag();
            let val = ir.select(inv_mask_bit, cur, src_bit);
            ir.set_s_flag(val);
        }
        2 => {
            let cur = ir.get_c_flag();
            let val = ir.select(inv_mask_bit, cur, src_bit);
            ir.set_c_flag(val);
        }
        3 => {
            let cur = ir.get_o_flag();
            let val = ir.select(inv_mask_bit, cur, src_bit);
            ir.set_o_flag(val);
        }
        _ => throw_logic_error("Unreachable R2P index"),
    }
}

fn read_bit(
    ir: &mut IREmitter<'_>,
    src: U32,
    offset_base: u32,
    count: U32,
    zero: U32,
    index: u32,
) -> U1 {
    let offset = ir.imm32(offset_base + index);
    let extracted = ir.bit_field_extract(src, offset, count, false);
    ir.inot_equal(extracted, zero)
}

fn r2p<E: Environment + ?Sized>(v: &mut TranslatorVisitor<'_, '_, E>, insn: u64, mask: U32) {
    let src_reg = Reg::from_u32(bits(insn, 8, 8) as u32);
    let cc_mode = bit(insn, 40);
    let byte_selector = bits(insn, 41, 2) as u32;

    let src = v.x(src_reg);
    let count = v.ir.imm32(1);
    let zero = v.ir.imm32(0);
    let pr_mode = !cc_mode;
    let num_items = if pr_mode { 7u32 } else { 4u32 };
    let offset_base = byte_selector * 8;
    // Plain compares, not GetZeroFromOp: constant propagation does not fold an instruction with a
    // pseudo-operation. When the mask is immediate (common for lowered predicate save/restore),
    // skip masked-off predicates/flags directly instead of emitting redundant selects.
    if mask.is_immediate(v.ir.arena) {
        // Only the predicates or flags the mask selects change.
        let mask_bits = mask.u32(v.ir.arena);
        for index in 0..num_items {
            if ((mask_bits >> index) & 1) == 0 {
                continue;
            }
            let src_bit = read_bit(&mut v.ir, src, offset_base, count, zero, index);
            if pr_mode {
                v.ir.set_pred(Pred::from_u32(index), src_bit);
            } else {
                let not_masked = v.ir.imm1(false);
                set_flag(&mut v.ir, not_masked, src_bit, index);
            }
        }
        return;
    }
    for index in 0..num_items {
        let src_bit = read_bit(&mut v.ir, src, offset_base, count, zero, index);
        let idx_imm = v.ir.imm32(index);
        let mask_bfe = v.ir.bit_field_extract(mask, idx_imm, count, false);
        let inv_mask_bit = v.ir.iequal(mask_bfe, zero);
        if pr_mode {
            let pred = Pred::from_u32(index);
            let cur = v.ir.get_pred(pred, false);
            let val = v.ir.select(inv_mask_bit, cur, src_bit);
            v.ir.set_pred(pred, val);
        } else {
            set_flag(&mut v.ir, inv_mask_bit, src_bit, index);
        }
    }
}

#[allow(non_snake_case)]
impl<'a, 'b, E: Environment + ?Sized> TranslatorVisitor<'a, 'b, E> {
    pub fn R2P_reg(&mut self, insn: u64) {
        let mask = self.get_reg20(insn);
        r2p(self, insn, mask);
    }

    pub fn R2P_cbuf(&mut self, insn: u64) {
        let mask = self.get_cbuf(insn);
        r2p(self, insn, mask);
    }

    pub fn R2P_imm(&mut self, insn: u64) {
        let mask = self.get_imm20(insn);
        r2p(self, insn, mask);
    }
}
