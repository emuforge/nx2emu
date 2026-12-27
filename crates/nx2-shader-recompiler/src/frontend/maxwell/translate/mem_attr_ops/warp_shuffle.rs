//! Maxwell warp shuffle translator (`SHFL`).
//!
//! Ported 1:1 from the upstream reference
//! `shader_recompiler/frontend/maxwell/translate/impl/warp_shuffle.cpp`.

use crate::environment::Environment;
use crate::frontend::ir::{IREmitter, Pred, Reg, U32};
use crate::frontend::maxwell::translate::{TranslatorVisitor, bit, bits};
use crate::stage::Stage;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum ShuffleMode {
    Idx,
    Up,
    Down,
    Bfly,
}

impl ShuffleMode {
    #[inline]
    const fn from_u64(raw: u64) -> Self {
        match raw & 3 {
            0 => Self::Idx,
            1 => Self::Up,
            2 => Self::Down,
            _ => Self::Bfly,
        }
    }
}

const QUAD_MASK: u32 = (28u32 << 8) | 3u32;

fn shuffle_operation(
    ir: &mut IREmitter<'_>,
    value: U32,
    index: U32,
    mask: U32,
    shfl_op: ShuffleMode,
) -> U32 {
    let c0 = ir.imm32(0);
    let c5 = ir.imm32(5);
    let c8 = ir.imm32(8);
    let clamp = ir.bit_field_extract(mask, c0, c5, false);
    let seg_mask = ir.bit_field_extract(mask, c8, c5, false);
    match shfl_op {
        ShuffleMode::Idx => ir.shuffle_index(value, index, clamp, seg_mask),
        ShuffleMode::Up => ir.shuffle_up(value, index, clamp, seg_mask),
        ShuffleMode::Down => ir.shuffle_down(value, index, clamp, seg_mask),
        ShuffleMode::Bfly => ir.shuffle_butterfly(value, index, clamp, seg_mask),
    }
}

fn shuffle<E: Environment + ?Sized>(
    v: &mut TranslatorVisitor<'_, '_, E>,
    insn: u64,
    index: U32,
    mask: U32,
    index_is_imm: bool,
    index_imm: u32,
    mask_is_imm: bool,
    mask_imm: u32,
) {
    let dest_reg = Reg::from_u32(bits(insn, 0, 8) as u32);
    let src_reg = Reg::from_u32(bits(insn, 8, 8) as u32);
    let mode = ShuffleMode::from_u64(bits(insn, 30, 2));
    let pred = Pred::from_u32(bits(insn, 48, 3) as u32);

    let is_quad_candidate = mask_is_imm
        && mask_imm == QUAD_MASK
        && index_is_imm
        && v.env.shader_stage() == Stage::Fragment;
    if is_quad_candidate {
        if mode == ShuffleMode::Idx && index_imm <= 3 {
            let src = v.x(src_reg);
            let lane = v.ir.imm32(index_imm);
            let result = v.ir.quad_broadcast(src, lane);
            v.set_x(dest_reg, result);
            let always_true = v.ir.imm1(true);
            v.ir.set_pred(pred, always_true);
            return;
        }
        if mode == ShuffleMode::Bfly && (1..=3).contains(&index_imm) {
            let src = v.x(src_reg);
            let direction = v.ir.imm32(index_imm - 1);
            let result = v.ir.quad_swap(src, direction);
            v.set_x(dest_reg, result);
            let always_true = v.ir.imm1(true);
            v.ir.set_pred(pred, always_true);
            return;
        }
    }

    let src = v.x(src_reg);
    let result = shuffle_operation(&mut v.ir, src, index, mask, mode);
    let in_bounds = v.ir.get_in_bounds_from_op(result);
    v.ir.set_pred(pred, in_bounds);
    v.set_x(dest_reg, result);
}

#[allow(non_snake_case)]
impl<'a, 'b, E: Environment + ?Sized> TranslatorVisitor<'a, 'b, E> {
    pub fn SHFL(&mut self, insn: u64) {
        let src_a_imm = bits(insn, 20, 5) as u32;
        let index_is_imm = bit(insn, 28);
        let mask_is_imm = bit(insn, 29);
        let src_b_imm = bits(insn, 34, 13) as u32;

        let src_a = if index_is_imm { self.ir.imm32(src_a_imm) } else { self.get_reg20(insn) };
        let src_b = if mask_is_imm { self.ir.imm32(src_b_imm) } else { self.get_reg39(insn) };
        shuffle(self, insn, src_a, src_b, index_is_imm, src_a_imm, mask_is_imm, src_b_imm);
    }
}
