//! Maxwell warp vote translators (`VOTE`, `VOTE_vtg`).
//!
//! Ported 1:1 from the upstream reference
//! `shader_recompiler/frontend/maxwell/translate/impl/vote.cpp`.

use crate::environment::Environment;
use crate::exception::throw_not_implemented;
use crate::frontend::ir::{IREmitter, Pred, Reg, U1};
use crate::frontend::maxwell::translate::{TranslatorVisitor, bit, bits};

fn vote_operation(ir: &mut IREmitter<'_>, pred: U1, vote_op: u64) -> U1 {
    match vote_op {
        0 => ir.vote_all(pred),
        1 => ir.vote_any(pred),
        2 => ir.vote_equal(pred),
        other => throw_not_implemented(format!("Invalid VOTE op {other}")),
    }
}

fn vote_common<E: Environment + ?Sized>(v: &mut TranslatorVisitor<'_, '_, E>, insn: u64) {
    let dest_reg = Reg::from_u32(bits(insn, 0, 8) as u32);
    let pred_a = Pred::from_u32(bits(insn, 39, 3) as u32);
    let neg_pred_a = bit(insn, 42);
    let pred_b = Pred::from_u32(bits(insn, 45, 3) as u32);
    let vote_op = bits(insn, 48, 2);

    let vote_pred = v.ir.get_pred(pred_a, neg_pred_a);
    let voted = vote_operation(&mut v.ir, vote_pred, vote_op);
    v.ir.set_pred(pred_b, voted);
    let ballot = v.ir.subgroup_ballot(vote_pred);
    v.set_x(dest_reg, ballot);
}

#[allow(non_snake_case)]
impl<'a, 'b, E: Environment + ?Sized> TranslatorVisitor<'a, 'b, E> {
    pub fn VOTE(&mut self, insn: u64) {
        vote_common(self, insn);
    }

    pub fn VOTE_vtg(&mut self, _insn: u64) {
        // Stubbed VTG vote.
    }
}
