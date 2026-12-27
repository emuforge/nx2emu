//! Constant propagation and algebraic folding pass
//! (ported 1:1 from the upstream reference `ir_opt/constant_propagation_pass.cpp`).

use crate::environment::Environment;
use crate::exception::throw_not_implemented;
use crate::frontend::ir::attribute::Attribute;
use crate::frontend::ir::basic_block::IrArena;
use crate::frontend::ir::ir_emitter::IREmitter;
use crate::frontend::ir::opcodes::Opcode;
use crate::frontend::ir::pred::Pred;
use crate::frontend::ir::program::Program;
use crate::frontend::ir::reg::Reg;
use crate::frontend::ir::ty::Type;
use crate::frontend::ir::value::{BlockRef, InstRef, Value};
use crate::ir_opt::predicate_mask::{MASK_UNKNOWN, is_mask_constant, mask_values};
use crate::shader_info::{ReplaceConstant, TextureType};

fn fold_commutative_u32(
    arena: &mut IrArena,
    inst_ref: InstRef,
    imm_fn: fn(u32, u32) -> u32,
) -> bool {
    let lhs = arena.inst(inst_ref).arg(0);
    let rhs = arena.inst(inst_ref).arg(1);
    let is_lhs_imm = lhs.is_immediate(arena);
    let is_rhs_imm = rhs.is_immediate(arena);

    if is_lhs_imm && is_rhs_imm {
        let res = imm_fn(lhs.u32(arena), rhs.u32(arena));
        arena.replace_uses_with(inst_ref, Value::U32(res));
        return false;
    }
    let op = arena.inst(inst_ref).opcode();
    if is_lhs_imm && !is_rhs_imm {
        let rhs_inst_ref = rhs.inst_recursive(arena);
        let rhs_op = arena.inst(rhs_inst_ref).opcode();
        let rhs_a1 = arena.inst(rhs_inst_ref).arg(1);
        if rhs_op == op && rhs_a1.is_immediate(arena) {
            let rhs_a0 = arena.inst(rhs_inst_ref).arg(0);
            let combined = imm_fn(lhs.u32(arena), rhs_a1.u32(arena));
            arena.set_arg(inst_ref, 0, rhs_a0);
            arena.set_arg(inst_ref, 1, Value::U32(combined));
        } else {
            arena.set_arg(inst_ref, 0, rhs);
            arena.set_arg(inst_ref, 1, lhs);
        }
    } else if !is_lhs_imm && is_rhs_imm {
        let lhs_inst_ref = lhs.inst_recursive(arena);
        let lhs_op = arena.inst(lhs_inst_ref).opcode();
        let lhs_a1 = arena.inst(lhs_inst_ref).arg(1);
        if lhs_op == op && lhs_a1.is_immediate(arena) {
            let lhs_a0 = arena.inst(lhs_inst_ref).arg(0);
            let combined = imm_fn(rhs.u32(arena), lhs_a1.u32(arena));
            arena.set_arg(inst_ref, 0, lhs_a0);
            arena.set_arg(inst_ref, 1, Value::U32(combined));
        }
    }
    true
}

fn fold_commutative_u64(
    arena: &mut IrArena,
    inst_ref: InstRef,
    imm_fn: fn(u64, u64) -> u64,
) -> bool {
    let lhs = arena.inst(inst_ref).arg(0);
    let rhs = arena.inst(inst_ref).arg(1);
    let is_lhs_imm = lhs.is_immediate(arena);
    let is_rhs_imm = rhs.is_immediate(arena);

    if is_lhs_imm && is_rhs_imm {
        let res = imm_fn(lhs.u64(arena), rhs.u64(arena));
        arena.replace_uses_with(inst_ref, Value::U64(res));
        return false;
    }
    let op = arena.inst(inst_ref).opcode();
    if is_lhs_imm && !is_rhs_imm {
        let rhs_inst_ref = rhs.inst_recursive(arena);
        let rhs_op = arena.inst(rhs_inst_ref).opcode();
        let rhs_a1 = arena.inst(rhs_inst_ref).arg(1);
        if rhs_op == op && rhs_a1.is_immediate(arena) {
            let rhs_a0 = arena.inst(rhs_inst_ref).arg(0);
            let combined = imm_fn(lhs.u64(arena), rhs_a1.u64(arena));
            arena.set_arg(inst_ref, 0, rhs_a0);
            arena.set_arg(inst_ref, 1, Value::U64(combined));
        } else {
            arena.set_arg(inst_ref, 0, rhs);
            arena.set_arg(inst_ref, 1, lhs);
        }
    } else if !is_lhs_imm && is_rhs_imm {
        let lhs_inst_ref = lhs.inst_recursive(arena);
        let lhs_op = arena.inst(lhs_inst_ref).opcode();
        let lhs_a1 = arena.inst(lhs_inst_ref).arg(1);
        if lhs_op == op && lhs_a1.is_immediate(arena) {
            let lhs_a0 = arena.inst(lhs_inst_ref).arg(0);
            let combined = imm_fn(rhs.u64(arena), lhs_a1.u64(arena));
            arena.set_arg(inst_ref, 0, lhs_a0);
            arena.set_arg(inst_ref, 1, Value::U64(combined));
        }
    }
    true
}

fn fold_commutative_bool(
    arena: &mut IrArena,
    inst_ref: InstRef,
    imm_fn: fn(bool, bool) -> bool,
) -> bool {
    let lhs = arena.inst(inst_ref).arg(0);
    let rhs = arena.inst(inst_ref).arg(1);
    let is_lhs_imm = lhs.is_immediate(arena);
    let is_rhs_imm = rhs.is_immediate(arena);

    if is_lhs_imm && is_rhs_imm {
        let res = imm_fn(lhs.u1(arena), rhs.u1(arena));
        arena.replace_uses_with(inst_ref, Value::U1(res));
        return false;
    }
    let op = arena.inst(inst_ref).opcode();
    if is_lhs_imm && !is_rhs_imm {
        let rhs_inst_ref = rhs.inst_recursive(arena);
        let rhs_op = arena.inst(rhs_inst_ref).opcode();
        let rhs_a1 = arena.inst(rhs_inst_ref).arg(1);
        if rhs_op == op && rhs_a1.is_immediate(arena) {
            let rhs_a0 = arena.inst(rhs_inst_ref).arg(0);
            let combined = imm_fn(lhs.u1(arena), rhs_a1.u1(arena));
            arena.set_arg(inst_ref, 0, rhs_a0);
            arena.set_arg(inst_ref, 1, Value::U1(combined));
        } else {
            arena.set_arg(inst_ref, 0, rhs);
            arena.set_arg(inst_ref, 1, lhs);
        }
    } else if !is_lhs_imm && is_rhs_imm {
        let lhs_inst_ref = lhs.inst_recursive(arena);
        let lhs_op = arena.inst(lhs_inst_ref).opcode();
        let lhs_a1 = arena.inst(lhs_inst_ref).arg(1);
        if lhs_op == op && lhs_a1.is_immediate(arena) {
            let lhs_a0 = arena.inst(lhs_inst_ref).arg(0);
            let combined = imm_fn(rhs.u1(arena), lhs_a1.u1(arena));
            arena.set_arg(inst_ref, 0, lhs_a0);
            arena.set_arg(inst_ref, 1, Value::U1(combined));
        }
    }
    true
}

fn can_fold_immediates(arena: &IrArena, inst_ref: InstRef) -> bool {
    arena.are_all_args_immediates(inst_ref)
        && !arena.inst(inst_ref).has_associated_pseudo_operation()
}

fn are_equal(arena: &IrArena, values: &[Value; 3]) -> bool {
    let equal = |lhs: Value, rhs: Value| -> bool {
        let lhs = lhs.resolve(arena);
        let rhs = rhs.resolve(arena);
        if lhs == rhs {
            return true;
        }
        if !lhs.is_immediate(arena) && !rhs.is_immediate(arena) {
            let li = arena.inst(lhs.inst());
            let ri = arena.inst(rhs.inst());
            if li.opcode() == Opcode::GetCbufU32
                && ri.opcode() == Opcode::GetCbufU32
                && li.arg(0) == ri.arg(0)
                && li.arg(1) == ri.arg(1)
            {
                return true;
            }
        }
        false
    };
    equal(values[0], values[1]) && equal(values[1], values[2])
}

fn fold_get_register(arena: &mut IrArena, inst_ref: InstRef) {
    if arena.inst(inst_ref).arg(0).reg() == Reg::RZ {
        arena.replace_uses_with(inst_ref, Value::U32(0));
    }
}

fn fold_get_pred(arena: &mut IrArena, inst_ref: InstRef) {
    if arena.inst(inst_ref).arg(0).pred() == Pred::PT {
        arena.replace_uses_with(inst_ref, Value::U1(true));
    }
}

fn fold_xmad_multiply_add(arena: &mut IrArena, block: BlockRef, inst_ref: InstRef) -> bool {
    let zero = Value::U32(0);
    let sixteen = Value::U32(16);
    let (Some(r25), Some(r27)) = (
        arena.inst(inst_ref).arg(0).try_inst_recursive(arena),
        arena.inst(inst_ref).arg(1).try_inst_recursive(arena),
    ) else {
        return false;
    };
    if arena.inst(r27).opcode() != Opcode::IAdd32 {
        return false;
    }
    if arena.inst(r25).opcode() != Opcode::ShiftLeftLogical32 || arena.inst(r25).arg(1) != sixteen {
        return false;
    }
    let Some(r24) = arena.inst(r25).arg(0).try_inst_recursive(arena) else {
        return false;
    };
    if arena.inst(r24).opcode() != Opcode::IMul32 {
        return false;
    }
    let (Some(r22), Some(r23)) = (
        arena.inst(r24).arg(0).try_inst_recursive(arena),
        arena.inst(r24).arg(1).try_inst_recursive(arena),
    ) else {
        return false;
    };
    if arena.inst(r22).opcode() != Opcode::BitFieldUExtract
        || arena.inst(r23).opcode() != Opcode::BitFieldUExtract
    {
        return false;
    }
    if arena.inst(r22).arg(1) != sixteen || arena.inst(r22).arg(2) != sixteen {
        return false;
    }
    if arena.inst(r23).arg(1) != sixteen || arena.inst(r23).arg(2) != sixteen {
        return false;
    }
    let Some(r11) = arena.inst(r23).arg(0).try_inst_recursive(arena) else {
        return false;
    };
    if arena.inst(r11).opcode() != Opcode::BitFieldInsert
        || arena.inst(r11).arg(2) != sixteen
        || arena.inst(r11).arg(3) != sixteen
    {
        return false;
    }
    let (Some(r8), Some(r10)) = (
        arena.inst(r11).arg(0).try_inst_recursive(arena),
        arena.inst(r11).arg(1).try_inst_recursive(arena),
    ) else {
        return false;
    };
    if arena.inst(r8).opcode() != Opcode::IMul32
        || arena.inst(r10).opcode() != Opcode::BitFieldUExtract
    {
        return false;
    }
    let (Some(r6), Some(r7)) = (
        arena.inst(r8).arg(0).try_inst_recursive(arena),
        arena.inst(r8).arg(1).try_inst_recursive(arena),
    ) else {
        return false;
    };
    if arena.inst(r6).opcode() != Opcode::BitFieldUExtract
        || arena.inst(r7).opcode() != Opcode::BitFieldUExtract
    {
        return false;
    }
    if arena.inst(r6).arg(1) != zero || arena.inst(r6).arg(2) != sixteen {
        return false;
    }
    if arena.inst(r7).arg(1) != sixteen || arena.inst(r7).arg(2) != sixteen {
        return false;
    }
    let (Some(r26), Some(r18)) = (
        arena.inst(r27).arg(0).try_inst_recursive(arena),
        arena.inst(r27).arg(1).try_inst_recursive(arena),
    ) else {
        return false;
    };
    if arena.inst(r26).opcode() != Opcode::ShiftLeftLogical32 || arena.inst(r26).arg(1) != sixteen {
        return false;
    }
    if arena.inst(r26).arg(0).try_inst_recursive(arena) != Some(r11) {
        return false;
    }
    if arena.inst(r18).opcode() != Opcode::IAdd32 {
        return false;
    }
    let Some(r17) = arena.inst(r18).arg(0).try_inst_recursive(arena) else {
        return false;
    };
    if arena.inst(r17).opcode() != Opcode::IMul32 {
        return false;
    }
    let (Some(r15), Some(r16)) = (
        arena.inst(r17).arg(0).try_inst_recursive(arena),
        arena.inst(r17).arg(1).try_inst_recursive(arena),
    ) else {
        return false;
    };
    if arena.inst(r15).opcode() != Opcode::BitFieldUExtract
        || arena.inst(r16).opcode() != Opcode::BitFieldUExtract
    {
        return false;
    }
    if arena.inst(r15).arg(1) != zero
        || arena.inst(r16).arg(1) != zero
        || arena.inst(r10).arg(1) != zero
    {
        return false;
    }
    if arena.inst(r15).arg(2) != sixteen
        || arena.inst(r16).arg(2) != sixteen
        || arena.inst(r10).arg(2) != sixteen
    {
        return false;
    }
    let op_as = [
        arena.inst(r7).arg(0).resolve(arena),
        arena.inst(r16).arg(0).resolve(arena),
        arena.inst(r10).arg(0).resolve(arena),
    ];
    let op_bs = [
        arena.inst(r22).arg(0).resolve(arena),
        arena.inst(r6).arg(0).resolve(arena),
        arena.inst(r15).arg(0).resolve(arena),
    ];
    let op_c = arena.inst(r18).arg(1);
    if !are_equal(arena, &op_as) || !are_equal(arena, &op_bs) {
        return false;
    }
    let rep = {
        let mut ir = IREmitter::at(arena, block, Some(inst_ref));
        let prod = ir.imul(op_as[0], op_bs[1]);
        ir.iadd(prod, op_c)
    };
    arena.replace_uses_with(inst_ref, rep);
    true
}

fn fold_xmad_multiply(arena: &mut IrArena, block: BlockRef, inst_ref: InstRef) -> bool {
    let (Some(lhs_shl), Some(rhs_mul)) = (
        arena.inst(inst_ref).arg(0).try_inst_recursive(arena),
        arena.inst(inst_ref).arg(1).try_inst_recursive(arena),
    ) else {
        return false;
    };
    if arena.inst(lhs_shl).opcode() != Opcode::ShiftLeftLogical32
        || arena.inst(lhs_shl).arg(1) != Value::U32(16)
    {
        return false;
    }
    let Some(lhs_mul) = arena.inst(lhs_shl).arg(0).try_inst_recursive(arena) else {
        return false;
    };
    if arena.inst(lhs_mul).opcode() != Opcode::IMul32
        || arena.inst(rhs_mul).opcode() != Opcode::IMul32
    {
        return false;
    }
    let factor_b = arena.inst(lhs_mul).arg(1);
    if factor_b.resolve(arena) != arena.inst(rhs_mul).arg(1).resolve(arena) {
        return false;
    }
    let (Some(lhs_bfe), Some(rhs_bfe)) = (
        arena.inst(lhs_mul).arg(0).try_inst_recursive(arena),
        arena.inst(rhs_mul).arg(0).try_inst_recursive(arena),
    ) else {
        return false;
    };
    if arena.inst(lhs_bfe).opcode() != Opcode::BitFieldUExtract
        || arena.inst(rhs_bfe).opcode() != Opcode::BitFieldUExtract
    {
        return false;
    }
    if arena.inst(lhs_bfe).arg(1) != Value::U32(16) || arena.inst(lhs_bfe).arg(2) != Value::U32(16)
    {
        return false;
    }
    if arena.inst(rhs_bfe).arg(1) != Value::U32(0) || arena.inst(rhs_bfe).arg(2) != Value::U32(16) {
        return false;
    }
    let factor_a = arena.inst(lhs_bfe).arg(0);
    if factor_a.resolve(arena) != arena.inst(rhs_bfe).arg(0).resolve(arena) {
        return false;
    }
    let rep = {
        let mut ir = IREmitter::at(arena, block, Some(inst_ref));
        ir.imul(factor_a, factor_b)
    };
    arena.replace_uses_with(inst_ref, rep);
    true
}

fn fold_halves_recombine(arena: &mut IrArena, inst_ref: InstRef) -> bool {
    for arg in 0..2 {
        let (Some(shl), Some(low)) = (
            arena.inst(inst_ref).arg(arg).try_inst_recursive(arena),
            arena.inst(inst_ref).arg(1 - arg).try_inst_recursive(arena),
        ) else {
            continue;
        };
        if arena.inst(shl).opcode() != Opcode::ShiftLeftLogical32
            || arena.inst(shl).arg(1) != Value::U32(16)
            || arena.inst(low).opcode() != Opcode::BitFieldUExtract
            || arena.inst(low).arg(1) != Value::U32(0)
            || arena.inst(low).arg(2) != Value::U32(16)
        {
            continue;
        }
        let Some(high) = arena.inst(shl).arg(0).try_inst_recursive(arena) else {
            continue;
        };
        if arena.inst(high).opcode() != Opcode::BitFieldUExtract
            || arena.inst(high).arg(1) != Value::U32(16)
            || arena.inst(high).arg(2) != Value::U32(16)
            || arena.inst(high).arg(0).resolve(arena) != arena.inst(low).arg(0).resolve(arena)
        {
            continue;
        }
        let val = arena.inst(low).arg(0);
        arena.replace_uses_with(inst_ref, val);
        return true;
    }
    false
}

fn fold_add_u32(arena: &mut IrArena, block: BlockRef, inst_ref: InstRef) {
    if arena.inst(inst_ref).has_associated_pseudo_operation() {
        return;
    }
    if !fold_commutative_u32(arena, inst_ref, u32::wrapping_add) {
        return;
    }
    let rhs = arena.inst(inst_ref).arg(1);
    if rhs.is_immediate(arena) && rhs.u32(arena) == 0 {
        let lhs = arena.inst(inst_ref).arg(0);
        arena.replace_uses_with(inst_ref, lhs);
        return;
    }
    if fold_halves_recombine(arena, inst_ref) {
        return;
    }
    if fold_xmad_multiply(arena, block, inst_ref) {
        return;
    }
    fold_xmad_multiply_add(arena, block, inst_ref);
}

fn fold_add_u64(arena: &mut IrArena, inst_ref: InstRef) {
    if arena.inst(inst_ref).has_associated_pseudo_operation() {
        return;
    }
    if !fold_commutative_u64(arena, inst_ref, u64::wrapping_add) {
        return;
    }
    let rhs = arena.inst(inst_ref).arg(1);
    if rhs.is_immediate(arena) && rhs.u64(arena) == 0 {
        let lhs = arena.inst(inst_ref).arg(0);
        arena.replace_uses_with(inst_ref, lhs);
    }
}

fn fold_imul32(arena: &mut IrArena, inst_ref: InstRef) {
    if can_fold_immediates(arena, inst_ref) {
        let a = arena.inst(inst_ref).arg(0).u32(arena);
        let b = arena.inst(inst_ref).arg(1).u32(arena);
        arena.replace_uses_with(inst_ref, Value::U32(a.wrapping_mul(b)));
        return;
    }
    for arg in 0..2 {
        let factor = arena.inst(inst_ref).arg(arg);
        if !factor.is_immediate(arena) {
            continue;
        }
        let v = factor.u32(arena);
        if v == 0 {
            arena.replace_uses_with(inst_ref, Value::U32(0));
            return;
        }
        if v == 1 {
            let other = arena.inst(inst_ref).arg(1 - arg);
            arena.replace_uses_with(inst_ref, other);
            return;
        }
    }
}

fn fold_isub32(arena: &mut IrArena, inst_ref: InstRef) {
    if can_fold_immediates(arena, inst_ref) {
        let a = arena.inst(inst_ref).arg(0).u32(arena);
        let b = arena.inst(inst_ref).arg(1).u32(arena);
        arena.replace_uses_with(inst_ref, Value::U32(a.wrapping_sub(b)));
        return;
    }
    let arg0 = arena.inst(inst_ref).arg(0);
    let arg1 = arena.inst(inst_ref).arg(1);
    if arg0.is_immediate(arena) || arg1.is_immediate(arena) {
        return;
    }
    let equal_cbuf = |arena: &IrArena, a: InstRef, b: InstRef| -> bool {
        let ia = arena.inst(a);
        let ib = arena.inst(b);
        ia.opcode() == Opcode::GetCbufU32
            && ib.opcode() == Opcode::GetCbufU32
            && ia.arg(0) == ib.arg(0)
            && ia.arg(1) == ib.arg(1)
    };
    let mut op_a = arg0.inst_recursive(arena);
    let mut op_b = arg1.inst_recursive(arena);
    if equal_cbuf(arena, op_a, op_b) {
        arena.replace_uses_with(inst_ref, Value::U32(0));
        return;
    }
    if arena.inst(op_b).opcode() == Opcode::IAdd32 {
        std::mem::swap(&mut op_a, &mut op_b);
    }
    if arena.inst(op_b).opcode() != Opcode::GetCbufU32 {
        return;
    }
    let inst_cbuf = op_b;
    if arena.inst(op_a).opcode() != Opcode::IAdd32 {
        return;
    }
    let mut add_op_a = arena.inst(op_a).arg(0);
    let mut add_op_b = arena.inst(op_a).arg(1);
    if add_op_b.is_immediate(arena) {
        std::mem::swap(&mut add_op_a, &mut add_op_b);
    }
    if add_op_b.is_immediate(arena) {
        return;
    }
    let add_cbuf = add_op_b.inst_recursive(arena);
    if equal_cbuf(arena, add_cbuf, inst_cbuf) {
        arena.replace_uses_with(inst_ref, add_op_a);
    }
}

fn fold_select(arena: &mut IrArena, inst_ref: InstRef) {
    let cond = arena.inst(inst_ref).arg(0);
    if cond.is_immediate(arena) {
        let picked =
            if cond.u1(arena) { arena.inst(inst_ref).arg(1) } else { arena.inst(inst_ref).arg(2) };
        arena.replace_uses_with(inst_ref, picked);
    }
}

fn fold_fp_add32(arena: &mut IrArena, inst_ref: InstRef) {
    if can_fold_immediates(arena, inst_ref) {
        let a = arena.inst(inst_ref).arg(0).f32(arena);
        let b = arena.inst(inst_ref).arg(1).f32(arena);
        arena.replace_uses_with(inst_ref, Value::F32(a + b));
        return;
    }
    let lhs = arena.inst(inst_ref).arg(0);
    let rhs = arena.inst(inst_ref).arg(1);
    let is_zero = |v: Value| v.is_immediate(arena) && v.f32(arena).abs() == 0.0;
    if is_zero(lhs) {
        arena.replace_uses_with(inst_ref, rhs);
    } else if is_zero(rhs) {
        arena.replace_uses_with(inst_ref, lhs);
    }
}

fn fold_derivative_y_from_correction(arena: &mut IrArena, inst_ref: InstRef) -> bool {
    let lhs = arena.inst(inst_ref).arg(0);
    let rhs = arena.inst(inst_ref).arg(1);
    let lhs_op = arena.inst(lhs.inst_recursive(arena)).opcode();
    let rhs_op = arena.inst(rhs.inst_recursive(arena)).opcode();
    if lhs_op == Opcode::YDirection {
        if rhs_op != Opcode::DPdyFine {
            return false;
        }
        arena.replace_uses_with(inst_ref, rhs);
        return true;
    }
    if rhs_op != Opcode::YDirection || lhs_op != Opcode::DPdyFine {
        return false;
    }
    arena.replace_uses_with(inst_ref, lhs);
    true
}

fn fold_fp_mul32(arena: &mut IrArena, inst_ref: InstRef) {
    if can_fold_immediates(arena, inst_ref) {
        let a = arena.inst(inst_ref).arg(0).f32(arena);
        let b = arena.inst(inst_ref).arg(1).f32(arena);
        arena.replace_uses_with(inst_ref, Value::F32(a * b));
        return;
    }
    if arena.inst(inst_ref).fp_control().no_contraction {
        return;
    }
    let lhs_value = arena.inst(inst_ref).arg(0);
    let rhs_value = arena.inst(inst_ref).arg(1);
    if lhs_value.is_immediate(arena) || rhs_value.is_immediate(arena) {
        return;
    }
    if fold_derivative_y_from_correction(arena, inst_ref) {
        return;
    }
    let lhs_op_ref = lhs_value.inst_recursive(arena);
    let rhs_op_ref = rhs_value.inst_recursive(arena);
    if arena.inst(lhs_op_ref).opcode() != Opcode::FPMul32
        || arena.inst(rhs_op_ref).opcode() != Opcode::FPRecip32
    {
        return;
    }
    let recip_source = arena.inst(rhs_op_ref).arg(0);
    let lhs_mul_source = arena.inst(lhs_op_ref).arg(1).resolve(arena);
    if recip_source.is_immediate(arena) || lhs_mul_source.is_immediate(arena) {
        return;
    }
    let attr_a = arena.inst(recip_source.inst_recursive(arena));
    let attr_b = arena.inst(lhs_mul_source.inst_recursive(arena));
    if attr_a.opcode() != Opcode::GetAttribute || attr_b.opcode() != Opcode::GetAttribute {
        return;
    }
    if attr_a.arg(0).attribute() == attr_b.arg(0).attribute() {
        let val = arena.inst(lhs_op_ref).arg(0);
        arena.replace_uses_with(inst_ref, val);
    }
}

fn fold_logical_and(arena: &mut IrArena, inst_ref: InstRef) {
    if !fold_commutative_bool(arena, inst_ref, |a, b| a && b) {
        return;
    }
    let rhs = arena.inst(inst_ref).arg(1);
    if rhs.is_immediate(arena) {
        if rhs.u1(arena) {
            let lhs = arena.inst(inst_ref).arg(0);
            arena.replace_uses_with(inst_ref, lhs);
        } else {
            arena.replace_uses_with(inst_ref, Value::U1(false));
        }
    }
}

fn fold_logical_or(arena: &mut IrArena, inst_ref: InstRef) {
    if !fold_commutative_bool(arena, inst_ref, |a, b| a || b) {
        return;
    }
    let rhs = arena.inst(inst_ref).arg(1);
    if rhs.is_immediate(arena) {
        if rhs.u1(arena) {
            arena.replace_uses_with(inst_ref, Value::U1(true));
        } else {
            let lhs = arena.inst(inst_ref).arg(0);
            arena.replace_uses_with(inst_ref, lhs);
        }
    }
}

fn fold_logical_not(arena: &mut IrArena, inst_ref: InstRef) {
    let value = arena.inst(inst_ref).arg(0);
    if value.is_immediate(arena) {
        arena.replace_uses_with(inst_ref, Value::U1(!value.u1(arena)));
        return;
    }
    let arg_ref = value.inst_recursive(arena);
    if arena.inst(arg_ref).opcode() == Opcode::LogicalNot {
        let inner = arena.inst(arg_ref).arg(0);
        arena.replace_uses_with(inst_ref, inner);
    }
}

fn fold_bitcast_f32_u32(arena: &mut IrArena, inst_ref: InstRef) {
    let value = arena.inst(inst_ref).arg(0);
    if value.is_immediate(arena) {
        arena.replace_uses_with(inst_ref, Value::F32(f32::from_bits(value.u32(arena))));
        return;
    }
    let arg_ref = value.inst_recursive(arena);
    let arg_op = arena.inst(arg_ref).opcode();
    if arg_op == Opcode::BitCastU32F32 {
        let inner = arena.inst(arg_ref).arg(0);
        arena.replace_uses_with(inst_ref, inner);
        return;
    }
    if arg_op == Opcode::GetCbufU32 {
        let a0 = arena.inst(arg_ref).arg(0);
        let a1 = arena.inst(arg_ref).arg(1);
        arena.replace_opcode(inst_ref, Opcode::GetCbufF32);
        arena.set_arg(inst_ref, 0, a0);
        arena.set_arg(inst_ref, 1, a1);
    }
}

fn fold_bitcast_u32_f32(arena: &mut IrArena, inst_ref: InstRef) {
    let value = arena.inst(inst_ref).arg(0);
    if value.is_immediate(arena) {
        arena.replace_uses_with(inst_ref, Value::U32(value.f32(arena).to_bits()));
        return;
    }
    let arg_ref = value.inst_recursive(arena);
    let arg_op = arena.inst(arg_ref).opcode();
    if arg_op == Opcode::BitCastF32U32 {
        let inner = arena.inst(arg_ref).arg(0);
        arena.replace_uses_with(inst_ref, inner);
        return;
    }
    if arg_op == Opcode::GetAttribute {
        let attr = arena.inst(arg_ref).arg(0).attribute();
        if matches!(
            attr,
            Attribute::PrimitiveId
                | Attribute::InstanceId
                | Attribute::VertexId
                | Attribute::BaseVertex
                | Attribute::BaseInstance
                | Attribute::DrawID
        ) {
            let a0 = arena.inst(arg_ref).arg(0);
            let a1 = arena.inst(arg_ref).arg(1);
            arena.replace_opcode(inst_ref, Opcode::GetAttributeU32);
            arena.set_arg(inst_ref, 0, a0);
            arena.set_arg(inst_ref, 1, a1);
        }
    }
}

fn fold_inverse_func(arena: &mut IrArena, inst_ref: InstRef, reverse: Opcode) {
    let value = arena.inst(inst_ref).arg(0);
    if value.is_immediate(arena) {
        return;
    }
    let arg_ref = value.inst_recursive(arena);
    if arena.inst(arg_ref).opcode() == reverse {
        let inner = arena.inst(arg_ref).arg(0);
        arena.replace_uses_with(inst_ref, inner);
    }
}

fn fold_composite_extract_impl(
    arena: &IrArena,
    inst_value: Value,
    insert: Opcode,
    construct: Opcode,
    first_index: u32,
) -> Option<Value> {
    let inst = arena.inst(inst_value.inst_recursive(arena));
    if inst.opcode() == construct {
        return Some(inst.arg(first_index as usize));
    }
    if inst.opcode() != insert {
        return None;
    }
    let value_index = inst.arg(2);
    if !value_index.is_immediate(arena) {
        return None;
    }
    let second_index = value_index.u32(arena);
    if first_index != second_index {
        let value_composite = inst.arg(0);
        if value_composite.is_immediate(arena) {
            return None;
        }
        return fold_composite_extract_impl(arena, value_composite, insert, construct, first_index);
    }
    Some(inst.arg(1))
}

fn fold_composite_extract(
    arena: &mut IrArena,
    inst_ref: InstRef,
    construct: Opcode,
    insert: Opcode,
) {
    let value_1 = arena.inst(inst_ref).arg(0);
    let value_2 = arena.inst(inst_ref).arg(1);
    if value_1.is_immediate(arena) || !value_2.is_immediate(arena) {
        return;
    }
    let first_index = value_2.u32(arena);
    if let Some(res) = fold_composite_extract_impl(arena, value_1, insert, construct, first_index) {
        arena.replace_uses_with(inst_ref, res);
    }
}

fn get_through_cast(arena: &IrArena, value: Value, expected_cast: Opcode) -> Value {
    if value.is_immediate(arena) {
        return value;
    }
    let inst = arena.inst(value.inst_recursive(arena));
    if inst.opcode() == expected_cast {
        return inst.arg(0).resolve(arena);
    }
    value
}

fn quad_butterfly_mask(arena: &IrArena, inst_ref: InstRef) -> u32 {
    let inst = arena.inst(inst_ref);
    if inst.opcode() == Opcode::QuadSwap {
        let direction = inst.arg(1);
        if !direction.is_immediate(arena) {
            return 0;
        }
        return direction.u32(arena) + 1;
    }
    if inst.opcode() != Opcode::ShuffleButterfly {
        return 0;
    }
    let index = inst.arg(1);
    let clamp = inst.arg(2);
    let seg_mask = inst.arg(3);
    if !index.is_immediate(arena) || !clamp.is_immediate(arena) || !seg_mask.is_immediate(arena) {
        return 0;
    }
    if clamp.u32(arena) != 3 || seg_mask.u32(arena) != 28 {
        return 0;
    }
    index.u32(arena)
}

fn fold_fswizzle_add(arena: &mut IrArena, block: BlockRef, inst_ref: InstRef) {
    let swizzle = arena.inst(inst_ref).arg(2);
    if !swizzle.is_immediate(arena) {
        return;
    }
    let arg0 = arena.inst(inst_ref).arg(0).resolve(arena);
    let arg1 = arena.inst(inst_ref).arg(1).resolve(arena);
    let value_1 = get_through_cast(arena, arg0, Opcode::BitCastF32U32);
    let value_2 = get_through_cast(arena, arg1, Opcode::BitCastF32U32);
    if value_1.is_immediate(arena) {
        return;
    }
    let swizzle_value = swizzle.u32(arena);
    if swizzle_value != 0x99 && swizzle_value != 0xA5 {
        return;
    }
    let inst2_ref = value_1.inst_recursive(arena);
    let lane_mask = quad_butterfly_mask(arena, inst2_ref);
    if lane_mask == 0 {
        return;
    }
    let value_3 =
        get_through_cast(arena, arena.inst(inst2_ref).arg(0).resolve(arena), Opcode::BitCastU32F32);
    if value_2 != value_3 {
        if !value_2.is_immediate(arena) || !value_3.is_immediate(arena) {
            return;
        }
        if value_2.f32(arena).to_bits() != value_3.u32(arena) {
            return;
        }
    }
    let orig_arg1 = arena.inst(inst_ref).arg(1);
    if swizzle_value == 0x99 && lane_mask == 1 {
        let rep = {
            let mut ir = IREmitter::at(arena, block, Some(inst_ref));
            ir.dpdx_fine(orig_arg1)
        };
        arena.replace_uses_with(inst_ref, rep);
    } else if swizzle_value == 0xA5 && lane_mask == 2 {
        let rep = {
            let mut ir = IREmitter::at(arena, block, Some(inst_ref));
            ir.dpdy_fine(orig_arg1)
        };
        arena.replace_uses_with(inst_ref, rep);
    }
}

fn find_gradient_3d_derivatives(arena: &IrArena, coord: Value) -> Option<[Value; 3]> {
    if coord.is_immediate(arena) {
        return None;
    }
    let check_through_shuffle = |input: Value| -> Option<Value> {
        let value_1 = get_through_cast(arena, input.resolve(arena), Opcode::BitCastF32U32);
        if value_1.is_immediate(arena) {
            return None;
        }
        let inst2 = arena.inst(value_1.inst_recursive(arena));
        if inst2.opcode() == Opcode::QuadBroadcast {
            if !inst2.arg(1).resolve(arena).is_immediate(arena) {
                return None;
            }
            return Some(get_through_cast(
                arena,
                inst2.arg(0).resolve(arena),
                Opcode::BitCastU32F32,
            ));
        }
        if inst2.opcode() != Opcode::ShuffleIndex {
            return None;
        }
        let index = inst2.arg(1).resolve(arena);
        let clamp = inst2.arg(2).resolve(arena);
        let seg_mask = inst2.arg(3).resolve(arena);
        if !index.is_immediate(arena) || !clamp.is_immediate(arena) || !seg_mask.is_immediate(arena)
        {
            return None;
        }
        if index.u32(arena) != 3 && clamp.u32(arena) != 3 {
            return None;
        }
        Some(get_through_cast(arena, inst2.arg(0).resolve(arena), Opcode::BitCastU32F32))
    };

    let inst = arena.inst(coord.inst_recursive(arena));
    if inst.opcode() != Opcode::FSwizzleAdd {
        return None;
    }
    let value_1 = inst.arg(0).resolve(arena);
    let value_2 = inst.arg(1).resolve(arena);
    let value_3 = inst.arg(2).resolve(arena);
    let resolve_mask = |mask: Value| -> [u32; 4] {
        let v = mask.u32(arena);
        [v & 3, (v >> 2) & 3, (v >> 4) & 3, (v >> 6) & 3]
    };
    let swizzles_mask_a = resolve_mask(value_3);
    let mut swizzles_mask_b = [0u32; 4];
    let mut temporary_values = [Value::Void; 3];

    if value_1.is_immediate(arena) || value_2.is_immediate(arena) {
        return None;
    }

    let resolve_pending =
        |resolve_v: Value, temp: &mut [Value; 3], mask_b: &mut [u32; 4]| -> bool {
            let inst_r = arena.inst(resolve_v.inst_recursive(arena));
            if inst_r.opcode() != Opcode::FSwizzleAdd {
                return false;
            }
            let Some(t1) = check_through_shuffle(inst_r.arg(0).resolve(arena)) else {
                return false;
            };
            let Some(t2) = check_through_shuffle(inst_r.arg(1).resolve(arena)) else {
                return false;
            };
            temp[1] = t1;
            temp[2] = t2;
            *mask_b = resolve_mask(inst_r.arg(2).resolve(arena));
            true
        };

    let mut should_continue = false;
    let mut coordinate_index = 0usize;
    if resolve_pending(value_1, &mut temporary_values, &mut swizzles_mask_b) {
        if let Some(t0) = check_through_shuffle(value_2) {
            temporary_values[0] = t0;
            should_continue = true;
        }
        coordinate_index = 0;
    }
    if resolve_pending(value_2, &mut temporary_values, &mut swizzles_mask_b) {
        if let Some(t0) = check_through_shuffle(value_1) {
            temporary_values[0] = t0;
            should_continue = true;
        } else {
            should_continue = false;
        }
        coordinate_index = 2;
    }
    if !should_continue {
        return None;
    }

    let mut zero_mask_a = 0usize;
    let mut zero_mask_b = 0usize;
    for i in 0..4 {
        if swizzles_mask_a[i] == 2 || swizzles_mask_b[i] == 2 {
            return None;
        }
        zero_mask_a |= usize::from(swizzles_mask_a[i] == 3) << i;
        zero_mask_b |= usize::from(swizzles_mask_b[i] == 3) << i;
    }
    const DDX_PATTERN: usize = 0b1010;
    const DDX_PATTERN_INV: usize = (!DDX_PATTERN) & 0b1111;
    if zero_mask_a.count_ones() != 2 || zero_mask_b.count_ones() != 2 || zero_mask_a == zero_mask_b
    {
        return None;
    }

    let mut results = [Value::Void; 3];
    results[0] = temporary_values[coordinate_index];
    if coordinate_index == 0 {
        if zero_mask_b == DDX_PATTERN || zero_mask_b == DDX_PATTERN_INV {
            results[1] = temporary_values[1];
            results[2] = temporary_values[2];
        } else {
            results[2] = temporary_values[1];
            results[1] = temporary_values[2];
        }
    } else {
        let mut assign_result = |tv: Value, mask: usize| {
            if mask == DDX_PATTERN || mask == DDX_PATTERN_INV {
                results[1] = tv;
            } else {
                results[2] = tv;
            }
        };
        assign_result(temporary_values[1], zero_mask_b);
        assign_result(temporary_values[0], zero_mask_a);
    }
    Some(results)
}

fn convert_derivatives(results: &mut [Value; 3], ir: &mut IREmitter<'_>) {
    for val in results.iter_mut() {
        if val.ty(ir.arena) == Type::U32 {
            *val = if val.is_immediate(ir.arena) {
                ir.imm32_f32(f32::from_bits(val.u32(ir.arena)))
            } else {
                ir.bit_cast_f32_u32(*val)
            };
        }
    }
}

fn fold_image_sample_implicit_lod(arena: &mut IrArena, block: BlockRef, inst_ref: InstRef) {
    let mut info = arena.inst(inst_ref).texture_inst_info();
    let orig_opcode = arena.inst(inst_ref).opcode();
    if !info.ndv_is_active() || info.ty() != TextureType::Color3D {
        return;
    }
    let handle = arena.inst(inst_ref).arg(0);
    let coords = arena.inst(inst_ref).arg(1);
    let bias_lc = arena.inst(inst_ref).arg(2);
    let offset = arena.inst(inst_ref).arg(3);
    if !offset.is_immediate(arena) {
        return;
    }
    let coords_inst_ref = coords.inst_recursive(arena);
    let mut results_matrix = [[Value::Void; 3]; 3];
    for (i, row) in results_matrix.iter_mut().enumerate() {
        let c_arg = arena.inst(coords_inst_ref).arg(i).resolve(arena);
        let Some(res) = find_gradient_3d_derivatives(arena, c_arg) else {
            return;
        };
        *row = res;
    }
    let lod_clamp = if info.has_lod_clamp() {
        if !bias_lc.is_immediate(arena) {
            arena.inst(bias_lc.inst_recursive(arena)).arg(1).resolve(arena)
        } else {
            bias_lc
        }
    } else {
        Value::Void
    };
    let new_gradient = {
        let mut ir = IREmitter::at(arena, block, Some(inst_ref));
        for row in &mut results_matrix {
            convert_derivatives(row, &mut ir);
        }
        let new_coords = ir.composite_construct_3(
            results_matrix[0][0],
            results_matrix[1][0],
            results_matrix[2][0],
        );
        let deriv1 = ir.composite_construct_4(
            results_matrix[0][1],
            results_matrix[0][2],
            results_matrix[1][1],
            results_matrix[1][2],
        );
        let deriv2 = ir.composite_construct_2(results_matrix[2][1], results_matrix[2][2]);
        info.set_num_derivatives(3);
        ir.image_gradient(handle, new_coords, deriv1, deriv2, lod_clamp, info)
    };
    if orig_opcode == Opcode::ImageSampleImplicitLod {
        let new_inst = new_gradient.inst_recursive(arena);
        arena.replace_opcode(new_inst, Opcode::ImageGradient);
    }
    arena.replace_uses_with(inst_ref, new_gradient);
}

fn fold_const_buffer(
    env: &mut dyn Environment,
    arena: &mut IrArena,
    block: BlockRef,
    inst_ref: InstRef,
) {
    let bank = arena.inst(inst_ref).arg(0);
    let offset = arena.inst(inst_ref).arg(1);
    if !bank.is_immediate(arena) || !offset.is_immediate(arena) {
        return;
    }
    let bank_val = bank.u32(arena);
    let offset_val = offset.u32(arena);
    let Some(replacement) = env.get_replace_const_buffer(bank_val, offset_val) else {
        return;
    };
    let new_attribute = match replacement {
        ReplaceConstant::BaseInstance => Attribute::BaseInstance,
        ReplaceConstant::BaseVertex => Attribute::BaseVertex,
        ReplaceConstant::DrawID => Attribute::DrawID,
    };
    let op = arena.inst(inst_ref).opcode();
    let rep = {
        let mut ir = IREmitter::at(arena, block, Some(inst_ref));
        if op == Opcode::GetCbufU32 {
            ir.get_attribute_u32(new_attribute)
        } else {
            ir.get_attribute(new_attribute)
        }
    };
    arena.replace_uses_with(inst_ref, rep);
}

fn fold_driver_const_buffer(
    env: &mut dyn Environment,
    arena: &mut IrArena,
    inst_ref: InstRef,
    which_bank: u32,
    offset_start: u32,
    offset_end: u32,
) {
    let bank = arena.inst(inst_ref).arg(0);
    let offset = arena.inst(inst_ref).arg(1);
    if !bank.is_immediate(arena) || !offset.is_immediate(arena) {
        return;
    }
    let bank_val = bank.u32(arena);
    if bank_val != which_bank {
        return;
    }
    let offset_val = offset.u32(arena);
    if offset_val < offset_start || offset_val >= offset_end {
        return;
    }
    let word = env.read_cbuf_value(bank_val, offset_val);
    let rep = if arena.inst(inst_ref).opcode() == Opcode::GetCbufU32 {
        Value::U32(word)
    } else {
        Value::F32(f32::from_bits(word))
    };
    arena.replace_uses_with(inst_ref, rep);
}

fn fold_smax32(arena: &mut IrArena, block: BlockRef, inst_ref: InstRef) {
    for index in 0..2 {
        let value = arena.inst(inst_ref).arg(index).resolve(arena);
        let Some(neg_ref) = arena.inst(inst_ref).arg(1 - index).try_inst_recursive(arena) else {
            continue;
        };
        if arena.inst(neg_ref).opcode() != Opcode::INeg32
            || arena.inst(neg_ref).arg(0).resolve(arena) != value
        {
            continue;
        }
        if let Some(sel_ref) = value.try_inst_recursive(arena)
            && arena.inst(sel_ref).opcode() == Opcode::SelectU32
        {
            let tv = arena.inst(sel_ref).arg(1).resolve(arena);
            let fv = arena.inst(sel_ref).arg(2).resolve(arena);
            if is_mask_constant(arena, tv) && is_mask_constant(arena, fv) {
                let cond = arena.inst(sel_ref).arg(0);
                let t_out = u32::from(tv.u32(arena) != 0);
                let f_out = u32::from(fv.u32(arena) != 0);
                let rep = {
                    let mut ir = IREmitter::at(arena, block, Some(inst_ref));
                    ir.select(cond, ir.imm32(t_out), ir.imm32(f_out))
                };
                arena.replace_uses_with(inst_ref, rep);
                return;
            }
        }
        if mask_values(arena, value, 0) != MASK_UNKNOWN {
            let rep = {
                let mut ir = IREmitter::at(arena, block, Some(inst_ref));
                ir.bitwise_and(value, ir.imm32(1))
            };
            arena.replace_uses_with(inst_ref, rep);
            return;
        }
    }
}

fn check_const_buffer_binding(arena: &IrArena, inst_ref: InstRef) {
    let binding = arena.inst(inst_ref).arg(0);
    if binding.is_immediate(arena) {
        let b = binding.u32(arena);
        if b >= 18 {
            throw_not_implemented(format!("Out of bounds constant buffer binding {b}"));
        }
    }
}

fn constant_propagation(
    env: &mut dyn Environment,
    arena: &mut IrArena,
    block: BlockRef,
    inst_ref: InstRef,
) {
    let op = arena.inst(inst_ref).opcode();
    match op {
        Opcode::GetRegister => fold_get_register(arena, inst_ref),
        Opcode::GetPred => fold_get_pred(arena, inst_ref),
        Opcode::IAdd32 => fold_add_u32(arena, block, inst_ref),
        Opcode::ISub32 => fold_isub32(arena, inst_ref),
        Opcode::SMax32 => fold_smax32(arena, block, inst_ref),
        Opcode::IMul32 => fold_imul32(arena, inst_ref),
        Opcode::ShiftRightArithmetic32 => {
            if can_fold_immediates(arena, inst_ref) {
                let a = arena.inst(inst_ref).arg(0).u32(arena) as i32;
                let b = arena.inst(inst_ref).arg(1).u32(arena).min(31);
                arena.replace_uses_with(inst_ref, Value::U32((a >> b) as u32));
            }
        }
        Opcode::BitCastF32U32 => fold_bitcast_f32_u32(arena, inst_ref),
        Opcode::BitCastU32F32 => fold_bitcast_u32_f32(arena, inst_ref),
        Opcode::IAdd64 => fold_add_u64(arena, inst_ref),
        Opcode::PackHalf2x16 => fold_inverse_func(arena, inst_ref, Opcode::UnpackHalf2x16),
        Opcode::UnpackHalf2x16 => fold_inverse_func(arena, inst_ref, Opcode::PackHalf2x16),
        Opcode::PackFloat2x16 => fold_inverse_func(arena, inst_ref, Opcode::UnpackFloat2x16),
        Opcode::UnpackFloat2x16 => fold_inverse_func(arena, inst_ref, Opcode::PackFloat2x16),
        Opcode::SelectU1
        | Opcode::SelectU8
        | Opcode::SelectU16
        | Opcode::SelectU32
        | Opcode::SelectU64
        | Opcode::SelectF16
        | Opcode::SelectF32
        | Opcode::SelectF64 => fold_select(arena, inst_ref),
        Opcode::FPNeg32 => {
            if can_fold_immediates(arena, inst_ref) {
                let a = arena.inst(inst_ref).arg(0).f32(arena);
                arena.replace_uses_with(inst_ref, Value::F32(-a));
            }
        }
        Opcode::FPAdd32 => fold_fp_add32(arena, inst_ref),
        Opcode::FPMul32 => fold_fp_mul32(arena, inst_ref),
        Opcode::LogicalAnd => fold_logical_and(arena, inst_ref),
        Opcode::LogicalOr => fold_logical_or(arena, inst_ref),
        Opcode::LogicalNot => fold_logical_not(arena, inst_ref),
        Opcode::SLessThan => {
            if can_fold_immediates(arena, inst_ref) {
                let a = arena.inst(inst_ref).arg(0).u32(arena) as i32;
                let b = arena.inst(inst_ref).arg(1).u32(arena) as i32;
                arena.replace_uses_with(inst_ref, Value::U1(a < b));
            }
        }
        Opcode::ULessThan => {
            if can_fold_immediates(arena, inst_ref) {
                let a = arena.inst(inst_ref).arg(0).u32(arena);
                let b = arena.inst(inst_ref).arg(1).u32(arena);
                arena.replace_uses_with(inst_ref, Value::U1(a < b));
            }
        }
        Opcode::SLessThanEqual => {
            if can_fold_immediates(arena, inst_ref) {
                let a = arena.inst(inst_ref).arg(0).u32(arena) as i32;
                let b = arena.inst(inst_ref).arg(1).u32(arena) as i32;
                arena.replace_uses_with(inst_ref, Value::U1(a <= b));
            }
        }
        Opcode::ULessThanEqual => {
            if can_fold_immediates(arena, inst_ref) {
                let a = arena.inst(inst_ref).arg(0).u32(arena);
                let b = arena.inst(inst_ref).arg(1).u32(arena);
                arena.replace_uses_with(inst_ref, Value::U1(a <= b));
            }
        }
        Opcode::SGreaterThan => {
            if can_fold_immediates(arena, inst_ref) {
                let a = arena.inst(inst_ref).arg(0).u32(arena) as i32;
                let b = arena.inst(inst_ref).arg(1).u32(arena) as i32;
                arena.replace_uses_with(inst_ref, Value::U1(a > b));
            }
        }
        Opcode::UGreaterThan => {
            if can_fold_immediates(arena, inst_ref) {
                let a = arena.inst(inst_ref).arg(0).u32(arena);
                let b = arena.inst(inst_ref).arg(1).u32(arena);
                arena.replace_uses_with(inst_ref, Value::U1(a > b));
            }
        }
        Opcode::SGreaterThanEqual => {
            if can_fold_immediates(arena, inst_ref) {
                let a = arena.inst(inst_ref).arg(0).u32(arena) as i32;
                let b = arena.inst(inst_ref).arg(1).u32(arena) as i32;
                arena.replace_uses_with(inst_ref, Value::U1(a >= b));
            }
        }
        Opcode::UGreaterThanEqual => {
            if can_fold_immediates(arena, inst_ref) {
                let a = arena.inst(inst_ref).arg(0).u32(arena);
                let b = arena.inst(inst_ref).arg(1).u32(arena);
                arena.replace_uses_with(inst_ref, Value::U1(a >= b));
            }
        }
        Opcode::IEqual => {
            if can_fold_immediates(arena, inst_ref) {
                let a = arena.inst(inst_ref).arg(0).u32(arena);
                let b = arena.inst(inst_ref).arg(1).u32(arena);
                arena.replace_uses_with(inst_ref, Value::U1(a == b));
            }
        }
        Opcode::INotEqual => {
            if can_fold_immediates(arena, inst_ref) {
                let a = arena.inst(inst_ref).arg(0).u32(arena);
                let b = arena.inst(inst_ref).arg(1).u32(arena);
                arena.replace_uses_with(inst_ref, Value::U1(a != b));
            }
        }
        Opcode::BitwiseAnd32 => {
            if can_fold_immediates(arena, inst_ref) {
                let a = arena.inst(inst_ref).arg(0).u32(arena);
                let b = arena.inst(inst_ref).arg(1).u32(arena);
                arena.replace_uses_with(inst_ref, Value::U32(a & b));
            }
        }
        Opcode::BitwiseOr32 => {
            if can_fold_immediates(arena, inst_ref) {
                let a = arena.inst(inst_ref).arg(0).u32(arena);
                let b = arena.inst(inst_ref).arg(1).u32(arena);
                arena.replace_uses_with(inst_ref, Value::U32(a | b));
            }
        }
        Opcode::BitwiseXor32 => {
            if can_fold_immediates(arena, inst_ref) {
                let a = arena.inst(inst_ref).arg(0).u32(arena);
                let b = arena.inst(inst_ref).arg(1).u32(arena);
                arena.replace_uses_with(inst_ref, Value::U32(a ^ b));
            }
        }
        Opcode::BitFieldUExtract => {
            if can_fold_immediates(arena, inst_ref) {
                let base = arena.inst(inst_ref).arg(0).u32(arena);
                let shift = arena.inst(inst_ref).arg(1).u32(arena);
                let count = arena.inst(inst_ref).arg(2).u32(arena);
                let res = if count == 0 || shift >= 32 {
                    0u32
                } else {
                    let width = count.min(32 - shift);
                    let mask = if width == 32 { u32::MAX } else { (1u32 << width) - 1 };
                    (base >> shift) & mask
                };
                arena.replace_uses_with(inst_ref, Value::U32(res));
            }
        }
        Opcode::BitFieldSExtract => {
            if can_fold_immediates(arena, inst_ref) {
                let base = arena.inst(inst_ref).arg(0).u32(arena) as i32;
                let shift = arena.inst(inst_ref).arg(1).u32(arena);
                let count = arena.inst(inst_ref).arg(2).u32(arena);
                let res = if count == 0 {
                    0u32
                } else if shift >= 32 {
                    (base >> 31) as u32
                } else {
                    let width = count.min(32 - shift);
                    let left_shift = 32 - shift - width;
                    let right_shift = 32 - width;
                    let field = ((base as u32) << left_shift) as i32;
                    (field >> right_shift) as u32
                };
                arena.replace_uses_with(inst_ref, Value::U32(res));
            }
        }
        Opcode::BitFieldInsert => {
            if can_fold_immediates(arena, inst_ref) {
                let base = arena.inst(inst_ref).arg(0).u32(arena);
                let insert = arena.inst(inst_ref).arg(1).u32(arena);
                let offset = arena.inst(inst_ref).arg(2).u32(arena);
                let bits = arena.inst(inst_ref).arg(3).u32(arena);
                let res = if bits == 0 || offset >= 32 {
                    base
                } else {
                    let width = bits.min(32 - offset);
                    let field = if width == 32 { u32::MAX } else { (1u32 << width) - 1 };
                    (base & !(field << offset)) | ((insert & field) << offset)
                };
                arena.replace_uses_with(inst_ref, Value::U32(res));
            }
        }
        Opcode::CompositeExtractU32x2 => fold_composite_extract(
            arena,
            inst_ref,
            Opcode::CompositeConstructU32x2,
            Opcode::CompositeInsertU32x2,
        ),
        Opcode::CompositeExtractU32x3 => fold_composite_extract(
            arena,
            inst_ref,
            Opcode::CompositeConstructU32x3,
            Opcode::CompositeInsertU32x3,
        ),
        Opcode::CompositeExtractU32x4 => fold_composite_extract(
            arena,
            inst_ref,
            Opcode::CompositeConstructU32x4,
            Opcode::CompositeInsertU32x4,
        ),
        Opcode::CompositeExtractF32x2 => fold_composite_extract(
            arena,
            inst_ref,
            Opcode::CompositeConstructF32x2,
            Opcode::CompositeInsertF32x2,
        ),
        Opcode::CompositeExtractF32x3 => fold_composite_extract(
            arena,
            inst_ref,
            Opcode::CompositeConstructF32x3,
            Opcode::CompositeInsertF32x3,
        ),
        Opcode::CompositeExtractF32x4 => fold_composite_extract(
            arena,
            inst_ref,
            Opcode::CompositeConstructF32x4,
            Opcode::CompositeInsertF32x4,
        ),
        Opcode::CompositeExtractF16x2 => fold_composite_extract(
            arena,
            inst_ref,
            Opcode::CompositeConstructF16x2,
            Opcode::CompositeInsertF16x2,
        ),
        Opcode::CompositeExtractF16x3 => fold_composite_extract(
            arena,
            inst_ref,
            Opcode::CompositeConstructF16x3,
            Opcode::CompositeInsertF16x3,
        ),
        Opcode::CompositeExtractF16x4 => fold_composite_extract(
            arena,
            inst_ref,
            Opcode::CompositeConstructF16x4,
            Opcode::CompositeInsertF16x4,
        ),
        Opcode::FSwizzleAdd => fold_fswizzle_add(arena, block, inst_ref),
        Opcode::GetCbufU8
        | Opcode::GetCbufS8
        | Opcode::GetCbufU16
        | Opcode::GetCbufS16
        | Opcode::GetCbufU32x2 => check_const_buffer_binding(arena, inst_ref),
        Opcode::GetCbufF32 | Opcode::GetCbufU32 => {
            check_const_buffer_binding(arena, inst_ref);
            if env.has_hle_macro_state() {
                fold_const_buffer(env, arena, block, inst_ref);
            }
            if env.is_proprietary_driver() && arena.inst(inst_ref).opcode() == op {
                fold_driver_const_buffer(env, arena, inst_ref, 1, 0, u16::MAX as u32);
            }
        }
        Opcode::BindlessImageSampleImplicitLod
        | Opcode::BoundImageSampleImplicitLod
        | Opcode::ImageSampleImplicitLod => fold_image_sample_implicit_lod(arena, block, inst_ref),
        _ => {}
    }
}

/// Propagates constants and performs algebraic / pattern folds in reverse post-order.
pub fn constant_propagation_pass(env: &mut dyn Environment, program: &mut Program) {
    let rpo: Vec<BlockRef> = program.post_order_blocks.iter().rev().copied().collect();
    for block in rpo {
        let mut cur = program.arena.block(block).head;
        while let Some(inst_ref) = cur {
            let next = program.arena.inst(inst_ref).next;
            constant_propagation(env, &mut program.arena, block, inst_ref);
            cur = next;
        }
    }
}
