//! Predicate mask value-range analysis (ported from upstream `ir_opt/predicate_mask.h`).

use crate::frontend::ir::basic_block::IrArena;
use crate::frontend::ir::opcodes::Opcode;
use crate::frontend::ir::ty::Type;
use crate::frontend::ir::value::Value;

pub const MASK_CAN_BE_MINUS_ONE: u32 = 1 << 0;
pub const MASK_CAN_BE_ZERO: u32 = 1 << 1;
pub const MASK_CAN_BE_ONE: u32 = 1 << 2;
pub const MASK_UNKNOWN: u32 = 0;

pub const MAX_MASK_ANALYSIS_DEPTH: u32 = 8;

/// Negation maps -1 -> 1, 0 -> 0 and 1 -> -1.
#[must_use]
pub const fn negate_mask(values: u32) -> u32 {
    (values & MASK_CAN_BE_ZERO)
        | ((values & MASK_CAN_BE_MINUS_ONE) << 2)
        | ((values & MASK_CAN_BE_ONE) >> 2)
}

/// `x + 1` with `x != 1`: -1 becomes 0, 0 becomes 1.
#[must_use]
pub const fn add_one_to_mask(values: u32) -> u32 {
    values << 1
}

/// `x - 1` with `x != -1`: 0 becomes -1, 1 becomes 0.
#[must_use]
pub const fn subtract_one_from_mask(values: u32) -> u32 {
    values >> 1
}

/// Returns true if `candidate` is an immediate 0, 1, or -1 (`0xffff_ffff`).
#[must_use]
pub fn is_mask_constant(arena: &IrArena, candidate: Value) -> bool {
    candidate.is_immediate(arena) && {
        let v = candidate.u32(arena);
        v == 0 || v == 1 || v == 0xffff_ffff
    }
}

/// Returns the proven bitmask of values (`-1`, `0`, `1`) a predicate-mask expression can take,
/// or [`MASK_UNKNOWN`] if unproven.
#[must_use]
pub fn mask_values(arena: &IrArena, value: Value, depth: u32) -> u32 {
    let resolved = value.resolve(arena);
    if resolved.is_immediate(arena) {
        if resolved.ty(arena) != Type::U32 {
            return MASK_UNKNOWN;
        }
        return match resolved.u32(arena) {
            0xffff_ffff => MASK_CAN_BE_MINUS_ONE,
            0 => MASK_CAN_BE_ZERO,
            1 => MASK_CAN_BE_ONE,
            _ => MASK_UNKNOWN,
        };
    }
    if depth >= MAX_MASK_ANALYSIS_DEPTH {
        return MASK_UNKNOWN;
    }
    let inst_ref = resolved.inst_recursive(arena);
    let inst = arena.inst(inst_ref);
    match inst.opcode() {
        Opcode::SelectU32 => {
            let tv = mask_values(arena, inst.arg(1), depth + 1);
            let fv = mask_values(arena, inst.arg(2), depth + 1);
            if tv != MASK_UNKNOWN && fv != MASK_UNKNOWN { tv | fv } else { MASK_UNKNOWN }
        }
        Opcode::INeg32 => negate_mask(mask_values(arena, inst.arg(0), depth + 1)),
        Opcode::IAdd32 => {
            for index in 0..2 {
                let step = inst.arg(1 - index).resolve(arena);
                if !step.is_immediate(arena) {
                    continue;
                }
                let values = mask_values(arena, inst.arg(index), depth + 1);
                let step_u32 = step.u32(arena);
                if step_u32 == 1 && (values & MASK_CAN_BE_ONE) == 0 {
                    return add_one_to_mask(values);
                }
                if step_u32 == 0xffff_ffff && (values & MASK_CAN_BE_MINUS_ONE) == 0 {
                    return subtract_one_from_mask(values);
                }
                return MASK_UNKNOWN;
            }
            MASK_UNKNOWN
        }
        Opcode::Phi => {
            let mut values = 0u32;
            for index in 0..inst.num_args() {
                let arg_values = mask_values(arena, inst.arg(index), depth + 1);
                if arg_values == MASK_UNKNOWN {
                    return MASK_UNKNOWN;
                }
                values |= arg_values;
            }
            values
        }
        _ => MASK_UNKNOWN,
    }
}
