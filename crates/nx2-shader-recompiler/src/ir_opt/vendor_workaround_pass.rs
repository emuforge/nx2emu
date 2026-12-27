//! Driver workaround IR transformations (ported from upstream `ir_opt/vendor_workaround_pass.cpp`).

use crate::frontend::ir::attribute::Attribute;
use crate::frontend::ir::ir_emitter::IREmitter;
use crate::frontend::ir::opcodes::Opcode;
use crate::frontend::ir::program::Program;
use crate::frontend::ir::value::{BlockRef, InstRef, Value};
use crate::stage::Stage;

fn adding_byte_swaps_workaround(program: &mut Program, block: BlockRef, inst_ref: InstRef) {
    let arena = &program.arena;
    let inst = arena.inst(inst_ref);
    let arg0 = inst.arg(0);
    let arg1 = inst.arg(1);
    let (Some(lhs_shl_ref), Some(rhs_bfe_ref)) =
        (arg0.try_inst_recursive(arena), arg1.try_inst_recursive(arena))
    else {
        return;
    };
    let lhs_shl = arena.inst(lhs_shl_ref);
    let rhs_bfe = arena.inst(rhs_bfe_ref);
    if lhs_shl.opcode() != Opcode::ShiftLeftLogical32 || lhs_shl.arg(1) != Value::U32(16) {
        return;
    }
    if rhs_bfe.opcode() != Opcode::BitFieldUExtract
        || rhs_bfe.arg(1) != Value::U32(16)
        || rhs_bfe.arg(2) != Value::U32(16)
    {
        return;
    }
    let Some(lhs_mul_ref) = lhs_shl.arg(0).try_inst_recursive(arena) else {
        return;
    };
    let lhs_mul = arena.inst(lhs_mul_ref);
    let lhs_mul_optional = lhs_mul.opcode() == Opcode::BitFieldUExtract;
    if lhs_mul.opcode() != Opcode::IMul32 && lhs_mul.opcode() != Opcode::BitFieldUExtract {
        return;
    }
    let Some(lhs_bfe_ref) = (if lhs_mul_optional {
        Some(lhs_mul_ref)
    } else {
        lhs_mul.arg(0).try_inst_recursive(arena)
    }) else {
        return;
    };
    let lhs_bfe = arena.inst(lhs_bfe_ref);
    if lhs_bfe.opcode() != Opcode::BitFieldUExtract {
        return;
    }
    if lhs_bfe.arg(1) != Value::U32(0) || lhs_bfe.arg(2) != Value::U32(16) {
        return;
    }
    let replacement = {
        let mut ir = IREmitter::at(&mut program.arena, block, Some(inst_ref));
        ir.bitwise_or(arg0, arg1)
    };
    program.arena.replace_uses_with(inst_ref, replacement);
}

/// Applies driver-specific IR rewrites for known compiler miscompilations.
pub fn vendor_workaround_pass(program: &mut Program) {
    let blocks = program.post_order_blocks.clone();
    for block in blocks {
        let mut cur = program.arena.block(block).head;
        while let Some(inst_ref) = cur {
            let next = program.arena.inst(inst_ref).next;
            if program.arena.inst(inst_ref).opcode() == Opcode::IAdd32 {
                adding_byte_swaps_workaround(program, block, inst_ref);
            }
            cur = next;
        }
    }
}

/// Detects fragment shaders shuffling `PositionX`/`PositionY` coordinates across lanes.
#[must_use]
pub fn has_broken_pattern(program: &Program) -> bool {
    if program.stage != Stage::Fragment {
        return false;
    }
    let arena = &program.arena;
    for &block in &program.post_order_blocks {
        for inst_ref in arena.block_iter(block) {
            let inst = arena.inst(inst_ref);
            match inst.opcode() {
                Opcode::ShuffleIndex
                | Opcode::ShuffleUp
                | Opcode::ShuffleDown
                | Opcode::ShuffleButterfly => {}
                _ => continue,
            }
            let shuffle_arg = inst.arg(0);
            if shuffle_arg.is_immediate(arena) {
                continue;
            }
            let bitcast_ref = shuffle_arg.inst_recursive(arena);
            let bitcast = arena.inst(bitcast_ref);
            if bitcast.opcode() != Opcode::BitCastU32F32 {
                continue;
            }
            let bitcast_arg = bitcast.arg(0);
            if bitcast_arg.is_immediate(arena) {
                continue;
            }
            let attr_ref = bitcast_arg.inst_recursive(arena);
            let attr_inst = arena.inst(attr_ref);
            if attr_inst.opcode() != Opcode::GetAttribute {
                continue;
            }
            let attr = attr_inst.arg(0).attribute();
            if attr == Attribute::PositionX || attr == Attribute::PositionY {
                return true;
            }
        }
    }
    false
}
