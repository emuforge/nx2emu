//! Geometry shader subgroup compaction rewrite pass
//! (ported from upstream `ir_opt/geometry_compaction_pass.cpp`).

use crate::frontend::ir::attribute::Attribute;
use crate::frontend::ir::basic_block::IrArena;
use crate::frontend::ir::ir_emitter::IREmitter;
use crate::frontend::ir::opcodes::Opcode;
use crate::frontend::ir::program::Program;
use crate::frontend::ir::value::{BlockRef, InstRef, U32, Value};
use crate::host_translate_info::HostTranslateInfo;
use crate::stage::Stage;

const MAX_BALLOT_DEPTH: i32 = 8;

struct SlotAtomic {
    block: BlockRef,
    atomic: InstRef,
    ballot: InstRef,
}

fn find_ballot(arena: &IrArena, value: Value, depth: i32) -> Option<InstRef> {
    if depth > MAX_BALLOT_DEPTH || value.is_immediate(arena) {
        return None;
    }
    let inst_ref = value.inst_recursive(arena);
    let inst = arena.inst(inst_ref);
    if inst.opcode() == Opcode::SubgroupBallot {
        return Some(inst_ref);
    }
    if inst.opcode() == Opcode::Phi {
        return None;
    }
    for index in 0..inst.num_args() {
        if let Some(ballot) = find_ballot(arena, inst.arg(index), depth + 1) {
            return Some(ballot);
        }
    }
    None
}

const fn is_shuffle(opcode: Opcode) -> bool {
    matches!(
        opcode,
        Opcode::ShuffleIndex | Opcode::ShuffleUp | Opcode::ShuffleDown | Opcode::ShuffleButterfly
    )
}

fn primitive_slot(ir: &mut IREmitter<'_>, invocations: u32, amount: U32) -> U32 {
    let mut key = ir.get_attribute_u32(Attribute::PrimitiveId);
    if invocations > 1 {
        let inv = ir.imm32(invocations);
        let mul = ir.imul(key, inv);
        let id = ir.invocation_id();
        key = ir.iadd(mul, id);
    }
    ir.imul(key, amount)
}

fn merges_atomic(arena: &IrArena, phi_ref: InstRef, block: BlockRef, atomic: InstRef) -> bool {
    let phi = arena.inst(phi_ref);
    for index in 0..phi.num_args() {
        let arg = phi.arg(index);
        if phi.phi_block(index) == block
            && !arg.is_immediate(arena)
            && arg.inst_recursive(arena) == atomic
        {
            return true;
        }
    }
    false
}

fn rewrite_merged_slots(arena: &mut IrArena, block: BlockRef, atomic: InstRef, invocations: u32) {
    let successors = arena.block(block).imm_successors.clone();
    for successor in successors {
        let insts = arena.block_insts(successor);
        for phi_ref in insts {
            if arena.inst(phi_ref).opcode() != Opcode::Phi
                || !merges_atomic(arena, phi_ref, block, atomic)
            {
                continue;
            }
            let num_args = arena.inst(phi_ref).num_args();
            for index in 0..num_args {
                let arg = arena.inst(phi_ref).arg(index);
                if arg.is_immediate(arena) {
                    continue;
                }
                let arg_inst_ref = arg.inst_recursive(arena);
                if !is_shuffle(arena.inst(arg_inst_ref).opcode()) {
                    continue;
                }
                let pred_block = arena.inst(phi_ref).phi_block(index);
                let amount = arena.inst(arg_inst_ref).arg(0);
                let slot = {
                    let mut ir = IREmitter::new(arena, pred_block);
                    primitive_slot(&mut ir, invocations, amount)
                };
                arena.set_arg(phi_ref, index, slot);
            }
        }
    }
}

fn rewrite_atomic(arena: &mut IrArena, block: BlockRef, atomic: InstRef, invocations: u32) {
    let arg0 = arena.inst(atomic).arg(0);
    let arg1 = arena.inst(atomic).arg(1);
    let amount = arena.inst(atomic).arg(2);
    let slot = {
        let mut ir = IREmitter::at(arena, block, Some(atomic));
        let slot = primitive_slot(&mut ir, invocations, amount);
        let end = ir.iadd(slot, amount);
        ir.emit(Opcode::StorageAtomicUMax32, &[arg0, arg1, end]);
        slot
    };
    arena.replace_uses_with(atomic, slot);
}

fn neutralize_predicate(arena: &mut IrArena, ballot: InstRef) {
    let pred = arena.inst(ballot).arg(0);
    if !pred.is_immediate(arena) {
        let pred_inst = pred.inst_recursive(arena);
        arena.replace_uses_with(pred_inst, Value::U1(true));
    }
}

/// Rewrites ballot-based geometry shader atomic slot compaction on single-lane geometry hosts.
pub fn geometry_compaction_pass(program: &mut Program, host_info: &HostTranslateInfo) {
    if program.stage != Stage::Geometry || !host_info.single_lane_geometry_subgroups {
        return;
    }
    let mut slot_atomics = Vec::new();
    for &block in &program.post_order_blocks {
        for inst_ref in program.arena.block_iter(block) {
            let inst = program.arena.inst(inst_ref);
            if inst.opcode() != Opcode::StorageAtomicIAdd32 {
                continue;
            }
            if let Some(ballot) = find_ballot(&program.arena, inst.arg(2), 0) {
                slot_atomics.push(SlotAtomic { block, atomic: inst_ref, ballot });
            }
        }
    }
    let invocations = program.invocations;
    for slot_atomic in slot_atomics {
        rewrite_merged_slots(
            &mut program.arena,
            slot_atomic.block,
            slot_atomic.atomic,
            invocations,
        );
        rewrite_atomic(&mut program.arena, slot_atomic.block, slot_atomic.atomic, invocations);
        neutralize_predicate(&mut program.arena, slot_atomic.ballot);
    }
}
