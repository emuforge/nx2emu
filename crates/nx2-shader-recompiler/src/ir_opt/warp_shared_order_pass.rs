//! Warp-synchronous shared memory ordering pass
//! (ported from upstream `ir_opt/warp_shared_order_pass.cpp`).

use crate::frontend::ir::basic_block::IrArena;
use crate::frontend::ir::opcodes::{Opcode, name_of};
use crate::frontend::ir::program::Program;
use crate::frontend::ir::value::BlockRef;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Pending {
    None = 0,
    Atomic = 1,
    Store = 2,
}

fn is_shared_atomic(opcode: Opcode) -> bool {
    name_of(opcode).starts_with("SharedAtomic")
}

const fn writes_shared(opcode: Opcode) -> bool {
    matches!(
        opcode,
        Opcode::WriteSharedU8
            | Opcode::WriteSharedU16
            | Opcode::WriteSharedU32
            | Opcode::WriteSharedU64
            | Opcode::WriteSharedU128
    )
}

const fn loads_shared(opcode: Opcode) -> bool {
    matches!(
        opcode,
        Opcode::LoadSharedU8
            | Opcode::LoadSharedS8
            | Opcode::LoadSharedU16
            | Opcode::LoadSharedS16
            | Opcode::LoadSharedU32
            | Opcode::LoadSharedU64
            | Opcode::LoadSharedU128
    )
}

const fn orders_shared(opcode: Opcode) -> bool {
    matches!(
        opcode,
        Opcode::Barrier
            | Opcode::WorkgroupMemoryBarrier
            | Opcode::DeviceMemoryBarrier
            | Opcode::VotedBarrier
            | Opcode::WarpSharedMemoryBarrier
    )
}

fn step(opcode: Opcode, pending: &mut Pending) -> bool {
    if orders_shared(opcode) {
        *pending = Pending::None;
        return false;
    }
    let atomic = is_shared_atomic(opcode);
    let needs_barrier = (loads_shared(opcode) && *pending != Pending::None)
        || (atomic && *pending == Pending::Store);
    if needs_barrier {
        *pending = Pending::None;
    }
    if writes_shared(opcode) {
        *pending = Pending::Store;
    } else if atomic {
        *pending = (*pending).max(Pending::Atomic);
    }
    needs_barrier
}

fn transfer(arena: &IrArena, block: BlockRef, mut pending: Pending) -> Pending {
    for inst_ref in arena.block_iter(block) {
        step(arena.inst(inst_ref).opcode(), &mut pending);
    }
    pending
}

fn accesses_shared(program: &Program) -> bool {
    for &block in &program.blocks {
        for inst_ref in program.arena.block_iter(block) {
            let opcode = program.arena.inst(inst_ref).opcode();
            if loads_shared(opcode) || writes_shared(opcode) || is_shared_atomic(opcode) {
                return true;
            }
        }
    }
    false
}

/// Inserts `WarpSharedMemoryBarrier` before shared loads reachable from shared stores without
/// an intervening barrier.
pub fn warp_shared_order_pass(program: &mut Program) {
    if !accesses_shared(program) {
        return;
    }
    let num_blocks = program.blocks.iter().map(|b| b.0 as usize + 1).max().unwrap_or(0);
    let mut pending_out: Vec<Pending> = vec![Pending::None; num_blocks];
    let pending_in = |arena: &IrArena, pending_out: &[Pending], block: BlockRef| {
        let mut pending = Pending::None;
        for &pred in &arena.block(block).imm_predecessors {
            if let Some(&p) = pending_out.get(pred.0 as usize) {
                pending = pending.max(p);
            }
        }
        pending
    };

    let mut changed = true;
    while changed {
        changed = false;
        for &block in &program.blocks {
            let inp = pending_in(&program.arena, &pending_out, block);
            let out = transfer(&program.arena, block, inp);
            let slot = &mut pending_out[block.0 as usize];
            if *slot != out {
                *slot = out;
                changed = true;
            }
        }
    }

    let blocks = program.blocks.clone();
    for block in blocks {
        let mut pending = pending_in(&program.arena, &pending_out, block);
        let mut cur = program.arena.block(block).head;
        while let Some(inst_ref) = cur {
            let next = program.arena.inst(inst_ref).next;
            let op = program.arena.inst(inst_ref).opcode();
            if step(op, &mut pending) {
                program.arena.prepend_new_inst(
                    block,
                    Some(inst_ref),
                    Opcode::WarpSharedMemoryBarrier,
                    &[],
                    0,
                );
                program.info.orders_warp_shared_memory = true;
            }
            cur = next;
        }
    }
}
