//! Dual-vertex merging helpers (ported from upstream `ir_opt/dual_vertex_pass.cpp`).

use crate::frontend::ir::opcodes::Opcode;
use crate::frontend::ir::program::Program;

/// Invalidates the `Epilogue` of a VertexA program before merging with VertexB.
pub fn vertex_a_transform_pass(program: &mut Program) {
    let blocks = program.blocks.clone();
    for block in blocks {
        let mut cur = program.arena.block(block).head;
        while let Some(inst_ref) = cur {
            let next = program.arena.inst(inst_ref).next;
            if program.arena.inst(inst_ref).opcode() == Opcode::Epilogue {
                program.arena.invalidate(inst_ref);
                return;
            }
            cur = next;
        }
    }
}

/// Invalidates the `Prologue` of a VertexB program before merging with VertexA.
pub fn vertex_b_transform_pass(program: &mut Program) {
    let blocks = program.blocks.clone();
    for block in blocks {
        let mut cur = program.arena.block(block).head;
        while let Some(inst_ref) = cur {
            let next = program.arena.inst(inst_ref).next;
            if program.arena.inst(inst_ref).opcode() == Opcode::Prologue {
                program.arena.invalidate(inst_ref);
                return;
            }
            cur = next;
        }
    }
}
