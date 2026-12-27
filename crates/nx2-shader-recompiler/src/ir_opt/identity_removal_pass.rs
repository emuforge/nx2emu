//! Identity and Void instruction removal pass
//! (ported from upstream `ir_opt/identity_removal_pass.cpp`).

use crate::frontend::ir::opcodes::Opcode;
use crate::frontend::ir::program::Program;
use crate::frontend::ir::value::InstRef;

/// Collapses all `Identity` operand chains and erases `Identity` and `Void` instructions.
pub fn identity_removal_pass(program: &mut Program) {
    let mut to_invalidate: Vec<InstRef> = Vec::with_capacity(16);
    let blocks = program.blocks.clone();
    for block in blocks {
        let mut cur = program.arena.block(block).head;
        while let Some(inst_ref) = cur {
            let next = program.arena.inst(inst_ref).next;
            let num_args = program.arena.inst(inst_ref).num_args();
            for i in 0..num_args {
                let mut arg = program.arena.inst(inst_ref).arg(i);
                if arg.is_identity(&program.arena) {
                    loop {
                        arg = program.arena.inst(arg.inst()).arg(0);
                        if !arg.is_identity(&program.arena) {
                            break;
                        }
                    }
                    program.arena.set_arg(inst_ref, i, arg);
                }
            }
            let op = program.arena.inst(inst_ref).opcode();
            if op == Opcode::Identity || op == Opcode::Void {
                to_invalidate.push(inst_ref);
                program.arena.erase_inst(block, inst_ref);
            }
            cur = next;
        }
    }
    for inst_ref in to_invalidate {
        program.arena.invalidate(inst_ref);
    }
}
