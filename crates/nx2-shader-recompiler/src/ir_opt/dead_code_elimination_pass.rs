//! Dead code elimination pass (ported from upstream `ir_opt/dead_code_elimination_pass.cpp`).

use crate::frontend::ir::program::Program;

/// Removes instructions with zero uses and no side effects in reverse post-order traversal.
pub fn dead_code_elimination_pass(program: &mut Program) {
    let blocks = program.post_order_blocks.clone();
    for block in blocks {
        let mut cur = program.arena.block(block).tail;
        while let Some(inst_ref) = cur {
            let prev = program.arena.inst(inst_ref).prev;
            let inst = program.arena.inst(inst_ref);
            if !inst.has_uses() && !inst.may_have_side_effects() {
                program.arena.invalidate(inst_ref);
                program.arena.erase_inst(block, inst_ref);
            }
            cur = prev;
        }
    }
}
