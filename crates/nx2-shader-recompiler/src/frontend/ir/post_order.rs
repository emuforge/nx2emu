//! Post-order CFG traversal (ported from upstream `frontend/ir/post_order.{h,cpp}`).

use std::collections::HashSet;

use crate::exception::throw_logic_error;
use crate::frontend::ir::abstract_syntax_list::AbstractSyntaxNode;
use crate::frontend::ir::basic_block::{BlockList, IrArena};

/// Computes post-order basic block list starting from the root syntax node.
#[must_use]
pub fn post_order(arena: &IrArena, root: &AbstractSyntaxNode) -> BlockList {
    let first_block = match *root {
        AbstractSyntaxNode::Block(b) => b,
        _ => throw_logic_error("First node in abstract syntax list root is not a block"),
    };
    let mut block_stack = Vec::with_capacity(16);
    let mut visited = HashSet::new();
    let mut post_order_blocks = Vec::new();

    visited.insert(first_block);
    block_stack.push(first_block);

    while let Some(block) = block_stack.pop() {
        let mut pushed_any = false;
        for &branch in &arena.block(block).imm_successors {
            if visited.insert(branch) {
                block_stack.push(block);
                block_stack.push(branch);
                pushed_any = true;
                break;
            }
        }
        if !pushed_any {
            post_order_blocks.push(block);
        }
    }
    post_order_blocks
}
