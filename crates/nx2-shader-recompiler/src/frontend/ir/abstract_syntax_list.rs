//! Structured control-flow abstract syntax list
//! (ported from upstream `frontend/ir/abstract_syntax_list.h`).

use crate::frontend::ir::value::{BlockRef, U1};

/// Node in a shader program's structured control-flow representation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AbstractSyntaxNode {
    Block(BlockRef),
    If { cond: U1, body: BlockRef, merge: BlockRef },
    EndIf { merge: BlockRef },
    Loop { body: BlockRef, continue_block: BlockRef, merge: BlockRef },
    Repeat { cond: U1, loop_header: BlockRef, merge: BlockRef },
    Break { cond: U1, merge: BlockRef, skip: BlockRef },
    Return,
    Unreachable,
}

/// Ordered list of structured control-flow nodes forming a program body.
pub type AbstractSyntaxList = Vec<AbstractSyntaxNode>;
