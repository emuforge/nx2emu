//! Top-level IR shader program structure (ported from upstream `frontend/ir/program.{h,cpp}`).

use std::collections::HashMap;

use crate::frontend::ir::abstract_syntax_list::AbstractSyntaxList;
use crate::frontend::ir::basic_block::{BlockList, IrArena, dump_block_with_maps};
use crate::frontend::ir::value::{BlockRef, InstRef};
use crate::program_header::OutputTopology;
use crate::shader_info::{Info, MeshInfo};
use crate::stage::Stage;

/// Complete SSA IR program, owning its instruction and basic-block arena.
#[derive(Debug, Clone, Default)]
pub struct Program {
    pub arena: IrArena,
    pub syntax_list: AbstractSyntaxList,
    pub blocks: BlockList,
    pub post_order_blocks: BlockList,
    pub info: Info,
    pub stage: Stage,
    pub workgroup_size: [u32; 3],
    pub output_topology: OutputTopology,
    pub output_vertices: u32,
    pub invocations: u32,
    pub local_memory_size: u32,
    pub shared_memory_size: u32,
    pub is_geometry_passthrough: bool,
    pub mesh: MeshInfo,
    /// Candidate storage-buffer descriptor sets for routed global memory accesses.
    pub global_memory_routes: Vec<Vec<u32>>,
    /// Map from global memory instruction to its index in `global_memory_routes`.
    pub global_memory_route: HashMap<InstRef, u32>,
}

impl Program {
    /// Creates an empty program with a freshly initialized IR arena.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Appends a copy of all blocks and instructions from `other`'s arena into `self.arena`,
    /// returning `(inst_base, block_base)` offsets so references from `other` can be shifted.
    pub fn merge_arena_from(&mut self, other: &Program) -> (u32, u32) {
        let inst_base = self.arena.insts.len() as u32;
        let block_base = self.arena.blocks.len() as u32;
        let shift_inst = |r: InstRef| InstRef(r.0 + inst_base);
        let shift_block = |b: BlockRef| BlockRef(b.0 + block_base);
        let shift_val = |v: crate::frontend::ir::value::Value| match v {
            crate::frontend::ir::value::Value::Inst(r) => {
                crate::frontend::ir::value::Value::Inst(shift_inst(r))
            }
            other_val => other_val,
        };

        self.arena.insts.reserve(other.arena.insts.len());
        for inst in &other.arena.insts {
            let mut cloned = inst.clone();
            for a in &mut cloned.args {
                *a = shift_val(*a);
            }
            for (b, v) in &mut cloned.phi_args {
                *b = shift_block(*b);
                *v = shift_val(*v);
            }
            if let Some(assoc) = cloned.associated_insts.as_deref_mut() {
                assoc.zero_or_sparse_or_in_bounds =
                    assoc.zero_or_sparse_or_in_bounds.map(shift_inst);
                assoc.sign_inst = assoc.sign_inst.map(shift_inst);
                assoc.carry_inst = assoc.carry_inst.map(shift_inst);
                assoc.overflow_inst = assoc.overflow_inst.map(shift_inst);
            }
            cloned.prev = cloned.prev.map(shift_inst);
            cloned.next = cloned.next.map(shift_inst);
            cloned.parent_block = cloned.parent_block.map(shift_block);
            self.arena.insts.push(cloned);
        }

        self.arena.blocks.reserve(other.arena.blocks.len());
        for blk in &other.arena.blocks {
            let mut cloned = blk.clone();
            cloned.head = cloned.head.map(shift_inst);
            cloned.tail = cloned.tail.map(shift_inst);
            for p in &mut cloned.imm_predecessors {
                *p = shift_block(*p);
            }
            for s in &mut cloned.imm_successors {
                *s = shift_block(*s);
            }
            for v in cloned.ssa_reg_values.iter_mut() {
                *v = shift_val(*v);
            }
            for v in &mut cloned.ssa_pred_values {
                *v = shift_val(*v);
            }
            for v in &mut cloned.ssa_values {
                *v = shift_val(*v);
            }
            self.arena.blocks.push(cloned);
        }
        (inst_base, block_base)
    }
}

/// Shifts all `InstRef` and `BlockRef` handles inside an [`AbstractSyntaxList`].
#[must_use]
pub fn shift_syntax_list(
    list: &AbstractSyntaxList,
    inst_base: u32,
    block_base: u32,
) -> AbstractSyntaxList {
    use crate::frontend::ir::abstract_syntax_list::AbstractSyntaxNode as N;
    let si = |v: crate::frontend::ir::value::Value| match v {
        crate::frontend::ir::value::Value::Inst(r) => {
            crate::frontend::ir::value::Value::Inst(InstRef(r.0 + inst_base))
        }
        other => other,
    };
    let sb = |b: BlockRef| BlockRef(b.0 + block_base);
    list.iter()
        .map(|&node| match node {
            N::Block(b) => N::Block(sb(b)),
            N::If { cond, body, merge } => {
                N::If { cond: si(cond), body: sb(body), merge: sb(merge) }
            }
            N::EndIf { merge } => N::EndIf { merge: sb(merge) },
            N::Loop { body, continue_block, merge } => {
                N::Loop { body: sb(body), continue_block: sb(continue_block), merge: sb(merge) }
            }
            N::Repeat { cond, loop_header, merge } => {
                N::Repeat { cond: si(cond), loop_header: sb(loop_header), merge: sb(merge) }
            }
            N::Break { cond, merge, skip } => {
                N::Break { cond: si(cond), merge: sb(merge), skip: sb(skip) }
            }
            N::Return => N::Return,
            N::Unreachable => N::Unreachable,
        })
        .collect()
}

/// Formats a human-readable debug dump of the entire IR program.
#[must_use]
pub fn dump_program(program: &Program) -> String {
    let mut inst_to_index: HashMap<InstRef, usize> = HashMap::new();
    let mut block_to_index: HashMap<BlockRef, usize> = HashMap::new();
    let mut index = 0usize;

    for &block in &program.blocks {
        block_to_index.insert(block, index);
        index += 1;
    }
    let mut ret = String::new();
    for &block in &program.blocks {
        ret.push_str(&dump_block_with_maps(
            &program.arena,
            block,
            &block_to_index,
            &mut inst_to_index,
            &mut index,
        ));
        ret.push('\n');
    }
    ret
}
