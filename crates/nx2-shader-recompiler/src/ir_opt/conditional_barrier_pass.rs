//! Divergent control-flow barrier handling pass
//! (ported from upstream `ir_opt/conditional_barrier_pass.cpp`).

use std::collections::HashSet;

use crate::frontend::ir::abstract_syntax_list::AbstractSyntaxNode;
use crate::frontend::ir::opcodes::Opcode;
use crate::frontend::ir::program::Program;
use crate::frontend::ir::ty::Type;
use crate::frontend::ir::value::{BlockRef, Inst, InstRef, U1, Value};
use crate::stage::Stage;

const fn align_up(value: u32, align: u32) -> u32 {
    (value + (align - 1)) & !(align - 1)
}

fn is_divergent_source(inst: &Inst) -> bool {
    match inst.opcode() {
        Opcode::LocalInvocationId
        | Opcode::InvocationId
        | Opcode::SampleId
        | Opcode::IsHelperInvocation
        | Opcode::GetAttribute
        | Opcode::GetAttributeU32
        | Opcode::GetAttributeIndexed
        | Opcode::IsbeRead
        | Opcode::IsbeReadOutput
        | Opcode::LoadLocal
        | Opcode::LaneId
        | Opcode::SubgroupBallot
        | Opcode::SubgroupEqMask
        | Opcode::SubgroupLtMask
        | Opcode::SubgroupLeMask
        | Opcode::SubgroupGtMask
        | Opcode::SubgroupGeMask
        | Opcode::FSwizzleAdd
        | Opcode::DPdxFine
        | Opcode::DPdyFine
        | Opcode::DPdxCoarse
        | Opcode::DPdyCoarse
        | Opcode::GetInBoundsFromOp => true,
        Opcode::ConditionRef => false,
        _ => inst.may_have_side_effects() && inst.ty() != Type::VOID,
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Analyze,
    Find,
    Demote,
    Vote,
}

#[derive(Clone, Copy)]
struct Construct {
    node: usize,
    divergent: bool,
}

struct Divergence<'a> {
    program: &'a mut Program,
    values: HashSet<InstRef>,
    divergent_merges: HashSet<BlockRef>,
    divergent_loops: Vec<bool>,
    votes: Vec<bool>,
    vote_offset: u32,
    workgroup_size: u32,
}

impl<'a> Divergence<'a> {
    fn new(program: &'a mut Program) -> Self {
        let n = program.syntax_list.len();
        let mut this = Self {
            program,
            values: HashSet::new(),
            divergent_merges: HashSet::new(),
            divergent_loops: vec![false; n],
            votes: Vec::new(),
            vote_offset: 0,
            workgroup_size: 0,
        };
        while this.walk(Mode::Analyze) {}
        this
    }

    fn has_divergent_barrier(&mut self) -> bool {
        self.walk(Mode::Find)
    }

    fn demote_barriers(&mut self) {
        self.walk(Mode::Demote);
    }

    fn vote_barriers(&mut self, max_shared_memory_size: u32) -> bool {
        let offset = align_up(self.program.shared_memory_size, 4);
        if max_shared_memory_size != 0 && align_up(offset + 4, 16) > max_shared_memory_size {
            return false;
        }
        self.find_votes();
        for index in 0..self.program.syntax_list.len() {
            if self.votes[index]
                && (index == 0
                    || !matches!(self.program.syntax_list[index - 1], AbstractSyntaxNode::Block(_)))
            {
                return false;
            }
        }
        self.vote_offset = offset;
        self.program.shared_memory_size = self.vote_offset + 4;
        self.workgroup_size = self.program.workgroup_size[0]
            * self.program.workgroup_size[1]
            * self.program.workgroup_size[2];
        self.walk(Mode::Vote);

        if let Some(&AbstractSyntaxNode::Block(entry)) = self.program.syntax_list.first() {
            let insert_before = self
                .program
                .arena
                .block_iter(entry)
                .find(|&r| self.program.arena.inst(r).opcode() == Opcode::Prologue)
                .map_or(self.program.arena.block(entry).head, |r| self.program.arena.inst(r).next);
            self.program.arena.prepend_new_inst(
                entry,
                insert_before,
                Opcode::BarrierVoteInit,
                &[Value::U32(self.vote_offset)],
                0,
            );
        }
        self.program.info.uses_barrier_vote = true;
        true
    }

    fn is_divergent(&self, value: Value) -> bool {
        !value.is_immediate(&self.program.arena)
            && self.values.contains(&value.inst_recursive(&self.program.arena))
    }

    fn find_votes(&mut self) {
        let n = self.program.syntax_list.len();
        let mut has_barrier = vec![false; n];
        self.votes = vec![false; n];
        let mut stack: Vec<usize> = Vec::new();
        let mut changed = true;

        while changed {
            changed = false;
            stack.clear();
            for index in 0..n {
                let node = self.program.syntax_list[index];
                let waits = self.votes[index]
                    || match node {
                        AbstractSyntaxNode::Block(block) => self
                            .program
                            .arena
                            .block_iter(block)
                            .any(|r| self.program.arena.inst(r).opcode() == Opcode::Barrier),
                        _ => false,
                    };
                if waits {
                    for &construct in &stack {
                        has_barrier[construct] = true;
                    }
                }
                match node {
                    AbstractSyntaxNode::If { .. } | AbstractSyntaxNode::Loop { .. } => {
                        stack.push(index);
                    }
                    AbstractSyntaxNode::EndIf { .. } | AbstractSyntaxNode::Repeat { .. } => {
                        stack.pop();
                    }
                    _ => {}
                }
            }
            for index in 0..n {
                let node = self.program.syntax_list[index];
                match node {
                    AbstractSyntaxNode::If { cond, .. } => {
                        if has_barrier[index] && !self.votes[index] && self.is_divergent(cond) {
                            self.votes[index] = true;
                            changed = true;
                        }
                        stack.push(index);
                    }
                    AbstractSyntaxNode::Loop { .. } => {
                        stack.push(index);
                    }
                    AbstractSyntaxNode::EndIf { .. } => {
                        stack.pop();
                    }
                    AbstractSyntaxNode::Repeat { cond, .. } => {
                        if let Some(loop_idx) = stack.pop()
                            && has_barrier[loop_idx]
                            && !self.votes[index]
                            && self.is_divergent(cond)
                        {
                            self.votes[index] = true;
                            changed = true;
                        }
                    }
                    AbstractSyntaxNode::Return => {
                        for &construct in &stack {
                            if let AbstractSyntaxNode::If { cond, .. } =
                                self.program.syntax_list[construct]
                                && !self.votes[construct]
                                && self.is_divergent(cond)
                            {
                                self.votes[construct] = true;
                                changed = true;
                            }
                        }
                    }
                    AbstractSyntaxNode::Break { cond, .. } => {
                        let enclosing_loop = stack.iter().rev().copied().find(|&c| {
                            matches!(self.program.syntax_list[c], AbstractSyntaxNode::Loop { .. })
                        });
                        if let Some(loop_idx) = enclosing_loop
                            && has_barrier[loop_idx]
                        {
                            if !self.votes[index] && self.is_divergent(cond) {
                                self.votes[index] = true;
                                changed = true;
                            }
                            for &construct in &stack {
                                if let AbstractSyntaxNode::If { cond: if_cond, .. } =
                                    self.program.syntax_list[construct]
                                    && !self.votes[construct]
                                    && self.is_divergent(if_cond)
                                {
                                    self.votes[construct] = true;
                                    changed = true;
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    fn vote(&mut self, index: usize, cond: U1) {
        if !self.votes[index] {
            return;
        }
        if let AbstractSyntaxNode::Block(prev_block) = self.program.syntax_list[index - 1] {
            self.program.arena.append_new_inst(
                prev_block,
                Opcode::BarrierVote,
                &[cond, Value::U32(self.vote_offset), Value::U32(self.workgroup_size)],
                0,
            );
        }
    }

    fn mark(&mut self, inst_ref: InstRef, divergent_loop: bool, divergent_merge: bool) -> bool {
        if self.values.contains(&inst_ref) {
            return false;
        }
        let (is_src, is_phi, num_args) = {
            let inst = self.program.arena.inst(inst_ref);
            (is_divergent_source(inst), inst.opcode() == Opcode::Phi, inst.num_args())
        };
        let mut divergent = divergent_loop || is_src || (divergent_merge && is_phi);
        if !divergent {
            for arg_idx in 0..num_args {
                let arg = self.program.arena.inst(inst_ref).arg(arg_idx);
                if self.is_divergent(arg) {
                    divergent = true;
                    break;
                }
            }
        }
        divergent && self.values.insert(inst_ref)
    }

    fn mark_loop(&mut self, node: usize) -> bool {
        if self.divergent_loops[node] {
            return false;
        }
        self.divergent_loops[node] = true;
        true
    }

    fn walk(&mut self, mode: Mode) -> bool {
        let mut stack: Vec<Construct> = Vec::new();
        let mut exited = false;
        let mut changed = false;
        let n = self.program.syntax_list.len();

        for index in 0..n {
            let node = self.program.syntax_list[index];
            let divergent_flow = exited || stack.iter().any(|c| c.divergent);
            match node {
                AbstractSyntaxNode::Block(block) => {
                    let divergent_loop = stack.iter().any(|c| {
                        matches!(self.program.syntax_list[c.node], AbstractSyntaxNode::Loop { .. })
                            && c.divergent
                    });
                    let divergent_merge = self.divergent_merges.contains(&block);
                    let mut cur = self.program.arena.block(block).head;
                    while let Some(inst_ref) = cur {
                        let next = self.program.arena.inst(inst_ref).next;
                        let op = self.program.arena.inst(inst_ref).opcode();
                        if mode != Mode::Analyze && divergent_flow && op == Opcode::Barrier {
                            changed = true;
                            if mode == Mode::Find {
                                cur = next;
                                continue;
                            }
                            self.program.info.demoted_conditional_barrier = true;
                            if mode == Mode::Vote {
                                self.program.arena.prepend_new_inst(
                                    block,
                                    Some(inst_ref),
                                    Opcode::VotedBarrier,
                                    &[
                                        Value::U32(self.vote_offset),
                                        Value::U32(self.workgroup_size),
                                    ],
                                    0,
                                );
                                self.program.arena.invalidate(inst_ref);
                                cur = next;
                                continue;
                            }
                            self.program
                                .arena
                                .replace_opcode(inst_ref, Opcode::WorkgroupMemoryBarrier);
                            cur = next;
                            continue;
                        }
                        if mode == Mode::Analyze {
                            changed |= self.mark(inst_ref, divergent_loop, divergent_merge);
                        }
                        cur = next;
                    }
                }
                AbstractSyntaxNode::If { cond, merge, .. } => {
                    let divergent = self.is_divergent(cond);
                    if mode == Mode::Vote {
                        self.vote(index, cond);
                    }
                    if divergent {
                        changed |= self.divergent_merges.insert(merge);
                    }
                    stack.push(Construct { node: index, divergent });
                }
                AbstractSyntaxNode::Loop { .. } => {
                    stack.push(Construct { node: index, divergent: self.divergent_loops[index] });
                }
                AbstractSyntaxNode::Break { cond, .. } => {
                    if mode == Mode::Vote {
                        self.vote(index, cond);
                    }
                    if !divergent_flow && !self.is_divergent(cond) {
                        continue;
                    }
                    let enclosing_loop = stack.iter().rev().find(|c| {
                        matches!(self.program.syntax_list[c.node], AbstractSyntaxNode::Loop { .. })
                    });
                    if let Some(c) = enclosing_loop {
                        changed |= self.mark_loop(c.node);
                    }
                }
                AbstractSyntaxNode::EndIf { .. } => {
                    stack.pop();
                }
                AbstractSyntaxNode::Repeat { cond, merge, .. } => {
                    if mode == Mode::Vote {
                        self.vote(index, cond);
                    }
                    let loop_node = stack.pop().expect("Repeat without matching Loop").node;
                    if self.is_divergent(cond) {
                        changed |= self.mark_loop(loop_node);
                    }
                    if self.divergent_loops[loop_node] {
                        changed |= self.divergent_merges.insert(merge);
                    }
                }
                AbstractSyntaxNode::Return => {
                    if !divergent_flow {
                        continue;
                    }
                    exited = true;
                    for c in &stack {
                        if matches!(
                            self.program.syntax_list[c.node],
                            AbstractSyntaxNode::Loop { .. }
                        ) {
                            changed |= self.mark_loop(c.node);
                        }
                    }
                }
                AbstractSyntaxNode::Unreachable => {}
            }
        }
        debug_assert!(stack.is_empty());
        changed
    }
}

/// Rewrites or demotes execution barriers inside divergent control flow on hosts without
/// conditional barrier support.
pub fn conditional_barrier_pass(program: &mut Program, max_shared_memory_size: u32) {
    let mut divergence = Divergence::new(program);
    if !divergence.has_divergent_barrier() {
        return;
    }
    if divergence.program.stage == Stage::Compute
        && divergence.vote_barriers(max_shared_memory_size)
    {
        return;
    }
    divergence.demote_barriers();
}
