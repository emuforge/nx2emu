//! SSA construction pass (Braun et al. 2013; ported 1:1 from the upstream reference `ir_opt/ssa_rewrite_pass.cpp`).

use std::collections::{HashMap, VecDeque};

use crate::exception::throw_logic_error;
use crate::frontend::ir::basic_block::{IrArena, SsaVariable};
use crate::frontend::ir::opcodes::{Opcode, type_of};
use crate::frontend::ir::pred::Pred;
use crate::frontend::ir::program::Program;
use crate::frontend::ir::reg::Reg;
use crate::frontend::ir::ty::Type;
use crate::frontend::ir::value::{BlockRef, InstRef, Value};

const PENDING_PHI: Value = Value::Inst(InstRef(u32::MAX));

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum SsaVar {
    Reg(Reg),
    Pred(Pred),
    ZeroFlag,
    SignFlag,
    CarryFlag,
    OverflowFlag,
    Goto(u32),
    IndirectBranch,
}

impl SsaVar {
    const fn undef_opcode(self) -> Opcode {
        match self {
            Self::Reg(_) | Self::IndirectBranch => Opcode::UndefU32,
            Self::Pred(_)
            | Self::ZeroFlag
            | Self::SignFlag
            | Self::CarryFlag
            | Self::OverflowFlag
            | Self::Goto(_) => Opcode::UndefU1,
        }
    }
}

#[derive(Default)]
struct DefTable {
    goto_vars: HashMap<(BlockRef, u32), Value>,
}

impl DefTable {
    fn def(&self, arena: &IrArena, block: BlockRef, var: SsaVar) -> Value {
        let b = arena.block(block);
        match var {
            SsaVar::Reg(r) => b.ssa_reg_value(r),
            SsaVar::Pred(p) => b.ssa_pred_value(p),
            SsaVar::ZeroFlag => b.ssa_value(SsaVariable::ZeroFlag),
            SsaVar::SignFlag => b.ssa_value(SsaVariable::SignFlag),
            SsaVar::CarryFlag => b.ssa_value(SsaVariable::CarryFlag),
            SsaVar::OverflowFlag => b.ssa_value(SsaVariable::OverflowFlag),
            SsaVar::IndirectBranch => b.ssa_value(SsaVariable::IndirectBranch),
            SsaVar::Goto(id) => self.goto_vars.get(&(block, id)).copied().unwrap_or(Value::Void),
        }
    }

    fn set_def(&mut self, arena: &mut IrArena, block: BlockRef, var: SsaVar, value: Value) {
        match var {
            SsaVar::Reg(r) => arena.block_mut(block).set_ssa_reg_value(r, value),
            SsaVar::Pred(p) => arena.block_mut(block).set_ssa_pred_value(p, value),
            SsaVar::ZeroFlag => arena.block_mut(block).set_ssa_value(SsaVariable::ZeroFlag, value),
            SsaVar::SignFlag => arena.block_mut(block).set_ssa_value(SsaVariable::SignFlag, value),
            SsaVar::CarryFlag => {
                arena.block_mut(block).set_ssa_value(SsaVariable::CarryFlag, value)
            }
            SsaVar::OverflowFlag => {
                arena.block_mut(block).set_ssa_value(SsaVariable::OverflowFlag, value)
            }
            SsaVar::IndirectBranch => {
                arena.block_mut(block).set_ssa_value(SsaVariable::IndirectBranch, value)
            }
            SsaVar::Goto(id) => {
                self.goto_vars.insert((block, id), value);
            }
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Status {
    Start,
    SetValue,
    PushPhiArgument,
}

struct ReadState {
    block: Option<BlockRef>,
    result: Value,
    phi: Option<InstRef>,
    pred_index: usize,
    pred_count: usize,
    operands_begin: usize,
    num_operands: usize,
    pc: Status,
}

impl ReadState {
    fn new(block: Option<BlockRef>) -> Self {
        Self {
            block,
            result: Value::Void,
            phi: None,
            pred_index: 0,
            pred_count: 0,
            operands_begin: 0,
            num_operands: 0,
            pc: Status::Start,
        }
    }
}

struct Pass {
    incomplete_phis: HashMap<BlockRef, Vec<(SsaVar, InstRef)>>,
    current_def: DefTable,
    read_stack: Vec<ReadState>,
    pending_operands: Vec<(BlockRef, Value)>,
}

impl Pass {
    fn new() -> Self {
        Self {
            incomplete_phis: HashMap::new(),
            current_def: DefTable::default(),
            read_stack: Vec::new(),
            pending_operands: Vec::new(),
        }
    }

    fn write_variable(&mut self, arena: &mut IrArena, var: SsaVar, block: BlockRef, value: Value) {
        self.current_def.set_def(arena, block, var, value);
    }

    fn read_variable(&mut self, arena: &mut IrArena, var: SsaVar, root_block: BlockRef) -> Value {
        self.read_stack.clear();
        self.read_stack.push(ReadState::new(None));
        self.read_stack.push(ReadState::new(Some(root_block)));
        let undef_opcode = var.undef_opcode();

        while self.read_stack.len() > 1 {
            let top_idx = self.read_stack.len() - 1;
            let block = self.read_stack[top_idx].block.expect("stack frame has block");
            let pc = self.read_stack[top_idx].pc;

            match pc {
                Status::Start => {
                    let mut def = self.current_def.def(arena, block, var);
                    if !def.is_empty() {
                        if def == PENDING_PHI {
                            let frame_idx = self.pending_frame_index(block);
                            let phi = self.materialize_phi(arena, frame_idx, undef_opcode);
                            def = Value::Inst(phi);
                            self.write_variable(arena, var, block, def);
                        }
                        self.read_stack[top_idx].result = def;
                        // Fall through to SetValue
                        self.finish_set_value(arena, var, block);
                    } else if !arena.block(block).is_ssa_sealed() {
                        let head = arena.block(block).head;
                        let phi = arena.prepend_new_inst(
                            block,
                            head,
                            Opcode::Phi,
                            &[],
                            type_of(undef_opcode).0,
                        );
                        let phis = self.incomplete_phis.entry(block).or_default();
                        match phis.binary_search_by_key(&var, |&(v, _)| v) {
                            Ok(idx) => phis[idx].1 = phi,
                            Err(idx) => phis.insert(idx, (var, phi)),
                        }
                        self.read_stack[top_idx].result = Value::Inst(phi);
                        self.finish_set_value(arena, var, block);
                    } else {
                        let pred_count = arena.block(block).imm_predecessors.len();
                        if pred_count == 1 {
                            let pred = arena.block(block).imm_predecessors[0];
                            self.read_stack[top_idx].pc = Status::SetValue;
                            self.read_stack.push(ReadState::new(Some(pred)));
                        } else {
                            self.write_variable(arena, var, block, PENDING_PHI);
                            let operands_begin = self.pending_operands.len();
                            let state = &mut self.read_stack[top_idx];
                            state.phi = None;
                            state.operands_begin = operands_begin;
                            state.num_operands = 0;
                            state.pred_index = 0;
                            state.pred_count = pred_count;
                            self.prepare_phi_operand(arena, var, undef_opcode);
                        }
                    }
                }
                Status::SetValue => {
                    self.finish_set_value(arena, var, block);
                }
                Status::PushPhiArgument => {
                    let pred_idx = self.read_stack[top_idx].pred_index;
                    let pred_block = arena.block(block).imm_predecessors[pred_idx];
                    let res = self.read_stack[top_idx].result;
                    if let Some(phi) = self.read_stack[top_idx].phi {
                        arena.add_phi_operand(phi, pred_block, res);
                    } else {
                        self.pending_operands.push((pred_block, res));
                        self.read_stack[top_idx].num_operands += 1;
                    }
                    self.read_stack[top_idx].pred_index += 1;
                    self.prepare_phi_operand(arena, var, undef_opcode);
                }
            }
        }
        self.read_stack[0].result
    }

    fn finish_set_value(&mut self, arena: &mut IrArena, var: SsaVar, block: BlockRef) {
        let popped = self.read_stack.pop().expect("non-empty stack");
        self.write_variable(arena, var, block, popped.result);
        self.read_stack.last_mut().expect("parent frame").result = popped.result;
    }

    fn prepare_phi_operand(&mut self, arena: &mut IrArena, var: SsaVar, undef_opcode: Opcode) {
        let top_idx = self.read_stack.len() - 1;
        let block = self.read_stack[top_idx].block.expect("block");
        let pred_index = self.read_stack[top_idx].pred_index;
        let pred_count = self.read_stack[top_idx].pred_count;

        if pred_index == pred_count {
            let operands_begin = self.read_stack[top_idx].operands_begin;
            let result = if let Some(phi) = self.read_stack[top_idx].phi {
                self.try_remove_trivial_phi(arena, phi, block, undef_opcode)
            } else {
                self.resolve_pending_phi(arena, top_idx, undef_opcode)
            };
            self.pending_operands.truncate(operands_begin);
            self.read_stack.pop();
            self.read_stack.last_mut().expect("parent frame").result = result;
            self.write_variable(arena, var, block, result);
        } else {
            let imm_pred = arena.block(block).imm_predecessors[pred_index];
            self.read_stack[top_idx].pc = Status::PushPhiArgument;
            self.read_stack.push(ReadState::new(Some(imm_pred)));
        }
    }

    fn pending_frame_index(&self, block: BlockRef) -> usize {
        for idx in (0..self.read_stack.len()).rev() {
            let s = &self.read_stack[idx];
            if s.block == Some(block) && s.pc == Status::PushPhiArgument && s.phi.is_none() {
                return idx;
            }
        }
        throw_logic_error("Pending phi without a frame");
    }

    fn materialize_phi(
        &mut self,
        arena: &mut IrArena,
        frame_idx: usize,
        undef_opcode: Opcode,
    ) -> InstRef {
        let block = self.read_stack[frame_idx].block.expect("block");
        let operands_begin = self.read_stack[frame_idx].operands_begin;
        let num_operands = self.read_stack[frame_idx].num_operands;
        let head = arena.block(block).head;
        let phi = arena.prepend_new_inst(block, head, Opcode::Phi, &[], type_of(undef_opcode).0);
        for i in 0..num_operands {
            let (pred, value) = self.pending_operands[operands_begin + i];
            arena.add_phi_operand(phi, pred, value);
        }
        self.read_stack[frame_idx].phi = Some(phi);
        phi
    }

    fn resolve_pending_phi(
        &mut self,
        arena: &mut IrArena,
        frame_idx: usize,
        undef_opcode: Opcode,
    ) -> Value {
        let operands_begin = self.read_stack[frame_idx].operands_begin;
        let num_operands = self.read_stack[frame_idx].num_operands;
        let mut same = Value::Void;
        for i in 0..num_operands {
            let op = self.pending_operands[operands_begin + i].1;
            if op.resolve(arena) == same.resolve(arena) {
                continue;
            }
            if !same.is_empty() {
                let phi = self.materialize_phi(arena, frame_idx, undef_opcode);
                return Value::Inst(phi);
            }
            same = op;
        }
        if same.is_empty() {
            let block = self.read_stack[frame_idx].block.expect("block");
            let insert_point = first_non_phi(arena, block);
            let undef = arena.prepend_new_inst(block, insert_point, undef_opcode, &[], 0);
            same = Value::Inst(undef);
        }
        same
    }

    fn seal_block(&mut self, arena: &mut IrArena, block: BlockRef) {
        if let Some(phis) = self.incomplete_phis.remove(&block) {
            for (var, phi) in phis {
                self.add_phi_operands(arena, var, phi, block);
            }
        }
        arena.block_mut(block).ssa_seal();
    }

    fn add_phi_operands(
        &mut self,
        arena: &mut IrArena,
        var: SsaVar,
        phi: InstRef,
        block: BlockRef,
    ) -> Value {
        let preds = arena.block(block).imm_predecessors.clone();
        for imm_pred in preds {
            let val = self.read_variable(arena, var, imm_pred);
            arena.add_phi_operand(phi, imm_pred, val);
        }
        self.try_remove_trivial_phi(arena, phi, block, var.undef_opcode())
    }

    fn try_remove_trivial_phi(
        &self,
        arena: &mut IrArena,
        phi: InstRef,
        block: BlockRef,
        undef_opcode: Opcode,
    ) -> Value {
        let mut same = Value::Void;
        let num_args = arena.inst(phi).num_args();
        for arg_index in 0..num_args {
            let op = arena.inst(phi).arg(arg_index);
            if op.resolve(arena) == same.resolve(arena) || op == Value::Inst(phi) {
                continue;
            }
            if !same.is_empty() {
                return Value::Inst(phi);
            }
            same = op;
        }

        // Remove phi from block and reinsert at first non-phi point
        arena.erase_inst(block, phi);
        let reinsert_point = first_non_phi(arena, block);
        if same.is_empty() {
            let undef = arena.prepend_new_inst(block, reinsert_point, undef_opcode, &[], 0);
            same = Value::Inst(undef);
        }
        arena.move_inst_before(phi, block, reinsert_point);
        arena.replace_uses_with(phi, same);
        same
    }
}

fn first_non_phi(arena: &IrArena, block: BlockRef) -> Option<InstRef> {
    arena.block_iter(block).find(|&r| arena.inst(r).opcode() != Opcode::Phi)
}

fn visit_inst(pass: &mut Pass, arena: &mut IrArena, block: BlockRef, inst_ref: InstRef) {
    let op = arena.inst(inst_ref).opcode();
    match op {
        Opcode::SetRegister => {
            let reg = arena.inst(inst_ref).arg(0).reg();
            if reg != Reg::RZ {
                let val = arena.inst(inst_ref).arg(1);
                pass.write_variable(arena, SsaVar::Reg(reg), block, val);
            }
        }
        Opcode::SetPred => {
            let pred = arena.inst(inst_ref).arg(0).pred();
            if pred != Pred::PT {
                let val = arena.inst(inst_ref).arg(1);
                pass.write_variable(arena, SsaVar::Pred(pred), block, val);
            }
        }
        Opcode::SetGotoVariable => {
            let id = arena.inst(inst_ref).arg(0).u32(arena);
            let val = arena.inst(inst_ref).arg(1);
            pass.write_variable(arena, SsaVar::Goto(id), block, val);
        }
        Opcode::SetIndirectBranchVariable => {
            let val = arena.inst(inst_ref).arg(0);
            pass.write_variable(arena, SsaVar::IndirectBranch, block, val);
        }
        Opcode::SetZFlag => {
            let val = arena.inst(inst_ref).arg(0);
            pass.write_variable(arena, SsaVar::ZeroFlag, block, val);
        }
        Opcode::SetSFlag => {
            let val = arena.inst(inst_ref).arg(0);
            pass.write_variable(arena, SsaVar::SignFlag, block, val);
        }
        Opcode::SetCFlag => {
            let val = arena.inst(inst_ref).arg(0);
            pass.write_variable(arena, SsaVar::CarryFlag, block, val);
        }
        Opcode::SetOFlag => {
            let val = arena.inst(inst_ref).arg(0);
            pass.write_variable(arena, SsaVar::OverflowFlag, block, val);
        }
        Opcode::GetRegister => {
            let reg = arena.inst(inst_ref).arg(0).reg();
            if reg != Reg::RZ {
                let val = pass.read_variable(arena, SsaVar::Reg(reg), block);
                arena.replace_uses_with(inst_ref, val);
            }
        }
        Opcode::GetPred => {
            let pred = arena.inst(inst_ref).arg(0).pred();
            if pred != Pred::PT {
                let val = pass.read_variable(arena, SsaVar::Pred(pred), block);
                arena.replace_uses_with(inst_ref, val);
            }
        }
        Opcode::GetGotoVariable => {
            let id = arena.inst(inst_ref).arg(0).u32(arena);
            let val = pass.read_variable(arena, SsaVar::Goto(id), block);
            arena.replace_uses_with(inst_ref, val);
        }
        Opcode::GetIndirectBranchVariable => {
            let val = pass.read_variable(arena, SsaVar::IndirectBranch, block);
            arena.replace_uses_with(inst_ref, val);
        }
        Opcode::GetZFlag => {
            let val = pass.read_variable(arena, SsaVar::ZeroFlag, block);
            arena.replace_uses_with(inst_ref, val);
        }
        Opcode::GetSFlag => {
            let val = pass.read_variable(arena, SsaVar::SignFlag, block);
            arena.replace_uses_with(inst_ref, val);
        }
        Opcode::GetCFlag => {
            let val = pass.read_variable(arena, SsaVar::CarryFlag, block);
            arena.replace_uses_with(inst_ref, val);
        }
        Opcode::GetOFlag => {
            let val = pass.read_variable(arena, SsaVar::OverflowFlag, block);
            arena.replace_uses_with(inst_ref, val);
        }
        _ => {}
    }
}

fn get_concrete_type(arena: &IrArena, inst: InstRef) -> Type {
    let mut visited = Vec::with_capacity(16);
    let mut queue = VecDeque::new();
    visited.push(inst);
    queue.push_back(inst);
    while let Some(current) = queue.pop_front() {
        let num_args = arena.inst(current).num_args();
        for i in 0..num_args {
            let resolved = arena.inst(current).arg(i).resolve(arena);
            let set_type = resolved.ty(arena);
            if set_type != Type::OPAQUE {
                return set_type;
            }
            if !resolved.is_immediate(arena) {
                let next_inst = resolved.inst();
                if !visited.contains(&next_inst) {
                    visited.push(next_inst);
                    queue.push_back(next_inst);
                }
            }
        }
    }
    Type::OPAQUE
}

/// Converts register/predicate/flag accesses into SSA form with minimal Phi nodes.
pub fn ssa_rewrite_pass(program: &mut Program) {
    let mut pass = Pass::new();
    let rpo: Vec<BlockRef> = program.post_order_blocks.iter().rev().copied().collect();
    for &block in &rpo {
        let mut cur = program.arena.block(block).head;
        while let Some(inst_ref) = cur {
            let next = program.arena.inst(inst_ref).next;
            visit_inst(&mut pass, &mut program.arena, block, inst_ref);
            cur = next;
        }
        pass.seal_block(&mut program.arena, block);
    }
    for &block in &rpo {
        let mut cur = program.arena.block(block).head;
        while let Some(inst_ref) = cur {
            let next = program.arena.inst(inst_ref).next;
            if program.arena.inst(inst_ref).opcode() == Opcode::Phi {
                if program.arena.inst(inst_ref).ty() == Type::OPAQUE {
                    let concrete = get_concrete_type(&program.arena, inst_ref);
                    program.arena.inst_mut(inst_ref).set_phi_type(concrete);
                }
                program.arena.order_phi_args(inst_ref);
            }
            cur = next;
        }
    }
    let po = program.post_order_blocks.clone();
    for block in po {
        let mut cur = program.arena.block(block).tail;
        while let Some(inst_ref) = cur {
            let prev = program.arena.inst(inst_ref).prev;
            let inst = program.arena.inst(inst_ref);
            if inst.opcode() == Opcode::Identity && !inst.has_uses() {
                program.arena.invalidate(inst_ref);
                program.arena.erase_inst(block, inst_ref);
            }
            cur = prev;
        }
    }
}
