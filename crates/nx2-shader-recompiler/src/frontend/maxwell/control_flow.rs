//! Maxwell control-flow graph (CFG) builder.
//!
//! Ported 1:1 from the upstream reference `shader_recompiler/frontend/maxwell/control_flow.{h,cpp}`.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::ops::Bound;

use crate::environment::Environment;
use crate::exception::{throw_invalid_argument, throw_logic_error, throw_not_implemented};
use crate::frontend::ir::{Condition, FlowTest, Pred, Reg};
use crate::frontend::maxwell::decode::decode;
use crate::frontend::maxwell::indirect_branch_table_track::track_indirect_branch_table;
use crate::frontend::maxwell::instruction::{Instruction, Predicate};
use crate::frontend::maxwell::location::Location;
use crate::frontend::maxwell::opcodes::Opcode;

/// Index of a [`Function`] inside [`Cfg::functions`].
pub type FunctionId = usize;

/// Arena index of a [`Block`] inside [`Cfg::blocks`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct FlowBlockId(pub usize);

/// Terminator kind of a Maxwell CFG basic block.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Default)]
pub enum EndClass {
    #[default]
    Branch,
    IndirectBranch,
    Call,
    Exit,
    Return,
    Kill,
}

/// Convergence / branch stack token kind pushed by `SSY`, `PBK`, `PEXIT`, `PRET`, `PCNT`, `PLONGJMP`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Token {
    SSY,
    PBK,
    PEXIT,
    PRET,
    PCNT,
    PLONGJMP,
}

/// Entry on a block's convergence stack.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StackEntry {
    pub token: Token,
    pub target: Location,
}

/// Per-block stack of Maxwell convergence/jump tokens.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Stack {
    entries: Vec<StackEntry>,
}

impl Stack {
    /// Pushes a token and its target location onto the stack.
    pub fn push(&mut self, token: Token, target: Location) {
        self.entries.push(StackEntry { token, target });
    }

    /// Pops the top-most matching `token`, returning its target and the truncated stack.
    pub fn pop(&self, token: Token) -> (Location, Stack) {
        let Some(pc) = self.peek(token) else {
            throw_logic_error("Token could not be found");
        };
        (pc, self.remove(token))
    }

    /// Peeks the top-most matching `token`.
    pub fn peek(&self, token: Token) -> Option<Location> {
        self.entries.iter().rev().find(|e| e.token == token).map(|e| e.target)
    }

    /// Returns a copy of the stack truncated strictly below the top-most matching `token`.
    pub fn remove(&self, token: Token) -> Stack {
        let pos =
            self.entries.iter().rev().position(|e| e.token == token).unwrap_or(self.entries.len());
        let keep = self.entries.len().saturating_sub(pos + 1);
        Stack { entries: self.entries[..keep].to_vec() }
    }
}

/// Target entry for an indirect branch (`BRX`/`JMX`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct IndirectBranch {
    pub block: FlowBlockId,
    pub address: u32,
}

/// A basic block in the Maxwell CFG.
#[derive(Clone, Debug, Default)]
pub struct Block {
    pub begin: Location,
    pub end: Location,
    pub end_class: EndClass,
    pub cond: Condition,
    pub stack: Stack,
    pub branch_true: Option<FlowBlockId>,
    pub branch_false: Option<FlowBlockId>,
    pub function_call: FunctionId,
    pub return_block: Option<FlowBlockId>,
    pub branch_reg: Reg,
    pub branch_offset: i32,
    pub indirect_branches: Vec<IndirectBranch>,
}

impl Block {
    /// Returns `true` if `pc` lies inside `[begin, end)`.
    #[inline]
    pub fn contains(&self, pc: Location) -> bool {
        pc >= self.begin && pc < self.end
    }
}

/// Pending CFG worklist label.
#[derive(Clone, Debug)]
pub struct Label {
    pub address: Location,
    pub block: FlowBlockId,
    pub stack: Stack,
}

/// A discovered function within a Maxwell CFG.
#[derive(Clone, Debug)]
pub struct Function {
    pub entrypoint: Location,
    pub labels: Vec<Label>,
    /// Blocks ordered by `Block::begin`.
    pub blocks: BTreeMap<Location, FlowBlockId>,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum AnalysisState {
    Branch,
    Continue,
}

fn branch_offset(pc: Location, inst: Instruction) -> Location {
    let raw = pc.offset().wrapping_add(inst.branch_offset() as u32).wrapping_add(8);
    Location::new(raw)
}

fn opcode_token(opcode: Opcode) -> Token {
    match opcode {
        Opcode::PBK | Opcode::BRK => Token::PBK,
        Opcode::PCNT | Opcode::CONT => Token::PCNT,
        Opcode::PEXIT | Opcode::EXIT => Token::PEXIT,
        Opcode::PLONGJMP | Opcode::LONGJMP => Token::PLONGJMP,
        Opcode::PRET | Opcode::RET | Opcode::CAL => Token::PRET,
        Opcode::SSY | Opcode::SYNC => Token::SSY,
        _ => throw_invalid_argument(format!("{opcode}")),
    }
}

const fn is_absolute_jump(opcode: Opcode) -> bool {
    matches!(opcode, Opcode::JCAL | Opcode::JMP | Opcode::JMX)
}

fn has_flow_test(opcode: Opcode) -> bool {
    match opcode {
        Opcode::BRA
        | Opcode::BRX
        | Opcode::EXIT
        | Opcode::JMP
        | Opcode::JMX
        | Opcode::KIL
        | Opcode::BRK
        | Opcode::CONT
        | Opcode::LONGJMP
        | Opcode::RET
        | Opcode::SYNC => true,
        Opcode::CAL | Opcode::JCAL => false,
        _ => throw_invalid_argument(format!("Invalid branch {opcode}")),
    }
}

fn name_of_block(block: &Block) -> String {
    if block.begin.is_virtual() {
        format!("\"Virtual {}\"", block.begin)
    } else {
        format!("\"{}\"", block.begin)
    }
}

/// Maxwell control-flow graph owning all discovered [`Function`]s and [`Block`]s.
#[derive(Clone, Debug)]
pub struct Cfg {
    blocks: Vec<Block>,
    functions: Vec<Function>,
    program_start: Location,
    exits_to_dispatcher: bool,
    has_local_memory_accesses: bool,
    dispatch_block: Option<FlowBlockId>,
}

impl Cfg {
    /// Builds the complete Maxwell CFG starting from `start_address`.
    pub fn new<E: Environment + ?Sized>(
        env: &mut E,
        start_address: Location,
        exits_to_dispatcher: bool,
    ) -> Self {
        let mut cfg = Self {
            blocks: Vec::with_capacity(64),
            functions: Vec::with_capacity(4),
            program_start: start_address,
            exits_to_dispatcher,
            has_local_memory_accesses: false,
            dispatch_block: None,
        };
        if exits_to_dispatcher {
            let db = cfg.alloc_block(Block {
                begin: Location::default(),
                end: Location::default(),
                end_class: EndClass::Exit,
                cond: Condition::from_bool(true),
                stack: Stack::default(),
                branch_true: None,
                branch_false: None,
                ..Block::default()
            });
            cfg.dispatch_block = Some(db);
        }
        cfg.create_function(start_address);
        let mut function_id: FunctionId = 0;
        while function_id < cfg.functions.len() {
            while let Some(label) = cfg.functions[function_id].labels.pop() {
                cfg.analyze_label(env, function_id, label);
            }
            function_id += 1;
        }
        if let Some(db) = cfg.dispatch_block
            && let Some((&_k, &last_id)) = cfg.functions[0].blocks.last_key_value()
        {
            let end_plus_1 = cfg.blocks[last_id.0].end + 1;
            cfg.blocks[db.0].begin = end_plus_1;
            cfg.blocks[db.0].end = end_plus_1;
            cfg.functions[0].blocks.insert(end_plus_1, db);
        }
        cfg
    }

    /// Returns a reference to block `id`.
    #[inline]
    pub fn block(&self, id: FlowBlockId) -> &Block {
        &self.blocks[id.0]
    }

    /// Returns all discovered functions (entry function at index 0).
    #[inline]
    pub fn functions(&self) -> &[Function] {
        &self.functions
    }

    /// Returns mutable access to all discovered functions.
    #[inline]
    pub fn functions_mut(&mut self) -> &mut [Function] {
        &mut self.functions
    }

    /// Returns `true` if program exits converge on a synthetic dispatcher block.
    #[inline]
    pub const fn exits_to_dispatcher(&self) -> bool {
        self.exits_to_dispatcher
    }

    /// Returns `true` if any `LDL` or `STL` instruction was observed during CFG analysis.
    #[inline]
    pub const fn has_local_memory_accesses(&self) -> bool {
        self.has_local_memory_accesses
    }

    fn alloc_block(&mut self, block: Block) -> FlowBlockId {
        let id = FlowBlockId(self.blocks.len());
        self.blocks.push(block);
        id
    }

    fn create_function(&mut self, start_address: Location) -> FunctionId {
        let block_id = self.alloc_block(Block {
            begin: start_address,
            end: start_address,
            end_class: EndClass::Branch,
            cond: Condition::from_bool(true),
            branch_true: None,
            branch_false: None,
            ..Block::default()
        });
        let func = Function {
            entrypoint: start_address,
            labels: vec![Label {
                address: start_address,
                block: block_id,
                stack: Stack::default(),
            }],
            blocks: BTreeMap::new(),
        };
        let id = self.functions.len();
        self.functions.push(func);
        id
    }

    fn split(&mut self, old_id: FlowBlockId, new_id: FlowBlockId, pc: Location) {
        let old_begin = self.blocks[old_id.0].begin;
        let old_end = self.blocks[old_id.0].end;
        if pc <= old_begin || pc >= old_end {
            throw_invalid_argument(format!("Invalid address to split={pc}"));
        }
        let mut split_block = Block {
            begin: pc,
            end: old_end,
            end_class: self.blocks[old_id.0].end_class,
            cond: self.blocks[old_id.0].cond,
            stack: self.blocks[old_id.0].stack.clone(),
            branch_true: self.blocks[old_id.0].branch_true,
            branch_false: self.blocks[old_id.0].branch_false,
            function_call: self.blocks[old_id.0].function_call,
            return_block: self.blocks[old_id.0].return_block,
            branch_reg: self.blocks[old_id.0].branch_reg,
            branch_offset: self.blocks[old_id.0].branch_offset,
            indirect_branches: Vec::new(),
        };
        std::mem::swap(
            &mut split_block.indirect_branches,
            &mut self.blocks[old_id.0].indirect_branches,
        );
        self.blocks[new_id.0] = split_block;

        let old_stack = std::mem::take(&mut self.blocks[old_id.0].stack);
        self.blocks[old_id.0] = Block {
            begin: old_begin,
            end: pc,
            end_class: EndClass::Branch,
            cond: Condition::from_bool(true),
            stack: old_stack,
            branch_true: Some(new_id),
            branch_false: None,
            ..Block::default()
        };
    }

    fn analyze_label<E: Environment + ?Sized>(
        &mut self,
        env: &mut E,
        function_id: FunctionId,
        label: Label,
    ) {
        if self.inspect_visited_blocks(function_id, &label) {
            return;
        }
        let mut pc = label.address;
        let next = self.functions[function_id]
            .blocks
            .range((Bound::Excluded(pc), Bound::Unbounded))
            .next()
            .map(|(&begin, &id)| (begin, id));
        let block = label.block;
        let mut is_branch = false;
        while next.is_none_or(|(next_begin, _)| pc < next_begin) {
            is_branch = self.analyze_inst(env, block, function_id, pc) == AnalysisState::Branch;
            if is_branch {
                break;
            }
            pc.step_in_place();
        }
        if !is_branch {
            let b = &mut self.blocks[block.0];
            b.end = pc;
            b.cond = Condition::from_bool(true);
            b.branch_true = next.map(|(_, id)| id);
            b.branch_false = None;
        }
        let block_begin = self.blocks[block.0].begin;
        self.functions[function_id].blocks.insert(block_begin, block);
    }

    fn inspect_visited_blocks(&mut self, function_id: FunctionId, label: &Label) -> bool {
        let pc = label.address;
        let Some((&_k, &visited_id)) = self.functions[function_id].blocks.range(..=pc).next_back()
        else {
            return false;
        };
        if !self.blocks[visited_id.0].contains(pc) {
            return false;
        }
        if self.blocks[visited_id.0].begin == pc {
            throw_logic_error("Dangling block");
        }
        let new_id = label.block;
        self.split(visited_id, new_id, pc);
        self.functions[function_id].blocks.insert(pc, new_id);
        true
    }

    fn analyze_inst<E: Environment + ?Sized>(
        &mut self,
        env: &mut E,
        block: FlowBlockId,
        function_id: FunctionId,
        pc: Location,
    ) -> AnalysisState {
        let inst = Instruction::new(env.read_instruction(pc.offset()));
        let opcode = decode(inst.raw);
        match opcode {
            Opcode::BRA | Opcode::JMP | Opcode::RET => {
                if !self.analyze_branch(block, function_id, pc, inst, opcode) {
                    return AnalysisState::Continue;
                }
                match opcode {
                    Opcode::BRA | Opcode::JMP => {
                        self.analyze_bra(block, function_id, pc, inst, is_absolute_jump(opcode));
                    }
                    Opcode::RET => {
                        self.blocks[block.0].end_class = EndClass::Return;
                    }
                    _ => {}
                }
                self.blocks[block.0].end = pc;
                return AnalysisState::Branch;
            }
            Opcode::BRK | Opcode::CONT | Opcode::LONGJMP | Opcode::SYNC => {
                if !self.analyze_branch(block, function_id, pc, inst, opcode) {
                    return AnalysisState::Continue;
                }
                let (stack_pc, new_stack) = self.blocks[block.0].stack.pop(opcode_token(opcode));
                let target = self.add_label(block, new_stack, stack_pc, function_id);
                self.blocks[block.0].branch_true = Some(target);
                self.blocks[block.0].end = pc;
                return AnalysisState::Branch;
            }
            Opcode::KIL => {
                let pred = inst.pred();
                let ir_pred = Pred::from_u32(pred.index);
                let cond = Condition::new(inst.branch_flow_test(), ir_pred, pred.negated);
                self.analyze_cond_inst(block, function_id, pc, EndClass::Kill, cond);
                return AnalysisState::Branch;
            }
            Opcode::PBK | Opcode::PCNT | Opcode::PEXIT | Opcode::PLONGJMP | Opcode::SSY => {
                let target = branch_offset(pc, inst);
                self.blocks[block.0].stack.push(opcode_token(opcode), target);
                return AnalysisState::Continue;
            }
            Opcode::BRX | Opcode::JMX => {
                return self.analyze_brx(
                    env,
                    block,
                    pc,
                    inst,
                    is_absolute_jump(opcode),
                    function_id,
                );
            }
            Opcode::EXIT => {
                return self.analyze_exit(block, function_id, pc, inst);
            }
            Opcode::PRET => {
                throw_not_implemented("PRET flow analysis");
            }
            Opcode::LDL | Opcode::STL => {
                self.has_local_memory_accesses = true;
            }
            Opcode::CAL | Opcode::JCAL => {
                let is_abs = is_absolute_jump(opcode);
                let cal_pc = if is_abs {
                    Location::new(inst.branch_absolute())
                } else {
                    branch_offset(pc, inst)
                };
                let call_id = match self.functions.iter().position(|f| f.entrypoint == cal_pc) {
                    Some(existing) => existing,
                    None => self.create_function(cal_pc),
                };
                let stack_copy = self.blocks[block.0].stack.clone();
                let ret_block = self.add_label(block, stack_copy, pc + 1, function_id);
                let b = &mut self.blocks[block.0];
                b.end_class = EndClass::Call;
                b.function_call = call_id;
                b.return_block = Some(ret_block);
                b.end = pc;
                return AnalysisState::Branch;
            }
            _ => {}
        }
        let pred = inst.pred();
        if pred == Predicate::from_bool(true) || pred == Predicate::from_bool(false) {
            return AnalysisState::Continue;
        }
        let cond = Condition::from_pred(Pred::from_u32(pred.index), pred.negated);
        self.analyze_cond_inst(block, function_id, pc, EndClass::Branch, cond);
        AnalysisState::Branch
    }

    fn analyze_cond_inst(
        &mut self,
        block: FlowBlockId,
        function_id: FunctionId,
        pc: Location,
        insn_end_class: EndClass,
        cond: Condition,
    ) {
        if self.blocks[block.0].begin != pc {
            let stack_copy = self.blocks[block.0].stack.clone();
            let target = self.add_label(block, stack_copy, pc, function_id);
            let b = &mut self.blocks[block.0];
            b.end = pc;
            b.cond = Condition::from_bool(true);
            b.branch_true = Some(target);
            b.branch_false = None;
            return;
        }
        // Create a virtual block and a conditional block.
        let conditional_block = self.alloc_block(Block::default());
        let orig_begin = self.blocks[block.0].begin;
        let orig_stack = self.blocks[block.0].stack.clone();
        let virtual_block = Block {
            begin: orig_begin.virtual_loc(),
            end: orig_begin.virtual_loc(),
            end_class: EndClass::Branch,
            stack: orig_stack.clone(),
            cond,
            branch_true: Some(conditional_block),
            branch_false: None,
            ..Block::default()
        };
        // Save the contents of the visited block in the conditional block,
        // and impersonate the visited block with the virtual block.
        let saved = std::mem::replace(&mut self.blocks[block.0], virtual_block);
        self.blocks[conditional_block.0] = saved;
        self.blocks[conditional_block.0].end = pc + 1;
        self.blocks[conditional_block.0].end_class = insn_end_class;

        let endif_block = self.add_label(conditional_block, orig_stack, pc + 1, function_id);
        self.blocks[block.0].branch_false = Some(endif_block);

        if insn_end_class == EndClass::Branch || insn_end_class == EndClass::Kill {
            let cb = &mut self.blocks[conditional_block.0];
            cb.cond = Condition::from_bool(true);
            cb.branch_true = Some(endif_block);
            cb.branch_false = None;
        }
        let cb_begin = self.blocks[conditional_block.0].begin;
        self.functions[function_id].blocks.insert(cb_begin, conditional_block);
    }

    fn analyze_branch(
        &mut self,
        block: FlowBlockId,
        function_id: FunctionId,
        pc: Location,
        inst: Instruction,
        opcode: Opcode,
    ) -> bool {
        if inst.branch_is_cbuf() {
            throw_not_implemented("Branch with constant buffer offset");
        }
        let pred = inst.pred();
        if pred == Predicate::from_bool(false) {
            return false;
        }
        let flow_test = if has_flow_test(opcode) { inst.branch_flow_test() } else { FlowTest::T };
        if pred != Predicate::from_bool(true) || flow_test != FlowTest::T {
            let stack_copy = self.blocks[block.0].stack.clone();
            let false_target = self.add_label(block, stack_copy, pc + 1, function_id);
            let b = &mut self.blocks[block.0];
            b.cond = Condition::new(flow_test, Pred::from_u32(pred.index), pred.negated);
            b.branch_false = Some(false_target);
        } else {
            self.blocks[block.0].cond = Condition::from_bool(true);
        }
        true
    }

    fn analyze_bra(
        &mut self,
        block: FlowBlockId,
        function_id: FunctionId,
        pc: Location,
        inst: Instruction,
        is_absolute: bool,
    ) {
        let bra_pc = if is_absolute {
            Location::new(inst.branch_absolute())
        } else {
            branch_offset(pc, inst)
        };
        let stack_copy = self.blocks[block.0].stack.clone();
        let target = self.add_label(block, stack_copy, bra_pc, function_id);
        self.blocks[block.0].branch_true = Some(target);
    }

    fn analyze_brx<E: Environment + ?Sized>(
        &mut self,
        env: &mut E,
        block: FlowBlockId,
        pc: Location,
        inst: Instruction,
        is_absolute: bool,
        function_id: FunctionId,
    ) -> AnalysisState {
        let Some(brx_table) = track_indirect_branch_table(env, pc, self.program_start) else {
            throw_not_implemented("Failed to track indirect branch");
        };
        if brx_table.cbuf_index >= 18 {
            throw_not_implemented(format!(
                "Out of bounds constant buffer binding {} in an indirect branch",
                brx_table.cbuf_index
            ));
        }
        let flow_test = inst.branch_flow_test();
        let pred = inst.pred();
        if flow_test != FlowTest::T || pred != Predicate::from_bool(true) {
            throw_not_implemented("Conditional indirect branch");
        }
        let mut targets = Vec::with_capacity(brx_table.num_entries as usize);
        for i in 0..brx_table.num_entries {
            let mut target =
                env.read_cbuf_value(brx_table.cbuf_index, brx_table.cbuf_offset + i * 4);
            if !is_absolute {
                target = target.wrapping_add(pc.offset());
            }
            target = target.wrapping_add(brx_table.branch_offset as u32);
            target = target.wrapping_add(8);
            targets.push(target);
        }
        targets.sort_unstable();
        targets.dedup();

        let stack_copy = self.blocks[block.0].stack.clone();
        let mut indirect_branches = Vec::with_capacity(targets.len());
        for target in targets {
            let translated = Location::new(env.translate_program_address(target));
            let branch = self.add_label(block, stack_copy.clone(), translated, function_id);
            indirect_branches.push(IndirectBranch { block: branch, address: target });
        }
        let b = &mut self.blocks[block.0];
        b.indirect_branches = indirect_branches;
        b.cond = Condition::from_bool(true);
        b.end = pc + 1;
        b.end_class = EndClass::IndirectBranch;
        b.branch_reg = brx_table.branch_reg;
        b.branch_offset = brx_table.branch_offset.wrapping_add(8);
        if !is_absolute {
            b.branch_offset = b.branch_offset.wrapping_add(pc.offset() as i32);
        }
        AnalysisState::Branch
    }

    fn analyze_exit(
        &mut self,
        block: FlowBlockId,
        function_id: FunctionId,
        pc: Location,
        inst: Instruction,
    ) -> AnalysisState {
        let flow_test = inst.branch_flow_test();
        let pred = inst.pred();
        if pred == Predicate::from_bool(false) || flow_test == FlowTest::F {
            return AnalysisState::Continue;
        }
        if self.exits_to_dispatcher && function_id != 0 {
            throw_not_implemented("Dispatch EXIT on external function");
        }
        if pred != Predicate::from_bool(true) || flow_test != FlowTest::T {
            if self.blocks[block.0].stack.peek(Token::PEXIT).is_some() {
                throw_not_implemented("Conditional EXIT with PEXIT token");
            }
            let cond = Condition::new(flow_test, Pred::from_u32(pred.index), pred.negated);
            if self.exits_to_dispatcher {
                let stack_copy = self.blocks[block.0].stack.clone();
                let false_target = self.add_label(block, stack_copy, pc + 1, function_id);
                let b = &mut self.blocks[block.0];
                b.end = pc;
                b.end_class = EndClass::Branch;
                b.cond = cond;
                b.branch_true = self.dispatch_block;
                b.branch_false = Some(false_target);
                return AnalysisState::Branch;
            }
            self.analyze_cond_inst(block, function_id, pc, EndClass::Exit, cond);
            return AnalysisState::Branch;
        }
        if let Some(exit_pc) = self.blocks[block.0].stack.peek(Token::PEXIT) {
            let popped_stack = self.blocks[block.0].stack.remove(Token::PEXIT);
            let target = self.add_label(block, popped_stack, exit_pc, function_id);
            let b = &mut self.blocks[block.0];
            b.cond = Condition::from_bool(true);
            b.branch_true = Some(target);
            b.branch_false = None;
            return AnalysisState::Branch;
        }
        if self.exits_to_dispatcher {
            let b = &mut self.blocks[block.0];
            b.cond = Condition::from_bool(true);
            b.end = pc;
            b.end_class = EndClass::Branch;
            b.branch_true = self.dispatch_block;
            b.branch_false = None;
            return AnalysisState::Branch;
        }
        let b = &mut self.blocks[block.0];
        b.end = pc + 1;
        b.end_class = EndClass::Exit;
        AnalysisState::Branch
    }

    fn add_label(
        &mut self,
        block: FlowBlockId,
        stack: Stack,
        pc: Location,
        function_id: FunctionId,
    ) -> FlowBlockId {
        if self.blocks[block.0].begin == pc {
            return block;
        }
        if let Some(&existing_id) = self.functions[function_id].blocks.get(&pc) {
            if let Some((&prev_begin, &prev_id)) =
                self.functions[function_id].blocks.range(..pc).next_back()
                && pc.virtual_loc() == prev_begin
            {
                return prev_id;
            }
            return existing_id;
        }
        if let Some(label) = self.functions[function_id].labels.iter().find(|l| l.address == pc) {
            return label.block;
        }
        let new_block = self.alloc_block(Block {
            begin: pc,
            end: pc,
            end_class: EndClass::Branch,
            cond: Condition::from_bool(true),
            stack: stack.clone(),
            branch_true: None,
            branch_false: None,
            ..Block::default()
        });
        self.functions[function_id].labels.push(Label { address: pc, block: new_block, stack });
        new_block
    }

    /// Formats the CFG as a Graphviz DOT graph for debugging.
    pub fn dot(&self) -> String {
        let mut node_uid = 0usize;
        let mut dot = String::from("digraph shader {\n");
        for function in &self.functions {
            let _ = writeln!(dot, "\tsubgraph cluster_{} {{", function.entrypoint);
            dot.push_str("\t\tnode [style=filled];\n");
            for &block_id in function.blocks.values() {
                let block = &self.blocks[block_id.0];
                let name = name_of_block(block);
                let _ = writeln!(dot, "\t\t{name};");
                let add_branch = |dot: &mut String, branch: FlowBlockId, add_label: bool| {
                    let _ = write!(dot, "\t\t{name}->{}", name_of_block(&self.blocks[branch.0]));
                    if add_label
                        && block.cond != Condition::from_bool(true)
                        && block.cond != Condition::from_bool(false)
                    {
                        let _ = write!(dot, " [label=\"{}\"]", block.cond);
                    }
                    dot.push('\n');
                };
                match block.end_class {
                    EndClass::Branch => {
                        if block.cond != Condition::from_bool(false)
                            && let Some(bt) = block.branch_true
                        {
                            add_branch(&mut dot, bt, true);
                        }
                        if block.cond != Condition::from_bool(true)
                            && let Some(bf) = block.branch_false
                        {
                            add_branch(&mut dot, bf, false);
                        }
                    }
                    EndClass::IndirectBranch => {
                        for branch in &block.indirect_branches {
                            add_branch(&mut dot, branch.block, false);
                        }
                    }
                    EndClass::Call => {
                        let _ = writeln!(dot, "\t\t{name}->N{node_uid};");
                        if let Some(rb) = block.return_block {
                            let _ = writeln!(
                                dot,
                                "\t\tN{node_uid}->{};",
                                name_of_block(&self.blocks[rb.0])
                            );
                        }
                        let _ = writeln!(
                            dot,
                            "\t\tN{node_uid} [label=\"Call {}\"][shape=square][style=stripped];\n",
                            block.function_call
                        );
                        node_uid += 1;
                    }
                    EndClass::Exit => {
                        let _ = writeln!(dot, "\t\t{name}->N{node_uid};");
                        let _ = writeln!(
                            dot,
                            "\t\tN{node_uid} [label=\"Exit\"][shape=square][style=stripped];"
                        );
                        node_uid += 1;
                    }
                    EndClass::Return => {
                        let _ = writeln!(dot, "\t\t{name}->N{node_uid};");
                        let _ = writeln!(
                            dot,
                            "\t\tN{node_uid} [label=\"Return\"][shape=square][style=stripped];"
                        );
                        node_uid += 1;
                    }
                    EndClass::Kill => {
                        let _ = writeln!(dot, "\t\t{name}->N{node_uid};");
                        let _ = writeln!(
                            dot,
                            "\t\tN{node_uid} [label=\"Kill\"][shape=square][style=stripped];"
                        );
                        node_uid += 1;
                    }
                }
            }
            if function.entrypoint == Location::new(8) {
                dot.push_str("\t\tlabel = \"main\";\n");
            } else {
                let _ = writeln!(dot, "\t\tlabel = \"Function {}\";", function.entrypoint);
            }
            dot.push_str("\t}\n");
        }
        if let Some(function) = self.functions.first() {
            if let Some((_, &first_id)) = function.blocks.first_key_value() {
                let _ = writeln!(dot, "\tStart -> {};", name_of_block(&self.blocks[first_id.0]));
            } else {
                dot.push_str("Start;\n");
            }
            dot.push_str("\tStart [shape=diamond];\n");
        }
        dot.push_str("}\n");
        dot
    }
}
