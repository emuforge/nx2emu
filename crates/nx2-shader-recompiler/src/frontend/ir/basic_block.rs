//! Basic block and arena-backed intrusive IR storage
//! (ported from upstream `frontend/ir/basic_block.{h,cpp}` and `microinstruction.cpp`).

use std::collections::HashMap;
use std::fmt::Write as _;

use crate::exception::{throw_invalid_argument, throw_logic_error, throw_not_implemented};
use crate::frontend::ir::opcodes::{Opcode, arg_type_of, type_of};
use crate::frontend::ir::pred::{NUM_USER_PREDS, Pred};
use crate::frontend::ir::reg::{NUM_REGS, Reg};
use crate::frontend::ir::ty::{Type, are_types_compatible};
use crate::frontend::ir::value::{AssociatedInsts, BlockRef, Inst, InstRef, Value};

/// Fixed-count SSA variables tracked per block alongside registers and predicates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(usize)]
pub enum SsaVariable {
    ZeroFlag = 0,
    SignFlag = 1,
    CarryFlag = 2,
    OverflowFlag = 3,
    IndirectBranch = 4,
}

/// Ordered list of basic block references.
pub type BlockList = Vec<BlockRef>;

/// Inline-first block list keeping up to 2 [`BlockRef`] entries without heap allocation
/// (matching upstream `boost::container::small_vector<Block*, 2>` for CFG edges).
#[derive(Debug, Clone)]
pub struct SmallBlockList {
    inline: [BlockRef; 2],
    len: u8,
    overflow: Option<Vec<BlockRef>>,
}

impl Default for SmallBlockList {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl SmallBlockList {
    /// Creates an empty inline block list.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self { inline: [BlockRef(0); 2], len: 0, overflow: None }
    }

    /// Appends a block reference, spilling to heap only when exceeding 2 entries.
    #[inline]
    pub fn push(&mut self, block: BlockRef) {
        if let Some(vec) = &mut self.overflow {
            vec.push(block);
        } else if (self.len as usize) < 2 {
            self.inline[self.len as usize] = block;
            self.len += 1;
        } else {
            let mut vec = Vec::with_capacity(4);
            vec.extend_from_slice(&self.inline);
            vec.push(block);
            self.overflow = Some(vec);
        }
    }

    /// Returns a slice of all stored block references.
    #[inline]
    #[must_use]
    pub fn as_slice(&self) -> &[BlockRef] {
        match &self.overflow {
            Some(vec) => vec.as_slice(),
            None => &self.inline[..self.len as usize],
        }
    }

    /// Returns a mutable slice of all stored block references.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [BlockRef] {
        match &mut self.overflow {
            Some(vec) => vec.as_mut_slice(),
            None => &mut self.inline[..self.len as usize],
        }
    }
}

impl std::ops::Deref for SmallBlockList {
    type Target = [BlockRef];

    #[inline]
    fn deref(&self) -> &[BlockRef] {
        self.as_slice()
    }
}

impl std::ops::DerefMut for SmallBlockList {
    #[inline]
    fn deref_mut(&mut self) -> &mut [BlockRef] {
        self.as_mut_slice()
    }
}

impl<'a> IntoIterator for &'a SmallBlockList {
    type Item = &'a BlockRef;
    type IntoIter = std::slice::Iter<'a, BlockRef>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.as_slice().iter()
    }
}

impl<'a> IntoIterator for &'a mut SmallBlockList {
    type Item = &'a mut BlockRef;
    type IntoIter = std::slice::IterMut<'a, BlockRef>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.as_mut_slice().iter_mut()
    }
}

/// Owning iterator over a [`SmallBlockList`].
pub enum SmallBlockListIntoIter {
    /// Iterating over the inline 2-element array.
    Inline { data: [BlockRef; 2], idx: u8, len: u8 },
    /// Iterating over the heap-allocated overflow vector.
    Overflow(std::vec::IntoIter<BlockRef>),
}

impl Iterator for SmallBlockListIntoIter {
    type Item = BlockRef;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        match self {
            Self::Inline { data, idx, len } => {
                if *idx < *len {
                    let out = data[*idx as usize];
                    *idx += 1;
                    Some(out)
                } else {
                    None
                }
            }
            Self::Overflow(iter) => iter.next(),
        }
    }
}

impl IntoIterator for SmallBlockList {
    type Item = BlockRef;
    type IntoIter = SmallBlockListIntoIter;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        match self.overflow {
            Some(vec) => SmallBlockListIntoIter::Overflow(vec.into_iter()),
            None => SmallBlockListIntoIter::Inline { data: self.inline, idx: 0, len: self.len },
        }
    }
}

/// Basic block holding an index-based intrusive doubly-linked list of instructions.
#[derive(Debug, Clone)]
pub struct Block {
    pub head: Option<InstRef>,
    pub tail: Option<InstRef>,
    pub len: usize,
    pub imm_predecessors: SmallBlockList,
    pub imm_successors: SmallBlockList,
    pub ssa_reg_values: Box<[Value; NUM_REGS]>,
    pub ssa_pred_values: [Value; NUM_USER_PREDS],
    pub ssa_values: [Value; 5],
    pub is_ssa_sealed: bool,
    pub definition: u32,
    pub order: u32,
}

impl Default for Block {
    fn default() -> Self {
        Self::new()
    }
}

impl Block {
    #[must_use]
    pub fn new() -> Self {
        Self {
            head: None,
            tail: None,
            len: 0,
            imm_predecessors: SmallBlockList::new(),
            imm_successors: SmallBlockList::new(),
            ssa_reg_values: Box::new([Value::Void; NUM_REGS]),
            ssa_pred_values: [Value::Void; NUM_USER_PREDS],
            ssa_values: [Value::Void; 5],
            is_ssa_sealed: false,
            definition: 0,
            order: 0,
        }
    }

    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    #[must_use]
    pub const fn front(&self) -> Option<InstRef> {
        self.head
    }

    #[must_use]
    pub const fn back(&self) -> Option<InstRef> {
        self.tail
    }

    #[must_use]
    pub fn imm_predecessors(&self) -> &[BlockRef] {
        &self.imm_predecessors
    }

    #[must_use]
    pub fn imm_successors(&self) -> &[BlockRef] {
        &self.imm_successors
    }

    pub fn set_definition(&mut self, def: u32) {
        self.definition = def;
    }

    #[must_use]
    pub const fn definition(&self) -> u32 {
        self.definition
    }

    pub fn set_ssa_reg_value(&mut self, reg: Reg, value: Value) {
        self.ssa_reg_values[reg.index()] = value;
    }

    #[must_use]
    pub fn ssa_reg_value(&self, reg: Reg) -> Value {
        self.ssa_reg_values[reg.index()]
    }

    pub fn set_ssa_pred_value(&mut self, pred: Pred, value: Value) {
        self.ssa_pred_values[pred.index()] = value;
    }

    #[must_use]
    pub fn ssa_pred_value(&self, pred: Pred) -> Value {
        self.ssa_pred_values[pred.index()]
    }

    pub fn set_ssa_value(&mut self, variable: SsaVariable, value: Value) {
        self.ssa_values[variable as usize] = value;
    }

    #[must_use]
    pub fn ssa_value(&self, variable: SsaVariable) -> Value {
        self.ssa_values[variable as usize]
    }

    pub fn ssa_seal(&mut self) {
        self.is_ssa_sealed = true;
    }

    #[must_use]
    pub const fn is_ssa_sealed(&self) -> bool {
        self.is_ssa_sealed
    }

    pub fn set_order(&mut self, order: u32) {
        self.order = order;
    }

    #[must_use]
    pub const fn order(&self) -> u32 {
        self.order
    }
}

/// Safe arena owning all [`Inst`] and [`Block`] nodes for a [`crate::frontend::ir::Program`].
#[derive(Debug, Clone, Default)]
pub struct IrArena {
    pub insts: Vec<Inst>,
    pub blocks: Vec<Block>,
}

impl IrArena {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Allocates a new empty basic block and returns its [`BlockRef`].
    pub fn new_block(&mut self) -> BlockRef {
        let idx = self.blocks.len() as u32;
        self.blocks.push(Block::new());
        BlockRef(idx)
    }

    #[must_use]
    pub fn block(&self, b: BlockRef) -> &Block {
        &self.blocks[b.0 as usize]
    }

    #[must_use]
    pub fn block_mut(&mut self, b: BlockRef) -> &mut Block {
        &mut self.blocks[b.0 as usize]
    }

    #[must_use]
    pub fn inst(&self, i: InstRef) -> &Inst {
        &self.insts[i.0 as usize]
    }

    #[must_use]
    pub fn inst_mut(&mut self, i: InstRef) -> &mut Inst {
        &mut self.insts[i.0 as usize]
    }

    /// Adds a directed CFG edge `from -> to`.
    pub fn add_branch(&mut self, from: BlockRef, to: BlockRef) {
        if self.blocks[from.0 as usize].imm_successors.contains(&to) {
            throw_logic_error("Successor already inserted");
        }
        if self.blocks[to.0 as usize].imm_predecessors.contains(&from) {
            throw_logic_error("Predecessor already inserted");
        }
        self.blocks[from.0 as usize].imm_successors.push(to);
        self.blocks[to.0 as usize].imm_predecessors.push(from);
    }

    /// Appends a newly constructed instruction at the end of `block`.
    pub fn append_new_inst(
        &mut self,
        block: BlockRef,
        op: Opcode,
        args: &[Value],
        flags: u32,
    ) -> InstRef {
        self.prepend_new_inst(block, None, op, args, flags)
    }

    /// Inserts a newly constructed instruction before `before` (or at the end of `block` if `None`).
    pub fn prepend_new_inst(
        &mut self,
        block: BlockRef,
        before: Option<InstRef>,
        op: Opcode,
        args: &[Value],
        flags: u32,
    ) -> InstRef {
        let inst_ref = InstRef(self.insts.len() as u32);
        let inst = Inst::new(op, flags);
        let expected = inst.num_args();
        self.insts.push(inst);
        self.link_before(block, before, inst_ref);

        if expected != args.len() {
            throw_invalid_argument(format!(
                "Invalid number of arguments {} in {} (expected {})",
                args.len(),
                op,
                expected
            ));
        }
        for (index, &arg) in args.iter().enumerate() {
            self.set_arg(inst_ref, index, arg);
        }
        inst_ref
    }

    /// Inserts a copy of `base` (non-Phi) before `before` (or at end of `block` if `None`).
    pub fn prepend_cloned_inst(
        &mut self,
        block: BlockRef,
        before: Option<InstRef>,
        base: InstRef,
    ) -> InstRef {
        let (op, flags, num_args, args_copy) = {
            let b = self.inst(base);
            if b.op == Opcode::Phi {
                throw_not_implemented("Copying phi node");
            }
            (b.op, b.flags, b.num_args(), b.args)
        };
        self.prepend_new_inst(block, before, op, &args_copy[..num_args], flags)
    }

    /// Unlinks `inst` from `block`'s instruction list (does not clear its arguments unless called separately).
    pub fn erase_inst(&mut self, block: BlockRef, inst: InstRef) {
        self.unlink(block, inst);
    }

    /// Moves `inst` from its current block to `target_block` before `before` (or end if `None`).
    pub fn move_inst_before(
        &mut self,
        inst: InstRef,
        target_block: BlockRef,
        before: Option<InstRef>,
    ) {
        if let Some(old_block) = self.insts[inst.0 as usize].parent_block {
            self.unlink(old_block, inst);
        }
        self.link_before(target_block, before, inst);
    }

    fn link_before(&mut self, block: BlockRef, before: Option<InstRef>, inst: InstRef) {
        self.insts[inst.0 as usize].parent_block = Some(block);
        match before {
            Some(next_ref) => {
                let prev_ref = self.insts[next_ref.0 as usize].prev;
                self.insts[inst.0 as usize].prev = prev_ref;
                self.insts[inst.0 as usize].next = Some(next_ref);
                self.insts[next_ref.0 as usize].prev = Some(inst);
                match prev_ref {
                    Some(p) => self.insts[p.0 as usize].next = Some(inst),
                    None => self.blocks[block.0 as usize].head = Some(inst),
                }
            }
            None => {
                let tail = self.blocks[block.0 as usize].tail;
                self.insts[inst.0 as usize].prev = tail;
                self.insts[inst.0 as usize].next = None;
                match tail {
                    Some(t) => self.insts[t.0 as usize].next = Some(inst),
                    None => self.blocks[block.0 as usize].head = Some(inst),
                }
                self.blocks[block.0 as usize].tail = Some(inst);
            }
        }
        self.blocks[block.0 as usize].len += 1;
    }

    fn unlink(&mut self, block: BlockRef, inst: InstRef) {
        let prev = self.insts[inst.0 as usize].prev;
        let next = self.insts[inst.0 as usize].next;
        match prev {
            Some(p) => self.insts[p.0 as usize].next = next,
            None => self.blocks[block.0 as usize].head = next,
        }
        match next {
            Some(n) => self.insts[n.0 as usize].prev = prev,
            None => self.blocks[block.0 as usize].tail = prev,
        }
        self.insts[inst.0 as usize].prev = None;
        self.insts[inst.0 as usize].next = None;
        self.insts[inst.0 as usize].parent_block = None;
        self.blocks[block.0 as usize].len -= 1;
    }

    /// Sets argument `index` on `inst`, maintaining def-use counts and pseudo-op associations.
    pub fn set_arg(&mut self, inst: InstRef, index: usize, value: Value) {
        let (op, num_args, old_arg) = {
            let i = &self.insts[inst.0 as usize];
            let n = i.num_args();
            if index >= n {
                throw_invalid_argument(format!(
                    "Out of bounds argument index {index} in opcode {}",
                    i.op
                ));
            }
            (i.op, n, i.arg(index))
        };
        let _ = num_args;
        if !old_arg.is_immediate(self) {
            self.undo_use(inst, op, old_arg);
        }
        if !value.is_immediate(self) {
            self.add_use(inst, op, value);
        }
        if op == Opcode::Phi {
            let phi_val = self.phi_operand(value);
            self.insts[inst.0 as usize].phi_args[index].1 = phi_val;
        } else {
            self.insts[inst.0 as usize].args[index] = value;
        }
    }

    fn phi_operand(&self, value: Value) -> Value {
        if value.is_immediate(self) && !value.is_empty() { value.resolve(self) } else { value }
    }

    /// Appends a `(predecessor, value)` incoming edge to a `Phi` instruction.
    pub fn add_phi_operand(&mut self, phi: InstRef, predecessor: BlockRef, value: Value) {
        if !value.is_immediate(self) {
            self.add_use(phi, Opcode::Phi, value);
        }
        let op_val = self.phi_operand(value);
        self.insts[phi.0 as usize].phi_args.push((predecessor, op_val));
    }

    /// Sorts Phi arguments by ascending predecessor block order.
    pub fn order_phi_args(&mut self, phi: InstRef) {
        if self.insts[phi.0 as usize].op != Opcode::Phi {
            throw_logic_error(format!(
                "{} is not a Phi instruction",
                self.insts[phi.0 as usize].op
            ));
        }
        let orders: Vec<u32> = self.blocks.iter().map(|b| b.order).collect();
        self.insts[phi.0 as usize].phi_args.sort_by_key(|(blk, _)| orders[blk.0 as usize]);
    }

    /// Clears all arguments of `inst` and replaces its opcode with `Opcode::Void`.
    pub fn invalidate(&mut self, inst: InstRef) {
        self.clear_args(inst);
        self.replace_opcode(inst, Opcode::Void);
    }

    /// Clears all arguments of `inst`, decrementing use counts on referenced instructions.
    pub fn clear_args(&mut self, inst: InstRef) {
        let op = self.insts[inst.0 as usize].op;
        if op == Opcode::Phi {
            let pairs = std::mem::take(&mut self.insts[inst.0 as usize].phi_args);
            for (_, val) in pairs {
                if !val.is_immediate(self) {
                    self.undo_use(inst, op, val);
                }
            }
        } else {
            let args = self.insts[inst.0 as usize].args;
            for val in args {
                if !val.is_immediate(self) {
                    self.undo_use(inst, op, val);
                }
            }
            self.insts[inst.0 as usize].args = [Value::Void; 5];
        }
    }

    /// Replaces `inst` with `Identity(replacement)`, maintaining use counts.
    pub fn replace_uses_with(&mut self, inst: InstRef, replacement: Value) {
        self.invalidate(inst);
        self.replace_opcode(inst, Opcode::Identity);
        if !replacement.is_immediate(self) {
            self.add_use(inst, Opcode::Identity, replacement);
        }
        self.insts[inst.0 as usize].args[0] = replacement;
    }

    /// Replaces the opcode of `inst` (cannot transition into `Phi`).
    pub fn replace_opcode(&mut self, inst: InstRef, opcode: Opcode) {
        if opcode == Opcode::Phi {
            throw_logic_error("Cannot transition into Phi");
        }
        let i = &mut self.insts[inst.0 as usize];
        if i.op == Opcode::Phi {
            i.phi_args.clear();
            i.args = [Value::Void; 5];
        }
        i.op = opcode;
    }

    /// Returns true if all arguments of a non-Phi instruction resolve to immediates.
    #[must_use]
    pub fn are_all_args_immediates(&self, inst: InstRef) -> bool {
        let i = self.inst(inst);
        if i.op == Opcode::Phi {
            throw_logic_error("Testing for all arguments are immediates on phi instruction");
        }
        let n = i.num_args();
        (0..n).all(|idx| i.args[idx].is_immediate(self))
    }

    /// Returns the associated pseudo-operation of `opcode` attached to `inst`, if any.
    #[must_use]
    pub fn get_associated_pseudo_operation(
        &self,
        inst: InstRef,
        opcode: Opcode,
    ) -> Option<InstRef> {
        let assoc = self.inst(inst).associated_insts.as_deref()?;
        let found = match opcode {
            Opcode::GetZeroFromOp | Opcode::GetSparseFromOp | Opcode::GetInBoundsFromOp => {
                assoc.zero_or_sparse_or_in_bounds
            }
            Opcode::GetSignFromOp => assoc.sign_inst,
            Opcode::GetCarryFromOp => assoc.carry_inst,
            Opcode::GetOverflowFromOp => assoc.overflow_inst,
            _ => throw_invalid_argument(format!("{opcode} is not a pseudo-instruction")),
        };
        if let Some(p) = found
            && self.inst(p).op != opcode
        {
            throw_logic_error("Invalid pseudo-instruction");
        }
        found
    }

    fn add_use(&mut self, user: InstRef, user_op: Opcode, value: Value) {
        let target = value.inst();
        let t = &mut self.insts[target.0 as usize];
        t.use_count += 1;

        let slot = match user_op {
            Opcode::GetZeroFromOp | Opcode::GetSparseFromOp | Opcode::GetInBoundsFromOp => {
                let assoc =
                    t.associated_insts.get_or_insert_with(|| Box::new(AssociatedInsts::default()));
                &mut assoc.zero_or_sparse_or_in_bounds
            }
            Opcode::GetSignFromOp => {
                let assoc =
                    t.associated_insts.get_or_insert_with(|| Box::new(AssociatedInsts::default()));
                &mut assoc.sign_inst
            }
            Opcode::GetCarryFromOp => {
                let assoc =
                    t.associated_insts.get_or_insert_with(|| Box::new(AssociatedInsts::default()));
                &mut assoc.carry_inst
            }
            Opcode::GetOverflowFromOp => {
                let assoc =
                    t.associated_insts.get_or_insert_with(|| Box::new(AssociatedInsts::default()));
                &mut assoc.overflow_inst
            }
            _ => return,
        };
        if slot.is_some() {
            throw_logic_error("Only one of each type of pseudo-op allowed");
        }
        *slot = Some(user);
    }

    fn undo_use(&mut self, _user: InstRef, user_op: Opcode, value: Value) {
        let target = value.inst();
        self.insts[target.0 as usize].use_count -= 1;

        let expected = match user_op {
            Opcode::GetZeroFromOp
            | Opcode::GetSignFromOp
            | Opcode::GetCarryFromOp
            | Opcode::GetOverflowFromOp
            | Opcode::GetSparseFromOp
            | Opcode::GetInBoundsFromOp => user_op,
            _ => return,
        };
        let assoc = self.insts[target.0 as usize]
            .associated_insts
            .get_or_insert_with(|| Box::new(AssociatedInsts::default()));
        let existing = match expected {
            Opcode::GetZeroFromOp | Opcode::GetSparseFromOp | Opcode::GetInBoundsFromOp => {
                assoc.zero_or_sparse_or_in_bounds.take()
            }
            Opcode::GetSignFromOp => assoc.sign_inst.take(),
            Opcode::GetCarryFromOp => assoc.carry_inst.take(),
            Opcode::GetOverflowFromOp => assoc.overflow_inst.take(),
            _ => None,
        };
        match existing {
            Some(r) if self.insts[r.0 as usize].op == expected => {}
            _ => throw_logic_error("Undoing use of invalid pseudo-op"),
        }
    }

    /// Returns a forward zero-allocation iterator over instruction handles in `block`.
    #[must_use]
    pub fn block_iter(&self, block: BlockRef) -> BlockInstIter<'_> {
        BlockInstIter { arena: self, cur: self.blocks[block.0 as usize].head }
    }

    /// Returns a reverse zero-allocation iterator over instruction handles in `block`.
    #[must_use]
    pub fn block_iter_rev(&self, block: BlockRef) -> BlockInstRevIter<'_> {
        BlockInstRevIter { arena: self, cur: self.blocks[block.0 as usize].tail }
    }

    /// Collects all current instruction handles in `block` in forward order.
    #[must_use]
    pub fn block_insts(&self, block: BlockRef) -> Vec<InstRef> {
        let mut out = Vec::with_capacity(self.blocks[block.0 as usize].len);
        out.extend(self.block_iter(block));
        out
    }

    /// Collects all current instruction handles in `block` in reverse order.
    #[must_use]
    pub fn block_insts_rev(&self, block: BlockRef) -> Vec<InstRef> {
        let mut out = Vec::with_capacity(self.blocks[block.0 as usize].len);
        out.extend(self.block_iter_rev(block));
        out
    }
}

/// Forward iterator over instructions in a [`Block`].
pub struct BlockInstIter<'a> {
    arena: &'a IrArena,
    cur: Option<InstRef>,
}

impl Iterator for BlockInstIter<'_> {
    type Item = InstRef;
    fn next(&mut self) -> Option<Self::Item> {
        let r = self.cur?;
        self.cur = self.arena.insts[r.0 as usize].next;
        Some(r)
    }
}

/// Reverse iterator over instructions in a [`Block`].
pub struct BlockInstRevIter<'a> {
    arena: &'a IrArena,
    cur: Option<InstRef>,
}

impl Iterator for BlockInstRevIter<'_> {
    type Item = InstRef;
    fn next(&mut self) -> Option<Self::Item> {
        let r = self.cur?;
        self.cur = self.arena.insts[r.0 as usize].prev;
        Some(r)
    }
}

fn block_to_index(block_to_index: &HashMap<BlockRef, usize>, block: BlockRef) -> String {
    if let Some(&idx) = block_to_index.get(&block) {
        format!("{{Block ${idx}}}")
    } else {
        format!("$<unknown block {}>", block.0)
    }
}

fn inst_index(
    inst_to_index: &mut HashMap<InstRef, usize>,
    next_idx: &mut usize,
    inst: InstRef,
) -> usize {
    *inst_to_index.entry(inst).or_insert_with(|| {
        *next_idx += 1;
        *next_idx
    })
}

fn arg_to_string(
    arena: &IrArena,
    inst_to_index: &mut HashMap<InstRef, usize>,
    next_idx: &mut usize,
    arg: Value,
) -> String {
    if arg.is_empty() {
        return "<null>".to_owned();
    }
    if !arg.is_immediate(arena) || arg.is_identity(arena) {
        return format!("%{}", inst_index(inst_to_index, next_idx, arg.inst()));
    }
    match arg {
        Value::U1(v) => format!("#{}", if v { "true" } else { "false" }),
        Value::U8(v) => format!("#{v}"),
        Value::U16(v) => format!("#{v}"),
        Value::U32(v) => format!("#{v}"),
        Value::U64(v) => format!("#{v}"),
        Value::F32(v) => format!("#{v}"),
        Value::F64(v) => format!("#{v}"),
        Value::Reg(r) => format!("{r}"),
        Value::Pred(p) => format!("{p}"),
        Value::Attribute(a) => format!("{a}"),
        Value::Patch(p) => format!("{p}"),
        _ => "<unknown immediate type>".to_owned(),
    }
}

/// Formats a single basic block for debugging.
#[must_use]
pub fn dump_block(arena: &IrArena, block: BlockRef) -> String {
    let mut inst_to_index = HashMap::new();
    let block_to_index = HashMap::new();
    let mut inst_idx = 0usize;
    dump_block_with_maps(arena, block, &block_to_index, &mut inst_to_index, &mut inst_idx)
}

/// Formats a basic block using shared block/instruction numbering maps.
#[must_use]
pub fn dump_block_with_maps(
    arena: &IrArena,
    block: BlockRef,
    block_map: &HashMap<BlockRef, usize>,
    inst_to_index: &mut HashMap<InstRef, usize>,
    next_inst_index: &mut usize,
) -> String {
    let mut ret = String::from("Block");
    if let Some(&idx) = block_map.get(&block) {
        let _ = write!(ret, " ${idx}");
    }
    ret.push('\n');
    for inst_ref in arena.block_iter(block) {
        let inst = arena.inst(inst_ref);
        let op = inst.op;
        let _ = write!(ret, "[{:08}] ", inst_ref.0);
        if type_of(op) != Type::VOID {
            let num = inst_index(inst_to_index, next_inst_index, inst_ref);
            let _ = write!(ret, "%{num:<5} = {op}");
        } else {
            let _ = write!(ret, "         {op}");
        }
        let arg_count = inst.num_args();
        for arg_idx in 0..arg_count {
            let arg = inst.arg(arg_idx);
            let arg_str = arg_to_string(arena, inst_to_index, next_inst_index, arg);
            ret.push_str(if arg_idx != 0 { ", " } else { " " });
            if op == Opcode::Phi {
                let _ = write!(
                    ret,
                    "[ {arg_str}, {} ]",
                    block_to_index(block_map, inst.phi_block(arg_idx))
                );
            } else {
                ret.push_str(&arg_str);
            }
            if op != Opcode::Phi {
                let actual_type = arg.ty(arena);
                let expected_type = arg_type_of(op, arg_idx);
                if !are_types_compatible(actual_type, expected_type) {
                    let _ = write!(ret, "<type error: {actual_type} != {expected_type}>");
                }
            }
        }
        if type_of(op) != Type::VOID {
            let _ = writeln!(ret, " (uses: {})", inst.use_count);
        } else {
            ret.push('\n');
        }
    }
    ret
}
