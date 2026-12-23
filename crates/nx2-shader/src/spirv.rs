//! The intermediate form as SPIR-V 1.3.
//!
//! A value that another block uses goes through a variable of the function, and so does a phi. Structured control flow
//! does not keep which block dominates which, and every driver turns variables into values again.

use crate::eval::edge;
use crate::ir::{End, Function, Input, Op, Program, Rounding, Value};
use crate::pointers::Pointer;
use crate::structure::{Node, Target, following, structure};
use crate::{ComputeSizes, Error, HostProfile, Resource, Translation};
use std::collections::{BTreeMap, BTreeSet, HashMap};

/// The numbers of SPIR-V's instructions and constants that are used here, with the specification's names.
#[expect(non_upper_case_globals, reason = "the specification's names")]
mod op {
    pub const Extension: u16 = 10;
    pub const ExtInstImport: u16 = 11;
    pub const ExtInst: u16 = 12;
    pub const MemoryModel: u16 = 14;
    pub const EntryPoint: u16 = 15;
    pub const ExecutionMode: u16 = 16;
    pub const Capability: u16 = 17;
    pub const TypeVoid: u16 = 19;
    pub const TypeBool: u16 = 20;
    pub const TypeInt: u16 = 21;
    pub const TypeFloat: u16 = 22;
    pub const TypeVector: u16 = 23;
    pub const TypeArray: u16 = 28;
    pub const TypeRuntimeArray: u16 = 29;
    pub const TypeStruct: u16 = 30;
    pub const TypePointer: u16 = 32;
    pub const TypeFunction: u16 = 33;
    pub const ConstantTrue: u16 = 41;
    pub const ConstantFalse: u16 = 42;
    pub const Constant: u16 = 43;
    pub const Function: u16 = 54;
    pub const FunctionEnd: u16 = 56;
    pub const Variable: u16 = 59;
    pub const Load: u16 = 61;
    pub const Store: u16 = 62;
    pub const AccessChain: u16 = 65;
    pub const Decorate: u16 = 71;
    pub const MemberDecorate: u16 = 72;
    pub const CompositeExtract: u16 = 81;
    pub const ConvertFToU: u16 = 109;
    pub const ConvertFToS: u16 = 110;
    pub const ConvertSToF: u16 = 111;
    pub const ConvertUToF: u16 = 112;
    pub const Bitcast: u16 = 124;
    pub const IAdd: u16 = 128;
    pub const FAdd: u16 = 129;
    pub const ISub: u16 = 130;
    pub const FSub: u16 = 131;
    pub const IMul: u16 = 132;
    pub const FMul: u16 = 133;
    pub const FDiv: u16 = 136;
    pub const UMulExtended: u16 = 151;
    pub const SMulExtended: u16 = 152;
    pub const IsNan: u16 = 156;
    pub const LogicalNotEqual: u16 = 165;
    pub const LogicalOr: u16 = 166;
    pub const LogicalAnd: u16 = 167;
    pub const LogicalNot: u16 = 168;
    pub const Select: u16 = 169;
    pub const IEqual: u16 = 170;
    pub const ULessThan: u16 = 176;
    pub const SLessThan: u16 = 177;
    pub const FOrdEqual: u16 = 180;
    pub const FOrdLessThan: u16 = 184;
    pub const FOrdLessThanEqual: u16 = 188;
    pub const ShiftRightLogical: u16 = 194;
    pub const ShiftRightArithmetic: u16 = 195;
    pub const ShiftLeftLogical: u16 = 196;
    pub const BitwiseOr: u16 = 197;
    pub const BitwiseXor: u16 = 198;
    pub const BitwiseAnd: u16 = 199;
    pub const Not: u16 = 200;
    pub const BitReverse: u16 = 204;
    pub const BitCount: u16 = 205;
    pub const AtomicAnd: u16 = 240;
    pub const AtomicOr: u16 = 241;
    pub const Phi: u16 = 245;
    pub const LoopMerge: u16 = 246;
    pub const SelectionMerge: u16 = 247;
    pub const Label: u16 = 248;
    pub const Branch: u16 = 249;
    pub const BranchConditional: u16 = 250;
    pub const Switch: u16 = 251;
    pub const Return: u16 = 253;
    pub const Unreachable: u16 = 255;
}

/// Storage classes.
const INPUT: u32 = 1;
const UNIFORM: u32 = 2;
const FUNCTION: u32 = 7;
const STORAGE: u32 = 12;

type Id = u32;

fn put(section: &mut Vec<u32>, code: u16, words: &[u32]) {
    section.push(((words.len() as u32 + 1) << 16) | u32::from(code));
    section.extend_from_slice(words);
}

/// A string's words: its bytes, a zero, and zeros up to a whole word.
fn text(text: &str) -> Vec<u32> {
    let mut bytes = text.as_bytes().to_vec();
    bytes.resize((bytes.len() / 4 + 1) * 4, 0);
    bytes.as_chunks().0.iter().map(|&word| u32::from_le_bytes(word)).collect()
}

/// A construct that a branch can leave.
struct Construct {
    /// Where its end leads.
    follow: Vec<Target>,
    merge: Id,
    /// What passes through on its way further out.
    pending: BTreeSet<Target>,
    left: bool,
}

struct Writer<'a> {
    program: &'a Program,
    pointers: &'a BTreeMap<Value, Pointer>,
    host: &'a HostProfile,
    next: Id,
    head: Vec<u32>,
    modes: Vec<u32>,
    decorations: Vec<u32>,
    globals: Vec<u32>,
    code: Vec<u32>,
    /// Types and constants by their words.
    shared: HashMap<(u16, Vec<u32>), Id>,
    extended: Id,
    main: Id,
    inputs: BTreeMap<u32, Id>,
    resources: Vec<Resource>,
    banks: BTreeMap<u8, Id>,
    buffers: BTreeMap<Pointer, Id>,
    /// Where values are that other blocks use.
    variables: BTreeMap<Value, Id>,
    /// What the block that is written has so far.
    here: HashMap<Value, Id>,
    label: Id,
    constructs: Vec<Construct>,
    /// The number of the jump that is on its way out of several constructs. 0 is none.
    leaving: Id,
    /// Flush denormals with integer instructions, as the module's mode does not do it.
    flush_by_hand: bool,
}

/// Writes a compute program.
pub fn write(
    program: &Program,
    pointers: &BTreeMap<Value, Pointer>,
    sizes: ComputeSizes,
    host: &HostProfile,
) -> Result<Translation, Error> {
    let writer = Writer {
        program,
        pointers,
        host,
        next: 1,
        head: Vec::new(),
        modes: Vec::new(),
        decorations: Vec::new(),
        globals: Vec::new(),
        code: Vec::new(),
        shared: HashMap::new(),
        extended: 0,
        main: 0,
        inputs: BTreeMap::new(),
        resources: Vec::new(),
        banks: BTreeMap::new(),
        buffers: BTreeMap::new(),
        variables: BTreeMap::new(),
        here: HashMap::new(),
        label: 0,
        constructs: Vec::new(),
        leaving: 0,
        flush_by_hand: false,
    };
    writer.module(sizes)
}

impl Writer<'_> {
    fn id(&mut self) -> Id {
        self.next += 1;
        self.next - 1
    }

    fn global(&mut self, code: u16, words: &[u32]) -> Id {
        if let Some(&id) = self.shared.get(&(code, words.to_vec())) {
            return id;
        }
        let id = self.id();
        let mut all = vec![id];
        all.extend_from_slice(words);
        if matches!(code, op::Constant | op::ConstantTrue | op::ConstantFalse) {
            // A constant's type stands before its number.
            all.swap(0, 1);
        }
        put(&mut self.globals, code, &all);
        self.shared.insert((code, words.to_vec()), id);
        id
    }

    fn int(&mut self) -> Id {
        self.global(op::TypeInt, &[32, 0])
    }
    fn float(&mut self) -> Id {
        self.global(op::TypeFloat, &[32])
    }
    fn truth(&mut self) -> Id {
        self.global(op::TypeBool, &[])
    }
    fn number(&mut self, value: u32) -> Id {
        let int = self.int();
        self.global(op::Constant, &[int, value])
    }
    fn pointer(&mut self, class: u32, to: Id) -> Id {
        self.global(op::TypePointer, &[class, to])
    }

    /// An instruction with a result.
    fn emit(&mut self, code: u16, kind: Id, words: &[u32]) -> Id {
        let id = self.id();
        let mut all = vec![kind, id];
        all.extend_from_slice(words);
        put(&mut self.code, code, &all);
        id
    }
    fn plain(&mut self, code: u16, words: &[u32]) {
        put(&mut self.code, code, words);
    }
    fn on_ints(&mut self, code: u16, words: &[u32]) -> Id {
        let int = self.int();
        self.emit(code, int, words)
    }
    fn on_truths(&mut self, code: u16, words: &[u32]) -> Id {
        let truth = self.truth();
        self.emit(code, truth, words)
    }
    fn library(&mut self, kind: Id, function: u32, words: &[u32]) -> Id {
        let mut all = vec![self.extended, function];
        all.extend_from_slice(words);
        self.emit(op::ExtInst, kind, &all)
    }
    fn start(&mut self, label: Id) {
        put(&mut self.code, op::Label, &[label]);
        self.label = label;
    }
    fn branch(&mut self, to: Id) {
        self.plain(op::Branch, &[to]);
    }

    fn module(mut self, sizes: ComputeSizes) -> Result<Translation, Error> {
        self.extended = self.id();
        self.main = self.id();
        let flushes: BTreeSet<bool> = self
            .program
            .blocks
            .iter()
            .flat_map(|block| &block.instructions)
            .filter_map(|&value| self.program.op(value).flushes())
            .collect();
        self.declare(&flushes, sizes);

        let void = self.global(op::TypeVoid, &[]);
        let kind = self.global(op::TypeFunction, &[void]);
        let main = self.main;
        self.plain(op::Function, &[void, main, 0, kind]);
        let entry = self.id();
        self.start(entry);
        self.declare_variables();

        let mut unstructured_blocks = 0;
        if let Some(nodes) = structure(self.program) {
            if self.nodes(&nodes, &[])? {
                return Err(Error::Other("a way through the program has no end".into()));
            }
        } else {
            unstructured_blocks = self.program.blocks.len() as u32;
            self.dispatch()?;
        }
        self.plain(op::FunctionEnd, &[]);

        let mut entry = vec![5, self.main];
        entry.extend(text("main"));
        entry.extend(self.inputs.values());
        put(&mut self.head, op::EntryPoint, &entry);
        let mut spirv = vec![0x0723_0203, 0x0001_0300, 0, self.next, 0];
        for section in [&self.head, &self.modes, &self.decorations, &self.globals, &self.code] {
            spirv.extend_from_slice(section);
        }
        Ok(Translation {
            spirv,
            resources: self.resources,
            unstructured_blocks,
            ..Translation::default()
        })
    }

    /// Capabilities and modes. The mode for denormals follows what the instructions say. Where they do not agree, or the
    /// host has no such mode, flushing is done by hand.
    fn declare(&mut self, flushes: &BTreeSet<bool>, sizes: ComputeSizes) {
        let mut capabilities = vec![1];
        let mut modes: Vec<Vec<u32>> = Vec::new();
        let only_flushes = flushes.contains(&true) && !flushes.contains(&false);
        if only_flushes && self.host.denormals_flushed {
            capabilities.push(4465);
            modes.push(vec![4460, 32]);
        } else {
            self.flush_by_hand = flushes.contains(&true);
            if !flushes.is_empty() && self.host.denormals_kept {
                capabilities.push(4464);
                modes.push(vec![4459, 32]);
            }
        }
        if !flushes.is_empty() && self.host.special_floats_kept {
            capabilities.push(4466);
            modes.push(vec![4461, 32]);
        }
        for &capability in &capabilities {
            put(&mut self.head, op::Capability, &[capability]);
        }
        if !modes.is_empty() {
            put(&mut self.head, op::Extension, &text("SPV_KHR_float_controls"));
        }
        let mut import = vec![self.extended];
        import.extend(text("GLSL.std.450"));
        put(&mut self.head, op::ExtInstImport, &import);
        put(&mut self.head, op::MemoryModel, &[0, 1]);
        let [x, y, z] = sizes.workgroup.map(|size| size.max(1));
        modes.push(vec![17, x, y, z]);
        for mode in modes {
            let mut words = vec![self.main];
            words.extend(mode);
            put(&mut self.modes, op::ExecutionMode, &words);
        }
    }

    fn declare_variables(&mut self) {
        let program = self.program;
        let mut home = vec![usize::MAX; program.instructions.len()];
        for (at, block) in program.blocks.iter().enumerate() {
            for &value in &block.instructions {
                home[value.index()] = at;
            }
        }
        let mut shared = BTreeSet::new();
        for (at, block) in program.blocks.iter().enumerate() {
            for &value in &block.instructions {
                if matches!(program.op(value), Op::Phi { .. }) {
                    shared.insert(value);
                    for (&argument, &from) in program.arguments(value).iter().zip(&block.from) {
                        if home[argument.index()] != from {
                            shared.insert(argument);
                        }
                    }
                } else {
                    let elsewhere = |v: &&Value| home[v.index()] != at;
                    shared.extend(program.arguments(value).iter().filter(elsewhere));
                }
            }
            if let End::Branch(condition, ..) = block.end
                && home[condition.index()] != at
            {
                shared.insert(condition);
            }
        }
        shared.retain(|&value| !matches!(program.op(value), Op::Const(_) | Op::Bool(_)));
        let (int, truth) = (self.int(), self.truth());
        for value in shared {
            let kind = if program.op(value).is_truth() { truth } else { int };
            let kind = self.pointer(FUNCTION, kind);
            let variable = self.emit(op::Variable, kind, &[FUNCTION]);
            self.variables.insert(value, variable);
        }
        let kind = self.pointer(FUNCTION, int);
        self.leaving = self.emit(op::Variable, kind, &[FUNCTION]);
        let (leaving, zero) = (self.leaving, self.number(0));
        self.plain(op::Store, &[leaving, zero]);
    }

    fn value(&mut self, value: Value) -> Id {
        match self.program.op(value) {
            Op::Const(number) => return self.number(number),
            Op::Bool(truth) => {
                let code = if truth { op::ConstantTrue } else { op::ConstantFalse };
                let kind = self.truth();
                return self.global(code, &[kind]);
            }
            _ => {}
        }
        if let Some(&id) = self.here.get(&value) {
            return id;
        }
        let kind = if self.program.op(value).is_truth() { self.truth() } else { self.int() };
        let variable = self.variables[&value];
        let id = self.emit(op::Load, kind, &[variable]);
        self.here.insert(value, id);
        id
    }

    // Control flow. Each of these says whether the block that is open at its end can be reached.

    fn nodes(&mut self, nodes: &[Node], follow: &[Target]) -> Result<bool, Error> {
        for (at, node) in nodes.iter().enumerate() {
            let last = at + 1 == nodes.len();
            let open = match node {
                Node::Code(block) => {
                    self.block(*block)?;
                    true
                }
                Node::Edge(from, to) => {
                    self.edge(*from, *to);
                    true
                }
                Node::Exit => {
                    self.plain(op::Return, &[]);
                    false
                }
                Node::Jump(target) => {
                    let falls = last && follow.contains(target);
                    if !falls {
                        self.jump(*target)?;
                    }
                    falls
                }
                Node::If(block, yes, no) => {
                    let End::Branch(condition, ..) = self.program.blocks[*block].end else {
                        unreachable!("only a branch has two ways");
                    };
                    let follow = following(follow, last, None);
                    let condition = self.value(condition);
                    let [then, other, merge] = [self.id(), self.id(), self.id()];
                    self.plain(op::SelectionMerge, &[merge, 0]);
                    self.plain(op::BranchConditional, &[condition, then, other]);
                    let kept = self.here.clone();
                    let mut open = false;
                    for (label, nodes) in [(then, yes), (other, no)] {
                        self.start(label);
                        self.here.clone_from(&kept);
                        if self.nodes(nodes, &follow)? {
                            self.branch(merge);
                            open = true;
                        }
                    }
                    self.here.clear();
                    self.merge(merge, open)
                }
                Node::Before { block, body, leaves } => {
                    let follow = following(follow, last, Some(Target::Behind(*block)));
                    if *leaves {
                        self.can_leave(body, &follow)?
                    } else {
                        self.nodes(body, &follow)?
                    }
                }
                Node::Loop { block, body, turns } => {
                    let follow = following(follow, last, None);
                    let [head, inside, again, merge] = [self.id(), self.id(), self.id(), self.id()];
                    self.branch(head);
                    self.start(head);
                    self.here.clear();
                    self.plain(op::LoopMerge, &[merge, again, 0]);
                    self.branch(inside);
                    self.start(inside);
                    self.enter(&follow, merge);
                    // Only the body's end goes to `again`. Mesa 25.0's compiler for Intel merges an exit at that end into
                    // the loop's last instruction, and then a way back from elsewhere ends the loop.
                    let back = [Target::Again(*block)];
                    let open = if *turns {
                        self.can_leave(body, &back)?
                    } else {
                        self.nodes(body, &back)?
                    };
                    if open {
                        self.branch(again);
                    }
                    self.start(again);
                    self.branch(head);
                    self.leave(false)?
                }
            };
            if !open {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// Nodes in a switch with one way, which can be left from inside of other constructs.
    fn can_leave(&mut self, nodes: &[Node], follow: &[Target]) -> Result<bool, Error> {
        let (merge, only, zero) = (self.id(), self.id(), self.number(0));
        self.enter(follow, merge);
        self.plain(op::SelectionMerge, &[merge, 0]);
        self.plain(op::Switch, &[zero, only]);
        self.start(only);
        let open = self.nodes(nodes, follow)?;
        if open {
            self.branch(merge);
        }
        self.leave(open)
    }

    fn merge(&mut self, label: Id, open: bool) -> bool {
        self.start(label);
        if !open {
            self.plain(op::Unreachable, &[]);
        }
        open
    }

    fn enter(&mut self, follow: &[Target], merge: Id) {
        let (follow, pending) = (follow.to_vec(), BTreeSet::new());
        self.constructs.push(Construct { follow, merge, pending, left: false });
    }

    /// Ends the innermost construct, and sends on what only passes through.
    fn leave(&mut self, open: bool) -> Result<bool, Error> {
        let construct = self.constructs.pop().expect("one was entered");
        self.here.clear();
        if !self.merge(construct.merge, open || construct.left || !construct.pending.is_empty()) {
            return Ok(false);
        }
        for target in construct.pending {
            let (int, truth, leaving) = (self.int(), self.truth(), self.leaving);
            let code = self.jump_number(target);
            let number = self.emit(op::Load, int, &[leaving]);
            let is_it = self.emit(op::IEqual, truth, &[number, code]);
            let (then, merge) = (self.id(), self.id());
            self.plain(op::SelectionMerge, &[merge, 0]);
            self.plain(op::BranchConditional, &[is_it, then, merge]);
            self.start(then);
            let zero = self.number(0);
            self.plain(op::Store, &[leaving, zero]);
            self.jump(target)?;
            self.start(merge);
        }
        if open || construct.left {
            return Ok(true);
        }
        self.plain(op::Unreachable, &[]);
        Ok(false)
    }

    fn jump_number(&mut self, target: Target) -> Id {
        self.number(match target {
            Target::Behind(block) => 2 * block as u32 + 1,
            Target::Again(block) => 2 * block as u32 + 2,
        })
    }

    fn jump(&mut self, target: Target) -> Result<(), Error> {
        let error = || Error::Other(format!("a jump to {target:?} is in no construct"));
        let construct = self.constructs.last_mut().ok_or_else(error)?;
        let merge = construct.merge;
        if construct.follow.contains(&target) {
            construct.left = true;
        } else {
            construct.pending.insert(target);
            let (leaving, code) = (self.leaving, self.jump_number(target));
            self.plain(op::Store, &[leaving, code]);
        }
        self.branch(merge);
        Ok(())
    }

    fn edge(&mut self, from: usize, to: usize) {
        let copies: Vec<(Value, Value)> = edge(self.program, from, to).collect();
        let copies: Vec<(Id, Id)> = copies
            .into_iter()
            .map(|(phi, argument)| (self.variables[&phi], self.value(argument)))
            .collect();
        for (variable, value) in copies {
            self.plain(op::Store, &[variable, value]);
        }
    }

    /// Every block as a case of a switch in a loop, for control flow without structure.
    fn dispatch(&mut self) -> Result<(), Error> {
        let int = self.int();
        let [head, inside, bad, chosen, again, merge] = [(); 6].map(|()| self.id());
        let labels: Vec<Id> = self.program.blocks.iter().map(|_| self.id()).collect();
        self.branch(head);
        self.start(head);
        self.plain(op::LoopMerge, &[merge, again, 0]);
        self.branch(inside);
        self.start(inside);
        let next = self.leaving;
        let number = self.emit(op::Load, int, &[next]);
        self.plain(op::SelectionMerge, &[chosen, 0]);
        let mut words = vec![number, bad];
        for (at, &label) in labels.iter().enumerate() {
            words.extend([at as u32, label]);
        }
        self.plain(op::Switch, &words);
        self.start(bad);
        self.plain(op::Unreachable, &[]);
        for (at, &label) in labels.iter().enumerate() {
            self.start(label);
            self.here.clear();
            self.block(at)?;
            match self.program.blocks[at].end {
                End::Exit => {
                    self.plain(op::Return, &[]);
                    continue;
                }
                End::Jump(to) => self.go(at, to),
                End::Branch(condition, yes, no) => {
                    let condition = self.value(condition);
                    let [then, other, merge] = [(); 3].map(|()| self.id());
                    self.plain(op::SelectionMerge, &[merge, 0]);
                    self.plain(op::BranchConditional, &[condition, then, other]);
                    let kept = self.here.clone();
                    for (label, to) in [(then, yes), (other, no)] {
                        self.start(label);
                        self.here.clone_from(&kept);
                        self.go(at, to);
                        self.branch(merge);
                    }
                    self.start(merge);
                }
            }
            self.branch(chosen);
        }
        self.start(chosen);
        self.branch(again);
        self.start(again);
        self.branch(head);
        self.start(merge);
        self.plain(op::Unreachable, &[]);
        Ok(())
    }

    fn go(&mut self, from: usize, to: usize) {
        self.edge(from, to);
        let (next, number) = (self.leaving, self.number(to as u32));
        self.plain(op::Store, &[next, number]);
    }

    // Instructions.

    fn block(&mut self, at: usize) -> Result<(), Error> {
        self.here.clear();
        let program = self.program;
        for &value in &program.blocks[at].instructions {
            if matches!(program.op(value), Op::Phi { .. } | Op::Const(_) | Op::Bool(_)) {
                continue;
            }
            let id = self.instruction(value);
            if matches!(program.op(value), Op::Store { .. }) {
                continue;
            }
            self.here.insert(value, id);
            if let Some(&variable) = self.variables.get(&value) {
                self.plain(op::Store, &[variable, id]);
            }
        }
        Ok(())
    }

    /// A denormal as a zero with its sign.
    fn flushed(&mut self, bits: Id) -> Id {
        let (exponent, sign, zero) =
            (self.number(0x7f80_0000), self.number(0x8000_0000), self.number(0));
        let exponent = self.on_ints(op::BitwiseAnd, &[bits, exponent]);
        let small = self.on_truths(op::IEqual, &[exponent, zero]);
        let sign = self.on_ints(op::BitwiseAnd, &[bits, sign]);
        self.on_ints(op::Select, &[small, sign, bits])
    }

    /// The operation's sources as floats.
    fn floats(&mut self, value: Value) -> Vec<Id> {
        let flush = self.flush_by_hand && self.program.op(value).flushes() == Some(true);
        let float = self.float();
        let mut ids = Vec::new();
        for &argument in self.program.arguments(value) {
            let mut bits = self.value(argument);
            if flush {
                bits = self.flushed(bits);
            }
            ids.push(self.emit(op::Bitcast, float, &[bits]));
        }
        ids
    }

    /// A float result as bits.
    fn bits(&mut self, value: Value, float: Id) -> Id {
        let bits = self.on_ints(op::Bitcast, &[float]);
        let flush = self.flush_by_hand && self.program.op(value).flushes() == Some(true);
        if flush { self.flushed(bits) } else { bits }
    }

    fn exact(&mut self, id: Id) -> Id {
        put(&mut self.decorations, op::Decorate, &[id, 42]);
        id
    }

    /// A shift that is right for every amount.
    fn shifted(&mut self, code: u16, arguments: &[Id], by: Value) -> Id {
        let known = match self.program.op(by) {
            Op::Const(by) => Some(by),
            _ => None,
        };
        if known.is_some_and(|by| by < 32) {
            return self.on_ints(code, arguments);
        }
        if code == op::ShiftRightArithmetic {
            let (int, last) = (self.int(), self.number(31));
            let by = self.library(int, 38, &[arguments[1], last]);
            return self.on_ints(code, &[arguments[0], by]);
        }
        let (word, last, zero) = (self.number(32), self.number(31), self.number(0));
        let by = self.on_ints(op::BitwiseAnd, &[arguments[1], last]);
        let value = self.on_ints(code, &[arguments[0], by]);
        let fits = self.on_truths(op::ULessThan, &[arguments[1], word]);
        self.on_ints(op::Select, &[fits, value, zero])
    }

    fn instruction(&mut self, value: Value) -> Id {
        let program = self.program;
        let what = program.op(value);
        let float = self.float();
        if what.flushes().is_some() || what == Op::NotANumber {
            let x = self.floats(value);
            let truth = self.truth();
            let result = match what {
                Op::FloatEqual { .. } => return self.emit(op::FOrdEqual, truth, &x),
                Op::FloatLess { .. } => return self.emit(op::FOrdLessThan, truth, &x),
                Op::FloatLessEqual { .. } => return self.emit(op::FOrdLessThanEqual, truth, &x),
                Op::NotANumber => return self.emit(op::IsNan, truth, &x),
                Op::FloatAdd { .. } => {
                    let id = self.emit(op::FAdd, float, &x);
                    self.exact(id)
                }
                Op::FloatMul { .. } => {
                    let id = self.emit(op::FMul, float, &x);
                    self.exact(id)
                }
                Op::FloatFused { .. } => {
                    let id = self.library(float, 50, &x);
                    self.exact(id)
                }
                Op::FloatMin { .. } => self.library(float, 79, &x),
                Op::FloatMax { .. } => self.library(float, 80, &x),
                Op::FloatRound { to, .. } => {
                    let function = match to {
                        Rounding::Even => 2,
                        Rounding::Zero => 3,
                        Rounding::Down => 8,
                        Rounding::Up => 9,
                    };
                    self.library(float, function, &x)
                }
                Op::FloatFunction { function, .. } => self.function(function, x[0]),
                _ => unreachable!("{what:?} is no float operation"),
            };
            return self.bits(value, result);
        }
        let x: Vec<Id> = program.arguments(value).iter().map(|&value| self.value(value)).collect();
        match what {
            Op::Add => self.on_ints(op::IAdd, &x),
            Op::Sub => self.on_ints(op::ISub, &x),
            Op::Mul => self.on_ints(op::IMul, &x),
            Op::MulHigh { signed } => {
                let int = self.int();
                let both = self.global(op::TypeStruct, &[int, int]);
                let code = if signed { op::SMulExtended } else { op::UMulExtended };
                let both = self.emit(code, both, &x);
                self.on_ints(op::CompositeExtract, &[both, 1])
            }
            Op::And => self.on_ints(op::BitwiseAnd, &x),
            Op::Or => self.on_ints(op::BitwiseOr, &x),
            Op::Xor => self.on_ints(op::BitwiseXor, &x),
            Op::Not => self.on_ints(op::Not, &x),
            Op::ShiftLeft => self.shifted(op::ShiftLeftLogical, &x, program.arguments(value)[1]),
            Op::ShiftRight { signed } => {
                let code = if signed { op::ShiftRightArithmetic } else { op::ShiftRightLogical };
                self.shifted(code, &x, program.arguments(value)[1])
            }
            Op::Min { signed } | Op::Max { signed } => {
                let least = matches!(what, Op::Min { .. });
                let function = match (least, signed) {
                    (true, false) => 38,
                    (true, true) => 39,
                    (false, false) => 41,
                    (false, true) => 42,
                };
                let int = self.int();
                self.library(int, function, &x)
            }
            Op::CountOnes => self.on_ints(op::BitCount, &x),
            Op::Reverse => self.on_ints(op::BitReverse, &x),
            Op::HighestBit { signed } => {
                let int = self.int();
                self.library(int, if signed { 74 } else { 75 }, &x)
            }
            Op::Equal => self.on_truths(op::IEqual, &x),
            Op::Less { signed: false } => self.on_truths(op::ULessThan, &x),
            Op::Less { signed: true } => self.on_truths(op::SLessThan, &x),
            Op::Both => self.on_truths(op::LogicalAnd, &x),
            Op::Either => self.on_truths(op::LogicalOr, &x),
            Op::Differ => self.on_truths(op::LogicalNotEqual, &x),
            Op::Invert => self.on_truths(op::LogicalNot, &x),
            Op::Select => self.on_ints(op::Select, &x),
            Op::SelectBool => self.on_truths(op::Select, &x),
            Op::ToFloat { signed } => {
                let code = if signed { op::ConvertSToF } else { op::ConvertUToF };
                let id = self.emit(code, float, &x);
                self.on_ints(op::Bitcast, &[id])
            }
            Op::ToInteger { signed } => self.as_integer(signed, x[0]),
            Op::Input(input) => {
                let (built_in, axis) = match input {
                    Input::Local(axis) => (27, axis),
                    Input::Group(axis) => (26, axis),
                };
                self.input(built_in, axis)
            }
            Op::LoadConstant { bank } => {
                let known = match program.op(program.arguments(value)[0]) {
                    Op::Const(offset) => Some(offset),
                    _ => None,
                };
                self.load_constant(bank, x[0], known)
            }
            Op::Load { bytes, signed } => self.load(value, bytes, signed, &x),
            Op::Store { bytes } => self.store(value, bytes, &x),
            _ => unreachable!("{what:?} was handled before"),
        }
    }

    fn function(&mut self, function: Function, x: Id) -> Id {
        let float = self.float();
        // Whole turns are taken off first, which is exact. A product with a large angle is not.
        let turned = |writer: &mut Self| {
            let turn = writer.global(op::Constant, &[float, std::f32::consts::TAU.to_bits()]);
            let whole = writer.library(float, 2, &[x]);
            let rest = writer.emit(op::FSub, float, &[x, whole]);
            writer.emit(op::FMul, float, &[rest, turn])
        };
        match function {
            Function::Sin => {
                let x = turned(self);
                self.library(float, 13, &[x])
            }
            Function::Cos => {
                let x = turned(self);
                self.library(float, 14, &[x])
            }
            Function::Tanh => self.library(float, 21, &[x]),
            Function::Exp2 => self.library(float, 29, &[x]),
            Function::Log2 => self.library(float, 30, &[x]),
            Function::Root => self.library(float, 31, &[x]),
            Function::ReciprocalRoot => self.library(float, 32, &[x]),
            Function::Reciprocal => {
                let one = self.global(op::Constant, &[float, 0x3f80_0000]);
                self.emit(op::FDiv, float, &[one, x])
            }
        }
    }

    /// A conversion outside of what an integer holds has no defined result, so the limits are chosen after it.
    fn as_integer(&mut self, signed: bool, bits: Id) -> Id {
        let float = self.float();
        let x = self.emit(op::Bitcast, float, &[bits]);
        let limit = |value: f32| value.to_bits();
        let (low, high, least, most) = if signed {
            (limit(-2_147_483_648.0), limit(2_147_483_648.0), 0x8000_0000, 0x7fff_ffff)
        } else {
            (limit(0.0), limit(4_294_967_296.0), 0, !0)
        };
        let low = self.global(op::Constant, &[float, low]);
        let high = self.global(op::Constant, &[float, high]);
        let (least, most, zero) = (self.number(least), self.number(most), self.number(0));
        let above = self.on_truths(op::FOrdLessThanEqual, &[high, x]);
        let below = self.on_truths(op::FOrdLessThanEqual, &[x, low]);
        let nan = self.on_truths(op::IsNan, &[x]);
        let outside = self.on_truths(op::LogicalOr, &[above, below]);
        let outside = self.on_truths(op::LogicalOr, &[outside, nan]);
        let none = self.global(op::Constant, &[float, 0]);
        let safe = self.emit(op::Select, float, &[outside, none, x]);
        let code = if signed { op::ConvertFToS } else { op::ConvertFToU };
        let value = self.on_ints(code, &[safe]);
        let value = self.on_ints(op::Select, &[above, most, value]);
        let value = self.on_ints(op::Select, &[below, least, value]);
        self.on_ints(op::Select, &[nan, zero, value])
    }

    fn input(&mut self, built_in: u32, axis: u8) -> Id {
        let int = self.int();
        let vector = self.global(op::TypeVector, &[int, 3]);
        let variable = if let Some(&variable) = self.inputs.get(&built_in) {
            variable
        } else {
            let kind = self.pointer(INPUT, vector);
            let variable = self.id();
            put(&mut self.globals, op::Variable, &[kind, variable, INPUT]);
            put(&mut self.decorations, op::Decorate, &[variable, 11, built_in]);
            self.inputs.insert(built_in, variable);
            variable
        };
        let all = self.emit(op::Load, vector, &[variable]);
        self.on_ints(op::CompositeExtract, &[all, axis.into()])
    }

    /// A variable for the next resource, with its descriptor set and binding.
    fn bind(&mut self, class: u32, kind: Id, resource: Resource) -> Id {
        let kind = self.pointer(class, kind);
        let variable = self.id();
        put(&mut self.globals, op::Variable, &[kind, variable, class]);
        put(&mut self.decorations, op::Decorate, &[variable, 34, 0]);
        let binding = self.resources.len() as u32;
        put(&mut self.decorations, op::Decorate, &[variable, 33, binding]);
        self.resources.push(resource);
        variable
    }

    /// A struct with one member, for a buffer.
    fn buffer_type(&mut self, member: Id, code: u16, stride: u32, more: &[u32]) -> Id {
        let mut words = vec![member];
        words.extend_from_slice(more);
        let known = self.shared.contains_key(&(code, words.clone()));
        let array = self.global(code, &words);
        let block = self.global(op::TypeStruct, &[array]);
        if !known {
            put(&mut self.decorations, op::Decorate, &[array, 6, stride]);
            put(&mut self.decorations, op::Decorate, &[block, 2]);
            put(&mut self.decorations, op::MemberDecorate, &[block, 0, 35, 0]);
        }
        block
    }

    /// A word of a constant buffer. `known` is the offset, where it is a number.
    fn load_constant(&mut self, bank: u8, offset: Id, known: Option<u32>) -> Id {
        const WHOLE: u32 = 0x1_0000;
        let int = self.int();
        let vector = self.global(op::TypeVector, &[int, 4]);
        let variable = if let Some(&variable) = self.banks.get(&bank) {
            variable
        } else {
            let count = self.number(WHOLE / 16);
            let block = self.buffer_type(vector, op::TypeArray, 16, &[count]);
            let resource = Resource::ConstantBuffer { bank: bank.into(), size: 0 };
            let variable = self.bind(UNIFORM, block, resource);
            self.banks.insert(bank, variable);
            variable
        };
        let end = known.map_or(WHOLE, |offset| (offset & !3).saturating_add(4));
        for resource in &mut self.resources {
            if let Resource::ConstantBuffer { bank: of, size } = resource
                && *of == u32::from(bank)
            {
                *size = (*size).max(end.min(WHOLE));
            }
        }
        let kind = self.pointer(UNIFORM, int);
        let (zero, two, three, four) =
            (self.number(0), self.number(2), self.number(3), self.number(4));
        let row = self.on_ints(op::ShiftRightLogical, &[offset, four]);
        let word = self.on_ints(op::ShiftRightLogical, &[offset, two]);
        let word = self.on_ints(op::BitwiseAnd, &[word, three]);
        // Behind the largest buffer there is nothing, and the array has no such rows.
        let rows = self.number(WHOLE / 16);
        let inside = self.on_truths(op::ULessThan, &[row, rows]);
        let row = self.on_ints(op::Select, &[inside, row, zero]);
        let at = self.emit(op::AccessChain, kind, &[variable, zero, row, word]);
        let value = self.emit(op::Load, int, &[at]);
        if end < WHOLE { value } else { self.on_ints(op::Select, &[inside, value, zero]) }
    }

    /// The word of a storage buffer that an access is in, and the bits before the bytes that it means.
    fn place(&mut self, access: Value, low: Id, written: bool) -> (Id, Id) {
        let address = self.program.arguments(access)[0];
        let pointer @ (bank, offset) = self.pointers[&address];
        let int = self.int();
        let variable = if let Some(&variable) = self.buffers.get(&pointer) {
            variable
        } else {
            let block = self.buffer_type(int, op::TypeRuntimeArray, 4, &[]);
            let resource = Resource::StorageBuffer { bank: bank.into(), offset, written: false };
            let variable = self.bind(STORAGE, block, resource);
            self.buffers.insert(pointer, variable);
            variable
        };
        for resource in &mut self.resources {
            if let Resource::StorageBuffer { bank: b, offset: o, written: w } = resource
                && (*b, *o) == (u32::from(bank), offset)
            {
                *w |= written;
            }
        }
        let number = self.number(offset);
        let base = self.load_constant(bank, number, Some(offset));
        let mask = self.number(!(self.host.storage_alignment.max(1) - 1));
        let base = self.on_ints(op::BitwiseAnd, &[base, mask]);
        let bytes = self.on_ints(op::ISub, &[low, base]);
        let (two, three, eight, zero) =
            (self.number(2), self.number(3), self.number(8), self.number(0));
        let word = self.on_ints(op::ShiftRightLogical, &[bytes, two]);
        let byte = self.on_ints(op::BitwiseAnd, &[bytes, three]);
        let before = self.on_ints(op::IMul, &[byte, eight]);
        let kind = self.pointer(STORAGE, int);
        (self.emit(op::AccessChain, kind, &[variable, zero, word]), before)
    }

    fn load(&mut self, value: Value, bytes: u8, signed: bool, x: &[Id]) -> Id {
        let (int, zero) = (self.int(), self.number(0));
        let (before, then, merge) = (self.label, self.id(), self.id());
        self.plain(op::SelectionMerge, &[merge, 0]);
        self.plain(op::BranchConditional, &[x[2], then, merge]);
        self.start(then);
        let (at, by) = self.place(value, x[0], false);
        let mut loaded = self.emit(op::Load, int, &[at]);
        if bytes < 4 {
            let rest = self.number(32 - 8 * u32::from(bytes));
            loaded = self.on_ints(op::ShiftRightLogical, &[loaded, by]);
            loaded = self.on_ints(op::ShiftLeftLogical, &[loaded, rest]);
            let code = if signed { op::ShiftRightArithmetic } else { op::ShiftRightLogical };
            loaded = self.on_ints(code, &[loaded, rest]);
        }
        self.branch(merge);
        self.start(merge);
        self.emit(op::Phi, int, &[zero, before, loaded, then])
    }

    fn store(&mut self, value: Value, bytes: u8, x: &[Id]) -> Id {
        let (then, merge) = (self.id(), self.id());
        self.plain(op::SelectionMerge, &[merge, 0]);
        self.plain(op::BranchConditional, &[x[2], then, merge]);
        self.start(then);
        let (at, by) = self.place(value, x[0], true);
        if bytes == 4 {
            self.plain(op::Store, &[at, x[3]]);
        } else {
            // Another invocation can write the word's other bytes at the same time, so each step leaves them alone.
            let mask = self.number((1 << (8 * u32::from(bytes))) - 1);
            let (scope, relaxed) = (self.number(1), self.number(0));
            let bits = self.on_ints(op::BitwiseAnd, &[x[3], mask]);
            let bits = self.on_ints(op::ShiftLeftLogical, &[bits, by]);
            let hole = self.on_ints(op::ShiftLeftLogical, &[mask, by]);
            let hole = self.on_ints(op::Not, &[hole]);
            self.on_ints(op::AtomicAnd, &[at, scope, relaxed, hole]);
            self.on_ints(op::AtomicOr, &[at, scope, relaxed, bits]);
        }
        self.branch(merge);
        self.start(merge);
        0
    }
}
