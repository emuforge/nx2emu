//! Draw-time texture/image handle program compiler (matching upstream `HandleOp` stack VM in
//! `shader_environment/shader_info.rs`).
//!
//! When a shader loads a texture or image handle from a storage buffer (or computes it from
//! constant buffers and storage buffers), `compile()` lowers the IR expression into a compact
//! stack-machine program so `nx2-render` can evaluate the live handle at draw time.

use crate::Error;
use crate::ir::{End, HandleProgram, Op, Program, Space, Texture, Value};
use crate::pointers::Pointer;
use std::collections::{BTreeMap, HashMap};

/// Stack-machine opcodes matching `nx2_render::shader_environment::shader_info::HandleOp`.
#[allow(dead_code)]
mod op {
    pub const IMMEDIATE: u32 = 0;
    pub const CBUF: u32 = 1;
    pub const CBUF_DYNAMIC: u32 = 2;
    pub const STORAGE: u32 = 3;
    pub const ADD: u32 = 4;
    pub const SUB: u32 = 5;
    pub const MUL: u32 = 6;
    pub const AND: u32 = 7;
    pub const OR: u32 = 8;
    pub const XOR: u32 = 9;
    pub const SHL: u32 = 10;
    pub const SHR: u32 = 11;
    pub const SAR: u32 = 12;
    pub const NEG: u32 = 13;
    pub const NOT: u32 = 14;
    pub const UMIN: u32 = 15;
    pub const UMAX: u32 = 16;
    pub const SMIN: u32 = 17;
    pub const SMAX: u32 = 18;
    pub const SLT: u32 = 19;
    pub const SLE: u32 = 20;
    pub const SGT: u32 = 21;
    pub const SGE: u32 = 22;
    pub const ULT: u32 = 23;
    pub const ULE: u32 = 24;
    pub const UGT: u32 = 25;
    pub const UGE: u32 = 26;
    pub const EQ: u32 = 27;
    pub const NE: u32 = 28;
    pub const LAND: u32 = 29;
    pub const LOR: u32 = 30;
    pub const LXOR: u32 = 31;
    pub const LNOT: u32 = 32;
    pub const SELECT: u32 = 33;
    pub const TEE: u32 = 34;
    pub const LOAD: u32 = 35;
}

/// Returns whether `guard` implies `cond == want`.
fn guard_implies(program: &Program, guard: Value, cond: Value, want: bool) -> bool {
    if want {
        if guard == cond {
            return true;
        }
        if program.op(guard) == Op::Invert
            && program.op(cond) == Op::Invert
            && program.arguments(guard)[0] == program.arguments(cond)[0]
        {
            return true;
        }
    } else if (program.op(guard) == Op::Invert && program.arguments(guard)[0] == cond)
        || (program.op(cond) == Op::Invert && program.arguments(cond)[0] == guard)
    {
        return true;
    }
    if program.op(guard) == Op::Both {
        let args = program.arguments(guard);
        return guard_implies(program, args[0], cond, want)
            || guard_implies(program, args[1], cond, want);
    }
    false
}

/// Unwraps predicated `Op::Select` values whose condition is implied by `guard`.
fn resolve_under_guard(program: &Program, mut value: Value, guard: Value) -> Value {
    for _ in 0..16 {
        if matches!(program.op(value), Op::Select | Op::SelectBool) {
            let args = program.arguments(value);
            if guard_implies(program, guard, args[0], true) {
                value = args[1];
                continue;
            }
            if guard_implies(program, guard, args[0], false) {
                value = args[2];
                continue;
            }
        }
        break;
    }
    value
}

fn dominates(doms: &[usize], a: usize, mut b: usize) -> bool {
    loop {
        if b == a {
            return true;
        }
        let parent = doms[b];
        if parent == usize::MAX || parent == b {
            return false;
        }
        b = parent;
    }
}

struct Builder<'a> {
    program: &'a Program,
    pointers: &'a BTreeMap<Value, Vec<Pointer>>,
    value_block: &'a [usize],
    dominators: &'a [usize],
    storage_alignment: u32,
    guard: Value,
    code: Vec<u32>,
    storage_refs: Vec<Pointer>,
    slots: HashMap<Value, u32>,
    active: Vec<Value>,
    budget: usize,
}

impl<'a> Builder<'a> {
    fn storage_ref(&mut self, pointer: Pointer) -> u32 {
        if let Some(idx) = self.storage_refs.iter().position(|&other| other == pointer) {
            return idx as u32;
        }
        let idx = self.storage_refs.len() as u32;
        self.storage_refs.push(pointer);
        idx
    }

    fn emit_aligned_base(&mut self, pointer: Pointer) -> bool {
        let align = self.storage_alignment.max(1);
        let align_mask = !(align - 1);
        if !pointer.is_indirect() {
            self.code.extend_from_slice(&[
                op::CBUF,
                u32::from(pointer.bank),
                pointer.offset,
                op::IMMEDIATE,
                align_mask,
                op::AND,
            ]);
            return true;
        }
        let holder_ref = self.storage_ref(pointer.holder());
        self.code.extend_from_slice(&[
            op::CBUF,
            u32::from(pointer.bank),
            pointer.offset,
            op::IMMEDIATE,
            align - 1,
            op::AND,
            op::IMMEDIATE,
            pointer.indirect_offset,
            op::ADD,
            op::STORAGE,
            holder_ref,
            op::IMMEDIATE,
            align_mask,
            op::AND,
        ]);
        true
    }

    fn build(&mut self, raw: Value) -> bool {
        if self.budget == 0 || self.code.len() > 2048 {
            return false;
        }
        self.budget -= 1;
        let value = resolve_under_guard(self.program, raw, self.guard);
        if let Some(&slot) = self.slots.get(&value) {
            self.code.extend_from_slice(&[op::LOAD, slot]);
            return true;
        }
        if self.active.contains(&value) {
            return false;
        }
        self.active.push(value);
        let ok = self.build_inner(value);
        self.active.pop();
        if !ok {
            return false;
        }
        if !matches!(self.program.op(value), Op::Const(_) | Op::Bool(_) | Op::Shuffle)
            && self.slots.len() < 256
        {
            let slot = self.slots.len() as u32;
            self.slots.insert(value, slot);
            self.code.extend_from_slice(&[op::TEE, slot]);
        }
        true
    }

    fn build_inner(&mut self, value: Value) -> bool {
        let args = self.program.arguments(value);
        match self.program.op(value) {
            Op::Const(v) => {
                self.code.extend_from_slice(&[op::IMMEDIATE, v]);
                true
            }
            Op::Bool(b) => {
                self.code.extend_from_slice(&[op::IMMEDIATE, u32::from(b)]);
                true
            }
            Op::Shuffle => self.build(args[0]),
            Op::LoadConstant { bank } => {
                if let Some(off) = self.program.constant(args[0]) {
                    self.code.extend_from_slice(&[op::CBUF, u32::from(bank), off]);
                    true
                } else {
                    if !self.build(args[0]) {
                        return false;
                    }
                    self.code.extend_from_slice(&[op::CBUF_DYNAMIC, u32::from(bank)]);
                    true
                }
            }
            Op::Load { space: Space::Global, bytes: 4, .. } => {
                let addr_lo = args[0];
                let Some(ptrs) = self.pointers.get(&addr_lo) else {
                    return false;
                };
                let [ptr] = ptrs.as_slice() else {
                    return false;
                };
                if !self.build(addr_lo) || !self.emit_aligned_base(*ptr) {
                    return false;
                }
                self.code.push(op::SUB);
                let ref_idx = self.storage_ref(*ptr);
                self.code.extend_from_slice(&[op::STORAGE, ref_idx]);
                true
            }
            Op::Add => self.binary(args, op::ADD),
            Op::Sub => self.binary(args, op::SUB),
            Op::Mul => self.binary(args, op::MUL),
            Op::And => self.binary(args, op::AND),
            Op::Or => self.binary(args, op::OR),
            Op::Xor => self.binary(args, op::XOR),
            Op::Not => self.unary(args, op::NOT),
            Op::ShiftLeft => self.binary(args, op::SHL),
            Op::ShiftRight { signed: false } => self.binary(args, op::SHR),
            Op::ShiftRight { signed: true } => self.binary(args, op::SAR),
            Op::Min { signed: false } => self.binary(args, op::UMIN),
            Op::Min { signed: true } => self.binary(args, op::SMIN),
            Op::Max { signed: false } => self.binary(args, op::UMAX),
            Op::Max { signed: true } => self.binary(args, op::SMAX),
            Op::Equal => self.binary(args, op::EQ),
            Op::Less { signed: false } => self.binary(args, op::ULT),
            Op::Less { signed: true } => self.binary(args, op::SLT),
            Op::Both => self.binary(args, op::LAND),
            Op::Either => self.binary(args, op::LOR),
            Op::Differ => self.binary(args, op::LXOR),
            Op::Invert => self.unary(args, op::LNOT),
            Op::Select | Op::SelectBool => {
                if !self.build(args[0]) || !self.build(args[1]) || !self.build(args[2]) {
                    return false;
                }
                self.code.push(op::SELECT);
                true
            }
            Op::Phi { .. } => {
                // Single unique incoming value (ignoring self).
                let mut unique = None;
                let mut all_same = true;
                for &arg in args {
                    if arg == value {
                        continue;
                    }
                    match unique {
                        None => unique = Some(arg),
                        Some(prev) if prev == arg => {}
                        Some(_) => {
                            all_same = false;
                            break;
                        }
                    }
                }
                if all_same && let Some(v) = unique {
                    return self.build(v);
                }
                // 2-predecessor conditional diamond -> Select.
                if args.len() == 2 {
                    let blk = self.value_block[value.index()];
                    if blk != usize::MAX && self.program.blocks[blk].from.len() == 2 {
                        let b0 = self.program.blocks[blk].from[0];
                        let b1 = self.program.blocks[blk].from[1];
                        let dom = self.dominators[blk];
                        if dom != usize::MAX
                            && let End::Branch(cond, t, f) = self.program.blocks[dom].end
                        {
                            let (when_t, when_f) = if dominates(self.dominators, t, b0)
                                && dominates(self.dominators, f, b1)
                            {
                                (args[0], args[1])
                            } else if dominates(self.dominators, f, b0)
                                && dominates(self.dominators, t, b1)
                            {
                                (args[1], args[0])
                            } else {
                                return false;
                            };
                            if !self.build(cond) || !self.build(when_t) || !self.build(when_f) {
                                return false;
                            }
                            self.code.push(op::SELECT);
                            return true;
                        }
                    }
                }
                false
            }
            _ => false,
        }
    }

    fn unary(&mut self, args: &[Value], opcode: u32) -> bool {
        if !self.build(args[0]) {
            return false;
        }
        self.code.push(opcode);
        true
    }

    fn binary(&mut self, args: &[Value], opcode: u32) -> bool {
        if !self.build(args[0]) || !self.build(args[1]) {
            return false;
        }
        self.code.push(opcode);
        true
    }
}

/// Removes trailing `Tee` instructions at the end of `code` (the final result stays on top of stack).
fn trim_trailing_tees(code: &mut Vec<u32>) {
    while code.len() >= 2 && code[code.len() - 2] == op::TEE {
        code.truncate(code.len() - 2);
    }
}

/// Patches placeholder `HandleOp::Storage(ref_idx)` operands in `program.code` to their final
/// canonical indices in `sorted_ssbos`.
pub fn patch_storage_bindings(program: &HandleProgram, sorted_ssbos: &[Pointer]) -> Vec<u32> {
    let mut out = program.code.clone();
    let mut pc = 0;
    while pc < out.len() {
        let opcode = out[pc];
        pc += 1;
        match opcode {
            op::CBUF => pc += 2,
            op::STORAGE => {
                if pc < out.len() {
                    let ref_idx = out[pc] as usize;
                    let ptr = program.storage_refs[ref_idx];
                    let binding = sorted_ssbos
                        .iter()
                        .position(|&other| other == ptr)
                        .expect("handle program storage ref present in sorted SSBO list");
                    out[pc] = binding as u32;
                    pc += 1;
                }
            }
            op::IMMEDIATE | op::CBUF_DYNAMIC | op::TEE | op::LOAD => pc += 1,
            _ => {}
        }
    }
    out
}

/// BFS fallback matching upstream `texture_pass.cpp:1656-1686`: when a texture handle changes per
/// invocation (for example, loaded inside a per-pixel clustered light loop) and cannot be
/// compiled into a draw-uniform `HandleProgram`, find the storage-buffer pointer word in a
/// constant buffer that the load reads through. `nx2-render::shader_info::handle_is_storage_pointer`
/// recognizes this pointer word and safely binds the null texture view instead of rejecting the shader.
fn fallback_storage_pointer(
    program: &Program,
    pointers: &BTreeMap<Value, Vec<Pointer>>,
    start: Value,
    guard: Value,
) -> Option<Pointer> {
    let mut queue = vec![start];
    let mut next = 0;
    while let Some(&raw) = queue.get(next) {
        next += 1;
        if next > 256 {
            break;
        }
        let value = resolve_under_guard(program, raw, guard);
        match program.op(value) {
            Op::Load { space: Space::Global, .. } => {
                let addr_lo = program.arguments(value)[0];
                if let Some(ptrs) = pointers.get(&addr_lo)
                    && let Some(&ptr) = ptrs.first()
                {
                    return Some(ptr.holder());
                }
            }
            Op::LoadConstant { bank } => {
                if let Some(off) = program.constant(program.arguments(value)[0])
                    && off < 0x1_0000
                {
                    return Some(Pointer::direct(bank, off));
                }
            }
            _ => {}
        }
        for &arg in program.arguments(value) {
            if !queue.contains(&arg) {
                queue.push(arg);
            }
        }
    }
    None
}

/// Compiles all deferred non-cbuf texture/image handles in `program` into `HandleProgram`s.
pub fn compile(
    program: &mut Program,
    pointers: &BTreeMap<Value, Vec<Pointer>>,
    storage_alignment: u32,
) -> Result<(), Error> {
    if program.deferred_handles.is_empty() {
        return Ok(());
    }
    let deferred = std::mem::take(&mut program.deferred_handles);
    let mut value_block = vec![usize::MAX; program.instructions.len()];
    for (b_idx, block) in program.blocks.iter().enumerate() {
        for &v in &block.instructions {
            value_block[v.index()] = b_idx;
        }
    }
    let dominators = program.dominators();

    let mut tex_remap: Vec<(u16, u16)> = Vec::new();
    let mut img_remap: Vec<(u16, u16)> = Vec::new();
    for item in deferred {
        let mut builder = Builder {
            program,
            pointers,
            value_block: &value_block,
            dominators: &dominators,
            storage_alignment,
            guard: item.guard,
            code: Vec::new(),
            storage_refs: Vec::new(),
            slots: HashMap::new(),
            active: Vec::new(),
            budget: 4096,
        };
        let (fallback_cbuf, prog_idx) = if builder.build(item.handle) {
            trim_trailing_tees(&mut builder.code);
            let hp = HandleProgram { code: builder.code, storage_refs: builder.storage_refs };
            let idx = if let Some(existing) = program.handle_programs.iter().position(|p| *p == hp)
            {
                existing as u32
            } else {
                let idx = program.handle_programs.len() as u32;
                program.handle_programs.push(hp);
                idx
            };
            (None, idx)
        } else if let Some(ptr) =
            fallback_storage_pointer(program, pointers, item.handle, item.guard)
            && let Ok(off) = u16::try_from(ptr.offset)
        {
            (Some((ptr.bank, off)), u32::MAX)
        } else {
            return Err(Error::Other(format!(
                "the handle of {} at {:#x} does not come straight from a constant buffer",
                item.label, item.offset
            )));
        };

        let table: &mut Vec<Texture> =
            if item.is_image { &mut program.images } else { &mut program.textures };
        let mut final_tex = table[usize::from(item.slot)];
        if let Some((bank, offset)) = fallback_cbuf {
            final_tex.bank = bank;
            final_tex.offset = offset;
            final_tex.handle_program = u32::MAX;
        } else {
            final_tex.handle_program = prog_idx;
        }
        let earlier = table[..usize::from(item.slot)].iter().position(|other| *other == final_tex);
        table[usize::from(item.slot)] = final_tex;
        if let Some(earlier) = earlier {
            if item.is_image {
                img_remap.push((item.slot, earlier as u16));
            } else {
                tex_remap.push((item.slot, earlier as u16));
            }
        }
    }

    if !tex_remap.is_empty() || !img_remap.is_empty() {
        for inst in &mut program.instructions {
            match &mut inst.op {
                Op::Sample { texture, .. }
                | Op::TextureSize { texture, .. }
                | Op::TextureLevel { texture, .. } => {
                    if let Some(&(_, to)) = tex_remap.iter().find(|&&(from, _)| from == *texture) {
                        *texture = to;
                    }
                }
                Op::ImageLoad { image, .. }
                | Op::ImageStore { image }
                | Op::ImageAtomic { image, .. } => {
                    if let Some(&(_, to)) = img_remap.iter().find(|&&(from, _)| from == *image) {
                        *image = to;
                    }
                }
                _ => {}
            }
        }
    }
    program.eliminate_dead_code();
    Ok(())
}
