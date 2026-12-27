//! Which buffer each global access is in.
//!
//! An address is followed back through sums to a pointer in a constant buffer. A program reads the low word of that
//! pointer, and the place in the buffer is the difference of the two low words.

use crate::ir::{Op, Program, Space, Value};
use crate::{Environment, Error};
use std::collections::BTreeMap;

/// A pointer's place: constant buffer bank, constant buffer offset, and optional byte offset
/// inside the holder storage buffer (`u32::MAX` for direct constant-buffer pointers).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Pointer {
    pub bank: u8,
    pub offset: u32,
    pub indirect_offset: u32,
}

impl Pointer {
    pub const fn direct(bank: u8, offset: u32) -> Self {
        Self { bank, offset, indirect_offset: u32::MAX }
    }

    pub const fn indirect(bank: u8, offset: u32, indirect_offset: u32) -> Self {
        Self { bank, offset, indirect_offset }
    }

    pub const fn is_indirect(self) -> bool {
        self.indirect_offset != u32::MAX
    }

    pub const fn holder(self) -> Self {
        Self::direct(self.bank, self.offset)
    }
}

/// Collects `(first_offset, stride)` candidates for a dynamically-indexed constant buffer offset
/// (matching upstream `CollectPointerSlots`). `stride == 0` denotes a single static offset.
fn collect_pointer_slots(
    program: &Program,
    value: Value,
    out: &mut Vec<(u32, u32)>,
    visited: &mut Vec<Value>,
) {
    if visited.len() >= 32 || visited.contains(&value) || out.len() >= 8 {
        return;
    }
    visited.push(value);
    let args = program.arguments(value);
    match program.op(value) {
        Op::Const(c) => {
            if !out.contains(&(c, 0)) {
                out.push((c, 0));
            }
        }
        Op::Shuffle => collect_pointer_slots(program, args[0], out, visited),
        Op::ShiftLeft => {
            if let Some(shift) = program.constant(args[1])
                && (3..=12).contains(&shift)
            {
                let stride = 1_u32 << shift;
                if !out.contains(&(0, stride)) {
                    out.push((0, stride));
                }
            }
        }
        Op::Mul => {
            let stride = program.constant(args[0]).or_else(|| program.constant(args[1]));
            if let Some(stride) = stride
                && (8..=4096).contains(&stride)
                && stride.is_multiple_of(8)
                && !out.contains(&(0, stride))
            {
                out.push((0, stride));
            }
        }
        Op::Add => {
            if let Some(c) = program.constant(args[0]) {
                let mut inner = Vec::new();
                collect_pointer_slots(program, args[1], &mut inner, visited);
                for (first, stride) in inner {
                    let shifted = first.wrapping_add(c);
                    if !out.contains(&(shifted, stride)) {
                        out.push((shifted, stride));
                    }
                }
            } else if let Some(c) = program.constant(args[1]) {
                let mut inner = Vec::new();
                collect_pointer_slots(program, args[0], &mut inner, visited);
                for (first, stride) in inner {
                    let shifted = first.wrapping_add(c);
                    if !out.contains(&(shifted, stride)) {
                        out.push((shifted, stride));
                    }
                }
            }
        }
        Op::Select => {
            collect_pointer_slots(program, args[1], out, visited);
            collect_pointer_slots(program, args[2], out, visited);
        }
        Op::Phi { .. } => {
            for &arg in args {
                collect_pointer_slots(program, arg, out, visited);
            }
        }
        _ => {}
    }
}

/// Follows a global load's address back to direct constant-buffer pointer(s) plus a constant
/// non-negative 8-byte-aligned displacement, returning `(holder_bank, holder_offset, disp, dynamic)`
/// entries. Handles static pointers, `Select`/`Phi` merges, and dynamically-indexed constant buffer
/// pointer tables (`LDC.B64`).
fn indirect_holders(program: &Program, start: Value) -> Vec<(u8, u32, u32, bool)> {
    const MAX_TABLE_SLOTS: u32 = 16;
    let mut out = Vec::new();
    let mut queue = vec![(start, 0_u32)];
    let mut visited = vec![(start, 0_u32)];
    let mut next = 0;
    while let Some(&(value, disp)) = queue.get(next) {
        next += 1;
        if next > 64 {
            break;
        }
        let args = program.arguments(value);
        match program.op(value) {
            Op::Shuffle => {
                let item = (args[0], disp);
                if !visited.contains(&item) {
                    visited.push(item);
                    queue.push(item);
                }
            }
            Op::Add => {
                let next_item = if let Some(c) = program.constant(args[0]) {
                    Some((args[1], disp.wrapping_add(c)))
                } else {
                    program.constant(args[1]).map(|c| (args[0], disp.wrapping_add(c)))
                };
                if let Some(item) = next_item
                    && !visited.contains(&item)
                {
                    visited.push(item);
                    queue.push(item);
                }
            }
            Op::Sub => {
                if let Some(c) = program.constant(args[1]) {
                    let item = (args[0], disp.wrapping_sub(c));
                    if !visited.contains(&item) {
                        visited.push(item);
                        queue.push(item);
                    }
                }
            }
            Op::Select => {
                for &arm in &args[1..] {
                    let item = (arm, disp);
                    if !visited.contains(&item) {
                        visited.push(item);
                        queue.push(item);
                    }
                }
            }
            Op::Phi { .. } => {
                for &arm in args {
                    let item = (arm, disp);
                    if !visited.contains(&item) {
                        visited.push(item);
                        queue.push(item);
                    }
                }
            }
            Op::LoadConstant { bank } => {
                if (disp as i32) < 0 || !disp.is_multiple_of(8) {
                    continue;
                }
                if let Some(offset) = program.constant(args[0]) {
                    let aligned = offset & !3;
                    if aligned.is_multiple_of(8)
                        && !out.iter().any(|&(b, o, d, _)| (b, o, d) == (bank, aligned, disp))
                    {
                        out.push((bank, aligned, disp, false));
                    }
                    continue;
                }
                let mut slots = Vec::new();
                collect_pointer_slots(program, args[0], &mut slots, &mut Vec::new());
                for (first, stride) in slots {
                    let count = if stride != 0 { MAX_TABLE_SLOTS } else { 1 };
                    for slot in 0..count {
                        let Some(off) = first.checked_add(slot * stride) else { break };
                        if off >= 0x1_0000 {
                            break;
                        }
                        if off.is_multiple_of(8)
                            && !out.iter().any(|&(b, o, d, _)| (b, o, d) == (bank, off, disp))
                        {
                            out.push((bank, off, disp, stride != 0));
                        }
                    }
                }
            }
            _ => {}
        }
    }
    out
}

/// The pointer(s) for each value that is the low word of a global address in use.
/// Multiple pointers arise from `Select`/`Phi` or dynamically-indexed pointer tables and are
/// routed at runtime.
pub fn find(
    program: &Program,
    environment: &mut dyn Environment,
) -> Result<BTreeMap<Value, Vec<Pointer>>, Error> {
    const MAX_ROUTES: usize = 64;
    const MAX_TABLE_SLOTS: u32 = 16;
    let mut found = BTreeMap::new();
    let mut known: BTreeMap<(u8, u32), bool> = BTreeMap::new();
    let mut known_indirect: BTreeMap<(u8, u32, u32), bool> = BTreeMap::new();
    for block in &program.blocks {
        for &access in &block.instructions {
            let global = match program.op(access) {
                Op::Load { space, .. } | Op::Store { space, .. } | Op::Atomic { space, .. } => {
                    space == Space::Global
                }
                _ => false,
            };
            if !global {
                continue;
            }
            let address = program.arguments(access)[0];
            if found.contains_key(&address) {
                continue;
            }
            let mut bases = Vec::new();
            let mut candidates = Vec::new();
            let mut seen = vec![address];
            let mut next = 0;
            while let Some(&value) = seen.get(next) {
                next += 1;
                let arguments = program.arguments(value);
                let ways = match program.op(value) {
                    Op::Add | Op::Phi { .. } => arguments,
                    Op::Sub | Op::Shuffle => &arguments[..1],
                    Op::Select => &arguments[1..],
                    Op::LoadConstant { bank } => {
                        if let Op::Const(offset) = program.op(arguments[0]) {
                            let aligned = offset & !3;
                            if aligned.is_multiple_of(8) {
                                let key = (bank, aligned);
                                let is_pointer = *known.entry(key).or_insert_with(|| {
                                    environment.is_pointer(bank.into(), aligned)
                                });
                                let pointer = Pointer::direct(bank, aligned);
                                if is_pointer {
                                    if !bases.contains(&pointer) {
                                        bases.push(pointer);
                                    }
                                } else if !candidates.contains(&pointer) {
                                    candidates.push(pointer);
                                }
                            }
                        } else {
                            let mut slots = Vec::new();
                            collect_pointer_slots(
                                program,
                                arguments[0],
                                &mut slots,
                                &mut Vec::new(),
                            );
                            for (first, stride) in slots {
                                let count = if stride != 0 { MAX_TABLE_SLOTS } else { 1 };
                                for slot in 0..count {
                                    let Some(off) = first.checked_add(slot * stride) else {
                                        break;
                                    };
                                    if off >= 0x1_0000 {
                                        break;
                                    }
                                    if !off.is_multiple_of(8) {
                                        continue;
                                    }
                                    let key = (bank, off);
                                    let is_pointer = *known.entry(key).or_insert_with(|| {
                                        environment.is_pointer(bank.into(), off)
                                    });
                                    let pointer = Pointer::direct(bank, off);
                                    if is_pointer {
                                        if !bases.contains(&pointer) {
                                            bases.push(pointer);
                                        }
                                    } else if !candidates.contains(&pointer) {
                                        candidates.push(pointer);
                                    }
                                }
                            }
                        }
                        continue;
                    }
                    Op::Load { space: Space::Global, bytes: 4, .. } => {
                        for (bank, aligned, disp, dynamic) in
                            indirect_holders(program, arguments[0])
                        {
                            let is_pointer = if dynamic {
                                *known_indirect.entry((bank, aligned, disp)).or_insert_with(|| {
                                    environment.is_indirect_pointer(bank.into(), aligned, disp)
                                })
                            } else {
                                *known
                                    .entry((bank, aligned))
                                    .or_insert_with(|| environment.is_pointer(bank.into(), aligned))
                            };
                            let pointer = Pointer::indirect(bank, aligned, disp);
                            if is_pointer {
                                if !bases.contains(&pointer) {
                                    bases.push(pointer);
                                }
                            } else if !dynamic && !candidates.contains(&pointer) {
                                candidates.push(pointer);
                            }
                        }
                        continue;
                    }
                    _ => continue,
                };
                for &way in ways {
                    if !seen.contains(&way) {
                        seen.push(way);
                    }
                }
            }
            if bases.is_empty() {
                for pointer in candidates {
                    if environment.is_null_pointer(pointer.bank.into(), pointer.offset)
                        && !bases.contains(&pointer)
                    {
                        bases.push(pointer);
                    }
                }
            }
            if bases.is_empty() || bases.len() > MAX_ROUTES {
                return Err(Error::Other(format!(
                    "a global address comes from {} pointers in constant buffers: {bases:x?}",
                    bases.len()
                )));
            }
            found.insert(address, bases);
        }
    }
    Ok(found)
}
