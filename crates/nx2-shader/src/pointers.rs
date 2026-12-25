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

/// Follows a global load's address back to a direct constant-buffer pointer plus a constant
/// non-negative 8-byte-aligned displacement, returning `(holder_bank, holder_offset, disp)`.
fn indirect_holder(program: &Program, mut value: Value) -> Option<(u8, u32, u32)> {
    let mut disp: u32 = 0;
    for _ in 0..16 {
        let args = program.arguments(value);
        match program.op(value) {
            Op::Shuffle => value = args[0],
            Op::Add => {
                if let Some(c) = program.constant(args[0]) {
                    disp = disp.wrapping_add(c);
                    value = args[1];
                } else {
                    let c = program.constant(args[1])?;
                    disp = disp.wrapping_add(c);
                    value = args[0];
                }
            }
            Op::Sub => {
                let c = program.constant(args[1])?;
                disp = disp.wrapping_sub(c);
                value = args[0];
            }
            Op::LoadConstant { bank } => {
                let offset = program.constant(args[0])?;
                let aligned = offset & !3;
                if aligned.is_multiple_of(8) && (disp as i32) >= 0 && disp.is_multiple_of(8) {
                    return Some((bank, aligned, disp));
                }
                return None;
            }
            _ => return None,
        }
    }
    None
}

/// The pointer(s) for each value that is the low word of a global address in use.
/// Multiple pointers arise from `Select`/`Phi` across different buffers and are routed at runtime.
pub fn find(
    program: &Program,
    environment: &mut dyn Environment,
) -> Result<BTreeMap<Value, Vec<Pointer>>, Error> {
    const MAX_ROUTES: usize = 8;
    let mut found = BTreeMap::new();
    let mut known: BTreeMap<(u8, u32), bool> = BTreeMap::new();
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
                        }
                        continue;
                    }
                    Op::Load { space: Space::Global, bytes: 4, .. } => {
                        if let Some((bank, aligned, disp)) = indirect_holder(program, arguments[0])
                        {
                            let key = (bank, aligned);
                            let is_pointer = *known
                                .entry(key)
                                .or_insert_with(|| environment.is_pointer(bank.into(), aligned));
                            let pointer = Pointer::indirect(bank, aligned, disp);
                            if is_pointer {
                                if !bases.contains(&pointer) {
                                    bases.push(pointer);
                                }
                            } else if !candidates.contains(&pointer) {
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
