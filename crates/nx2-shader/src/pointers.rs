//! Which buffer each global access is in.
//!
//! An address is followed back through sums to a pointer in a constant buffer. A program reads the low word of that
//! pointer, and the place in the buffer is the difference of the two low words.

use crate::ir::{Op, Program, Space, Value};
use crate::{Environment, Error};
use std::collections::BTreeMap;

/// A pointer's place: bank and offset.
pub type Pointer = (u8, u32);

/// The pointer for each value that is the low word of a global address in use.
pub fn find(
    program: &Program,
    environment: &mut dyn Environment,
) -> Result<BTreeMap<Value, Pointer>, Error> {
    let mut found = BTreeMap::new();
    let mut known: BTreeMap<Pointer, bool> = BTreeMap::new();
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
            let mut seen = vec![address];
            let mut next = 0;
            while let Some(&value) = seen.get(next) {
                next += 1;
                let arguments = program.arguments(value);
                let ways = match program.op(value) {
                    Op::Add | Op::Phi { .. } => arguments,
                    Op::Sub => &arguments[..1],
                    Op::Select => &arguments[1..],
                    Op::LoadConstant { bank } => {
                        if let Op::Const(offset) = program.op(arguments[0]) {
                            let pointer = (bank, offset & !3);
                            let is_pointer = *known
                                .entry(pointer)
                                .or_insert_with(|| environment.is_pointer(bank.into(), pointer.1));
                            if is_pointer && !bases.contains(&pointer) {
                                bases.push(pointer);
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
            match bases[..] {
                [base] => found.insert(address, base),
                _ => {
                    return Err(Error::Other(format!(
                        "a global address comes from {} pointers in constant buffers: {bases:x?}",
                        bases.len()
                    )));
                }
            };
        }
    }
    Ok(found)
}
