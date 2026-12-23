//! Runs the intermediate form in plain Rust, to compare a translation with. It is slow and simple.
//!
//! It shows whether a translation does what the intermediate form says. It cannot show that an instruction was read
//! rightly: only the console can.

use crate::ir::{End, Input, Op, Program, Value, compute};

/// Invocations that run together.
pub const LANES: usize = 32;

/// What a program reads and writes.
pub trait Memory {
    /// A word of a constant buffer. Zero behind its end.
    fn constant(&mut self, bank: u8, offset: u32) -> u32;
    /// 1, 2 or 4 bytes of global memory, or `None` where there is none.
    fn load(&mut self, address: u64, bytes: u8) -> Option<u32>;
    /// Writes 1, 2 or 4 bytes. False where there is no memory.
    fn store(&mut self, address: u64, bytes: u8, value: u32) -> bool;
}

/// Where an invocation is.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Place {
    /// In its workgroup.
    pub local: [u32; 3],
    /// Its workgroup's number.
    pub group: [u32; 3],
}

/// Runs up to [`LANES`] invocations to their end. The lanes that are furthest behind go first, so that lanes meet again
/// as soon as they can. `steps` is how many blocks may run before the program counts as one that never ends.
pub fn run(
    program: &Program,
    places: &[Place],
    memory: &mut dyn Memory,
    mut steps: usize,
) -> Result<(), String> {
    assert!(places.len() <= LANES, "at most {LANES} lanes");
    let mut values = vec![[0_u32; LANES]; program.instructions.len()];
    let mut at: Vec<Option<usize>> = vec![Some(0); places.len()];
    while let Some(now) = at.iter().flatten().min().copied() {
        steps = steps.checked_sub(1).ok_or("the program does not end")?;
        let active: Vec<usize> = (0..at.len()).filter(|&lane| at[lane] == Some(now)).collect();
        let block = &program.blocks[now];
        for &value in &block.instructions {
            let instruction = &program.instructions[value.index()];
            if matches!(instruction.op, Op::Phi { .. }) {
                continue;
            }
            for &lane in &active {
                let mut arguments = [0; 4];
                for (to, from) in arguments.iter_mut().zip(&instruction.arguments) {
                    *to = values[from.index()][lane];
                }
                let arguments = &arguments[..instruction.arguments.len()];
                let address = || u64::from(arguments[0]) | u64::from(arguments[1]) << 32;
                values[value.index()][lane] = match instruction.op {
                    Op::Input(Input::Local(axis)) => places[lane].local[usize::from(axis)],
                    Op::Input(Input::Group(axis)) => places[lane].group[usize::from(axis)],
                    Op::LoadConstant { bank } => memory.constant(bank, arguments[0] & !3),
                    Op::Load { .. } if arguments[2] == 0 => 0,
                    Op::Load { bytes, signed } => {
                        let loaded = memory
                            .load(address(), bytes)
                            .ok_or_else(|| format!("no memory to read at {:#x}", address()))?;
                        let by = 32 - 8 * u32::from(bytes);
                        if signed { ((loaded << by) as i32 >> by) as u32 } else { loaded }
                    }
                    Op::Store { bytes } => {
                        if arguments[2] != 0 && !memory.store(address(), bytes, arguments[3]) {
                            return Err(format!("no memory to write at {:#x}", address()));
                        }
                        0
                    }
                    op => compute(op, arguments),
                };
            }
        }
        for &lane in &active {
            let to = match block.end {
                End::Exit => None,
                End::Jump(to) => Some(to),
                End::Branch(condition, yes, no) => {
                    Some(if values[condition.index()][lane] != 0 { yes } else { no })
                }
            };
            at[lane] = to;
            let Some(to) = to else { continue };
            let copies: Vec<(Value, u32)> = edge(program, now, to)
                .map(|(phi, argument)| (phi, values[argument.index()][lane]))
                .collect();
            for (phi, value) in copies {
                values[phi.index()][lane] = value;
            }
        }
    }
    Ok(())
}

/// The phis of `to` with the value that each gets from `from`. All of them happen at once.
pub(crate) fn edge(
    program: &Program,
    from: usize,
    to: usize,
) -> impl Iterator<Item = (Value, Value)> + '_ {
    let block = &program.blocks[to];
    let place = block.from.iter().position(|&block| block == from);
    let phis = block.instructions.iter().filter(|&&v| matches!(program.op(v), Op::Phi { .. }));
    phis.map(move |&phi| {
        (phi, program.arguments(phi)[place.expect("an edge is known on both sides")])
    })
}
