//! Runs the intermediate form in plain Rust, to compare a translation with. It is slow and simple.
//!
//! It shows whether a translation does what the intermediate form says. It cannot show that an instruction was read
//! rightly: only the console can.

use crate::ir::{End, Input, Op, Program, Reduction, Space, Value, Vote, compute};
use std::collections::BTreeMap;

/// Words of memory that is not global, by the space, the lane that owns it, and the address divided by 4.
pub type Words = BTreeMap<(Space, Option<usize>, u32), u32>;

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
/// as soon as they can. `words` is memory that is not global. What is not in it
/// is zero here, and on the console anything. `steps` is how many blocks may run before the program counts as one that never ends.
pub fn run(
    program: &Program,
    places: &[Place],
    memory: &mut dyn Memory,
    words: &mut Words,
    mut steps: usize,
) -> Result<(), String> {
    assert!(places.len() <= LANES, "at most {LANES} lanes");
    let mut all = program.blocks.iter().flat_map(|block| &block.instructions);
    if all.any(|&value| program.op(value).is_drawing()) {
        return Err("what draws and what reads textures cannot be run".into());
    }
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
            if together(program, value, &active, at.iter().flatten().count(), &mut values)? {
                continue;
            }
            for &lane in &active {
                let mut arguments = [0; 10];
                for (to, from) in arguments.iter_mut().zip(&instruction.arguments) {
                    *to = values[from.index()][lane];
                }
                let arguments = &arguments[..instruction.arguments.len()];
                let address = || u64::from(arguments[0]) | u64::from(arguments[1]) << 32;
                values[value.index()][lane] = match instruction.op {
                    Op::Input(Input::Local(axis)) => places[lane].local[usize::from(axis)],
                    Op::Input(Input::Group(axis)) => places[lane].group[usize::from(axis)],
                    Op::LoadConstant { bank } => memory.constant(bank, arguments[0] & !3),
                    Op::Input(Input::Lane) => lane as u32,
                    Op::Load { .. } | Op::Store { .. } | Op::Atomic { .. } if arguments[2] == 0 => {
                        0
                    }
                    Op::Load { space: Space::Global, bytes, signed } => {
                        let loaded = memory
                            .load(address(), bytes)
                            .ok_or_else(|| format!("no memory to read at {:#x}", address()))?;
                        extended(loaded, bytes, signed)
                    }
                    Op::Store { space: Space::Global, bytes } => {
                        if !memory.store(address(), bytes, arguments[3]) {
                            return Err(format!("no memory to write at {:#x}", address()));
                        }
                        0
                    }
                    Op::Atomic { space: Space::Global, atomic } => {
                        let old = memory.load(address(), 4);
                        let compare = arguments.get(4).copied().unwrap_or(0);
                        let new = old.map(|old| atomic.apply(old, arguments[3], compare));
                        old.filter(|_| memory.store(address(), 4, new.unwrap_or(0)))
                            .ok_or_else(|| format!("no memory to change at {:#x}", address()))?
                    }
                    Op::Load { space, bytes, signed } => {
                        let owner = (space == Space::Local).then_some(lane);
                        let word =
                            words.get(&(space, owner, arguments[0] / 4)).copied().unwrap_or(0);
                        extended(word >> (arguments[0] % 4 * 8), bytes, signed)
                    }
                    Op::Store { space, bytes } => {
                        let owner = (space == Space::Local).then_some(lane);
                        let word = words.entry((space, owner, arguments[0] / 4)).or_default();
                        let by = arguments[0] % 4 * 8;
                        let mask = extended(!0, bytes, false) << by;
                        *word = *word & !mask | arguments[3] << by & mask;
                        0
                    }
                    Op::Atomic { atomic, space } => {
                        let word = words.entry((space, None, arguments[0] / 4)).or_default();
                        let compare = arguments.get(4).copied().unwrap_or(0);
                        let new = atomic.apply(*word, arguments[3], compare);
                        std::mem::replace(word, new)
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

/// The lowest bytes as a word.
fn extended(value: u32, bytes: u8, signed: bool) -> u32 {
    let by = 32 - 8 * u32::from(bytes);
    if signed { ((value << by) as i32 >> by) as u32 } else { value << by >> by }
}

/// What the lanes do with each other. False for an instruction that each does alone.
fn together(
    program: &Program,
    value: Value,
    active: &[usize],
    running: usize,
    values: &mut [[u32; LANES]],
) -> Result<bool, String> {
    let instruction = &program.instructions[value.index()];
    let of = |at: usize, lane: usize| values[instruction.arguments[at].index()][lane];
    let part = |at: usize| active.iter().copied().filter(move |&lane| of(at, lane) != 0);
    let result: Vec<(usize, u32)> = match instruction.op {
        Op::Fence { .. } => Vec::new(),
        Op::Barrier if active.len() == running => Vec::new(),
        Op::Meet if active.len() == running => {
            let someone = active.iter().any(|&lane| of(0, lane) != 0);
            active.iter().map(|&lane| (lane, u32::from(someone))).collect()
        }
        Op::Barrier | Op::Meet => return Err("a lane waits for others that are elsewhere".into()),
        Op::Vote(vote) => {
            let mut said = part(1).map(|lane| of(0, lane) != 0);
            let result = match vote {
                Vote::All => said.all(|yes| yes),
                Vote::Any => said.any(|yes| yes),
                Vote::Same => {
                    let first = said.next();
                    said.all(|yes| Some(yes) == first)
                }
            };
            active.iter().map(|&lane| (lane, u32::from(result && of(1, lane) != 0))).collect()
        }
        Op::SameWord => {
            let mut words = part(1).map(|lane| of(0, lane));
            let first = words.next();
            let result = words.all(|word| Some(word) == first);
            active.iter().map(|&lane| (lane, u32::from(result && of(1, lane) != 0))).collect()
        }
        Op::Reduce(reduction) => {
            let words = part(1).map(|lane| of(0, lane));
            let result = match reduction {
                Reduction::Sum => words.fold(0, u32::wrapping_add),
                Reduction::Min { signed: false } => words.min().unwrap_or(0),
                Reduction::Max { signed: false } => words.max().unwrap_or(0),
                Reduction::Min { signed: true } => words.min_by_key(|&x| x as i32).unwrap_or(0),
                Reduction::Max { signed: true } => words.max_by_key(|&x| x as i32).unwrap_or(0),
                Reduction::And => words.fold(!0, |a, b| a & b),
                Reduction::Or => words.fold(0, |a, b| a | b),
                Reduction::Xor => words.fold(0, |a, b| a ^ b),
            };
            active.iter().map(|&lane| (lane, if of(1, lane) != 0 { result } else { 0 })).collect()
        }
        Op::Ballot => {
            let bits: u32 = part(1).filter(|&lane| of(0, lane) != 0).map(|lane| 1 << lane).sum();
            active.iter().map(|&lane| (lane, if of(1, lane) != 0 { bits } else { 0 })).collect()
        }
        Op::Shuffle => {
            let from = |lane| of(1, lane) as usize % LANES;
            if let Some(lane) = part(2).find(|&lane| !part(2).any(|other| other == from(lane))) {
                return Err(format!("lane {lane} reads lane {}, which takes no part", from(lane)));
            }
            active
                .iter()
                .map(|&lane| (lane, if of(2, lane) != 0 { of(0, from(lane)) } else { 0 }))
                .collect()
        }
        Op::Hmma { depth, f32_acc, word } => {
            if active.len() != LANES {
                return Err("HMMA requires all 32 lanes active".into());
            }
            let unpack = |bits: u32| -> [f32; 2] {
                [half_to_f32((bits & 0xffff) as u16), half_to_f32((bits >> 16) as u16)]
            };
            let mut out = Vec::with_capacity(LANES);
            for &lane in active {
                let mut acc = if f32_acc {
                    [
                        f32::from_bits(of(6, lane)),
                        f32::from_bits(of(7, lane)),
                        f32::from_bits(of(8, lane)),
                        f32::from_bits(of(9, lane)),
                    ]
                } else {
                    let c0 = unpack(of(6, lane));
                    let c1 = unpack(of(7, lane));
                    [c0[0], c0[1], c1[0], c1[1]]
                };
                let row_base = lane & 28;
                let col_base = (lane & 3) << 3;
                let groups = if depth == 8 { 1 } else { 2 };
                for group in 0..groups {
                    for comp in 0..4 {
                        let b_words = [
                            unpack(of(4 + group, col_base + comp)),
                            unpack(of(4 + group, col_base + comp + 4)),
                        ];
                        for row in 0..2 {
                            let a_pair = unpack(of(row + group * 2, row_base + comp));
                            for col in 0..2 {
                                for half in 0..2 {
                                    acc[row * 2 + col] = a_pair[half]
                                        .mul_add(b_words[col][half], acc[row * 2 + col]);
                                }
                            }
                        }
                    }
                    if !f32_acc {
                        for v in &mut acc {
                            *v = half_to_f32(f32_to_half(*v));
                        }
                    }
                }
                let result_word = if f32_acc {
                    acc[usize::from(word)].to_bits()
                } else {
                    let row = usize::from(word);
                    let lo = u32::from(f32_to_half(acc[row * 2]));
                    let hi = u32::from(f32_to_half(acc[row * 2 + 1]));
                    lo | (hi << 16)
                };
                out.push((lane, result_word));
            }
            out
        }
        _ => return Ok(false),
    };
    for (lane, result) in result {
        values[value.index()][lane] = result;
    }
    Ok(true)
}

/// Converts an IEEE 754 binary16 bit pattern to f32.
fn half_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exp = u32::from((bits >> 10) & 0x1f);
    let mant = u32::from(bits & 0x3ff);
    let f32_bits = match exp {
        0 => {
            if mant == 0 {
                sign
            } else {
                let mut e = 127 - 14;
                let mut m = mant;
                while m & 0x400 == 0 {
                    m <<= 1;
                    e -= 1;
                }
                sign | (e << 23) | ((m & 0x3ff) << 13)
            }
        }
        31 => sign | 0x7f80_0000 | (mant << 13),
        _ => sign | ((exp + 112) << 23) | (mant << 13),
    };
    f32::from_bits(f32_bits)
}

/// Rounds an f32 to IEEE 754 binary16 (ties-to-even).
fn f32_to_half(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let mag = bits & 0x7fff_ffff;
    if mag >= 0x7f80_0000 {
        return sign | if mag > 0x7f80_0000 { 0x7e00 } else { 0x7c00 };
    }
    if mag >= 0x4780_0000 {
        return sign | 0x7c00;
    }
    if mag < 0x3880_0000 {
        let scaled = (f32::from_bits(mag) * 16_777_216.0).round_ties_even() as u32;
        return sign | (scaled.min(0x400) as u16);
    }
    let tie = (mag >> 13) & 1;
    let rounded = (mag + 0xfff + tie) & !0x1fff;
    if rounded >= 0x4780_0000 {
        return sign | 0x7c00;
    }
    let exp = ((rounded >> 23) - 112) as u16;
    let mant = ((rounded >> 13) & 0x3ff) as u16;
    sign | (exp << 10) | mant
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
