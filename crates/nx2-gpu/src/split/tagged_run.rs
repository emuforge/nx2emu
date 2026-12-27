//! A macro that is only followed, to see where some of its words go (`RunTagged` in `video_core/nx2_list_indirect.h` (upstream reference)).
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Different from the C++: a macro that moves data between memory and its own ends the run as failed, as what that does is not
// followed; a register that was not written is 0; and what a macro can read ([`Reads`]) is told from the operands alone.

use std::collections::HashSet;

use nx2_jit::macros::Instruction;

use crate::gpu::MACRO_REGISTERS_START;
use crate::macro_engine::MOVES_DATA;
use crate::mme::DATA_WORDS;

/// A number, and whether it is one of the words that are followed, unchanged.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Word {
    pub value: u32,
    pub is_tagged: bool,
}

const fn plain(value: u32) -> Word {
    Word { value, is_tagged: false }
}

/// Where a word went: a method, or a place in the macros' memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Write {
    pub to: u32,
    pub word: Word,
}

/// All that a call does, in its order.
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct TaggedRun {
    pub methods: Vec<Write>,
    pub data: Vec<Write>,
}

fn last(writes: &[Write], at: u32) -> Option<Word> {
    writes.iter().rev().find(|write| write.to == at).map(|write| write.word)
}

/// `RunTagged`: follows the macro at `start` with `parameters`. `None` when a tagged word goes anywhere but into a register, the
/// macros' memory or a method's argument, unchanged, or when the call does something that is not allowed. Otherwise the call
/// takes the same way whatever the tagged words are.
pub(crate) fn run(
    code: &[u32],
    start: u32,
    parameters: &[Word],
    data: impl Fn(u32) -> Word,
    register: impl Fn(u32) -> Word,
) -> Option<TaggedRun> {
    let code = code.as_chunks::<3>().0;
    let mut run = TaggedRun::default();
    let mut parameters = parameters.iter();
    let mut registers = [Word::default(); 24];
    let (mut carry, mut method, mut step) = (0, 0, 0);
    let mut pc = start;
    let (mut again, mut first, mut end_of_loop) = (0, 0, 0);
    let mut is_ending = false;
    for _ in 0..1_000_000 {
        let it = Instruction::new(*code.get(pc as usize)?);
        let mut load = [Word::default(); 2];
        for i in 0..2 {
            if it.loads(i) {
                load[i as usize] = *parameters.next()?;
            }
        }
        let signed = |imm: u32| plain(imm as u16 as i16 as u32);
        let get = |from: u32, lane: usize| {
            Some(match from {
                0..24 => registers[from as usize],
                24 => plain(0),
                25 => signed(it.imm[lane]),
                26 => signed(it.imm[1 - lane]),
                27 => plain(it.imm[0] << 16 | it.imm[1]),
                28 | 29 => load[from as usize - 28],
                _ => return None,
            })
        };
        let mask = if it.mode == 0 {
            15
        } else {
            let predicate = get(it.predicate, 0)?;
            if predicate.is_tagged {
                return None;
            }
            it.mask(predicate.value != 0)
        };
        let mut operands = [(plain(0), plain(0)); 2];
        for lane in 0..2 {
            if mask >> lane & 1 == 1 {
                operands[lane] = (get(it.a[lane], lane)?, get(it.b[lane], lane)?);
            }
        }
        let mut next = pc.wrapping_add(1);
        let (mut stays, mut stops) = (false, false);
        let mut results = [plain(0); 2];
        for lane in 0..2 {
            if mask >> lane & 1 == 0 {
                continue;
            }
            let (a, b) = operands[lane];
            let (x, y, imm) = (a.value, b.value, it.imm[lane]);
            let is_tagged = a.is_tagged || b.is_tagged;
            // One that goes through unchanged: the other operand does nothing.
            let moved = |nothing: u32, both_ways: bool| match (a.is_tagged, b.is_tagged) {
                (true, false) if y == nothing => Some(a),
                (false, true) if both_ways && x == nothing => Some(b),
                _ => None,
            };
            let holds = |op: u32| match op {
                17 | 25 => (x as i32) < y as i32,
                18 | 26 => x < y,
                19 | 27 => x as i32 <= y as i32,
                20 | 28 => x <= y,
                _ => x == y,
            };
            let op = it.op[lane];
            let result = match op {
                0 | 2 if is_tagged => {
                    carry = 0;
                    moved(0, op == 0)?
                }
                1 | 3 if is_tagged => match carry {
                    0 => moved(0, op == 1)?,
                    _ => return None,
                },
                9..=11 if is_tagged => match (b.is_tagged, y & 31) {
                    (false, 0) => a,
                    _ => return None,
                },
                12 if is_tagged => moved(!0, true)?,
                14 | 15 if is_tagged => moved(0, true)?,
                // Merging no bits leaves the first.
                16 if is_tagged => match (b.is_tagged, imm >> 5 & 31, imm >> 10 & 63) {
                    (false, 0, 0..32) => a,
                    _ => return None,
                },
                // What goes into the macros' memory. Where to is the first.
                31 if a.is_tagged || x as usize >= DATA_WORDS => return None,
                31 => {
                    run.data.push(Write { to: x, word: b });
                    plain(0)
                }
                5 | 24 => match op {
                    5 => plain(carry),
                    _ => {
                        next = pc.wrapping_add(imm & 0x7fff);
                        plain(0)
                    }
                },
                _ if is_tagged => return None,
                0 => {
                    let (sum, over) = x.overflowing_add(y);
                    carry = u32::from(over);
                    plain(sum)
                }
                1 => plain(x.wrapping_add(y).wrapping_add(carry)),
                2 => {
                    let (rest, under) = x.overflowing_sub(y);
                    carry = u32::from(under);
                    plain(rest)
                }
                3 => plain(x.wrapping_sub(y).wrapping_sub(carry)),
                4 | 6 => {
                    let product = match op {
                        4 => (i64::from(x as i32) * i64::from(y as i32)) as u64,
                        _ => u64::from(x) * u64::from(y),
                    };
                    carry = (product >> 32) as u32;
                    plain(product as u32)
                }
                7 if x == 0x1000 => plain(0),
                7 => return None,
                8 => plain(x.leading_zeros()),
                9 => plain(x << (y & 31)),
                10 => plain(x >> (y & 31)),
                11 => plain((x as i32 >> (y & 31)) as u32),
                12 => plain(x & y),
                13 => plain(!(x & y)),
                14 => plain(x | y),
                15 => plain(x ^ y),
                16 => {
                    let (to, count, from) = (imm >> 10 & 63, imm >> 5 & 31, imm & 31);
                    if to >= 32 {
                        return None;
                    }
                    let bits = (1 << count) - 1;
                    plain(x & !(bits << to) | (y >> from & bits) << to)
                }
                17..=21 => plain(0_u32.wrapping_sub(u32::from(holds(op)))),
                22 => {
                    let at = x.wrapping_add(y) & 0xffff;
                    last(&run.methods, at).unwrap_or_else(|| register(at))
                }
                23 if again != 0 || imm < 2 => return None,
                23 => {
                    if x == 0 {
                        next = pc.wrapping_add(imm);
                    } else {
                        (again, first, end_of_loop) = (x - 1, pc + 1, pc.wrapping_add(imm - 1));
                    }
                    plain(0)
                }
                25..=29 => {
                    if holds(op) == (imm >> 15 == 1) {
                        match it.branch(lane) {
                            None => stops = true,
                            Some(offset) => {
                                next = pc.wrapping_add_signed(offset);
                                stays = imm >> 14 & 1 == 1;
                            }
                        }
                    }
                    plain(0)
                }
                30 if x as usize >= DATA_WORDS => return None,
                30 => last(&run.data, x).unwrap_or_else(|| data(x)),
                _ => return None,
            };
            results[lane] = result;
            match it.to[lane] {
                to @ 0..24 => registers[to as usize] = result,
                24 => {}
                _ => return None,
            }
        }
        let output = |from: u32| {
            Some(match from {
                1 | 2 => results[from as usize - 1],
                3 | 4 => load[from as usize - 3],
                5 | 6 => plain(it.imm[from as usize - 5]),
                8 | 9 => plain(it.imm[from as usize - 8] >> 12),
                10 => plain(it.imm[0] << 16 | it.imm[1]),
                _ => return None,
            })
        };
        for lane in 0..2 {
            if mask >> (2 + lane) & 1 == 0 {
                continue;
            }
            if it.method[lane] != 0 {
                let to = output(it.method[lane])?;
                if to.is_tagged {
                    return None;
                }
                (method, step) = (to.value & 0xfff, to.value >> 12 & 15);
            }
            if it.emit[lane] != 0 {
                let word = output(it.emit[lane])?;
                let is_known =
                    |method: usize| method < MACRO_REGISTERS_START && !MOVES_DATA.contains(&method);
                if !is_known(method as usize) {
                    return None;
                }
                run.methods.push(Write { to: method, word });
                method += step;
            }
        }
        if is_ending || stops {
            return Some(run);
        }
        is_ending = it.end && !stays;
        if again > 0 && pc == end_of_loop {
            again -= 1;
            next = first;
        }
        pc = next;
    }
    None
}

/// What a macro can read of registers and of the macros' memory. `None`: an address that it computes.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Reads {
    pub data: Option<Vec<u32>>,
    pub registers: Option<Vec<u32>>,
}

impl Reads {
    /// `AnalyzeEffects`, for these two. All instructions that a call can come to are looked at.
    pub fn of(code: &[u32], start: u32) -> Self {
        let code = code.as_chunks::<3>().0;
        let mut reads = Self { data: Some(Vec::new()), registers: Some(Vec::new()) };
        // With each, whether the one before it was the end.
        let mut seen = HashSet::from([(start, false)]);
        let mut left = vec![(start, false)];
        while let Some((pc, is_last)) = left.pop() {
            let Some(words) = code.get(pc as usize) else { continue };
            let it = Instruction::new(*words);
            let mut next = vec![pc + 1];
            let mut stays = false;
            for lane in 0..2 {
                let known = |from: u32| match from {
                    24 => Some(0),
                    25 => Some(it.imm[lane] as u16 as i16 as u32),
                    26 => Some(it.imm[1 - lane] as u16 as i16 as u32),
                    27 => Some(it.imm[0] << 16 | it.imm[1]),
                    _ => None,
                };
                let (x, y) = (known(it.a[lane]), known(it.b[lane]));
                let note = |list: &mut Option<Vec<u32>>, at: Option<u32>| match (&mut *list, at) {
                    (Some(list), Some(at)) => list.push(at),
                    _ => *list = None,
                };
                match it.op[lane] {
                    22 => {
                        let at = x.zip(y).map(|(x, y)| x.wrapping_add(y) & 0xffff);
                        note(&mut reads.registers, at);
                    }
                    30 => note(&mut reads.data, x),
                    // The end of a loop goes to what is behind its beginning, which is seen in any case.
                    23 => next.push(pc.wrapping_add(it.imm[lane])),
                    24 => next.push(pc.wrapping_add(it.imm[lane] & 0x7fff)),
                    25..=29 => {
                        next.extend(it.branch(lane).map(|by| pc.wrapping_add_signed(by)));
                        stays |= it.imm[lane] >> 14 & 1 == 1;
                    }
                    _ => {}
                }
            }
            if is_last {
                continue;
            }
            for pc in next {
                let ways = [Some(it.end), (it.end && stays).then_some(false)];
                for step in ways.into_iter().flatten().map(|is_last| (pc, is_last)) {
                    if seen.insert(step) {
                        left.push(step);
                    }
                }
            }
        }
        reads
    }
}
