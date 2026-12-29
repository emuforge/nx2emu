//! Which instructions go into one block: those that follow each other when the program runs, across jumps.

use std::collections::{BTreeMap, BTreeSet};

use nx2_cpu::{Op, decode};

use crate::translate::{LONGEST, bit, bits, can_fault, sign_extend, supported};

/// Conditional jumps in one block. Behind many of them it is seldom reached.
pub const JUMPS: usize = 12;
/// How far a jump's target is looked at for whether it needs the flags.
const AHEAD: usize = 8;

/// What earlier runs have shown.
#[derive(Default)]
pub struct Usual {
    /// Which way conditional jumps mostly go, by their addresses: whether they are taken.
    pub taken: BTreeMap<u64, bool>,
    /// The instructions that had small operands which are to be zero.
    pub small: BTreeSet<u64>,
}

#[derive(Clone, Copy)]
pub struct Step {
    pub pc: u64,
    pub word: u32,
    pub op: Op,
    /// Whether the guest's flags are needed where a conditional jump leaves the block.
    pub flags: bool,
    /// The block goes on where the conditional jump goes, and is left when it is not taken.
    pub follows: bool,
    /// See [`Usual::small`].
    pub small: bool,
    /// Compile-time constant value for an immutable read-only 64-bit load (`LDR Xt, [Xn, #off]`),
    /// or resolved constant branch target for a `BR`/`BLR` through a read-only GOT/PLT slot.
    pub const_u64: Option<u64>,
}

/// The instructions of a block.
#[derive(Clone, Default)]
pub struct Trace {
    pub steps: Vec<Step>,
    /// Whether the guest's flags are needed behind it.
    pub flags: bool,
    /// The code that it depends on: addresses, and bytes.
    pub parts: Vec<(u64, u64)>,
    /// It has a conditional jump of which nobody knows yet which way it mostly goes.
    pub unknown: bool,
    /// The flags are always needed.
    pub exact: bool,
}

/// Where a jump goes whose target is in its word, and whether it has a condition.
pub fn jump(step: &Step) -> Option<(u64, bool)> {
    let word = step.word;
    let to = |field, size| step.pc.wrapping_add_signed(sign_extend(field, size) << 2);
    match step.op {
        Op::B => Some((to(bits(word, 0, 26), 26), false)),
        Op::BCond => Some((to(bits(word, 5, 19), 19), bits(word, 0, 4) < 14)),
        Op::Cbz => Some((to(bits(word, 5, 19), 19), true)),
        Op::Tbz => Some((to(bits(word, 5, 14), 14), true)),
        _ => None,
    }
}

/// Bitmask of guest GPRs (`X0..X30`) that `op` / `word` may write.
fn written_gpr_mask(op: Op, word: u32) -> u32 {
    let rd = bits(word, 0, 5);
    let rn = bits(word, 5, 5);
    let rt2 = bits(word, 10, 5);
    let rs = bits(word, 16, 5);
    let reg_bit = |r: u32| if r < 31 { 1u32 << r } else { 0 };
    match op {
        // Pure control/hint/compare/store-without-writeback/SIMD-without-GPR-write ops.
        Op::Hint
        | Op::Clrex
        | Op::Barrier
        | Op::Cfinv
        | Op::Xaflag
        | Op::Axflag
        | Op::DcZva
        | Op::DcClean
        | Op::IcIvau
        | Op::Msr
        | Op::Prfm
        | Op::Rmif
        | Op::Setf
        | Op::CondCmp
        | Op::Fcmp
        | Op::Fccmp
        | Op::Stlr
        | Op::BCond
        | Op::Cbz
        | Op::Tbz
        | Op::LdrLitSimd
        | Op::LdStSimdUnscaled
        | Op::LdStSimdReg
        | Op::LdStSimdUnsigned => 0,
        Op::B => {
            if bit(word, 31) {
                1u32 << 30
            } else {
                0
            }
        }
        Op::BranchReg => {
            if bits(word, 21, 2) == 1 {
                1u32 << 30
            } else {
                0
            }
        }
        Op::Svc | Op::Brk => u32::MAX,
        Op::LdStUnsigned | Op::LdStUnscaled | Op::LdStReg => {
            if bits(word, 22, 2) != 0 {
                reg_bit(rd)
            } else {
                0
            }
        }
        Op::Pair => {
            let load = bit(word, 22);
            let writeback = bits(word, 23, 2) != 2;
            (if load { reg_bit(rd) | reg_bit(rt2) } else { 0 })
                | (if writeback { reg_bit(rn) } else { 0 })
        }
        Op::PairSimd => {
            if bits(word, 23, 2) != 2 {
                reg_bit(rn)
            } else {
                0
            }
        }
        Op::LdStIndexed | Op::Ldra => reg_bit(rd) | reg_bit(rn),
        Op::LdStSimdIndexed | Op::Structures | Op::StructureElement | Op::Stg | Op::Stgp => {
            reg_bit(rn)
        }
        Op::Ldxp => reg_bit(rd) | reg_bit(rt2),
        Op::Stxr | Op::Stxp | Op::Cas => reg_bit(rs),
        Op::Casp => reg_bit(rs) | reg_bit(rs + 1),
        // Scalar/vector FP & ASIMD ops that never write a GPR (unlike FmovGen/FcvtInt/FcvtFixed/Umov/Smov).
        Op::FmovReg
        | Op::FabsScalar
        | Op::FnegScalar
        | Op::FsqrtScalar
        | Op::Fcvt
        | Op::FrintScalar
        | Op::FmulScalar
        | Op::FdivScalar
        | Op::FaddScalar
        | Op::FsubScalar
        | Op::FmaxScalar
        | Op::FminScalar
        | Op::FmaxnmScalar
        | Op::FminnmScalar
        | Op::FnmulScalar
        | Op::FmaddScalar
        | Op::Fcsel
        | Op::FmovImm
        | Op::CvtfInt
        | Op::CvtfFixed
        | Op::ModifiedImm
        | Op::InsGeneral
        | Op::InsElement
        | Op::DupScalar
        | Op::Cvtf
        | Op::CvtfFixedVector
        | Op::FcvtFixedVector
        | Op::Fadd
        | Op::Fsub
        | Op::Fmul
        | Op::Fdiv
        | Op::Fmax
        | Op::Fmin
        | Op::Fmaxnm
        | Op::Fminnm
        | Op::FmulElement
        | Op::Fmla
        | Op::Fmls
        | Op::FmlaFmlsElement
        | Op::Fmulx
        | Op::FmulxElement
        | Op::Fcmeq
        | Op::Fcmge
        | Op::Fcmgt
        | Op::Facge
        | Op::Facgt
        | Op::Fabs
        | Op::Fneg
        | Op::Fsqrt
        | Op::FcmgtZero
        | Op::FcmgeZero
        | Op::FcmeqZero
        | Op::FcmleZero
        | Op::FcmltZero
        | Op::Fcvtl
        | Op::Fcvtn
        | Op::FaddpScalar
        | Op::FmaxpScalar
        | Op::FmaxnmpScalar
        | Op::FmaxAcross
        | Op::FmaxnmAcross
        | Op::FaddPair
        | Op::FmaxPair
        | Op::FminPair
        | Op::FmaxnmPair
        | Op::FminnmPair
        | Op::Fabd
        | Op::Frintn
        | Op::Frintp
        | Op::Frintm
        | Op::Frintz
        | Op::Frinta
        | Op::Frintx
        | Op::Frinti
        | Op::Fcvtzs
        | Op::Fcvtns
        | Op::Fcvtps
        | Op::Fcvtms
        | Op::Fcvtas
        | Op::Frsqrte
        | Op::Frecpe
        | Op::Frsqrts
        | Op::Frecps => 0,
        // All remaining ALU, load, conversion-to-GPR, and vector-to-GPR ops only write Rd (bits 0..5).
        _ => reg_bit(rd),
    }
}

/// Whether an instruction can write `X30` (the link register).
fn may_write_link(op: Op, word: u32) -> bool {
    (written_gpr_mask(op, word) >> 30) & 1 != 0
}

pub fn reads_flags(op: Op) -> bool {
    matches!(op, Op::AdcSbc | Op::BCond | Op::CondCmp | Op::CondSel | Op::Fccmp | Op::Fcsel)
}

pub fn writes_flags(op: Op, word: u32) -> bool {
    match op {
        Op::AdcSbc | Op::AddSubImm | Op::AddSubShift | Op::AddSubExt => bit(word, 29),
        Op::LogicImm | Op::LogicShift => bits(word, 29, 2) == 3,
        _ => matches!(op, Op::CondCmp | Op::Fccmp | Op::Fcmp),
    }
}

impl Trace {
    /// The block at `pc`, along the `usual` way. `word` reads the program, `read_ro_u64` reads an
    /// immutable 8-byte value from a read-only page (for GOT/PLT folding), and `allowed` can leave
    /// an instruction out. With `exact`, the flags are always needed.
    pub fn new(
        pc: u64,
        word: impl Fn(u64) -> Option<u32>,
        read_ro_u64: impl Fn(u64) -> Option<u64>,
        allowed: impl Fn(Op, u32) -> bool,
        exact: bool,
        usual: &Usual,
    ) -> Self {
        let mut trace = Self { exact, ..Self::default() };
        let (mut at, mut jumps, mut link) = (pc, 0, None);
        let mut known_gpr: [Option<u64>; 31] = [None; 31];
        while trace.steps.len() < LONGEST {
            let Some(word_here) = word(at) else { break };
            let Some(op) = supported(word_here).filter(|&op| allowed(op, word_here)) else {
                break;
            };
            let mut step = Step {
                pc: at,
                word: word_here,
                op,
                flags: true,
                follows: false,
                small: usual.small.contains(&at),
                const_u64: None,
            };
            trace.depends(at, 4);
            let next = at.wrapping_add(4);
            let known = |target: u64| trace.steps.iter().any(|s| s.pc == target) || target == at;
            at = match (op, jump(&step)) {
                (_, Some((target, false))) => {
                    if op == Op::B && bit(word_here, 31) {
                        link = Some(next);
                        known_gpr[30] = Some(next);
                    }
                    let end =
                        known(target) || i32::try_from(target.wrapping_sub(pc) as i64).is_err();
                    trace.steps.push(step);
                    if end {
                        at = target;
                        break;
                    }
                    target
                }
                (_, Some((target, true))) => {
                    let taken = usual.taken.get(&at).copied();
                    // One to the start of the block makes it a loop.
                    let again = target == pc && taken != Some(false);
                    step.follows = taken == Some(true) && !again;
                    let (way, out) = if step.follows { (target, next) } else { (next, target) };
                    let end = step.follows && known(way);
                    trace.unknown |= taken.is_none() && !again;
                    step.flags = exact || trace.needs_flags(out, &word);
                    trace.steps.push(step);
                    jumps += 1;
                    // One back is mostly taken, and what is behind it seldom reached.
                    if again || end || jumps == JUMPS || taken.is_none() && target <= at {
                        at = way;
                        break;
                    }
                    way
                }
                // Direct BR / BLR through a known read-only GOT/PLT target (e.g. RELRO PLT stub).
                (Op::BranchReg, _)
                    if bits(word_here, 21, 2) <= 1
                        && (bits(word_here, 5, 5) as usize) < 31
                        && let Some(target) = known_gpr[bits(word_here, 5, 5) as usize]
                        && word(target).is_some() =>
                {
                    step.const_u64 = Some(target);
                    if bits(word_here, 21, 2) == 1 {
                        link = Some(next);
                        known_gpr[30] = Some(next);
                    }
                    let end =
                        known(target) || i32::try_from(target.wrapping_sub(pc) as i64).is_err();
                    trace.steps.push(step);
                    if end {
                        at = target;
                        break;
                    }
                    target
                }
                // RET to a call in this block.
                (Op::BranchReg, _) if bits(word_here, 21, 2) == 2 && link.is_some() => {
                    let returns = !bit(word_here, 11) && bits(word_here, 5, 5) == 30;
                    trace.steps.push(step);
                    let Some(target) = link.take().filter(|_| returns) else {
                        trace.flags = true;
                        return trace;
                    };
                    target
                }
                (Op::BranchReg | Op::Svc | Op::Brk, _) => {
                    trace.steps.push(step);
                    trace.flags = true;
                    return trace;
                }
                _ => {
                    // Propagate compile-time constant addresses & immutable RO 64-bit loads (e.g.
                    // `ADRP X16; LDR X17, [X16, #off]; ADD X16, ...; BR X17` PLT stubs).
                    match op {
                        Op::Adr => {
                            let d = bits(word_here, 0, 5) as usize;
                            if d < 31 {
                                let offset = sign_extend(
                                    bits(word_here, 5, 19) << 2 | bits(word_here, 29, 2),
                                    21,
                                );
                                let addr = if bit(word_here, 31) {
                                    (at & !0xfff).wrapping_add_signed(offset << 12)
                                } else {
                                    at.wrapping_add_signed(offset)
                                };
                                known_gpr[d] = Some(addr);
                            }
                        }
                        Op::AddSubImm => {
                            let (wide, sub) = (bit(word_here, 31), bit(word_here, 30));
                            let (d, n) =
                                (bits(word_here, 0, 5) as usize, bits(word_here, 5, 5) as usize);
                            if d < 31 {
                                if wide
                                    && n < 31
                                    && let Some(base) = known_gpr[n]
                                {
                                    let imm = u64::from(bits(word_here, 10, 12))
                                        << (12 * bits(word_here, 22, 1));
                                    known_gpr[d] = Some(if sub {
                                        base.wrapping_sub(imm)
                                    } else {
                                        base.wrapping_add(imm)
                                    });
                                } else {
                                    known_gpr[d] = None;
                                }
                            }
                        }
                        Op::LogicShift
                            if bit(word_here, 31)
                                && bits(word_here, 29, 2) == 1
                                && !bit(word_here, 21)
                                && bits(word_here, 5, 5) == 31
                                && bits(word_here, 10, 6) == 0 =>
                        {
                            let (d, m) =
                                (bits(word_here, 0, 5) as usize, bits(word_here, 16, 5) as usize);
                            if d < 31 {
                                known_gpr[d] = if m < 31 { known_gpr[m] } else { Some(0) };
                            }
                        }
                        Op::LdStUnsigned
                            if bits(word_here, 30, 2) == 3 && bits(word_here, 22, 2) == 1 =>
                        {
                            let (d, n) =
                                (bits(word_here, 0, 5) as usize, bits(word_here, 5, 5) as usize);
                            let off = u64::from(bits(word_here, 10, 12)) << 3;
                            if d < 31
                                && n < 31
                                && let Some(base) = known_gpr[n]
                                && let Some(val) = read_ro_u64(base.wrapping_add(off))
                            {
                                trace.depends(base.wrapping_add(off), 8);
                                step.const_u64 = Some(val);
                                known_gpr[d] = Some(val);
                            } else if d < 31 {
                                known_gpr[d] = None;
                            }
                        }
                        _ => {
                            let mut mask = written_gpr_mask(op, word_here) & 0x7fff_ffff;
                            while mask != 0 {
                                let r = mask.trailing_zeros() as usize;
                                known_gpr[r] = None;
                                mask &= mask - 1;
                            }
                        }
                    }
                    trace.steps.push(step);
                    if may_write_link(op, word_here) {
                        link = None;
                    }
                    next
                }
            };
        }
        trace.flags = exact || trace.needs_flags(at, &word);
        trace
    }

    fn depends(&mut self, at: u64, size: u64) {
        match self.parts.last_mut() {
            Some((start, length)) if *start + *length == at => *length += size,
            _ => self.parts.push((at, size)),
        }
    }

    /// Whether the flags can be read from `at` on before they are written.
    fn needs_flags(&mut self, at: u64, word: impl Fn(u64) -> Option<u32>) -> bool {
        for n in 0..AHEAD {
            let at = at.wrapping_add(4 * n as u64);
            let Some(word) = word(at) else { return true };
            // What is not translated can do anything with them.
            let Some(op) = decode(word).filter(|_| supported(word).is_some()) else { return true };
            // An access can fault, and then they are seen.
            if reads_flags(op) || can_fault(op) || crate::translate::ends_a_block(op) {
                return true;
            }
            self.parts.push((at, 4));
            if writes_flags(op, word) {
                return false;
            }
        }
        true
    }
}
