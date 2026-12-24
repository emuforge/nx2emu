//! Blocks for a comparison of the recompiler with the interpreter, and the comparison.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;

use nx2_cpu::{Cpu, Exit, Interpreter, Op, ThreadContext, decode, patterns};
use nx2_jit::Jit;
use nx2_mem::{AddressSpace, Permission, PhysicalMemory};
use nx2_types::{Clock, PAGE_SIZE, PAddr, VAddr};

/// Time that stands still.
pub struct Still;
impl Clock for Still {
    fn ticks(&self) -> u64 {
        0
    }
    fn unix_seconds(&self) -> i64 {
        0
    }
}

pub struct Block {
    pub words: Vec<u32>,
    pub before: ThreadContext,
    /// Addresses, and what is there.
    pub pages: Vec<(u64, Vec<u8>)>,
}

struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let z = (self.0 ^ self.0 >> 30).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let z = (z ^ z >> 27).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ z >> 31
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}

/// What the made blocks have, and what ends them.
const INSIDE: &[Op] = &[
    Op::LogicShift,
    Op::AddSubShift,
    Op::LogicImm,
    Op::LdStIndexed,
    Op::Bitfield,
    Op::LdStUnsigned,
    Op::AddSubImm,
    Op::Pair,
    Op::LdStReg,
    Op::CondCmp,
    Op::Madd,
    Op::ShiftReg,
    Op::Clz,
    Op::Rbit,
    Op::MovWide,
    Op::Adr,
    Op::Div,
    Op::CondSel,
    Op::MulHigh,
    Op::MaddLong,
    Op::LdStUnscaled,
    Op::AddSubExt,
    Op::Extr,
    Op::Hint,
    Op::Prfm,
    Op::AddSubImm,
    Op::CondSel,
    Op::Ldar,
    Op::Stlr,
    Op::Mrs,
    Op::Rev,
    Op::Barrier,
    Op::LdStSimdIndexed,
    Op::LdStSimdReg,
    Op::LdStSimdUnscaled,
    Op::LdStSimdUnsigned,
    Op::PairSimd,
    Op::ModifiedImm,
    Op::InsGeneral,
    Op::InsElement,
    Op::Umov,
    Op::DupScalar,
    Op::DupGeneral,
    Op::DupElement,
    Op::Logic,
    Op::FmovReg,
    Op::FmovImm,
    Op::FmovGen,
    Op::FabsScalar,
    Op::FnegScalar,
    Op::FaddScalar,
    Op::FsubScalar,
    Op::FmulScalar,
    Op::FnmulScalar,
    Op::FdivScalar,
    Op::FsqrtScalar,
    Op::FmaddScalar,
    Op::Fcmp,
    Op::Fcsel,
    Op::Fcvt,
    Op::CvtfInt,
    Op::FcvtInt,
    Op::Cvtf,
    Op::Fadd,
    Op::Fsub,
    Op::Fmul,
    Op::Fmla,
    Op::Fmls,
    Op::FmulElement,
    Op::FmlaFmlsElement,
    Op::FrintScalar,
    Op::AddSub,
    Op::Cmgt,
    Op::Cmge,
    Op::CmtstCmeq,
    Op::CmgtCmgeZero,
    Op::CmeqCmleZero,
    Op::CmltZero,
    Op::AbsNeg,
    Op::Not,
    Op::Cnt,
    Op::Rev64,
    Op::Rev32Vector,
    Op::Rev16Vector,
    Op::AddpScalar,
    Op::Xtn,
    Op::Shll,
    Op::Uzp,
    Op::Trn,
    Op::Zip,
    Op::Ext,
    Op::MaxInt,
    Op::MinInt,
    Op::Abd,
    Op::Aba,
    Op::ShrImm,
    Op::SraImm,
    Op::ShlSli,
    Op::Shll2,
    Op::AddSubLong,
    Op::AddSubWide,
    Op::Mull,
    Op::MlalMlsl,
    Op::MulElement,
    Op::MlaMlsElement,
    Op::Mul,
    Op::MlaMls,
    Op::AddPair,
    Op::AddAcross,
    Op::Shl,
    Op::AddLongAcross,
    Op::Shrn,
    Op::Table,
    Op::Structures,
    Op::StructureElement,
    Op::FmaxScalar,
    Op::FminScalar,
    Op::FmaxnmScalar,
    Op::FminnmScalar,
    Op::Fccmp,
    Op::Fmax,
    Op::Fmin,
    Op::Fmaxnm,
    Op::Fminnm,
    Op::Fdiv,
    Op::Fsqrt,
    Op::Fcmeq,
    Op::Fcmge,
    Op::Fcmgt,
    Op::Facge,
    Op::Facgt,
    Op::Fabs,
    Op::Fneg,
    Op::FcmgtZero,
    Op::FcmgeZero,
    Op::FcmeqZero,
    Op::FcmleZero,
    Op::FcmltZero,
    Op::Fcvtzs,
    Op::FaddpScalar,
    Op::Crc32,
    Op::Cas,
    Op::Casp,
    Op::AtomicOp,
    Op::Ldxr,
    Op::Ldxp,
    Op::Stxr,
    Op::Stxp,
];
const ACCESSES: [Op; 13] = [
    Op::Cas,
    Op::AtomicOp,
    Op::Ldxr,
    Op::LdStSimdReg,
    Op::LdStSimdUnsigned,
    Op::PairSimd,
    Op::LdStIndexed,
    Op::LdStUnsigned,
    Op::Pair,
    Op::LdStReg,
    Op::LdStUnscaled,
    Op::Ldar,
    Op::Stlr,
];
const ENDS: [Op; 7] = [Op::B, Op::BCond, Op::Cbz, Op::Tbz, Op::BranchReg, Op::Svc, Op::Brk];

/// Blocks of random instructions that the interpreter runs to their end. X20 to X23 and SP have addresses in the middle of
/// four pages, and only those that are used as a base with write-back ever change, by a little. Every fourth block ends
/// with an access at a random address, which mostly faults.
pub fn made(seed: u64, count: usize) -> Vec<Block> {
    const CODE: u64 = 0x10_0000_0000;
    const DATA: u64 = 0x10_1000_0000;
    let patterns: Vec<_> = patterns().collect();
    let mut random = Random(seed);
    let word_of = |random: &mut Random, ops: &[Op]| loop {
        let op = ops[random.below(ops.len() as u64) as usize];
        let fitting: Vec<_> = patterns.iter().filter(|p| p.0 == op).collect();
        let (_, mask, value) = *fitting[random.below(fitting.len() as u64) as usize];
        let mut word = random.next() as u32 & !mask | value;
        let loads = matches!(
            op,
            Op::LdStIndexed
                | Op::LdStUnsigned
                | Op::Pair
                | Op::LdStReg
                | Op::LdStUnscaled
                | Op::LdStSimdIndexed
                | Op::LdStSimdReg
                | Op::LdStSimdUnscaled
                | Op::LdStSimdUnsigned
                | Op::PairSimd
                | Op::Structures
                | Op::StructureElement
                | Op::Cas
                | Op::Casp
                | Op::AtomicOp
                | Op::Ldxr
                | Op::Ldxp
                | Op::Stxr
                | Op::Stxp
        );
        if loads {
            let base = [20, 21, 22, 23, 31][random.below(5) as usize];
            word = word & !(31 << 5) | base << 5;
        }
        if op == Op::Mrs {
            word = [0xd53b_d040, 0xd53b_d060][random.below(2) as usize] | word & 31;
        }
        if decode(word) == Some(op) {
            return word;
        }
    };
    let special = [0, 1, 0x7fff_ffff, 0x8000_0000, 0xffff_ffff, 1 << 63, u64::MAX, u64::MAX >> 1];
    (0..count)
        .map(|_| {
            let mut before = ThreadContext { pc: CODE, ..Default::default() };
            before.x = std::array::from_fn(|_| match random.below(4) {
                0 => special[random.below(8) as usize],
                1 => random.below(0x100),
                _ => random.next(),
            });
            // Mostly numbers that arithmetic is done with, and some that are special.
            before.v = std::array::from_fn(|_| {
                let single = |random: &mut Random| match random.below(12) {
                    0 => [
                        0,
                        1 << 31,
                        0x7f80_0000,
                        0x7fc0_0001,
                        0x7f80_0001,
                        0x80_0000,
                        1,
                        0xff80_0000,
                    ][random.below(8) as usize],
                    1 => random.next() as u32,
                    _ => ((random.below(1 << 24) as f32 - 8e6) / 1024.0).to_bits(),
                };
                match random.below(3) {
                    0 => (0..4).fold(0, |all, _| all << 32 | u128::from(single(&mut random))),
                    1 => (0..2).fold(0, |all, _| {
                        all << 64
                            | u128::from(f64::from(f32::from_bits(single(&mut random))).to_bits())
                    }),
                    _ => u128::from(random.next()) << 64 | u128::from(random.next()),
                }
            });
            before.x[20..24].fill(DATA + 2 * PAGE_SIZE);
            before.sp = DATA + 2 * PAGE_SIZE;
            (before.tpidr_el0, before.tpidrro_el0) = (random.next(), random.next());
            before.nzcv = (random.below(16) as u32) << 28;
            let page = |n: u64, random: &mut Random| {
                let words = (0..PAGE_SIZE / 8).flat_map(|_| random.next().to_le_bytes());
                (DATA + n * PAGE_SIZE, words.collect())
            };
            let mut pages: Vec<(u64, Vec<u8>)> = (0..4).map(|n| page(n, &mut random)).collect();
            pages.push((CODE, vec![0; PAGE_SIZE as usize]));
            let space = space_of(&pages, CODE);
            let mut cpu = Interpreter::new(space.clone(), Arc::new(Still));
            let mut now = before.clone();
            let mut words = Vec::new();
            for _ in 0..1 + random.below(40) {
                let word = word_of(&mut random, INSIDE);
                space.memory().write(PAddr(4 * PAGE_SIZE + now.pc % PAGE_SIZE), word);
                let mut after = now.clone();
                let good = cpu.run(&mut after, 1) == Exit::Preempted
                    && after.x[20..24]
                        .iter()
                        .chain([&after.sp])
                        .all(|x| x.abs_diff(before.sp) < 0x800);
                if good {
                    words.push(word);
                    now = after;
                }
            }
            words.push(if random.below(4) == 0 {
                let word = word_of(&mut random, &ACCESSES);
                word & !(31 << 5) | (random.below(32) as u32) << 5
            } else {
                word_of(&mut random, &ENDS)
            });
            let code = &mut pages[4].1;
            for (at, word) in code.as_chunks_mut::<4>().0.iter_mut().zip(&words) {
                *at = word.to_le_bytes();
            }
            Block { words, before, pages }
        })
        .collect()
}

/// The page with the code allows no stores, and the others no execution: what a program does that changes its code without
/// IC IVAU is open.
fn space_of(pages: &[(u64, Vec<u8>)], pc: u64) -> AddressSpace {
    let space = AddressSpace::new(PhysicalMemory::new(pages.len() as u64 * PAGE_SIZE), 39);
    let access = |at| {
        let code = at == pc & !(PAGE_SIZE - 1);
        Permission { read: true, write: !code, execute: code }
    };
    for (n, (at, _)) in pages.iter().enumerate() {
        space
            .map(VAddr(*at), PAddr(n as u64 * PAGE_SIZE), PAGE_SIZE, access(*at))
            .expect("a page of its own");
    }
    fill(&space, pages);
    space
}

fn fill(space: &AddressSpace, pages: &[(u64, Vec<u8>)]) {
    for (n, (_, content)) in pages.iter().enumerate() {
        space.memory().copy_in(PAddr(n as u64 * PAGE_SIZE), content);
    }
}

fn content(space: &AddressSpace) -> Vec<u8> {
    let mut all = vec![0; space.memory().size() as usize];
    space.memory().copy_out(PAddr(0), &mut all);
    all
}

/// An address space with the pages of some blocks, and a core of each kind for it.
struct Pair {
    pages: Vec<u64>,
    space: AddressSpace,
    interpreter: Interpreter,
    jit: Box<dyn Cpu>,
}

impl Pair {
    fn new(jit: &Jit, block: &Block) -> Self {
        let space = space_of(&block.pages, block.before.pc);
        Self {
            pages: block.pages.iter().map(|(at, _)| *at).collect(),
            interpreter: Interpreter::new(space.clone(), Arc::new(Still)),
            jit: jit.core(&space, Arc::new(Still)),
            space,
        }
    }

    /// Runs the first `count` instructions in both, and names what is not the same.
    fn differences(&mut self, block: &Block, count: usize) -> Vec<&'static str> {
        let run = |cpu: &mut dyn Cpu| {
            fill(&self.space, &block.pages);
            // So that a shorter one is a block too.
            let end = VAddr(block.before.pc + 4 * count as u64);
            if let Some(end) = self.space.translate(end) {
                self.space.memory().write(end, 0xd420_0000_u32);
            }
            cpu.invalidate(VAddr(block.before.pc), 4 * count as u64 + 4);
            let mut t = block.before.clone();
            // With the BRK, as generated code only starts a block that it may do to its end.
            let exit = cpu.run(&mut t, count as u64 + 1);
            (exit, t, content(&self.space))
        };
        let (exit, expected, memory) = run(&mut self.interpreter);
        let (other_exit, t, other_memory) = run(&mut *self.jit);
        [
            ("the exit", exit == other_exit),
            ("PC", t.pc == expected.pc),
            ("X", t.x == expected.x),
            ("SP", t.sp == expected.sp),
            ("NZCV", t.nzcv == expected.nzcv),
            ("V", t.v == expected.v),
            ("FPSR", t.fpsr == expected.fpsr),
            ("memory", memory == other_memory),
        ]
        .into_iter()
        .filter_map(|(what, same)| (!same).then_some(what))
        .collect()
    }
}

/// What a comparison has found.
#[derive(Default)]
pub struct Sums {
    pub blocks: usize,
    instructions: usize,
    /// How many instructions of each operation were in blocks that are the same.
    checked: BTreeMap<String, usize>,
    pub wrong: BTreeMap<String, usize>,
}

/// Adds to `sums`.
pub fn compare(jit: &Jit, blocks: &[Block], sums: &mut Sums) {
    sums.blocks += blocks.len();
    let mut pair: Option<Pair> = None;
    for block in blocks {
        let pages = block.pages.iter().map(|(at, _)| *at);
        let mut now = match pair.take() {
            Some(pair) if pages.eq(pair.pages.iter().copied()) => pair,
            _ => Pair::new(jit, block),
        };
        let wrong = now.differences(block, block.words.len());
        if wrong.is_empty() {
            sums.instructions += block.words.len();
            for op in block.words.iter().filter_map(|&word| decode(word)) {
                *sums.checked.entry(format!("{op:?}")).or_default() += 1;
            }
        } else {
            let first = (1..=block.words.len())
                .find(|&count| !now.differences(block, count).is_empty())
                .and_then(|count| decode(block.words[count - 1]));
            *sums.wrong.entry(format!("{} from {first:?} on", wrong.join(", "))).or_default() += 1;
        }
        pair = Some(now);
    }
}

impl fmt::Display for Sums {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let wrong: usize = self.wrong.values().sum();
        writeln!(
            f,
            "{} of {} blocks are the same, {} instructions",
            self.blocks - wrong,
            self.blocks,
            self.instructions
        )?;
        self.wrong.iter().try_for_each(|(what, n)| writeln!(f, "  {n} WRONG in {what}"))?;
        let checked: Vec<_> = self.checked.iter().map(|(op, n)| format!("{op} {n}")).collect();
        write!(f, "  checked: {}", checked.join(", "))
    }
}
