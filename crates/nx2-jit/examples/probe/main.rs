//! Runs the same blocks through the interpreter and through two translators, and compares registers, flags, memory and exits.
//! It is for choosing the recompiler, and later for testing it.
//!
//! ```text
//! probe [--made COUNT] [FILE...]
//! ```
//!
//! COUNT blocks (2,000 without it) are made here from random instructions, always the same ones. FILE is from the `blocks`
//! example. No code or memory of it is ever printed: only counts, and operations by their names.

mod cranelift;
mod own;

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use nx2_cpu::{Cpu, Exit, Interpreter, Op, ThreadContext, decode, patterns};
use nx2_mem::{AddressSpace, Permission, PhysicalMemory};
use nx2_types::{Clock, PAGE_SIZE, PAddr, VAddr};

/// The registers as a translator sees them: X0 to X30, SP, PC and NZCV, eight bytes each.
type Registers = [u64; 34];
pub(crate) const REG_SP: usize = 31;
pub(crate) const REG_PC: usize = 32;
pub(crate) const REG_NZCV: usize = 33;

/// A block that a translator cannot do, and why.
#[derive(Debug)]
pub struct Unsupported(pub Option<Op>);

struct Still;
impl Clock for Still {
    fn ticks(&self) -> u64 {
        0
    }
    fn unix_seconds(&self) -> i64 {
        0
    }
}

struct Block {
    /// How often the program ran it, or 1.
    times: u64,
    words: Vec<u32>,
    before: ThreadContext,
    pages: Vec<(u64, Vec<u8>)>,
}

fn read_file(path: &str) -> Vec<Block> {
    let bytes = std::fs::read(path).expect("a file of the blocks example");
    let mut rest = bytes.as_slice();
    let mut take = |size: usize| {
        let (now, after) = rest.split_at_checked(size)?;
        rest = after;
        Some(now)
    };
    let number = |bytes: &[u8]| u64::from_le_bytes(bytes.try_into().expect("eight bytes"));
    let mut blocks = Vec::new();
    while let Some(times) = take(8) {
        let times = number(times);
        let mut next = || number(take(8).expect("a whole record"));
        let mut before = ThreadContext { pc: next(), ..Default::default() };
        let (words, pages) = (next() as usize, next());
        before.x = std::array::from_fn(|_| next());
        before.sp = next();
        before.nzcv = next() as u32;
        before.fpcr = next() as u32;
        before.fpsr = next() as u32;
        (before.tpidr_el0, before.tpidrro_el0) = (next(), next());
        before.v = std::array::from_fn(|_| u128::from(next()) | u128::from(next()) << 64);
        let words = take(4 * words).expect("a whole record").as_chunks::<4>().0;
        let words = words.iter().map(|w| u32::from_le_bytes(*w)).collect();
        let page = |_| {
            let at = number(take(8).expect("a whole record"));
            (at, take(PAGE_SIZE as usize).expect("a whole record").to_vec())
        };
        let pages = (0..pages).map(page).collect();
        blocks.push(Block { times, words, before, pages });
    }
    blocks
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
const INSIDE: [Op; 27] = [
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
];
const ENDS: [Op; 7] = [Op::B, Op::BCond, Op::Cbz, Op::Tbz, Op::BranchReg, Op::Svc, Op::Brk];

/// Blocks of random instructions that the interpreter runs to their end. X20 to X23 and SP have addresses in the middle of
/// four pages, and only those that are used as a base with write-back ever change, by a little.
fn made(count: usize) -> Vec<Block> {
    const CODE: u64 = 0x10_0000_0000;
    const DATA: u64 = 0x10_1000_0000;
    let patterns: Vec<_> = patterns().collect();
    let mut random = Random(1);
    let word_of = |random: &mut Random, ops: &[Op]| loop {
        let op = ops[random.below(ops.len() as u64) as usize];
        let fitting: Vec<_> = patterns.iter().filter(|p| p.0 == op).collect();
        let (_, mask, value) = *fitting[random.below(fitting.len() as u64) as usize];
        let mut word = random.next() as u32 & !mask | value;
        let loads = matches!(
            op,
            Op::LdStIndexed | Op::LdStUnsigned | Op::Pair | Op::LdStReg | Op::LdStUnscaled
        );
        if loads {
            let base = [20, 21, 22, 23, 31][random.below(5) as usize];
            word = word & !(31 << 5) | base << 5;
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
            before.x[20..24].fill(DATA + 2 * PAGE_SIZE);
            before.sp = DATA + 2 * PAGE_SIZE;
            before.nzcv = (random.below(16) as u32) << 28;
            let page = |n: u64, random: &mut Random| {
                let words = (0..PAGE_SIZE / 8).flat_map(|_| random.next().to_le_bytes());
                (DATA + n * PAGE_SIZE, words.collect())
            };
            let mut pages: Vec<(u64, Vec<u8>)> = (0..4).map(|n| page(n, &mut random)).collect();
            pages.push((CODE, vec![0; PAGE_SIZE as usize]));
            let space = space_of(&pages);
            let mut cpu = Interpreter::new(space.clone(), Arc::new(Still));
            let mut now = before.clone();
            let mut words = Vec::new();
            for _ in 0..1 + random.below(40) {
                let word = word_of(&mut random, &INSIDE);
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
            words.push(word_of(&mut random, &ENDS));
            let code = &mut pages[4].1;
            for (at, word) in code.as_chunks_mut::<4>().0.iter_mut().zip(&words) {
                *at = word.to_le_bytes();
            }
            Block { times: 1, words, before, pages }
        })
        .collect()
}

fn space_of(pages: &[(u64, Vec<u8>)]) -> AddressSpace {
    let space = AddressSpace::new(PhysicalMemory::new(pages.len() as u64 * PAGE_SIZE), 39);
    let all = Permission { read: true, write: true, execute: true };
    for (n, (at, _)) in pages.iter().enumerate() {
        space
            .map(VAddr(*at), PAddr(n as u64 * PAGE_SIZE), PAGE_SIZE, all)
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

/// Memory for the code of one block at a time.
struct Code(*mut u8);

impl Code {
    const SIZE: usize = 0x1_0000;

    fn new() -> Self {
        let flags = libc::MAP_PRIVATE | libc::MAP_ANONYMOUS;
        let all = libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC;
        // SAFETY: it is a new mapping, which replaces none.
        let at = unsafe { libc::mmap(std::ptr::null_mut(), Self::SIZE, all, flags, -1, 0) };
        assert!(at != libc::MAP_FAILED, "{}", std::io::Error::last_os_error());
        Self(at.cast())
    }

    fn put(&mut self, code: &[u8]) -> Compiled {
        assert!(code.len() <= Self::SIZE);
        // SAFETY: the mapping has the size, nothing runs in it now, and x86-64 sees new code after a jump. The code is a
        // whole function of this type. Whoever calls it promises what it needs.
        unsafe {
            self.0.copy_from_nonoverlapping(code.as_ptr(), code.len());
            std::mem::transmute(self.0)
        }
    }
}

fn exit_of(code: u64) -> Exit {
    match code & 0xff {
        0 => Exit::Preempted,
        1 => Exit::Svc((code >> 8) as u16),
        _ => Exit::Breakpoint((code >> 8) as u16),
    }
}

#[derive(Default)]
struct Sums {
    blocks: usize,
    instructions: usize,
    same: usize,
    /// How many instructions of each operation were in blocks that are the same.
    checked: BTreeMap<String, usize>,
    wrong: BTreeMap<String, usize>,
    left_out: BTreeMap<String, usize>,
    translating: Duration,
    bytes: usize,
    /// Nanoseconds that all runs in the program would take, and their instructions.
    interpreted: f64,
    translated: f64,
    weight: f64,
}

/// The time of one run in nanoseconds: the best of some rounds.
fn time(mut run: impl FnMut()) -> f64 {
    const RUNS: u32 = 200;
    let round = |_| {
        let start = Instant::now();
        (0..RUNS).for_each(|_| run());
        start.elapsed()
    };
    (0..5).map(round).min().expect("some rounds").as_nanos() as f64 / f64::from(RUNS)
}

type Compiled = extern "C" fn(*mut Registers, *mut u8) -> u64;

fn registers_of(t: &ThreadContext) -> Registers {
    let mut registers = [0; 34];
    registers[..31].copy_from_slice(&t.x);
    registers[REG_SP] = t.sp;
    registers[REG_NZCV] = t.nzcv.into();
    registers
}

struct Expected<'a> {
    exit: Exit,
    after: ThreadContext,
    memory: &'a [u8],
}

/// Runs a block, and names what is not as in the interpreter, which has run it with the same registers and memory and
/// without a fault. So no access is outside of the pages that are mapped in the view.
fn differences(
    run: Compiled,
    space: &AddressSpace,
    first: Registers,
    expected: &Expected<'_>,
) -> Vec<&'static str> {
    let Expected { exit, after, memory } = expected;
    let mut registers = first;
    let ended = exit_of(run(&raw mut registers, space.host_view()));
    let compare = [
        ("exit", ended != *exit),
        ("PC", registers[REG_PC] != after.pc),
        ("X", registers[..31] != after.x),
        ("SP", registers[REG_SP] != after.sp),
        ("NZCV", registers[REG_NZCV] != u64::from(after.nzcv)),
        ("memory", content(space) != *memory),
    ];
    compare.into_iter().filter(|(_, differs)| *differs).map(|(what, _)| what).collect()
}

/// The last operation of the shortest start of the block that is wrong.
fn first_wrong(block: &Block, translate: Translate<'_>, memory: &mut Code) -> Option<Op> {
    (1..=block.words.len()).find_map(|count| {
        let words = &block.words[..count];
        let code = translate(block.before.pc, words).ok()?;
        let space = space_of(&block.pages);
        let mut after = block.before.clone();
        let exit = Interpreter::new(space.clone(), Arc::new(Still)).run(&mut after, count as u64);
        let expected = content(&space);
        let expected = Expected { exit, after, memory: &expected };
        let first = registers_of(&block.before);
        let wrong = differences(memory.put(&code), &space_of(&block.pages), first, &expected);
        if wrong.is_empty() { None } else { decode(words[count - 1]) }
    })
}

type Translate<'a> = &'a mut dyn FnMut(u64, &[u32]) -> Result<Vec<u8>, Unsupported>;

fn check(name: &str, blocks: &[Block], translate: Translate<'_>) {
    let mut memory = Code::new();
    let mut sums = Sums::default();
    for block in blocks {
        sums.blocks += 1;
        let start = Instant::now();
        let code = translate(block.before.pc, &block.words);
        let took = start.elapsed();
        let code = match code {
            Ok(code) => code,
            Err(Unsupported(op)) => {
                *sums.left_out.entry(format!("{op:?}")).or_default() += 1;
                continue;
            }
        };
        let space = space_of(&block.pages);
        let mut cpu = Interpreter::new(space.clone(), Arc::new(Still));
        let budget = block.words.len() as u64;
        let mut after = block.before.clone();
        let exit = cpu.run(&mut after, budget);
        if matches!(exit, Exit::MemoryFault(_) | Exit::Undefined(_)) {
            *sums.left_out.entry("ends with a fault".into()).or_default() += 1;
            continue;
        }
        sums.translating += took;
        sums.bytes += code.len();
        sums.instructions += block.words.len();
        let expected = content(&space);
        let (space, first) = (space_of(&block.pages), registers_of(&block.before));
        let (run, view) = (memory.put(&code), space.host_view());
        let wrong = differences(run, &space, first, &Expected { exit, after, memory: &expected });
        if !wrong.is_empty() {
            let op = first_wrong(block, translate, &mut memory);
            *sums.wrong.entry(format!("{} from {op:?} on", wrong.join(" "))).or_default() += 1;
            continue;
        }
        sums.same += 1;
        for op in block.words.iter().filter_map(|&word| decode(word)) {
            *sums.checked.entry(format!("{op:?}")).or_default() += 1;
        }
        // Before each run, what the block changes in memory is put back.
        fill(&space, &block.pages);
        let start = content(&space);
        let changes: Vec<(PAddr, u64)> = (0..start.len())
            .step_by(8)
            .filter(|&at| start[at..at + 8] != expected[at..at + 8])
            .map(|at| (PAddr(at as u64), space.memory().read(PAddr(at as u64))))
            .collect();
        let restore = || changes.iter().for_each(|&(at, old)| space.memory().write(at, old));
        let times = block.times as f64;
        sums.weight += times * block.words.len() as f64;
        let mut cpu = Interpreter::new(space.clone(), Arc::new(Still));
        let mut registers = first;
        let mut thread = block.before.clone();
        let around = time(|| {
            restore();
            thread.clone_from(&block.before);
        });
        let interpreted = time(|| {
            restore();
            thread.clone_from(&block.before);
            cpu.run(&mut thread, budget);
        });
        sums.interpreted += times * (interpreted - around);
        let around = time(|| {
            restore();
            std::hint::black_box(&mut registers).clone_from(&first);
        });
        let translated = time(|| {
            restore();
            registers = first;
            run(&raw mut registers, view);
        });
        sums.translated += times * (translated - around);
    }
    println!("{name}: {} blocks, {} the same as the interpreter", sums.blocks, sums.same);
    sums.wrong.iter().for_each(|(what, n)| println!("  {n} WRONG in {what}"));
    sums.left_out.iter().for_each(|(why, n)| println!("  {n} not translated: {why}"));
    let checked: Vec<_> = sums.checked.iter().map(|(op, n)| format!("{op} {n}")).collect();
    println!("  checked: {}", checked.join(", "));
    let per = |total: f64| total / sums.instructions as f64;
    println!(
        "  {} instructions: {:.0} ns and {:.1} bytes of code for each",
        sums.instructions,
        per(sums.translating.as_nanos() as f64),
        per(sums.bytes as f64)
    );
    println!(
        "  a run, by how often the program runs each block: {:.2} ns an instruction, and {:.2} in the interpreter",
        sums.translated / sums.weight,
        sums.interpreted / sums.weight
    );
}

fn main() {
    let (mut count, mut files) = (2000, Vec::new());
    let mut arguments = std::env::args().skip(1);
    while let Some(argument) = arguments.next() {
        if argument == "--made" {
            count = arguments.next().and_then(|n| n.parse().ok()).expect("a number of blocks");
        } else {
            files.push(argument);
        }
    }
    let mut sets = vec![("made here", made(count))];
    sets.extend(files.iter().map(|file| ("recorded", read_file(file))));
    let mut quick = cranelift::Translator::new(false);
    let mut good = cranelift::Translator::new(true);
    let mut own = own::Translator::new();
    for (name, blocks) in &sets {
        check(&format!("{name}, Cranelift for speed"), blocks, &mut |pc, w| good.translate(pc, w));
        check(&format!("{name}, Cranelift with no opt_level"), blocks, &mut |pc, w| {
            quick.translate(pc, w)
        });
        check(&format!("{name}, our own"), blocks, &mut |pc, w| own.translate(pc, w));
    }
}
