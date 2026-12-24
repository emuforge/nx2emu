//! Runs the same blocks through the interpreter and through two translators, and compares registers, flags, memory and exits.
//! It is for choosing the recompiler, and later for testing it.
//!
//! ```text
//! probe compare COUNT [FILE...]
//! probe work WHO ROUNDS
//! probe boot WHO GAME
//! ```
//!
//! `compare` makes COUNT blocks from random instructions, always the same ones. FILE is from the `blocks` example. No code
//! or memory of it is ever printed: only counts, and operations by their names. `work` runs a program of our own
//! (`work.c`) and `boot` a game's start, for `perf stat -e instructions:u,cycles:u`. WHO is own, cranelift,
//! cranelift-none (without its optimiser) or interpreter.

mod cranelift;
mod jit;
mod own;
mod work;

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use nx2_cpu::{Cpu, Exit, Interpreter, Op, ThreadContext, decode, patterns};
use nx2_mem::{AddressSpace, Permission, PhysicalMemory};
use nx2_types::{Clock, PAGE_SIZE, PAddr, VAddr};

use jit::{
    EXIT_LINK, Jit, Memory, REG_BUDGET, REG_NZCV, REG_PC, REG_SP, REG_STACK, REG_TPIDR, SLOTS,
    Totals, Translate, Translated, Unsupported, registers_of, system_register,
};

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
    // First how often the program ran it.
    while take(8).is_some() {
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
        blocks.push(Block { words, before, pages });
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
const INSIDE: [Op; 30] = [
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
            Block { words, before, pages }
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

#[derive(Default)]
struct Sums {
    same: usize,
    instructions: usize,
    /// How many instructions of each operation were in blocks that are the same.
    checked: BTreeMap<String, usize>,
    wrong: BTreeMap<String, usize>,
    left_out: BTreeMap<String, usize>,
}

/// Runs `words` with a translator and in the interpreter, and names what is not the same. Nothing for a block that ends
/// with a fault: the registers are not the guest's then.
fn differences(
    block: &Block,
    words: &[u32],
    translate: &mut Translate,
    memory: &mut Memory,
) -> Result<Option<Vec<&'static str>>, Unsupported> {
    memory.start_again();
    let code = memory.add(&translate(block.before.pc, words, 0)?);
    let space = space_of(&block.pages);
    let mut after = block.before.clone();
    let mut cpu = Interpreter::new(space.clone(), Arc::new(Still));
    let exit = cpu.run(&mut after, words.len() as u64);
    if matches!(exit, Exit::MemoryFault(_) | Exit::Undefined(_)) {
        return Ok(None);
    }
    let expected = content(&space);
    let space = space_of(&block.pages);
    let mut registers = registers_of(&block.before);
    registers[REG_BUDGET] = words.len() as u64;
    // SAFETY: the code is of this memory, and the interpreter has just run the block with the same registers and memory
    // and without a fault, so no access is outside of the pages that are mapped in the view.
    let ended = unsafe { memory.enter(&mut registers, space.host_view(), code) };
    let ended = match ended & 0xff {
        1 => Exit::Svc((ended >> 8) as u16),
        2 => Exit::Breakpoint((ended >> 8) as u16),
        _ => Exit::Preempted,
    };
    let compare = [
        ("exit", ended != exit),
        ("budget", registers[REG_BUDGET] != 0),
        ("PC", registers[REG_PC] != after.pc),
        ("X", registers[..31] != after.x),
        ("SP", registers[REG_SP] != after.sp),
        ("NZCV", registers[REG_NZCV] != u64::from(after.nzcv)),
        ("memory", content(&space) != expected),
    ];
    Ok(Some(compare.into_iter().filter(|(_, differs)| *differs).map(|(what, _)| what).collect()))
}

/// The last operation of the shortest start of the block that is wrong.
fn first_wrong(block: &Block, translate: &mut Translate, memory: &mut Memory) -> Option<Op> {
    let count = (1..=block.words.len()).find(|&count| {
        let wrong = differences(block, &block.words[..count], translate, memory);
        matches!(wrong, Ok(Some(wrong)) if !wrong.is_empty())
    })?;
    decode(block.words[count - 1])
}

fn compare(name: &str, blocks: &[Block], translate: &mut Translate) {
    let (mut memory, mut sums) = (Memory::new(), Sums::default());
    for block in blocks {
        match differences(block, &block.words, translate, &mut memory) {
            Err(Unsupported(op)) => *sums.left_out.entry(format!("{op:?}")).or_default() += 1,
            Ok(None) => *sums.left_out.entry("ends with a fault".into()).or_default() += 1,
            Ok(Some(wrong)) if wrong.is_empty() => {
                sums.same += 1;
                sums.instructions += block.words.len();
                for op in block.words.iter().filter_map(|&word| decode(word)) {
                    *sums.checked.entry(format!("{op:?}")).or_default() += 1;
                }
            }
            Ok(Some(wrong)) => {
                let op = first_wrong(block, translate, &mut memory);
                *sums.wrong.entry(format!("{} from {op:?} on", wrong.join(" "))).or_default() += 1;
            }
        }
    }
    let Sums { same, instructions, .. } = sums;
    println!("{name}: {same} of {} blocks are the same, {instructions} instructions", blocks.len());
    sums.wrong.iter().for_each(|(what, n)| println!("  {n} WRONG in {what}"));
    sums.left_out.iter().for_each(|(why, n)| println!("  {n} not compared: {why}"));
    let checked: Vec<_> = sums.checked.iter().map(|(op, n)| format!("{op} {n}")).collect();
    println!("  checked: {}", checked.join(", "));
}

/// A store to a page that is watched, and a load where nothing is mapped: the same as in the interpreter.
fn check_faults(who: &str) {
    const DATA: u64 = 0x2000;
    let of = |who: &str| {
        let space = AddressSpace::new(PhysicalMemory::new(0x2000), 39);
        space.map(VAddr(0x1000), PAddr(0), 0x1000, Permission::RX).expect("the code");
        space.map(VAddr(DATA), PAddr(0x1000), 0x1000, Permission::RW).expect("the data");
        // str x1, [x0]; ldr x2, [x0]; ldr x3, [x4, #8]; brk #0
        let code = [0xf900_0001_u32, 0xf940_0002, 0xf940_0483, 0xd420_0000];
        (0..).zip(code).for_each(|(n, word)| space.memory().write(PAddr(4 * n), word));
        let mut cpu = core_of(who, &space, Arc::new(Still), &Arc::default());
        let pages = PAddr(0x1000)..PAddr(0x2000);
        space.memory().tracker().watch(pages.clone());
        let mut t = ThreadContext { pc: 0x1000, ..Default::default() };
        (t.x[0], t.x[1], t.x[4]) = (DATA, 5, 0x7000);
        let exit = cpu.run(&mut t, 100);
        let mut written = Vec::new();
        space.memory().tracker().take_written(pages, |page| written.push(page));
        (exit, t.pc, space.read::<u64>(VAddr(DATA)), written.len())
    };
    let expected = of("interpreter");
    assert!(matches!(expected, (Exit::MemoryFault(_), 0x1008, Ok(5), 1)), "{expected:?}");
    assert_eq!(of(who), expected, "{who}");
}

fn translator(who: &str) -> Translate {
    match who {
        "own" => {
            let mut own = own::Translator::new();
            Box::new(move |pc, words, link| own.translate(pc, words, link))
        }
        "cranelift" | "cranelift-none" => {
            let mut cranelift = cranelift::Translator::new(who == "cranelift");
            Box::new(move |pc, words, link| cranelift.translate(pc, words, link))
        }
        _ => panic!("own, cranelift, cranelift-none or interpreter, and not {who}"),
    }
}

fn core_of(
    who: &str,
    space: &AddressSpace,
    clock: Arc<dyn Clock>,
    totals: &Arc<Totals>,
) -> Box<dyn Cpu> {
    if who == "interpreter" {
        Box::new(Interpreter::new(space.clone(), clock))
    } else {
        Box::new(Jit::new(space.clone(), clock, translator(who), Arc::clone(totals)))
    }
}

fn show(totals: &Totals) {
    let of = |n: &AtomicU64| n.load(Ordering::Relaxed);
    let instructions = of(&totals.instructions);
    if instructions != 0 {
        let per = |n: &AtomicU64| of(n) as f64 / instructions as f64;
        println!("{} blocks, {instructions} instructions", of(&totals.blocks));
        println!("{:.0} ns and {:.1} bytes for each", per(&totals.nanoseconds), per(&totals.bytes));
        println!("{} instructions were for the interpreter", of(&totals.interpreted));
    }
}

/// Runs `work.c`, and gives what it leaves behind.
fn work(who: &str, rounds: u64) {
    let totals = Arc::default();
    let space = AddressSpace::new(PhysicalMemory::new(0x4000), 39);
    space.map(VAddr(0x1000), PAddr(0), 0x1000, Permission::RX).expect("the code");
    space.map(VAddr(0x2000), PAddr(0x1000), 0x3000, Permission::RW).expect("the data");
    let code: Vec<u8> = work::WORDS.iter().flat_map(|word| word.to_le_bytes()).collect();
    space.memory().copy_in(PAddr(0), &code);
    let mut cpu = core_of(who, &space, Arc::new(Still), &totals);
    let mut t = ThreadContext { pc: work::START, sp: 0x5000, ..Default::default() };
    (t.x[0], t.x[1]) = (0x2000, rounds);
    let mut slices = 0;
    let exit = loop {
        slices += 1;
        let exit = cpu.run(&mut t, 100_000);
        if exit != Exit::Preempted {
            break exit;
        }
    };
    println!("up to {} million instructions", slices / 10);
    println!(
        "{exit:?} at {:#x}, the sum is {:#x}",
        t.pc,
        space.read::<u64>(VAddr(0x2008)).expect("it is mapped")
    );
    show(&totals);
}

/// Runs a game until the first call that is not known.
fn boot(who: &str, game: &str) {
    let totals = Arc::default();
    let title = nx2_core::open(Path::new(game)).expect("the game opens");
    let (name, all) = (who.to_owned(), Arc::clone(&totals));
    let options = nx2_core::Options {
        strict: true,
        cpu: Some(Box::new(move |space, clock| core_of(&name, space, clock, &all))),
        ..Default::default()
    };
    let mut machine = nx2_core::Machine::load(&title, options).expect("the game loads");
    println!("{:?}", machine.run(&AtomicBool::new(false)));
    show(&totals);
}

fn main() {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    match arguments.iter().map(String::as_str).collect::<Vec<_>>()[..] {
        ["compare", count, ref files @ ..] => {
            let mut sets = vec![("made here", made(count.parse().expect("a number of blocks")))];
            sets.extend(files.iter().map(|file| ("recorded", read_file(file))));
            ["cranelift", "cranelift-none", "own"].iter().for_each(|who| check_faults(who));
            for (name, blocks) in &sets {
                for who in ["cranelift", "cranelift-none", "own"] {
                    compare(&format!("{name}, {who}"), blocks, &mut translator(who));
                }
            }
        }
        ["work", who, rounds] => work(who, rounds.parse().expect("a number")),
        ["boot", who, game] => boot(who, game),
        _ => panic!("compare COUNT [FILE...], work WHO ROUNDS, or boot WHO GAME"),
    }
}
