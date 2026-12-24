//! Compares the recompiler with the interpreter, in more blocks than the tests do, and runs a program for timing.
//!
//! ```text
//! probe compare COUNT [FILE...]
//! probe work jit|interpreter integers|maths ROUNDS
//! ```
//!
//! `compare` makes COUNT blocks from random instructions, always the same ones. FILE is from the `blocks` example. No code
//! or memory of it is ever printed: only counts, and operations by their names. `work` runs a program of our own
//! (`work.c` or `maths.c`), for `perf stat -e instructions:u,cycles:u`. For a game, `nx2emu-dev boot` has `--jit` and `--check-jit`.

#[path = "../../tests/blocks/made.rs"]
mod made;
mod maths;
mod work;

use std::sync::Arc;

use made::{Block, Still};
use nx2_cpu::{Cpu, Exit, Interpreter, ThreadContext};
use nx2_jit::{Jit, Options};
use nx2_mem::{AddressSpace, Permission, PhysicalMemory};
use nx2_types::{PAGE_SIZE, PAddr, VAddr};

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

const PART: usize = 10_000;

/// Runs `work.c`, and gives what it leaves behind.
fn work(jit: Option<&Jit>, program: &str, rounds: u64) {
    let (start, words) = match program {
        "integers" => (work::START, &work::WORDS[..]),
        "maths" => (maths::START, &maths::WORDS[..]),
        _ => panic!("integers or maths"),
    };
    let space = AddressSpace::new(PhysicalMemory::new(0x4000), 39);
    space.map(VAddr(0x1000), PAddr(0), 0x1000, Permission::RX).expect("the code");
    space.map(VAddr(0x2000), PAddr(0x1000), 0x3000, Permission::RW).expect("the data");
    let code: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
    space.memory().copy_in(PAddr(0), &code);
    let mut cpu: Box<dyn Cpu> = match jit {
        Some(jit) => jit.core(&space, Arc::new(Still)),
        None => Box::new(Interpreter::new(space.clone(), Arc::new(Still))),
    };
    let mut t = ThreadContext { pc: start, sp: 0x5000, ..Default::default() };
    (t.x[0], t.x[1]) = (0x2000, rounds);
    let exit = loop {
        let exit = cpu.run(&mut t, 100_000);
        if exit != Exit::Preempted {
            break exit;
        }
    };
    let sum = space.read::<u64>(VAddr(0x2008)).expect("it is mapped");
    println!("{exit:?} at {:#x}, the sum is {sum:#x}", t.pc);
}

fn main() {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let jit = Jit::new(Options { often: 2, ..Default::default() })
        .expect("a processor that the recompiler is for");
    match arguments.iter().map(String::as_str).collect::<Vec<_>>()[..] {
        ["compare", count, ref files @ ..] => {
            let (count, mut sums): (usize, _) =
                (count.parse().expect("a number of blocks"), made::Sums::default());
            // In parts, as each block has 20 KB of memory.
            for (seed, first) in (1..).zip((0..count).step_by(PART)) {
                let blocks = made::made(seed, PART.min(count - first));
                made::compare(&jit, &blocks, &mut sums);
            }
            println!("made here: {sums}\n{}", jit.counts());
            let mut sums = made::Sums::default();
            for (seed, first) in (1000..).zip((0..count / 4).step_by(PART)) {
                let programs = made::programs(seed, PART.min(count / 4 - first));
                made::compare_programs(&jit, &programs, &mut sums);
                let loops = made::loops(seed, PART.min(count / 4 - first));
                made::compare_programs(&jit, &loops, &mut sums);
            }
            println!("programs: {sums}");
            for file in files {
                let mut sums = made::Sums::default();
                made::compare(&jit, &read_file(file), &mut sums);
                println!("recorded: {sums}");
            }
        }
        ["work", "interpreter", program, rounds] => {
            work(None, program, rounds.parse().expect("a number"));
        }
        ["work", "jit", program, rounds] => {
            work(Some(&jit), program, rounds.parse().expect("a number"));
            println!("{}", jit.counts());
        }
        _ => panic!("compare COUNT [FILE...], or work jit|interpreter integers|maths ROUNDS"),
    }
}
