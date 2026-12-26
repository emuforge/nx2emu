//! Runs single instructions on something else than our own code, and compares the results with the interpreter's.
//!
//! On an Arm computer (macOS or Linux), one command runs them on its processor and writes the results. It takes seconds,
//! and leaves out what the processor does not have. `compare` reads the file on any computer:
//!
//! ```text
//! cargo run --release -p nx2-jit --example vectors -- run RESULTS [CASES [SEED]]
//! ```
//!
//! `pack.sh` beside this file makes a folder of only what this needs, for a computer without network.
//!
//! `vectors litmus RESULTS` runs the programs of `tests/litmus` with several threads on the processor, for up to two
//! seconds each, and says which orders it showed.
//!
//! For another emulator, `make` writes the cases with the interpreter's own results, `inputs` writes the state before each
//! (an instruction, four bytes of nothing and a [`State`]), and `pack` turns the states after them into such a file, which
//! `compare` reads:
//!
//! ```text
//! vectors make FILE [CASES [SEED]]
//! vectors inputs FILE INPUTS
//! vectors pack FILE STATES RESULTS
//! vectors compare RESULTS [EXAMPLES]
//! ```
//!
//! `words FILE WORDS [CASES [SEED]]` is `make` for the instructions of the file WORDS, which `blocks words` writes, and
//! `recompiler RESULTS [EXAMPLES]` is `compare` for the recompiler.
//!
//! CASES is the number for each pattern of the decoder's table. A results file has the instruction, the seed of its state,
//! and what changed. One instruction runs from [`CODE`], with one page of memory at [`DATA`]. X18 is 0 and X28 is [`STATE`]
//! in every case, and no instruction changes them: macOS keeps the first for itself, and the native code needs the second.

#[cfg(target_arch = "aarch64")]
#[path = "../../tests/litmus/programs.rs"]
mod litmus;
#[cfg(target_arch = "aarch64")]
mod native;

use std::collections::BTreeMap;
use std::sync::Arc;

use nx2_cpu::{Cpu, Exit, Interpreter, Op, ThreadContext, decode, patterns};
use nx2_mem::{AddressSpace, FaultKind, Permission, PhysicalMemory};
use nx2_types::{Clock, PAddr, VAddr};

/// Where the instruction is. macOS keeps the addresses from 0x10_0000_0000 to 0x70_0000_0000 for itself.
const CODE: u64 = 0x71_0000_1000;
/// The page of memory.
const DATA: u64 = 0x71_0001_0000;
/// Where the native code keeps the state.
const STATE: u64 = 0x71_0004_0000;
const PAGE: usize = 0x1000;

/// What a run ended with.
const DONE: u32 = 0;
const UNDEFINED: u32 = 1;
const FAULT: u32 = 2;

/// All that an instruction can read and change.
#[repr(C, align(16))]
#[derive(Clone, PartialEq)]
struct State {
    v: [u128; 32],
    x: [u64; 31],
    sp: u64,
    pc: u64,
    nzcv: u32,
    fpcr: u32,
    fpsr: u32,
    status: u32,
    /// The native code's own.
    host_sp: u64,
    memory: [u8; PAGE],
}

const STATE_BYTES: usize = 800 + PAGE;

impl State {
    fn to_bytes(&self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(STATE_BYTES);
        self.v.iter().for_each(|v| bytes.extend(v.to_le_bytes()));
        self.x.iter().chain([&self.sp, &self.pc]).for_each(|x| bytes.extend(x.to_le_bytes()));
        for word in [self.nzcv, self.fpcr, self.fpsr, self.status, 0, 0] {
            bytes.extend(word.to_le_bytes());
        }
        bytes.extend(self.memory);
        bytes
    }

    fn from_bytes(bytes: &[u8]) -> Self {
        let mut at = Reader(bytes);
        Self {
            v: std::array::from_fn(|_| u128::from_le_bytes(at.take())),
            x: std::array::from_fn(|_| at.u64()),
            sp: at.u64(),
            pc: at.u64(),
            nzcv: at.u32(),
            fpcr: at.u32(),
            fpsr: at.u32(),
            status: at.u32(),
            host_sp: at.u64(),
            memory: at.take(),
        }
    }

    /// The registers with their names, for a comparison.
    fn registers(&self) -> Vec<(String, u128)> {
        let x = self.x.iter().enumerate().map(|(n, &x)| (format!("X{n}"), x.into()));
        let v = self.v.iter().enumerate().map(|(n, &v)| (format!("V{n}"), v));
        let others = [
            ("SP", self.sp),
            ("PC", self.pc),
            ("NZCV", self.nzcv.into()),
            ("FPCR", self.fpcr.into()),
            ("FPSR", self.fpsr.into()),
        ];
        x.chain(v).chain(others.map(|(name, value)| (name.to_owned(), value.into()))).collect()
    }
}

struct Reader<'a>(&'a [u8]);

impl Reader<'_> {
    fn take<const N: usize>(&mut self) -> [u8; N] {
        let (first, rest) = self.0.split_first_chunk().expect("a whole record");
        self.0 = rest;
        *first
    }
    fn u32(&mut self) -> u32 {
        u32::from_le_bytes(self.take())
    }
    fn u64(&mut self) -> u64 {
        u64::from_le_bytes(self.take())
    }
}

/// An instruction and what makes the state before it.
#[derive(Clone, Copy)]
struct Case {
    word: u32,
    seed: u64,
    /// What the address register has, or `u64::MAX` when there is none.
    base: u64,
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

    /// An element of `size` bits: a number at an edge, a special or ordinary floating-point number, or anything.
    fn element(&mut self, size: u32) -> u64 {
        let mask = u64::MAX >> (64 - size);
        let (fraction, top) = match size {
            16 => (10, 0x1f),
            64 => (52, 0x7ff),
            _ => (23, 0xff),
        };
        let any = self.next();
        let sign = any >> 63 << (size - 1);
        let value = match self.below(8) {
            0 => [0, 1, 2, 3, mask, mask - 1, mask >> 1, (mask >> 1) + 1][any as usize % 8],
            1 => any % 64,
            2 if size > 8 => {
                // Zero, the smallest, one, two, infinity, quiet and signaling NaNs.
                let one = (top >> 1) << fraction;
                let infinity = top << fraction;
                let quiet = infinity | 1 << (fraction - 1);
                let values = [
                    0,
                    1,
                    1 << fraction,
                    one,
                    one + (1 << fraction),
                    infinity,
                    quiet | (any % 512),
                    infinity | (1 + any % 256),
                ];
                sign | values[(any >> 32) as usize % 8]
            }
            3 | 4 if size > 8 => {
                // Near one, so that sums and conversions to integers have something to round.
                let exponent = (top >> 1) + self.below(24) - 8;
                sign | exponent.min(top - 1) << fraction | any & ((1 << fraction) - 1)
            }
            5 if size > 8 => {
                // Near one with few bits: halves and quarters.
                let exponent = (top >> 1) + self.below(8) - 3;
                sign | exponent << fraction | (any & 7) << (fraction - 3)
            }
            _ => any,
        };
        value & mask
    }
}

/// Whether the operation uses memory through a register, and where the number of that register is.
fn address_field(op: Op) -> Option<u32> {
    match op {
        Op::DcZva | Op::DcClean | Op::IcIvau => Some(0),
        Op::Ldxr
        | Op::Stxr
        | Op::Ldxp
        | Op::Stxp
        | Op::Ldar
        | Op::Stlr
        | Op::Cas
        | Op::Casp
        | Op::AtomicOp
        | Op::Ldra
        | Op::Pair
        | Op::PairSimd
        | Op::LdStUnscaled
        | Op::LdStIndexed
        | Op::LdStReg
        | Op::LdStUnsigned
        | Op::LdStSimdUnscaled
        | Op::LdStSimdIndexed
        | Op::LdStSimdReg
        | Op::LdStSimdUnsigned
        | Op::Structures
        | Op::StructureElement
        | Op::Stg
        | Op::Ldg
        | Op::Stgp => Some(5),
        _ => None,
    }
}

impl Case {
    fn before(&self) -> State {
        let mut random = Random(self.seed);
        let size = 8 << random.below(4);
        let mut state = State {
            v: [0; 32],
            x: std::array::from_fn(|_| {
                let size = 32 << random.below(2);
                random.element(size)
            }),
            sp: DATA + 0x800,
            pc: CODE,
            nzcv: (random.below(16) as u32) << 28,
            fpcr: 0,
            fpsr: 0,
            status: DONE,
            host_sp: 0,
            memory: [0; PAGE],
        };
        for n in 0..32 {
            for lane in 0..128 / size {
                state.v[n] |= u128::from(random.element(size)) << (size * lane);
            }
            // Now and then two operands are the same.
            if n > 0 && random.below(16) == 0 {
                state.v[n] = state.v[n - 1];
            }
        }
        if random.below(2) == 0 {
            state.fpcr = random.next() as u32 & 0x07c8_0000;
        }
        for eight in state.memory.as_chunks_mut::<8>().0 {
            eight.copy_from_slice(&random.element(64).to_le_bytes());
        }
        (state.x[18], state.x[28]) = (0, STATE);
        if self.base != u64::MAX {
            let field = decode(self.word).and_then(address_field).expect("an address");
            match self.word >> field & 31 {
                31 if field == 5 => state.sp = self.base,
                // DC with XZR has no address to give.
                31 => {}
                n => state.x[n as usize] = self.base,
            }
        }
        state
    }
}

struct NoClock;
impl Clock for NoClock {
    fn ticks(&self) -> u64 {
        0
    }
    fn unix_seconds(&self) -> i64 {
        0
    }
}

struct Ours {
    space: AddressSpace,
    cpu: Box<dyn Cpu>,
}

impl Ours {
    fn new() -> Self {
        Self::with(|space| Box::new(Interpreter::new(space.clone(), Arc::new(NoClock))))
    }

    fn with(cpu: impl FnOnce(&AddressSpace) -> Box<dyn Cpu>) -> Self {
        let space = AddressSpace::new(PhysicalMemory::new(2 * PAGE as u64), 39);
        let page = PAGE as u64;
        space.map(VAddr(CODE), PAddr(0), page, Permission::RX).expect("the code's page");
        space.map(VAddr(DATA), PAddr(page), page, Permission::RW).expect("the data's page");
        Self { cpu: cpu(&space), space }
    }

    fn run(&mut self, word: u32, before: &State) -> (State, Exit) {
        self.space.memory().write(PAddr(0), word);
        self.cpu.invalidate(VAddr(CODE), 4);
        self.space.memory().copy_in(PAddr(PAGE as u64), &before.memory);
        let mut t = ThreadContext {
            x: before.x,
            sp: before.sp,
            pc: CODE,
            v: before.v,
            nzcv: before.nzcv,
            fpcr: before.fpcr,
            ..Default::default()
        };
        let exit = self.cpu.run(&mut t, 1);
        let mut after = before.clone();
        self.space.memory().copy_out(PAddr(PAGE as u64), &mut after.memory);
        (after.v, after.x, after.sp, after.pc) = (t.v, t.x, t.sp, t.pc);
        (after.nzcv, after.fpcr, after.fpsr) = (t.nzcv, t.fpcr, t.fpsr);
        after.status = match exit {
            Exit::Preempted => DONE,
            Exit::MemoryFault(_) => FAULT,
            _ => UNDEFINED,
        };
        (after, exit)
    }

    /// A case for a pattern that ends without a fault and leaves the registers alone that are not its own.
    fn case(&mut self, random: &mut Random, op: Op, mask: u32, value: u32) -> Option<Case> {
        let word = random.next() as u32 & !mask | value;
        self.case_of(random, op, word)
    }

    fn case_of(&mut self, random: &mut Random, op: Op, mut word: u32) -> Option<Case> {
        if matches!(op, Op::LdrLit | Op::LdrLitSimd) {
            let words = (DATA - CODE) / 4 + random.below(PAGE as u64 / 4 - 4);
            word = word & !(0x7_ffff << 5) | (words as u32) << 5;
        }
        if matches!(op, Op::Mrs | Op::Msr) {
            let registers = [0x5a10, 0x5a20, 0x5a21];
            word = word & !(0x7fff << 5) | registers[random.below(3) as usize] << 5;
        }
        if decode(word) != Some(op) {
            return None;
        }
        let field = address_field(op);
        // X18 and X28 have the same values in every case, and so cannot have an address. Nor can XZR, which is 31 in the
        // instructions that name their address in the lowest bits.
        let without =
            |field| matches!(word >> field & 31, 18 | 28) || field == 0 && word & 31 == 31;
        if field.is_some_and(without) {
            return None;
        }
        let middle = DATA + 0x800;
        let base = match field {
            None => u64::MAX,
            Some(_) if random.below(4) == 0 => middle + random.below(16),
            Some(_) => middle,
        };
        let mut case = Case { word, seed: random.next(), base };
        for _ in 0..3 {
            let before = case.before();
            let (after, exit) = self.run(word, &before);
            match exit {
                Exit::Preempted => {
                    let own = |s: &State| (s.x[18], s.x[28]);
                    let stack = field == Some(5) && word >> 5 & 31 == 31;
                    let good =
                        own(&before) == own(&after) && !(stack && !case.base.is_multiple_of(16));
                    return good.then_some(case);
                }
                Exit::MemoryFault(fault) if field.is_some() => {
                    let distance = middle.wrapping_sub(fault.address.0);
                    case.base = match fault.kind {
                        FaultKind::Unaligned => case.base & !15,
                        _ => case.base.wrapping_add(distance),
                    };
                }
                _ => return None,
            }
        }
        None
    }

    fn cases(&mut self, count: usize, seed: u64) -> Vec<Case> {
        let mut random = Random(seed);
        let mut cases = Vec::new();
        for (op, mask, value) in patterns() {
            if matches!(op, Op::Svc | Op::Brk) {
                continue;
            }
            let found = (0..100 * count).filter_map(|_| self.case(&mut random, op, mask, value));
            let before = cases.len();
            cases.extend(found.take(count));
            if cases.len() - before < count {
                println!("{op:?}: only {} cases of a pattern", cases.len() - before);
            }
        }
        cases
    }
}

const MAGIC: &[u8; 8] = b"nx2 vec2";

/// A file starts with a text that says where the results are from.
fn header(source: &str) -> Vec<u8> {
    let mut out = MAGIC.to_vec();
    out.extend((source.len() as u32).to_le_bytes());
    out.extend(source.as_bytes());
    out
}

fn write_record(out: &mut Vec<u8>, case: &Case, after: &State) {
    let before = case.before();
    out.extend(case.word.to_le_bytes());
    out.extend(case.seed.to_le_bytes());
    out.extend(case.base.to_le_bytes());
    out.push(after.status as u8);
    let (before, after) = (before.to_bytes(), after.to_bytes());
    let changed: Vec<usize> = (0..STATE_BYTES / 4)
        // The status is in the record, and the host's stack pointer is no result.
        .filter(|n| !(197..200).contains(n) && before[4 * n..][..4] != after[4 * n..][..4])
        .collect();
    out.push(changed.len().min(255) as u8);
    for n in changed.into_iter().take(255) {
        out.extend((n as u16).to_le_bytes());
        out.extend(&after[4 * n..][..4]);
    }
}

fn read_file(path: &str) -> (String, Vec<(Case, State)>) {
    let bytes = std::fs::read(path).expect("a results file");
    let mut at = Reader(&bytes);
    assert_eq!(&at.take::<8>(), MAGIC, "{path} is no results file");
    let (source, rest) = at.0[4..].split_at(at.u32() as usize);
    let source = String::from_utf8_lossy(source).into_owned();
    at.0 = rest;
    let mut records = Vec::new();
    while !at.0.is_empty() {
        let case = Case { word: at.u32(), seed: at.u64(), base: at.u64() };
        let [status, count] = at.take();
        let mut after = case.before().to_bytes();
        for _ in 0..count {
            let n = usize::from(u16::from_le_bytes(at.take()));
            after[4 * n..][..4].copy_from_slice(&at.take::<4>());
        }
        let mut after = State::from_bytes(&after);
        after.status = status.into();
        records.push((case, after));
    }
    (source, records)
}

/// Prints where `ours` differs, by operation, with some examples of each. `unsure` gives the flags of FPSR that are only
/// counted, from FPCR and FPSR.
fn compare(
    mut ours: Ours,
    records: &[(Case, State)],
    examples: usize,
    unsure: fn(u32, u32) -> u32,
) {
    let mut found: BTreeMap<String, (usize, Vec<String>)> = BTreeMap::new();
    let mut runs: BTreeMap<String, usize> = BTreeMap::new();
    let (mut different, mut flags) = (0, 0);
    for (case, theirs) in records {
        let op = format!("{:?}", decode(case.word).expect("a known instruction"));
        *runs.entry(op.clone()).or_default() += 1;
        let before = case.before();
        let (mine, _) = ours.run(case.word, &before);
        let mut theirs = theirs.clone();
        let unsure = unsure(theirs.fpcr, theirs.fpsr) & (mine.fpsr ^ theirs.fpsr);
        theirs.fpsr ^= unsure;
        flags += usize::from(unsure != 0);
        let same_registers = mine.registers().into_iter().zip(theirs.registers());
        let mut fields: Vec<_> = same_registers.filter(|(a, b)| a.1 != b.1).collect();
        let what = if theirs.status != mine.status {
            ["", "is undefined there", "faults there"][theirs.status as usize].to_owned()
        } else if mine.memory != theirs.memory {
            "memory".to_owned()
        } else if fields.is_empty() {
            continue;
        } else {
            let kinds: std::collections::BTreeSet<_> = fields
                .iter()
                .map(|(a, _)| a.0.trim_end_matches(|c: char| c.is_ascii_digit()))
                .collect();
            let mut kinds = kinds.into_iter().collect::<Vec<_>>().join(" ");
            for (bits, who) in
                [(mine.fpsr & !theirs.fpsr, "only ours"), (theirs.fpsr & !mine.fpsr, "only theirs")]
            {
                let names = [
                    (0, "IOC"),
                    (1, "DZC"),
                    (2, "OFC"),
                    (3, "UFC"),
                    (4, "IXC"),
                    (7, "IDC"),
                    (27, "QC"),
                ];
                let set = names.into_iter().filter(|(n, _)| bits >> n & 1 == 1);
                let set: Vec<_> = set.map(|(_, name)| name).collect();
                if !set.is_empty() {
                    kinds += &format!(", {} {who}", set.join(" "));
                }
            }
            kinds
        };
        different += 1;
        let entry = found.entry(format!("{op}: {what}")).or_default();
        entry.0 += 1;
        if entry.1.len() < examples {
            let mut text =
                format!("{:08x} nzcv {:x} fpcr {:08x}", case.word, before.nzcv >> 28, before.fpcr);
            for field in [5, 16, 10, 0] {
                let n = (case.word >> field & 31) as usize;
                let x = before.x.get(n).copied().unwrap_or(0);
                text += &format!("\n      {n:2}: V {:032x} X {x:016x}", before.v[n]);
            }
            fields.truncate(4);
            for (mine, theirs) in fields {
                text += &format!("\n      {}: ours {:x}, theirs {:x}", mine.0, mine.1, theirs.1);
            }
            entry.1.push(text);
        }
    }
    println!("{} cases of {} operations, {different} differ", records.len(), runs.len());
    if flags != 0 {
        println!("{flags} of the others have other flags in FPSR that are not sure");
    }
    for (what, (count, examples)) in found {
        let op = what.split(':').next().unwrap_or("");
        println!("{count:6} of {:6} {what}", runs[op]);
        examples.iter().for_each(|text| println!("    {text}"));
    }
}

fn main() {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    let text =
        |n: usize| arguments.get(n).unwrap_or_else(|| panic!("argument {n} is missing")).as_str();
    let number =
        |n: usize, default: u64| arguments.get(n).map_or(default, |t| t.parse().expect("a number"));
    match arguments.first().map(String::as_str) {
        Some("make") => {
            let mut ours = Ours::new();
            let mut out = header("our interpreter");
            let cases = ours.cases(number(2, 250) as usize, number(3, 1));
            for case in &cases {
                let after = ours.run(case.word, &case.before()).0;
                write_record(&mut out, case, &after);
            }
            std::fs::write(text(1), out).expect("the file is written");
            println!("{} cases", cases.len());
        }
        // Cases for each word of a file.
        Some("words") => {
            let mut ours = Ours::new();
            let mut out = header("our interpreter");
            let bytes = std::fs::read(text(2)).expect("the words");
            let count = number(3, 8) as usize;
            let mut random = Random(number(4, 1));
            let (mut all, mut left) = (0, BTreeMap::<String, usize>::new());
            for word in bytes.as_chunks::<4>().0.iter().map(|w| u32::from_le_bytes(*w)) {
                let op = decode(word);
                let mut found = 0;
                if let Some(op) = op.filter(|op| !matches!(op, Op::Svc | Op::Brk)) {
                    for _ in 0..8 * count {
                        if found == count {
                            break;
                        }
                        let Some(case) = ours.case_of(&mut random, op, word) else { continue };
                        if case.word == word || matches!(op, Op::LdrLit | Op::LdrLitSimd) {
                            let after = ours.run(case.word, &case.before()).0;
                            write_record(&mut out, &case, &after);
                            found += 1;
                        }
                    }
                }
                all += found;
                if found == 0 {
                    *left.entry(format!("{op:?}")).or_default() += 1;
                }
            }
            std::fs::write(text(1), out).expect("the file is written");
            println!("{all} cases; words without one: {left:?}");
        }
        Some("inputs") => {
            let mut out = Vec::new();
            for (case, _) in read_file(text(1)).1 {
                out.extend(u64::from(case.word).to_le_bytes());
                out.extend(case.before().to_bytes());
            }
            std::fs::write(text(2), out).expect("the file is written");
        }
        Some("pack") => {
            let states = std::fs::read(text(2)).expect("the states");
            let mut out = header("another emulator");
            let records = read_file(text(1)).1;
            assert_eq!(states.len(), records.len() * STATE_BYTES, "a state for each case");
            for ((case, _), state) in records.iter().zip(states.as_chunks::<STATE_BYTES>().0) {
                write_record(&mut out, case, &State::from_bytes(state));
            }
            std::fs::write(text(3), out).expect("the file is written");
        }
        Some("compare") => {
            let (source, records) = read_file(text(1));
            println!("Compared with {source}");
            compare(Ours::new(), &records, number(2, 1) as usize, |_, _| 0);
        }
        Some("recompiler") => {
            let (source, records) = read_file(text(1));
            println!("The recompiler compared with {source}");
            let jit = nx2_jit::Jit::new(nx2_jit::Options { fast_fp: false, ..Default::default() })
                .expect("a host that it is for");
            let ours = Ours::with(|space| jit.core(space, Arc::new(NoClock)));
            compare(ours, &records, number(2, 1) as usize, nx2_jit::unsure_flags);
            println!("{}", jit.counts());
        }
        #[cfg(target_arch = "aarch64")]
        Some("run") => {
            // It stops here, and not after the work, when the file cannot be written.
            let mut file = std::fs::File::create(text(1)).expect("the file can be written");
            let cases = Ours::new().cases(number(2, 250) as usize, number(3, 1));
            let (source, out) = native::run_all(&cases);
            println!("{source}");
            std::io::Write::write_all(&mut file, &out).expect("the file is written");
        }
        #[cfg(target_arch = "aarch64")]
        Some("litmus") => {
            let mut lines = String::new();
            for litmus in litmus::ALL {
                let (rounds, shown) = native::run_litmus(litmus);
                let wrong = if litmus.allowed || shown == 0 { "" } else { ": NOT ALLOWED" };
                let line = format!("{shown:8} of {rounds:8} {}{wrong}\n", litmus.name);
                print!("{line}");
                lines += &line;
            }
            std::fs::write(text(1), lines).expect("the file is written");
        }
        _ => {
            panic!(
                "run and litmus (on Arm), make, words, inputs, pack, compare or recompiler: see the top of main.rs"
            )
        }
    }
}
