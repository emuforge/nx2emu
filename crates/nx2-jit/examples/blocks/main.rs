//! Counts what a game's start runs, and records its most frequent blocks as input for the recompiler's tests.
//!
//! ```text
//! blocks count GAME
//! blocks record GAME FILE [COUNT]
//! ```
//!
//! It runs until the first call that is not known. **FILE holds the game's code and memory:** it is input for programs
//! only, and never goes into the repository. What is printed is only counts, by the names in the decoder's table.

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex, MutexGuard, RwLock};

use nx2_cpu::{Cpu, Exit, Halt, Interpreter, Op, ThreadContext, decode};
use nx2_mem::{AddressSpace, FaultKind, Permission, PhysicalMemory};
use nx2_types::{Clock, PAGE_SIZE, PAddr, VAddr};

/// The longest block.
const LONGEST: usize = 64;

struct Still;
impl Clock for Still {
    fn ticks(&self) -> u64 {
        0
    }
    fn unix_seconds(&self) -> i64 {
        0
    }
}

#[derive(Default)]
struct Counts {
    operations: HashMap<Op, u64>,
    blocks: HashMap<u64, u64>,
    /// The addresses of all instructions that ran.
    places: HashSet<u64>,
    /// Their words.
    words: HashSet<u32>,
}

/// What one thread of the host has seen.
#[derive(Default)]
struct Seen {
    counts: Counts,
    /// The address after the last instruction, when the block goes on there, and how long it is.
    next: u64,
    length: usize,
}

/// What each thread of the host has seen.
static ALL: Mutex<Vec<Arc<Mutex<Seen>>>> = Mutex::new(Vec::new());

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().expect("no panic under the lock")
}

thread_local! {
    static SEEN: Arc<Mutex<Seen>> = {
        let seen = Arc::new(Mutex::default());
        lock(&ALL).push(Arc::clone(&seen));
        seen
    };
}

/// Takes together what all threads have seen.
fn counts() -> Counts {
    let mut all = Counts::default();
    for seen in lock(&ALL).drain(..) {
        let counts = std::mem::take(&mut lock(&seen).counts);
        counts.operations.iter().for_each(|(&op, n)| *all.operations.entry(op).or_default() += n);
        counts.blocks.iter().for_each(|(&at, n)| *all.blocks.entry(at).or_default() += n);
        all.places.extend(counts.places);
        all.words.extend(counts.words);
    }
    all
}

/// The interpreter, one instruction at a time, with [`see`] before each.
struct Seeing {
    space: AddressSpace,
    inner: Interpreter,
    halt: Halt,
}

impl Seeing {
    fn new(space: &AddressSpace, clock: Arc<dyn Clock>) -> Self {
        let inner = Interpreter::new(space.clone(), clock);
        Self { space: space.clone(), inner, halt: Halt::default() }
    }
}

impl Cpu for Seeing {
    fn run(&mut self, t: &mut ThreadContext, budget: u64) -> Exit {
        for _ in 0..budget {
            if self.halt.take() {
                break;
            }
            let mut word = [0; 4];
            if self.space.fetch(VAddr(t.pc), &mut word).is_ok() {
                see(&self.space, t, u32::from_le_bytes(word));
            }
            let exit = self.inner.run(t, 1);
            if exit != Exit::Preempted {
                return exit;
            }
        }
        Exit::Preempted
    }

    fn halt(&self) -> Halt {
        self.halt.clone()
    }

    fn invalidate(&mut self, start: VAddr, size: u64) {
        self.inner.invalidate(start, size);
    }
}

fn ends_a_block(op: Option<Op>) -> bool {
    use Op::{B, BCond, BranchReg, Brk, Cbz, Svc, Tbz};
    matches!(op, None | Some(B | BCond | BranchReg | Brk | Cbz | Svc | Tbz))
}

/// The blocks to record: how often each runs before that.
static WANTED: RwLock<Option<HashMap<u64, u64>>> = RwLock::new(None);
static RECORDS: Mutex<Vec<(u64, Vec<u8>)>> = Mutex::new(Vec::new());

fn see(space: &AddressSpace, t: &ThreadContext, word: u32) {
    let op = decode(word);
    SEEN.with(|seen| {
        let mut seen = lock(seen);
        if let Some(op) = op {
            *seen.counts.operations.entry(op).or_default() += 1;
        }
        if seen.counts.places.insert(t.pc) {
            seen.counts.words.insert(word);
        }
        if seen.next != t.pc || seen.length == LONGEST {
            seen.length = 0;
            let times = seen.counts.blocks.entry(t.pc).or_default();
            *times += 1;
            let wanted = WANTED.read().expect("no panic under the lock");
            if wanted.as_ref().and_then(|w| w.get(&t.pc)) == Some(times)
                && let Some(record) = record(space, t)
            {
                lock(&RECORDS).push((t.pc, record));
            }
        }
        seen.length += 1;
        // 1 is no instruction's address.
        seen.next = if ends_a_block(op) { 1 } else { t.pc + 4 };
    });
}

/// The block at `t.pc`: its instructions, the registers, and the pages of memory that it uses.
///
/// Numbers of eight bytes: address, instructions, pages, X0 to X30, SP, NZCV, FPCR, FPSR, TPIDR, TPIDRRO, and V0 to V31.
/// Then the instructions, and each page behind its address.
fn record(space: &AddressSpace, t: &ThreadContext) -> Option<Vec<u8>> {
    let mut words = Vec::new();
    while words.len() < LONGEST {
        let mut word = [0; 4];
        space.fetch(VAddr(t.pc + 4 * words.len() as u64), &mut word).ok()?;
        words.push(u32::from_le_bytes(word));
        if ends_a_block(decode(u32::from_le_bytes(word))) {
            break;
        }
    }
    // It runs in a space of its own, which gets each page that it asks for.
    let count = 40;
    let memory = PhysicalMemory::new(count * PAGE_SIZE);
    let own = AddressSpace::new(memory.clone(), 39);
    let mut pages: Vec<(VAddr, Vec<u8>)> = Vec::new();
    let mut page = vec![0; PAGE_SIZE as usize];
    loop {
        let mut copy = t.clone();
        let mut cpu = Interpreter::new(own.clone(), Arc::new(Still));
        for (n, (_, content)) in pages.iter().enumerate() {
            memory.copy_in(PAddr(n as u64 * PAGE_SIZE), content);
        }
        let ended = cpu.run(&mut copy, words.len() as u64);
        let Exit::MemoryFault(fault) = ended else { break };
        let at = fault.address.page();
        if fault.kind == FaultKind::Unaligned || pages.len() as u64 == count {
            return None;
        }
        space.copy_out(at, &mut page).ok()?;
        let place = PAddr(pages.len() as u64 * PAGE_SIZE);
        let all = Permission { read: true, write: true, execute: true };
        own.map(at, place, PAGE_SIZE, all).ok()?;
        pages.push((at, page.clone()));
    }
    let mut out = Vec::new();
    let head = [t.pc, words.len() as u64, pages.len() as u64];
    let rest = [t.sp, t.nzcv.into(), t.fpcr.into(), t.fpsr.into(), t.tpidr_el0, t.tpidrro_el0];
    head.iter().chain(&t.x).chain(&rest).for_each(|n| out.extend(n.to_le_bytes()));
    t.v.iter().for_each(|v| out.extend(v.to_le_bytes()));
    words.iter().for_each(|w| out.extend(w.to_le_bytes()));
    for (at, content) in pages {
        out.extend(at.0.to_le_bytes());
        out.extend(content);
    }
    Some(out)
}

/// Runs the game's start, and gives what was counted.
fn start(game: &str) -> Counts {
    let title = nx2_core::open(Path::new(game)).expect("the game opens");
    let options = nx2_core::Options {
        strict: true,
        cpu: Some(Box::new(|space, clock| Box::new(Seeing::new(space, clock)))),
        ..Default::default()
    };
    let mut machine = nx2_core::Machine::load(&title, options).expect("the game loads");
    println!("{:?}", machine.run(&AtomicBool::new(false)));
    counts()
}

fn main() {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    match arguments.iter().map(String::as_str).collect::<Vec<_>>()[..] {
        ["count", game] => {
            let counts = start(game);
            let mut operations: Vec<_> = counts.operations.into_iter().collect();
            operations.sort_by_key(|&(_, n)| std::cmp::Reverse(n));
            let all: u64 = operations.iter().map(|&(_, n)| n).sum();
            let (places, blocks) = (counts.places.len(), counts.blocks.len());
            println!("{all} instructions at {places} addresses, in {blocks} blocks");
            let mut sum = 0;
            for (op, n) in operations {
                sum += n;
                let part = |n: u64| n as f64 * 100.0 / all as f64;
                println!("{n:12} {:6.2}% {:6.2}% {op:?}", part(n), part(sum));
            }
        }
        ["record", game, file, ref count @ ..] => {
            let count = count.first().map_or(400, |n| n.parse().expect("a number"));
            let mut blocks: Vec<_> = start(game).blocks.into_iter().collect();
            blocks.sort_by_key(|&(_, n)| std::cmp::Reverse(n));
            let times: HashMap<_, _> = blocks.iter().copied().collect();
            // In the middle of all its runs, and not at the first, which can be unlike all others.
            let wanted = blocks.iter().take(count).map(|&(at, n)| (at, n / 2 + 1)).collect();
            *WANTED.write().expect("no panic under the lock") = Some(wanted);
            start(game);
            let mut records = std::mem::take(&mut *lock(&RECORDS));
            records.sort_by_key(|(at, _)| std::cmp::Reverse(times[at]));
            let mut out = Vec::new();
            for (at, record) in &records {
                out.extend(times[at].to_le_bytes());
                out.extend(record);
            }
            std::fs::write(file, &out).expect("the file is written");
            println!("{} blocks, {} bytes", records.len(), out.len());
        }
        ["words", game, file, seconds] => {
            let title = nx2_core::open(Path::new(game)).expect("the game opens");
            let options = nx2_core::Options {
                strict: true,
                drawing: nx2_core::Drawing::Count,
                cpu: Some(Box::new(|space, clock| Box::new(Seeing::new(space, clock)))),
                ..Default::default()
            };
            let mut machine = nx2_core::Machine::load(&title, options).expect("the game loads");
            let stop = Arc::new(AtomicBool::new(false));
            let (flag, time) = (stop.clone(), seconds.parse().expect("a number"));
            std::thread::spawn(move || {
                std::thread::sleep(std::time::Duration::from_secs(time));
                flag.store(true, std::sync::atomic::Ordering::SeqCst);
            });
            println!("{:?}", machine.run(&stop));
            let counts = counts();
            let mut words: Vec<u32> = counts.words.into_iter().collect();
            words.sort_unstable();
            println!("{} addresses, {} words", counts.places.len(), words.len());
            let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            std::fs::write(file, bytes).expect("the file is written");
        }
        _ => panic!("count GAME, record GAME FILE [COUNT], or words GAME FILE SECONDS"),
    }
}
