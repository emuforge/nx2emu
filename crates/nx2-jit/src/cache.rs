//! The generated code of an address space, for all of its cores.
//!
//! Everything changes under one lock. Without it, cores only run code, and read their own table. A jump from block to block
//! is changed while they run it: its distance is one aligned number, which the host reads at once. So a block is taken
//! away by taking away the ways to it: a core that is in it comes to its end, or to that of a loop's body, and finds it no
//! more.

use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{BufWriter, Write as _};
use std::sync::atomic::{
    AtomicBool, AtomicU32, AtomicU64,
    Ordering::{Acquire, Relaxed, Release, SeqCst},
};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError, Weak};

use nx2_mem::AddressSpace;
use nx2_types::PAGE_SIZE;

use nx2_cpu::ThreadContext;

use crate::core::Core;
use crate::trace::{Step, Trace, Usual, jump};
use crate::translate::{
    self, AHEAD, Around, Atomic, ENTRIES, NUMBERS, Outside, Place, Ticks, WORD_ARITHMETIC,
    WORD_ATOMIC, WORD_BUDGET, WORD_CORE, WORD_COUNTS, WORD_ENTRIES, WORD_FAST_CLOCK,
    WORD_FAST_TABLE, WORD_MXCSR, WORD_NUMBERS, WORD_PADDR_MASK, WORD_STACK, WORD_TICKS,
    WORD_VERSIONS, WORDS,
};
use crate::{Counts, Options};

/// For each of the two parts of a block. Checked when one is added.
const LONGEST_CODE: usize = 0x8000;
/// Bytes of code for each byte of [`Tally`].
const CODE_FOR_TALLIES: usize = 64;
/// How often a block at an address can be made to count.
const COUNTED: u8 = 3;
/// How often the host stops at small operands of an instruction, until code looks for them itself. A stop takes much longer.
const STOPS: u32 = 8;

/// The numbers of the pages that these are in, each once.
fn pages_of(parts: &[(u64, u64)]) -> Vec<u64> {
    let all = parts.iter().flat_map(|(at, size)| at / PAGE_SIZE..=(at + size - 1) / PAGE_SIZE);
    let mut pages: Vec<_> = all.collect();
    pages.sort_unstable();
    pages.dedup();
    pages
}

/// What the cache keeps of a core.
pub struct Table {
    /// See [`WORD_BUDGET`] and [`WORD_ENTRIES`].
    entries: Box<[AtomicU64]>,
    /// Whether the core is in generated code, or still needs to know what its code was.
    inside: AtomicBool,
}

impl Table {
    fn new() -> Self {
        let entries = (0..WORDS).map(|_| AtomicU64::new(0)).collect();
        let table = Self { entries, inside: AtomicBool::new(false) };
        table.clear(WORD_ENTRIES);
        for (word, number) in table.entries[WORD_NUMBERS..].iter().zip(NUMBERS) {
            word.store(number, Relaxed);
        }
        table.entries[WORD_PADDR_MASK].store(0x0000_00ff_ffff_f000, Relaxed);
        table
    }

    /// Where the entry for an address is. Generated code does the same.
    fn index(pc: u64) -> usize {
        WORD_ENTRIES + (pc as usize >> 2 & (ENTRIES - 1)) * 2
    }

    /// An empty entry has the address 0, which belongs to the first one only. So that one gets the address of another.
    fn clear(&self, index: usize) {
        self.entries[index].store(if index == WORD_ENTRIES { 4 } else { 0 }, SeqCst);
    }

    /// The code for an address. The core is inside from then on.
    #[inline]
    pub fn find(&self, pc: u64) -> Option<usize> {
        self.inside.store(true, SeqCst);
        let index = Self::index(pc);
        if self.entries[index].load(Acquire) == pc {
            return Some(self.entries[index + 1].load(Acquire) as usize);
        }
        self.leave();
        None
    }

    /// Instructions that may still be done, for generated code.
    pub fn budget(&self) -> &AtomicU64 {
        &self.entries[WORD_BUDGET]
    }

    /// MXCSR for generated code.
    pub fn control(&self) -> &AtomicU64 {
        &self.entries[WORD_MXCSR]
    }

    /// What atomic accesses are done with. The core stays where it is while it is inside.
    pub fn atomic(&self, function: Atomic, core: &Core) {
        self.entries[WORD_ATOMIC].store(function as usize as u64, Relaxed);
        self.entries[WORD_CORE].store(&raw const *core as u64, Relaxed);
        self.entries[WORD_VERSIONS].store(core.space.versions().as_ptr() as u64, Relaxed);
        self.entries[WORD_FAST_TABLE].store(core.space.fast_table() as u64, Relaxed);
    }

    /// What the interpreter's arithmetic is done with. The counts have to be there while the core is inside.
    pub fn arithmetic(&self, function: Outside, counts: &Counts) {
        self.entries[WORD_ARITHMETIC].store(function as usize as u64, Relaxed);
        self.entries[WORD_COUNTS].store(&raw const *counts as u64, Relaxed);
    }

    /// Reads the guest counter ticks. `WORD_CORE` holds the core passed to `function`, and
    /// `fast_clock` optionally points to a pinned `tsc::FastClock` for the inline `rdtsc` path.
    pub fn ticks(&self, function: Ticks, fast_clock: usize) {
        self.entries[WORD_TICKS].store(function as usize as u64, Relaxed);
        self.entries[WORD_FAST_CLOCK].store(fast_clock as u64, Relaxed);
    }

    /// The host's stack pointer where generated code returns.
    pub fn stack(&self) -> &AtomicU64 {
        &self.entries[WORD_STACK]
    }

    #[inline]
    pub fn leave(&self) {
        if self.inside.load(Relaxed) {
            self.inside.store(false, Release);
        }
    }
}

struct Block {
    code: usize,
    /// What it depends on: addresses and bytes.
    parts: Box<[(u64, u64)]>,
    /// The link to its own start, when it is a loop.
    again: Option<u32>,
    tally: Option<Tally>,
    /// For the mode that checks.
    trace: Option<Arc<Trace>>,
}

/// Where a block counts, and the addresses of its conditional jumps, with whether it goes on where they go.
struct Tally {
    at: usize,
    jumps: Box<[(u64, bool)]>,
}

struct Made {
    code: usize,
    pc: u64,
    /// The address of each instruction, seen from `pc`.
    steps: Box<[i32]>,
    places: Box<[Place]>,
}

/// A jump from a block to another one: the host's addresses of its distance, and of where it goes while that block is not
/// known.
#[derive(Clone, Copy)]
struct Link {
    at: usize,
    stub: usize,
}

#[derive(Default)]
struct State {
    /// The first blocks go here, and the next one there: first their code, and then what is seldom needed.
    start: [usize; 2],
    used: [usize; 2],
    /// By their addresses.
    blocks: HashMap<u64, Block>,
    /// The blocks that depend on something in a page, by the page's number.
    pages: HashMap<u64, Vec<u64>>,
    /// The code of all blocks since the start, also of those that were taken away, in the order of their code.
    made: Vec<Made>,
    links: Vec<Link>,
    /// The links that go to the block at an address.
    to: HashMap<u64, Vec<u32>>,
    tables: Vec<Arc<Table>>,
    /// Bytes used for [`Tally`].
    tallies: usize,
    /// What the blocks have counted: how often a conditional jump was taken, and how often it was come to.
    jumps: BTreeMap<u64, (u64, u64)>,
    usual: Usual,
    /// How often the host has stopped at small operands of an instruction.
    stops: BTreeMap<u64, u32>,
    /// How often a block at this address has been made to count.
    counted: HashMap<u64, u8>,
    /// The memory is full, and somebody waits until all cores have left it.
    full: bool,
    /// Optional `/tmp/perf-<pid>.map` writer when `NX2EMU_JIT_PERFMAP=1` is set.
    perfmap: Option<BufWriter<File>>,
}

/// Memory for generated code, and what is in it.
pub struct Cache {
    memory: *mut u8,
    size: usize,
    /// Where blocks go to leave.
    pub back: usize,
    /// What blocks call and jump to, as in [`translate::Shared`].
    outside: usize,
    atomic: usize,
    ticks: usize,
    miss: usize,
    look_up: usize,
    rsqrte_lut: usize,
    recpe_lut: usize,
    state: Mutex<State>,
    /// How many blocks were made.
    blocks: Arc<AtomicU64>,
    /// How many runs a block counts.
    often: u32,
    /// Emit native fast-FP without per-op NaN/tiny fallback traps.
    fast_fp: bool,
    /// In the mode that checks, only one core runs at a time.
    pub turn: Mutex<()>,
}

// SAFETY: code is only written under the lock, to where no core runs, and the distance of a jump is atomic.
unsafe impl Send for Cache {}
// SAFETY: as above.
unsafe impl Sync for Cache {}

impl Drop for Cache {
    fn drop(&mut self) {
        // SAFETY: it is its own mapping, and the cores, which run the code, all have a share of `self`.
        unsafe { libc::munmap(self.memory.cast(), self.size + self.size / CODE_FOR_TALLIES) };
    }
}

impl Cache {
    /// `size` bytes for code. `blocks` counts those that are made. A block is made again after `often` runs.
    pub fn new(size: usize, blocks: Arc<AtomicU64>, often: u32, fast_fp: bool) -> Self {
        // Jumps reach 2 GB.
        assert!((4 * LONGEST_CODE..1 << 31).contains(&(size + size / CODE_FOR_TALLIES)));
        let flags = libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE;
        let all = libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC;
        // What blocks count is behind the code, so that they reach it.
        let whole = size + size / CODE_FOR_TALLIES;
        // SAFETY: it is a new mapping, which replaces none.
        let memory = unsafe { libc::mmap(std::ptr::null_mut(), whole, all, flags, -1, 0) };
        assert!(memory != libc::MAP_FAILED, "{}", std::io::Error::last_os_error());
        let shared = translate::shared();
        let start = memory as usize;
        let cache = Self {
            memory: memory.cast(),
            size,
            back: start + shared.back,
            outside: start + shared.outside,
            atomic: start + shared.atomic,
            ticks: start + shared.ticks,
            miss: start + shared.miss,
            look_up: start + shared.look_up,
            rsqrte_lut: start + shared.rsqrte_lut,
            recpe_lut: start + shared.recpe_lut,
            state: Mutex::default(),
            blocks,
            often,
            fast_fp,
            turn: Mutex::default(),
        };
        let mut state = cache.lock();
        state.used = [0, cache.half()];
        cache.put(&mut state, 0, &shared.code);
        state.start = state.used;
        if std::env::var("NX2EMU_JIT_PERFMAP")
            .is_ok_and(|value| !value.is_empty() && !value.starts_with('0'))
            && let Ok(file) = File::create(format!("/tmp/perf-{}.map", std::process::id()))
        {
            let mut w = BufWriter::new(file);
            let stubs = [
                (start, shared.miss, "jit_shared_enter"),
                (start + shared.miss, shared.back - shared.miss, "jit_shared_miss"),
                (start + shared.back, shared.outside - shared.back, "jit_shared_back"),
                (start + shared.outside, shared.atomic - shared.outside, "jit_shared_outside"),
                (start + shared.atomic, shared.ticks - shared.atomic, "jit_shared_atomic"),
                (start + shared.ticks, shared.look_up - shared.ticks, "jit_shared_ticks"),
                (
                    start + shared.look_up,
                    shared.rsqrte_lut - shared.look_up,
                    "jit_shared_look_up",
                ),
            ];
            for (addr, len, name) in stubs {
                let _ = writeln!(w, "{addr:x} {len:x} {name}");
            }
            let _ = w.flush();
            state.perfmap = Some(w);
        }
        drop(state);
        cache
    }

    pub fn code(&self) -> std::ops::Range<usize> {
        let start = self.memory as usize;
        start..start + self.size
    }

    /// Where what is seldom needed starts.
    fn half(&self) -> usize {
        (self.size / 2).next_multiple_of(16)
    }

    pub fn table(&self) -> Arc<Table> {
        let table = Arc::new(Table::new());
        let mut state = self.lock();
        // Those of cores that are gone.
        state.tables.retain(|table| Arc::strong_count(table) > 1);
        state.tables.push(Arc::clone(&table));
        drop(state);
        table
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Whether there is room for another block.
    fn has_room(&self, state: &State) -> bool {
        let [near, far] = state.used;
        near + LONGEST_CODE <= self.half() && far + LONGEST_CODE <= self.size
    }

    /// Adds code to one of the two parts.
    fn put(&self, state: &mut State, part: usize, code: &[u8]) -> usize {
        let end = [self.half(), self.size][part];
        assert!(code.len() <= LONGEST_CODE && state.used[part] + code.len() <= end);
        // SAFETY: there is room behind what is used, and no core runs there.
        let at = unsafe {
            let at = self.memory.add(state.used[part]);
            at.copy_from_nonoverlapping(code.as_ptr(), code.len());
            at
        };
        state.used[part] = (state.used[part] + code.len()).next_multiple_of(16);
        at as usize
    }

    /// Lets a jump go to `target`.
    fn lead(&self, link: Link, target: usize) {
        assert!(self.code().contains(&link.at) && link.at.is_multiple_of(4));
        let distance = target as i64 - (link.at as i64 + 4);
        // SAFETY: it is aligned and in the memory, which lives as long as `self`. Everybody changes it as an atomic number.
        let at = unsafe { &*(link.at as *const AtomicU32) };
        at.store(distance as i32 as u32, SeqCst);
    }

    /// The code for the block at `pc`. It is made from `trace` when it is not there. The core of `table` can still be inside,
    /// so that `link` means what it did there, and it is inside when this returns. It finds the block by itself the next
    /// time, and so does the link.
    pub fn block(
        &self,
        table: &Table,
        pc: u64,
        mut link: Option<u32>,
        trace: impl FnOnce(&Usual) -> Trace,
    ) -> usize {
        let mut state = self.lock();
        if state.full {
            link = None;
            table.leave();
            while state.full {
                state = self.wait(state);
            }
        }
        if !self.has_room(&state) {
            link = None;
            table.leave();
            state = self.start_again(state);
        }
        let known = state.blocks.get(&pc).map(|block| block.code);
        let code = known.unwrap_or_else(|| {
            let trace = trace(&state.usual);
            self.make(&mut state, pc, trace)
        });
        if let Some(link) = link {
            self.lead(state.links[link as usize], code);
            state.to.entry(pc).or_default().push(link);
        }
        let index = Table::index(pc);
        table.entries[index + 1].store(code as u64, Release);
        table.entries[index].store(pc, SeqCst);
        table.inside.store(true, SeqCst);
        code
    }

    /// Memory for a block to count in, when it has something to find out.
    fn tally(&self, state: &mut State, pc: u64, trace: &Trace) -> Option<Tally> {
        let counted = state.counted.entry(pc).or_default();
        if !trace.unknown || self.often == 0 || *counted == COUNTED {
            return None;
        }
        let conditional = |step: &&Step| jump(step).is_some_and(|(_, conditional)| conditional);
        let jumps: Box<[_]> =
            trace.steps.iter().filter(conditional).map(|step| (step.pc, step.follows)).collect();
        let size = 4 * (jumps.len() + 1);
        if state.tallies + size > self.size / CODE_FOR_TALLIES {
            return None;
        }
        *counted += 1;
        let tally = Tally { at: self.memory as usize + self.size + state.tallies, jumps };
        state.tallies += size;
        for (n, count) in self.counts(&tally).iter().enumerate() {
            count.store(if n == 0 { self.often } else { 0 }, Relaxed);
        }
        Some(tally)
    }

    fn counts(&self, tally: &Tally) -> &[AtomicU32] {
        let end = self.memory as usize + self.size + self.size / CODE_FOR_TALLIES;
        assert!(tally.at + 4 * (tally.jumps.len() + 1) <= end);
        // SAFETY: it is in the memory, which lives as long as `self`, and aligned. Code changes it with one access at a time.
        unsafe { std::slice::from_raw_parts(tally.at as *const AtomicU32, tally.jumps.len() + 1) }
    }

    /// The block at `pc` has counted down its runs. It is taken away, and the next one there goes along the usual way.
    pub fn often(&self, pc: u64) {
        let mut state = self.lock();
        let Some(tally) = state.blocks.get_mut(&pc).and_then(|block| block.tally.take()) else {
            return;
        };
        let counts = self.counts(&tally);
        // Another core can have done this, and the block counts for the next time.
        if counts[0].load(Relaxed).cast_signed() >= 0 {
            state.blocks.get_mut(&pc).expect("it was just there").tally = Some(tally);
            return;
        }
        // Cores that count at the same time can lose some, which only matters where both ways are equal.
        let mut seen = u64::from(self.often);
        for (&(at, follows), left) in tally.jumps.iter().zip(&counts[1..]) {
            let left = u64::from(left.load(Relaxed)).min(seen);
            let known = state.jumps.entry(at).or_default();
            known.0 += if follows { seen - left } else { left };
            known.1 += seen;
            let usual = 2 * known.0 > known.1;
            state.usual.taken.insert(at, usual);
            seen -= left;
        }
        self.take_away(&mut state, pc);
    }

    /// The host has stopped at a small operand of the instruction at `pc`, in the block with `code`. After some of these, the
    /// block is taken away, and the next ones look for small operands.
    pub fn small(&self, code: usize, pc: u64) {
        let mut state = self.lock();
        let stops = state.stops.entry(pc).or_default();
        *stops += 1;
        if *stops < STOPS.min(self.often) || self.often == 0 {
            return;
        }
        state.usual.small.insert(pc);
        let block = Self::made(&state, code).pc;
        self.take_away(&mut state, block);
    }

    /// What the block at `pc` was made from, in the mode that checks.
    pub fn trace(&self, pc: u64, trace: impl FnOnce(&Usual) -> Trace) -> Arc<Trace> {
        let state = self.lock();
        let known = state.blocks.get(&pc).and_then(|block| block.trace.clone());
        known.unwrap_or_else(|| Arc::new(trace(&state.usual)))
    }

    fn make(&self, state: &mut State, pc: u64, trace: Trace) -> usize {
        let tally = self.tally(state, pc, &trace);
        let first = state.links.len();
        let start = self.memory as i64 + state.used[0] as i64;
        let around = Around {
            far: state.used[1] as i64 - state.used[0] as i64,
            back: self.back as i64 - start,
            miss: self.miss as i64 - start,
            look_up: self.look_up as i64 - start,
            outside: self.outside as i64 - start,
            atomic: self.atomic as i64 - start,
            ticks: self.ticks as i64 - start,
            rsqrte_lut: self.rsqrte_lut as i64 - start,
            recpe_lut: self.recpe_lut as i64 - start,
            tally: tally.as_ref().map(|tally| tally.at as i64 - start),
            fast_fp: self.fast_fp && !trace.exact,
        };
        let made = translate::translate(&trace, first as u32, around);
        let code = self.put(state, 0, &made.code);
        let far_code = self.put(state, 1, &made.far);
        static DUMP_PCS: OnceLock<Vec<u64>> = OnceLock::new();
        let dump_pcs = DUMP_PCS.get_or_init(|| {
            std::env::var("NX2EMU_JIT_DUMP_PC").ok().map_or_else(Vec::new, |val| {
                val.split(',')
                    .filter_map(|s| u64::from_str_radix(s.trim().trim_start_matches("0x"), 16).ok())
                    .collect()
            })
        });
        if dump_pcs.contains(&pc) {
            let ops: Vec<String> = trace
                .steps
                .iter()
                .map(|s| format!("{:x}:{:?}({:08x})", s.pc.wrapping_sub(pc), s.op, s.word))
                .collect();
            eprintln!(
                "[JIT_DUMP] pc=0x{pc:x} steps={} loop={} near={}B far={}B ops=[{}]",
                trace.steps.len(),
                made.again.is_some(),
                made.code.len(),
                made.far.len(),
                ops.join(", ")
            );
        }
        if let Some(w) = state.perfmap.as_mut() {
            let kind = if made.again.is_some() { "loop" } else { "blk" };
            let nsteps = trace.steps.len();
            let _ = writeln!(w, "{code:x} {:x} jit_{kind}_0x{pc:x}_n{nsteps}", made.code.len());
            if !made.far.is_empty() {
                let _ =
                    writeln!(w, "{far_code:x} {:x} jit_far_0x{pc:x}_n{nsteps}", made.far.len());
            }
            if state.made.len() & 255 == 0 {
                let _ = w.flush();
            }
        }
        let at = |position: i64| (start + position) as usize;
        for link in made.links {
            let link = Link { at: at(link.at), stub: at(link.stub) };
            self.lead(link, link.stub);
            state.links.push(link);
        }
        let again = made.again.map(|(link, head)| {
            let link = first as u32 + link;
            self.lead(state.links[link as usize], at(head));
            link
        });
        let steps = trace.steps.iter().map(|step| step.pc.wrapping_sub(pc) as i32).collect();
        state.made.push(Made { code, pc, steps, places: made.places.into() });
        for page in pages_of(&trace.parts) {
            state.pages.entry(page).or_default().push(pc);
        }
        let parts = trace.parts.as_slice().into();
        let trace = trace.exact.then(|| Arc::new(trace));
        state.blocks.insert(pc, Block { code, parts, again, tally, trace });
        self.blocks.fetch_add(1, SeqCst);
        code
    }

    fn wait<'a>(&'a self, state: MutexGuard<'a, State>) -> MutexGuard<'a, State> {
        drop(state);
        std::thread::yield_now();
        self.lock()
    }

    /// Empties the memory, once all cores have left it. They do so at the end of the block that they are in.
    fn start_again<'a>(&'a self, mut state: MutexGuard<'a, State>) -> MutexGuard<'a, State> {
        state.full = true;
        let all: Vec<u64> = state.blocks.keys().copied().collect();
        all.into_iter().for_each(|pc| self.take_away(&mut state, pc));
        while state.tables.iter().any(|table| table.inside.load(SeqCst)) {
            state = self.wait(state);
        }
        state.used = state.start;
        state.tallies = 0;
        state.made.clear();
        state.links.clear();
        state.to.clear();
        state.full = false;
        state
    }

    fn take_away(&self, state: &mut State, pc: u64) {
        let Some(block) = state.blocks.remove(&pc) else { return };
        for page in pages_of(&block.parts) {
            if let Some(all) = state.pages.get_mut(&page) {
                all.retain(|&other| other != pc);
            }
        }
        for link in state.to.remove(&pc).unwrap_or_default().into_iter().chain(block.again) {
            let link = state.links[link as usize];
            self.lead(link, link.stub);
        }
        let index = Table::index(pc);
        for table in &state.tables {
            if table.entries[index].load(SeqCst) == pc {
                table.clear(index);
            }
        }
    }

    /// Takes away what was made from code in `size` bytes at `start`. No core starts such a block from now on.
    pub fn invalidate(&self, start: u64, size: u64) {
        let mut state = self.lock();
        let end = start.saturating_add(size);
        let pages = start / PAGE_SIZE..=end.saturating_sub(1) / PAGE_SIZE;
        // By the smaller number of pages.
        let near: Vec<u64> = if pages.end() - pages.start() < state.pages.len() as u64 {
            pages.filter_map(|page| state.pages.get(&page)).flatten().copied().collect()
        } else {
            let inside = state.pages.iter().filter(|(page, _)| pages.contains(page));
            inside.flat_map(|(_, all)| all).copied().collect()
        };
        let touched: Vec<u64> = near
            .into_iter()
            .filter(|pc| {
                let parts = state.blocks.get(pc).map_or(&[][..], |block| &block.parts);
                parts.iter().any(|&(at, size)| at < end && at + size > start)
            })
            .collect();
        for pc in touched {
            state.counted.remove(&pc);
            self.take_away(&mut state, pc);
        }
        // Other code can be there next: O(log N + K) range removal avoids scanning every 4-byte
        // instruction slot under the global cache lock when invalidating large data/DMA ranges.
        fn remove_map_range<V>(map: &mut BTreeMap<u64, V>, start: u64, end: u64) {
            let keys: Vec<u64> = map.range(start..end).map(|(&at, _)| at).collect();
            for at in keys {
                map.remove(&at);
            }
        }
        let State { usual, jumps, stops, .. } = &mut *state;
        remove_map_range(&mut usual.taken, start, end);
        let small_keys: Vec<u64> = usual.small.range(start..end).copied().collect();
        for at in small_keys {
            usual.small.remove(&at);
        }
        remove_map_range(jumps, start, end);
        remove_map_range(stops, start, end);
    }

    /// The block that has the host address `code`, in which the core still is.
    fn made(state: &State, code: usize) -> &Made {
        &state.made[state.made.partition_point(|made| made.code <= code) - 1]
    }

    /// What is known of the host address `code`, the address of its instruction, and the length of its block. The core has to
    /// be inside.
    pub fn place(&self, code: usize) -> (Place, u64, usize) {
        let state = self.lock();
        let made = Self::made(&state, code);
        let after = made.places.partition_point(|place| place.at as usize <= code - made.code);
        let place = made.places[after - 1];
        let step = made.steps[place.index as usize];
        (place, made.pc.wrapping_add_signed(step.into()), made.steps.len())
    }

    /// Runs from the block at `code` on, until something has to be done outside.
    ///
    /// # Safety
    /// `code` is from [`Cache::block`] or [`Table::find`], and the core has been inside since. `view` is that of the
    /// address space, and a handler for the faults of the code is there.
    pub unsafe fn enter(
        &self,
        t: &mut ThreadContext,
        view: *mut u8,
        table: &Table,
        code: usize,
    ) -> u64 {
        type Entry = extern "C" fn(*mut ThreadContext, *mut u8, *const AtomicU64, usize) -> u64;
        // SAFETY: the first code in the memory was made for this type. The caller answers for the rest.
        let entry: Entry = unsafe { std::mem::transmute(self.code().start) };
        let t = (&raw mut *t).wrapping_byte_add(AHEAD);
        entry(t, view, table.entries.as_ptr().wrapping_byte_add(AHEAD), code)
    }
}

/// The caches of all address spaces that have cores, by the address of their view.
#[derive(Default)]
pub struct Caches(Mutex<Vec<(usize, Weak<Cache>)>>);

impl Caches {
    /// The cache of `space`, which is made for its first core.
    pub fn of(
        &self,
        space: &AddressSpace,
        options: Options,
        blocks: &Arc<AtomicU64>,
    ) -> Arc<Cache> {
        let view = space.fast_table() as usize;
        let mut all = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        all.retain(|(_, cache)| cache.strong_count() != 0);
        let known = all.iter().find(|(of, _)| *of == view);
        if let Some(cache) = known.and_then(|(_, cache)| cache.upgrade()) {
            return cache;
        }
        let cache = Arc::new(Cache::new(
            options.code_size,
            Arc::clone(blocks),
            options.often,
            options.fast_fp && !options.check,
        ));
        let shared = Arc::downgrade(&cache);
        space.on_change(move |at, size| {
            if let Some(cache) = shared.upgrade() {
                cache.invalidate(at.0, size);
            }
        });
        all.push((view, Arc::downgrade(&cache)));
        cache
    }
}
