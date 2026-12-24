//! The generated code of an address space, for all of its cores.
//!
//! Everything changes under one lock. Without it, cores only run code, and read their own table and the links' slots,
//! each of which is one number that is changed at once. So a block is taken away by taking away the ways to it: a core
//! that is in it comes to its end, which is at most [`LONGEST`] instructions away, and finds it no more.

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{
    AtomicBool, AtomicU64,
    Ordering::{Relaxed, SeqCst},
};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak};

use nx2_mem::AddressSpace;

use nx2_cpu::ThreadContext;

use crate::Counts;
use crate::translate::{
    self, Atomic, ENTRIES, LONGEST, Outside, Place, WORD_ARITHMETIC, WORD_ATOMIC, WORD_BUDGET,
    WORD_COUNTS, WORD_MXCSR, WORD_OUTSIDE, WORD_SPACE, WORD_STACK, WORDS,
};

/// A block has at most two.
const LINKS: usize = 1 << 21;
/// For a block with everything that belongs to it. Checked when one is added.
const LONGEST_CODE: usize = 0x8000;

/// What the cache keeps of a core.
pub struct Table {
    /// See [`WORDS`].
    entries: Box<[AtomicU64]>,
    /// Whether the core is in generated code, or still needs to know what its code was.
    inside: AtomicBool,
}

impl Table {
    fn new() -> Self {
        let entries = (0..WORDS).map(|_| AtomicU64::new(0)).collect();
        let table = Self { entries, inside: AtomicBool::new(false) };
        table.clear(0);
        table
    }

    /// Where the entry for an address is. Generated code does the same.
    fn index(pc: u64) -> usize {
        (pc as usize >> 2 & (ENTRIES - 1)) * 2
    }

    /// An empty entry has the address 0, which belongs to the first one only. So that one gets the address of another.
    fn clear(&self, index: usize) {
        self.entries[index].store(if index == 0 { 4 } else { 0 }, SeqCst);
    }

    /// The code for an address. The core is inside from then on.
    pub fn find(&self, pc: u64) -> Option<usize> {
        self.inside.store(true, SeqCst);
        let index = Self::index(pc);
        if self.entries[index].load(SeqCst) == pc {
            return Some(self.entries[index + 1].load(SeqCst) as usize);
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

    /// What atomic accesses are done with. The address space has to be there while the core is inside.
    pub fn atomic(&self, function: Atomic, space: &AddressSpace) {
        self.entries[WORD_ATOMIC].store(function as usize as u64, Relaxed);
        self.entries[WORD_SPACE].store(&raw const *space as u64, Relaxed);
    }

    /// What the interpreter's arithmetic is done with. The counts have to be there while the core is inside.
    pub fn arithmetic(&self, function: Outside, counts: &Counts) {
        self.entries[WORD_ARITHMETIC].store(function as usize as u64, Relaxed);
        self.entries[WORD_COUNTS].store(&raw const *counts as u64, Relaxed);
    }

    /// The host's stack pointer where generated code returns.
    pub fn stack(&self) -> &AtomicU64 {
        &self.entries[WORD_STACK]
    }

    pub fn leave(&self) {
        self.inside.store(false, SeqCst);
    }
}

struct Block {
    code: usize,
    words: usize,
}

struct Made {
    code: usize,
    pc: u64,
    words: usize,
    places: Box<[Place]>,
}

#[derive(Default)]
struct State {
    /// The first blocks go here, and the next one there.
    start: usize,
    used: usize,
    /// By their addresses.
    blocks: BTreeMap<u64, Block>,
    /// The code of all blocks since the start, also of those that were taken away, in the order of their code.
    made: Vec<Made>,
    /// Where each link goes while its block is not known.
    stubs: Vec<usize>,
    /// The links that go to the block at an address.
    to: HashMap<u64, Vec<u32>>,
    tables: Vec<Arc<Table>>,
    /// The memory is full, and somebody waits until all cores have left it.
    full: bool,
}

/// Memory for the links' slots and the code behind them, and what is in it.
pub struct Cache {
    memory: *mut u8,
    size: usize,
    /// Where the call of the first block returns.
    pub back: usize,
    /// Where blocks call the interpreter's arithmetic.
    outside: usize,
    state: Mutex<State>,
    /// How many blocks were made.
    blocks: Arc<AtomicU64>,
    /// In the mode that checks, only one core runs at a time.
    pub turn: Mutex<()>,
}

// SAFETY: code is only written under the lock, to where no core runs. The slots are atomic.
unsafe impl Send for Cache {}
// SAFETY: as above.
unsafe impl Sync for Cache {}

impl Drop for Cache {
    fn drop(&mut self) {
        // SAFETY: it is its own mapping, and the cores, which run the code, all have a share of `self`.
        unsafe { libc::munmap(self.memory.cast(), self.size) };
    }
}

impl Cache {
    /// `size` bytes for code. `blocks` counts those that are made.
    pub fn new(size: usize, blocks: Arc<AtomicU64>) -> Self {
        let size = size + 8 * LINKS;
        let flags = libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE;
        let all = libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC;
        // SAFETY: it is a new mapping, which replaces none.
        let memory = unsafe { libc::mmap(std::ptr::null_mut(), size, all, flags, -1, 0) };
        assert!(memory != libc::MAP_FAILED, "{}", std::io::Error::last_os_error());
        let (entry, back, outside) = translate::entry();
        let cache = Self {
            memory: memory.cast(),
            size,
            back: memory as usize + 8 * LINKS + back,
            outside: memory as usize + 8 * LINKS + outside,
            state: Mutex::default(),
            blocks,
            turn: Mutex::default(),
        };
        let mut state = cache.lock();
        state.used = 8 * LINKS;
        cache.put(&mut state, &entry);
        state.start = state.used;
        drop(state);
        cache
    }

    pub fn code(&self) -> std::ops::Range<usize> {
        let start = self.memory as usize;
        start + 8 * LINKS..start + self.size
    }

    pub fn table(&self) -> Arc<Table> {
        let table = Arc::new(Table::new());
        table.entries[WORD_OUTSIDE].store(self.outside as u64, Relaxed);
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

    fn put(&self, state: &mut State, code: &[u8]) -> usize {
        assert!(code.len() <= LONGEST_CODE && state.used + code.len() <= self.size);
        // SAFETY: there is room behind what is used, and no core runs there.
        let at = unsafe {
            let at = self.memory.add(state.used);
            at.copy_from_nonoverlapping(code.as_ptr(), code.len());
            at
        };
        state.used = (state.used + code.len()).next_multiple_of(16);
        at as usize
    }

    fn slot(&self, link: u32) -> &AtomicU64 {
        assert!((link as usize) < LINKS);
        // SAFETY: the slots are at the start of the memory, which lives as long as `self`.
        unsafe { &*self.memory.cast::<AtomicU64>().add(link as usize) }
    }

    /// The code for the block at `pc`. It is made from `words` when it is not there. The core of `table` can still be inside,
    /// so that `link` means what it did there, and it is inside when this returns. It finds the block by itself the next
    /// time, and so does the link.
    pub fn block(
        &self,
        table: &Table,
        pc: u64,
        mut link: Option<u32>,
        words: impl FnOnce() -> Vec<u32>,
    ) -> usize {
        let mut state = self.lock();
        if state.full {
            link = None;
            table.leave();
            while state.full {
                state = self.wait(state);
            }
        }
        if state.used + LONGEST_CODE > self.size || state.stubs.len() + 2 > LINKS {
            link = None;
            table.leave();
            state = self.start_again(state);
        }
        let known = state.blocks.get(&pc).map(|block| block.code);
        let code = known.unwrap_or_else(|| self.make(&mut state, pc, &words()));
        if let Some(link) = link {
            self.slot(link).store(code as u64, SeqCst);
            state.to.entry(pc).or_default().push(link);
        }
        let index = Table::index(pc);
        table.entries[index + 1].store(code as u64, SeqCst);
        table.entries[index].store(pc, SeqCst);
        table.inside.store(true, SeqCst);
        code
    }

    fn make(&self, state: &mut State, pc: u64, words: &[u32]) -> usize {
        let first = state.stubs.len();
        let slots = 8 * first as i64 - state.used as i64;
        let made = translate::translate(pc, words, first as u32, slots);
        let code = self.put(state, &made.code);
        for (link, &stub) in (first..).zip(&made.stubs) {
            let stub = code + stub as usize;
            self.slot(link as u32).store(stub as u64, SeqCst);
            state.stubs.push(stub);
        }
        state.made.push(Made { code, pc, words: words.len(), places: made.places.into() });
        state.blocks.insert(pc, Block { code, words: words.len() });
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
        state.made.clear();
        state.stubs.clear();
        state.to.clear();
        state.full = false;
        state
    }

    fn take_away(&self, state: &mut State, pc: u64) {
        state.blocks.remove(&pc);
        for link in state.to.remove(&pc).unwrap_or_default() {
            self.slot(link).store(state.stubs[link as usize] as u64, SeqCst);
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
        let before = start.saturating_sub(4 * LONGEST as u64);
        let touched: Vec<u64> = state
            .blocks
            .range(before..start.saturating_add(size))
            .filter(|(pc, block)| *pc + 4 * block.words as u64 > start)
            .map(|(&pc, _)| pc)
            .collect();
        touched.into_iter().for_each(|pc| self.take_away(&mut state, pc));
    }

    /// What is known of the host address `code`, the address of its block and the length of it. The core has to be inside.
    pub fn place(&self, code: usize) -> (Place, u64, usize) {
        let state = self.lock();
        let made = &state.made[state.made.partition_point(|made| made.code <= code) - 1];
        let after = made.places.partition_point(|place| place.at as usize <= code - made.code);
        (made.places[after - 1], made.pc, made.words)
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
        entry(t, view, table.entries.as_ptr(), code)
    }
}

/// The caches of all address spaces that have cores, by the address of their view.
#[derive(Default)]
pub struct Caches(Mutex<Vec<(usize, Weak<Cache>)>>);

impl Caches {
    /// The cache of `space`, which is made for its first core.
    pub fn of(&self, space: &AddressSpace, size: usize, blocks: &Arc<AtomicU64>) -> Arc<Cache> {
        let view = space.host_view() as usize;
        let mut all = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        all.retain(|(_, cache)| cache.strong_count() != 0);
        let known = all.iter().find(|(of, _)| *of == view);
        if let Some(cache) = known.and_then(|(_, cache)| cache.upgrade()) {
            return cache;
        }
        let cache = Arc::new(Cache::new(size, Arc::clone(blocks)));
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
