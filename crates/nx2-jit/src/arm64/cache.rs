//! Code cache, W^X management, icache invalidation, direct `B` link patching, and per-core tables
//! for the ARM64-on-ARM64 passthrough JIT.

use std::collections::HashMap;
use std::sync::atomic::{
    AtomicBool, AtomicU32, AtomicU64,
    Ordering::{Relaxed, Release, SeqCst},
};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak};

use nx2_cpu::ThreadContext;
use nx2_mem::AddressSpace;
use nx2_types::PAGE_SIZE;

use super::HostFeatures;
use super::encode::Encoder;
use super::translate::{
    self, Around, Place, TABLE_ENTRIES, TABLE_HEADER_WORDS, TABLE_WORDS, Trace,
};
use crate::Options;

/// Maximum single compiled block size in bytes (64 instructions * worst-case expansion + stubs).
const LONGEST_CODE: usize = 0x4000;

/// Maximum code buffer size on ARM64 so every `B #imm26` (+/-128 MiB) always reaches any block
/// or shared trampoline in one instruction.
const MAX_CODE_SIZE: usize = 120 << 20;

const MIN_CODE_SIZE: usize = 0x2_0000;

#[cfg(target_os = "macos")]
unsafe extern "C" {
    fn sys_icache_invalidate(start: *mut std::ffi::c_void, size: usize);
}

/// RAII guard enabling JIT code writes on the current thread (`MAP_JIT` W^X on macOS).
struct WriteGuard;

impl WriteGuard {
    fn new() -> Self {
        #[cfg(target_os = "macos")]
        // SAFETY: toggles per-thread MAP_JIT write permission before writing to the code cache.
        unsafe {
            libc::pthread_jit_write_protect_np(0);
        }
        Self
    }
}

impl Drop for WriteGuard {
    fn drop(&mut self) {
        #[cfg(target_os = "macos")]
        // SAFETY: restores per-thread MAP_JIT execute permission after writing to the code cache.
        unsafe {
            libc::pthread_jit_write_protect_np(1);
        }
    }
}

/// Flushes D-cache to PoU and invalidates I-cache for `[ptr .. ptr + len]` across all cores.
fn flush_icache(ptr: *mut u8, len: usize) {
    if len == 0 {
        return;
    }
    #[cfg(target_os = "macos")]
    // SAFETY: `ptr..ptr+len` lies inside our mapped JIT code buffer.
    unsafe {
        sys_icache_invalidate(ptr.cast(), len);
    }
    #[cfg(not(target_os = "macos"))]
    // SAFETY: `dc cvau` / `ic ivau` only perform cache maintenance on `[ptr .. ptr + len]`.
    // Minimum architectural cache line granularity is 16 bytes.
    unsafe {
        let start = (ptr as usize) & !15;
        let end = (ptr as usize) + len;
        let mut cur = start;
        while cur < end {
            std::arch::asm!("dc cvau, {0}", in(reg) cur, options(nostack, preserves_flags));
            cur += 16;
        }
        std::arch::asm!("dsb ish", options(nostack, preserves_flags));
        cur = start;
        while cur < end {
            std::arch::asm!("ic ivau, {0}", in(reg) cur, options(nostack, preserves_flags));
            cur += 16;
        }
        std::arch::asm!("dsb ish", "isb", options(nostack, preserves_flags));
    }
}

fn pages_of(parts: &[(u64, u64)]) -> Vec<u64> {
    let all = parts.iter().flat_map(|(at, size)| at / PAGE_SIZE..=(at + size - 1) / PAGE_SIZE);
    let mut pages: Vec<_> = all.collect();
    pages.sort_unstable();
    pages.dedup();
    pages
}

/// Per-core runtime header + direct-mapped indirect branch lookup table.
pub struct Table {
    words: Box<[AtomicU64]>,
    /// True while this core is executing generated code or holding an active link id.
    inside: AtomicBool,
}

impl Table {
    fn new() -> Self {
        let words = (0..TABLE_WORDS).map(|_| AtomicU64::new(0)).collect();
        let table = Self { words, inside: AtomicBool::new(false) };
        table.clear(TABLE_HEADER_WORDS);
        table
    }

    fn index(pc: u64) -> usize {
        TABLE_HEADER_WORDS + ((pc as usize >> 2) & (TABLE_ENTRIES - 1)) * 2
    }

    fn clear(&self, index: usize) {
        self.words[index].store(if index == TABLE_HEADER_WORDS { 4 } else { 0 }, SeqCst);
    }

    /// Pointer to `entries[0]` passed in `X26` (`budget`, `host_sp`, `host_fp` are at `-32..-16`).
    pub fn entries_ptr(&self) -> *mut u64 {
        // SAFETY: `TABLE_HEADER_WORDS < TABLE_WORDS`, so adding `TABLE_HEADER_WORDS` stays in bounds.
        unsafe { self.words.as_ptr().add(TABLE_HEADER_WORDS).cast_mut().cast() }
    }

    pub fn budget(&self) -> &AtomicU64 {
        &self.words[0]
    }

    pub fn host_sp(&self) -> &AtomicU64 {
        &self.words[1]
    }

    pub fn host_fp(&self) -> &AtomicU64 {
        &self.words[2]
    }

    #[cfg(target_os = "macos")]
    pub fn fast_table(&self) -> &AtomicU64 {
        &self.words[3]
    }

    pub fn find(&self, pc: u64) -> Option<usize> {
        self.inside.store(true, SeqCst);
        let index = Self::index(pc);
        if self.words[index].load(SeqCst) == pc {
            return Some(self.words[index + 1].load(SeqCst) as usize);
        }
        self.leave();
        None
    }

    pub fn leave(&self) {
        self.inside.store(false, SeqCst);
    }
}

struct Block {
    code: usize,
    parts: Box<[(u64, u64)]>,
}

struct Made {
    code: usize,
    steps: Box<[u64]>,
    places: Box<[Place]>,
}

#[derive(Clone, Copy)]
struct Link {
    at: usize,
    stub: usize,
}

#[derive(Default)]
struct State {
    start: usize,
    used: usize,
    blocks: HashMap<u64, Block>,
    pages: HashMap<u64, Vec<u64>>,
    made: Vec<Made>,
    links: Vec<Link>,
    to: HashMap<u64, Vec<u32>>,
    tables: Vec<Arc<Table>>,
    full: bool,
}

/// Shared executable code cache for all cores of one `AddressSpace`.
pub struct Cache {
    memory: *mut u8,
    size: usize,
    pub enter: usize,
    pub exit: usize,
    lookup: usize,
    blocks_start: usize,
    features: HostFeatures,
    state: Mutex<State>,
    blocks: Arc<AtomicU64>,
    pub turn: Mutex<()>,
}

// SAFETY: code memory is written only while holding `state` and patched with atomic 32-bit `B`
// stores plus icache maintenance.
unsafe impl Send for Cache {}
// SAFETY: as above.
unsafe impl Sync for Cache {}

impl Drop for Cache {
    fn drop(&mut self) {
        // SAFETY: `self.memory` was mapped with `self.size` bytes and all cores hold an `Arc<Cache>`.
        unsafe {
            libc::munmap(self.memory.cast(), self.size);
        }
    }
}

impl Cache {
    pub fn new(size: usize, blocks: Arc<AtomicU64>) -> Self {
        let size = size.clamp(MIN_CODE_SIZE, MAX_CODE_SIZE);
        let prot = libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC;
        #[cfg(target_os = "macos")]
        let flags = libc::MAP_PRIVATE | libc::MAP_ANON | libc::MAP_JIT;
        #[cfg(not(target_os = "macos"))]
        let flags = libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE;

        // SAFETY: anonymous private executable mapping for JIT code; replaces no existing mapping.
        let memory = unsafe { libc::mmap(std::ptr::null_mut(), size, prot, flags, -1, 0) };
        assert!(memory != libc::MAP_FAILED, "{}", std::io::Error::last_os_error());

        let shared = translate::shared();
        let start = memory as usize;
        let blocks_offset = (shared.code.len() + 15) & !15;
        let cache = Self {
            memory: memory.cast(),
            size,
            enter: start + shared.enter,
            exit: start + shared.exit,
            lookup: start + shared.lookup,
            blocks_start: start + blocks_offset,
            features: HostFeatures::get(),
            state: Mutex::default(),
            blocks,
            turn: Mutex::default(),
        };
        let mut state = cache.lock();
        cache.write_bytes(0, &shared.code);
        state.start = blocks_offset;
        state.used = blocks_offset;
        drop(state);
        cache
    }

    pub fn features(&self) -> HostFeatures {
        self.features
    }

    /// Range of compiled block code (excluding shared trampolines) for the fault handler.
    pub fn code_range(&self) -> std::ops::Range<usize> {
        self.blocks_start..(self.memory as usize + self.size)
    }

    pub fn table(&self) -> Arc<Table> {
        let table = Arc::new(Table::new());
        self.lock().tables.push(Arc::clone(&table));
        table
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn write_bytes(&self, offset: usize, bytes: &[u8]) {
        assert!(offset + bytes.len() <= self.size);
        // SAFETY: `offset..offset+bytes.len()` is inside our `self.size` mapping and only written
        // under `self.state` lock; `WriteGuard` toggles macOS W^X and restores execute on drop.
        let dst = unsafe { self.memory.add(offset) };
        {
            let _guard = WriteGuard::new();
            // SAFETY: non-overlapping slice copy into unused code-cache region.
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst, bytes.len());
            }
        }
        flush_icache(dst, bytes.len());
    }

    /// Atomically patches the `B` instruction at `link.at` to jump to `target`.
    fn patch_link(&self, link: Link, target: usize) {
        let delta = ((target as isize) - (link.at as isize)) / 4;
        let insn = Encoder::encode_b(delta as i32);
        {
            let _guard = WriteGuard::new();
            // SAFETY: `link.at` is a 4-byte-aligned `B` instruction inside our code cache.
            // ARMv8 CMODX permits concurrent modification of `B` instructions by atomic 32-bit store.
            let slot = unsafe { &*(link.at as *const AtomicU32) };
            slot.store(insn, Release);
        }
        flush_icache(link.at as *mut u8, 4);
    }

    /// Finds or compiles the block at `pc`, optionally patching `link` to it, and installs it in `table`.
    pub fn block(
        &self,
        table: &Table,
        pc: u64,
        mut link: Option<u32>,
        make_trace: impl FnOnce() -> Trace,
    ) -> usize {
        let mut state = self.lock();
        while state.full {
            drop(state);
            table.leave();
            link = None;
            std::thread::yield_now();
            state = self.lock();
        }
        table.inside.store(true, SeqCst);

        if let Some(existing) = state.blocks.get(&pc).map(|b| b.code) {
            if let Some(id) = link
                && let Some(&l) = state.links.get(id as usize)
            {
                self.patch_link(l, existing);
                state.to.entry(pc).or_default().push(id);
            }
            Self::install_table(table, pc, existing);
            return existing;
        }

        let trace = make_trace();
        assert!(!trace.steps.is_empty(), "empty trace at {pc:#x}");

        if state.used + LONGEST_CODE > self.size {
            state = self.reset(state, table);
            link = None;
        }

        let offset = (state.used + 3) & !3;
        let block_addr = self.memory as usize + offset;
        let first_link_id = state.links.len() as u32;
        let around =
            Around { block_addr, exit_addr: self.exit, lookup_addr: self.lookup, first_link_id };
        let translated = translate::block(&trace, around, self.features);
        assert!(translated.code.len() <= LONGEST_CODE, "block exceeded LONGEST_CODE");

        self.write_bytes(offset, &translated.code);
        state.used = offset + translated.code.len();

        for spec in translated.links {
            state.links.push(Link { at: block_addr + spec.at, stub: block_addr + spec.stub });
        }

        for page in pages_of(&trace.parts) {
            state.pages.entry(page).or_default().push(pc);
        }
        let steps: Box<[u64]> = trace.steps.iter().map(|s| s.pc).collect();
        state.made.push(Made {
            code: block_addr,
            steps,
            places: translated.places.into_boxed_slice(),
        });
        state.blocks.insert(pc, Block { code: block_addr, parts: trace.parts.into_boxed_slice() });
        self.blocks.fetch_add(1, Relaxed);

        if let Some(id) = link
            && let Some(&l) = state.links.get(id as usize)
        {
            self.patch_link(l, block_addr);
            state.to.entry(pc).or_default().push(id);
        }
        Self::install_table(table, pc, block_addr);
        block_addr
    }

    fn install_table(table: &Table, pc: u64, code: usize) {
        let index = Table::index(pc);
        table.words[index + 1].store(code as u64, SeqCst);
        table.words[index].store(pc, SeqCst);
    }

    fn reset<'a>(
        &'a self,
        mut state: MutexGuard<'a, State>,
        current: &Table,
    ) -> MutexGuard<'a, State> {
        state.full = true;
        for table in &state.tables {
            for idx in (TABLE_HEADER_WORDS..TABLE_WORDS).step_by(2) {
                table.clear(idx);
            }
        }
        let tables: Vec<_> = state.tables.clone();
        drop(state);
        current.leave();
        // Wait until all cores have exited generated code.
        for table in &tables {
            while table.inside.load(SeqCst) {
                std::thread::yield_now();
            }
        }
        let mut state = self.lock();
        state.used = state.start;
        state.blocks.clear();
        state.pages.clear();
        state.made.clear();
        state.links.clear();
        state.to.clear();
        state.full = false;
        current.inside.store(true, SeqCst);
        state
    }

    fn take_away(&self, state: &mut State, pc: u64) {
        let Some(block) = state.blocks.remove(&pc) else { return };
        for page in pages_of(&block.parts) {
            if let Some(all) = state.pages.get_mut(&page) {
                all.retain(|&other| other != pc);
            }
        }
        for id in state.to.remove(&pc).unwrap_or_default() {
            if let Some(&link) = state.links.get(id as usize) {
                self.patch_link(link, link.stub);
            }
        }
        let index = Table::index(pc);
        for table in &state.tables {
            if table.words[index].load(SeqCst) == pc {
                table.clear(index);
            }
        }
        let _ = block.code;
    }

    /// Invalidates all blocks overlapping `[start .. start + size]`.
    pub fn invalidate(&self, start: u64, size: u64) {
        if size == 0 {
            return;
        }
        let mut state = self.lock();
        let end = start.saturating_add(size);
        let pages = start / PAGE_SIZE..=end.saturating_sub(1) / PAGE_SIZE;
        let near: Vec<u64> = if pages.end() - pages.start() < state.pages.len() as u64 {
            pages.filter_map(|page| state.pages.get(&page)).flatten().copied().collect()
        } else {
            state
                .pages
                .iter()
                .filter(|(page, _)| pages.contains(page))
                .flat_map(|(_, all)| all)
                .copied()
                .collect()
        };
        let touched: Vec<u64> = near
            .into_iter()
            .filter(|pc| {
                let parts = state.blocks.get(pc).map_or(&[][..], |b| &b.parts);
                parts.iter().any(|&(at, sz)| at < end && at + sz > start)
            })
            .collect();
        for pc in touched {
            self.take_away(&mut state, pc);
        }
    }

    /// Maps a faulting host PC inside the code cache back to `(guest_pc, step_index, block_len)`.
    pub fn place(&self, code: usize) -> (u64, u8, usize) {
        let state = self.lock();
        let made_idx = state.made.partition_point(|m| m.code <= code) - 1;
        let made = &state.made[made_idx];
        let rel = code - made.code;
        let place_idx = made.places.partition_point(|p| p.at as usize <= rel) - 1;
        let place = made.places[place_idx];
        (made.steps[usize::from(place.index)], place.index, made.steps.len())
    }

    /// Enters generated code at `code`.
    ///
    /// # Safety
    /// `code` must be a valid block entry inside this cache, the core must hold `table.inside`,
    /// `view` must be the live `host_view()` of the address space, and `fault::catch()` + `fault::with()`
    /// must be active.
    pub unsafe fn enter(
        &self,
        t: &mut ThreadContext,
        view: *mut u8,
        table: &Table,
        budget: u64,
        code: usize,
    ) -> u64 {
        type Entry = unsafe extern "C" fn(*mut ThreadContext, *mut u8, *mut u64, u64, usize) -> u64;
        // SAFETY: `self.enter` points to the `enter_jit` trampoline emitted in `Cache::new`.
        let entry: Entry = unsafe { std::mem::transmute(self.enter) };
        // SAFETY: caller guarantees valid context, view, table, and active fault handler.
        unsafe { entry(t, view, table.entries_ptr(), budget, code) }
    }
}

/// Code caches per `AddressSpace`, keyed by `host_view()` base address.
#[derive(Default)]
pub struct Caches(Mutex<Vec<(usize, Weak<Cache>)>>);

impl Caches {
    pub fn of(
        &self,
        space: &AddressSpace,
        options: Options,
        blocks: &Arc<AtomicU64>,
    ) -> Arc<Cache> {
        #[cfg(target_os = "macos")]
        let key = space.fast_table() as usize;
        #[cfg(not(target_os = "macos"))]
        let key = space.host_view() as usize;
        let mut all = self.0.lock().unwrap_or_else(PoisonError::into_inner);
        all.retain(|(_, cache)| cache.strong_count() != 0);
        if let Some(cache) = all.iter().find(|(of, _)| *of == key).and_then(|(_, c)| c.upgrade()) {
            return cache;
        }
        let cache = Arc::new(Cache::new(options.code_size, Arc::clone(blocks)));
        let shared = Arc::downgrade(&cache);
        space.on_change(move |at, size| {
            if let Some(cache) = shared.upgrade() {
                cache.invalidate(at.0, size);
            }
        });
        all.push((key, Arc::downgrade(&cache)));
        cache
    }
}
