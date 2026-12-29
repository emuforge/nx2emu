//! `video_core/macro.cpp` (upstream reference) for the macros of Turing and later (`MacroEngine::Execute` with `native_turing`), and the
//! same in `KeplerCompute::ProcessNativeMethod`: what a macro's methods do. [`crate::mme`] runs the instructions.
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-License-Identifier: GPL-2.0-or-later
//
// Left out are the macros of the first Switch. With the graphics thread split, macros run on its front, whose masks of writes
// that change nothing are here for both ways (`FrontState::fast_skip_mask`).

use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};

#[derive(Default)]
struct FastU32Hasher(u64);

impl Hasher for FastU32Hasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0 ^ u64::from(b)).wrapping_mul(0x517c_c1b7_2722_0a95);
        }
    }
    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.0 = u64::from(i).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
}

type FastMap<K, V> = HashMap<K, V, BuildHasherDefault<FastU32Hasher>>;
type FastSet<K> = HashSet<K, BuildHasherDefault<FastU32Hasher>>;
use std::ops::RangeInclusive;
use std::sync::Arc;
use std::sync::LazyLock;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use nx2_jit::macros::{Instruction, LONGEST, Program, Unchanged};

use crate::cache_types::CacheType;
use crate::classes::Class;
use crate::engines::maxwell_3d::{
    RootTables, ShadowRamControl, bind_group, is_method_executable, reg_index,
};
use crate::gpu::{Context, MACRO_REGISTERS_START, REPORT_SEMAPHORE_EXECUTE, Shared};
use crate::macro_memo::Memo;
use crate::memory_manager::{GPUVAddr, Order};
use crate::mme::{self, CODE_WORDS, Registers};
use crate::native_qmd::reduce;
use crate::nx2_fast_draw::{self, Reason};

/// `positions`: where macros can start.
pub(crate) const STARTS: usize = 0x80;

/// Cached per-slot offload decision for 3D macros (`STARTS = 128` direct-indexed, zero hashing).
#[derive(Clone)]
pub(crate) enum BackMacroSlot {
    Unanalyzed,
    FrontOnly,
    BackEligible { methods: Arc<[u32]>, escaped: Arc<AtomicBool> },
}

/// Metadata needed to offload a 3D macro to the split back with runtime write-set checking.
pub(crate) type BackMacroInfo = (Arc<[u32]>, Arc<AtomicBool>, Arc<AtomicU64>);

/// The programs of one class, and where they start. The channels share them (`NativeGraphicsContext`).
///
/// A call runs the code that was there when it began: what it loads itself is for the next one.
pub(crate) struct Macros {
    code: mme::Code,
    /// `native_code_generation`: goes up with each word that is loaded.
    generation: u64,
    /// The code of a generation, compiled. `None` for a host that nothing is compiled for.
    program: Option<Program>,
    compiled: Option<u64>,
    memo: Memo,
    /// What is loaded while the interpreter has `code`.
    later: Option<Vec<(usize, u32)>>,
    /// The word of the code that is loaded next.
    pub next: usize,
    pub positions: Vec<u32>,
    /// Cached static effect analysis per macro start (valid for `effects_generation`).
    effects_generation: u64,
    effects_cache: FastMap<u32, MacroEffects>,
    /// Direct-indexed per-entry back-offload cache (`entry = (method - 0xe00) >> 1`), valid when
    /// `back_slots_generation == generation`. Eliminates per-call SipHash + binary search.
    back_slots: Box<[BackMacroSlot; STARTS]>,
    back_slots_generation: u64,
    /// Whether any back-eligible macro has been offloaded (avoids atomic load when false).
    has_any_back_macro: bool,
    /// Macro starts demoted to front-only after escaping their analyzed write set on the back.
    back_demoted: FastSet<u32>,
    /// Escape flags for back-eligible macros (`start` -> `escaped`).
    back_escaped: FastMap<u32, Arc<AtomicBool>>,
    /// Counter bumped on the back whenever any back-executed macro escapes its analyzed write set.
    back_escapes: Arc<AtomicU64>,
    back_escapes_seen: u64,
    /// Last `generation` synced to the split back's `macros[0]`.
    pub(crate) back_code_generation: u64,
    #[cfg(test)]
    is_never_compiled: bool,
}

impl Default for Macros {
    fn default() -> Self {
        Self {
            code: mme::Code::new(CODE_WORDS),
            generation: 0,
            program: None,
            compiled: None,
            memo: Memo::default(),
            later: None,
            next: 0,
            positions: vec![0; STARTS],
            effects_generation: u64::MAX,
            effects_cache: FastMap::default(),
            back_slots: Box::new(std::array::from_fn(|_| BackMacroSlot::Unanalyzed)),
            back_slots_generation: u64::MAX,
            has_any_back_macro: false,
            back_demoted: FastSet::default(),
            back_escaped: FastMap::default(),
            back_escapes: Arc::new(AtomicU64::new(0)),
            back_escapes_seen: 0,
            back_code_generation: u64::MAX,
            #[cfg(test)]
            is_never_compiled: false,
        }
    }
}

/// Runtime write-set guard for a back-executed 3D macro (`MacroEngine::split_writes`).
pub(crate) struct BackMacroGuard {
    allowed: Box<[bool; MACRO_REGISTERS_START]>,
    unexpected: u64,
}

impl BackMacroGuard {
    pub(crate) fn new(methods: &[u32]) -> Self {
        let mut allowed = Box::new([false; MACRO_REGISTERS_START]);
        for &m in methods {
            if let Some(slot) = allowed.get_mut(m as usize) {
                *slot = true;
            }
        }
        Self { allowed, unexpected: 0 }
    }

    pub(crate) const fn escaped(&self) -> bool {
        self.unexpected != 0
    }
}

impl Macros {
    /// Replaces all macro code and positions (used when syncing front macros to split back).
    pub(crate) fn copy_from(&mut self, words: &[u32], positions: &[u32]) {
        for (i, &w) in words.iter().enumerate() {
            let _ = self.code.set(i, w);
        }
        self.positions.clear();
        self.positions.extend_from_slice(positions);
        self.generation = self.generation.wrapping_add(1);
    }

    fn ensure_effects_generation(&mut self) {
        if self.effects_generation != self.generation {
            self.effects_cache.clear();
            self.back_escaped.clear();
            self.effects_generation = self.generation;
        }
    }

    fn invalidate_back_slots(&mut self) {
        self.back_slots_generation = u64::MAX;
    }

    /// Cached static effect summary for the macro at `start`.
    pub(crate) fn macro_effects(&mut self, start: u32) -> &MacroEffects {
        self.ensure_effects_generation();
        if !self.effects_cache.contains_key(&start) {
            let effects = analyze_effects(self.code.words(), start);
            self.effects_cache.insert(start, effects);
        }
        &self.effects_cache[&start]
    }

    /// Checks whether any back-executed macro escaped its analyzed write set; demotes any
    /// offenders to front-only and returns `true` when the caller must run `FrontVerify`.
    #[inline]
    pub(crate) fn take_back_escapes(&mut self) -> bool {
        if !self.has_any_back_macro {
            return false;
        }
        let seen = self.back_escapes.load(Ordering::Acquire);
        if seen == self.back_escapes_seen {
            return false;
        }
        self.take_back_escapes_slow(seen)
    }

    #[cold]
    fn take_back_escapes_slow(&mut self, seen: u64) -> bool {
        self.back_escapes_seen = seen;
        for (&start, flag) in &self.back_escaped {
            if flag.load(Ordering::Relaxed) && self.back_demoted.insert(start) {
                crate::log::error(format_args!(
                    "Split back macro at {start:#x} wrote outside its analyzed registers; running on front from now on"
                ));
            }
        }
        self.invalidate_back_slots();
        true
    }

    /// Direct-indexed O(1) lookup of whether 3D macro `entry` (`0..STARTS`) is eligible to run on
    /// the split back. Avoids all HashMap/HashSet SipHash and binary search on the hot path.
    #[inline]
    pub(crate) fn back_macro_slot(&mut self, entry: usize) -> Option<BackMacroInfo> {
        if self.back_slots_generation == self.generation {
            match &self.back_slots[entry] {
                BackMacroSlot::FrontOnly => return None,
                BackMacroSlot::BackEligible { methods, escaped } => {
                    return Some((methods.clone(), escaped.clone(), self.back_escapes.clone()));
                }
                BackMacroSlot::Unanalyzed => {}
            }
        }
        self.resolve_back_macro_slot(entry)
    }

    #[cold]
    fn resolve_back_macro_slot(&mut self, entry: usize) -> Option<BackMacroInfo> {
        if self.back_slots_generation != self.generation {
            self.back_slots.fill(BackMacroSlot::Unanalyzed);
            self.back_slots_generation = self.generation;
        }
        let start = self.positions[entry];
        let slot = match self.back_macro_writes(start) {
            Some((methods, escaped, _)) => {
                self.has_any_back_macro = true;
                BackMacroSlot::BackEligible { methods: Arc::from(methods), escaped }
            }
            None => BackMacroSlot::FrontOnly,
        };
        self.back_slots[entry] = slot;
        match &self.back_slots[entry] {
            BackMacroSlot::BackEligible { methods, escaped } => {
                Some((methods.clone(), escaped.clone(), self.back_escapes.clone()))
            }
            _ => None,
        }
    }

    /// Returns `(written_methods, per_macro_escaped_flag, shared_escapes_counter)` if the 3D macro
    /// at `start` reads memory via `DMA_READ_FIFOED` and is safe to offload to the split back.
    pub(crate) fn back_macro_writes(
        &mut self,
        start: u32,
    ) -> Option<(Vec<u32>, Arc<AtomicBool>, Arc<AtomicU64>)> {
        self.ensure_effects_generation();
        if self.back_demoted.contains(&start) {
            return None;
        }
        let effects = self.macro_effects(start);
        if effects.methods_known
            && !effects.data_ram
            && effects.methods.binary_search(&(DMA_READ_FIFOED as u32)).is_ok()
            && effects.methods.iter().all(|&m| is_back_writable(m as usize))
        {
            let methods = effects.methods.clone();
            self.has_any_back_macro = true;
            let flag =
                self.back_escaped.entry(start).or_insert_with(|| Arc::new(AtomicBool::new(false)));
            Some((methods, flag.clone(), self.back_escapes.clone()))
        } else {
            None
        }
    }
    /// `ClearCode`: an instruction has three words, and the pointer counts instructions.
    pub fn clear_code(&mut self, instruction: u32) {
        self.next = (instruction as usize).saturating_mul(3).min(CODE_WORDS);
    }

    /// Changes a word of the code. `false` when there is no such word.
    pub fn set(&mut self, at: usize, word: u32) -> bool {
        if at >= CODE_WORDS {
            return false;
        }
        self.generation += 1;
        match &mut self.later {
            Some(later) => later.push((at, word)),
            None => _ = self.code.set(at, word),
        }
        true
    }

    pub const fn generation(&self) -> u64 {
        self.generation
    }

    /// The code, between two calls.
    pub fn words(&self) -> &[u32] {
        self.code.words()
    }

    /// `TuringMacroJit::Prepare`.
    fn prepare(&mut self) {
        #[cfg(test)]
        if self.is_never_compiled {
            return;
        }
        if self.compiled != Some(self.generation) {
            self.program = Program::new(&self.code.instructions());
            self.compiled = Some(self.generation);
        }
    }

    /// As on a host that nothing is compiled for.
    #[cfg(test)]
    pub fn never_compile(&mut self) {
        self.is_never_compiled = true;
    }
}

impl Shared {
    /// `AddCode`.
    pub(crate) fn add_code(&mut self, which: usize, word: u32) {
        let macros = &mut self.macros[which];
        if macros.set(macros.next, word) {
            macros.next += 1;
        } else {
            self.unknown("a macro is loaded behind the macro memory".into());
        }
    }

    /// Sets where a macro starts. `false` when there is no such macro.
    pub(crate) fn bind_macro(&mut self, which: usize, index: usize, start: u32) -> bool {
        let position = self.macros[which].positions.get_mut(index);
        if let Some(position) = position {
            *position = start;
            self.macros[which].back_code_generation = u64::MAX;
            self.macros[which].invalidate_back_slots();
            return true;
        }
        self.unknown("a macro is loaded behind the macro memory".into());
        false
    }
}

/// `std::min<u32>(value, 0x1000)`: the most words that a macro moves at once.
const LARGEST_DMA: u32 = 0x1000;
const MEM_ADDRESS_A: usize = 0x154;
const MEM_ADDRESS_B: usize = 0x155;
const DATA_RAM_ADDRESS: usize = 0x156;
const DMA_READ: usize = 0x157;
const DMA_READ_FIFOED: usize = 0x158;
const DMA_WRITE: usize = 0x159;
const DMA_REDUCTION: usize = 0x15a;
const DMA_SYNC: usize = 0x15c;
/// The methods that use the macros' memory, or add parameters.
pub(crate) const MOVES_DATA: RangeInclusive<usize> = DMA_READ..=DMA_SYNC;

/// `fast_skip_mask`: 1 for the methods of the 3D class that do nothing but set their register.
pub(crate) static UNCHANGED: LazyLock<Vec<u8>> = LazyLock::new(|| {
    let is_plain = |method: usize| {
        !is_method_executable(method)
            && !MOVES_DATA.contains(&method)
            && Class::Threed.names().get(method as u16).is_some()
            && method != REPORT_SEMAPHORE_EXECUTE
    };
    (0..MACRO_REGISTERS_START).map(|method| u8::from(is_plain(method))).collect()
});

/// Whether a 3D macro run on the split back may write `method` (`BackWritable`, maxwell_3d.cpp:2108-2142).
fn is_back_writable(method: usize) -> bool {
    if (reg_index::CONST_BUFFER..reg_index::CONST_BUFFER + 4).contains(&method)
        || (reg_index::REPORT_SEMAPHORE..reg_index::REPORT_SEMAPHORE + 4).contains(&method)
        || (reg_index::UPLOAD..reg_index::LAUNCH_DMA).contains(&method)
    {
        return false;
    }
    if matches!(
        method,
        0x48 // load_mme.start_address_ptr
            | reg_index::SHADOW_SCRATCH
            | reg_index::LOGIC_OP // logic_op.enable
            | DMA_READ
            | DMA_WRITE
            | DMA_REDUCTION
            | DMA_SYNC
    ) {
        return false;
    }
    if bind_group(method).is_some()
        || matches!(
            method,
            DMA_READ_FIFOED
                | RootTables::SELECT_METHOD
                | RootTables::LOAD_METHOD
                | reg_index::WAIT_FOR_IDLE
                | crate::engines::maxwell_3d::RENDER_ENABLE_MODE
                | reg_index::CLEAR_REPORT_VALUE
                | reg_index::FRAGMENT_BARRIER
                | reg_index::INVALIDATE_TEXTURE_DATA_CACHE
                | reg_index::TILED_CACHE_BARRIER
        )
    {
        return true;
    }
    method < MACRO_REGISTERS_START && !is_method_executable(method)
}

/// Static effect summary of a Turing MME macro (`TuringMacroInterpreter::AnalyzeEffects`).
#[derive(Clone, Debug)]
pub(crate) struct MacroEffects {
    pub methods: Vec<u32>,
    pub methods_known: bool,
    pub data_ram: bool,
    pub register_reads: Vec<u32>,
    pub register_reads_known: bool,
}

/// Abstract-interprets a macro starting at `start` to determine all statically emitted method
/// numbers, register reads, and whether it touches data RAM (`macro_turing.h:273-545`).
pub(crate) fn analyze_effects(code: &[u32], start: u32) -> MacroEffects {
    #[derive(Clone, Copy, PartialEq, Eq)]
    struct Val(Option<u32>);
    #[derive(Clone, Copy, PartialEq, Eq)]
    struct State {
        regs: [Val; 24],
        carry: Val,
        method: Val,
        inc: Val,
    }
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum FlowKind {
        Next,
        Jump,
        Branch,
        Stop,
    }
    #[derive(Clone, Copy)]
    struct Flow {
        kind: FlowKind,
        pc: u32,
        cancel_end: bool,
    }
    let insts = code.as_chunks::<3>().0;
    let count = insts.len() as u32;
    let mut effects = MacroEffects {
        methods: Vec::new(),
        methods_known: true,
        data_ram: false,
        register_reads: Vec::new(),
        register_reads_known: true,
    };
    let mut states: HashMap<u32, State> = HashMap::new();
    let mut loop_starts: HashMap<u32, Vec<u32>> = HashMap::new();
    let mut work: Vec<u32> = Vec::new();
    let reach =
        |pc: u32, last: bool, st: State, states: &mut HashMap<u32, State>, work: &mut Vec<u32>| {
            if pc >= count {
                return;
            }
            let idx = pc * 2 + u32::from(last);
            if let Some(existing) = states.get_mut(&idx) {
                let mut changed = false;
                for (a, b) in existing.regs.iter_mut().zip(st.regs) {
                    if *a != b && a.0.is_some() {
                        *a = Val(None);
                        changed = true;
                    }
                }
                for (a, b) in [
                    (&mut existing.carry, st.carry),
                    (&mut existing.method, st.method),
                    (&mut existing.inc, st.inc),
                ] {
                    if *a != b && a.0.is_some() {
                        *a = Val(None);
                        changed = true;
                    }
                }
                if !changed {
                    return;
                }
            } else {
                states.insert(idx, st);
            }
            work.push(idx);
        };
    let entry = State {
        regs: [Val(None); 24],
        carry: Val(Some(0)),
        method: Val(Some(0)),
        inc: Val(Some(0)),
    };
    reach(start, false, entry, &mut states, &mut work);
    let mut steps = 0_u32;
    while let Some(idx) = work.pop() {
        steps += 1;
        if steps > 8192 {
            effects.methods_known = false;
            effects.register_reads_known = false;
            return effects;
        }
        let pc = idx / 2;
        let last = (idx & 1) != 0;
        let before = states[&idx];
        let it = Instruction::new(insts[pc as usize]);
        let get = |st: &State, reg: u32, lane: usize| -> Val {
            match reg {
                0..24 => st.regs[reg as usize],
                24 => Val(Some(0)),
                25 => Val(Some(it.imm[lane] as u16 as i16 as u32)),
                26 => Val(Some(it.imm[1 - lane] as u16 as i16 as u32)),
                27 => Val(Some((it.imm[0] << 16) | it.imm[1])),
                _ => Val(None),
            }
        };
        let (masks, mask_count) = if it.mode == 0 {
            ([15, 0], 1)
        } else {
            let pred = get(&before, it.predicate, 0);
            match pred.0 {
                Some(v) => ([it.mask(v != 0), 0], 1),
                None => ([it.mask(true), it.mask(false)], 2),
            }
        };
        for &mask in &masks[..mask_count] {
            let mut st = before;
            let mut xs = [Val(None); 2];
            let mut ys = [Val(None); 2];
            for lane in 0..2 {
                if (mask >> lane) & 1 != 0 {
                    xs[lane] = get(&before, it.a[lane], lane);
                    ys[lane] = get(&before, it.b[lane], lane);
                }
            }
            let mut alu = [Val(Some(0)); 2];
            let default_flow = Flow { kind: FlowKind::Next, pc: 0, cancel_end: false };
            let mut flows = [[default_flow; 2]; 2];
            let mut flow_counts = [1_usize; 2];
            for lane in 0..2 {
                if (mask >> lane) & 1 == 0 {
                    continue;
                }
                let x = xs[lane];
                let y = ys[lane];
                let imm = it.imm[lane];
                let op = it.op[lane];
                let taken = |op: u32, a: u32, b: u32| -> bool {
                    match op {
                        17 | 25 => (a as i32) < (b as i32),
                        18 | 26 => a < b,
                        19 | 27 => (a as i32) <= (b as i32),
                        20 | 28 => a <= b,
                        _ => a == b,
                    }
                };
                let val = match op {
                    0 | 2 => match (x.0, y.0) {
                        (Some(a), Some(b)) => {
                            let (r, c) =
                                if op == 0 { a.overflowing_add(b) } else { a.overflowing_sub(b) };
                            st.carry = Val(Some(u32::from(c)));
                            Val(Some(r))
                        }
                        _ => {
                            st.carry = Val(None);
                            Val(None)
                        }
                    },
                    1 | 3 => match (x.0, y.0, st.carry.0) {
                        (Some(a), Some(b), Some(c)) => {
                            let r = if op == 1 {
                                a.wrapping_add(b).wrapping_add(c)
                            } else {
                                a.wrapping_sub(b).wrapping_sub(c)
                            };
                            Val(Some(r))
                        }
                        _ => Val(None),
                    },
                    4 | 6 => match (x.0, y.0) {
                        (Some(a), Some(b)) => {
                            let product = if op == 4 {
                                (i64::from(a as i32) * i64::from(b as i32)) as u64
                            } else {
                                u64::from(a) * u64::from(b)
                            };
                            st.carry = Val(Some((product >> 32) as u32));
                            Val(Some(product as u32))
                        }
                        _ => {
                            st.carry = Val(None);
                            Val(None)
                        }
                    },
                    5 => st.carry,
                    8 => Val(x.0.map(u32::leading_zeros)),
                    9 => Val(x.0.zip(y.0).map(|(a, b)| a << (b & 31))),
                    10 => Val(x.0.zip(y.0).map(|(a, b)| a >> (b & 31))),
                    11 => Val(x.0.zip(y.0).map(|(a, b)| ((a as i32) >> (b & 31)) as u32)),
                    12 => Val(x.0.zip(y.0).map(|(a, b)| a & b)),
                    13 => Val(x.0.zip(y.0).map(|(a, b)| !(a & b))),
                    14 => Val(x.0.zip(y.0).map(|(a, b)| a | b)),
                    15 => Val(x.0.zip(y.0).map(|(a, b)| a ^ b)),
                    16 => {
                        let (to, bits, from) = (imm >> 10 & 63, imm >> 5 & 31, imm & 31);
                        Val(x.0.zip(y.0).and_then(|(a, b)| {
                            (to < 32).then(|| {
                                let bm = (1_u32 << bits) - 1;
                                (a & !(bm << to)) | (((b >> from) & bm) << to)
                            })
                        }))
                    }
                    17..=21 => {
                        Val(x.0.zip(y.0).map(|(a, b)| if taken(op, a, b) { u32::MAX } else { 0 }))
                    }
                    22 => {
                        match (x.0, y.0) {
                            (Some(a), Some(b)) => {
                                effects.register_reads.push(a.wrapping_add(b) & 0xffff);
                            }
                            _ => effects.register_reads_known = false,
                        }
                        Val(None)
                    }
                    23 => {
                        if imm >= 2 {
                            let end_pc = pc.wrapping_add(imm - 1);
                            if end_pc < count {
                                let starts = loop_starts.entry(end_pc).or_default();
                                if !starts.contains(&(pc + 1)) {
                                    starts.push(pc + 1);
                                    for end_idx in [end_pc * 2, end_pc * 2 + 1] {
                                        if states.contains_key(&end_idx) {
                                            work.push(end_idx);
                                        }
                                    }
                                }
                            }
                            let mut fc = 0;
                            if x.0.is_none_or(|a| a != 0) {
                                flows[lane][fc] = default_flow;
                                fc += 1;
                            }
                            if x.0.is_none_or(|a| a == 0) {
                                flows[lane][fc] = Flow {
                                    kind: FlowKind::Jump,
                                    pc: pc.wrapping_add(imm),
                                    cancel_end: false,
                                };
                                fc += 1;
                            }
                            flow_counts[lane] = fc;
                        }
                        Val(Some(0))
                    }
                    24 => {
                        flows[lane][0] = Flow {
                            kind: FlowKind::Jump,
                            pc: pc.wrapping_add(imm & 0x7fff),
                            cancel_end: false,
                        };
                        flow_counts[lane] = 1;
                        Val(Some(0))
                    }
                    25..=29 => {
                        let offset = ((imm << 19) as i32) >> 19;
                        let target = pc.wrapping_add_signed(offset);
                        let jumps =
                            x.0.zip(y.0).map(|(a, b)| taken(op, a, b) == ((imm & 0x8000) != 0));
                        let mut fc = 0;
                        if jumps.is_none_or(|j| j) {
                            let cancel_end = (imm & 0x4000) != 0;
                            flows[lane][fc] = if offset == -4096 {
                                Flow { kind: FlowKind::Stop, pc: 0, cancel_end: false }
                            } else {
                                Flow { kind: FlowKind::Branch, pc: target, cancel_end }
                            };
                            fc += 1;
                        }
                        if jumps.is_none_or(|j| !j) {
                            flows[lane][fc] = default_flow;
                            fc += 1;
                        }
                        flow_counts[lane] = fc;
                        Val(Some(0))
                    }
                    30 | 31 => {
                        effects.data_ram = true;
                        Val(None)
                    }
                    _ => Val(Some(0)),
                };
                alu[lane] = val;
                if it.to[lane] < 24 {
                    st.regs[it.to[lane] as usize] = val;
                }
            }
            let output = |from: u32| -> Val {
                match from {
                    1 | 2 => alu[from as usize - 1],
                    5 | 6 => Val(Some(it.imm[from as usize - 5])),
                    8 | 9 => Val(Some(it.imm[from as usize - 8] >> 12)),
                    10 => Val(Some((it.imm[0] << 16) | it.imm[1])),
                    _ => Val(None),
                }
            };
            for lane in 0..2 {
                if (mask >> (2 + lane)) & 1 == 0 {
                    continue;
                }
                if it.method[lane] != 0 {
                    let v = output(it.method[lane]);
                    st.method = Val(v.0.map(|m| m & 0xfff));
                    st.inc = Val(v.0.map(|m| (m >> 12) & 15));
                }
                if it.emit[lane] != 0 {
                    match st.method.0 {
                        Some(m) => effects.methods.push(m),
                        None => effects.methods_known = false,
                    }
                    st.method = Val(st.method.0.zip(st.inc.0).map(|(m, i)| m.wrapping_add(i)));
                }
            }
            if last {
                continue;
            }
            let repeats: Vec<u32> = loop_starts.get(&pc).cloned().unwrap_or_default();
            for i in 0..flow_counts[0] {
                for j in 0..flow_counts[1] {
                    let mut next = pc.wrapping_add(1);
                    let mut cancel_end = false;
                    let mut stopped = false;
                    for flow in [flows[0][i], flows[1][j]] {
                        if matches!(flow.kind, FlowKind::Jump | FlowKind::Branch) {
                            next = flow.pc;
                        }
                        if flow.kind == FlowKind::Branch {
                            cancel_end = flow.cancel_end;
                        }
                        stopped |= flow.kind == FlowKind::Stop;
                    }
                    if stopped {
                        continue;
                    }
                    let end_next = it.end && !cancel_end;
                    reach(next, end_next, st, &mut states, &mut work);
                    for &repeat in &repeats {
                        reach(repeat, end_next, st, &mut states, &mut work);
                    }
                }
            }
        }
    }
    effects.methods.sort_unstable();
    effects.methods.dedup();
    effects.register_reads.sort_unstable();
    effects.register_reads.dedup();
    effects
}

/// What a macro reaches.
struct Host<'a, 'b> {
    context: &'a mut Context<'b>,
    class: Class,
    guard: Option<&'a mut BackMacroGuard>,
    /// Batched consecutive `DATA_UPLOAD` words emitted by a compute macro on the split front
    /// (upstream `kepler_compute.cpp:3310-3331`).
    compute_upload_batch: Vec<u32>,
}

impl Host<'_, '_> {
    #[inline]
    fn flush_compute_upload_batch(&mut self) {
        if !self.compute_upload_batch.is_empty() {
            let count = self.compute_upload_batch.len();
            self.context.front_compute_words(
                crate::engines::kepler_compute::DATA_UPLOAD,
                &self.compute_upload_batch,
                count,
            );
            self.compute_upload_batch.clear();
        }
    }
}

impl Drop for Host<'_, '_> {
    fn drop(&mut self) {
        self.flush_compute_upload_batch();
    }
}

/// Specialized zero-branch macro host for split-front 3D execution (99% of macro calls).
struct FrontThreedHost<'a, 'b> {
    context: &'a mut Context<'b>,
    unchanged: &'static [u8],
}

impl mme::Host for FrontThreedHost<'_, '_> {
    #[inline]
    fn registers(&self) -> Registers<'_> {
        let maxwell_3d = &self.context.channel.engines.maxwell_3d;
        let has_back_owned = self.context.channel.front.has_any_back_owned();
        let methods: &[u8] = if has_back_owned {
            self.context.channel.front.fast_skip_mask()
        } else {
            self.unchanged
        };
        let shadow = match maxwell_3d.shadow_state.shadow_ram_control {
            ShadowRamControl::Replay => None,
            ShadowRamControl::Track | ShadowRamControl::TrackWithFilter => {
                Some(Some(maxwell_3d.shadow_state.reg_array()))
            }
            _ => Some(None),
        };
        let unchanged = shadow.map(|shadow| Unchanged { methods, shadow });
        let fast_read = has_back_owned.then(|| self.context.channel.front.fast_read_mask());
        Registers { values: maxwell_3d.regs.reg_array(), fast_read, unchanged }
    }

    #[inline]
    fn read_register(&mut self, method: u32) -> u32 {
        self.context.front_register(method as usize)
    }

    #[inline]
    fn left_out(&mut self, count: u32) {
        self.context.shared.counts.macro_methods += u64::from(count);
    }

    #[inline]
    fn write(
        &mut self,
        method: u32,
        value: u32,
        fifo: &mut Vec<u32>,
        data_ram: &mut [u32],
    ) -> bool {
        let method = method as usize;
        if method >= MACRO_REGISTERS_START {
            return false;
        }
        self.context.shared.counts.macro_methods += 1;
        self.context.front_threed_from_macro(method, value, true);
        if MOVES_DATA.contains(&method) {
            self.context.macro_dma(Class::Threed, method, value, fifo, data_ram);
        }
        true
    }
}

impl Context<'_> {
    /// Which code the macro of a method is in, and where it starts.
    pub(crate) fn macro_entry(&self, class: Class, method: usize) -> (usize, u32) {
        // The compute class uses the 3D class's programs, or starts, until it loads its own.
        let compute = &self.channel.engines.kepler_compute;
        let is_compute = class == Class::Compute;
        let code = usize::from(is_compute && compute.native_compute_uploaded);
        let positions = usize::from(is_compute && compute.native_compute_positions_bound);
        let entry = (method.saturating_sub(MACRO_REGISTERS_START) >> 1) % STARTS;
        (code, self.shared.macros[positions].positions[entry])
    }

    /// Runs a macro directly from a borrowed parameter slice without copying parameters on the
    /// hot JIT path (matching upstream `FrontCallMacroDirect`).
    pub(crate) fn execute_macro_slice(
        &mut self,
        class: Class,
        method: usize,
        parameters: &[u32],
        scratch_fifo: &mut Vec<u32>,
        data_ram: &mut [u32],
    ) {
        self.shared.counts.macros += 1;
        if self.is_front() && self.channel.front.has_list_words_pending() {
            scratch_fifo.clear();
            scratch_fifo.extend_from_slice(parameters);
            if self.run_with_list_words(class, method, scratch_fifo, data_ram) {
                return;
            }
            self.execute_macro_inner(class, method, scratch_fifo, data_ram, None);
            return;
        }
        if self.is_front() && class == Class::Threed {
            self.front_check_back_escapes();
            if self.front_try_run_on_back(method, parameters) {
                return;
            }
        }
        let (code, start) = self.macro_entry(class, method);
        let macros = &mut self.shared.macros[code];
        macros.prepare();
        if let Some(program) = macros.program.take() {
            let result = if self.is_front() && class == Class::Threed {
                let mut host = FrontThreedHost { context: self, unchanged: &UNCHANGED };
                program.run_slice(LONGEST, start, parameters, scratch_fifo, data_ram, &mut host)
            } else {
                let mut host =
                    Host { context: self, class, guard: None, compute_upload_batch: Vec::new() };
                program.run_slice(LONGEST, start, parameters, scratch_fifo, data_ram, &mut host)
            };
            self.shared.macros[code].program = Some(program);
            if let Err(why) = result {
                self.shared.unknown(format!("a macro at {start:#x} stops: {why}"));
            }
            return;
        }
        scratch_fifo.clear();
        scratch_fifo.extend_from_slice(parameters);
        self.execute_macro_inner(class, method, scratch_fifo, data_ram, None);
    }

    /// Runs the macro of a method. `parameters` are what it reads, and are used up.
    pub(crate) fn execute_macro(
        &mut self,
        class: Class,
        method: usize,
        parameters: &mut Vec<u32>,
        data_ram: &mut [u32],
    ) {
        self.shared.counts.macros += 1;
        if self.is_front() && self.run_with_list_words(class, method, parameters, data_ram) {
            return;
        }
        if self.is_front() && class == Class::Threed {
            self.front_check_back_escapes();
            if self.front_try_run_on_back(method, parameters) {
                return;
            }
        }
        self.execute_macro_inner(class, method, parameters, data_ram, None);
    }

    /// Runs a 3D macro on the split back with runtime write-set escape verification.
    pub(crate) fn execute_macro_with_guard(
        &mut self,
        class: Class,
        method: usize,
        parameters: &mut Vec<u32>,
        data_ram: &mut [u32],
        guard: &mut BackMacroGuard,
    ) {
        self.shared.counts.macros += 1;
        self.execute_macro_inner(class, method, parameters, data_ram, Some(guard));
    }

    fn execute_macro_inner(
        &mut self,
        class: Class,
        method: usize,
        parameters: &mut Vec<u32>,
        data_ram: &mut [u32],
        guard: Option<&mut BackMacroGuard>,
    ) {
        let (code, start) = self.macro_entry(class, method);
        let macros = &mut self.shared.macros[code];
        macros.prepare();
        let result = if let Some(program) = macros.program.take() {
            let mut host = Host { context: self, class, guard, compute_upload_batch: Vec::new() };
            let result = program.run(LONGEST, start, parameters, data_ram, &mut host);
            drop(host);
            self.shared.macros[code].program = Some(program);
            result
        } else {
            let generation = macros.generation;
            let mut words = std::mem::take(&mut macros.code);
            let mut memo = std::mem::take(&mut macros.memo);
            macros.later = Some(Vec::new());
            let mut host = Host { context: self, class, guard, compute_upload_batch: Vec::new() };
            let result =
                memo.run(LONGEST, generation, &mut words, start, parameters, data_ram, &mut host);
            drop(host);
            let macros = &mut self.shared.macros[code];
            for (at, word) in macros.later.take().into_iter().flatten() {
                words.set(at, word);
            }
            (macros.code, macros.memo) = (words, memo);
            result
        };
        if let Err(why) = result {
            self.shared.unknown(format!("a macro at {start:#x} stops: {why}"));
        }
    }

    /// What is written back before a macro reads memory: words that the card may just have written, such as the arguments of
    /// indirect draws from a culling dispatch, or reports, which are held until a fence.
    fn flush_for_macro(&mut self, source: GPUVAddr, size: usize) {
        self.flush_pending_queries(source, size);
        if self.is_memory_dirty(source, size, CacheType::BUFFER_CACHE) {
            nx2_fast_draw::break_(Reason::Call, 0);
            self.flush_region(source, size, CacheType::BUFFER_CACHE);
        }
    }

    pub(crate) fn read_for_macro(&mut self, source: GPUVAddr, count: usize) -> Vec<u32> {
        if self.is_front() {
            return self.front_read_for_macro(source, count);
        }
        const { assert!(cfg!(target_endian = "little"), "the console's order of bytes") };
        let mut out = vec![0u32; count];
        let bytes: &mut [u8] = bytemuck::cast_slice_mut(&mut out);
        let is_mapped = if self.shared.renderer.is_rasterizer() {
            self.flush_for_macro(source, bytes.len());
            self.read_block_unsafe(source, bytes)
        } else {
            self.read_block(source, bytes, CacheType::ALL)
        };
        if !is_mapped {
            self.shared.unknown("a macro reads where nothing is mapped".into());
        }
        out
    }

    /// The methods that move data between memory and the macros' own (`SET_MME_MEM_ADDRESS_A` and those behind it).
    #[cold]
    fn macro_dma(
        &mut self,
        class: Class,
        method: usize,
        value: u32,
        fifo: &mut Vec<u32>,
        data_ram: &mut [u32],
    ) {
        // The upstream reference `FrontDmaRead/Write/Reduction/Sync` (`maxwell_3d.cpp:3324, 3441, 3473, 3500`):
        // sync back-owned DMA address/RAM registers before using them on the split front.
        let (addr_hi, addr_lo, ram) = if self.is_front() && class == Class::Threed {
            (
                self.front_register(MEM_ADDRESS_A),
                self.front_register(MEM_ADDRESS_B),
                self.front_register(DATA_RAM_ADDRESS) as usize,
            )
        } else {
            let registers = self.channel.engines.registers(class);
            (
                registers[MEM_ADDRESS_A],
                registers[MEM_ADDRESS_B],
                registers[DATA_RAM_ADDRESS] as usize,
            )
        };
        let address = u64::from(addr_hi & 0x1ff_ffff) << 32 | u64::from(addr_lo);
        let taken = match method {
            DMA_WRITE => value.min(LARGEST_DMA) as usize,
            DMA_REDUCTION => 2,
            _ => 0,
        };
        // Words that only the card has yet.
        if self.has_list_words(ram..ram.saturating_add(taken)) {
            self.settle_list_words(None, data_ram);
        }
        let word = |data_ram: &[u32], at: usize| data_ram.get(at).copied().unwrap_or(0);
        match method {
            DMA_READ | DMA_READ_FIFOED => {
                let words = self.read_for_macro(address, value.min(LARGEST_DMA) as usize);
                if method == DMA_READ_FIFOED {
                    return fifo.extend(words);
                }
                for (to, word) in data_ram.iter_mut().skip(ram).zip(words) {
                    *to = word;
                }
            }
            DMA_WRITE => {
                let count = value.min(LARGEST_DMA) as usize;
                if count > 0 {
                    let words = (ram..ram + count).map(|at| word(data_ram, at));
                    let bytes: Vec<u8> = words.flat_map(u32::to_le_bytes).collect();
                    let size = bytes.len();
                    let write = move |context: &mut Context<'_>| {
                        context.write_block(address, &bytes, Order::List, "a macro");
                    };
                    match self.is_front() {
                        true => self.front_defer_write(address, size, write),
                        false => write(self),
                    }
                }
            }
            DMA_REDUCTION => {
                let is_64 = value >> 8 & 1 != 0;
                let (way, is_signed) = (value & 7, value >> 4 & 3 == 1);
                let mut operand = u64::from(word(data_ram, ram));
                if is_64 {
                    operand |= u64::from(word(data_ram, ram + 1)) << 32;
                }
                if !self.shared.renderer.is_rasterizer() {
                    let (space, size) = (self.channel.space, if is_64 { 2 } else { 1 });
                    let reduction = Some((way, is_signed));
                    return self
                        .shared
                        .release(space, address, operand, size, reduction, "a macro");
                }
                let size = if is_64 { 8 } else { 4 };
                let write = move |context: &mut Context<'_>| {
                    context.flush_for_macro(address, size);
                    let mut current = [0; 8];
                    if !context.read_block_unsafe(address, &mut current[..size]) {
                        context.shared.unknown("a macro reads where nothing is mapped".into());
                    }
                    let current = u64::from_le_bytes(current);
                    let updated = reduce(way, is_signed, current, operand, is_64).to_le_bytes();
                    context.write_block(address, &updated[..size], Order::List, "a macro");
                };
                match self.is_front() {
                    true => self.front_defer_write(address, size, write),
                    false => write(self),
                }
            }
            DMA_SYNC => {
                if let Some(to) = data_ram.get_mut(ram) {
                    *to = value;
                }
            }
            _ => {}
        }
    }
}

impl mme::Host for Host<'_, '_> {
    fn registers(&self) -> Registers<'_> {
        let engines = &self.context.channel.engines;
        let shadow = &engines.maxwell_3d.shadow_state;
        let is_front_3d = self.context.is_front() && self.class == Class::Threed;
        let has_back_owned = is_front_3d && self.context.channel.front.has_any_back_owned();
        // Per-register `fast_skip_mask` (`FrontSyncFastMasks`): keep unchanged-write fast-skip
        // active for all non-back-owned registers even while a few registers are back-owned;
        // only disable completely under a back write-set guard.
        let methods: &[u8] =
            if has_back_owned { self.context.channel.front.fast_skip_mask() } else { &UNCHANGED };
        let shadow = match shadow.shadow_ram_control {
            _ if self.class != Class::Threed || self.guard.is_some() => None,
            ShadowRamControl::Replay => None,
            ShadowRamControl::Track | ShadowRamControl::TrackWithFilter => {
                Some(Some(shadow.reg_array()))
            }
            _ => Some(None),
        };
        let unchanged = shadow.map(|shadow| Unchanged { methods, shadow });
        let fast_read = has_back_owned.then(|| self.context.channel.front.fast_read_mask());
        Registers { values: engines.registers(self.class), fast_read, unchanged }
    }

    fn read_register(&mut self, method: u32) -> u32 {
        if self.context.is_front() && self.class == Class::Threed {
            return self.context.front_register(method as usize);
        }
        self.registers().get(method)
    }

    fn left_out(&mut self, count: u32) {
        self.context.shared.counts.macro_methods += u64::from(count);
    }

    fn write(
        &mut self,
        method: u32,
        value: u32,
        fifo: &mut Vec<u32>,
        data_ram: &mut [u32],
    ) -> bool {
        let method = method as usize;
        if method >= MACRO_REGISTERS_START {
            return false;
        }
        if let Some(guard) = &mut self.guard
            && !guard.allowed.get(method).copied().unwrap_or(false)
        {
            guard.unexpected += 1;
        }
        self.context.shared.counts.macro_methods += 1;
        match self.class {
            Class::Compute => {
                if self.context.is_front() && method == crate::engines::kepler_compute::DATA_UPLOAD
                {
                    self.context.channel.engines.kepler_compute.native_registers[method] = value;
                    self.compute_upload_batch.push(value);
                    return true;
                }
                self.flush_compute_upload_batch();
                self.context.kepler_compute_call_method(method, value, true, data_ram);
            }
            _ if self.context.is_front() => {
                self.context.front_threed_from_macro(method, value, true);
            }
            _ => {
                self.context.maxwell_3d_call_method(method, value, true, data_ram);
            }
        }
        if MOVES_DATA.contains(&method) {
            self.context.macro_dma(self.class, method, value, fifo, data_ram);
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // The two tests of turing_macro_ram.cpp (upstream reference).

    #[test]
    fn uploads_reach_entry_points_past_instruction_0x1000_and_nothing_behind_the_code() {
        let mut macros = Macros::default();
        let loaded = |macros: &mut Macros, start| {
            macros.clear_code(start);
            (macros.next, macros.set(macros.next, 0xabc0))
        };
        assert_eq!(loaded(&mut macros, 0x1010), (0x3030, true));
        assert_eq!(loaded(&mut macros, 0x1018), (0x3048, true));
        // Three times the last one is more than 32 bits have.
        assert_eq!(loaded(&mut macros, 0x2aab), (CODE_WORDS, false));
        assert_eq!(loaded(&mut macros, 0x5555_5556), (CODE_WORDS, false));
    }

    #[test]
    fn reductions_have_32_or_64_bits() {
        let narrow =
            |way, is_signed, current, operand| reduce(way, is_signed, current, operand, false);
        assert_eq!([0, 1, 2].map(|way| narrow(way, false, 10, 25)), [35, 10, 25]);
        assert_eq!([1, 2].map(|way| narrow(way, true, 0xffff_ffff, 1)), [0xffff_ffff, 1]);
        assert_eq!([4, 5].map(|current| narrow(3, false, current, 5)), [5, 0]);
        assert_eq!([0, 4].map(|current| narrow(4, false, current, 5)), [5, 3]);
        assert_eq!([5, 6, 7].map(|way| narrow(way, false, 0xf0, 0x3c)), [0x30, 0xfc, 0xcc]);
        assert_eq!(reduce(0, false, 0x1_0000_0000, 7, true), 0x1_0000_0007);
    }

    fn encode_inst(
        end: bool,
        (op, to, a, b): ([u32; 2], [u32; 2], [u32; 2], [u32; 2]),
        imm: [u32; 2],
        (method, emit): ([u32; 2], [u32; 2]),
    ) -> [u32; 3] {
        let mut bits = u128::from(end);
        bits |= u128::from(op[0] & 31) << 10;
        bits |= u128::from(to[0] & 31) << 15;
        bits |= u128::from(a[0] & 31) << 20;
        bits |= u128::from(b[0] & 31) << 25;
        bits |= u128::from(imm[0] & 0xffff) << 30;
        bits |= u128::from(op[1] & 31) << 46;
        bits |= u128::from(to[1] & 31) << 51;
        bits |= u128::from(a[1] & 31) << 56;
        bits |= u128::from(b[1] & 31) << 61;
        bits |= u128::from(imm[1] & 0xffff) << 66;
        bits |= u128::from(method[0] & 7) << 82;
        bits |= u128::from(emit[0] & 15) << 85;
        bits |= u128::from(method[1] & 7) << 89;
        bits |= u128::from(emit[1] & 15) << 92;
        [(bits >> 64) as u32, (bits >> 32) as u32, bits as u32]
    }

    #[test]
    fn analyze_effects_masks_inc_to_4_bits_and_tracks_register_reads() {
        // Instruction 0 (END): lane 0 computes `0 + (imm0 << 16 | imm1) = 0x0003_1154` (method
        // 0x154, inc 1, upper bits 16..17 = 3), lane 1 reads register `imm1 = 0x1154` via `op 22`.
        // Output 0 sets method from `alu[0]` (`method = 1`) and both outputs emit (0x154, 0x155).
        // Instruction 1 (delay slot): sets method from `imm0` (`0x158` = DMA_READ_FIFOED) & emits.
        let i0 = encode_inst(
            true,
            ([0, 22], [24, 24], [24, 24], [27, 25]),
            [0x0003, 0x1154],
            ([1, 0], [5, 5]),
        );
        let i1 = encode_inst(
            false,
            ([0, 0], [24, 24], [24, 24], [24, 24]),
            [0x0158, 0],
            ([5, 0], [5, 0]),
        );
        let mut code = Vec::new();
        code.extend_from_slice(&i0);
        code.extend_from_slice(&i1);
        let effects = analyze_effects(&code, 0);
        assert!(effects.methods_known);
        assert!(!effects.data_ram);
        assert_eq!(effects.methods, vec![0x154, 0x155, 0x158]);
        assert!(effects.register_reads_known);
        assert_eq!(effects.register_reads, vec![0x1154]);
    }

    #[test]
    fn back_macro_guard_detects_escape_and_demotes() {
        let mut macros = Macros::default();
        let i0 = encode_inst(
            true,
            ([0, 0], [24, 24], [24, 24], [24, 24]),
            [0x0158, 0],
            ([5, 0], [5, 0]),
        );
        let i1 =
            encode_inst(false, ([0, 0], [24, 24], [24, 24], [24, 24]), [0, 0], ([0, 0], [0, 0]));
        for (idx, w) in i0.into_iter().chain(i1).enumerate() {
            assert!(macros.set(idx, w));
        }
        let (methods, flag, counter) = macros.back_macro_writes(0).expect("back eligible");
        assert_eq!(methods, vec![0x158]);
        let guard = BackMacroGuard::new(&methods);
        assert!(!guard.escaped());
        flag.store(true, Ordering::Release);
        counter.fetch_add(1, Ordering::Release);
        assert!(macros.take_back_escapes());
        assert!(macros.back_macro_writes(0).is_none());
    }
}
