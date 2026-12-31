//! The front of the split: what methods, macros' memory, semaphores and command lists are for it (`FrontState`, `FrontWrite`,
//! `FrontNoteWrites` and `FrontDma...` in `engines/maxwell_3d.cpp` and `engines/kepler_compute.cpp`, `CheckWithoutDrain` in
//! `engines/puller.cpp` (upstream reference)).
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-License-Identifier: GPL-2.0-or-later
//
// Different from the C++:
// - a list that the back has still to look at holds its own channel, and the others go on. The C++ waits for the back;
// - memory that the caches may hold is read by the back between two batches, behind what can write it, and not behind all of
//   its work.

use std::sync::atomic::Ordering;
use std::sync::{LazyLock, PoisonError};
use std::time::{Duration, Instant};

use super::back::ListRead;
use super::launches::{SignalResult, Signalled, UploadKeeper};
use super::list_words::ListWordsFront;
use super::ring::Front;
use super::{BackState, Landing, ListSlot, Split, Wrote};
use crate::classes::Class;
use crate::engines::const_buffer_info::ConstBufferInfo;
use crate::engines::draw_manager::{
    DRAW_BEGIN, DRAW_END, INDEX_BUFFER_COUNT, INDEX_BUFFER_FIRST, INLINE_DRAW_INDEX_COUNT,
    INLINE_DRAW_VERTEX_COUNT, INLINE_INDEX_2X16_EVEN, INLINE_INDEX_4X8_INDEX0, VERTEX_BUFFER_COUNT,
    VERTEX_BUFFER_FIRST,
};
use crate::engines::engine_upload;
use crate::engines::fermi_2d;
use crate::engines::kepler_compute::{self, is_launch};
use crate::engines::maxwell_3d::{
    self, CONST_BUFFER_DATA, CONST_BUFFER_DATA_END, MAX_CONST_BUFFERS, NUM_REGS,
    REPORT_SEMAPHORE_QUERY, RootTables, ShadowRamControl, bind_group, draw, fast_draw,
    is_method_executable, reg_index, report_semaphore,
};
use crate::engines::maxwell_dma;
use crate::engines::puller::method;
use crate::gpu::{Context, MACRO_REGISTERS_START, REPORT_SEMAPHORE_EXECUTE, Shared};
use crate::gpu_written_lists::ListWords;
use crate::list_slots::is_placeholder;
use crate::macro_engine::{BackMacroGuard, STARTS, UNCHANGED};
use crate::memory_manager::{DAddr, GPUVAddr, MemoryManager};
use crate::nx2::{ACQUIRE_GEQUAL, WRITE_LONG, matches};
use crate::nx2_fast_draw::{self, Reason};
use crate::query_cache::types::QueryType;

/// Result of checking a semaphore acquire without draining the split (`AcquireCheck` in puller.cpp).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AcquireCheck {
    /// Met by the word in memory.
    Met,
    /// Met by a release sent to the word that the back has not run yet (holds release position).
    MetByQueued(u64),
    /// Nothing sent to the word can meet it yet.
    NotMet,
    /// Drain the split and read the word through the back (carries reason label for profiling).
    Drain(&'static str),
}

/// Per-method 1-byte L1 LUT for `Context::front_threed` (3.5 KiB): eliminates repeated
/// 45-way `is_method_executable`, `bind_group`, `is_fast_draw_parameter`, and `named` checks on
/// every 3D state write.
const FLAG_EXECUTABLE: u8 = 1 << 0;
const FLAG_FAST_DRAW_PARAM: u8 = 1 << 1;
const FLAG_KNOWN: u8 = 1 << 2;
const FLAG_BIND_GROUP: u8 = 1 << 3;
const FLAG_CB_DATA: u8 = 1 << 4;
const FLAG_LOOP_METHOD: u8 = 1 << 5;

static FRONT_THREED_FLAGS: LazyLock<[u8; MACRO_REGISTERS_START]> = LazyLock::new(|| {
    let mut table = [0u8; MACRO_REGISTERS_START];
    for (m, slot) in table.iter_mut().enumerate() {
        let mut f = 0u8;
        if is_method_executable(m) {
            f |= FLAG_EXECUTABLE;
        }
        if fast_draw::is_fast_draw_parameter(m) {
            f |= FLAG_FAST_DRAW_PARAM;
        }
        if Class::Threed.is_known(m) && m != REPORT_SEMAPHORE_EXECUTE {
            f |= FLAG_KNOWN;
        }
        if bind_group(m).is_some() {
            f |= FLAG_BIND_GROUP;
        }
        if (CONST_BUFFER_DATA..=CONST_BUFFER_DATA_END).contains(&m) {
            f |= FLAG_CB_DATA;
        }
        if matches!(
            m,
            DRAW_BEGIN
                | DRAW_END
                | VERTEX_BUFFER_FIRST
                | VERTEX_BUFFER_COUNT
                | reg_index::DRAW_INLINE_INDEX
                | INLINE_INDEX_2X16_EVEN
                | INLINE_INDEX_4X8_INDEX0
                | reg_index::VERTEX_ARRAY_INSTANCE_FIRST
                | reg_index::VERTEX_ARRAY_INSTANCE_SUBSEQUENT
                | INLINE_DRAW_INDEX_COUNT
                | INLINE_DRAW_VERTEX_COUNT
        ) {
            f |= FLAG_LOOP_METHOD;
        }
        *slot = f;
    }
    table
});

/// Copies the precomputed `FRONT_THREED_FLAGS` LUT once into `Shared` so hot calls avoid
/// `LazyLock` atomic checks.
pub(crate) fn front_threed_flags_table() -> [u8; MACRO_REGISTERS_START] {
    *FRONT_THREED_FLAGS
}

/// `SYNC_INFO` and the like, which [`Context::front_threed`] only sends on.
const fn is_only_sent(method: usize) -> bool {
    matches!(
        method,
        RootTables::SELECT_METHOD
            | RootTables::LOAD_METHOD
            | reg_index::WAIT_FOR_IDLE
            | maxwell_3d::RENDER_ENABLE_MODE
            | reg_index::CLEAR_REPORT_VALUE
            | reg_index::SYNC_INFO
            | reg_index::LAUNCH_DMA
            | reg_index::FRAGMENT_BARRIER
            | reg_index::INVALIDATE_TEXTURE_DATA_CACHE
            | reg_index::TILED_CACHE_BARRIER
    )
}

/// What the front keeps of a channel.
pub(crate) struct ChannelFront {
    /// `draw_pending`: draws were sent since the last macro ended, so that some can wait for its end.
    draw_pending: bool,
    /// Whether the 3D engine is currently inside an active `draw.begin(Subsequent)` instance loop.
    in_instance_loop: bool,
    /// Whether repeated macro `draw.begin(Subsequent)` writes with the same register value can be
    /// coalesced locally into `pending_instances` (`FrontState::instance_coalesce_ready`).
    instance_coalesce_ready: bool,
    /// Deferred same-value `draw.begin(Subsequent)` repetitions not yet pushed to the split ring
    /// (`FrontState::pending_instances`).
    pending_instances: u32,
    /// Primitive topology of the active coalesced `pending_instances` run.
    pending_instances_topology: u32,
    /// Ring position of the latest back-executed macro that may have written each register
    /// (`FrontState::back_regs`), 0 when owned by the front.
    back_regs: Box<[u64; NUM_REGS]>,
    /// Same for shadow RAM (`FrontState::back_shadow`), kept separate so a Passthrough write does
    /// not discard a back-tracked shadow entry.
    back_shadow: Box<[u64; NUM_REGS]>,
    /// Per-register fast-read mask (`FrontState::fast_read_mask`): 1 when `back_regs[m] == 0`,
    /// 0 when a macro reading `m` must call `FrontRegister` to sync it lazily from the back.
    fast_read_mask: Box<[u8; NUM_REGS]>,
    /// Per-register unchanged-write fast-skip mask (`FrontState::fast_skip_mask`): 0 whenever
    /// `m` is back-owned or non-plain, matching `UNCHANGED[m]` otherwise.
    fast_skip_mask: Box<[u8; MACRO_REGISTERS_START]>,
    /// Number of registers with a non-zero `back_regs` or `back_shadow` entry.
    back_owned_count: usize,
    /// Ring position of the latest back-executed macro for this channel.
    back_last: u64,
    /// The words of the list that the channel waits for.
    pub(crate) list: Option<ListSlot>,
    /// Why the list is waited for.
    pub why: &'static str,
    /// The value that is waited for is one that the back releases, which wakes the front.
    pub is_coming: bool,
    /// Ring position of the queued release when `is_coming` is true (`0` if already promised).
    pub coming_position: u64,
    /// Those that the card takes over.
    pub(super) list_words: ListWordsFront,
    /// Those of the compute class.
    upload: UploadKeeper,
    /// Those of the inline-to-memory class (`KeplerMemory`).
    memory_upload: UploadKeeper,
    /// Single-entry GPU-page -> device-page cache for front `CONST_BUFFER_DATA` `Wrote::At` notes.
    last_cb_page: (u32, u64, GPUVAddr, DAddr),
    /// Set when resuming from a direct front `Hold::List { tick }` (`resumed_list_read` in the upstream reference
    /// `dma_pusher.h:396`) so `front_list` does not re-wait on other channels' writers.
    pub(crate) resumed_list_read: bool,
}

impl ChannelFront {
    #[inline]
    pub(crate) const fn has_any_back_owned(&self) -> bool {
        self.back_owned_count != 0
    }

    #[inline]
    pub(crate) const fn has_list_words_pending(&self) -> bool {
        !self.list_words.is_empty()
    }

    #[inline]
    pub(crate) fn fast_read_mask(&self) -> &[u8] {
        self.fast_read_mask.as_slice()
    }

    #[inline]
    pub(crate) fn fast_skip_mask(&self) -> &[u8] {
        self.fast_skip_mask.as_slice()
    }

    #[inline]
    fn is_back_owned(&self, method: usize) -> bool {
        self.back_regs[method] != 0 || self.back_shadow[method] != 0
    }

    #[inline]
    fn sync_fast_masks(&mut self, method: usize) {
        self.fast_read_mask[method] = u8::from(self.back_regs[method] == 0);
        if method < MACRO_REGISTERS_START {
            self.fast_skip_mask[method] =
                if self.is_back_owned(method) { 0 } else { UNCHANGED[method] };
        }
    }

    #[inline]
    fn update_back_owned(&mut self, method: usize, reg_pos: Option<u64>, shadow_pos: Option<u64>) {
        let before = self.is_back_owned(method);
        if let Some(pos) = reg_pos {
            self.back_regs[method] = pos;
        }
        if let Some(pos) = shadow_pos {
            self.back_shadow[method] = pos;
        }
        let after = self.is_back_owned(method);
        match (before, after) {
            (false, true) => self.back_owned_count += 1,
            (true, false) => self.back_owned_count -= 1,
            _ => {}
        }
        self.sync_fast_masks(method);
    }

    fn clear_all_back_owned(&mut self) {
        self.back_regs.fill(0);
        self.back_shadow.fill(0);
        self.fast_read_mask.fill(1);
        self.fast_skip_mask.copy_from_slice(&UNCHANGED);
        self.back_owned_count = 0;
    }
}

impl Default for ChannelFront {
    fn default() -> Self {
        let mut fast_skip_mask = Box::new([0u8; MACRO_REGISTERS_START]);
        fast_skip_mask.copy_from_slice(&UNCHANGED);
        Self {
            draw_pending: true,
            in_instance_loop: false,
            instance_coalesce_ready: false,
            pending_instances: 0,
            pending_instances_topology: 0,
            back_regs: Box::new([0; NUM_REGS]),
            back_shadow: Box::new([0; NUM_REGS]),
            fast_read_mask: Box::new([1; NUM_REGS]),
            fast_skip_mask,
            back_owned_count: 0,
            back_last: 0,
            list: None,
            why: "a list",
            is_coming: false,
            coming_position: 0,
            list_words: ListWordsFront::default(),
            upload: UploadKeeper::default(),
            memory_upload: UploadKeeper::default(),
            last_cb_page: (u32::MAX, u64::MAX, u64::MAX, 0),
            resumed_list_read: false,
        }
    }
}

/// Where the front finds the words of a list.
pub(crate) enum FrontList {
    /// In its copy.
    Copied,
    Words(Vec<u32>),
    Unmapped,
    /// A GPU command-list copy is still in flight until `tick`; channel suspends directly on the
    /// front without waking `GPUBack` (`DmaPusher::pending_list_tick`).
    PendingTick(u64),
    /// The back looks for them.
    Later,
}

enum FrontReadList {
    Words(Vec<u32>),
    Pending(u64),
    Unknown,
}

/// `Maxwell3D::FrontTrackInstanceLoop` (`maxwell_3d.cpp:3192-3217`).
#[inline]
fn front_track_instance_loop(front: &mut ChannelFront, method: usize, value: u32) {
    match method {
        DRAW_BEGIN => match (value >> 26) & 3 {
            0 => front.in_instance_loop = false,
            1 => front.in_instance_loop = true,
            _ => {}
        },
        reg_index::DRAW_INLINE_INDEX
        | INLINE_INDEX_2X16_EVEN
        | INLINE_INDEX_4X8_INDEX0
        | reg_index::VERTEX_ARRAY_INSTANCE_FIRST
        | reg_index::VERTEX_ARRAY_INSTANCE_SUBSEQUENT
        | INLINE_DRAW_INDEX_COUNT
        | INLINE_DRAW_VERTEX_COUNT => {
            front.in_instance_loop = false;
        }
        _ => {}
    }
}

/// `Maxwell3D::FrontSkipsLoopWrite` (`maxwell_3d.cpp:3219-3244`): skips redundant same-value
/// instance-loop writes (`draw.end`, `vertex_buffer.first`, `vertex_buffer.count`) and coalesces
/// repeated macro `draw.begin(Subsequent)` writes into `pending_instances`.
#[inline]
fn front_skips_loop_write(
    front: &mut ChannelFront,
    dirty: &maxwell_3d::DirtyState,
    method: usize,
    value: u32,
    prev_reg: u32,
    shadow_kept: bool,
    from_macro: bool,
) -> bool {
    front_track_instance_loop(front, method, value);
    if !shadow_kept || prev_reg != value {
        return false;
    }
    match method {
        DRAW_BEGIN => {
            if from_macro && front.instance_coalesce_ready && ((value >> 26) & 3) == 1 {
                front.pending_instances += 1;
                return true;
            }
            false
        }
        DRAW_END => {
            front.in_instance_loop && dirty.tables[0][method] == 0 && dirty.tables[1][method] == 0
        }
        VERTEX_BUFFER_FIRST | VERTEX_BUFFER_COUNT => {
            dirty.tables[0][method] == 0 && dirty.tables[1][method] == 0
        }
        _ => false,
    }
}

/// The place that data of a list goes to, by the upload registers of a class (`UploadedRange`).
fn uploaded(registers: &[u32]) -> Wrote {
    const EXEC: usize = 0x6c;
    let upload = engine_upload::Registers::of(registers);
    let is_linear = registers[EXEC] & 1 != 0;
    let (addr, size) = engine_upload::uploaded_range(&upload, is_linear);
    if size == 0 { Wrote::Caches } else { Wrote::At(addr, size) }
}

/// The halves of the front that a method needs: the queue, and the mappings of the channel.
macro_rules! halves {
    ($self:ident, $split:ident, $memory:ident) => {
        let space = $self.shared.spaces.get(&$self.channel.space);
        let $memory = MemoryManager { space, memory: &$self.shared.memory };
        let Some($split) = $self.shared.split.as_deref_mut() else { return };
    };
}

impl Shared {
    /// The queue to the back, when there is one.
    fn split(&mut self) -> Option<&mut Split> {
        self.split.as_deref_mut()
    }

    /// `break_unsplit` for work that is not a method, in order with the draws.
    pub(crate) fn break_fast_draw(&mut self) {
        match self.split() {
            Some(split) => split.ring.fast_draw_break(),
            None => nx2_fast_draw::break_unsplit(Reason::Call),
        }
    }

    /// [`nx2_fast_draw::note_sync`] in order with the draws.
    pub(crate) fn note_fast_draw_sync(&mut self) {
        match self.split() {
            Some(split) => split.ring.fast_draw_sync(),
            None => nx2_fast_draw::note_sync(),
        }
    }
}

impl Context<'_> {
    pub(crate) const fn is_front(&self) -> bool {
        self.shared.split.is_some()
    }

    /// The back does `f` with this channel, behind what was sent before `after`, and the front waits for its answer.
    pub(crate) fn on_back<R: Send + 'static>(
        &mut self,
        what: &'static str,
        after: u64,
        f: impl FnOnce(&mut Context<'_>) -> R + Send + 'static,
    ) -> Option<R> {
        let id = self.channel.id;
        let split = self.shared.split()?;
        let start = Instant::now();
        let answer = split.ring.ask(after, move |back| back.context_of(id, f));
        split.waits.add(what, start.elapsed());
        answer?
    }

    /// Checks whether any back-executed macro escaped its analyzed write set; if so, demotes it
    /// to front-only and resyncs all 3D registers and shadow RAM from the back (`FrontVerify`).
    pub(crate) fn front_check_back_escapes(&mut self) {
        if self.shared.macros[0].take_back_escapes() {
            self.front_verify_back_registers();
        }
    }

    /// Resyncs all 3D registers and shadow RAM from the back (`FrontVerify`).
    fn front_verify_back_registers(&mut self) {
        let after = self.channel.front.back_last;
        if let Some((regs, shadow)) = self.on_back("back-macro verify", after, |ctx| {
            (
                ctx.channel.engines.maxwell_3d.regs.reg_array().to_vec(),
                ctx.channel.engines.maxwell_3d.shadow_state.reg_array().to_vec(),
            )
        }) {
            let maxwell_3d = &mut self.channel.engines.maxwell_3d;
            maxwell_3d.regs.reg_array_mut().copy_from_slice(&regs);
            maxwell_3d.shadow_state.reg_array_mut().copy_from_slice(&shadow);
            for stage in 0..crate::engines::maxwell_3d::MAX_SHADER_STAGE {
                maxwell_3d.invalidate_bind_stage(stage);
            }
        }
        self.channel.front.clear_all_back_owned();
    }

    /// `FrontRunOnBack`: offloads a memory-reading 3D macro to the split back thread so the front
    /// does not stall waiting on GPU-written memory (e.g. culling/indirect draw parameters).
    #[inline]
    pub(crate) fn front_try_run_on_back(&mut self, method: usize, parameters: &[u32]) -> bool {
        if parameters.len() > 0x1000 {
            return false;
        }
        let entry = (method.saturating_sub(MACRO_REGISTERS_START) >> 1) % STARTS;
        let Some((written_methods, escaped_flag, escapes_counter)) =
            self.shared.macros[0].back_macro_slot(entry)
        else {
            return false;
        };
        self.front_run_on_back_slow(
            method,
            parameters,
            written_methods,
            escaped_flag,
            escapes_counter,
        )
    }

    #[cold]
    fn front_run_on_back_slow(
        &mut self,
        method: usize,
        parameters: &[u32],
        written_methods: std::sync::Arc<[u32]>,
        escaped_flag: std::sync::Arc<std::sync::atomic::AtomicBool>,
        escapes_counter: std::sync::Arc<std::sync::atomic::AtomicU64>,
    ) -> bool {
        let generation = self.shared.macros[0].generation();
        if self.shared.macros[0].back_code_generation != generation {
            let words = self.shared.macros[0].words().to_vec();
            let positions = self.shared.macros[0].positions.clone();
            self.shared.macros[0].back_code_generation = generation;
            if let Some(split) = self.shared.split() {
                split.ring.defer(move |back| {
                    back.gpu.shared.macros[0].copy_from(&words, &positions);
                });
            }
        }
        self.front_flush_instances();
        self.channel.front.in_instance_loop = false;
        self.channel.front.instance_coalesce_ready = false;
        let params = parameters.to_vec();
        let guard_methods = written_methods.clone();
        let pos = {
            let space = self.shared.spaces.get(&self.channel.space);
            let memory = MemoryManager { space, memory: &self.shared.memory };
            let Some(split) = self.shared.split.as_deref_mut() else { return false };
            split.defer(move |context| {
                let mut params = params;
                let mut data_ram = std::mem::take(&mut context.channel.engines.native_data_ram);
                // Flush any deferred draw before reading memory (`ConsumeSink`).
                context.draw_deferred(false);
                let mut guard = BackMacroGuard::new(&guard_methods);
                context.execute_macro_with_guard(
                    Class::Threed,
                    method,
                    &mut params,
                    &mut data_ram,
                    &mut guard,
                );
                if guard.escaped() {
                    escaped_flag.store(true, Ordering::Release);
                    escapes_counter.fetch_add(1, Ordering::Release);
                }
                context.draw_deferred(false);
                context.channel.engines.native_data_ram = data_ram;
            });
            split.note(memory, Wrote::Caches);
            split.ring.position()
        };
        let front = &mut self.channel.front;
        let maxwell_3d = &mut self.channel.engines.maxwell_3d;
        let tracked = matches!(
            maxwell_3d.shadow_state.shadow_ram_control,
            ShadowRamControl::Track | ShadowRamControl::TrackWithFilter
        );
        front.back_last = pos;
        for &m in &*written_methods {
            let idx = m as usize;
            if idx < NUM_REGS {
                front.update_back_owned(idx, Some(pos), tracked.then_some(pos));
                if let Some(stage) = bind_group(idx) {
                    maxwell_3d.invalidate_bind_stage(stage);
                }
            }
        }
        true
    }

    /// `Maxwell3D::FrontRegister` (`maxwell_3d.cpp:3138-3148`): lazily syncs a single `back_owned`
    /// register from the split back ONLY when a front macro actually reads it at runtime.
    pub(crate) fn front_register(&mut self, method: usize) -> u32 {
        if method >= NUM_REGS {
            return 0;
        }
        let pos = self.channel.front.back_regs[method];
        if pos != 0 {
            if let Some(value) = self.on_back("back-macro register", pos, move |ctx| {
                ctx.channel.engines.maxwell_3d.regs.reg_array()[method]
            }) {
                self.channel.engines.maxwell_3d.regs.reg_array_mut()[method] = value;
            }
            self.channel.front.update_back_owned(method, Some(0), None);
        }
        self.channel.engines.maxwell_3d.regs.reg_array()[method]
    }

    /// `Maxwell3D::FrontFlushInstances` (`maxwell_3d.cpp:3176-3181`): pushes any locally coalesced
    /// macro `draw.begin(Subsequent)` instances as a single `AddInstances` ring entry.
    #[inline]
    pub(crate) fn front_flush_instances(&mut self) {
        if self.channel.front.pending_instances != 0 {
            self.front_flush_instances_slow();
        }
    }

    #[cold]
    fn front_flush_instances_slow(&mut self) {
        let count = std::mem::take(&mut self.channel.front.pending_instances);
        if count == 0 {
            return;
        }
        let topology = self.channel.front.pending_instances_topology;
        if let Some(split) = self.shared.split() {
            split.ring.add_instances_count(topology, count);
            let pos = split.ring.position();
            split.writes.note_caches(pos);
        }
    }

    /// `FrontWrite` for a method of the 3D class that is not a macro.
    #[inline]
    pub(crate) fn front_threed(&mut self, method: usize, argument: u32, is_last_call: bool) {
        self.front_threed_inner(method, argument, is_last_call, false);
    }

    /// `FrontWrite` emitted by a front-executed 3D macro (`from_macro = true`).
    #[inline]
    pub(crate) fn front_threed_from_macro(
        &mut self,
        method: usize,
        argument: u32,
        is_last_call: bool,
    ) {
        self.front_threed_inner(method, argument, is_last_call, true);
    }

    #[inline]
    fn front_threed_inner(
        &mut self,
        method: usize,
        argument: u32,
        is_last_call: bool,
        from_macro: bool,
    ) {
        if method >= NUM_REGS {
            return;
        }
        let flags = self.shared.front_threed_flags[method];
        let has_back_owned = self.channel.front.has_any_back_owned();
        let method_back_owned = has_back_owned && self.channel.front.is_back_owned(method);
        // Ultra-fast path for non-executable 3D state writes in Track / TrackWithFilter /
        // Passthrough mode (90%+ of all 3D methods, including unknown non-executable methods such
        // as `0x3e0`, matching upstream `maxwell_3d.cpp:2362-2381`).
        // Check per-method ownership so a single back-macro register never demotes all 3,584 regs.
        if (flags & FLAG_EXECUTABLE) == 0 && !method_back_owned {
            let maxwell_3d = &mut self.channel.engines.maxwell_3d;
            let control = maxwell_3d.shadow_state.shadow_ram_control;
            match control {
                ShadowRamControl::Track | ShadowRamControl::TrackWithFilter => {
                    if crate::perf_counters::enabled() {
                        crate::perf_counters::FRONT.threed_fast.inc();
                    }
                    let reg_slot = &mut maxwell_3d.regs.reg_array_fixed_mut()[method];
                    let sh_slot = &mut maxwell_3d.shadow_state.reg_array_fixed_mut()[method];
                    if *reg_slot == argument && *sh_slot == argument {
                        if (flags & FLAG_KNOWN) == 0 {
                            self.named(Class::Threed, method);
                        }
                        return;
                    }
                    *reg_slot = argument;
                    *sh_slot = argument;
                    if self.channel.front.pending_instances != 0 {
                        self.front_flush_instances();
                    }
                    if self.channel.front.in_instance_loop {
                        self.channel.front.in_instance_loop = false;
                        self.channel.front.instance_coalesce_ready = false;
                    }
                    let breaks_fast_draw = (flags & FLAG_FAST_DRAW_PARAM) == 0;
                    let groups = self.shared.groups[method];
                    let meta = self.shared.state_pack_meta[method];
                    if (flags & FLAG_KNOWN) == 0 {
                        self.named(Class::Threed, method);
                    }
                    if let Some(split) = self.shared.split() {
                        split.ring.state_write(meta, argument, breaks_fast_draw, groups);
                    }
                    return;
                }
                ShadowRamControl::Passthrough => {
                    if crate::perf_counters::enabled() {
                        crate::perf_counters::FRONT.threed_fast.inc();
                    }
                    let slot = &mut maxwell_3d.regs.reg_array_fixed_mut()[method];
                    if *slot == argument {
                        if (flags & FLAG_KNOWN) == 0 {
                            self.named(Class::Threed, method);
                        }
                        return;
                    }
                    *slot = argument;
                    if self.channel.front.pending_instances != 0 {
                        self.front_flush_instances();
                    }
                    if self.channel.front.in_instance_loop {
                        self.channel.front.in_instance_loop = false;
                        self.channel.front.instance_coalesce_ready = false;
                    }
                    let breaks_fast_draw = (flags & FLAG_FAST_DRAW_PARAM) == 0;
                    let groups = self.shared.groups[method];
                    let meta = self.shared.state_pack_meta[method];
                    if (flags & FLAG_KNOWN) == 0 {
                        self.named(Class::Threed, method);
                    }
                    if let Some(split) = self.shared.split() {
                        split.ring.state_write(meta, argument, breaks_fast_draw, groups);
                    }
                    return;
                }
                _ => {}
            }
        }
        // Fast path for instance-loop methods (`FrontSkipsLoopWrite`, `maxwell_3d.cpp:2409-2416`):
        // skips identical `draw.end`, `vertex_buffer.first`, and `vertex_buffer.count` writes and
        // coalesces repeated macro `draw.begin(Subsequent)` writes before touching the split ring,
        // then handles non-skipped `DRAW_BEGIN`, `DRAW_END`, `VERTEX_BUFFER_FIRST`, and
        // `VERTEX_BUFFER_COUNT` inline without entering `front_threed_slow`.
        if (flags & FLAG_LOOP_METHOD) != 0 && !method_back_owned {
            let maxwell_3d = &self.channel.engines.maxwell_3d;
            let control = maxwell_3d.shadow_state.shadow_ram_control;
            if control != ShadowRamControl::Replay {
                let tracked =
                    matches!(control, ShadowRamControl::Track | ShadowRamControl::TrackWithFilter);
                let prev_reg = maxwell_3d.regs.reg_array_fixed()[method];
                let shadow_kept =
                    !tracked || maxwell_3d.shadow_state.reg_array_fixed()[method] == argument;
                if front_skips_loop_write(
                    &mut self.channel.front,
                    &maxwell_3d.dirty,
                    method,
                    argument,
                    prev_reg,
                    shadow_kept,
                    from_macro,
                ) {
                    if crate::perf_counters::enabled() {
                        crate::perf_counters::FRONT.threed_loop_skip.inc();
                    }
                    return;
                }
                match method {
                    VERTEX_BUFFER_FIRST | VERTEX_BUFFER_COUNT | DRAW_END => {
                        let maxwell_3d = &mut self.channel.engines.maxwell_3d;
                        if tracked {
                            maxwell_3d.shadow_state.reg_array_fixed_mut()[method] = argument;
                        }
                        maxwell_3d.regs.reg_array_fixed_mut()[method] = argument;
                        if self.channel.front.pending_instances != 0 {
                            self.front_flush_instances();
                        }
                        self.channel.front.draw_pending = true;
                        if let Some(split) = self.shared.split() {
                            split.ring.method(Class::Threed, method, argument, is_last_call);
                            let pos = split.ring.position();
                            split.writes.note_caches(pos);
                        }
                        return;
                    }
                    DRAW_BEGIN => {
                        let maxwell_3d = &mut self.channel.engines.maxwell_3d;
                        if tracked {
                            maxwell_3d.shadow_state.reg_array_fixed_mut()[method] = argument;
                        }
                        maxwell_3d.regs.reg_array_fixed_mut()[method] = argument;
                        if self.channel.front.pending_instances != 0 {
                            self.front_flush_instances();
                        }
                        let front = &mut self.channel.front;
                        let draw_reg = self.channel.engines.maxwell_3d.regs.draw;
                        let is_subsequent = draw_reg.instance_id() == draw::InstanceId::Subsequent;
                        front.instance_coalesce_ready = is_subsequent;
                        front.draw_pending = true;
                        if is_subsequent {
                            let topology = draw_reg.topology().0;
                            front.pending_instances_topology = argument & 0xffff;
                            front.in_instance_loop = true;
                            if let Some(split) = self.shared.split() {
                                split.ring.add_instances(topology);
                                let pos = split.ring.position();
                                split.writes.note_caches(pos);
                            }
                        } else {
                            front.in_instance_loop = false;
                            if let Some(split) = self.shared.split() {
                                split.ring.method(Class::Threed, method, argument, is_last_call);
                                let pos = split.ring.position();
                                split.writes.note_caches(pos);
                            }
                        }
                        return;
                    }
                    _ => {}
                }
            }
        }
        // Fast path for `INDEX_BUFFER_FIRST` (`0x5f7`), `INDEX_BUFFER_COUNT` (`0x5f8`),
        // `CLEAR_REPORT_VALUE` (`0x54c`), `RENDER_ENABLE_MODE` (`0x556`), and
        // `REPORT_SEMAPHORE_QUERY` (`0x6c3`) — together >96% of remaining executable 3D calls —
        // avoiding `front_threed_slow` and its 40-arm match in non-Replay mode (including clearing
        // stale `back_owned` status inline when a prior back macro touched the register).
        if matches!(
            method,
            INDEX_BUFFER_FIRST
                | INDEX_BUFFER_COUNT
                | reg_index::CLEAR_REPORT_VALUE
                | maxwell_3d::RENDER_ENABLE_MODE
                | REPORT_SEMAPHORE_QUERY
        ) {
            let control = self.channel.engines.maxwell_3d.shadow_state.shadow_ram_control;
            if control != ShadowRamControl::Replay {
                let tracked =
                    matches!(control, ShadowRamControl::Track | ShadowRamControl::TrackWithFilter);
                if method_back_owned {
                    self.channel.front.update_back_owned(method, Some(0), tracked.then_some(0));
                }
                let maxwell_3d = &mut self.channel.engines.maxwell_3d;
                if tracked {
                    maxwell_3d.shadow_state.reg_array_fixed_mut()[method] = argument;
                }
                maxwell_3d.regs.reg_array_fixed_mut()[method] = argument;
                if self.channel.front.pending_instances != 0 {
                    self.front_flush_instances();
                }
                match method {
                    INDEX_BUFFER_FIRST | INDEX_BUFFER_COUNT => {
                        self.channel.front.draw_pending = true;
                        if let Some(split) = self.shared.split() {
                            split.ring.method(Class::Threed, method, argument, is_last_call);
                            let pos = split.ring.position();
                            split.writes.note_caches(pos);
                        }
                    }
                    reg_index::CLEAR_REPORT_VALUE => {
                        self.channel.front.in_instance_loop = false;
                        self.channel.front.instance_coalesce_ready = false;
                        if let Some(split) = self.shared.split() {
                            split.ring.method(Class::Threed, method, argument, is_last_call);
                        }
                    }
                    maxwell_3d::RENDER_ENABLE_MODE => {
                        self.channel.front.in_instance_loop = false;
                        self.channel.front.instance_coalesce_ready = false;
                        let ov_back = has_back_owned
                            && self.channel.front.is_back_owned(reg_index::RENDER_ENABLE_OVERRIDE);
                        let regs = &self.channel.engines.maxwell_3d.regs;
                        let use_re = regs.render_enable_override
                            == maxwell_3d::render_enable::Override::UseRenderEnable;
                        let reads_mem = matches!(
                            regs.render_enable.mode,
                            maxwell_3d::render_enable::Mode::Conditional
                                | maxwell_3d::render_enable::Mode::IfEqual
                                | maxwell_3d::render_enable::Mode::IfNotEqual
                        );
                        if let Some(split) = self.shared.split() {
                            split.ring.method(Class::Threed, method, argument, is_last_call);
                            if (ov_back || use_re) && reads_mem {
                                let pos = split.ring.position();
                                split.writes.note_caches(pos);
                            }
                        }
                    }
                    _ => {
                        // REPORT_SEMAPHORE_QUERY
                        self.channel.front.in_instance_loop = false;
                        self.channel.front.instance_coalesce_ready = false;
                        let regs = &self.channel.engines.maxwell_3d.regs;
                        let query = regs.report_semaphore.query;
                        let operation = query.operation();
                        if matches!(
                            operation,
                            report_semaphore::Operation::Release
                                | report_semaphore::Operation::ReportOnly
                        ) {
                            let is_payload = QueryType(query.report().0) == QueryType::Payload;
                            let fence_flagged = operation == report_semaphore::Operation::Release
                                && query.short_query() != 0;
                            let landing = if is_payload && !fence_flagged {
                                Landing::Back
                            } else {
                                Landing::Fenced
                            };
                            let size = if query.short_query() != 0 { 4 } else { 16 };
                            let payload = is_payload.then_some(regs.report_semaphore.payload);
                            let wrote = Wrote::Semaphore {
                                at: regs.report_semaphore.address(),
                                size,
                                payload,
                                landing,
                                at_least: false,
                                mirror: false,
                            };
                            halves!(self, split, memory);
                            split.ring.method(Class::Threed, method, argument, is_last_call);
                            split.note(memory, wrote);
                        } else if let Some(split) = self.shared.split() {
                            split.ring.method(Class::Threed, method, argument, is_last_call);
                        }
                    }
                }
                return;
            }
        }
        // Ultra-fast path for `CONST_BUFFER_DATA..=CONST_BUFFER_DATA_END` writes emitted by macros
        // or single-word DMA (`maxwell_3d.cpp:2772-2790`).
        if (flags & FLAG_CB_DATA) != 0 && !method_back_owned {
            let cb_regs_back = has_back_owned
                && (reg_index::CONST_BUFFER..reg_index::CONST_BUFFER + 4)
                    .any(|r| self.channel.front.is_back_owned(r));
            let control = self.channel.engines.maxwell_3d.shadow_state.shadow_ram_control;
            if !cb_regs_back && control != ShadowRamControl::Replay {
                if crate::perf_counters::enabled() {
                    crate::perf_counters::FRONT.threed_cb_fast.inc();
                }
                self.front_flush_instances();
                let tracked =
                    matches!(control, ShadowRamControl::Track | ShadowRamControl::TrackWithFilter);
                let maxwell_3d = &mut self.channel.engines.maxwell_3d;
                maxwell_3d.regs.reg_array_fixed_mut()[method] = argument;
                if tracked {
                    maxwell_3d.shadow_state.reg_array_fixed_mut()[method] = argument;
                }
                let const_buffer = &mut maxwell_3d.regs.const_buffer;
                let base_offset = const_buffer.offset;
                let addr = const_buffer.address() + u64::from(base_offset);
                const_buffer.offset = base_offset.wrapping_add(4);
                let front = &mut self.channel.front;
                front.in_instance_loop = false;
                front.instance_coalesce_ready = false;
                let draw_pending = front.draw_pending;
                let space_id = self.channel.space;
                let page = addr & !0xfff;
                let page_off = addr & 0xfff;
                let cached = front.last_cb_page;
                let space = self.shared.spaces.get(&space_id);
                let serial = space.map_or(0, |s| self.shared.memory.changes(s));
                let Some(split) = self.shared.split.as_deref_mut() else { return };
                let slot = (method - CONST_BUFFER_DATA) as u8;
                split.ring.cb_data_write(slot, base_offset, argument, draw_pending);
                if page_off <= 0xffc
                    && cached.0 == space_id
                    && cached.1 == serial
                    && cached.2 == page
                {
                    let pos = split.ring.position();
                    split.writes.note(cached.3 + page_off, 4, pos);
                } else {
                    let memory = MemoryManager { space, memory: &self.shared.memory };
                    if page_off <= 0xffc
                        && let Some(device) = memory.gpu_to_cpu_address(page)
                    {
                        front.last_cb_page = (space_id, serial, page, device);
                        let pos = split.ring.position();
                        split.writes.note(device + page_off, 4, pos);
                    } else {
                        split.note(memory, Wrote::At(addr, 4));
                    }
                }
                return;
            }
        }
        // Fast path for `CB_BIND` (`bind_groups[stage].raw_config`): runs thousands of times per
        // frame without touching `front_threed_slow` or `SpaceMap::get` for `cb_bind`.
        if (flags & FLAG_BIND_GROUP) != 0
            && !method_back_owned
            && let Some(stage) = bind_group(method)
        {
            let cb_regs_back = has_back_owned
                && (reg_index::CONST_BUFFER..reg_index::CONST_BUFFER + 3)
                    .any(|r| self.channel.front.is_back_owned(r));
            let control = self.channel.engines.maxwell_3d.shadow_state.shadow_ram_control;
            if !cb_regs_back && control != ShadowRamControl::Replay {
                let map_serial = self.map_serial();
                let tracked =
                    matches!(control, ShadowRamControl::Track | ShadowRamControl::TrackWithFilter);
                let front = &mut self.channel.front;
                let maxwell_3d = &mut self.channel.engines.maxwell_3d;
                let prev_reg = maxwell_3d.regs.reg_array_fixed()[method];
                let prev_shadow = maxwell_3d.shadow_state.reg_array_fixed()[method];
                if tracked {
                    maxwell_3d.shadow_state.reg_array_fixed_mut()[method] = argument;
                }
                let slot = ((argument >> 4) & 0x1f) as usize;
                let buffer = ConstBufferInfo {
                    address: maxwell_3d.regs.const_buffer.address(),
                    size: maxwell_3d.regs.const_buffer.size,
                    enabled: (argument & 1) != 0,
                };
                if !front.draw_pending
                    && maxwell_3d.dirty.tables[0][method] == 0
                    && maxwell_3d.dirty.tables[1][method] == 0
                    && slot < MAX_CONST_BUFFERS
                    && maxwell_3d.is_same_bind(stage, slot, buffer, map_serial)
                    && prev_reg == argument
                    && prev_shadow == argument
                {
                    return;
                }
                maxwell_3d.regs.reg_array_fixed_mut()[method] = argument;
                if slot < MAX_CONST_BUFFERS {
                    let _ = maxwell_3d.is_new_bind(stage, slot, buffer, map_serial);
                }
                self.front_flush_instances();
                let front = &mut self.channel.front;
                let draw_pending = front.draw_pending;
                front.in_instance_loop = false;
                front.instance_coalesce_ready = false;
                if let Some(split) = self.shared.split() {
                    split.ring.cb_bind(stage, argument, draw_pending);
                }
                return;
            }
        }
        self.front_threed_slow(method, argument, is_last_call, flags, has_back_owned, from_macro);
    }

    #[inline(never)]
    fn front_threed_slow(
        &mut self,
        method: usize,
        argument: u32,
        is_last_call: bool,
        flags: u8,
        has_back_owned: bool,
        from_macro: bool,
    ) {
        if crate::perf_counters::enabled() {
            crate::perf_counters::FRONT.threed_slow.inc();
            crate::perf_counters::note_front_slow_method(method);
        }
        let class = Class::Threed;
        // Plain non-executable unknown 3D state write in Track / TrackWithFilter / Passthrough.
        if (flags & FLAG_EXECUTABLE) == 0
            && (!has_back_owned || !self.channel.front.is_back_owned(method))
        {
            let maxwell_3d = &mut self.channel.engines.maxwell_3d;
            let control = maxwell_3d.shadow_state.shadow_ram_control;
            match control {
                ShadowRamControl::Track | ShadowRamControl::TrackWithFilter => {
                    let reg_slot = &mut maxwell_3d.regs.reg_array_mut()[method];
                    let sh_slot = &mut maxwell_3d.shadow_state.reg_array_mut()[method];
                    if *reg_slot == argument && *sh_slot == argument {
                        self.named(class, method);
                        return;
                    }
                    *reg_slot = argument;
                    *sh_slot = argument;
                    self.front_flush_instances();
                    self.channel.front.in_instance_loop = false;
                    self.channel.front.instance_coalesce_ready = false;
                    let breaks_fast_draw = (flags & FLAG_FAST_DRAW_PARAM) == 0;
                    let groups = self.shared.groups[method];
                    let meta = self.shared.state_pack_meta[method];
                    self.named(class, method);
                    if let Some(split) = self.shared.split() {
                        split.ring.state_write(meta, argument, breaks_fast_draw, groups);
                    }
                    return;
                }
                ShadowRamControl::Passthrough => {
                    let slot = &mut maxwell_3d.regs.reg_array_mut()[method];
                    if *slot == argument {
                        self.named(class, method);
                        return;
                    }
                    *slot = argument;
                    self.front_flush_instances();
                    self.channel.front.in_instance_loop = false;
                    self.channel.front.instance_coalesce_ready = false;
                    let breaks_fast_draw = (flags & FLAG_FAST_DRAW_PARAM) == 0;
                    let groups = self.shared.groups[method];
                    let meta = self.shared.state_pack_meta[method];
                    self.named(class, method);
                    if let Some(split) = self.shared.split() {
                        split.ring.state_write(meta, argument, breaks_fast_draw, groups);
                    }
                    return;
                }
                _ => {}
            }
        }
        let bind_stage = if (flags & FLAG_BIND_GROUP) != 0 { bind_group(method) } else { None };
        let map_serial = if bind_stage.is_some() { self.map_serial() } else { 0 };
        let was_back_owned = has_back_owned && self.channel.front.is_back_owned(method);
        if was_back_owned {
            let control = self.channel.engines.maxwell_3d.shadow_state.shadow_ram_control;
            let back_shadow = self.channel.front.back_shadow[method];
            let mut clear_shadow =
                matches!(control, ShadowRamControl::Track | ShadowRamControl::TrackWithFilter);
            if control == ShadowRamControl::Replay && back_shadow != 0 {
                if let Some((reg, sh)) =
                    self.on_back("a back-macro shadow register", back_shadow, move |ctx| {
                        (
                            ctx.channel.engines.maxwell_3d.regs.reg_array()[method],
                            ctx.channel.engines.maxwell_3d.shadow_state.reg_array()[method],
                        )
                    })
                {
                    self.channel.engines.maxwell_3d.regs.reg_array_mut()[method] = reg;
                    self.channel.engines.maxwell_3d.shadow_state.reg_array_mut()[method] = sh;
                }
                clear_shadow = true;
            }
            self.channel.front.update_back_owned(method, Some(0), clear_shadow.then_some(0));
        }
        let maxwell_3d = &mut self.channel.engines.maxwell_3d;
        let prev_reg = maxwell_3d.regs.reg_array()[method];
        let prev_shadow = maxwell_3d.shadow_state.reg_array()[method];
        let value = maxwell_3d.process_shadow_ram(method, argument);
        let is_same_shadow = maxwell_3d.shadow_state.reg_array()[method] == prev_shadow;
        let shadow_kept = !was_back_owned && is_same_shadow;
        let is_same = shadow_kept && prev_reg == value;
        if (flags & FLAG_LOOP_METHOD) != 0
            && front_skips_loop_write(
                &mut self.channel.front,
                &maxwell_3d.dirty,
                method,
                value,
                prev_reg,
                shadow_kept,
                from_macro,
            )
        {
            return;
        }
        if let Some(stage) = bind_stage {
            // `FrontCbBind` (maxwell_3d.cpp:2318-2356): only early-skip a repeated bind when
            // no deferred draw is pending, dirty table entries for this register are both zero,
            // const_buffer regs are not back-owned, and both `regs` and `shadow_state` match.
            let front = &mut self.channel.front;
            let cb_back_owned = front.is_back_owned(reg_index::CONST_BUFFER)
                || front.is_back_owned(reg_index::CONST_BUFFER + 1)
                || front.is_back_owned(reg_index::CONST_BUFFER + 2);
            let slot = ((value >> 4) & 0x1f) as usize;
            let buffer = ConstBufferInfo {
                address: maxwell_3d.regs.const_buffer.address(),
                size: maxwell_3d.regs.const_buffer.size,
                enabled: (value & 1) != 0,
            };
            let dirty0 = maxwell_3d.dirty.tables[0][method];
            let dirty1 = maxwell_3d.dirty.tables[1][method];
            if !was_back_owned
                && !cb_back_owned
                && !front.draw_pending
                && dirty0 == 0
                && dirty1 == 0
                && slot < MAX_CONST_BUFFERS
                && maxwell_3d.is_same_bind(stage, slot, buffer, map_serial)
                && prev_reg == value
                && prev_shadow == value
            {
                return;
            }
            maxwell_3d.regs.reg_array_mut()[method] = value;
            if slot < MAX_CONST_BUFFERS {
                let _ = maxwell_3d.is_new_bind(stage, slot, buffer, map_serial);
            }
            self.front_flush_instances();
            let front = &mut self.channel.front;
            let draw_pending = front.draw_pending;
            front.in_instance_loop = false;
            front.instance_coalesce_ready = false;
            if let Some(split) = self.shared.split() {
                split.ring.cb_bind(stage, argument, draw_pending);
            }
            return;
        }
        maxwell_3d.regs.reg_array_mut()[method] = value;
        if (flags & FLAG_EXECUTABLE) == 0 {
            if is_same {
                if (flags & FLAG_KNOWN) == 0 {
                    self.named(class, method);
                }
                return;
            }
            self.front_flush_instances();
            self.channel.front.in_instance_loop = false;
            self.channel.front.instance_coalesce_ready = false;
            let breaks_fast_draw = (flags & FLAG_FAST_DRAW_PARAM) == 0;
            let groups = self.shared.groups[method];
            let meta = self.shared.state_pack_meta[method];
            if (flags & FLAG_KNOWN) == 0 {
                self.named(class, method);
            }
            if let Some(split) = self.shared.split() {
                split.ring.state_write(meta, value, breaks_fast_draw, groups);
            }
            return;
        }
        self.front_flush_instances();
        let front = &mut self.channel.front;
        let maxwell_3d = &mut self.channel.engines.maxwell_3d;
        if method == DRAW_BEGIN {
            let is_subsequent = ((value >> 26) & 3) == 1;
            front.instance_coalesce_ready = is_subsequent;
            if is_subsequent {
                front.pending_instances_topology = value & 0xffff;
            }
        } else if !matches!(
            method,
            DRAW_END
                | VERTEX_BUFFER_FIRST
                | VERTEX_BUFFER_COUNT
                | INDEX_BUFFER_FIRST
                | INDEX_BUFFER_COUNT
        ) {
            front.in_instance_loop = false;
            front.instance_coalesce_ready = false;
        }
        let regs = &mut maxwell_3d.regs;
        let mut wrote = None;
        match method {
            reg_index::SHADOW_RAM_CONTROL => {
                maxwell_3d.shadow_state.reg_array_mut()[method] = argument;
            }
            // The macros are the front's.
            maxwell_3d::LOAD_MME_INSTRUCTION_PTR => return self.shared.macros[0].clear_code(value),
            maxwell_3d::LOAD_MME_INSTRUCTION => return self.shared.add_code(0, value),
            maxwell_3d::LOAD_MME_START_ADDRESS => {
                let pointer = &mut regs.load_mme.start_address_ptr;
                let index = *pointer as usize;
                *pointer = pointer.wrapping_add(1);
                self.shared.bind_macro(0, index, value);
                return;
            }
            maxwell_3d::FALCON_4 => regs.shadow_scratch[0] = 1,
            CONST_BUFFER_DATA..=CONST_BUFFER_DATA_END => {
                let const_buffer = &mut regs.const_buffer;
                let base_offset = const_buffer.offset;
                let addr = const_buffer.address() + u64::from(base_offset);
                const_buffer.offset = base_offset.wrapping_add(4);
                let draw_pending = front.draw_pending;
                let space_id = self.channel.space;
                let page = addr & !0xfff;
                let page_off = addr & 0xfff;
                let cached = front.last_cb_page;
                let space = self.shared.spaces.get(&space_id);
                let serial = space.map_or(0, |s| self.shared.memory.changes(s));
                let Some(split) = self.shared.split.as_deref_mut() else { return };
                let slot = (method - CONST_BUFFER_DATA) as u8;
                split.ring.cb_data_write(slot, base_offset, value, draw_pending);
                if page_off <= 0xffc
                    && cached.0 == space_id
                    && cached.1 == serial
                    && cached.2 == page
                {
                    let pos = split.ring.position();
                    split.writes.note(cached.3 + page_off, 4, pos);
                } else {
                    let memory = MemoryManager { space, memory: &self.shared.memory };
                    if page_off <= 0xffc
                        && let Some(device) = memory.gpu_to_cpu_address(page)
                    {
                        front.last_cb_page = (space_id, serial, page, device);
                        let pos = split.ring.position();
                        split.writes.note(device + page_off, 4, pos);
                    } else {
                        split.note(memory, Wrote::At(addr, 4));
                    }
                }
                return;
            }
            DRAW_BEGIN => {
                let draw_reg = regs.draw;
                front.draw_pending = true;
                if draw_reg.instance_id() == draw::InstanceId::Subsequent {
                    front.in_instance_loop = true;
                    let topology = draw_reg.topology().0;
                    if let Some(split) = self.shared.split() {
                        split.ring.add_instances(topology);
                        let pos = split.ring.position();
                        split.writes.note_caches(pos);
                    }
                    return;
                }
                front.in_instance_loop = false;
                wrote = Some(Wrote::Caches);
            }
            REPORT_SEMAPHORE_QUERY => {
                // `FrontNoteReport` (maxwell_3d.cpp:2527-2554): a short release is fence-flagged,
                // a counter report lands once a fence ran, and 16-byte reports write +4/+8/+12.
                let query = regs.report_semaphore.query;
                let operation = query.operation();
                if matches!(
                    operation,
                    report_semaphore::Operation::Release | report_semaphore::Operation::ReportOnly
                ) {
                    let is_payload = QueryType(query.report().0) == QueryType::Payload;
                    let fence_flagged = operation == report_semaphore::Operation::Release
                        && query.short_query() != 0;
                    let landing =
                        if is_payload && !fence_flagged { Landing::Back } else { Landing::Fenced };
                    let size = if query.short_query() != 0 { 4 } else { 16 };
                    let payload = is_payload.then_some(regs.report_semaphore.payload);
                    wrote = Some(Wrote::Semaphore {
                        at: regs.report_semaphore.address(),
                        size,
                        payload,
                        landing,
                        at_least: false,
                        mirror: false,
                    });
                }
            }
            reg_index::INLINE_DATA => wrote = Some(uploaded(regs.reg_array())),
            maxwell_3d::RENDER_ENABLE_MODE => {
                // The upstream reference `FrontNoteWrites` (`maxwell_3d.cpp:3297-3309`): conditional rendering
                // reads from memory flush caches over the condition when active or when override
                // may have been set by a back-executed macro.
                let ov_back = front.is_back_owned(reg_index::RENDER_ENABLE_OVERRIDE);
                let use_re = regs.render_enable_override
                    == maxwell_3d::render_enable::Override::UseRenderEnable;
                let reads_mem = matches!(
                    regs.render_enable.mode,
                    maxwell_3d::render_enable::Mode::Conditional
                        | maxwell_3d::render_enable::Mode::IfEqual
                        | maxwell_3d::render_enable::Mode::IfNotEqual
                );
                if (ov_back || use_re) && reads_mem {
                    wrote = Some(Wrote::Caches);
                }
            }
            reg_index::SYNC_INFO => {
                let sync_point = regs.sync_info.sync_point();
                if let Some(split) = self.shared.split() {
                    split.ring.method(class, method, argument, is_last_call);
                    let pos = split.ring.position();
                    split.writes.note_shim_write(pos);
                    split.writes.note_syncpoint_increment(sync_point, pos);
                }
                return;
            }
            _ if is_only_sent(method) => {}
            // Draws, and what the draw manager makes them of.
            _ => {
                front.draw_pending = true;
                wrote = Some(Wrote::Caches);
            }
        }
        match wrote {
            None => {
                if let Some(split) = self.shared.split() {
                    split.ring.method(class, method, argument, is_last_call);
                }
            }
            Some(Wrote::Caches) => {
                if let Some(split) = self.shared.split() {
                    split.ring.method(class, method, argument, is_last_call);
                    let pos = split.ring.position();
                    split.writes.note_caches(pos);
                }
            }
            Some(wrote) => {
                halves!(self, split, memory);
                split.ring.method(class, method, argument, is_last_call);
                split.note(memory, wrote);
            }
        }
    }

    /// `FrontCallIncreasing` (`maxwell_3d.cpp:2584-2623`): hoists shadow RAM control, flags, and
    /// contiguous `CONST_BUFFER_DATA` batching out of the per-word loop on the split front.
    pub(crate) fn front_threed_increasing(
        &mut self,
        start_method: usize,
        args: &[u32],
        remaining: usize,
    ) {
        let len = args.len();
        if len == 0 {
            return;
        }
        let end_method = start_method + len;
        let control = self.channel.engines.maxwell_3d.shadow_state.shadow_ram_control;
        let has_back_owned = self.channel.front.has_any_back_owned();
        // Fast path for contiguous Increasing writes into `const_buffer.buffer[0..15]`.
        if start_method >= CONST_BUFFER_DATA
            && end_method <= CONST_BUFFER_DATA_END + 1
            && control != ShadowRamControl::Replay
        {
            let cb_back_owned = has_back_owned
                && ((reg_index::CONST_BUFFER..reg_index::CONST_BUFFER + 4)
                    .any(|r| self.channel.front.is_back_owned(r))
                    || (start_method..end_method).any(|r| self.channel.front.is_back_owned(r)));
            if !cb_back_owned {
                self.front_flush_instances();
                let tracked =
                    matches!(control, ShadowRamControl::Track | ShadowRamControl::TrackWithFilter);
                let maxwell_3d = &mut self.channel.engines.maxwell_3d;
                let regs_arr = maxwell_3d.regs.reg_array_mut();
                regs_arr[start_method..end_method].copy_from_slice(args);
                if tracked {
                    maxwell_3d.shadow_state.reg_array_mut()[start_method..end_method]
                        .copy_from_slice(args);
                }
                let const_buffer = &mut maxwell_3d.regs.const_buffer;
                let base_offset = const_buffer.offset;
                let bytes = len as u32 * 4;
                let addr = const_buffer.address() + u64::from(base_offset);
                const_buffer.offset = base_offset.wrapping_add(bytes);
                let front = &mut self.channel.front;
                let draw_pending = front.draw_pending;
                front.in_instance_loop = false;
                front.instance_coalesce_ready = false;
                let first_slot = (start_method - CONST_BUFFER_DATA) as u8;
                let space_id = self.channel.space;
                let page = addr & !0xfff;
                let page_off = addr & 0xfff;
                let cached = front.last_cb_page;
                let space = self.shared.spaces.get(&space_id);
                let serial = space.map_or(0, |s| self.shared.memory.changes(s));
                let Some(split) = self.shared.split.as_deref_mut() else { return };
                split.ring.cb_data_words(first_slot, base_offset, args, draw_pending);
                if page_off + u64::from(bytes) <= 0x1000
                    && cached.0 == space_id
                    && cached.1 == serial
                    && cached.2 == page
                {
                    let pos = split.ring.position();
                    split.writes.note(cached.3 + page_off, u64::from(bytes), pos);
                } else {
                    let memory = MemoryManager { space, memory: &self.shared.memory };
                    if page_off + u64::from(bytes) <= 0x1000
                        && let Some(device) = memory.gpu_to_cpu_address(page)
                    {
                        front.last_cb_page = (space_id, serial, page, device);
                        let pos = split.ring.position();
                        split.writes.note(device + page_off, u64::from(bytes), pos);
                    } else {
                        split.note(memory, Wrote::At(addr, u64::from(bytes)));
                    }
                }
                return;
            }
        }
        let last = len - 1;
        if matches!(
            control,
            ShadowRamControl::Track
                | ShadowRamControl::TrackWithFilter
                | ShadowRamControl::Passthrough
        ) {
            let tracked = control != ShadowRamControl::Passthrough;
            for (i, &arg) in args.iter().enumerate() {
                let m = start_method + i;
                if m >= NUM_REGS {
                    break;
                }
                let flags = self.shared.front_threed_flags[m];
                if (flags & (FLAG_EXECUTABLE | FLAG_KNOWN)) == FLAG_KNOWN
                    && (!has_back_owned || !self.channel.front.is_back_owned(m))
                {
                    let maxwell_3d = &mut self.channel.engines.maxwell_3d;
                    let reg_slot = &mut maxwell_3d.regs.reg_array_fixed_mut()[m];
                    if tracked {
                        let sh_slot = &mut maxwell_3d.shadow_state.reg_array_fixed_mut()[m];
                        if *reg_slot == arg && *sh_slot == arg {
                            continue;
                        }
                        *reg_slot = arg;
                        *sh_slot = arg;
                    } else {
                        if *reg_slot == arg {
                            continue;
                        }
                        *reg_slot = arg;
                    }
                    self.front_flush_instances();
                    self.channel.front.in_instance_loop = false;
                    self.channel.front.instance_coalesce_ready = false;
                    let breaks_fast_draw = (flags & FLAG_FAST_DRAW_PARAM) == 0;
                    let groups = self.shared.groups[m];
                    let meta = self.shared.state_pack_meta[m];
                    if let Some(split) = self.shared.split() {
                        split.ring.state_write(meta, arg, breaks_fast_draw, groups);
                    }
                    continue;
                }
                let is_last = remaining == 0 && i == last;
                self.front_threed(m, arg, is_last);
            }
            return;
        }
        for (i, &arg) in args.iter().enumerate() {
            let is_last = remaining == 0 && i == last;
            self.front_threed(start_method + i, arg, is_last);
        }
    }

    /// The same for several words. `false` when they have to come one by one.
    pub(crate) fn front_threed_words(
        &mut self,
        method: usize,
        words: &[u32],
        pending: usize,
    ) -> bool {
        let control = self.channel.engines.maxwell_3d.shadow_state.shadow_ram_control;
        let tracked =
            matches!(control, ShadowRamControl::Track | ShadowRamControl::TrackWithFilter);
        let wrote = match method {
            CONST_BUFFER_DATA..=CONST_BUFFER_DATA_END => {
                self.front_flush_instances();
                let maxwell_3d = &mut self.channel.engines.maxwell_3d;
                if let Some(&last) = words.last() {
                    if tracked {
                        maxwell_3d.shadow_state.reg_array_mut()[method] = last;
                    }
                    maxwell_3d.regs.reg_array_mut()[method] = last;
                }
                let const_buffer = &mut maxwell_3d.regs.const_buffer;
                let (offset, size) = (const_buffer.offset, words.len() as u32 * 4);
                const_buffer.offset = offset.wrapping_add(size);
                let size = size.min(const_buffer.size.saturating_sub(offset));
                self.channel.front.in_instance_loop = false;
                self.channel.front.instance_coalesce_ready = false;
                Wrote::At(const_buffer.address() + u64::from(offset), size.into())
            }
            reg_index::INLINE_DATA => {
                self.front_flush_instances();
                let maxwell_3d = &mut self.channel.engines.maxwell_3d;
                if let Some(&last) = words.last() {
                    if tracked {
                        maxwell_3d.shadow_state.reg_array_mut()[method] = last;
                    }
                    maxwell_3d.regs.reg_array_mut()[method] = last;
                }
                self.channel.front.in_instance_loop = false;
                self.channel.front.instance_coalesce_ready = false;
                uploaded(maxwell_3d.regs.reg_array())
            }
            reg_index::DRAW_INLINE_INDEX | INLINE_INDEX_2X16_EVEN | INLINE_INDEX_4X8_INDEX0
                if control != ShadowRamControl::Replay =>
            {
                self.front_flush_instances();
                let maxwell_3d = &mut self.channel.engines.maxwell_3d;
                // The upstream reference `FrontCallMultiMethod` (`maxwell_3d.cpp:2652-2690`): batch inline index
                // words into a single MultiMethod entry.
                if let Some(&last) = words.last() {
                    if tracked {
                        maxwell_3d.shadow_state.reg_array_mut()[method] = last;
                    }
                    maxwell_3d.regs.reg_array_mut()[method] = last;
                }
                self.channel.front.draw_pending = true;
                self.channel.front.in_instance_loop = false;
                self.channel.front.instance_coalesce_ready = false;
                Wrote::Caches
            }
            _ => return false,
        };
        self.send_words(Class::Threed, method, words, pending, wrote);
        true
    }

    fn send_words(
        &mut self,
        class: Class,
        method: usize,
        words: &[u32],
        pending: usize,
        wrote: Wrote,
    ) {
        halves!(self, split, memory);
        split.ring.multi_method(class, method, words, pending);
        split.note(memory, wrote);
    }

    /// `FinishFrontMacro`.
    pub(crate) fn end_of_macro(&mut self) {
        self.front_flush_instances();
        self.channel.front.in_instance_loop = false;
        self.channel.front.instance_coalesce_ready = false;
        match self.shared.split() {
            Some(split) if std::mem::take(&mut self.channel.front.draw_pending) => {
                split.ring.end_of_macro();
            }
            Some(_) => {}
            None => self.draw_deferred(false),
        }
    }

    /// `FrontCallMethod` of the compute class, for a method that is neither a macro nor loads one.
    pub(crate) fn front_compute(&mut self, method: usize, argument: u32, is_last_call: bool) {
        let registers = &mut self.channel.engines.kepler_compute.native_registers;
        self.channel.front.list_words.note_method(method, argument, registers);
        let is_same = std::mem::replace(&mut registers[method], argument) == argument;
        let wrote = match method {
            kepler_compute::REPORT_SEMAPHORE_D => {
                let operation = argument & 3;
                if operation == 0 || operation == 2 {
                    let address = u64::from(registers[0x6c0] & 0x1ff_ffff) << 32
                        | u64::from(registers[0x6c1]);
                    let is_reduction = argument >> 3 & 1 != 0;
                    let is_short = is_reduction || argument >> 28 & 1 != 0;
                    let size = if is_short { 4 } else { 16 };
                    let payload = (!is_reduction).then_some(registers[0x6c2]);
                    // The upstream reference `kepler_compute.cpp:2992`: reductions run in `SignalFence`
                    // (`FenceLanding() == Landing::Back` at Normal accuracy); only non-reduction
                    // 1-word reports are fence-flagged (`Landing::Fenced`).
                    let landing =
                        if is_reduction || !is_short { Landing::Back } else { Landing::Fenced };
                    Some(Wrote::Semaphore {
                        at: address,
                        size,
                        payload,
                        landing,
                        at_least: false,
                        mirror: false,
                    })
                } else {
                    None
                }
            }
            _ if is_launch(method, argument) => {
                return self.front_launch(method, argument, is_last_call);
            }
            kepler_compute::DATA_UPLOAD => {
                let wrote = uploaded(registers);
                return self.front_upload(&[argument], wrote, is_last_call, |ring| {
                    ring.method(Class::Compute, method, argument, is_last_call);
                });
            }
            kepler_compute::EXEC_UPLOAD => {
                let upload = engine_upload::Registers::of(registers);
                let wrote = uploaded(registers);
                let space = self.channel.space;
                halves!(self, split, memory);
                let kept = &mut self.channel.front.upload;
                match wrote {
                    Wrote::At(at, size) if upload.line_count == 1 => {
                        kept.begin(&split.eye(memory, space), at, size);
                    }
                    _ => kept.end(),
                }
                None
            }
            _ if is_same => return self.named_compute(method),
            _ => None,
        };
        halves!(self, split, memory);
        split.ring.method(Class::Compute, method, argument, is_last_call);
        if let Some(wrote) = wrote {
            split.note(memory, wrote);
        }
    }

    /// The same for several words. `false` when they have to come one by one.
    pub(crate) fn front_compute_words(
        &mut self,
        method: usize,
        words: &[u32],
        pending: usize,
    ) -> bool {
        let registers = &mut self.channel.engines.kepler_compute.native_registers;
        let (kepler_compute::DATA_UPLOAD, Some(&last)) = (method, words.last()) else {
            return false;
        };
        registers[method] = last;
        self.channel.front.list_words.note_upload(words.len());
        let wrote = uploaded(registers);
        self.front_upload(words, wrote, pending <= words.len(), |ring| {
            ring.multi_method(Class::Compute, method, words, pending);
        });
        true
    }

    /// `FrontNoteUpload`: words of the compute class's upload, which `send` sends.
    fn front_upload(
        &mut self,
        words: &[u32],
        wrote: Wrote,
        is_last: bool,
        send: impl FnOnce(&mut Front<BackState>),
    ) {
        let space = self.channel.space;
        halves!(self, split, memory);
        let kept = &mut self.channel.front.upload;
        match wrote {
            Wrote::At(at, size) => kept.check(&split.eye(memory, space), at, size),
            _ => kept.end(),
        }
        send(&mut split.ring);
        split.note(memory, wrote);
        match wrote {
            Wrote::At(at, size) => split.note_placed_writer(memory, at, size),
            Wrote::Anywhere => split.writes.note_writer(split.ring.position()),
            _ => {}
        }
        let mut launches = std::mem::take(&mut split.launches);
        kept.sent(&mut launches, &split.eye(memory, space), words, is_last);
        split.launches = launches;
    }

    /// `FrontInlineQmd`, and `Signal` for the methods that signal a QMD in memory.
    fn front_launch(&mut self, method: usize, argument: u32, is_last_call: bool) {
        let space = self.channel.space;
        let registers = &self.channel.engines.kepler_compute.native_registers;
        let inline = kepler_compute::inline_qmd(registers, method);
        let signal = match &inline {
            Some(inline) => inline.is_launched.then_some((inline.address, 3)),
            None => Some((kepler_compute::signalled_qmd(registers), argument)),
        };
        let semaphores = self.shared.semaphores.clone();
        halves!(self, split, memory);
        let mut device = None;
        if let Some(inline) = &inline {
            device = memory.gpu_to_cpu_address(inline.address);
            if !memory.is_fully_mapped_range(inline.address, 256) {
                split.ring.method(Class::Compute, method, argument, is_last_call);
                // If a mapping change is still queued on the back, the address may become mapped
                // by the time the back runs this inline QMD (upstream `kepler_compute.cpp:3070`).
                if !split.ring.ran(split.writes.last_mapping_change()) {
                    let pos = split.ring.position();
                    split.lose_launches();
                    split.writes.note_anywhere(pos);
                    split.writes.note_writer(pos);
                }
                return;
            }
        }
        split.maybe_take_over();
        // Hold publishing while sending and valuing the signal so the back cannot execute it
        // before the front reads guest memory (`GpuSplit::PublishHold`).
        split.ring.set_publish_hold(true);
        split.ring.method(Class::Compute, method, argument, is_last_call);
        if let Some(inline) = &inline {
            split.note(memory, Wrote::At(inline.address, 256));
            split.note_placed_writer(memory, inline.address, 256);
            if let Some(device) = device {
                let position = split.ring.position();
                split.launches.note_inline(memory, device, inline.qmd, position, &[]);
            }
        }
        let signalled = signal.map(|(address, argument)| {
            let qmd = inline.as_ref().map(|inline| &inline.qmd);
            split.signal(memory, space, address, argument, qmd)
        });
        let had_signal = signalled.is_some();
        if let Some(signalled) = signalled {
            split.waits.add(
                match &signalled {
                    SignalResult::Lost => "(launches that the front does not know)",
                    SignalResult::Waiting => "(launches waiting for earlier writes)",
                    SignalResult::Valued(Signalled { places: None, .. }) => {
                        "(launches that write anywhere)"
                    }
                    SignalResult::Valued(_) => "(launches with places)",
                },
                Duration::ZERO,
            );
            split.note_signalled(memory, &semaphores, signalled);
        }
        split.ring.set_publish_hold(false);
        if had_signal {
            // Publish compute QMD dispatches immediately so list-copy writers reach `draws` and
            // `GPURender` without sitting in an unpublished front batch.
            split.ring.publish();
        }
    }

    /// Methods of the classes that have no front in the C++: they are only noted (`NoteEngineWrites`).
    pub(crate) fn front_other(
        &mut self,
        class: Class,
        method: usize,
        words: &[u32],
        pending: usize,
    ) {
        for (i, &argument) in words.iter().enumerate() {
            let is_last_call = pending - i <= 1;
            let mut wrote = [None, None];
            match class {
                Class::Upload => {
                    let regs = &mut self.channel.engines.kepler_memory.regs;
                    if let Some(register) = regs.get_mut(method) {
                        *register = argument;
                    }
                    if method == kepler_compute::EXEC_UPLOAD {
                        let upload = engine_upload::Registers::of(regs);
                        let wrote = uploaded(regs);
                        let space = self.channel.space;
                        halves!(self, split, memory);
                        let kept = &mut self.channel.front.memory_upload;
                        match wrote {
                            Wrote::At(at, size) if upload.line_count == 1 => {
                                kept.begin(&split.eye(memory, space), at, size);
                            }
                            _ => kept.end(),
                        }
                    } else if method == kepler_compute::DATA_UPLOAD {
                        let wrote = uploaded(regs);
                        let space = self.channel.space;
                        let is_last = pending <= words.len();
                        halves!(self, split, memory);
                        let kept = &mut self.channel.front.memory_upload;
                        match wrote {
                            Wrote::At(at, size) => kept.check(&split.eye(memory, space), at, size),
                            _ => kept.end(),
                        }
                        split.ring.multi_method(class, method, words, pending);
                        split.note(memory, wrote);
                        if let Wrote::At(at, size) = wrote {
                            split.note_placed_writer(memory, at, size);
                        }
                        let mut launches = std::mem::take(&mut split.launches);
                        kept.sent(&mut launches, &split.eye(memory, space), words, is_last);
                        split.launches = launches;
                        return;
                    }
                }
                Class::Copy => {
                    let regs = &mut self.channel.engines.maxwell_dma.regs;
                    if regs.write_register(method, argument) && method == maxwell_dma::LAUNCH_DMA {
                        let launch_writes = maxwell_dma::writes_of_launch(regs);
                        let (dst_addr, dst_size) = launch_writes.destination;
                        let (sem_addr, sem_size) = launch_writes.semaphore;
                        let sem_payload = regs.semaphore.payload;
                        halves!(self, split, memory);
                        split.ring.method(class, method, argument, is_last_call);
                        if dst_size != 0 {
                            split.note(memory, Wrote::Caches);
                            split.note(memory, Wrote::At(dst_addr, dst_size));
                            split.note_placed_writer(memory, dst_addr, dst_size);
                        }
                        if sem_size != 0 {
                            split.note(
                                memory,
                                Wrote::Semaphore {
                                    at: sem_addr,
                                    size: sem_size,
                                    payload: Some(sem_payload),
                                    landing: Landing::Fenced,
                                    at_least: false,
                                    mirror: false,
                                },
                            );
                            split.note_placed_writer(memory, sem_addr, sem_size);
                        }
                        if dst_size != 0 || sem_size != 0 {
                            split.ring.publish();
                        }
                        continue;
                    }
                }
                Class::Twod => {
                    let regs = self.channel.engines.fermi_2d.regs.reg_array_mut();
                    if (fermi_2d::DST_FIRST..fermi_2d::DST_FIRST + fermi_2d::DST_WORDS)
                        .contains(&method)
                    {
                        regs[method] = argument;
                    } else if method == fermi_2d::SRC_Y0_HIGH {
                        let dst = self.channel.engines.fermi_2d.regs.dst;
                        wrote[0] = match fermi_2d::dst_write_range(&dst) {
                            Some((_, 0)) => None,
                            Some((at, size)) => {
                                wrote[1] = Some(Wrote::Caches);
                                Some(Wrote::At(at, size))
                            }
                            None => Some(Wrote::Anywhere),
                        };
                    }
                }
                _ => wrote[0] = Some(Wrote::Lists),
            }
            halves!(self, split, memory);
            split.ring.method(class, method, argument, is_last_call);
            wrote.into_iter().flatten().for_each(|wrote| split.note(memory, wrote));
        }
    }

    /// The channel's own methods. `false` for those that the front does alone.
    pub(crate) fn front_puller(&mut self, method: usize, argument: u32) -> bool {
        let regs = &self.channel.engines.puller;
        let mut wrote = [None, None];
        match method {
            method::SEMAPHORE_ADDRESS_HIGH
            | method::SEMAPHORE_ADDRESS_LOW
            | method::SEMAPHORE_SEQUENCE_PAYLOAD
            | method::SEMAPHORE_ADDR_LO..=method::SEMAPHORE_ACQUIRE
            | method::REF_CNT
            | method::SYNCPOINT_OPERATION
            | method::WAIT_FOR_IDLE
            | method::MEM_OP_B => {}
            method::SEMAPHORE_OPERATION if argument & 0xf == WRITE_LONG => {
                let address = u64::from(regs[method::SEMAPHORE_ADDRESS_HIGH]) << 32
                    | u64::from(regs[method::SEMAPHORE_ADDRESS_LOW]);
                let payload = Some(regs[method::SEMAPHORE_SEQUENCE_PAYLOAD]);
                let fenced = argument & (1 << 24) != 0;
                let size = if fenced { 4 } else { 16 };
                let landing = if fenced { Landing::Fenced } else { Landing::Back };
                let mirror = self
                    .shared
                    .semaphores
                    .semaphore_mirror(address)
                    .filter(|&m| !self.shared.semaphores.is_direct_release_word(m));
                wrote[0] = Some(Wrote::Semaphore {
                    at: address,
                    size,
                    payload,
                    landing,
                    at_least: false,
                    mirror: false,
                });
                wrote[1] = mirror.map(|at| Wrote::Semaphore {
                    at,
                    size,
                    payload,
                    landing,
                    at_least: false,
                    mirror: true,
                });
            }
            method::SEMAPHORE_RELEASE if argument & 7 == 1 => {
                let address = u64::from(regs[method::SEMAPHORE_ADDR_HI] & 0x1ff_ffff) << 32
                    | u64::from(regs[method::SEMAPHORE_ADDR_LO] & !3);
                let payload = regs[method::SEMAPHORE_PAYLOAD_LO];
                wrote[0] = Some(Wrote::Semaphore {
                    at: address,
                    size: 4,
                    payload: Some(payload),
                    landing: Landing::Fenced,
                    at_least: false,
                    mirror: false,
                });
            }
            _ => return false,
        }
        let space = self.shared.spaces.get(&self.channel.space);
        let memory = MemoryManager { space, memory: &self.shared.memory };
        if let Some(split) = self.shared.split.as_deref_mut() {
            split.ring.method(Class::Channel, method, argument, true);
            let pos = split.ring.position();
            let mut should_publish = false;
            for wrote in wrote.into_iter().flatten() {
                if matches!(wrote, Wrote::Semaphore { .. }) {
                    should_publish = true;
                }
                split.note(memory, wrote);
            }
            match method {
                method::SYNCPOINT_OPERATION if argument & 1 == 0 => {
                    // The upstream reference `puller.cpp:536`: syncpoint Acquire notes sync and fast-draw sync.
                    split.writes.note_sync(pos);
                    split.ring.fast_draw_sync();
                }
                method::SYNCPOINT_OPERATION => {
                    // The upstream reference `puller.cpp:544`: syncpoint Increment updates shim and syncpoint table.
                    split.writes.note_shim_write(pos);
                    split.writes.note_syncpoint_increment(argument >> 8, pos);
                    should_publish = true;
                }
                method::WAIT_FOR_IDLE => {
                    // The upstream reference `puller.cpp:814-816`: WaitForIdle flushes caches and notes sync.
                    split.writes.note_caches(pos);
                    split.writes.note_sync(pos);
                }
                method::MEM_OP_B => {
                    // The upstream reference `puller.cpp:829`: MemOpB invalidates GPU caches.
                    split.writes.note_caches(pos);
                }
                _ => {}
            }
            if should_publish {
                split.ring.publish();
            }
        }
        true
    }

    /// Returns the syncpoint ID if `address` falls inside this channel's syncpoint shim page.
    fn syncpoint_shim_id(&self, address: GPUVAddr) -> Option<u32> {
        let page = self.shared.spaces.get(&self.channel.space)?.syncpoints()?;
        let offset = address.checked_sub(page.0)?;
        (offset < 0x1000 && offset % 4 == 0).then_some((offset / 4) as u32)
    }

    /// Merges direct and mirrored queued writes for a semaphore word (filtering out writes that
    /// have already landed in memory via `InMemory`). Always considers `mirror_semaphores` because
    /// when `!diverted` a mirrored release writes directly into guest memory at `device`.
    fn merged_queued_write(split: &Split, device: DAddr) -> Option<super::writes::SemaphoreWrite> {
        let ran = split.ring.last_run();
        let fenced_landed = split.ring.fenced_landed();
        let mut queued = split.writes.semaphore(device, ran, fenced_landed);
        if let Some(mirrored) = split.writes.mirror_semaphore(device, ran, fenced_landed) {
            queued = match queued {
                None => Some(mirrored),
                Some(direct) => {
                    let mirror_newer = mirrored.position >= direct.position;
                    let (earlier, mut merged) =
                        if mirror_newer { (direct, mirrored) } else { (mirrored, direct) };
                    if !merged.fenced && earlier.fenced {
                        merged.known = false;
                        merged.fenced = true;
                    }
                    Some(merged)
                }
            };
        }
        queued
    }

    /// `GpuSplit::SettledWordAt`: determines the settled value of the semaphore word at `address`
    /// once the back runs queued writes, or `None` if an unsettled write/fence/placeholder prevents
    /// deciding without draining. Returns `(value, release_position_if_queued)`.
    fn settled_word_at(
        &self,
        address: GPUVAddr,
        device: DAddr,
    ) -> Result<(u32, Option<u64>), SettledUnsettled> {
        if !device.is_multiple_of(4) {
            return Err(SettledUnsettled::Unknown);
        }
        let split = self.shared.split.as_deref().ok_or(SettledUnsettled::Unknown)?;
        let ran = split.ring.last_run();
        if let Some(sp_id) = self.syncpoint_shim_id(address) {
            if !split.writes.syncpoint_increment_landed(sp_id, ran) {
                return Err(SettledUnsettled::Elsewhere);
            }
            let mut word = [0; 4];
            self.read_block_unsafe(address, &mut word);
            return Ok((u32::from_le_bytes(word), None));
        }
        if !split.writes.unnoted_releases_landed(ran) {
            return Err(SettledUnsettled::Unnoted);
        }
        let other_target = split.writes.other_target(device, 4);
        let queue_semaphore_page = self.shared.semaphores.in_semaphore_first_page(address);
        // The upstream reference `gpu_split.cpp:891-893`: outside queue semaphore first pages, 3D shader stores
        // (`last_any_write`) can also write the word through caches.
        let any_target = if queue_semaphore_page {
            other_target
        } else {
            other_target.max(split.writes.last_any_write()).min(split.ring.position())
        };
        let queued = Self::merged_queued_write(split, device);
        if let Some(q) = queued
            && (!q.known || q.at_least)
        {
            return Err(SettledUnsettled::Unknown);
        }
        let other_unsettled =
            !split.ring.ran(other_target) && queued.is_none_or(|q| q.position < other_target);
        let any_unsettled =
            !split.ring.ran(any_target) && queued.is_none_or(|q| q.position < any_target);
        let gpu_written = split.view.may_be_gpu_written(device, 4);
        if other_unsettled || any_unsettled || gpu_written {
            // The upstream reference `gpu_split.cpp:877-904`: expose both `cache_only` (so a non-matching word
            // returns `NotMet` immediately) AND `unsettled_target` (covering both `other_target`
            // and `any_target` so `WaitUntilOnEngine` waits on GPUBack without a full drain!).
            let unsettled_target = if gpu_written {
                0
            } else {
                let ot = if other_unsettled { other_target } else { 0 };
                let at = if any_unsettled { any_target } else { 0 };
                ot.max(at)
            };
            let cache_only = if !other_unsettled
                && !gpu_written
                && any_unsettled
                && queued.is_none_or(|q| !q.fenced)
            {
                match queued {
                    Some(q) => Some(q.payload),
                    None => {
                        let mut word = [0; 4];
                        self.read_block_unsafe(address, &mut word);
                        let guest = u32::from_le_bytes(word);
                        if is_placeholder(guest) {
                            None
                        } else {
                            Some(self.shared.semaphores.read(device, guest).unwrap_or(guest))
                        }
                    }
                }
            } else {
                None
            };
            return Err(SettledUnsettled::Writes { cache_only, unsettled_target });
        }
        if let Some(q) = queued {
            if q.fenced {
                return Err(SettledUnsettled::Fenced {
                    ran: split.ring.ran(q.position),
                    position: q.position,
                    payload: q.known.then_some(q.payload),
                });
            }
            return Ok((q.payload, Some(q.position)));
        }
        let mut word = [0; 4];
        self.read_block_unsafe(address, &mut word);
        let guest = u32::from_le_bytes(word);
        if is_placeholder(guest) {
            return Err(SettledUnsettled::Writes { cache_only: None, unsettled_target: 0 });
        }
        Ok((self.shared.semaphores.read(device, guest).unwrap_or(guest), None))
    }

    /// `CheckWithoutDrain` (puller.cpp:137-279): checks a semaphore acquire on the split front
    /// without draining unless an unsettled/unknown/fenced/GPU-written word requires a drain.
    pub(crate) fn front_check_acquire(
        &mut self,
        address: GPUVAddr,
        operation: u32,
        value: u32,
        resumed_poll: bool,
    ) -> AcquireCheck {
        if let Some(sp_id) = self.syncpoint_shim_id(address) {
            let Some(split) = self.shared.split.as_deref_mut() else {
                return AcquireCheck::Drain("a semaphore drain (no split)");
            };
            let Some(sp_pos) = split.writes.syncpoint_write_position(sp_id) else {
                return AcquireCheck::Drain("a semaphore drain (syncpoint shim)");
            };
            if sp_pos > split.ring.last_run() {
                let start = Instant::now();
                if split.ring.wait_until(sp_pos) {
                    split.waits.add("a syncpoint increment", start.elapsed());
                }
            }
            let mut word = [0; 4];
            self.read_block_unsafe(address, &mut word);
            return if matches(operation, value, u32::from_le_bytes(word)) {
                AcquireCheck::Met
            } else {
                AcquireCheck::NotMet
            };
        }
        let Some(device) = self.gpu_memory().gpu_to_cpu_address(address) else {
            self.shared.unknown("a channel waits where nothing is mapped".into());
            return AcquireCheck::Drain("a semaphore drain (unmapped)");
        };
        // Track whether a queued or promised release is coming for front sleep accounting.
        {
            let semaphores = &self.shared.semaphores;
            if let Some(split) = self.shared.split.as_deref() {
                let queued = Self::merged_queued_write(split, device);
                self.channel.front.is_coming =
                    queued.is_some() || semaphores.promised(device).is_some();
                self.channel.front.coming_position = queued.map_or(0, |q| q.position);
            }
        }
        // A word the buffer cache may hold newer than guest memory must be read through the back,
        // unless a known queued/promised monotonic release already satisfies this acquire with no
        // newer non-semaphore write behind it.
        let may_be_gpu_written = self
            .shared
            .split
            .as_deref()
            .is_none_or(|split| split.view.may_be_gpu_written(device, 4));
        if may_be_gpu_written {
            if operation == ACQUIRE_GEQUAL
                && let Some(split) = self.shared.split.as_deref()
            {
                if let Some(q) = Self::merged_queued_write(split, device)
                    && q.known
                    && matches(operation, value, q.payload)
                    && split.writes.other_target(device, 4) <= q.position
                {
                    return AcquireCheck::MetByQueued(q.position);
                }
                if self
                    .shared
                    .semaphores
                    .promised(device)
                    .is_some_and(|p| matches(operation, value, p))
                    && split.writes.other_target(device, 4) <= split.ring.last_run()
                {
                    return AcquireCheck::MetByQueued(split.ring.position());
                }
            }
            return AcquireCheck::Drain("a semaphore drain (gpu_written)");
        }
        let read_current = |this: &Self| -> Option<u32> {
            let mut word = [0; 4];
            this.read_block_unsafe(address, &mut word);
            let guest = u32::from_le_bytes(word);
            if let Some(mirrored) = this.shared.semaphores.read(device, guest) {
                return Some(mirrored);
            }
            (!is_placeholder(guest)).then_some(guest)
        };
        // ACQUIRE_EQUAL / ACQUIRE_MASK: word may go down, so use `SettledWordAt`.
        if operation != ACQUIRE_GEQUAL {
            return match self.settled_word_at(address, device) {
                Ok((word, release)) => {
                    if matches(operation, value, word) {
                        match release {
                            Some(pos) => AcquireCheck::MetByQueued(pos),
                            None => AcquireCheck::Met,
                        }
                    } else {
                        AcquireCheck::NotMet
                    }
                }
                Err(SettledUnsettled::Fenced { ran, position, payload }) => {
                    // A known queued fenced release whose exact payload already meets this
                    // acquire will land in FIFO order on the back before anything this channel
                    // queues next: pass via `MetByQueued(position)` (same as `ACQUIRE_GEQUAL`)
                    // so the producer channel cannot lap a suspended `ACQUIRE_EQUAL` waiter.
                    if payload.is_some_and(|p| matches(operation, value, p)) {
                        if ran
                            && read_current(self).is_some_and(|cur| matches(operation, value, cur))
                        {
                            AcquireCheck::Met
                        } else {
                            AcquireCheck::MetByQueued(position)
                        }
                    } else if resumed_poll {
                        // The upstream reference `puller.cpp:181-188`: on a resumed poll for a pending fenced
                        // release, publish and wait via the 1 ms valve / `Latched` without
                        // draining newer work.
                        if !ran && let Some(split) = self.shared.split() {
                            split.ring.publish();
                        }
                        AcquireCheck::NotMet
                    } else if read_current(self).is_some_and(|cur| matches(operation, value, cur)) {
                        AcquireCheck::Drain("a semaphore drain (equal_fenced)")
                    } else {
                        if !ran && let Some(split) = self.shared.split() {
                            split.ring.publish();
                        }
                        AcquireCheck::NotMet
                    }
                }
                Err(SettledUnsettled::Writes { cache_only, unsettled_target }) => {
                    if cache_only.is_some_and(|w| !matches(operation, value, w)) {
                        return AcquireCheck::NotMet;
                    }
                    // The upstream reference `puller.cpp:200-220`: wait only for the unsettled write target on
                    // GPUBack (no GPURender drain, no fence release) and re-check once.
                    if unsettled_target != 0 {
                        if let Some(split) = self.shared.split() {
                            let start = Instant::now();
                            if split.ring.wait_until(unsettled_target) {
                                split.waits.add("a semaphore write", start.elapsed());
                            }
                        }
                        let gpu_written = self
                            .shared
                            .split
                            .as_deref()
                            .is_none_or(|split| split.view.may_be_gpu_written(device, 4));
                        if !gpu_written
                            && let Ok((word, release)) = self.settled_word_at(address, device)
                        {
                            return if matches(operation, value, word) {
                                match release {
                                    Some(pos) => AcquireCheck::MetByQueued(pos),
                                    None => AcquireCheck::Met,
                                }
                            } else {
                                AcquireCheck::NotMet
                            };
                        }
                    }
                    if read_current(self).is_some_and(|cur| !matches(operation, value, cur)) {
                        if let Some(split) = self.shared.split() {
                            split.ring.publish();
                        }
                        AcquireCheck::NotMet
                    } else {
                        AcquireCheck::Drain("a semaphore drain (equal_writes)")
                    }
                }
                Err(_) => {
                    // If the current word in memory does not match yet, waiting without draining
                    // never passes early: `semaphores.on_write` / CPU polling / the 1 ms valve
                    // will wake and re-check once the release actually lands.
                    if read_current(self).is_some_and(|cur| !matches(operation, value, cur)) {
                        if let Some(split) = self.shared.split() {
                            split.ring.publish();
                        }
                        AcquireCheck::NotMet
                    } else {
                        AcquireCheck::Drain("a semaphore drain (equal_other)")
                    }
                }
            };
        }
        // ACQUIRE_GEQUAL: values only advance, check queued write, promises, then memory
        // (the upstream reference `puller.cpp:240-277`: direct-release words suppress mirrors upfront, so once the
        // back has run a queued release we fall straight through to memory without draining).
        let queued =
            self.shared.split.as_deref().and_then(|split| Self::merged_queued_write(split, device));
        if let Some(q) = queued {
            if q.known && matches(operation, value, q.payload) {
                return AcquireCheck::MetByQueued(q.position);
            }
            let ran = self.shared.split.as_deref().is_some_and(|split| split.ring.ran(q.position));
            if !ran {
                if q.known {
                    if !q.at_least {
                        if let Some(split) = self.shared.split() {
                            split.ring.publish();
                        }
                        return AcquireCheck::NotMet;
                    }
                    if read_current(self).is_some_and(|cur| matches(operation, value, cur)) {
                        return AcquireCheck::Met;
                    }
                }
                return AcquireCheck::Drain("a semaphore drain (gequal_unran)");
            }
            // Else a fenced release the back ran whose fence has yet to land decides nothing:
            // fall through to memory, as once it landed.
        }
        if self.shared.semaphores.promised(device).is_some_and(|p| matches(operation, value, p)) {
            let pos = self.shared.split.as_deref().map_or(0, |s| s.ring.position());
            return AcquireCheck::MetByQueued(pos);
        }
        match read_current(self) {
            Some(cur) if matches(operation, value, cur) => AcquireCheck::Met,
            Some(_) => AcquireCheck::NotMet,
            None => AcquireCheck::Drain("a semaphore drain (gequal_placeholder)"),
        }
    }

    /// Asynchronously publishes pending split work and kicks deferred flushes / pending fences
    /// without stalling the front thread (used by the 1 ms `NotMet` safety valve). Uses direct
    /// `View::request_render_flush` (`GpuSplit::RequestIdleHook`) when `GPURender` is active.
    pub(crate) fn front_kick_async(&mut self) {
        if let Some(split) = self.shared.split() {
            split.ring.publish();
            let flushed_render = split.view.request_render_flush();
            if !flushed_render {
                split.ring.urge(0, |back| {
                    back.gpu.shared.renderer.flush_deferred();
                    back.gpu.shared.renderer.kick_pending_fences();
                });
            }
        }
    }

    /// Single-round-trip drain on the back thread: waits for queued work, reads the semaphore word
    /// (flushing caches if needed), optionally releases/kicks pending fences if still unmet, and
    /// returns `(word, met)`.
    pub(crate) fn front_drain_and_check_semaphore(
        &mut self,
        address: GPUVAddr,
        operation: u32,
        value: u32,
        release_fences: Option<bool>,
        why: &'static str,
    ) -> (u32, bool) {
        let Some(split) = self.shared.split() else {
            let word = self.front_semaphore_word(address);
            return (word, matches(operation, value, word));
        };
        let after = split.ring.position();
        self.on_back(why, after, move |context| {
            let word = context.read_semaphore_word(address);
            if matches(operation, value, word) {
                return (word, true);
            }
            if let Some(force) = release_fences {
                if force {
                    context.release_fences(true);
                } else {
                    context.release_fences(false);
                    context.shared.renderer.kick_pending_fences();
                }
                let word = context.read_semaphore_word(address);
                return (word, matches(operation, value, word));
            }
            (word, false)
        })
        .unwrap_or_else(|| {
            let word = self.front_semaphore_word(address);
            (word, matches(operation, value, word))
        })
    }

    /// `ReadSemaphoreWord`, for a message.
    pub(crate) fn front_semaphore_word(&mut self, address: GPUVAddr) -> u32 {
        let mut word = [0; 4];
        self.read_block_unsafe(address, &mut word);
        u32::from_le_bytes(word)
    }

    /// `FrontDmaRead`: what a macro reads.
    pub(crate) fn front_read_for_macro(&mut self, source: GPUVAddr, count: usize) -> Vec<u32> {
        let size = count * 4;
        let overlaps_shim = self
            .shared
            .spaces
            .get(&self.channel.space)
            .and_then(|s| s.syncpoints())
            .is_some_and(|page| source < page.0 + 0x1000 && source + size as u64 > page.0);
        let runs = self.runs(source, size);
        let Some(split) = self.shared.split() else { return Vec::new() };
        let mut target = if overlaps_shim { split.writes.last_shim_write() } else { 0 };
        for (place, part) in runs.clone() {
            target = split.writes.target(place, part.len() as u64).max(target);
        }
        let start = Instant::now();
        if split.ring.wait_until(target) {
            split.waits.add("memory for a macro", start.elapsed());
        }
        let is_cached = runs.into_iter().any(|(place, part)| {
            let size = part.len() as u64;
            split.view.may_be_gpu_written(place, size) || split.view.may_hold_reports(place, size)
        });
        if is_cached {
            const WHAT: &str = "memory for a macro, which the caches have";
            let read = move |context: &mut Context<'_>| context.read_for_macro(source, count);
            let words = self.on_back(WHAT, target, read);
            return words.unwrap_or_else(|| vec![0; count]);
        }
        let mut words = vec![0u32; size / 4];
        if !self.read_block_unsafe(source, bytemuck::cast_slice_mut(&mut words)) {
            self.shared.unknown("a macro reads where nothing is mapped".into());
        }
        words
    }

    /// `FrontDmaWrite` and `FrontDmaReduction`: the back writes, and the front notes where.
    pub(crate) fn front_defer_write(
        &mut self,
        at: GPUVAddr,
        size: usize,
        f: impl FnOnce(&mut Context<'_>) + Send + 'static,
    ) {
        halves!(self, split, memory);
        split.defer(f);
        split.note(memory, Wrote::At(at, size as u64));
        split.note_placed_writer(memory, at, size as u64);
    }

    /// Attempts to read a GPU-written command list directly on the front thread via
    /// [`crate::renderer::View::try_read_gpu_written_command_list`] (matching the upstream reference
    /// `dma_pusher.cpp:1492-1565`) without suspending the channel or interrupting the back.
    fn try_read_front_gpu_written_list(&mut self, at: GPUVAddr, size: usize) -> FrontReadList {
        use crate::renderer::GpuWrittenList;
        let space = self.shared.spaces.get(&self.channel.space);
        let memory = MemoryManager { space, memory: &self.shared.memory };
        let Some(split) = self.shared.split.as_deref_mut() else {
            return FrontReadList::Unknown;
        };
        let bytes = size * 4;
        let mut out = vec![0u8; bytes];
        let end = at + bytes as u64;
        let mut chunk = at;
        let mut past_sync = false;
        while chunk < end {
            let chunk_end = end.min((chunk & !0xfff) + 0x1000);
            let Some(device) = memory.gpu_to_cpu_address(chunk) else {
                return FrontReadList::Unknown;
            };
            let part = &mut out[(chunk - at) as usize..(chunk_end - at) as usize];
            if split.view.may_be_gpu_written(device, part.len() as u64) {
                let mut tick = 0;
                let Some(mut where_at) = split.view.try_read_gpu_written_command_list(
                    device,
                    part,
                    past_sync,
                    Some(&mut tick),
                ) else {
                    return FrontReadList::Unknown;
                };
                if where_at == GpuWrittenList::NeedsSync {
                    let sync_target = split.writes.sync_position().min(split.ring.position());
                    let start = Instant::now();
                    if split.ring.wait_until(sync_target) {
                        split.waits.add("a list, until the back is there (sync)", start.elapsed());
                    }
                    past_sync = true;
                    let Some(retry) = split.view.try_read_gpu_written_command_list(
                        device,
                        part,
                        true,
                        Some(&mut tick),
                    ) else {
                        return FrontReadList::Unknown;
                    };
                    where_at = retry;
                }
                if where_at == GpuWrittenList::Pending {
                    self.shared.semaphores.wait_for_gpu_tick(tick);
                    match split.view.gpu_tick_status(tick) {
                        Some((true, _)) => {
                            let Some(retry) = split.view.try_read_gpu_written_command_list(
                                device,
                                part,
                                past_sync,
                                Some(&mut tick),
                            ) else {
                                return FrontReadList::Unknown;
                            };
                            where_at = retry;
                        }
                        Some((false, submitted)) => {
                            if !submitted && !split.view.request_render_flush() {
                                split.ring.request_flush();
                            }
                            return FrontReadList::Pending(tick);
                        }
                        None => return FrontReadList::Unknown,
                    }
                }
                match where_at {
                    GpuWrittenList::Copied => {}
                    GpuWrittenList::Synced => {
                        if !memory.read_block_unsafe(chunk, part) {
                            return FrontReadList::Unknown;
                        }
                    }
                    GpuWrittenList::Pending => return FrontReadList::Pending(tick),
                    GpuWrittenList::Unknown | GpuWrittenList::NeedsSync => {
                        return FrontReadList::Unknown;
                    }
                }
            } else if !memory.read_block_unsafe(chunk, part) {
                return FrontReadList::Unknown;
            }
            chunk = chunk_end;
        }
        FrontReadList::Words(crate::trace::words(&out))
    }

    /// The words of a list. `is_copied`: those from when it was handed in are right, unless the card or an image wrote there.
    /// `is_new`: nothing of it was done yet.
    pub(crate) fn front_list(
        &mut self,
        at: GPUVAddr,
        size: usize,
        is_copied: bool,
        is_new: bool,
    ) -> FrontList {
        let resumed = std::mem::take(&mut self.channel.front.resumed_list_read);
        if let Some(slot) = self.channel.front.list.take() {
            let answer = slot.lock().unwrap_or_else(PoisonError::into_inner).take();
            return match answer {
                Some(None) => FrontList::Copied,
                Some(Some(ListWords::Words(words))) => FrontList::Words(words),
                Some(Some(_)) => FrontList::Unmapped,
                None => {
                    self.channel.front.list = Some(slot);
                    FrontList::Later
                }
            };
        }
        let bytes = size * 4;
        let runs = self.runs(at, bytes);
        let id = self.channel.id;
        let Some(split) = self.shared.split() else { return FrontList::Unmapped };
        let last_run = split.ring.last_run();
        let check_writers = split.writes.has_synced_writers_pending(last_run);
        let (mut target, mut is_written, mut is_newer) = (0, false, false);
        let place = runs.whole(bytes);
        if let Some(place) = place {
            let len = bytes as u64;
            if check_writers {
                target = split.writes.list_target(place, len, last_run);
            }
            is_written = split.view.may_be_gpu_written(place, len);
            is_newer = split.view.may_be_newer_for_lists(place, len);
        } else {
            for (place, part) in runs.iter() {
                let len = part.len() as u64;
                if check_writers {
                    target = split.writes.list_target(place, len, last_run).max(target);
                }
                is_written |= split.view.may_be_gpu_written(place, len);
                is_newer |= split.view.may_be_newer_for_lists(place, len);
            }
        }
        let ran = target <= last_run;
        // A launch that is still to be done writes it. The words are copied behind it, too.
        let is_launched = !ran
            && place
                .is_some_and(|place| split.writes.is_launch_target(place, bytes as u64, last_run));
        if is_launched
            && is_new
            && let Some(words) = self.take_list_words(at, size)
        {
            return FrontList::Words(words);
        }
        // The upstream reference `dma_pusher.cpp:620-629` (`WaitForSyncedListWrites`): when a page is not yet
        // marked GPU-written (`!is_written`) but synced compute/copy writers overlap it, wait
        // inline for `target` and re-check the cache view.
        let Some(split) = self.shared.split() else { return FrontList::Unmapped };
        if !resumed && !is_written && !ran {
            let start = Instant::now();
            if split.ring.wait_until(target) {
                split.waits.add("a list, until the back is there (writers)", start.elapsed());
            }
            is_written = false;
            is_newer = false;
            if let Some(place) = place {
                let len = bytes as u64;
                is_written = split.view.may_be_gpu_written(place, len);
                is_newer = split.view.may_be_newer_for_lists(place, len);
            } else {
                for (place, part) in runs.iter() {
                    let len = part.len() as u64;
                    is_written |= split.view.may_be_gpu_written(place, len);
                    is_newer |= split.view.may_be_newer_for_lists(place, len);
                }
            }
        }
        if is_newer {
            // The upstream reference `dma_pusher.cpp:722`: try GPU list-word slot placeholders BEFORE waiting on
            // `WaitForListCopyWriters`, so culled/indirect dispatches never stall on `draws`.
            if is_new && let Some(words) = self.take_list_words(at, size) {
                return FrontList::Words(words);
            }
            // The upstream reference `dma_pusher.cpp:1496`: mark GPU-written command list pages directly on front.
            if let Some(split) = self.shared.split() {
                for (run_place, part) in runs.iter() {
                    let mut page = run_place & !0xfff;
                    let run_end = run_place + part.len() as u64;
                    while page < run_end {
                        if split.view.may_be_gpu_written(page, 0x1000) {
                            split.view.mark_command_list_page(page);
                        }
                        page += 0x1000;
                    }
                }
            }
            // The upstream reference `dma_pusher.cpp:1507-1509` (`WaitForListCopyWriters`): skipped when resuming
            // after `PendingTick`, since this list's writer already ran before suspension.
            let copy_target = if resumed {
                0
            } else {
                let Some(split) = self.shared.split() else { return FrontList::Unmapped };
                let ran_now = split.ring.last_run();
                let mut writers = target;
                if let Some(place) = place {
                    writers = writers.max(split.writes.writer_target(place, bytes as u64, ran_now));
                } else {
                    for (place, part) in runs.iter() {
                        writers = writers.max(split.writes.writer_target(
                            place,
                            part.len() as u64,
                            ran_now,
                        ));
                    }
                }
                writers.min(split.ring.position())
            };
            let Some(split) = self.shared.split() else { return FrontList::Unmapped };
            if copy_target > split.ring.last_run() {
                let start = Instant::now();
                if split.ring.wait_until(copy_target) {
                    split.waits.add("a list, until the back is there (copies)", start.elapsed());
                }
            }
            if let Some(words) =
                self.shared.split().and_then(|split| split.kept_list_runs(&runs, size))
            {
                return FrontList::Words(words);
            }
            match self.try_read_front_gpu_written_list(at, size) {
                FrontReadList::Words(words) => return FrontList::Words(words),
                FrontReadList::Pending(tick) => {
                    self.channel.front.why = "a list copy on the card";
                    return FrontList::PendingTick(tick);
                }
                FrontReadList::Unknown => {}
            }
            let Some(split) = self.shared.split() else { return FrontList::Unmapped };
            self.channel.front.why = "a list that the card wrote";
            let slot = ListSlot::default();
            let read =
                ListRead { channel: id, at, size, is_copied, slot: slot.clone(), tick: None };
            split.ring.urge(copy_target, move |back| back.read_list(read));
            self.channel.front.list = Some(slot);
            return FrontList::Later;
        }
        // Its page has the game's own words again, but the snapshot can be from before.
        if is_copied && !is_written {
            return FrontList::Copied;
        }
        let mut words = vec![0u32; size];
        match self.read_block_unsafe(at, bytemuck::cast_slice_mut(&mut words)) {
            true => FrontList::Words(words),
            false => FrontList::Unmapped,
        }
    }

    /// Whether the back has the words that the channel waits for.
    pub(crate) fn has_front_list(&self) -> bool {
        let slot = self.channel.front.list.as_ref();
        slot.is_none_or(|slot| slot.lock().unwrap_or_else(PoisonError::into_inner).is_some())
    }

    /// Says so when a compute method has no name, as [`Context::named`] does for those that are sent.
    fn named_compute(&mut self, method: usize) {
        if !kepler_compute::is_plain(method) {
            return;
        }
        self.named(Class::Compute, method);
    }
}

/// Why [`Context::settled_word_at`] could not settle a semaphore word on the front.
enum SettledUnsettled {
    Unknown,
    Elsewhere,
    Unnoted,
    Writes { cache_only: Option<u32>, unsettled_target: u64 },
    Fenced { ran: bool, position: u64, payload: Option<u32> },
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn front_skips_loop_write_skips_same_value_loop_writes_and_coalesces_macro_instances() {
        let mut front = ChannelFront::default();
        let dirty = maxwell_3d::DirtyState::default();
        let first_draw = 4u32; // topology = Triangles, instance_id = First (0)
        let subsequent_draw = 4u32 | (1 << 26); // topology = Triangles, instance_id = Subsequent (1)

        // First draw leaves instance loop and is never skipped.
        assert!(!front_skips_loop_write(&mut front, &dirty, DRAW_BEGIN, first_draw, 0, true, true));
        assert!(!front.in_instance_loop);

        // DRAW_END outside an instance loop is never skipped even with identical value.
        assert!(!front_skips_loop_write(&mut front, &dirty, DRAW_END, 0, 0, true, true));

        // First DRAW_BEGIN(Subsequent) enters the instance loop and is sent (prev_reg differs).
        assert!(!front_skips_loop_write(
            &mut front,
            &dirty,
            DRAW_BEGIN,
            subsequent_draw,
            first_draw,
            true,
            true,
        ));
        assert!(front.in_instance_loop);
        front.instance_coalesce_ready = true;
        front.pending_instances_topology = subsequent_draw & 0xffff;

        // Same-value DRAW_END, VERTEX_BUFFER_FIRST, and VERTEX_BUFFER_COUNT are skipped.
        assert!(front_skips_loop_write(&mut front, &dirty, DRAW_END, 0, 0, true, true));
        assert!(front_skips_loop_write(
            &mut front,
            &dirty,
            VERTEX_BUFFER_FIRST,
            12,
            12,
            true,
            true
        ));
        assert!(front_skips_loop_write(
            &mut front,
            &dirty,
            VERTEX_BUFFER_COUNT,
            36,
            36,
            true,
            true
        ));
        // Changed values are not skipped.
        assert!(!front_skips_loop_write(&mut front, &dirty, DRAW_END, 1, 0, true, true));
        assert!(!front_skips_loop_write(
            &mut front,
            &dirty,
            VERTEX_BUFFER_COUNT,
            48,
            36,
            true,
            true
        ));
        // Unkept shadow RAM is never skipped.
        assert!(!front_skips_loop_write(&mut front, &dirty, DRAW_END, 0, 0, false, true));

        // Repeated macro DRAW_BEGIN(Subsequent) with identical value coalesces into pending_instances.
        assert!(front_skips_loop_write(
            &mut front,
            &dirty,
            DRAW_BEGIN,
            subsequent_draw,
            subsequent_draw,
            true,
            true,
        ));
        assert!(front_skips_loop_write(
            &mut front,
            &dirty,
            DRAW_BEGIN,
            subsequent_draw,
            subsequent_draw,
            true,
            true,
        ));
        assert_eq!(front.pending_instances, 2);

        // Non-macro DRAW_BEGIN(Subsequent) does not coalesce into pending_instances.
        assert!(!front_skips_loop_write(
            &mut front,
            &dirty,
            DRAW_BEGIN,
            subsequent_draw,
            subsequent_draw,
            true,
            false,
        ));
        assert_eq!(front.pending_instances, 2);

        // Inline index / vertex-array draw methods clear `in_instance_loop`.
        assert!(!front_skips_loop_write(
            &mut front,
            &dirty,
            reg_index::DRAW_INLINE_INDEX,
            7,
            7,
            true,
            true,
        ));
        assert!(!front.in_instance_loop);
        assert!(!front_skips_loop_write(&mut front, &dirty, DRAW_END, 0, 0, true, true));
    }
}
