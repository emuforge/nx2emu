//! `video_core/nx2_render_view` (.h,.cpp) (upstream reference): GPURender's copy of each channel's 3D
//! registers (the view), fed by what the GPU back sends at every draw.
//!
//! The back notes the words its engine writes (`process_dirty_registers`, `store_state_registers`)
//! and the constant buffers it binds (`process_cb_bind`). Each draw packs those words and bindings
//! by value, the engine hint and macro mode when they change, the draw values, and the forwarded
//! dirty flags raised and cleared since the previous draw.
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#![allow(missing_docs, reason = "the names and the shape are those of the C++ file")]

use std::sync::atomic::{AtomicU64, Ordering};

use crate::dirty_flags::{self, Flags};
use crate::engines::draw_manager::DrawMode;
use crate::engines::maxwell_3d::{
    self, EngineHint, IndexBuffer, MAX_CONST_BUFFERS, MAX_SHADER_STAGE, Maxwell3D, NUM_CB_DATA,
    NUM_REGS, PrimitiveTopology, VertexBuffer, reg_index,
};
use crate::memory_manager::GPUVAddr;

/// Number of 64-bit words in register masks (`NUM_REGS / 64`).
pub const MASK_WORDS: usize = NUM_REGS / 64;
/// Bitmask covering every register in `Maxwell3D::regs`.
pub type KeyMaskArray = [u64; MASK_WORDS];

const NUM_VERTEX_ARRAYS: usize = 32;

/// The words a draw reads, one bit per register: excludes back-only/unread control registers
/// (constant buffer setup/data/binds, semaphore reports, upload/DMA/syncpoint triggers, falcon,
/// shadow scratch, draw-range words sent via `Packet::draw`, and unread unknown register `0x3e0`).
pub const WATCH_MASK: KeyMaskArray = {
    let mut mask = [u64::MAX; MASK_WORDS];
    const fn unwatch(mask: &mut KeyMaskArray, first: usize, count: usize) {
        let mut i = first;
        while i < first + count && i < NUM_REGS {
            mask[i / 64] &= !(1_u64 << (i % 64));
            i += 1;
        }
    }
    unwatch(&mut mask, reg_index::UPLOAD, 14);
    unwatch(
        &mut mask,
        reg_index::INLINE_DRAW,
        size_of::<maxwell_3d::InlineDraw>() / size_of::<u32>(),
    );
    unwatch(&mut mask, reg_index::SYNC_INFO, 1);
    // MME DMA address/RAM/triggers (`macro_engine.rs` only, inside `TransformFeedback::_pad0`).
    unwatch(&mut mask, 0x154, 9);
    // Native C597/C797 vertex stream byte counts (`BufferCache` only, inside `TransformFeedback::_pad0`).
    unwatch(&mut mask, 0x600 / 4, NUM_VERTEX_ARRAYS * 2);
    unwatch(&mut mask, 0x3e0, 1);
    unwatch(&mut mask, reg_index::VERTEX_BUFFER, size_of::<VertexBuffer>() / size_of::<u32>());
    unwatch(&mut mask, reg_index::VERTEX_ID_BASE, 1);
    unwatch(&mut mask, reg_index::GLOBAL_BASE_VERTEX_INDEX, 1);
    unwatch(&mut mask, reg_index::GLOBAL_BASE_INSTANCE_INDEX, 1);
    unwatch(&mut mask, reg_index::CLEAR_REPORT_VALUE, 1);
    unwatch(&mut mask, reg_index::RENDER_ENABLE, 3);
    unwatch(&mut mask, reg_index::INDEX_BUFFER, size_of::<IndexBuffer>() / size_of::<u32>());
    unwatch(&mut mask, reg_index::DRAW, size_of::<maxwell_3d::Draw>() / size_of::<u32>());
    unwatch(&mut mask, reg_index::DRAW_AUTO_STRIDE, 1);
    unwatch(&mut mask, reg_index::DRAW_AUTO_BYTE_COUNT, 1);
    unwatch(&mut mask, reg_index::REPORT_SEMAPHORE, 4);
    // `GPURender` reads `vertex_streams[i].raw` (stride/enable) and `.frequency`, never the
    // GPU buffer start/limit addresses already resolved by `BufferCache` on `draws`.
    let mut stream = 0;
    while stream < NUM_VERTEX_ARRAYS {
        unwatch(&mut mask, reg_index::VERTEX_STREAMS + stream * 4 + 1, 2);
        stream += 1;
    }
    unwatch(&mut mask, reg_index::VERTEX_STREAM_LIMITS, NUM_VERTEX_ARRAYS * 2);
    // `GPURender` only reads `pipelines[i].raw`, `.offset`, and `.reserved[0..2]` (shader VA).
    let mut stage = 0;
    while stage < maxwell_3d::MAX_SHADER_PROGRAM {
        let base =
            reg_index::PIPELINES + stage * (size_of::<maxwell_3d::Pipeline>() / size_of::<u32>());
        unwatch(&mut mask, base + 2, 3); // reserved_a, register_count, binding_group
        unwatch(&mut mask, base + 7, 9); // reserved[2..4], _pad0[0..7]
        stage += 1;
    }
    unwatch(&mut mask, reg_index::CONST_BUFFER, 4);
    unwatch(&mut mask, maxwell_3d::CONST_BUFFER_DATA, NUM_CB_DATA);
    unwatch(&mut mask, 0x904, 1);
    unwatch(&mut mask, 0x90c, 1);
    unwatch(&mut mask, 0x914, 1);
    unwatch(&mut mask, 0x91c, 1);
    unwatch(&mut mask, 0x924, 1);
    unwatch(&mut mask, reg_index::FALCON, 32);
    unwatch(&mut mask, reg_index::SHADOW_SCRATCH, 0x100);
    mask
};

/// The watched words a pipeline key can read: all but those that only parameterize a draw (its
/// range, base vertex and instance, index buffer) or the next constant buffer bind. The draw
/// method's words carry the topology, which the lookup's caller compares itself.
pub const KEY_MASK: KeyMaskArray = {
    let mut mask = WATCH_MASK;
    const fn unset(mask: &mut KeyMaskArray, first: usize, count: usize) {
        let mut i = first;
        while i < first + count && i < NUM_REGS {
            mask[i / 64] &= !(1_u64 << (i % 64));
            i += 1;
        }
    }
    unset(&mut mask, reg_index::DRAW, size_of::<maxwell_3d::Draw>() / size_of::<u32>());
    unset(&mut mask, reg_index::VERTEX_BUFFER, size_of::<VertexBuffer>() / size_of::<u32>());
    unset(&mut mask, reg_index::INDEX_BUFFER, size_of::<IndexBuffer>() / size_of::<u32>());
    unset(&mut mask, reg_index::VERTEX_ID_BASE, 1);
    unset(&mut mask, reg_index::GLOBAL_BASE_VERTEX_INDEX, 1);
    unset(&mut mask, reg_index::GLOBAL_BASE_INSTANCE_INDEX, 1);
    unset(&mut mask, reg_index::CONST_BUFFER, 3);
    mask
};

/// Dirty flags forwarded to GPURender: all except `NullEntry`, `IndexBuffer`, and
/// `VertexBuffer0..=VertexBuffer31`.
pub const FORWARDED: Flags = {
    let mut flags = Flags::ALL;
    flags.clear(dirty_flags::NullEntry as usize);
    flags.clear(dirty_flags::IndexBuffer as usize);
    let mut i = 0;
    while i < NUM_VERTEX_ARRAYS {
        flags.clear(dirty_flags::VertexBuffer0 as usize + i);
        i += 1;
    }
    flags
};

/// Registers that HLE draw/clear macros may store without `process_dirty_registers`: compared on
/// each packet instead of noted. All draw-parameter registers (`VERTEX_ID_BASE`, `GLOBAL_BASE_*`,
/// `DRAW`, `DRAW_AUTO_*`) are unwatched because their values are carried in [`DrawValues`].
const HLE_WORDS: [u32; 1] = [reg_index::CLEAR_SURFACE as u32];

/// Whether register `index` is watched by the render view.
#[must_use]
#[inline]
pub const fn watched(index: u32) -> bool {
    let idx = index as usize;
    idx < NUM_REGS && ((WATCH_MASK[idx / 64] >> (idx % 64)) & 1) != 0
}

/// Whether register `index` is in the default pipeline [`KEY_MASK`].
#[must_use]
#[inline]
pub const fn in_default_key_mask(index: u32) -> bool {
    let idx = index as usize;
    idx < NUM_REGS && ((KEY_MASK[idx / 64] >> (idx % 64)) & 1) != 0
}

/// Forwarded dirty flag mask.
#[must_use]
#[inline]
pub const fn forwarded() -> &'static Flags {
    &FORWARDED
}

/// Must-be-0 verification counters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum Check {
    ViewWords = 0,
    ViewFlags = 1,
    ViewDraw = 2,
    ViewPools = 3,
    ViewValues = 4,
    BuildPipeline = 5,
    BuildImageViews = 6,
    BuildDynamic = 7,
    BuildDescriptors = 8,
    BuildRenderTargets = 9,
}

const CHECK_COUNT: usize = 10;
static NOTED: [AtomicU64; CHECK_COUNT] = [const { AtomicU64::new(0) }; CHECK_COUNT];
static COMPARED: AtomicU64 = AtomicU64::new(0);

pub fn note_check(check: Check, detail: &str) {
    let count = NOTED[check as usize].fetch_add(1, Ordering::Relaxed);
    if count < 8 {
        crate::log::error(format_args!("Render view verify: {check:?} differs: {detail}"));
    }
}

#[must_use]
pub fn noted(check: Check) -> u64 {
    NOTED[check as usize].load(Ordering::Relaxed)
}

#[must_use]
pub fn compared() -> u64 {
    COMPARED.load(Ordering::Relaxed)
}

pub fn reset_for_test() {
    for count in &NOTED {
        count.store(0, Ordering::Relaxed);
    }
    COMPARED.store(0, Ordering::Relaxed);
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RegPair {
    pub index: u32,
    pub value: u32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DrawValues {
    pub topology: PrimitiveTopology,
    pub draw_mode: DrawMode,
    pub draw_indexed: u32,
    pub draw_element_count: u32,
    pub base_index: u32,
    pub vertex_buffer: VertexBuffer,
    pub index_buffer: IndexBuffer,
    pub base_instance: u32,
    pub instance_count: u32,
    pub drawn_instances: u32,
}

impl Default for DrawValues {
    fn default() -> Self {
        Self {
            topology: PrimitiveTopology(0),
            draw_mode: DrawMode::General,
            draw_indexed: 0,
            draw_element_count: 0,
            base_index: 0,
            vertex_buffer: bytemuck::Zeroable::zeroed(),
            index_buffer: bytemuck::Zeroable::zeroed(),
            base_instance: 0,
            instance_count: 0,
            drawn_instances: 0,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BindValue {
    pub stage: u8,
    pub slot: u8,
    pub enabled: u8,
    pub size: u32,
    pub address: GPUVAddr,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EngineValues {
    pub engine_state: EngineHint,
    pub native: bool,
}

/// Consumed and cleared dirty flags, allocated only in non-`events` (verify) mode so steady-state
/// unlent `Packet`s stay 504 bytes smaller in `RenderSlot`.
#[derive(Clone, Debug)]
struct DiffFlags {
    consumed: Flags,
    cleared: Flags,
}

impl Default for DiffFlags {
    fn default() -> Self {
        Self { consumed: Flags::ZERO, cleared: Flags::ZERO }
    }
}

/// One draw's update of the render view, by value. Reused across ring slots via [`Packet::clear`]
/// and [`Writes::pack_into`] so steady-state draws allocate nothing.
#[derive(Clone, Debug)]
pub struct Packet {
    /// Whole register file, populated only when the view starts over.
    pub seed: Vec<u32>,
    pub words: Vec<RegPair>,
    pub binds: Vec<BindValue>,
    pub raised: Flags,
    pub draw: DrawValues,
    pub values: EngineValues,
    pub has_values: bool,
    /// `None` in `events` (unlend) mode where `consumed` and `cleared` are unused.
    diff: Option<Box<DiffFlags>>,
}

impl Default for Packet {
    fn default() -> Self {
        Self {
            seed: Vec::new(),
            words: Vec::with_capacity(32),
            binds: Vec::with_capacity(8),
            raised: Flags::ZERO,
            draw: DrawValues::default(),
            values: EngineValues::default(),
            has_values: false,
            diff: None,
        }
    }
}

impl Packet {
    /// Resets the packet while keeping its vector capacities for slot reuse.
    #[inline]
    pub fn clear(&mut self) {
        self.seed.clear();
        self.words.clear();
        self.binds.clear();
        self.raised = Flags::ZERO;
        self.draw = DrawValues::default();
        self.values = EngineValues::default();
        self.has_values = false;
        self.diff = None;
    }

    /// Lean reset used by [`Writes::pack_into`] where `raised` and `draw` are overwritten.
    #[inline]
    fn reset_for_pack(&mut self) {
        self.seed.clear();
        self.words.clear();
        self.binds.clear();
        self.has_values = false;
    }
}

#[inline]
fn draw_of(engine: &Maxwell3D) -> DrawValues {
    let state = &engine.draw_manager.draw_state;
    DrawValues {
        topology: state.topology,
        draw_mode: state.draw_mode,
        draw_indexed: u32::from(state.draw_indexed),
        draw_element_count: state.draw_element_count,
        base_index: state.base_index,
        vertex_buffer: state.vertex_buffer,
        index_buffer: state.index_buffer,
        base_instance: state.base_instance,
        instance_count: state.instance_count,
        drawn_instances: state.drawn_instances,
    }
}

#[inline]
fn values_of(engine: &Maxwell3D) -> EngineValues {
    EngineValues { engine_state: engine.engine_state, native: true }
}

#[inline]
fn bind_of(engine: &Maxwell3D, stage: usize, slot: usize) -> BindValue {
    let info = engine.state.shader_stages[stage].const_buffers[slot];
    BindValue {
        stage: stage as u8,
        slot: slot as u8,
        enabled: u8::from(info.enabled),
        size: info.size,
        address: info.address,
    }
}

/// GPURender: applies `packet` to the render thread's `view` of a channel's 3D engine.
pub fn apply(view: &mut Maxwell3D, packet: &Packet) {
    if !packet.seed.is_empty() {
        let dst = view.regs.reg_array_mut();
        let len = dst.len().min(packet.seed.len());
        dst[..len].copy_from_slice(&packet.seed[..len]);
        view.dirty.flags = view.dirty.flags.and_not(FORWARDED).or(packet.raised);
    } else {
        let dst = view.regs.reg_array_fixed_mut();
        for pair in &packet.words {
            let idx = pair.index as usize;
            if idx < NUM_REGS {
                dst[idx] = pair.value;
            }
        }
        if let Some(diff) = packet.diff.as_deref() {
            view.dirty.flags =
                view.dirty.flags.and_not(diff.consumed).or(packet.raised).and_not(diff.cleared);
        } else {
            // Unlend fast path: `consumed` and `cleared` are always empty, so OR `raised`
            // directly (four 64-bit OR instructions).
            view.dirty.flags.or_assign(packet.raised);
        }
    }
    for bind in &packet.binds {
        let info =
            &mut view.state.shader_stages[bind.stage as usize].const_buffers[bind.slot as usize];
        info.address = bind.address;
        info.size = bind.size;
        info.enabled = bind.enabled != 0;
    }
    if packet.has_values {
        view.engine_state = packet.values.engine_state;
    }
    let state = &mut view.draw_manager.draw_state;
    let draw = &packet.draw;
    state.topology = draw.topology;
    state.draw_mode = draw.draw_mode;
    state.draw_indexed = draw.draw_indexed != 0;
    state.draw_element_count = draw.draw_element_count;
    state.base_index = draw.base_index;
    state.vertex_buffer = draw.vertex_buffer;
    state.index_buffer = draw.index_buffer;
    state.base_instance = draw.base_instance;
    state.instance_count = draw.instance_count;
    state.drawn_instances = draw.drawn_instances;
}

/// The GPU back's tracker for one 3D engine (`Maxwell3D::render_view_writes`).
#[derive(Clone, Debug)]
pub struct Writes {
    dirty: KeyMaskArray,
    key_mask: KeyMaskArray,
    custom_key_mask: bool,
    /// Non-zero words in `dirty` (bit `w` => `dirty[w] != 0`).
    dirty_words_mask: u64,
    /// KeyMask words noted since the last `pack_into`.
    key_dirty: u64,
    binds: [u64; 2],
    after: Flags,
    consumed: Flags,
    sent: EngineValues,
    hle_sent: [u32; HLE_WORDS.len()],
    seeded: bool,
    key_words_written: bool,
}

impl Default for Writes {
    fn default() -> Self {
        Self::new()
    }
}

impl Writes {
    #[must_use]
    pub fn new() -> Self {
        const { assert!(MASK_WORDS <= 64) };
        Self {
            dirty: [0; MASK_WORDS],
            key_mask: KEY_MASK,
            custom_key_mask: false,
            dirty_words_mask: 0,
            key_dirty: 0,
            binds: [0; 2],
            after: Flags::ZERO,
            consumed: Flags::ZERO,
            sent: EngineValues::default(),
            hle_sent: [0; HLE_WORDS.len()],
            seeded: false,
            key_words_written: true,
        }
    }

    pub fn set_key_mask(&mut self, mask: KeyMaskArray) {
        self.key_mask = mask;
        self.custom_key_mask = true;
        self.key_words_written = true;
    }

    #[must_use]
    #[inline]
    pub const fn key_mask(&self) -> KeyMaskArray {
        self.key_mask
    }

    /// Marks `self.key_mask` as matching the pre-packed bit 13 of `state_pack_meta`, allowing
    /// `maxwell_3d_store_state_registers` to use the zero-table-load [`Self::note_prepacked_into`] path.
    #[inline]
    pub const fn mark_key_mask_prepacked(&mut self) {
        self.custom_key_mask = false;
    }

    #[must_use]
    #[inline]
    pub const fn has_custom_key_mask(&self) -> bool {
        self.custom_key_mask
    }

    #[inline]
    pub fn note(&mut self, index: u32) {
        let idx = index as usize;
        if idx < NUM_REGS {
            let word = idx >> 6;
            let bit = 1_u64 << (idx & 63);
            let masked = WATCH_MASK[word] & bit;
            if masked != 0 {
                self.dirty[word] |= masked;
                self.dirty_words_mask |= 1_u64 << word;
                self.key_dirty |= self.key_mask[word] & bit;
            }
        }
    }

    /// Zero-table-load fast path for `maxwell_3d_store_state_registers` when `key_mask` is
    /// pre-packed in bit 13 of `state_pack_meta`. Skips `self.dirty[word]` RMW on unwatched regs.
    #[inline(always)]
    pub fn note_prepacked_into(
        &mut self,
        index: usize,
        watched: u64,
        is_key: u64,
        words_mask: &mut u64,
        key: &mut u64,
    ) {
        if watched == 0 {
            return;
        }
        let word = index >> 6;
        if word >= MASK_WORDS {
            return;
        }
        self.dirty[word] |= 1_u64 << (index & 63);
        *words_mask |= 1_u64 << word;
        *key |= is_key;
    }

    /// Fast path for `maxwell_3d_store_state_registers` when `custom_key_mask` is set: uses the
    /// pre-packed `watched` bit (`0` or `1`) without loading `WATCH_MASK`, checking only
    /// `self.key_mask[word]`.
    #[inline(always)]
    pub fn note_prepacked_custom_key_into(
        &mut self,
        index: usize,
        watched: u64,
        words_mask: &mut u64,
        key: &mut u64,
    ) {
        if watched == 0 {
            return;
        }
        let word = index >> 6;
        if word >= MASK_WORDS {
            return;
        }
        let bit = 1_u64 << (index & 63);
        self.dirty[word] |= bit;
        *words_mask |= 1_u64 << word;
        *key |= self.key_mask[word] & bit;
    }

    /// Inline single-register accumulation for fused state-register write loops
    /// (`Nx2RenderView::Writes::NoteUncheckedInto`). Guarded by `< NUM_REGS` and branchless on
    /// `WATCH_MASK` (`key_mask` is always a subset of `WATCH_MASK`) so LLVM eliminates bounds
    /// checks and avoids mispredicts on mixed watched/unwatched `CONST_BUFFER` blocks.
    #[inline]
    pub fn note_unchecked_into(&mut self, index: usize, words_mask: &mut u64, key: &mut u64) {
        if index >= NUM_REGS {
            return;
        }
        let word = index >> 6;
        let bit = 1_u64 << (index & 63);
        let masked = WATCH_MASK[word] & bit;
        self.dirty[word] |= masked;
        *words_mask |= u64::from(masked != 0) << word;
        *key |= self.key_mask[word] & bit;
    }

    #[must_use]
    #[inline]
    pub const fn dirty_words_mask(&self) -> u64 {
        self.dirty_words_mask
    }

    #[must_use]
    #[inline]
    pub const fn key_dirty(&self) -> u64 {
        self.key_dirty
    }

    #[inline]
    pub const fn commit_noted(&mut self, words_mask: u64, key: u64) {
        self.dirty_words_mask = words_mask;
        self.key_dirty = key;
    }

    /// Tight per-register note across a validated slice of packed `(index | (value << 32))` words.
    #[inline]
    pub fn note_batch(&mut self, writes: &[u64]) {
        let mut words_mask = self.dirty_words_mask;
        let mut key = self.key_dirty;
        for &entry in writes {
            self.note_unchecked_into((entry as u32) as usize, &mut words_mask, &mut key);
        }
        self.dirty_words_mask = words_mask;
        self.key_dirty = key;
    }

    #[inline]
    pub fn note_bind(&mut self, stage: usize, slot: u32) {
        if stage >= MAX_SHADER_STAGE || slot as usize >= MAX_CONST_BUFFERS {
            return;
        }
        let bit = stage * MAX_CONST_BUFFERS + slot as usize;
        self.binds[bit / 64] |= 1_u64 << (bit % 64);
    }

    /// Packs a fresh packet describing what changed since the last draw.
    #[must_use]
    pub fn pack(&mut self, engine: &Maxwell3D, events: bool) -> Packet {
        let mut packet = Packet::default();
        self.pack_into(engine, events, &mut packet);
        packet
    }

    /// Packs into an existing `packet` (reusing its backing allocations).
    #[inline]
    pub fn pack_into(&mut self, engine: &Maxwell3D, events: bool, packet: &mut Packet) {
        packet.reset_for_pack();
        let src_flags = &engine.dirty.flags;
        let values = values_of(engine);
        packet.draw = draw_of(engine);
        let reg_array = engine.regs.reg_array_fixed();
        if !self.seeded {
            self.seeded = true;
            let now = src_flags.and(FORWARDED);
            packet.seed.extend_from_slice(reg_array);
            packet.binds.reserve(MAX_SHADER_STAGE * MAX_CONST_BUFFERS);
            for stage in 0..MAX_SHADER_STAGE {
                for slot in 0..MAX_CONST_BUFFERS {
                    packet.binds.push(bind_of(engine, stage, slot));
                }
            }
            packet.raised = now;
            if packet.diff.is_some() {
                packet.diff = None;
            }
            packet.values = values;
            packet.has_values = true;
            self.key_words_written = true;
            self.key_dirty = 0;
            self.dirty = [0; MASK_WORDS];
            self.dirty_words_mask = 0;
            self.binds = [0; 2];
            self.consumed = Flags::ZERO;
            self.after = now;
            self.sent = values;
            for (dst, &index) in self.hle_sent.iter_mut().zip(&HLE_WORDS) {
                *dst = reg_array[index as usize];
            }
            return;
        }
        let mut wm_all = self.dirty_words_mask;
        let mut key_dirty = self.key_dirty;
        for (i, &index) in HLE_WORDS.iter().enumerate() {
            let idx = index as usize;
            let val = reg_array[idx];
            if val != self.hle_sent[i] {
                self.hle_sent[i] = val;
                self.note_unchecked_into(idx, &mut wm_all, &mut key_dirty);
            }
        }
        self.dirty_words_mask = 0;
        self.key_words_written |= key_dirty != 0;
        self.key_dirty = 0;
        if wm_all != 0 {
            if packet.words.capacity() < 64 {
                packet.words.reserve(64);
            }
            let mut wm = wm_all;
            while wm != 0 {
                let word = wm.trailing_zeros() as usize;
                if word >= MASK_WORDS {
                    break;
                }
                wm &= wm - 1;
                let mut bits = std::mem::replace(&mut self.dirty[word], 0);
                let reg_base = (word * 64) as u32;
                let regs_chunk = &reg_array[word * 64..word * 64 + 64];
                while bits != 0 {
                    let lane = bits.trailing_zeros();
                    bits &= bits - 1;
                    let idx = reg_base + lane;
                    if crate::perf_counters::enabled() {
                        crate::perf_counters::note_pack_reg(idx as usize);
                    }
                    packet.words.push(RegPair { index: idx, value: regs_chunk[lane as usize] });
                }
            }
        }
        if (self.binds[0] | self.binds[1]) != 0 {
            for (word, bits_ref) in self.binds.iter_mut().enumerate() {
                let mut bits = std::mem::replace(bits_ref, 0);
                while bits != 0 {
                    let bit = word * 64 + bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    packet.binds.push(bind_of(
                        engine,
                        bit / MAX_CONST_BUFFERS,
                        bit % MAX_CONST_BUFFERS,
                    ));
                }
            }
        }
        if values != self.sent {
            packet.values = values;
            packet.has_values = true;
            self.sent = values;
            self.key_words_written = true;
        }
        if events {
            if crate::perf_counters::enabled() {
                crate::perf_counters::DRAWS.pack_calls.inc();
                match packet.words.len() {
                    0 => crate::perf_counters::DRAWS.pack_w0.inc(),
                    1 => crate::perf_counters::DRAWS.pack_w1.inc(),
                    2 => crate::perf_counters::DRAWS.pack_w2.inc(),
                    3..=4 => crate::perf_counters::DRAWS.pack_w3_4.inc(),
                    _ => crate::perf_counters::DRAWS.pack_w5p.inc(),
                }
            }
            // Unlend fast path: mask `src_flags` directly into `packet.raised` (4 bitwise ANDs),
            // without touching `consumed` or `cleared`.
            if packet.diff.is_some() {
                packet.diff = None;
            }
            packet.raised = src_flags.and(FORWARDED);
            return;
        }
        let diff = packet.diff.get_or_insert_with(|| Box::new(DiffFlags::default()));
        diff.consumed = self.consumed;
        self.consumed = Flags::ZERO;
        let now = src_flags.and(FORWARDED);
        let after = self.after;
        packet.raised = now.and_not(after);
        diff.cleared = after.and_not(now);
        self.after = now;
    }

    /// After a draw: the forwarded flags it cleared go into the next packet.
    pub fn draw_done(&mut self, engine: &Maxwell3D) {
        let exit = engine.dirty.flags.and(FORWARDED);
        let a = self.after;
        self.consumed.or_assign(a.and_not(exit));
        self.after = a.and(exit);
    }

    /// Whether a register other than draw parameters, or the engine hint or macro mode, changed
    /// since [`Self::key_words_seen`].
    #[must_use]
    pub fn key_words_written(&self, engine: &Maxwell3D) -> bool {
        if self.key_words_written
            || self.key_dirty != 0
            || !self.seeded
            || values_of(engine) != self.sent
        {
            return true;
        }
        let reg_array = engine.regs.reg_array();
        for (&sent_word, &index) in self.hle_sent.iter().zip(&HLE_WORDS) {
            let idx = index as usize;
            if ((self.key_mask[idx / 64] >> (idx % 64)) & 1) != 0 && reg_array[idx] != sent_word {
                return true;
            }
        }
        false
    }

    /// A pipeline lookup saw the registers as they are after the last pack.
    pub fn key_words_seen(&mut self) {
        self.key_words_written = false;
    }
}

/// Compares `view` against `engine` when GPURender is idle. Returns `true` when something differed.
pub fn compare(view: &Maxwell3D, engine: &Maxwell3D, unlend_enabled: bool) -> bool {
    COMPARED.fetch_add(1, Ordering::Relaxed);
    let mut differs = false;
    let v = view.regs.reg_array();
    let e = engine.regs.reg_array();
    let mut differing = 0_u32;
    let mut first = NUM_REGS;
    for begin in (0..NUM_REGS).step_by(64) {
        let end = (begin + 64).min(NUM_REGS);
        if v[begin..end] == e[begin..end] {
            continue;
        }
        for i in begin..end {
            if watched(i as u32) && v[i] != e[i] {
                if first == NUM_REGS {
                    first = i;
                }
                differing += 1;
            }
        }
    }
    if differing != 0 {
        differs = true;
        note_check(
            Check::ViewWords,
            &format!(
                "{differing} words, first {first:#x}: view {:#x}, engine {:#x}",
                v[first], e[first]
            ),
        );
    }
    if !unlend_enabled {
        let diff = view.dirty.flags.xor(engine.dirty.flags).and(FORWARDED);
        let mut flag_diff = 0_u32;
        let mut first_flag = None;
        for (word_idx, &word) in diff.words().iter().enumerate() {
            if word != 0 {
                first_flag = first_flag.or(Some(word_idx * 64 + word.trailing_zeros() as usize));
                flag_diff += word.count_ones();
            }
        }
        if let Some(flag) = first_flag {
            differs = true;
            note_check(
                Check::ViewFlags,
                &format!(
                    "{flag_diff} flags, first {flag}: view {}, engine {}",
                    view.dirty.flags.get(flag),
                    engine.dirty.flags.get(flag)
                ),
            );
        }
    }
    if draw_of(view) != draw_of(engine) {
        differs = true;
        note_check(Check::ViewDraw, "the draw values against the draw manager");
    }
    if bytemuck::bytes_of(&view.regs.tex_header) != bytemuck::bytes_of(&engine.regs.tex_header)
        || bytemuck::bytes_of(&view.regs.tex_sampler)
            != bytemuck::bytes_of(&engine.regs.tex_sampler)
        || view.regs.sampler_binding != engine.regs.sampler_binding
    {
        differs = true;
        note_check(Check::ViewPools, "the TIC/TSC pools or the sampler binding");
    }
    if values_of(view) != values_of(engine) {
        differs = true;
        note_check(Check::ViewValues, "engine hint or native mode differs");
    }
    for stage in 0..MAX_SHADER_STAGE {
        for slot in 0..MAX_CONST_BUFFERS {
            let a = view.state.shader_stages[stage].const_buffers[slot];
            let b = engine.state.shader_stages[stage].const_buffers[slot];
            if a != b {
                note_check(
                    Check::ViewValues,
                    &format!(
                        "constant buffer {slot} of stage {stage}: view {:#x}+{:#x} {}, engine {:#x}+{:#x} {}",
                        a.address, a.size, a.enabled, b.address, b.size, b.enabled
                    ),
                );
                return true;
            }
        }
    }
    differs
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pack_and_apply_keeps_view_in_sync_with_engine() {
        let mut engine = Maxwell3D::default();
        let mut view = Maxwell3D::default();
        let mut writes = Writes::new();
        let mut packet = Packet::default();

        writes.pack_into(&engine, false, &mut packet);
        apply(&mut view, &packet);
        assert!(!compare(&view, &engine, false));

        // Simulate clearing a dirty flag during the draw.
        engine.dirty.flags.clear(dirty_flags::RenderTargets as usize);
        writes.draw_done(&engine);

        // Mutate a watched register and a constant buffer bind.
        let reg = reg_index::CLEAR_SURFACE;
        engine.regs.reg_array_mut()[reg] = 0x1234_5678;
        writes.note(reg as u32);
        engine.state.shader_stages[0].const_buffers[2].address = 0xdead_beef_0000;
        engine.state.shader_stages[0].const_buffers[2].size = 0x400;
        engine.state.shader_stages[0].const_buffers[2].enabled = true;
        writes.note_bind(0, 2);

        assert!(writes.key_words_written(&engine));
        writes.pack_into(&engine, false, &mut packet);
        writes.key_words_seen();
        assert!(!writes.key_words_written(&engine));

        apply(&mut view, &packet);
        assert!(!compare(&view, &engine, false));
        assert_eq!(view.regs.reg_array()[reg], 0x1234_5678);
        assert!(view.state.shader_stages[0].const_buffers[2].enabled);
    }

    #[test]
    fn events_mode_pack_into_and_apply_raises_forwarded_flags_without_clearing() {
        let mut engine = Maxwell3D::default();
        let mut view = Maxwell3D::default();
        let mut writes = Writes::new();
        let mut packet = Packet::default();

        // Seed the view first.
        writes.pack_into(&engine, true, &mut packet);
        apply(&mut view, &packet);

        // Clear all dirty flags on view and engine, then raise one forwarded flag and one
        // non-forwarded flag (IndexBuffer).
        view.dirty.flags.fill(false);
        engine.dirty.flags.fill(false);
        engine.dirty.flags.set(dirty_flags::RenderTargets as usize);
        engine.dirty.flags.set(dirty_flags::IndexBuffer as usize);
        view.dirty.flags.set(dirty_flags::Shaders as usize);

        writes.pack_into(&engine, true, &mut packet);
        apply(&mut view, &packet);

        // RenderTargets raised, Shaders preserved, non-forwarded IndexBuffer not raised.
        assert!(view.dirty.flags.get(dirty_flags::RenderTargets as usize));
        assert!(view.dirty.flags.get(dirty_flags::Shaders as usize));
        assert!(!view.dirty.flags.get(dirty_flags::IndexBuffer as usize));
    }
}
