//! `video_core/nx2_fast_draw` (.h,.cpp) (upstream reference).
//!
//! What the thread that draws alone writes (the delta, the ring of device writes) is thread local
//! here, as it is a plain global there.
//!
//! SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
//! SPDX-License-Identifier: GPL-3.0-or-later

#![allow(missing_docs, reason = "the names are those of the C++ file")]

use std::cell::{Cell, RefCell};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering, fence};

use crate::memory_manager::{DAddr, GPUVAddr};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Reason {
    Register,
    Method,
    ConstantData,
    InlineData,
    OtherEngine,
    Call,
    TickWork,
    Invalidation,
    Fence,
    IndirectReset,
    Frame,
    TextureHeaders,
    Map,
    Count,
}

pub const REASON_NAMES: [&str; Reason::Count as usize] = [
    "register",
    "method",
    "constant buffer data",
    "inline data",
    "other engine",
    "deferred call",
    "tick work",
    "invalidation",
    "fence release",
    "indirect reset",
    "frame",
    "texture header data",
    "memory map",
];

/// Cache-line isolated atomic wrapper preventing false sharing between `draws`, `GPURender`,
/// `graphics`, and guest CPU threads (upstream `nx2_fast_draw.h:59-171`).
#[repr(align(64))]
struct CacheAligned<T>(T);

/// Whether a draw that follows a draw of the same pipeline takes the delta path.
pub static G_ENABLED: AtomicBool = AtomicBool::new(true);
/// Tracks only constant buffer binds and inline constant buffer device writes.
pub static G_UNIFORM_DELTA: AtomicBool = AtomicBool::new(false);
/// Whether pipelines take their vertex input as dynamic state.
pub static G_DYNAMIC_VERTEX_INPUT: AtomicBool = AtomicBool::new(false);
/// Whether vertex stream strides, enables and divisors are dynamic state too.
pub static G_DYNAMIC_VERTEX_STREAMS: AtomicBool = AtomicBool::new(false);

/// Registers that stay out of the pipeline key and are recorded dynamically on every draw.
#[allow(non_snake_case)]
pub mod DynamicStateBit {
    pub const ALWAYS: u8 = 1 << 0;
    pub const VERTEX_INPUT: u8 = 1 << 1;
    pub const VERTEX_STREAMS: u8 = 1 << 2;
    pub const CORE: u8 = 1 << 3;
    pub const EXT1: u8 = 1 << 4;
    pub const EXT2: u8 = 1 << 5;
    pub const EXT3_BLEND: u8 = 1 << 6;
}
pub static G_DYNAMIC_STATE_MASK: AtomicU8 = AtomicU8::new(0);

#[must_use]
pub fn dynamic_state_mask() -> u8 {
    let mut mask = DynamicStateBit::ALWAYS | G_DYNAMIC_STATE_MASK.load(Ordering::Relaxed);
    if G_DYNAMIC_VERTEX_INPUT.load(Ordering::Relaxed) {
        mask |= DynamicStateBit::VERTEX_INPUT;
    }
    if G_DYNAMIC_VERTEX_STREAMS.load(Ordering::Relaxed) {
        mask |= DynamicStateBit::VERTEX_STREAMS;
    }
    mask
}

#[must_use]
#[inline]
pub fn enabled() -> bool {
    G_ENABLED.load(Ordering::Relaxed)
}

#[must_use]
#[inline]
pub fn uniform_delta_enabled() -> bool {
    G_ENABLED.load(Ordering::Relaxed) || G_UNIFORM_DELTA.load(Ordering::Relaxed)
}

pub fn set_enabled_for_test(on: bool) {
    G_ENABLED.store(on, Ordering::Relaxed);
}

/// NX2EMU_FAST_DRAW_VERIFY=1, read once.
#[must_use]
pub fn verify_enabled() -> bool {
    static VERIFY: OnceLock<bool> = OnceLock::new();
    *VERIFY.get_or_init(|| {
        std::env::var("NX2EMU_FAST_DRAW_VERIFY").is_ok_and(|value| value.starts_with('1'))
    })
}

static G_SERIAL: CacheAligned<AtomicU64> = CacheAligned(AtomicU64::new(1));
/// The last break's reason and, for Register and Method, its 3D method.
pub static G_LAST_BREAK: AtomicU32 = AtomicU32::new(0);
/// Bumped where the guest CPU may have synchronised with the GPU.
static G_SYNC_SERIAL: CacheAligned<AtomicU64> = CacheAligned(AtomicU64::new(1));
/// Raised when memory may have changed without a delta record since `note_handles_read`.
static G_MEMORY_CHANGED: CacheAligned<AtomicBool> = CacheAligned(AtomicBool::new(false));
/// Changes begun and not yet flagged.
static G_CHANGES_LANDING: CacheAligned<AtomicU32> = CacheAligned(AtomicU32::new(0));

struct ThreadDelta {
    delta: Delta,
}

impl ThreadDelta {
    const NEW: Self = Self { delta: Delta::ZERO };
}

thread_local! {
    static T_READS_SERIAL: Cell<bool> = const { Cell::new(false) };
    static T_SERIAL_BUMPED: Cell<bool> = const { Cell::new(false) };
    static T_READS_SYNC_SERIAL: Cell<bool> = const { Cell::new(false) };
    static T_SYNC_SERIAL_BUMPED: Cell<bool> = const { Cell::new(false) };
    /// `sync_serial` at `note_handles_read`.
    static G_HANDLES_SYNC_SERIAL: Cell<u64> = const { Cell::new(0) };
    /// Lock-free / `RefCell`-free thread-local device-write serial and ring (100% safe `Cell`s:
    /// eliminates `RefCell::borrow` overhead from `device_write_serial`, `device_writes_clean_since`,
    /// and saturated `note_device_data` calls on `draws`).
    static T_DEVICE_WRITE_SERIAL: Cell<u64> = const { Cell::new(1) };
    static T_DEVICE_WRITE_RING: [Cell<(DAddr, DAddr)>; DEVICE_WRITE_RING_SIZE] =
        const { [const { Cell::new((0, 0)) }; DEVICE_WRITE_RING_SIZE] };
    static T_NO_UNIFORM_KEEPS: Cell<bool> = const { Cell::new(false) };
    /// Single `const`-initialized TLS `RefCell` for `Delta`.
    static G_THREAD_DELTA: RefCell<ThreadDelta> = const { RefCell::new(ThreadDelta::NEW) };
    /// Fast thread-local prefilter for guest RAM ranges referenced by in-flight zero-copy
    /// `GPURender` reads (direct deferred UBOs and deferred indirect handle SSBOs).
    static T_DEFERRED_DIRECT_MIN: Cell<u64> = const { Cell::new(u64::MAX) };
    static T_DEFERRED_DIRECT_MAX: Cell<u64> = const { Cell::new(0) };
    static T_DEFERRED_DIRECT_BLOOM: Cell<u64> = const { Cell::new(0) };
}

#[inline(always)]
const fn deferred_page_bit(page: u64) -> u32 {
    (page.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 58) as u32 & 63
}

/// Records `[addr, addr + size)` as referenced by an in-flight zero-copy read on `GPURender`.
#[inline(always)]
pub fn note_deferred_direct(addr: DAddr, size: u64) {
    if size == 0 {
        return;
    }
    let end = addr.saturating_add(size);
    if addr < T_DEFERRED_DIRECT_MIN.get() {
        T_DEFERRED_DIRECT_MIN.set(addr);
    }
    if end > T_DEFERRED_DIRECT_MAX.get() {
        T_DEFERRED_DIRECT_MAX.set(end);
    }
    let first_page = addr >> 12;
    let last_page = (end - 1) >> 12;
    let mut bloom = T_DEFERRED_DIRECT_BLOOM.get();
    if last_page - first_page < 8 {
        for page in first_page..=last_page {
            bloom |= 1u64 << deferred_page_bit(page);
        }
    } else {
        bloom = u64::MAX;
    }
    T_DEFERRED_DIRECT_BLOOM.set(bloom);
}

/// Clears the in-flight zero-copy read prefilter after `GPURender` has drained.
#[inline(always)]
pub fn clear_deferred_direct() {
    T_DEFERRED_DIRECT_MIN.set(u64::MAX);
    T_DEFERRED_DIRECT_MAX.set(0);
    T_DEFERRED_DIRECT_BLOOM.set(0);
}

/// Whether any in-flight zero-copy `GPURender` read is active on this thread.
#[inline(always)]
#[must_use]
pub fn has_deferred_direct() -> bool {
    T_DEFERRED_DIRECT_BLOOM.get() != 0
}

/// Fast conservative check (no locks) for whether `[addr, addr + size)` may overlap an in-flight
/// zero-copy read on `GPURender`.
#[inline(always)]
#[must_use]
pub fn maybe_overlaps_deferred_direct(addr: DAddr, size: u64) -> bool {
    let bloom = T_DEFERRED_DIRECT_BLOOM.get();
    if bloom == 0 || size == 0 {
        return false;
    }
    let end = addr.saturating_add(size);
    if end <= T_DEFERRED_DIRECT_MIN.get() || addr >= T_DEFERRED_DIRECT_MAX.get() {
        return false;
    }
    if bloom == u64::MAX {
        return true;
    }
    let first_page = addr >> 12;
    let last_page = (end - 1) >> 12;
    if last_page - first_page >= 8 {
        return true;
    }
    (first_page..=last_page).any(|page| ((bloom >> deferred_page_bit(page)) & 1) != 0)
}

#[inline]
pub fn note_sync() {
    if !(T_READS_SYNC_SERIAL.get() && T_SYNC_SERIAL_BUMPED.get()) {
        G_SYNC_SERIAL.0.fetch_add(1, Ordering::Relaxed);
        T_SYNC_SERIAL_BUMPED.set(T_READS_SYNC_SERIAL.get());
    }
}

/// Called from `GPURender` / fence completion immediately before writing a query or semaphore
/// payload to guest RAM so any guest CPU thread observing the write cannot race ahead of `draws`
/// observing the bumped `sync_serial`.
#[inline]
pub fn note_sync_from_completion() {
    G_SYNC_SERIAL.0.fetch_add(1, Ordering::SeqCst);
}

#[must_use]
#[inline]
pub fn sync_serial() -> u64 {
    T_READS_SYNC_SERIAL.set(true);
    T_SYNC_SERIAL_BUMPED.set(false);
    G_SYNC_SERIAL.0.load(Ordering::Acquire)
}

/// Any thread, before a change `end_memory_change` flags.
pub fn begin_memory_change() {
    G_CHANGES_LANDING.0.fetch_add(1, Ordering::Relaxed);
    // Visible before the bytes: a comparison that finds them finds the change landing too.
    fence(Ordering::SeqCst);
}

/// False when fast draws are off: the caller skips `end_memory_change`.
#[must_use]
pub fn try_begin_memory_change() -> bool {
    if !enabled() {
        return false;
    }
    begin_memory_change();
    true
}

/// Once the change landed. `changed` false ends a `begin_memory_change` that changed nothing.
pub fn end_memory_change(changed: bool) {
    if changed {
        // Between the bytes and the flag's load, as `note_handles_read` fences between its clear
        // and the resolve's reads.
        fence(Ordering::SeqCst);
        if !G_MEMORY_CHANGED.0.load(Ordering::Relaxed) {
            G_MEMORY_CHANGED.0.store(true, Ordering::Relaxed);
        }
    }
    G_CHANGES_LANDING.0.fetch_sub(1, Ordering::Release);
}

/// The thread that draws, before a full resolve reads the pipeline's texture handles.
pub fn note_handles_read() {
    G_MEMORY_CHANGED.0.store(false, Ordering::Relaxed);
    fence(Ordering::SeqCst);
    G_HANDLES_SYNC_SERIAL.set(sync_serial());
}

/// Whether memory still holds what the last full resolve read, apart from writes the delta
/// recorded, wherever writes notify.
#[must_use]
#[inline]
pub fn handle_memory_unchanged() -> bool {
    G_CHANGES_LANDING.0.load(Ordering::Acquire) == 0
        && !G_MEMORY_CHANGED.0.load(Ordering::Relaxed)
        && G_SYNC_SERIAL.0.load(Ordering::Relaxed) == G_HANDLES_SYNC_SERIAL.get()
}

/// `Break`
pub fn break_(reason: Reason, method: u32) {
    // 3D methods that let the CPU synchronise note it where they reach the rasterizer.
    // Invalidations end image and shader lifetimes, not guest memory writes.
    if !matches!(
        reason,
        Reason::Register
            | Reason::Method
            | Reason::ConstantData
            | Reason::TextureHeaders
            | Reason::Invalidation
    ) {
        note_sync();
    }
    if !enabled() {
        return;
    }
    G_LAST_BREAK.store(reason as u32 | (method << 8), Ordering::Relaxed);
    if !(T_READS_SERIAL.get() && T_SERIAL_BUMPED.get()) {
        G_SERIAL.0.fetch_add(1, Ordering::Relaxed);
        T_SERIAL_BUMPED.set(T_READS_SERIAL.get());
    }
}

/// Unsplit counterparts of commands whose split entries already end draw reuse.
pub fn break_unsplit(reason: Reason) {
    break_(reason, 0);
}

/// The thread that draws: what it compares fast draws with.
#[must_use]
#[inline]
pub fn serial() -> u64 {
    T_READS_SERIAL.set(true);
    T_SERIAL_BUMPED.set(false);
    G_SERIAL.0.load(Ordering::Relaxed)
}

/// What [`DeviceSpans`] asks of a memory manager: the front end and the caches each have their own.
pub trait SpansMemory {
    /// `GetID` and `MapSerial`.
    fn mappings(&self) -> (usize, u64);
    /// `GetSubmappedDeviceRange`.
    fn get_submapped_device_range(&self, address: GPUVAddr, size: usize) -> Vec<(DAddr, usize)>;
}

/// The device memory a GPU range maps to. A write through another GPU address that maps the same
/// device memory changes the range too.
#[derive(Clone, Debug, Default)]
pub struct DeviceSpans {
    /// The memory manager's `get_id` and `map_serial`
    memory: Option<(usize, u64)>,
    address: GPUVAddr,
    size: u64,
    linear: bool,
    linear_base: DAddr,
    /// Sorted, disjoint [begin, end) pairs
    spans: Vec<(DAddr, DAddr)>,
}

impl DeviceSpans {
    /// Translates [address, address + size) again unless that range was translated last and the
    /// mappings haven't changed since.
    pub fn update(&mut self, memory: &impl SpansMemory, address: GPUVAddr, size: u64) {
        let mappings = Some(memory.mappings());
        if self.memory == mappings && self.address == address && self.size == size {
            return;
        }
        self.memory = mappings;
        self.address = address;
        self.size = size;
        let submapped = memory.get_submapped_device_range(address, size as usize);
        // Segments come in GPU order, joined where device memory continues.
        self.linear = submapped.len() == 1 && submapped[0].1 as u64 == size;
        self.linear_base = if self.linear { submapped[0].0 } else { 0 };
        self.spans.clear();
        self.spans.extend(submapped.iter().map(|&(device, bytes)| (device, device + bytes as u64)));
        self.spans.sort_unstable();
        self.spans.dedup_by(|span, last| {
            let touches = span.0 <= last.1;
            if touches {
                last.1 = last.1.max(span.1);
            }
            touches
        });
    }

    /// Whether [begin, end) of device memory overlaps the range's.
    #[must_use]
    pub fn intersects(&self, begin: DAddr, end: DAddr) -> bool {
        let span = self.spans.partition_point(|span| span.1 <= begin);
        self.spans.get(span).is_some_and(|span| span.0 < end)
    }

    /// The GPU address the range starts at.
    #[must_use]
    pub fn address(&self) -> GPUVAddr {
        self.address
    }

    /// Whether the range maps to one run of device memory in GPU order, starting at `linear_base`.
    #[must_use]
    pub fn is_linear(&self) -> bool {
        self.linear
    }

    #[must_use]
    pub fn linear_base(&self) -> DAddr {
        self.linear_base
    }
}

/// Light changes since the last draw that can reach texture handles.
#[derive(Clone, Copy, Debug, Default)]
pub struct Delta {
    /// Constant buffer slots bound per stage
    pub binds: [u32; 5],
    /// Constant buffer data written, by GPU address (unmapped addresses included)...
    pub write_begin: [GPUVAddr; Delta::MAX_WRITES],
    pub write_end: [GPUVAddr; Delta::MAX_WRITES],
    pub num_writes: u32,
    /// ...and by the device address it landed on.
    pub device_begin: [DAddr; Delta::MAX_WRITES],
    pub device_end: [DAddr; Delta::MAX_WRITES],
    pub num_device_writes: u32,
    /// Set when the ranges were widened (`append_range`) or reached a buffer of texture handles
    /// between its handles: the draw keeps no uniforms.
    pub no_uniform_keeps: bool,
}

impl Delta {
    pub const MAX_WRITES: usize = 32;

    pub const ZERO: Self = Self {
        binds: [0; 5],
        write_begin: [0; Self::MAX_WRITES],
        write_end: [0; Self::MAX_WRITES],
        num_writes: 0,
        device_begin: [0; Self::MAX_WRITES],
        device_end: [0; Self::MAX_WRITES],
        num_device_writes: 0,
        no_uniform_keeps: false,
    };

    #[must_use]
    pub fn empty(&self) -> bool {
        self.num_writes == 0 && self.binds.iter().all(|binds| *binds == 0)
    }

    fn writes(&self) -> impl Iterator<Item = (u64, u64)> {
        let ends = &self.write_end[..self.num_writes as usize];
        self.write_begin.iter().copied().zip(ends.iter().copied())
    }

    fn device_writes(&self) -> impl Iterator<Item = (u64, u64)> {
        let ends = &self.device_end[..self.num_device_writes as usize];
        self.device_begin.iter().copied().zip(ends.iter().copied())
    }

    /// Whether data written reaches [address, address + size), whose device memory is `spans`.
    #[must_use]
    pub fn reaches(&self, address: GPUVAddr, size: u64, spans: &DeviceSpans) -> bool {
        self.writes().any(|(begin, end)| begin < address + size && address < end)
            || self.device_writes().any(|(begin, end)| spans.intersects(begin, end))
    }

    /// `reaches` for only the bytes [base + first, base + second) of each of `words`, all inside
    /// the range `spans` was updated with.
    #[must_use]
    pub fn reaches_words(&self, base: GPUVAddr, words: &[(u32, u32)], spans: &DeviceSpans) -> bool {
        for (write_begin, write_end) in self.writes() {
            for &(first, second) in words {
                if write_begin < base + u64::from(second) && base + u64::from(first) < write_end {
                    return true;
                }
            }
        }
        for (device_begin, device_end) in self.device_writes() {
            if !spans.intersects(device_begin, device_end) {
                continue;
            }
            if !spans.is_linear() {
                return true;
            }
            for &(first, second) in words {
                let begin = spans.linear_base() + (base + u64::from(first) - spans.address());
                let end = begin + u64::from(second - first);
                if device_begin < end && begin < device_end {
                    return true;
                }
            }
        }
        false
    }
}

/// Moves the delta into `out` and clears it, copying only the active write ranges (matching
/// The upstream reference `TakeDelta` in `nx2_fast_draw.h:366-380` instead of memcpy/memset of all 544 bytes).
#[inline(always)]
pub fn take_delta(out: &mut Delta) {
    G_THREAD_DELTA.with_borrow_mut(|state| {
        let delta = &mut state.delta;
        out.binds = delta.binds;
        let nw = (delta.num_writes as usize).min(Delta::MAX_WRITES);
        out.num_writes = nw as u32;
        if nw != 0 {
            out.write_begin[..nw].copy_from_slice(&delta.write_begin[..nw]);
            out.write_end[..nw].copy_from_slice(&delta.write_end[..nw]);
        }
        let ndw = (delta.num_device_writes as usize).min(Delta::MAX_WRITES);
        out.num_device_writes = ndw as u32;
        if ndw != 0 {
            out.device_begin[..ndw].copy_from_slice(&delta.device_begin[..ndw]);
            out.device_end[..ndw].copy_from_slice(&delta.device_end[..ndw]);
        }
        out.no_uniform_keeps = delta.no_uniform_keeps || T_NO_UNIFORM_KEEPS.get();
        delta.binds = [0; 5];
        delta.num_writes = 0;
        delta.num_device_writes = 0;
        delta.no_uniform_keeps = false;
        T_NO_UNIFORM_KEEPS.set(false);
    });
}

/// Reads or changes `g_delta`.
#[inline(always)]
pub fn with_delta<R>(f: impl FnOnce(&mut Delta) -> R) -> R {
    G_THREAD_DELTA.with_borrow_mut(|state| f(&mut state.delta))
}

/// Adds [begin, end) to a delta's range list: extends a range it touches or overlaps, else appends
/// it. A full list widens the range that grows least instead (true then).
/// Fast path handles empty list and sequential extension of the newest entry inline; older-slot
/// scanning and full-list widening live out-of-line in [`append_range_slow`].
#[inline(always)]
fn append_range(
    begins: &mut [u64; Delta::MAX_WRITES],
    ends: &mut [u64; Delta::MAX_WRITES],
    count: &mut u32,
    begin: u64,
    end: u64,
) -> bool {
    let used = (*count as usize).min(Delta::MAX_WRITES);
    if used == 0 {
        begins[0] = begin;
        ends[0] = end;
        *count = 1;
        return false;
    }
    let last = used - 1;
    if begin <= ends[last] && begins[last] <= end {
        begins[last] = begins[last].min(begin);
        ends[last] = ends[last].max(end);
        return false;
    }
    if last > 0 {
        let prev = last - 1;
        if begin <= ends[prev] && begins[prev] <= end {
            begins[prev] = begins[prev].min(begin);
            ends[prev] = ends[prev].max(end);
            return false;
        }
    }
    append_range_slow(begins, ends, count, used, begin, end)
}

#[inline(never)]
fn append_range_slow(
    begins: &mut [u64; Delta::MAX_WRITES],
    ends: &mut [u64; Delta::MAX_WRITES],
    count: &mut u32,
    used: usize,
    begin: u64,
    end: u64,
) -> bool {
    let last = used - 1;
    for i in 0..last {
        if begin <= ends[i] && begins[i] <= end {
            begins[i] = begins[i].min(begin);
            ends[i] = ends[i].max(end);
            return false;
        }
    }
    if used < Delta::MAX_WRITES {
        begins[used] = begin;
        ends[used] = end;
        *count = (used + 1) as u32;
        return false;
    }
    let mut best = 0;
    let mut best_growth = u64::MAX;
    for i in 0..Delta::MAX_WRITES {
        let growth = (ends[i].max(end) - begins[i].min(begin)) - (ends[i] - begins[i]);
        if growth < best_growth {
            best = i;
            best_growth = growth;
        }
    }
    begins[best] = begins[best].min(begin);
    ends[best] = ends[best].max(end);
    true
}

#[inline]
pub fn note_bind(stage: usize, slot: u32) {
    if uniform_delta_enabled() {
        with_delta(|delta| delta.binds[stage] |= 1 << slot);
    }
}

pub const DEVICE_WRITE_RING_SIZE: usize = 64;

/// Goes up with each inline constant buffer device write.
#[must_use]
#[inline(always)]
pub fn device_write_serial() -> u64 {
    T_DEVICE_WRITE_SERIAL.get()
}

#[must_use]
#[inline(always)]
pub fn device_writes_clean_since(saved_serial: u64, begin: DAddr, end: DAddr) -> bool {
    let cur = T_DEVICE_WRITE_SERIAL.get();
    if saved_serial == cur {
        return true;
    }
    let diff = cur.wrapping_sub(saved_serial);
    if diff > DEVICE_WRITE_RING_SIZE as u64 {
        return false;
    }
    T_DEVICE_WRITE_RING.with(|ring| {
        (saved_serial..cur).all(|serial| {
            let write = ring[serial as usize & (DEVICE_WRITE_RING_SIZE - 1)].get();
            !(write.0 < end && begin < write.1)
        })
    })
}

/// Inline constant buffer data written to GPU addresses [begin, end).
#[inline]
pub fn note_constant_data(begin: GPUVAddr, end: GPUVAddr) {
    if enabled() {
        with_delta(|delta| {
            delta.no_uniform_keeps |= append_range(
                &mut delta.write_begin,
                &mut delta.write_end,
                &mut delta.num_writes,
                begin,
                end,
            );
        });
    }
}

/// The device addresses [begin, end) that inline constant buffer data landed on.
#[inline(always)]
pub fn note_device_data_unchecked(begin: DAddr, end: DAddr) {
    let serial = T_DEVICE_WRITE_SERIAL.get();
    T_DEVICE_WRITE_SERIAL.set(serial + 1);
    T_DEVICE_WRITE_RING.with(|ring| {
        ring[serial as usize & (DEVICE_WRITE_RING_SIZE - 1)].set((begin, end));
    });
    if !T_NO_UNIFORM_KEEPS.get() {
        G_THREAD_DELTA.with_borrow_mut(|state| {
            let overflow = append_range(
                &mut state.delta.device_begin,
                &mut state.delta.device_end,
                &mut state.delta.num_device_writes,
                begin,
                end,
            );
            if overflow {
                state.delta.no_uniform_keeps = true;
                T_NO_UNIFORM_KEEPS.set(true);
            }
        });
    }
}

/// Records both GPU and device inline constant buffer write ranges in a single `const` TLS access,
/// using the caller's already-loaded `full` (`enabled()`) flag.
#[inline(always)]
pub fn note_constant_and_device_data_with(
    full: bool,
    gpu_begin: GPUVAddr,
    gpu_end: GPUVAddr,
    dev_begin: DAddr,
    dev_end: DAddr,
) {
    let serial = T_DEVICE_WRITE_SERIAL.get();
    T_DEVICE_WRITE_SERIAL.set(serial + 1);
    T_DEVICE_WRITE_RING.with(|ring| {
        ring[serial as usize & (DEVICE_WRITE_RING_SIZE - 1)].set((dev_begin, dev_end));
    });
    if !T_NO_UNIFORM_KEEPS.get() {
        G_THREAD_DELTA.with_borrow_mut(|state| {
            let delta = &mut state.delta;
            if full {
                delta.no_uniform_keeps |= append_range(
                    &mut delta.write_begin,
                    &mut delta.write_end,
                    &mut delta.num_writes,
                    gpu_begin,
                    gpu_end,
                );
            }
            if !delta.no_uniform_keeps {
                delta.no_uniform_keeps = append_range(
                    &mut delta.device_begin,
                    &mut delta.device_end,
                    &mut delta.num_device_writes,
                    dev_begin,
                    dev_end,
                );
            }
            if delta.no_uniform_keeps {
                T_NO_UNIFORM_KEEPS.set(true);
            }
        });
    }
}

/// Records both GPU and device inline constant buffer write ranges in a single TLS borrow.
#[inline]
pub fn note_constant_and_device_data(
    gpu_begin: GPUVAddr,
    gpu_end: GPUVAddr,
    dev_begin: DAddr,
    dev_end: DAddr,
) {
    note_constant_and_device_data_with(enabled(), gpu_begin, gpu_end, dev_begin, dev_end);
}

pub fn note_device_data(begin: DAddr, end: DAddr) {
    if uniform_delta_enabled() {
        note_device_data_unchecked(begin, end);
    }
}
