//! The queue between the two halves of the graphics thread (`GpuSplit` in `video_core/gpu_split.h`
//! and `.cpp` (upstream reference)): a cache-line isolated lock-free SPSC ring of recycled batches with
//! coalesced 3D state writes (`StateBlock`), constant buffer writes (`CbData`), constant buffer
//! binds (`CbBind`), and instanced draws (`AddInstances`), zero per-send heap allocations, and
//! spin-then-park wakeups.
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::channel;
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::time::{Duration, Instant};

use crate::classes::Class;
use crate::memory_manager::DAddr;
use crate::renderer::Dirty;

/// `PublishEvery`: approximate 8-byte ring words that go over together while the back is busy
/// (ramps from `AFTER_WAIT_WORDS = 8` up to `256` under sustained bursts to cut per-batch ring
/// lock, `SeqCst`, and `BackState::run` overhead while keeping idle wakeups at 8 words).
const PUBLISH_EVERY_WORDS: usize = 256;
/// `PublishAfterWait`: words published immediately when the back is idle or right after a wait
/// (matches upstream `GpuSplit::PublishAfterWait = 8`).
const AFTER_WAIT_WORDS: usize = 8;
/// Initial entry vector capacity per batch.
const INITIAL_BATCH_ENTRIES: usize = 64;
/// Max state writes per batch before publishing.
const STATE_WRITES_PUBLISH: usize = 256;
/// Max CB words per batch before publishing.
const CB_WORDS_PUBLISH: usize = 256;
/// Power-of-two number of batch slots in the SPSC ring (2048 slots x 64..256 entries gives
/// ample burst headroom so `graphics` does not stall in `hand_over` while `draws` catches up,
/// matching upstream 8 MiB ring).
const RING_SLOTS: usize = 2048;
const RING_MASK: usize = RING_SLOTS - 1;
/// Batches preallocated at startup; remaining ring slots allocate lazily on demand.
const INITIAL_FREE_BATCHES: usize = 64;
/// Max registers coalesced into one `StateBlock` entry (matches upstream 128-reg block).
const MAX_STATE_BLOCK: u16 = 128;
/// Max words coalesced into one `CbData` entry (matches `CB_WORDS_PUBLISH` so up to 1 KiB
/// constant uploads stay in a single `write_bound_constant_buffer` call).
const MAX_CB_BLOCK: u16 = 256;
/// Bounded consumer micro-handoff iterations before parking (~500 ns, no `Instant::now` loop,
/// skipped completely when the front is sleeping or the back just woke idle).
const BACK_MICRO_PAUSE: u32 = 64;
/// Bounded producer micro-handoff iterations in `wait_until` / `take_free_batch` (~1 us, no
/// `Instant::now` loop) before parking cleanly.
const FRONT_MICRO_PAUSE: u32 = 128;

/// Cache-line padded wrapper preventing false sharing between producer and consumer atomics.
#[repr(align(128))]
struct CachePadded<U>(U);

/// Something the back does with its state `T`.
pub(crate) type Call<T> = Box<dyn FnOnce(&mut T) + Send>;

/// Coalesced metadata for a [`Entry::StateBlock`] entry, stored out-of-line in [`Batch::state_blocks`]
/// so [`Entry`] stays 16 bytes (`Copy`, 4 entries per cache line).
#[derive(Clone, Copy)]
pub(crate) struct StateBlockMeta {
    pub start: u32,
    pub count: u16,
    pub has_fast_draw_break: bool,
    pub first_break_method: u32,
    pub groups: Dirty,
    pub dirty_bits: [u64; 4],
}

/// Coalesced metadata for a [`Entry::CbData`] entry, stored out-of-line in [`Batch::cb_blocks`].
#[derive(Clone, Copy)]
pub(crate) struct CbDataMeta {
    pub base_offset: u32,
    pub start: u32,
    pub count: u16,
    pub slot_mask: u16,
    pub slot_last: [u8; 16],
    pub draw_pending: bool,
}

/// What the back does (16 bytes, `Copy`, zero drop glue).
#[derive(Clone, Copy)]
pub(crate) enum Entry {
    /// The entries behind it are for this channel.
    Channel(i32),
    /// A method of a class.
    Method { class: Class, method: u16, argument: u32, is_last_call: bool },
    /// Words for one method. They are the next `count` of [`Batch::words`].
    Multi { class: Class, method: u16, count: u32, pending: u32 },
    /// Coalesced block of non-executable 3D state register writes (`Kind::State`), indexed into
    /// [`Batch::state_blocks`].
    StateBlock { index: u32, count: u16 },
    /// Coalesced block of constant buffer data writes (`Kind::CbData`), indexed into
    /// [`Batch::cb_blocks`].
    CbData { index: u32, count: u16 },
    /// Fast constant buffer bind (`Kind::CbBind`).
    CbBind { stage: u8, raw_config: u32, draw_pending: bool },
    /// Coalesced `draw.begin(Subsequent)` instances (`Kind::AddInstances`).
    AddInstances { count: u32, topology: u32 },
    /// `FinishFrontMacro`: a macro of the 3D class that sent draws has ended.
    EndOfMacro,
    /// Zero-alloc end-of-command-list flush + fence release (`dma_pusher.cpp:378-385`).
    EndOfCommandList,
    /// Zero-alloc inline `nx2_fast_draw::break_unsplit(Reason::Call)`.
    FastDrawBreak,
    /// Zero-alloc inline `nx2_fast_draw::note_sync()`.
    FastDrawSync,
    /// Zero-alloc inline `renderer.nx2_note_owed_list_word(device, value)`.
    NoteOwedListWord { device: DAddr, value: u32 },
    /// Zero-alloc inline `renderer.nx2_release_list_slot(slot)`.
    ReleaseListSlot(u32),
    /// Zero-alloc inline `context.signal_sync_point(id)`.
    SignalSyncPoint(u32),
    /// Zero-alloc inline `context.wait_for_idle()`.
    WaitForIdle,
    /// General deferred closure (rare control-plane operations), indexed into [`Batch::calls`].
    Call(u32),
}

const _: () = assert!(size_of::<Entry>() == 16);

impl Entry {
    /// Number of ring positions advanced by this entry (`1` for single entries, `count` for
    /// coalesced blocks).
    #[inline]
    pub const fn positions(self) -> u64 {
        match self {
            Self::StateBlock { count, .. } | Self::CbData { count, .. } => count as u64,
            Self::AddInstances { count, .. } => count as u64,
            _ => 1,
        }
    }
}

pub(crate) struct Batch<T> {
    pub entries: Vec<Entry>,
    pub words: Vec<u32>,
    pub state_writes: Vec<u64>,
    pub state_blocks: Vec<StateBlockMeta>,
    pub cb_words: Vec<u32>,
    pub cb_blocks: Vec<CbDataMeta>,
    pub calls: Vec<Option<Call<T>>>,
    /// The position before its first entry.
    pub start: u64,
    /// The position behind its last entry.
    pub end: u64,
}

impl<T> Default for Batch<T> {
    fn default() -> Self {
        Self {
            entries: Vec::with_capacity(INITIAL_BATCH_ENTRIES),
            words: Vec::new(),
            state_writes: Vec::with_capacity(STATE_WRITES_PUBLISH),
            state_blocks: Vec::with_capacity(16),
            cb_words: Vec::with_capacity(CB_WORDS_PUBLISH),
            cb_blocks: Vec::with_capacity(16),
            calls: Vec::new(),
            start: 0,
            end: 0,
        }
    }
}

impl<T> Batch<T> {
    fn clear(&mut self) {
        self.entries.clear();
        self.words.clear();
        self.state_writes.clear();
        self.state_blocks.clear();
        self.cb_words.clear();
        self.cb_blocks.clear();
        self.calls.clear();
        self.start = 0;
        self.end = 0;
    }
}

/// Lock-free wake primitive: hot path checks a single `SeqCst` atomic bool with zero mutex locks.
#[repr(align(128))]
struct Wake {
    sleeping: AtomicBool,
    lock: Mutex<()>,
    cv: Condvar,
}

impl Default for Wake {
    fn default() -> Self {
        Self { sleeping: AtomicBool::new(false), lock: Mutex::new(()), cv: Condvar::new() }
    }
}

impl Wake {
    #[inline]
    fn notify_if_sleeping(&self) {
        if self.sleeping.load(Ordering::SeqCst) {
            let _guard = self.lock.lock().unwrap_or_else(PoisonError::into_inner);
            if self.sleeping.swap(false, Ordering::Relaxed) {
                self.cv.notify_all();
            }
        }
    }
}

/// What both sides see.
struct Common<T> {
    /// Work ring slots: written by front at `published & RING_MASK`, taken by back at `taken & RING_MASK`.
    work_slots: Box<[Mutex<Option<Batch<T>>>]>,
    /// Free recycled batch ring: returned by back at `free_head & RING_MASK`, popped by front at `free_tail & RING_MASK`.
    free_slots: Box<[Mutex<Option<Batch<T>>>]>,
    /// Producer-side published batch count.
    published: CachePadded<AtomicU64>,
    /// Producer-side popped free-batch count.
    free_tail: CachePadded<AtomicU64>,
    /// Consumer-side taken batch count.
    taken: CachePadded<AtomicU64>,
    /// Consumer-side returned free-batch count.
    free_head: CachePadded<AtomicU64>,
    /// Calls with the position that each comes behind, at the earliest.
    urgent: Mutex<Vec<(u64, Call<T>)>>,
    has_urgent: AtomicBool,
    /// The position up to which the back did everything.
    consumed: CachePadded<AtomicU64>,
    /// The position up to which all queued GPU fence operations have landed in guest memory.
    fenced_landed: CachePadded<AtomicU64>,
    /// The back has nothing to do.
    is_idle: CachePadded<AtomicBool>,
    /// The front sleeps until there is something to do (cache-line isolated from back flags).
    front_sleeps: CachePadded<AtomicBool>,
    /// The front end was dropped.
    front_gone: AtomicBool,
    /// The back's thread has ended.
    is_gone: AtomicBool,
    /// The position that the front sleeps for, or `u64::MAX` (cache-line isolated from front
    /// sleep/flag writes so `BackState::take` reads `waiting_target()` without false sharing).
    target: CachePadded<AtomicU64>,
    /// Lightweight flush request from front (`GpuSplit::RequestIdleHook`), e.g. when a pending
    /// GPU command-list copy tick has not been submitted to Vulkan yet.
    flush_requested: CachePadded<AtomicBool>,
    back_wake: Wake,
    front_wake: Wake,
}

impl<T> Common<T> {
    fn new() -> Self {
        let work_slots =
            (0..RING_SLOTS).map(|_| Mutex::new(None)).collect::<Vec<_>>().into_boxed_slice();
        let free_slots = (0..RING_SLOTS)
            .map(|i| {
                Mutex::new(if i < INITIAL_FREE_BATCHES { Some(Batch::default()) } else { None })
            })
            .collect::<Vec<_>>()
            .into_boxed_slice();
        Self {
            work_slots,
            free_slots,
            published: CachePadded(AtomicU64::new(0)),
            free_tail: CachePadded(AtomicU64::new(0)),
            taken: CachePadded(AtomicU64::new(0)),
            free_head: CachePadded(AtomicU64::new((RING_SLOTS - 1) as u64)),
            urgent: Mutex::default(),
            has_urgent: AtomicBool::new(false),
            consumed: CachePadded(AtomicU64::new(0)),
            fenced_landed: CachePadded(AtomicU64::new(0)),
            is_idle: CachePadded(AtomicBool::new(false)),
            front_sleeps: CachePadded(AtomicBool::new(false)),
            front_gone: AtomicBool::new(false),
            is_gone: AtomicBool::new(false),
            target: CachePadded(AtomicU64::new(u64::MAX)),
            flush_requested: CachePadded(AtomicBool::new(false)),
            back_wake: Wake::default(),
            front_wake: Wake::default(),
        }
    }

    #[inline]
    fn wake_front(&self) {
        self.front_wake.notify_if_sleeping();
    }

    #[inline]
    fn wake_back(&self) {
        self.back_wake.notify_if_sleeping();
    }
}

/// The front's end. Positions count entries.
pub(crate) struct Front<T> {
    batch: Batch<T>,
    /// Approximate 8-byte ring words accumulated in `batch` since the last publish.
    batch_words: usize,
    /// Adaptive publish threshold in ring words (`8 -> 16 -> 32 -> 64`, matching the upstream reference
    /// `GpuSplit::publish_every`).
    publish_every: usize,
    /// Behind the last entry sent, handed over or not.
    position: u64,
    channel: Option<i32>,
    write_seq: u64,
    free_read_seq: u64,
    publish_held: bool,
    common: Arc<Common<T>>,
}

/// The back's end.
pub(crate) struct Back<T> {
    read_seq: u64,
    free_write_seq: u64,
    /// True when the last wait parked without immediately receiving a batch, suppressing redundant
    /// micro-pauses on repeated idle wakeups (e.g. fence/list timeout checks).
    last_parked: bool,
    common: Arc<Common<T>>,
}

/// Both ends of a new queue.
pub(crate) fn ring<T>() -> (Front<T>, Back<T>) {
    let common = Arc::new(Common::<T>::new());
    let front = Front {
        batch: Batch::default(),
        batch_words: 0,
        publish_every: PUBLISH_EVERY_WORDS,
        position: 0,
        channel: None,
        write_seq: 0,
        free_read_seq: 0,
        publish_held: false,
        common: common.clone(),
    };
    let back =
        Back { read_seq: 0, free_write_seq: (RING_SLOTS - 1) as u64, last_parked: false, common };
    (front, back)
}

impl<T> Drop for Front<T> {
    fn drop(&mut self) {
        self.publish();
        self.common.front_gone.store(true, Ordering::SeqCst);
        self.common.wake_back();
    }
}

impl<T> Front<T> {
    /// `Position`: once the back [ran](Self::ran) this, it did all that was sent so far.
    #[inline]
    pub const fn position(&self) -> u64 {
        self.position
    }

    pub fn set_sleeping(&self, is_asleep: bool) {
        self.common.front_sleeps.0.store(is_asleep, Ordering::Release);
    }

    /// How far the back is.
    #[inline]
    pub fn last_run(&self) -> u64 {
        self.common.consumed.0.load(Ordering::Acquire)
    }

    /// Position up to which all back fence operations have landed in guest memory.
    #[inline]
    pub fn fenced_landed(&self) -> u64 {
        self.common.fenced_landed.0.load(Ordering::Acquire)
    }

    /// `Ran`: whether the back did everything before a position.
    #[inline]
    pub fn ran(&self, position: u64) -> bool {
        self.last_run() >= position
    }

    /// `FinishFrontMacro`.
    pub fn end_of_macro(&mut self) {
        self.push(Entry::EndOfMacro);
    }

    /// Zero-alloc end-of-command-list flush + fence check (`dma_pusher.cpp:378-385`).
    pub fn end_of_command_list(&mut self) {
        self.push(Entry::EndOfCommandList);
    }

    /// Zero-alloc fast draw break.
    pub fn fast_draw_break(&mut self) {
        self.push(Entry::FastDrawBreak);
    }

    /// Zero-alloc fast draw sync.
    pub fn fast_draw_sync(&mut self) {
        self.push(Entry::FastDrawSync);
    }

    /// Zero-alloc owed list word notification.
    pub fn note_owed_list_word(&mut self, device: DAddr, value: u32) {
        self.push(Entry::NoteOwedListWord { device, value });
    }

    /// Zero-alloc list slot release.
    pub fn release_list_slot(&mut self, slot: u32) {
        self.push(Entry::ReleaseListSlot(slot));
    }

    /// Zero-alloc syncpoint increment.
    pub fn signal_sync_point(&mut self, id: u32) {
        self.push(Entry::SignalSyncPoint(id));
    }

    /// Zero-alloc wait-for-idle.
    pub fn wait_for_idle(&mut self) {
        self.push(Entry::WaitForIdle);
    }

    /// Holds automatic batch publishing while true (`GpuSplit::PublishHold`).
    #[inline]
    pub fn set_publish_hold(&mut self, hold: bool) {
        self.publish_held = hold;
        if !hold {
            self.maybe_publish();
        }
    }

    #[inline(always)]
    fn maybe_publish(&mut self) {
        if self.publish_held {
            return;
        }
        if self.batch_words >= self.publish_every
            || (self.batch_words >= AFTER_WAIT_WORDS
                && self.common.is_idle.0.load(Ordering::Relaxed))
        {
            self.publish();
        }
    }

    fn push(&mut self, entry: Entry) {
        self.batch.entries.push(entry);
        self.position += 1;
        self.batch_words += 2;
        self.maybe_publish();
    }

    /// Coalesced non-executable 3D state register write (`GpuSplit::StateWrite`).
    /// `method_meta` packs `method (0..12) | watched (bit 12) | is_key (bit 13) | d0 (16..24) | d1 (24..32)`.
    #[inline]
    pub fn state_write(
        &mut self,
        method_meta: u32,
        value: u32,
        breaks_fast_draw: bool,
        groups: Dirty,
    ) {
        let packed = u64::from(method_meta) | (u64::from(value) << 32);
        let d0 = ((method_meta >> 16) & 0xff) as usize;
        let d1 = (method_meta >> 24) as usize;
        if let Some(Entry::StateBlock { index, count }) = self.batch.entries.last_mut()
            && *count < MAX_STATE_BLOCK
        {
            self.batch.state_writes.push(packed);
            *count += 1;
            let meta = &mut self.batch.state_blocks[*index as usize];
            meta.count = *count;
            meta.groups = meta.groups | groups;
            meta.dirty_bits[d0 >> 6] |= 1u64 << (d0 & 63);
            meta.dirty_bits[d1 >> 6] |= 1u64 << (d1 & 63);
            if breaks_fast_draw && !meta.has_fast_draw_break {
                meta.has_fast_draw_break = true;
                meta.first_break_method = method_meta & 0xfff;
            }
            self.position += 1;
            self.batch_words += 1;
            self.maybe_publish();
            return;
        }
        let start = self.batch.state_writes.len() as u32;
        self.batch.state_writes.push(packed);
        let mut dirty_bits = [0u64; 4];
        dirty_bits[d0 >> 6] |= 1u64 << (d0 & 63);
        dirty_bits[d1 >> 6] |= 1u64 << (d1 & 63);
        let index = self.batch.state_blocks.len() as u32;
        self.batch.state_blocks.push(StateBlockMeta {
            start,
            count: 1,
            has_fast_draw_break: breaks_fast_draw,
            first_break_method: if breaks_fast_draw { method_meta & 0xfff } else { 0 },
            groups,
            dirty_bits,
        });
        self.batch_words += 1;
        self.push(Entry::StateBlock { index, count: 1 });
    }

    /// Coalesced constant buffer data write (`GpuSplit::CbDataWrite`).
    #[inline]
    pub fn cb_data_write(&mut self, slot: u8, base_offset: u32, word: u32, draw_pending: bool) {
        let slot = (slot & 15) as usize;
        if let Some(Entry::CbData { index, count }) = self.batch.entries.last_mut()
            && *count < MAX_CB_BLOCK
        {
            let meta = &mut self.batch.cb_blocks[*index as usize];
            if meta.draw_pending == draw_pending
                && meta.base_offset.wrapping_add(u32::from(*count) * 4) == base_offset
            {
                let word_idx = *count as u8;
                self.batch.cb_words.push(word);
                meta.slot_mask |= 1u16 << slot;
                meta.slot_last[slot] = word_idx;
                *count += 1;
                meta.count = *count;
                self.position += 1;
                self.batch_words += usize::from((*count & 1) == 0);
                self.maybe_publish();
                return;
            }
        }
        let start = self.batch.cb_words.len() as u32;
        self.batch.cb_words.push(word);
        let mut slot_last = [0u8; 16];
        slot_last[slot] = 0;
        let index = self.batch.cb_blocks.len() as u32;
        self.batch.cb_blocks.push(CbDataMeta {
            base_offset,
            start,
            count: 1,
            slot_mask: 1u16 << slot,
            slot_last,
            draw_pending,
        });
        self.push(Entry::CbData { index, count: 1 });
    }

    /// Coalesced slice of constant buffer data writes (`CbData` block) for contiguous Increasing
    /// `CONST_BUFFER_DATA` methods starting at `first_slot`.
    #[inline]
    pub fn cb_data_words(
        &mut self,
        mut first_slot: u8,
        mut base_offset: u32,
        mut words: &[u32],
        draw_pending: bool,
    ) {
        while !words.is_empty() {
            if let Some(Entry::CbData { index, count }) = self.batch.entries.last_mut()
                && *count < MAX_CB_BLOCK
            {
                let meta = &mut self.batch.cb_blocks[*index as usize];
                if meta.draw_pending == draw_pending
                    && meta.base_offset.wrapping_add(u32::from(*count) * 4) == base_offset
                {
                    let take = words.len().min((MAX_CB_BLOCK - *count) as usize);
                    let base_idx = *count;
                    self.batch.cb_words.extend_from_slice(&words[..take]);
                    for k in 0..take {
                        let s = (usize::from(first_slot) + k) & 15;
                        meta.slot_mask |= 1u16 << s;
                        meta.slot_last[s] = (base_idx as usize + k) as u8;
                    }
                    *count += take as u16;
                    meta.count = *count;
                    self.position += take as u64;
                    self.batch_words += take.div_ceil(2);
                    first_slot = first_slot.wrapping_add(take as u8) & 15;
                    base_offset = base_offset.wrapping_add(take as u32 * 4);
                    words = &words[take..];
                    self.maybe_publish();
                    continue;
                }
            }
            let take = words.len().min(MAX_CB_BLOCK as usize);
            let start = self.batch.cb_words.len() as u32;
            self.batch.cb_words.extend_from_slice(&words[..take]);
            let mut slot_mask = 0u16;
            let mut slot_last = [0u8; 16];
            for k in 0..take {
                let s = (usize::from(first_slot) + k) & 15;
                slot_mask |= 1u16 << s;
                slot_last[s] = k as u8;
            }
            let index = self.batch.cb_blocks.len() as u32;
            self.batch.cb_blocks.push(CbDataMeta {
                base_offset,
                start,
                count: take as u16,
                slot_mask,
                slot_last,
                draw_pending,
            });
            self.batch.entries.push(Entry::CbData { index, count: take as u16 });
            self.position += take as u64;
            self.batch_words += 2 + take.div_ceil(2);
            first_slot = first_slot.wrapping_add(take as u8) & 15;
            base_offset = base_offset.wrapping_add(take as u32 * 4);
            words = &words[take..];
            self.maybe_publish();
        }
    }

    /// Fast constant buffer bind (`GpuSplit::CbBind`).
    pub fn cb_bind(&mut self, stage: usize, raw_config: u32, draw_pending: bool) {
        self.push(Entry::CbBind { stage: stage as u8, raw_config, draw_pending });
    }

    /// Coalesced `draw.begin(Subsequent)` instances (`GpuSplit::AddInstances`).
    #[inline]
    pub fn add_instances(&mut self, topology: u32) {
        self.add_instances_count(topology, 1);
    }

    /// Coalesced `draw.begin(Subsequent)` instances with explicit `add_count` (`FrontFlushInstances`).
    #[inline]
    pub fn add_instances_count(&mut self, topology: u32, add_count: u32) {
        if add_count == 0 {
            return;
        }
        if let Some(Entry::AddInstances { count, topology: prev_topo }) =
            self.batch.entries.last_mut()
            && *prev_topo == topology
        {
            *count += add_count;
            self.position += u64::from(add_count);
            return;
        }
        self.batch.entries.push(Entry::AddInstances { count: add_count, topology });
        self.position += u64::from(add_count);
        self.batch_words += 2;
        self.maybe_publish();
    }

    /// What is sent after this is for a channel. Returns `true` if a channel switch entry was sent.
    pub fn select(&mut self, channel: i32) -> bool {
        if self.channel != Some(channel) {
            self.channel = Some(channel);
            self.push(Entry::Channel(channel));
            true
        } else {
            false
        }
    }

    /// `Method`.
    pub fn method(&mut self, class: Class, method: usize, argument: u32, is_last_call: bool) {
        self.push(Entry::Method { class, method: method as u16, argument, is_last_call });
    }

    /// `MultiMethod`.
    pub fn multi_method(&mut self, class: Class, method: usize, words: &[u32], pending: usize) {
        self.batch.words.extend_from_slice(words);
        self.batch_words += words.len().div_ceil(2);
        let (count, pending) = (words.len() as u32, pending as u32);
        self.push(Entry::Multi { class, method: method as u16, count, pending });
    }

    /// `Defer`: the back calls `f` after everything that was sent before.
    pub fn defer(&mut self, f: impl FnOnce(&mut T) + Send + 'static) {
        let idx = self.batch.calls.len() as u32;
        self.batch.calls.push(Some(Box::new(f)));
        self.push(Entry::Call(idx));
    }

    /// `Publish`: hands over what was sent.
    pub fn publish(&mut self) {
        if !self.batch.entries.is_empty() {
            self.hand_over();
        }
    }

    #[inline(never)]
    fn take_free_batch(&mut self) -> Batch<T> {
        let common = &self.common;
        // Fast path: check if a recycled batch is ready.
        if self.free_read_seq == common.free_head.0.load(Ordering::Acquire) {
            if common.is_gone.load(Ordering::Acquire) {
                return Batch::default();
            }
            for _ in 0..FRONT_MICRO_PAUSE {
                if self.free_read_seq < common.free_head.0.load(Ordering::Acquire)
                    || common.is_gone.load(Ordering::Acquire)
                {
                    break;
                }
                std::hint::spin_loop();
            }
            if self.free_read_seq == common.free_head.0.load(Ordering::Acquire) {
                let mut guard =
                    common.front_wake.lock.lock().unwrap_or_else(PoisonError::into_inner);
                loop {
                    common.front_wake.sleeping.store(true, Ordering::SeqCst);
                    if self.free_read_seq < common.free_head.0.load(Ordering::SeqCst)
                        || common.is_gone.load(Ordering::SeqCst)
                    {
                        break;
                    }
                    guard =
                        common.front_wake.cv.wait(guard).unwrap_or_else(PoisonError::into_inner);
                }
                common.front_wake.sleeping.store(false, Ordering::Relaxed);
            }
            if common.is_gone.load(Ordering::Acquire)
                && self.free_read_seq == common.free_head.0.load(Ordering::Acquire)
            {
                return Batch::default();
            }
        }
        let idx = (self.free_read_seq as usize) & RING_MASK;
        let batch = common.free_slots[idx]
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take()
            .unwrap_or_default();
        self.free_read_seq += 1;
        common.free_tail.0.store(self.free_read_seq, Ordering::Release);
        batch
    }

    fn hand_over(&mut self) {
        self.batch_words = 0;
        self.publish_every = (self.publish_every * 2).min(PUBLISH_EVERY_WORDS);
        if self.common.is_gone.load(Ordering::Acquire) {
            self.batch.clear();
            return;
        }
        self.batch.end = self.position;
        let mut next = self.take_free_batch();
        if self.common.is_gone.load(Ordering::Acquire) {
            self.batch = next;
            self.batch.clear();
            self.batch.start = self.position;
            return;
        }
        next.start = self.position;
        let batch = std::mem::replace(&mut self.batch, next);
        let idx = (self.write_seq as usize) & RING_MASK;
        *self.common.work_slots[idx].lock().unwrap_or_else(PoisonError::into_inner) = Some(batch);
        self.write_seq += 1;
        self.common.published.0.store(self.write_seq, Ordering::SeqCst);
        self.common.wake_back();
    }

    /// `WaitUntil`: sleeps until the back did everything before a position. Whether something was left to do.
    pub fn wait_until(&mut self, position: u64) -> bool {
        struct ResetTarget<'a>(&'a AtomicU64);
        impl Drop for ResetTarget<'_> {
            fn drop(&mut self) {
                self.0.store(u64::MAX, Ordering::Relaxed);
            }
        }
        let position = position.min(self.position);
        if self.ran(position) {
            return false;
        }
        // Arm `target` BEFORE publishing and spinning so the back publishes `consumed` mid-batch
        // the instant it finishes `position` instead of waiting for the rest of a batch.
        self.common.target.0.store(position, Ordering::SeqCst);
        self.publish();
        // The upstream reference `gpu_split.cpp:640`: ramp publish size back up from `AFTER_WAIT_WORDS` after
        // waiting so the back restarts promptly with minimal starving latency.
        self.publish_every = AFTER_WAIT_WORDS;
        let common = &self.common;
        let _reset = ResetTarget(&common.target.0);
        for _ in 0..FRONT_MICRO_PAUSE {
            if common.consumed.0.load(Ordering::Acquire) >= position
                || common.is_gone.load(Ordering::Acquire)
            {
                return true;
            }
            std::hint::spin_loop();
        }
        let mut guard = common.front_wake.lock.lock().unwrap_or_else(PoisonError::into_inner);
        loop {
            common.front_wake.sleeping.store(true, Ordering::SeqCst);
            if common.consumed.0.load(Ordering::SeqCst) >= position
                || common.is_gone.load(Ordering::SeqCst)
            {
                break;
            }
            guard = common.front_wake.cv.wait(guard).unwrap_or_else(PoisonError::into_inner);
        }
        common.front_wake.sleeping.store(false, Ordering::Relaxed);
        true
    }

    /// `Run`: the back calls `f`, and its answer is waited for. `None` when the back has ended.
    pub fn run<R: Send + 'static>(
        &mut self,
        f: impl FnOnce(&mut T) -> R + Send + 'static,
    ) -> Option<R> {
        let (send, answer) = channel();
        self.defer(move |state| _ = send.send(f(state)));
        self.publish();
        self.publish_every = AFTER_WAIT_WORDS;
        answer.recv().ok()
    }

    /// The back calls `f` between two batches, as soon as it did everything before a position.
    pub fn urge(&mut self, after: u64, f: impl FnOnce(&mut T) + Send + 'static) {
        let after = after.min(self.position);
        let mut urgent = self.common.urgent.lock().unwrap_or_else(PoisonError::into_inner);
        if self.common.is_gone.load(Ordering::SeqCst) {
            return;
        }
        urgent.push((after, Box::new(f)));
        drop(urgent);
        self.common.has_urgent.store(true, Ordering::SeqCst);
        // Also without entries: a back that sleeps looks at the calls then.
        self.hand_over();
    }

    /// [`Self::urge`], and its answer is waited for. `None` when the back has ended.
    pub fn ask<R: Send + 'static>(
        &mut self,
        after: u64,
        f: impl FnOnce(&mut T) -> R + Send + 'static,
    ) -> Option<R> {
        let (send, answer) = channel();
        self.urge(after, move |state| _ = send.send(f(state)));
        self.publish_every = AFTER_WAIT_WORDS;
        answer.recv().ok()
    }

    /// Asks the back thread to flush deferred Vulkan work at its next boundary
    /// (`GpuSplit::RequestIdleHook`), without queueing an urgent callback or suspending `front`.
    #[inline]
    pub fn request_flush(&self) {
        if !self.common.flush_requested.0.swap(true, Ordering::SeqCst) {
            self.common.wake_back();
        }
    }
}

/// What [`Back::next`] found.
pub(crate) enum Next<T> {
    Batch(Batch<T>),
    /// None came in the time.
    Nothing,
    /// The front has ended.
    End,
}

impl<T> Back<T> {
    #[inline]
    pub fn front_sleeps(&self) -> bool {
        self.common.front_sleeps.0.load(Ordering::Acquire)
    }

    #[inline]
    pub fn has_urgent(&self) -> bool {
        self.common.has_urgent.load(Ordering::Acquire)
    }

    #[inline]
    fn pop_work(&mut self) -> Option<Batch<T>> {
        if self.read_seq == self.common.published.0.load(Ordering::Acquire) {
            return None;
        }
        let idx = (self.read_seq as usize) & RING_MASK;
        let batch =
            self.common.work_slots[idx].lock().unwrap_or_else(PoisonError::into_inner).take();
        self.read_seq += 1;
        self.common.taken.0.store(self.read_seq, Ordering::Release);
        self.last_parked = false;
        batch
    }

    /// Returns a queued batch immediately without sleeping, or `None` if the ring is empty.
    pub fn try_next(&mut self) -> Option<Next<T>> {
        if let Some(batch) = self.pop_work() {
            return Some(Next::Batch(batch));
        }
        if self.common.front_gone.load(Ordering::Acquire)
            && self.read_seq == self.common.published.0.load(Ordering::Acquire)
        {
            return Some(Next::End);
        }
        None
    }

    /// Performs a brief, producer-aware micro-handoff (~500 ns, no `Instant::now` busy-wait)
    /// when the front is actively producing and the back just finished a batch; returns `None`
    /// immediately when the front is sleeping or the back just woke idle so the caller can run
    /// its idle hook and park at 0% CPU.
    pub fn spin_for_next(&mut self, _wait: Option<Duration>) -> Option<Next<T>> {
        if let Some(next) = self.try_next() {
            return Some(next);
        }
        self.common.is_idle.0.store(true, Ordering::Relaxed);
        if self.common.flush_requested.0.load(Ordering::Acquire) {
            self.common.is_idle.0.store(false, Ordering::Relaxed);
            return Some(Next::Nothing);
        }
        if self.last_parked || self.common.front_sleeps.0.load(Ordering::Acquire) {
            return None;
        }
        for _ in 0..BACK_MICRO_PAUSE {
            if let Some(next) = self.try_next() {
                self.common.is_idle.0.store(false, Ordering::Relaxed);
                return Some(next);
            }
            if self.common.flush_requested.0.load(Ordering::Acquire) {
                self.common.is_idle.0.store(false, Ordering::Relaxed);
                return Some(Next::Nothing);
            }
            if self.common.front_sleeps.0.load(Ordering::Acquire) {
                break;
            }
            std::hint::spin_loop();
        }
        None
    }

    /// Parks cleanly on the condition variable after [`Self::spin_for_next`] returned `None` (and
    /// the caller ran its idle hook). Always clears `is_idle` on return.
    pub fn park_for_next(&mut self, wait: Option<Duration>, spin_start: Instant) -> Next<T> {
        if let Some(next) = self.try_next() {
            self.common.is_idle.0.store(false, Ordering::Relaxed);
            return next;
        }
        {
            let common = &self.common;
            let read_seq = self.read_seq;
            let mut guard = common.back_wake.lock.lock().unwrap_or_else(PoisonError::into_inner);
            loop {
                common.back_wake.sleeping.store(true, Ordering::SeqCst);
                if read_seq < common.published.0.load(Ordering::SeqCst)
                    || common.front_gone.load(Ordering::SeqCst)
                    || common.flush_requested.0.load(Ordering::SeqCst)
                {
                    break;
                }
                match wait {
                    Some(limit) => match limit.checked_sub(spin_start.elapsed()) {
                        Some(remaining) if !remaining.is_zero() => {
                            let (g, timeout) = common
                                .back_wake
                                .cv
                                .wait_timeout(guard, remaining)
                                .unwrap_or_else(PoisonError::into_inner);
                            guard = g;
                            if timeout.timed_out() {
                                break;
                            }
                        }
                        _ => break,
                    },
                    None => {
                        guard =
                            common.back_wake.cv.wait(guard).unwrap_or_else(PoisonError::into_inner);
                    }
                }
            }
            common.back_wake.sleeping.store(false, Ordering::Relaxed);
        }
        self.common.is_idle.0.store(false, Ordering::Relaxed);
        match self.try_next() {
            Some(next) => next,
            None => {
                self.last_parked = true;
                Next::Nothing
            }
        }
    }

    /// The next batch. `wait` is how long this sleeps for one, or `None` for as long as it takes.
    #[cfg(test)]
    pub fn next(&mut self, wait: Option<Duration>) -> Next<T> {
        let start = Instant::now();
        if let Some(next) = self.spin_for_next(wait) {
            return next;
        }
        self.park_for_next(wait, start)
    }

    /// The urgent calls whose position is reached.
    pub fn urgent(&mut self) -> Vec<Call<T>> {
        if !self.common.has_urgent.load(Ordering::Acquire) {
            return Vec::new();
        }
        let consumed = self.common.consumed.0.load(Ordering::Relaxed);
        let mut urgent = self.common.urgent.lock().unwrap_or_else(PoisonError::into_inner);
        let ready = urgent.extract_if(.., |(after, _)| *after <= consumed);
        let ready = ready.map(|(_, call)| call).collect();
        self.common.has_urgent.store(!urgent.is_empty(), Ordering::SeqCst);
        ready
    }

    /// Returns `true` if the front requested a deferred Vulkan flush (`request_flush`) and clears
    /// the flag.
    #[inline]
    pub fn take_flush_request(&self) -> bool {
        self.common.flush_requested.0.load(Ordering::Relaxed)
            && self.common.flush_requested.0.swap(false, Ordering::AcqRel)
    }

    /// Position the front is currently waiting for (`u64::MAX` when no wait is active).
    #[inline]
    pub fn waiting_target(&self) -> u64 {
        self.common.target.0.load(Ordering::Relaxed)
    }

    /// Publishes periodic in-batch `consumed` progress with a cheap `Release` store so the front's
    /// `last_run()` stays current without waiting for `done()`.
    #[inline]
    pub fn publish_progress(&self, pos: u64) {
        self.common.consumed.0.store(pos, Ordering::Release);
    }

    /// Publishes mid-batch progress `pos` and wakes the front when it is waiting for `<= pos`.
    #[cold]
    pub fn notify_mid_batch(&self, pos: u64) {
        self.common.consumed.0.fetch_max(pos, Ordering::SeqCst);
        self.common.wake_front();
    }

    /// Marks all back fence operations up to the current `consumed` position as landed.
    #[inline]
    pub fn mark_fences_landed(&self) {
        let consumed = self.common.consumed.0.load(Ordering::Relaxed);
        if consumed > self.common.fenced_landed.0.load(Ordering::Relaxed) {
            self.common.fenced_landed.0.store(consumed, Ordering::Release);
        }
    }

    /// Gives a batch back whose entries are all done.
    pub fn done(&mut self, mut batch: Batch<T>) {
        let end = batch.end;
        batch.clear();
        let idx = (self.free_write_seq as usize) & RING_MASK;
        *self.common.free_slots[idx].lock().unwrap_or_else(PoisonError::into_inner) = Some(batch);
        self.free_write_seq += 1;
        self.common.free_head.0.store(self.free_write_seq, Ordering::Release);
        self.common.consumed.0.store(end, Ordering::SeqCst);
        self.common.wake_front();
    }
}

impl<T> Drop for Back<T> {
    fn drop(&mut self) {
        // Whoever waits for the answer of a call hears that it goes.
        let mut urgent = self.common.urgent.lock().unwrap_or_else(PoisonError::into_inner);
        self.common.is_gone.store(true, Ordering::SeqCst);
        let calls = std::mem::take(&mut *urgent);
        drop(urgent);
        drop(calls);
        self.common.wake_front();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A back that notes what it is given.
    fn start() -> (Front<Vec<u32>>, std::thread::JoinHandle<Vec<u32>>) {
        let (front, mut back) = ring::<Vec<u32>>();
        let thread = std::thread::spawn(move || {
            let mut seen = Vec::new();
            loop {
                let mut batch = match back.next(None) {
                    Next::Batch(batch) => batch,
                    Next::Nothing => continue,
                    Next::End => break,
                };
                let mut at = 0;
                for &entry in &batch.entries {
                    match entry {
                        Entry::Channel(id) => seen.push(id.cast_unsigned()),
                        Entry::Method { argument, .. } => seen.push(argument),
                        Entry::Multi { count, .. } => {
                            seen.extend(&batch.words[at..at + count as usize]);
                            at += count as usize;
                        }
                        Entry::StateBlock { index, .. } => {
                            let meta = batch.state_blocks[index as usize];
                            let slice = &batch.state_writes
                                [meta.start as usize..meta.start as usize + meta.count as usize];
                            for &packed in slice {
                                seen.push((packed >> 32) as u32);
                            }
                        }
                        Entry::CbData { index, .. } => {
                            let meta = batch.cb_blocks[index as usize];
                            seen.extend(
                                &batch.cb_words[meta.start as usize
                                    ..meta.start as usize + meta.count as usize],
                            );
                        }
                        Entry::CbBind { raw_config, .. } => seen.push(raw_config),
                        Entry::AddInstances { count, .. } => seen.push(count),
                        Entry::EndOfMacro
                        | Entry::EndOfCommandList
                        | Entry::FastDrawBreak
                        | Entry::FastDrawSync
                        | Entry::NoteOwedListWord { .. }
                        | Entry::ReleaseListSlot(_)
                        | Entry::SignalSyncPoint(_)
                        | Entry::WaitForIdle => {}
                        Entry::Call(idx) => {
                            if let Some(f) = batch.calls[idx as usize].take() {
                                f(&mut seen);
                            }
                        }
                    }
                }
                back.done(batch);
                back.urgent().into_iter().for_each(|f| f(&mut seen));
            }
            seen
        });
        (front, thread)
    }

    #[test]
    fn the_back_does_all_of_it_in_order_and_the_front_can_wait_for_any_of_it() {
        let (mut front, thread) = start();
        front.select(7);
        front.select(7);
        let mut expected = vec![7];
        for n in 0..100_000 {
            match n % 3 {
                0 => front.method(Class::Threed, 1, n, true),
                1 => front.multi_method(Class::Threed, 1, &[n, n + 1], 2),
                _ => front.defer(move |seen| seen.push(n)),
            }
            expected.extend(if n % 3 == 1 { vec![n, n + 1] } else { vec![n] });
            if n % 9_973 == 0 {
                let position = front.position();
                front.wait_until(position);
                assert!(front.ran(position));
                assert_eq!(front.run(|seen| seen.len()), Some(expected.len()));
            }
        }
        front.publish();
        drop(front);
        assert_eq!(thread.join().unwrap(), expected);
    }

    #[test]
    fn coalesced_state_cb_and_instances_preserve_order_and_values() {
        let (mut front, thread) = start();
        front.state_write(10, 100, false, Dirty::ALL);
        front.state_write(11, 200, true, Dirty::TARGETS);
        front.cb_data_write(0, 0, 300, false);
        front.cb_data_write(1, 4, 400, false);
        front.cb_bind(0, 500, false);
        front.add_instances(4);
        front.add_instances_count(4, 5);
        front.add_instances_count(5, 3);
        let end_pos = front.position();
        front.publish();
        front.wait_until(end_pos);
        assert!(front.ran(end_pos));
        drop(front);
        assert_eq!(thread.join().unwrap(), vec![100, 200, 300, 400, 500, 6, 3]);
    }

    #[test]
    fn an_urgent_call_comes_behind_its_position_and_not_behind_all_of_it() {
        let (mut front, thread) = start();
        let (go, wait) = channel();
        front.method(Class::Threed, 1, 1, true);
        let after = front.position();
        front.publish();
        front.defer(move |_| wait.recv().unwrap());
        // The back sleeps at the end of the first batch or in the second.
        let (send, heard) = channel();
        front.urge(after, move |seen| send.send(seen.clone()).unwrap());
        go.send(()).unwrap();
        assert_eq!(heard.recv().unwrap()[0], 1);
        let last = front.position() + 1;
        front.method(Class::Threed, 1, 2, true);
        assert_eq!(front.ask(last, |seen| seen.clone()).unwrap(), [1, 2]);
        drop(front);
        assert_eq!(thread.join().unwrap(), [1, 2]);
    }

    #[test]
    fn a_front_without_a_back_waits_for_nothing() {
        let (mut front, back) = ring::<()>();
        drop(back);
        (0..100_000).for_each(|n| front.method(Class::Threed, 1, n, true));
        front.wait_until(front.position());
        assert_eq!(front.run(|()| 1), None);
        assert_eq!(front.ask(0, |()| 1), None);
    }

    #[test]
    fn wait_until_wakes_mid_batch_before_trailing_entries_finish() {
        use std::sync::Barrier;

        let (mut front, mut back) = ring::<()>();
        let gate = Arc::new(Barrier::new(2));
        let gate_back = gate.clone();
        let thread = std::thread::spawn(move || {
            while let Next::Batch(mut batch) = back.next(None) {
                let mut pos = batch.start;
                for &entry in &batch.entries {
                    let step = entry.positions();
                    if let Entry::Call(idx) = entry
                        && let Some(f) = batch.calls[idx as usize].take()
                    {
                        f(&mut ());
                    }
                    pos += step;
                    if back.waiting_target() <= pos {
                        back.notify_mid_batch(pos);
                    }
                }
                assert_eq!(pos, batch.end);
                back.done(batch);
            }
        });

        // Entry 1..=2: target position we wait for.
        front.state_write(0x10, 1, false, Dirty(0));
        front.state_write(0x11, 2, false, Dirty(0));
        let target = front.position();
        // Entry 3 in the SAME batch blocks on `gate` until the front wakes from `wait_until(target)`.
        front.defer(move |_| {
            gate_back.wait();
        });
        assert!(front.wait_until(target));
        // If `wait_until` waited for the entire batch, this would deadlock!
        gate.wait();
        drop(front);
        thread.join().unwrap();
    }

    #[test]
    fn cb_data_words_coalesces_contiguous_slices_and_respects_publish_hold() {
        let (mut front, thread) = start();
        front.set_publish_hold(true);
        front.cb_data_words(0, 0, &[10, 20, 30, 40], false);
        front.cb_data_words(4, 16, &[50, 60], false);
        // More than MAX_CB_BLOCK words splits cleanly across blocks.
        let big: Vec<u32> = (100..400).collect();
        front.cb_data_words(6, 24, &big, false);
        front.set_publish_hold(false);
        front.publish();
        drop(front);
        let mut expected = vec![10, 20, 30, 40, 50, 60];
        expected.extend(100..400);
        assert_eq!(thread.join().unwrap(), expected);
    }

    #[test]
    fn request_flush_wakes_sleeping_back() {
        let (front, mut back) = ring::<()>();
        let (tx, rx) = channel();
        let thread = std::thread::spawn(move || {
            let next = back.next(None);
            assert!(matches!(next, Next::Nothing));
            assert!(back.take_flush_request());
            assert!(!back.take_flush_request());
            tx.send(()).unwrap();
        });
        std::thread::sleep(Duration::from_millis(2));
        front.request_flush();
        rx.recv_timeout(Duration::from_secs(2)).expect("back woke on request_flush");
        drop(front);
        thread.join().unwrap();
    }

    #[test]
    fn front_sleeps_and_deduplicated_wakes_never_lose_batches() {
        let (mut front, mut back) = ring::<()>();
        let thread = std::thread::spawn(move || {
            let mut seen = 0u64;
            loop {
                match back.next(Some(Duration::from_micros(100))) {
                    Next::Batch(batch) => {
                        seen += batch.entries.len() as u64;
                        back.done(batch);
                    }
                    Next::Nothing => {}
                    Next::End => break,
                }
            }
            seen
        });

        let mut sent = 0u64;
        for round in 0..50u32 {
            front.set_sleeping(false);
            for i in 0..((round % 5) + 1) {
                front.method(Class::Threed, 1, round * 10 + i, true);
                sent += 1;
            }
            front.publish();
            if round % 2 == 0 {
                front.set_sleeping(true);
                std::thread::sleep(Duration::from_micros(80));
            }
        }
        front.set_sleeping(false);
        let pos = front.position();
        assert!(front.wait_until(pos) || front.ran(pos));
        drop(front);
        assert_eq!(thread.join().unwrap(), sent);
    }
}
