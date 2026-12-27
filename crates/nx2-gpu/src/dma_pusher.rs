//! `video_core/dma_pusher.h` and `dma_pusher.cpp` (upstream reference): reads command lists, and hands their methods to the engines.
//
// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
// SPDX-License-Identifier: GPL-2.0-or-later
//
// This is for both ways, with the graphics thread split ([`crate::split`]) and without. `signal_sync` is left out: only the setting
// `sync_memory_operations` sets it, which is off.

use std::collections::VecDeque;
use std::ops::Range;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::thread::JoinHandle;

use nx2_types::{Fence, GpuVa};

use crate::classes::Class;
use crate::engines::puller::Subchannel;
use crate::gpu::{Context, Hold, MACRO_REGISTERS_START};
use crate::gpu_written_lists::ListWords;
use crate::log;
use crate::memory_manager::{GPUVAddr, MemoryManager};
use crate::nx2_fast_draw::{self, Reason};
use crate::pushbuffer::Entry;
use crate::space::{Memory, SpaceSnapshot};
use crate::split::FrontList;

/// Bounded bucketed recycle pool for command-list snapshot buffers (`CommandWordsPool`), avoiding
/// per-submit `Vec<u32>` allocation and page-fault churn on large GPU submissions.
mod words_pool {
    use super::{Mutex, PoisonError};

    /// Smallest pooled capacity (256 words = 1 KiB); largest (1 MiB words = 4 MiB).
    const MIN_SHIFT: u32 = 8;
    const MAX_SHIFT: u32 = 20;
    const BUCKETS: usize = (MAX_SHIFT - MIN_SHIFT + 1) as usize;
    const MAX_PER_BUCKET: usize = 8;
    const MAX_POOL_WORDS: usize = 4 << 20; // 16 MiB total cap

    struct Pool {
        buckets: [Vec<Vec<u32>>; BUCKETS],
        total_words: usize,
    }

    static POOL: Mutex<Pool> =
        Mutex::new(Pool { buckets: [const { Vec::new() }; BUCKETS], total_words: 0 });

    fn bucket_of(cap: usize) -> Option<usize> {
        if cap == 0 || cap > (1 << MAX_SHIFT) {
            return None;
        }
        let shift = cap.next_power_of_two().trailing_zeros().max(MIN_SHIFT);
        Some((shift - MIN_SHIFT) as usize)
    }

    pub(super) fn take(len: usize) -> Vec<u32> {
        if len == 0 {
            return Vec::new();
        }
        let Some(idx) = bucket_of(len) else {
            return vec![0; len];
        };
        let mut buf = {
            let mut pool = POOL.lock().unwrap_or_else(PoisonError::into_inner);
            pool.buckets[idx].pop().inspect(|v| {
                pool.total_words = pool.total_words.saturating_sub(v.capacity());
            })
        }
        .unwrap_or_else(|| Vec::with_capacity(1 << (MIN_SHIFT + idx as u32)));
        buf.resize(len, 0);
        buf
    }

    pub(super) fn recycle(mut buf: Vec<u32>) {
        let cap = buf.capacity();
        if cap < (1 << MIN_SHIFT) || !cap.is_power_of_two() || cap > (1 << MAX_SHIFT) {
            return;
        }
        let idx = (cap.trailing_zeros() - MIN_SHIFT) as usize;
        buf.clear();
        let mut pool = POOL.lock().unwrap_or_else(PoisonError::into_inner);
        if pool.buckets[idx].len() < MAX_PER_BUCKET
            && pool.total_words.saturating_add(cap) <= MAX_POOL_WORDS
        {
            pool.total_words += cap;
            pool.buckets[idx].push(buf);
        }
    }
}

/// Result of a background `SnapshotCopier` re-snapshot job.
struct SnapshotResult {
    words: Vec<u32>,
    deferred: Vec<u32>,
}

struct SnapshotJob {
    memory: Memory,
    space: Arc<SpaceSnapshot>,
    device_space: Option<Arc<SpaceSnapshot>>,
    entries: Vec<Entry>,
    offsets: Vec<u32>,
    words: Vec<u32>,
    first_entry: usize,
    reply: Sender<SnapshotResult>,
}

/// Capacity of `SnapshotCopier`'s job ring (matches upstream `dma_pusher.h:291`).
const SNAPSHOT_COPIER_CAPACITY: usize = 256;

struct SnapshotQueue {
    jobs: VecDeque<SnapshotJob>,
    stop: bool,
}

struct SnapshotInner {
    queue: Mutex<SnapshotQueue>,
    has_work: Condvar,
    in_flight: AtomicUsize,
    idle_lock: Mutex<()>,
    idle_cv: Condvar,
}

impl SnapshotJob {
    fn execute(mut self) {
        let mut deferred = Vec::new();
        for at in self.first_entry..self.offsets.len() {
            let (Some(entry), Some(&offset)) = (self.entries.get(at), self.offsets.get(at)) else {
                continue;
            };
            let (offset, size) = (offset as usize, entry.size() as usize);
            let is_copied = match self.words.get_mut(offset..offset + size) {
                Some([]) => true,
                Some(to) => self.memory.read_snapshot(
                    &self.space,
                    self.device_space.as_deref(),
                    GpuVa(entry.address()),
                    bytemuck::cast_slice_mut(to),
                ),
                None => false,
            };
            if !is_copied {
                deferred.push(at as u32);
            }
        }
        let _ = self.reply.send(SnapshotResult { words: self.words, deferred });
    }
}

/// Background command-list re-snapshot worker (`DmaPusher::SnapshotCopier`, `dma_pusher.h:284`).
/// Lazily spawns the `"GPUSnapshot"` thread on first offloaded job and joins it cleanly on drop.
#[derive(Default)]
pub(crate) struct SnapshotCopier {
    inner: Option<(Arc<SnapshotInner>, JoinHandle<()>)>,
}

impl SnapshotCopier {
    fn ensure_started(&mut self) -> &Arc<SnapshotInner> {
        let (inner, _) = self.inner.get_or_insert_with(|| {
            let inner = Arc::new(SnapshotInner {
                queue: Mutex::new(SnapshotQueue { jobs: VecDeque::with_capacity(64), stop: false }),
                has_work: Condvar::new(),
                in_flight: AtomicUsize::new(0),
                idle_lock: Mutex::new(()),
                idle_cv: Condvar::new(),
            });
            let worker = Arc::clone(&inner);
            let handle = std::thread::Builder::new()
                .name("GPUSnapshot".to_owned())
                .spawn(move || {
                    // The upstream reference `dma_pusher.cpp:219`: keep GPUSnapshot on CCD0 guest cores so it
                    // never inherits or preempts `graphics`'s dedicated physical core.
                    nx2_types::affinity::pin_cpu_core(0);
                    loop {
                        let job = {
                            let mut q = worker.queue.lock().unwrap_or_else(PoisonError::into_inner);
                            while q.jobs.is_empty() && !q.stop {
                                q = worker.has_work.wait(q).unwrap_or_else(PoisonError::into_inner);
                            }
                            if let Some(job) = q.jobs.pop_front() {
                                job
                            } else {
                                return;
                            }
                        };
                        job.execute();
                        if worker.in_flight.fetch_sub(1, Ordering::AcqRel) == 1 {
                            let _g =
                                worker.idle_lock.lock().unwrap_or_else(PoisonError::into_inner);
                            worker.idle_cv.notify_all();
                        }
                    }
                })
                .expect("the system can start the GPUSnapshot thread");
            (inner, handle)
        });
        inner
    }

    /// Offloads a command-list re-snapshot job to the background thread. If the 256-entry ring is
    /// full, runs the copy synchronously on the caller thread (matching upstream `dma_pusher.cpp:210`).
    fn submit(&mut self, job: SnapshotJob) {
        let inner = self.ensure_started();
        let mut q = inner.queue.lock().unwrap_or_else(PoisonError::into_inner);
        if q.jobs.len() >= SNAPSHOT_COPIER_CAPACITY {
            drop(q);
            job.execute();
            return;
        }
        inner.in_flight.fetch_add(1, Ordering::AcqRel);
        q.jobs.push_back(job);
        drop(q);
        inner.has_work.notify_one();
    }

    /// `WaitForSnapshotCopies` (`dma_pusher.cpp:265`): blocks until all offloaded snapshot jobs
    /// have completed (called before mapping changes, sparse remaps, channel close, and shutdown).
    pub(crate) fn wait_all(&self) {
        let Some((inner, _)) = &self.inner else { return };
        if inner.in_flight.load(Ordering::Acquire) == 0 {
            return;
        }
        let mut g = inner.idle_lock.lock().unwrap_or_else(PoisonError::into_inner);
        while inner.in_flight.load(Ordering::Acquire) != 0 {
            g = inner.idle_cv.wait(g).unwrap_or_else(PoisonError::into_inner);
        }
    }
}

impl Drop for SnapshotCopier {
    fn drop(&mut self) {
        if let Some((inner, handle)) = self.inner.take() {
            {
                let mut q = inner.queue.lock().unwrap_or_else(PoisonError::into_inner);
                q.stop = true;
            }
            inner.has_work.notify_all();
            let _ = handle.join();
        }
    }
}

/// Handle for an in-flight background snapshot job on a [`CommandList`].
pub(crate) struct SnapshotHandle(Receiver<SnapshotResult>);

impl std::fmt::Debug for SnapshotHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("SnapshotHandle(..)")
    }
}

/// `CommandList`: what was handed in together.
#[derive(Debug, Default)]
pub(crate) struct CommandList {
    pub command_lists: Vec<Entry>,
    /// Words that come in place of entries.
    pub prefetch_command_list: Vec<u32>,
    /// The words of the entries as they were when they were handed in, and where each entry's start.
    pub submitted_words: Vec<u32>,
    pub submitted_offsets: Vec<u32>,
    /// Entries whose words were not copied, in order.
    pub deferred_entries: Vec<u32>,
    /// [`DmaPusher::suspensions`] when the words were copied.
    pub snapshot_suspensions: u64,
    /// In-flight background `SnapshotCopier` refresh job, if any (`WaitForCopyJob`).
    pub snapshot_job: Option<SnapshotHandle>,
    /// The list starts when all of these are reached.
    pub wait: Vec<Fence>,
    /// Syncpoints that go up once it is done, and by how much (`BuildIncrementCountCommandList`).
    pub raise: Vec<(u32, u32)>,
    /// Its number among all work.
    pub number: u64,
}

impl CommandList {
    /// `WaitForCopyJob` (`dma_pusher.cpp:250`): waits for any offloaded background snapshot job
    /// on this list and restores its refreshed words and deferred entries.
    pub(crate) fn wait_for_copy_job(&mut self) {
        if let Some(SnapshotHandle(rx)) = self.snapshot_job.take()
            && let Ok(res) = rx.recv()
        {
            self.submitted_words = res.words;
            self.deferred_entries = res.deferred;
        }
    }
}

/// `DmaPusher::DmaState`, without `dma_get` and `dma_word_offset`: only traces and the macros of the first Switch ask where a
/// word came from.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct DmaState {
    /// Current method.
    pub method: u32,
    /// Current subchannel.
    pub subchannel: u32,
    /// Current method count.
    pub method_count: u32,
    /// Current command's NI flag.
    pub non_incrementing: bool,
    pub is_last_call: bool,
}

/// `DmaPusher::ParkedMethod`: a method whose arguments a later entry has.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ParkedMethod {
    pub method: u32,
    pub subchannel: u32,
    pub method_count: u32,
    pub non_incrementing: bool,
    pub increment_once: bool,
    pub resume_address: GPUVAddr,
}

/// `max_parked_methods`.
const MAX_PARKED_METHODS: usize = 16;

/// `NON_PULLER_METHODS`: methods below this one are the channel's own.
const NON_PULLER_METHODS: u32 = 0x40;

/// `DmaPusher`.
pub(crate) struct DmaPusher {
    /// Counts up when the channel stops and when it goes on. Odd means that it is stopped. Whoever hands in lists reads it.
    pub suspensions: Arc<AtomicU64>,
    /// Queue of command lists to be processed.
    pub dma_pushbuffer: VecDeque<CommandList>,
    /// Index within a command list within the pushbuffer.
    pub dma_pushbuffer_subindex: usize,
    pub dma_state: DmaState,
    pub dma_increment_once: bool,
    /// Where the current entry goes on after a stop, in words.
    pub command_resume_offset: usize,
    pub parked_methods: Vec<ParkedMethod>,
    /// Behind the last entry, when a method of it still needs arguments.
    pub split_method_end: GPUVAddr,
    /// What each subchannel is bound to.
    pub subchannels: [Subchannel; 8],
    /// For a renderer that is not written after the reference's: where memory did not have its work yet when the lists last waited
    /// for it, as [`crate::Renderer::newer`] gave it.
    pub newer: Vec<Range<u64>>,
}

impl Default for DmaPusher {
    fn default() -> Self {
        // `ChannelState::Init` binds the first five.
        let engines = [Class::Threed, Class::Compute, Class::Upload, Class::Twod, Class::Copy];
        let bound = |at: usize| engines.get(at).map(|&class| Subchannel::Engine(class));
        Self {
            suspensions: Arc::default(),
            dma_pushbuffer: VecDeque::new(),
            dma_pushbuffer_subindex: 0,
            dma_state: DmaState::default(),
            dma_increment_once: false,
            command_resume_offset: 0,
            parked_methods: Vec::new(),
            split_method_end: 0,
            subchannels: std::array::from_fn(|at| bound(at).unwrap_or_default()),
            newer: Vec::new(),
        }
    }
}

/// `SplitResumesLater`: whether the arguments that a method still needs come in a later entry of the same list.
fn split_resumes_later(list: &CommandList, first_entry: usize, address: GPUVAddr) -> bool {
    let mut later = list.command_lists.iter().skip(first_entry);
    later.any(|entry| entry.size() > 0 && entry.address() == address)
}

/// `RefreshSnapshot`: reads the words of a list from memory again, as they may have changed since they were copied.
fn refresh_snapshot(
    memory: MemoryManager<'_>,
    list: &mut CommandList,
    now: u64,
    first_entry: usize,
) {
    list.snapshot_suspensions = now;
    let entries = first_entry..list.submitted_offsets.len();
    copy_entries(memory, list, entries.map(|index| index as u32));
}

/// Copies the words of entries. What is not mapped is deferred, so that this is said when the entry runs.
fn copy_entries(
    memory: MemoryManager<'_>,
    list: &mut CommandList,
    entries: impl Iterator<Item = u32>,
) {
    let mut deferred = Vec::new();
    for index in entries {
        let at = index as usize;
        let (Some(entry), Some(&offset)) =
            (list.command_lists.get(at), list.submitted_offsets.get(at))
        else {
            continue;
        };
        let (offset, size) = (offset as usize, entry.size() as usize);
        let is_copied = match list.submitted_words.get_mut(offset..offset + size) {
            Some([]) => true,
            Some(to) => memory.read_block_unsafe(entry.address(), bytemuck::cast_slice_mut(to)),
            None => false,
        };
        if !is_copied {
            deferred.push(index);
        }
    }
    list.deferred_entries = deferred;
}

impl CommandList {
    /// The entries of a console that runs, with their words as they are now (nvhost_gpu.cpp:484-514). `suspensions` is
    /// [`DmaPusher::suspensions`] of before the copy: a stop during it counts as one after it.
    pub fn submitted(memory: MemoryManager<'_>, entries: &[u64], suspensions: u64) -> Self {
        let mut list = Self {
            command_lists: entries.iter().copied().map(Entry).collect(),
            snapshot_suspensions: suspensions,
            ..Self::default()
        };
        let mut words = 0;
        for entry in &list.command_lists {
            list.submitted_offsets.push(words);
            words += entry.size() as u32;
        }
        list.submitted_words = words_pool::take(words as usize);
        copy_entries(memory, &mut list, 0..entries.len() as u32);
        list
    }
}

impl DmaPusher {
    /// `Push`.
    pub fn push(&mut self, memory: MemoryManager<'_>, mut list: CommandList) {
        let now = self.suspensions.load(Ordering::Acquire);
        if !list.submitted_offsets.is_empty() && now & 1 == 0 {
            if list.snapshot_suspensions != now {
                refresh_snapshot(memory, &mut list, now, 0);
            } else {
                let deferred = std::mem::take(&mut list.deferred_entries);
                copy_entries(memory, &mut list, deferred.into_iter());
            }
        }
        self.dma_pushbuffer.push_back(list);
    }

    /// `ResolveSplitMethod`: before the entry at `entry`, keeps a method that a later entry goes on with, and takes up one
    /// that this entry goes on with.
    fn resolve_split_method(&mut self, entry: GPUVAddr, park_current: bool) {
        let found = self.parked_methods.iter().position(|parked| parked.resume_address == entry);
        let state = &mut self.dma_state;
        let can_park =
            park_current || (found.is_some() && state.method < MACRO_REGISTERS_START as u32);
        let resume = found.map(|index| self.parked_methods.remove(index));
        if can_park && state.method_count != 0 && entry != self.split_method_end {
            if self.parked_methods.len() >= MAX_PARKED_METHODS {
                let oldest = self.parked_methods.remove(0);
                log::error(format_args!(
                    "Too many parked methods; dropping method {:#x} with {} arguments left",
                    oldest.method, oldest.method_count
                ));
            }
            self.parked_methods.push(ParkedMethod {
                method: state.method,
                subchannel: state.subchannel,
                method_count: state.method_count,
                non_incrementing: state.non_incrementing,
                increment_once: self.dma_increment_once,
                resume_address: self.split_method_end,
            });
            state.method_count = 0;
            self.dma_increment_once = false;
        }
        if let Some(resume) = resume.filter(|_| state.method_count == 0) {
            state.method = resume.method;
            state.subchannel = resume.subchannel;
            state.method_count = resume.method_count;
            state.non_incrementing = resume.non_incrementing;
            self.dma_increment_once = resume.increment_once;
            self.split_method_end = entry;
        }
    }

    /// `SetState`.
    const fn set_state(&mut self, header: u32) {
        self.dma_state.method = header & 0x1fff;
        self.dma_state.subchannel = header >> 13 & 7;
        self.dma_state.method_count = header >> 16 & 0x1fff;
    }
}

impl Context<'_> {
    /// `DispatchCalls`.
    pub(crate) fn dispatch_calls(&mut self) {
        self.channel.dma_pusher.dma_state.is_last_call = true;
        while !self.shared.is_stopping() && self.step() {
            // This stands in for C++'s fencing thread (`ReleaseThreadFunc`, fence_manager.h:502), which releases fences while a
            // list runs. Here it happens between two entries, on the one thread.
            if self.shared.renderer.has_pending_fences() {
                self.release_fences(false);
            }
        }
        if let Some(split) = self.shared.split.as_deref_mut() {
            split.ring.end_of_command_list();
            let pos = split.ring.position();
            split.writes.note_caches(pos);
            split.ring.publish();
            (self.shared.busy, self.shared.sent) = (true, true);
            return;
        }
        nx2_fast_draw::break_unsplit(Reason::Call);
        // `OnCommandListEnd`, after `FlushCommands`. Others start their work when all channels have come to a stop.
        if self.shared.renderer.is_rasterizer() {
            self.shared.renderer.flush_commands();
            self.release_fences(false);
        }
    }

    /// Whether the front list's syncpoints are reached. The channel is held until they are. the upstream reference does not wait here: this
    /// is what [`crate::GpuPort::submit`] promises for its `wait`.
    fn has_reached_syncpoints(&mut self) -> bool {
        let Self { shared, channel } = self;
        let pusher = &mut channel.dma_pusher;
        let Some(list) = pusher.dma_pushbuffer.front_mut() else { return true };
        list.wait.retain(|fence| !fence.reached(shared.syncpoints.value(fence.id)));
        match list.wait.first() {
            Some(&Fence { id, value }) => {
                if channel.hold.is_none() {
                    pusher.suspensions.fetch_add(1, Ordering::Release);
                }
                channel.hold = Some(Hold::Syncpoint { id, value });
                false
            }
            None => {
                if matches!(channel.hold, Some(Hold::Syncpoint { .. })) {
                    channel.hold = None;
                    pusher.suspensions.fetch_add(1, Ordering::Release);
                }
                true
            }
        }
    }

    /// `Step`. `false` when there is nothing to do, or the channel waits.
    fn step(&mut self) -> bool {
        if self.channel.dma_pusher.dma_pushbuffer.is_empty() {
            return false;
        }
        // The entry behind it is read again from its start, and what was copied for it is there now.
        if let Some(Hold::List { tick }) = self.channel.hold {
            if !self.is_list_done(tick) {
                return false;
            }
            if self.is_front() && self.channel.front.list.is_none() {
                self.channel.front.resumed_list_read = true;
            }
            self.channel.hold = None;
        }
        // Only a resume counts, and whether it was one shows in the count.
        let before = self.channel.dma_pusher.suspensions.load(Ordering::Acquire);
        if !self.has_reached_syncpoints() || !self.resume_acquire() {
            self.channel.front.resumed_list_read = false;
            return false;
        }
        let now = self.channel.dma_pusher.suspensions.load(Ordering::Acquire);
        if now != before {
            self.refresh_snapshots(now);
        }

        let pusher = &mut self.channel.dma_pusher;
        let (subindex, resume_offset) =
            (pusher.dma_pushbuffer_subindex, pusher.command_resume_offset);
        let Some(command_list) = pusher.dma_pushbuffer.front_mut() else { return false };
        command_list.wait_for_copy_job();
        if subindex == 0 && resume_offset == 0 {
            self.shared.counts.submits += 1;
        }

        if command_list.command_lists.is_empty() && command_list.prefetch_command_list.is_empty() {
            // We've gone through the current list, pop it from the queue
            self.pop_list();
            return true;
        }

        if !command_list.prefetch_command_list.is_empty() {
            // Prefetched command list from nvdrv, used for things like synchronization
            let words = std::mem::take(&mut command_list.prefetch_command_list);
            if resume_offset == 0 {
                self.shared.counts.words += words.len() as u64;
            }
            let processed = self.process_commands(&words[resume_offset.min(words.len())..]);
            let pusher = &mut self.channel.dma_pusher;
            pusher.command_resume_offset += processed;
            if self.channel.puller.has_pending_acquire() || self.shared.stopped.is_some() {
                if let Some(list) = pusher.dma_pushbuffer.front_mut() {
                    list.prefetch_command_list = words;
                }
                return false;
            }
            pusher.command_resume_offset = 0;
            self.pop_list();
            return true;
        }

        let Some(&header) = command_list.command_lists.get(subindex) else {
            self.pop_list();
            return true;
        };
        if resume_offset == 0 {
            self.shared.counts.entries += 1;
        }
        // Lists are read ahead. Only behind such an entry they have what was written by the work before it.
        if !self.shared.renderer.is_rasterizer() && header.waits() && resume_offset == 0 {
            pusher.newer = if self.shared.busy { self.shared.renderer.newer() } else { Vec::new() };
        }
        if let Some(split) = self.shared.split.as_deref_mut()
            && header.waits()
            && resume_offset == 0
        {
            split.writes.note_sync(split.ring.position());
        }
        if header.conditional() {
            self.shared.unknown("a GPFIFO entry with a condition".into());
        }
        if header.size() > 0 {
            if !self.process_entry(header, subindex) {
                return false;
            }
        } else if header.opcode() != 0 {
            self.shared.unknown(format!("GPFIFO entry with the opcode {}", header.opcode()));
        }

        let pusher = &mut self.channel.dma_pusher;
        pusher.dma_pushbuffer_subindex += 1;
        let entries = pusher.dma_pushbuffer.front().map_or(0, |list| list.command_lists.len());
        if pusher.dma_pushbuffer_subindex >= entries {
            // We've gone through the current list, pop it from the queue
            for parked in std::mem::take(&mut pusher.parked_methods) {
                log::error(format_args!(
                    "Submission ended with parked method {:#x} waiting for {} arguments at {:#x}",
                    parked.method, parked.method_count, parked.resume_address
                ));
            }
            self.pop_list();
        }
        true
    }

    /// Takes the front list away, and counts its syncpoints up: the list that `BuildIncrementCountCommandList` makes waits for
    /// idle and has an increment for each.
    fn pop_list(&mut self) {
        let pusher = &mut self.channel.dma_pusher;
        pusher.dma_pushbuffer_subindex = 0;
        let Some(mut list) = pusher.dma_pushbuffer.pop_front() else { return };
        list.wait_for_copy_job();
        words_pool::recycle(list.submitted_words);
        if !list.raise.is_empty() {
            self.wait_for_idle();
        }
        for (id, count) in list.raise {
            (0..count).for_each(|_| self.signal_sync_point(id));
        }
    }

    /// The words of all queued lists are read from memory again: they can change while a channel
    /// waits (`RefreshSnapshot` + `SnapshotCopier`, `dma_pusher.cpp:477-520`). The resumed front
    /// list refreshes synchronously so execution resumes immediately, while any queued lists
    /// behind it are offloaded to the `"GPUSnapshot"` background thread.
    fn refresh_snapshots(&mut self, now: u64) {
        // Publish what the front sent before copying snapshots so the back keeps working meanwhile
        // (`dma_pusher.cpp:477`).
        if let Some(split) = self.shared.split.as_deref_mut() {
            split.ring.publish();
        }
        let pusher = &mut self.channel.dma_pusher;
        let (subindex, resume_offset) =
            (pusher.dma_pushbuffer_subindex, pusher.command_resume_offset);
        if !self.shared.renderer.is_rasterizer() && self.shared.busy {
            pusher.newer = self.shared.renderer.newer();
        }
        let mut lists = std::mem::take(&mut pusher.dma_pushbuffer);
        let first_entry = subindex + usize::from(resume_offset != 0);
        // Refresh the resumed front list synchronously on the GPU front thread.
        if let Some(front_list) = lists.front_mut() {
            front_list.wait_for_copy_job();
            if !front_list.submitted_offsets.is_empty() {
                let memory = self.gpu_memory();
                refresh_snapshot(memory, front_list, now, first_entry);
            }
        }
        // Offload queued lists behind the front list to `SnapshotCopier` using a cheap O(1)
        // `Arc<SpaceSnapshot>` clone.
        if lists.len() > 1 {
            let space_snap =
                self.shared.spaces.get(&self.channel.space).map(crate::space::Space::snapshot);
            let dev_snap = self.shared.memory.device.as_ref().map(crate::space::Space::snapshot);
            if let Some(space_snap) = space_snap {
                for list in lists.iter_mut().skip(1) {
                    list.wait_for_copy_job();
                    if list.submitted_offsets.is_empty() {
                        continue;
                    }
                    list.snapshot_suspensions = now;
                    let words = std::mem::take(&mut list.submitted_words);
                    let (reply, rx) = channel();
                    self.shared.snapshot_copier.submit(SnapshotJob {
                        memory: self.shared.memory.clone(),
                        space: Arc::clone(&space_snap),
                        device_space: dev_snap.clone(),
                        entries: list.command_lists.clone(),
                        offsets: list.submitted_offsets.clone(),
                        words,
                        first_entry: 0,
                        reply,
                    });
                    list.snapshot_job = Some(SnapshotHandle(rx));
                }
            } else {
                let memory = self.gpu_memory();
                for list in lists.iter_mut().skip(1) {
                    list.wait_for_copy_job();
                    if !list.submitted_offsets.is_empty() {
                        refresh_snapshot(memory, list, now, 0);
                    }
                }
            }
        }
        self.channel.dma_pusher.dma_pushbuffer = lists;
    }

    /// `IsGpuWrittenCommands`.
    pub(crate) fn is_gpu_written_commands(&mut self, address: GPUVAddr, size: usize) -> bool {
        self.shared.renderer.is_rasterizer()
            && self.runs(address, size).into_iter().any(|(place, part)| {
                self.shared.renderer.may_be_gpu_written(place, part.len() as u64)
            })
    }

    /// `IsMemoryDirty` of an entry, for a renderer that is not written after the reference's: it was asked for all of it when the
    /// lists waited.
    fn is_entry_dirty(&mut self, address: GPUVAddr, size: usize) -> bool {
        self.shared.is_in(self.channel.space, address, size, &self.channel.dma_pusher.newer)
    }

    /// The channel waits for the words of an entry.
    fn hold_list(&mut self, tick: u64, subindex: usize, resume_offset: usize) {
        self.channel.hold = Some(Hold::List { tick });
        // `Shared::finish` waits for it.
        self.shared.busy = true;
        if resume_offset == 0 {
            // `step` counts it again.
            self.shared.counts.submits -= u64::from(subindex == 0);
            self.shared.counts.entries -= 1;
        }
    }

    /// The part of `Step` for an entry with words. `false` when the channel waits before its end.
    fn process_entry(&mut self, header: Entry, subindex: usize) -> bool {
        let (address, size) = (header.address(), header.size() as usize);
        let pusher = &mut self.channel.dma_pusher;
        let resume_offset = pusher.command_resume_offset;
        let Some(command_list) = pusher.dma_pushbuffer.front() else { return false };
        if resume_offset == 0 {
            let state = &pusher.dma_state;
            let park_call = state.method_count != 0
                && state.method < MACRO_REGISTERS_START as u32
                && address != pusher.split_method_end
                && size as u32 != state.method_count
                && split_resumes_later(command_list, subindex + 1, pusher.split_method_end);
            if park_call || !pusher.parked_methods.is_empty() {
                pusher.resolve_split_method(address, park_call);
            }
        }

        // Resume and GPU-written entries need live words, even after a flush cleared dirty state.
        // The front of the split has the back look for them.
        let is_front = self.is_front();
        let gpu_written = !is_front && self.is_gpu_written_commands(address, size * 4);
        let is_rasterizer = self.shared.renderer.is_rasterizer();
        let is_dirty = !is_rasterizer && self.is_entry_dirty(address, size * 4);
        let pusher = &mut self.channel.dma_pusher;
        let suspensions = pusher.suspensions.load(Ordering::Acquire);
        let Some(command_list) = pusher.dma_pushbuffer.front_mut() else { return false };
        let is_deferred = command_list.deferred_entries.binary_search(&(subindex as u32)).is_ok();
        let offset = command_list
            .submitted_offsets
            .get(subindex)
            .map(|offset| *offset as usize)
            .filter(|offset| offset + size <= command_list.submitted_words.len());
        let mut submitted = offset.filter(|_| {
            command_list.snapshot_suspensions & 1 == 0
                && command_list.snapshot_suspensions == suspensions
                && resume_offset == 0
                && !is_deferred
                && !gpu_written
                && !is_dirty
        });

        let is_image_written = is_rasterizer
            && !is_front
            && self.flush_cached_commands(address, size * 4, submitted.is_none());
        if is_image_written {
            submitted = None;
        }

        // `None`: they are in the snapshot.
        let words = if is_front {
            match self.front_list(address, size, submitted.is_some(), resume_offset == 0) {
                FrontList::Copied => None,
                FrontList::Words(words) => Some(words),
                FrontList::Unmapped => Some(Vec::new()),
                FrontList::PendingTick(tick) => {
                    self.hold_list(tick, subindex, resume_offset);
                    return false;
                }
                FrontList::Later => {
                    self.hold_list(0, subindex, resume_offset);
                    return false;
                }
            }
        } else if submitted.is_some() {
            None
        } else if is_rasterizer && gpu_written && !is_image_written {
            match self.read_gpu_written_commands(address, size) {
                ListWords::Words(words) => Some(words),
                ListWords::Unmapped => Some(Vec::new()),
                ListWords::Later(tick) => {
                    self.hold_list(tick, subindex, resume_offset);
                    return false;
                }
            }
        } else if is_dirty {
            Some(self.read_words(address, size).unwrap_or_default())
        } else {
            let mut words = vec![0u32; size];
            let is_mapped = self.read_block_unsafe(address, bytemuck::cast_slice_mut(&mut words));
            Some(if is_mapped { words } else { Vec::new() })
        };

        let pusher = &mut self.channel.dma_pusher;
        if resume_offset == 0 {
            let counts = &mut self.shared.counts;
            counts.words += size as u64;
            if pusher.dma_state.method_count != 0 {
                counts.carried += 1;
                counts.carried_apart += u64::from(address != pusher.split_method_end);
            }
        }
        let processed = match (submitted, words) {
            (_, Some(words)) if words.is_empty() => {
                self.shared.unknown("a command list where nothing is mapped".into());
                0
            }
            (_, Some(words)) => self.process_commands(&words[resume_offset.min(size)..]),
            (offset, None) => {
                let Some(list) = pusher.dma_pushbuffer.front_mut() else { return false };
                let words = std::mem::take(&mut list.submitted_words);
                let offset = offset.unwrap_or_default();
                let processed = self.process_commands(&words[offset..offset + size]);
                if let Some(list) = self.channel.dma_pusher.dma_pushbuffer.front_mut() {
                    list.submitted_words = words;
                }
                processed
            }
        };

        let pusher = &mut self.channel.dma_pusher;
        pusher.command_resume_offset += processed;
        if self.channel.puller.has_pending_acquire() || self.shared.stopped.is_some() {
            return false;
        }
        pusher.command_resume_offset = 0;
        if pusher.dma_state.method_count != 0 {
            pusher.split_method_end = address + size as u64 * 4;
        }
        true
    }

    /// `ProcessCommands`. How many words were taken: all, unless the channel has to wait.
    fn process_commands(&mut self, commands: &[u32]) -> usize {
        let mut index = 0;
        while index < commands.len() {
            let command_header = commands[index];
            let pusher = &mut self.channel.dma_pusher;
            let state = &mut pusher.dma_state;
            if state.method_count != 0 && state.non_incrementing {
                // A puller method can suspend the channel, so those go one by one.
                let left = commands.len() - index;
                let max_write = match state.method < NON_PULLER_METHODS {
                    true => 1,
                    false => (state.method_count as usize).min(left),
                };
                self.call_multi_method(&commands[index..index + max_write]);
                let state = &mut self.channel.dma_pusher.dma_state;
                state.method_count -= max_write as u32;
                state.is_last_call = true;
                index += max_write;
            } else if state.method_count != 0 {
                // Batch contiguous Increasing words that carried over from an earlier entry
                // (`dma_pusher.cpp:898-920`).
                if !pusher.dma_increment_once
                    && !self.shared.strict
                    && state.method >= NON_PULLER_METHODS
                {
                    let count = state.method_count as usize;
                    let start_method = state.method as usize;
                    let available = count.min(commands.len() - index);
                    if available > 1 && start_method + available <= MACRO_REGISTERS_START {
                        let args = &commands[index..index + available];
                        let remaining = count - available;
                        if self.dispatch_increasing_fast(start_method, args, remaining) {
                            let state = &mut self.channel.dma_pusher.dma_state;
                            state.method += available as u32;
                            state.method_count -= available as u32;
                            state.is_last_call = state.method_count == 0;
                            index += available;
                            if self.channel.puller.has_pending_acquire()
                                || self.shared.stopped.is_some()
                            {
                                return index;
                            }
                            continue;
                        }
                    }
                }
                let state = &mut self.channel.dma_pusher.dma_state;
                // Data word of methods command
                state.is_last_call = state.method_count <= 1;
                self.call_method(command_header);
                let pusher = &mut self.channel.dma_pusher;
                let state = &mut pusher.dma_state;
                if !state.non_incrementing {
                    state.method += 1;
                }
                if pusher.dma_increment_once {
                    state.non_incrementing = true;
                }
                state.method_count -= 1;
                index += 1;
            } else {
                // No command active - this is the first word of a new one
                match command_header >> 29 {
                    // `Increasing`
                    1 => {
                        pusher.set_state(command_header);
                        pusher.dma_state.non_incrementing = false;
                        pusher.dma_increment_once = false;
                        index += 1;
                        let count = self.channel.dma_pusher.dma_state.method_count as usize;
                        let start_method = self.channel.dma_pusher.dma_state.method as usize;
                        let available = count.min(commands.len() - index);
                        if available > 0
                            && !self.shared.strict
                            && start_method >= NON_PULLER_METHODS as usize
                            && start_method + available <= MACRO_REGISTERS_START
                        {
                            let args = &commands[index..index + available];
                            let remaining = count - available;
                            if self.dispatch_increasing_fast(start_method, args, remaining) {
                                let state = &mut self.channel.dma_pusher.dma_state;
                                state.method += available as u32;
                                state.method_count -= available as u32;
                                state.is_last_call = state.method_count == 0;
                                index += available;
                            }
                        }
                    }
                    // `NonIncreasing`
                    3 => {
                        pusher.set_state(command_header);
                        pusher.dma_state.non_incrementing = true;
                        pusher.dma_increment_once = false;
                        index += 1;
                        let count = self.channel.dma_pusher.dma_state.method_count as usize;
                        let method = self.channel.dma_pusher.dma_state.method;
                        let left = commands.len() - index;
                        if count > 0 && left > 0 && method >= NON_PULLER_METHODS {
                            let max_write = count.min(left);
                            self.call_multi_method(&commands[index..index + max_write]);
                            let state = &mut self.channel.dma_pusher.dma_state;
                            state.method_count -= max_write as u32;
                            state.is_last_call = true;
                            index += max_write;
                        }
                    }
                    // `Inline`
                    4 => {
                        state.method = command_header & 0x1fff;
                        state.subchannel = command_header >> 13 & 7;
                        self.call_method(command_header >> 16 & 0x1fff);
                        let pusher = &mut self.channel.dma_pusher;
                        pusher.dma_state.non_incrementing = true;
                        pusher.dma_increment_once = false;
                        index += 1;
                    }
                    // `IncreaseOnce`
                    5 => {
                        pusher.set_state(command_header);
                        pusher.dma_state.non_incrementing = false;
                        pusher.dma_increment_once = true;
                        index += 1;
                        let count = self.channel.dma_pusher.dma_state.method_count as usize;
                        let start_method = self.channel.dma_pusher.dma_state.method as usize;
                        let available = count.min(commands.len() - index);
                        if available > 0 && start_method >= MACRO_REGISTERS_START {
                            let args = &commands[index..index + available];
                            if self.dispatch_macro_increase_once_fast(start_method, args, count) {
                                let state = &mut self.channel.dma_pusher.dma_state;
                                state.method += 1;
                                state.non_incrementing = true;
                                state.method_count -= available as u32;
                                state.is_last_call = state.method_count == 0;
                                index += available;
                            }
                        }
                    }
                    // The upstream reference passes over the others. A word of zero is one, and does nothing.
                    _ if command_header == 0 => {
                        index += 1;
                    }
                    _ => {
                        self.shared.unknown(format!("a method header of form {command_header:#x}"));
                        index += 1;
                    }
                }
            }
            if self.channel.puller.has_pending_acquire() || self.shared.stopped.is_some() {
                return index;
            }
        }
        commands.len()
    }

    pub(crate) fn class_of(&self, subchannel: u32) -> Option<Class> {
        match self.channel.dma_pusher.subchannels[subchannel as usize] {
            Subchannel::Engine(class) => Some(class),
            _ => None,
        }
    }

    /// The class a subchannel has. Says so when it has none.
    #[inline(always)]
    fn bound_class(&mut self, count: usize) -> Option<Class> {
        let DmaState { method, subchannel, .. } = self.channel.dma_pusher.dma_state;
        let bound = self.channel.dma_pusher.subchannels[subchannel as usize];
        match bound {
            Subchannel::Engine(class) => {
                // Only the 3D engine ends the reuse of draws itself (`reports_fast_draw_breaks`).
                if class != Class::Threed && !self.is_front() {
                    nx2_fast_draw::break_unsplit(Reason::OtherEngine);
                }
                self.shared.counts.methods[class as usize] += count as u64;
                Some(class)
            }
            Subchannel::Nv01Timer => {
                if !self.is_front() {
                    nx2_fast_draw::break_unsplit(Reason::OtherEngine);
                }
                None
            }
            Subchannel::Unbound => {
                self.unbound_subchannel_error(method, subchannel);
                None
            }
        }
    }

    #[cold]
    fn unbound_subchannel_error(&mut self, method: u32, subchannel: u32) {
        log::error(format_args!("Dropping method {method:#x} on unbound subchannel {subchannel}"));
        self.shared.unknown(format!("methods on subchannel {subchannel} without a class"));
    }

    /// Fast dispatch for contiguous `Increasing` non-macro engine register writes
    /// (`dma_pusher.cpp:884-970`), avoiding per-word `DmaState` updates and `native_data_ram` churn.
    fn dispatch_increasing_fast(
        &mut self,
        start_method: usize,
        args: &[u32],
        remaining: usize,
    ) -> bool {
        let Some(class) = self.bound_class(args.len()) else { return true };
        let last = args.len() - 1;
        if self.is_front() {
            match class {
                Class::Threed => self.front_threed_increasing(start_method, args, remaining),
                Class::Compute => {
                    for (i, &arg) in args.iter().enumerate() {
                        let is_last = remaining == 0 && i == last;
                        self.kepler_compute_call_method(start_method + i, arg, is_last, &mut []);
                    }
                }
                _ => {
                    for (i, &arg) in args.iter().enumerate() {
                        let pending = remaining + (args.len() - i);
                        self.front_other(class, start_method + i, &[arg], pending);
                    }
                }
            }
            return true;
        }
        match class {
            Class::Threed => {
                for (i, &arg) in args.iter().enumerate() {
                    let is_last = remaining == 0 && i == last;
                    self.maxwell_3d_call_method(start_method + i, arg, is_last, &mut []);
                }
            }
            Class::Compute => {
                for (i, &arg) in args.iter().enumerate() {
                    let is_last = remaining == 0 && i == last;
                    self.kepler_compute_call_method(start_method + i, arg, is_last, &mut []);
                }
            }
            Class::Upload => {
                for (i, &arg) in args.iter().enumerate() {
                    let is_last = remaining == 0 && i == last;
                    self.kepler_memory_call_method(start_method + i, arg, is_last);
                }
            }
            Class::Twod => {
                for (i, &arg) in args.iter().enumerate() {
                    self.fermi_2d_call_method(start_method + i, arg);
                }
            }
            Class::Copy => {
                for (i, &arg) in args.iter().enumerate() {
                    self.maxwell_dma_call_method(start_method + i, arg);
                }
            }
            Class::Channel => return false,
        }
        true
    }

    /// Fast dispatch for `IncreaseOnce` macro invocations (`method >= MACRO_REGISTERS_START`):
    /// delivers the entire parameter slice in one call instead of word-by-word.
    fn dispatch_macro_increase_once_fast(
        &mut self,
        start_method: usize,
        args: &[u32],
        total_pending: usize,
    ) -> bool {
        let Some(class) = self.bound_class(args.len()) else { return true };
        if !matches!(class, Class::Threed | Class::Compute) {
            return false;
        }
        let mut data_ram = std::mem::take(&mut self.channel.engines.native_data_ram);
        match class {
            Class::Threed => {
                self.maxwell_3d_call_multi_method(start_method, args, total_pending, &mut data_ram);
            }
            Class::Compute => {
                self.kepler_compute_call_multi_method(
                    start_method,
                    args,
                    total_pending,
                    &mut data_ram,
                );
            }
            _ => {}
        }
        self.channel.engines.native_data_ram = data_ram;
        true
    }

    /// `CallMethod`.
    fn call_method(&mut self, argument: u32) {
        let DmaState { method, subchannel, is_last_call, .. } = self.channel.dma_pusher.dma_state;
        if method < NON_PULLER_METHODS {
            self.shared.counts.methods[Class::Channel as usize] += 1;
            return self.call_puller_method(method as usize, argument, subchannel as usize);
        }
        let Some(class) = self.bound_class(1) else { return };
        let method = method as usize;
        if self.is_front() && !matches!(class, Class::Threed | Class::Compute) {
            let pending = if is_last_call { 1 } else { 2 };
            return self.front_other(class, method, &[argument], pending);
        }
        if method >= MACRO_REGISTERS_START {
            let mut data_ram = std::mem::take(&mut self.channel.engines.native_data_ram);
            match class {
                Class::Threed => {
                    self.maxwell_3d_call_method(method, argument, is_last_call, &mut data_ram);
                }
                Class::Compute => {
                    self.kepler_compute_call_method(method, argument, is_last_call, &mut data_ram);
                }
                _ => {}
            }
            self.channel.engines.native_data_ram = data_ram;
            return;
        }
        match class {
            Class::Threed => {
                self.maxwell_3d_call_method(method, argument, is_last_call, &mut []);
            }
            Class::Compute => {
                self.kepler_compute_call_method(method, argument, is_last_call, &mut []);
            }
            Class::Upload => self.kepler_memory_call_method(method, argument, is_last_call),
            Class::Twod => self.fermi_2d_call_method(method, argument),
            Class::Copy => self.maxwell_dma_call_method(method, argument),
            Class::Channel => {}
        }
    }

    /// `CallMultiMethod`.
    fn call_multi_method(&mut self, words: &[u32]) {
        let DmaState { method, subchannel, method_count, .. } = self.channel.dma_pusher.dma_state;
        if method < NON_PULLER_METHODS {
            self.shared.counts.methods[Class::Channel as usize] += words.len() as u64;
            for &word in words {
                self.call_puller_method(method as usize, word, subchannel as usize);
            }
            return;
        }
        let Some(class) = self.bound_class(words.len()) else { return };
        let (method, pending) = (method as usize, method_count as usize);
        if self.is_front() && !matches!(class, Class::Threed | Class::Compute) {
            return self.front_other(class, method, words, pending);
        }
        if method >= MACRO_REGISTERS_START {
            let mut data_ram = std::mem::take(&mut self.channel.engines.native_data_ram);
            match class {
                Class::Threed => {
                    self.maxwell_3d_call_multi_method(method, words, pending, &mut data_ram);
                }
                Class::Compute => {
                    self.kepler_compute_call_multi_method(method, words, pending, &mut data_ram);
                }
                _ => {}
            }
            self.channel.engines.native_data_ram = data_ram;
            return;
        }
        match class {
            Class::Threed => {
                self.maxwell_3d_call_multi_method(method, words, pending, &mut []);
            }
            Class::Compute => {
                self.kepler_compute_call_multi_method(method, words, pending, &mut []);
            }
            Class::Upload => self.kepler_memory_call_multi_method(method, words, pending),
            Class::Twod => words.iter().for_each(|&word| self.fermi_2d_call_method(method, word)),
            Class::Copy => {
                words.iter().for_each(|&word| self.maxwell_dma_call_method(method, word));
            }
            Class::Channel => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The reference rule for a method whose arguments lie in an entry that is not the next one.
    #[test]
    fn a_method_waits_for_the_entry_that_goes_on_with_it() {
        let mut pusher = DmaPusher::default();
        let state = &mut pusher.dma_state;
        (state.method, state.subchannel, state.method_count) = (0x6d, 1, 5);
        pusher.split_method_end = 0x1000;
        pusher.resolve_split_method(0x8000, true);
        assert_eq!((pusher.dma_state.method_count, pusher.parked_methods.len()), (0, 1));
        pusher.dma_state.method = 0x100;
        pusher.resolve_split_method(0x1000, false);
        let state = pusher.dma_state;
        assert_eq!((state.method, state.subchannel, state.method_count), (0x6d, 1, 5));
        assert_eq!((pusher.split_method_end, pusher.parked_methods.len()), (0x1000, 0));
    }

    #[test]
    fn the_first_subchannels_have_classes_from_the_start() {
        let bound = DmaPusher::default().subchannels;
        assert_eq!(bound[0], Subchannel::Engine(Class::Threed));
        assert_eq!(bound[4], Subchannel::Engine(Class::Copy));
        assert_eq!(bound[5], Subchannel::Unbound);
    }

    #[test]
    fn snapshot_copier_refreshes_queued_lists_in_background() {
        use nx2_mem::PhysicalMemory;
        use nx2_types::PAddr;

        let physical = PhysicalMemory::new(0x1_0000);
        let memory = Memory::new(physical.clone());
        let mut space = crate::space::Space::default();
        space.map(GpuVa(0x10_0000), 0, 0x1_0000, 0);
        // Write initial command words, take a submitted snapshot, then overwrite guest memory.
        for (i, w) in [0x1111_1111u32, 0x2222_2222, 0x3333_3333].iter().enumerate() {
            physical.write(PAddr(0x100 + i as u64 * 4), *w);
        }
        let entry = (3u64 << 42) | 0x10_0100;
        let mm = MemoryManager { space: Some(&space), memory: &memory };
        let mut list = CommandList::submitted(mm, &[entry], 0);
        assert_eq!(list.submitted_words, [0x1111_1111, 0x2222_2222, 0x3333_3333]);

        // Overwrite guest memory while suspended, then refresh via `SnapshotCopier`.
        for (i, w) in [0xaaaa_aaaau32, 0xbbbb_bbbb, 0xcccc_cccc].iter().enumerate() {
            physical.write(PAddr(0x100 + i as u64 * 4), *w);
        }
        let mut copier = SnapshotCopier::default();
        let words = std::mem::take(&mut list.submitted_words);
        let (reply, rx) = channel();
        copier.submit(SnapshotJob {
            memory: memory.clone(),
            space: space.snapshot(),
            device_space: None,
            entries: list.command_lists.clone(),
            offsets: list.submitted_offsets.clone(),
            words,
            first_entry: 0,
            reply,
        });
        list.snapshot_job = Some(SnapshotHandle(rx));
        copier.wait_all();
        list.wait_for_copy_job();
        assert_eq!(list.submitted_words, [0xaaaa_aaaa, 0xbbbb_bbbb, 0xcccc_cccc]);
        assert!(list.deferred_entries.is_empty());
    }
}
